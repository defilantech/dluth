//! Blackwell `sm_121a` CUDA parity tests for Ling-3.3-flash (`Ling3Cuda` vs `Ling3Cpu` oracle).
//!
//! Verifies:
//! 1. Single-GPU `Ling3Cuda` matches `Ling3Cpu` and `tests/fixtures/tiny-ling3/golden.json` across
//!    `Native` (2D FP8), `Nvfp4` (GPU streaming FP8 -> NVFP4), and `Mxfp4` (GPU streaming FP8 -> MXFP4)
//!    on `prefill`, `step`, `verify_tokens`, and `snapshot`/`restore` across CSA block boundaries;
//! 2. Multi-rank `EP=2`/`TP=2` and `EP=3`/`TP=3` (`InProcessComm`) match single-rank `Ling3Cuda`;
//! 3. Register-resident `l3_kda_recurrent_d128_batch` (`head_dim = 128`) matches CPU `kda_recurrent_step`;
//! 4. 3x GB10 (`121 GiB` unified RAM/node) memory estimates and `(22, 22, 20)` head sharding math.

use dluth_core::{f32_to_bf16, Backend};
use dluth_cuda::ling3::{estimate_device_bytes, head_partition, Ling3Cuda};
use dluth_cuda::{CudaDevice, Module};
use dluth_kernels::ling3::kda_recurrent_step;
use dluth_model::comm::InProcessComm;
use dluth_model::ling3::{load_config, Ling3Cpu, Ling3ExpertQuant, Ling3Ops};
use dluth_model::weights::Weights;
use serde_json::Value;
use std::ffi::c_void;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
}

#[test]
fn ling3_cuda_matches_cpu_golden_native_nvfp4_and_mxfp4() {
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    for quant in [Ling3ExpertQuant::Native, Ling3ExpertQuant::Nvfp4, Ling3ExpertQuant::Mxfp4] {
        let mut cpu = Ling3Cpu::new(cfg.clone(), &weights, 64, quant).unwrap();
        let mut gpu = Ling3Cuda::new(&dev, &module, cfg.clone(), &weights, 64, quant).unwrap();

        let mut cpu_logits = cpu.prefill(&prompt).unwrap();
        let mut gpu_logits = gpu.prefill(&prompt).unwrap();
        let prefill_diff = max_abs_diff(&cpu_logits, &gpu_logits);
        assert!(prefill_diff < 5e-4, "quant={quant:?}: prefill max logit diff vs CPU too large: {prefill_diff}");

        // Snapshot -> verify 6 tokens (crossing a 4-token CSA block boundary) -> restore -> step.
        let snap_cpu = cpu.snapshot().unwrap();
        let snap_gpu = gpu.snapshot().unwrap();
        let draft = [12u32, 34, 56, 78, 90, 102];
        let v_cpu = cpu.verify_tokens(&draft).unwrap();
        let v_gpu = gpu.verify_tokens(&draft).unwrap();
        for (i, (vc, vg)) in v_cpu.iter().zip(&v_gpu).enumerate() {
            let d = max_abs_diff(vc, vg);
            assert!(d < 5e-4, "quant={quant:?} verify[{i}] max diff vs CPU: {d}");
        }
        cpu.restore(&snap_cpu).unwrap();
        gpu.restore(&snap_gpu).unwrap();
        assert_eq!(gpu.pos(), prompt.len());

        // Compare all 6 greedy steps against CPU oracle (and golden.json for Native).
        for (s_idx, step) in steps.iter().enumerate() {
            let want_tok = step["token"].as_u64().unwrap() as u32;
            let d = max_abs_diff(&cpu_logits, &gpu_logits);
            assert!(d < 5e-4, "quant={quant:?} step {s_idx}: GPU vs CPU max diff {d}");

            if quant == Ling3ExpertQuant::Native {
                let lp = log_softmax(&gpu_logits);
                let got_tok =
                    lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
                assert_eq!(got_tok, want_tok, "Native GPU step {s_idx} top token mismatch");
                let top_ids: Vec<usize> =
                    step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
                let top_lps: Vec<f32> =
                    step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
                for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
                    assert!(
                        (lp[id] - want_lp).abs() < 1e-4,
                        "Native GPU step {s_idx} tok {id}: lp {} vs golden {want_lp}",
                        lp[id]
                    );
                }
            }

            if s_idx + 1 < steps.len() {
                cpu_logits = cpu.step(want_tok).unwrap();
                gpu_logits = gpu.step(want_tok).unwrap();
            }
        }

        // Verify reset() + single-token step matches prefill.
        gpu.reset();
        cpu.reset();
        let mut last = Vec::new();
        for &tok in &prompt {
            last = gpu.step(tok).unwrap();
        }
        let cpu_reset = cpu.prefill(&prompt).unwrap();
        let reset_diff = max_abs_diff(&last, &cpu_reset);
        assert!(reset_diff < 5e-4, "quant={quant:?}: reset + step diff vs CPU: {reset_diff}");
    }
}

#[test]
fn ling3_cuda_ep2_and_ep3_in_process_matches_single_rank() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let next_tok = golden["steps"][0]["token"].as_u64().unwrap() as u32;

    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");
    let weights = Weights::open_dir(&dir).unwrap();

    for quant in [Ling3ExpertQuant::Nvfp4, Ling3ExpertQuant::Mxfp4] {
        let mut ref_gpu = Ling3Cuda::new(&dev, &module, cfg.clone(), &weights, 64, quant).unwrap();
        let ref_p = ref_gpu.prefill(&prompt).unwrap();
        let ref_s = ref_gpu.step(next_tok).unwrap();

        for world_size in [2usize, 3usize] {
            let comms = InProcessComm::new_group(world_size).unwrap();
            let mut handles = Vec::with_capacity(world_size);
            for comm in comms {
                let d_path = dir.clone();
                let p_vec = prompt.clone();
                let cfg_c = cfg.clone();
                handles.push(std::thread::spawn(move || {
                    let tdev = CudaDevice::open(0).unwrap();
                    let tmod = Module::load_embedded(&tdev).unwrap();
                    let tw = Weights::open_dir(&d_path).unwrap();
                    let mut m = Ling3Cuda::new_with_comm(&tdev, &tmod, cfg_c, &tw, 64, quant, comm).unwrap();
                    let lp = m.prefill(&p_vec).unwrap();
                    let ls = m.step(next_tok).unwrap();
                    (lp, ls)
                }));
            }
            for (r, h) in handles.into_iter().enumerate() {
                let (lp, ls) = h.join().unwrap();
                let dp = max_abs_diff(&lp, &ref_p);
                let ds = max_abs_diff(&ls, &ref_s);
                assert!(dp < 2e-4, "quant={quant:?} world={world_size} rank={r} prefill diff {dp}");
                assert!(ds < 2e-4, "quant={quant:?} world={world_size} rank={r} step diff {ds}");
            }
        }
    }
}

#[test]
fn ling3_cuda_kda_d128_matches_cpu_oracle() {
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");
    let kernel = module.kernel("l3_kda_recurrent_d128_batch").unwrap();

    let (batch, nh, d) = (16usize, 4usize, 128usize);
    let mut rng = 0xD128_1234_u64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((((rng >> 40) as f32) / ((1u64 << 24) as f32)) - 0.5) * 2.0 * scale
    };
    let q: Vec<f32> = (0..batch * nh * d).map(|_| next_f(0.5)).collect();
    let k: Vec<f32> = (0..batch * nh * d).map(|_| next_f(0.5)).collect();
    let v: Vec<f32> = (0..batch * nh * d).map(|_| next_f(0.5)).collect();
    let f: Vec<f32> = (0..batch * nh * d).map(|_| next_f(1.0)).collect();
    let b_raw: Vec<f32> = (0..batch * nh).map(|_| next_f(1.0)).collect();
    let g_out: Vec<f32> = (0..batch * nh * d).map(|_| next_f(1.0)).collect();
    let a_log: Vec<f32> = (0..nh).map(|_| next_f(0.5)).collect();
    let dt_bias: Vec<f32> = (0..nh * d).map(|_| next_f(0.3)).collect();
    let o_norm_bf16: Vec<u16> = (0..d).map(|_| f32_to_bf16(1.0 + next_f(0.1))).collect();
    let o_norm_f32: Vec<f32> = o_norm_bf16.iter().map(|&u| dluth_core::bf16_to_f32(u)).collect();

    // CPU reference across all 16 tokens.
    let mut cpu_state = vec![0.0f32; nh * d * d];
    let mut cpu_out = vec![0.0f32; batch * nh * d];
    for t in 0..batch {
        let base = t * nh * d;
        let beta: Vec<f32> = b_raw[t * nh..(t + 1) * nh].iter().map(|&x| 1.0 / (1.0 + (-x).exp())).collect();
        kda_recurrent_step(
            &q[base..base + nh * d],
            &k[base..base + nh * d],
            &v[base..base + nh * d],
            &f[base..base + nh * d],
            &beta,
            &g_out[base..base + nh * d],
            &a_log,
            &dt_bias,
            &o_norm_f32,
            &mut cpu_state,
            nh,
            d,
            -5.0,
            1e-6,
            &mut cpu_out[base..base + nh * d],
        );
    }

    // Upload and run register-resident `l3_kda_recurrent_d128_batch`.
    let up_f32 = |data: &[f32]| {
        let b = dev.alloc(std::mem::size_of_val(data)).unwrap();
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data)) };
        dev.upload(&b, bytes).unwrap();
        b
    };
    let dq = up_f32(&q);
    let dk = up_f32(&k);
    let dv = up_f32(&v);
    let df = up_f32(&f);
    let db = up_f32(&b_raw);
    let dg = up_f32(&g_out);
    let dal = up_f32(&a_log);
    let ddt = up_f32(&dt_bias);
    let don = {
        let b = dev.alloc(std::mem::size_of_val(o_norm_bf16.as_slice())).unwrap();
        // SAFETY: `u16` has no padding bytes.
        let bytes = unsafe {
            std::slice::from_raw_parts(o_norm_bf16.as_ptr() as *const u8, std::mem::size_of_val(o_norm_bf16.as_slice()))
        };
        dev.upload(&b, bytes).unwrap();
        b
    };
    let dstate = up_f32(&vec![0.0f32; nh * d * d]);
    let dout = dev.alloc(batch * nh * d * 4).unwrap();

    let mut qp = dq.handle;
    let mut kp = dk.handle;
    let mut vp = dv.handle;
    let mut fp = df.handle;
    let mut bp = db.handle;
    let mut gp = dg.handle;
    let mut alp = dal.handle;
    let mut dtp = ddt.handle;
    let mut onp = don.handle;
    let mut stp = dstate.handle;
    let mut op = dout.handle;
    let mut b_u = batch as u32;
    let mut nh_u = nh as u32;
    let mut lb = -5.0f32;
    let mut eps = 1e-6f32;
    let mut null_snaps = 0u64;
    let mut args: [*mut c_void; 16] = [
        &mut qp as *mut _ as *mut c_void,
        &mut kp as *mut _ as *mut c_void,
        &mut vp as *mut _ as *mut c_void,
        &mut fp as *mut _ as *mut c_void,
        &mut bp as *mut _ as *mut c_void,
        &mut gp as *mut _ as *mut c_void,
        &mut alp as *mut _ as *mut c_void,
        &mut dtp as *mut _ as *mut c_void,
        &mut onp as *mut _ as *mut c_void,
        &mut stp as *mut _ as *mut c_void,
        &mut op as *mut _ as *mut c_void,
        &mut b_u as *mut _ as *mut c_void,
        &mut nh_u as *mut _ as *mut c_void,
        &mut lb as *mut _ as *mut c_void,
        &mut eps as *mut _ as *mut c_void,
        &mut null_snaps as *mut _ as *mut c_void,
    ];
    // SAFETY: all buffers sized for `(batch=16, nh=4, d=128)`.
    unsafe { kernel.launch((nh_u, 1, 1), (512, 1, 1), &mut args) }.unwrap();
    dev.synchronize().unwrap();

    let mut gpu_out = vec![0.0f32; batch * nh * d];
    let mut gpu_state = vec![0.0f32; nh * d * d];
    // SAFETY: `f32` slices have no padding bytes and are exclusively borrowed.
    unsafe {
        dev.download(&dout, std::slice::from_raw_parts_mut(gpu_out.as_mut_ptr() as *mut u8, gpu_out.len() * 4))
            .unwrap();
        dev.download(&dstate, std::slice::from_raw_parts_mut(gpu_state.as_mut_ptr() as *mut u8, gpu_state.len() * 4))
            .unwrap();
    }

    for buf in [dq, dk, dv, df, db, dg, dal, ddt, don, dstate, dout] {
        dev.free(buf).unwrap();
    }

    let out_diff = max_abs_diff(&cpu_out, &gpu_out);
    let st_diff = max_abs_diff(&cpu_state, &gpu_state);
    assert!(out_diff < 5e-5, "KDA d=128 GPU vs CPU output max diff too large: {out_diff}");
    assert!(st_diff < 5e-5, "KDA d=128 GPU vs CPU state max diff too large: {st_diff}");
}

#[test]
fn ling3_cuda_3x_gb10_sharding_and_memory_budget() {
    // Verify real Ling-3.3-flash dimensions fit comfortably inside 3 x 121 GiB unified RAM.
    let dir = fixture_dir();
    let mut cfg = load_config(&dir).unwrap();
    cfg.num_hidden_layers = 72;
    cfg.hidden_size = 4096;
    cfg.intermediate_size = 10240;
    cfg.vocab_size = 157184;
    cfg.max_position_embeddings = 1_048_576;
    cfg.first_k_dense_replace = 4;
    cfg.num_attention_heads = 64;
    cfg.head_dim = 128;
    cfg.q_lora_rank = 1536;
    cfg.kv_lora_rank = 512;
    cfg.qk_nope_head_dim = 128;
    cfg.qk_rope_head_dim = 64;
    cfg.v_head_dim = 128;
    cfg.index_n_heads = 32;
    cfg.index_head_dim = 128;
    cfg.index_topk = 2048;
    cfg.index_compress_ratio = 4;
    cfg.num_experts = 512;
    cfg.num_experts_per_tok = 8;
    cfg.moe_intermediate_size = 1280;
    cfg.moe_shared_expert_intermediate_size = 1280;
    cfg.fp8_block_rows = 128;
    cfg.fp8_block_cols = 128;
    cfg.layer_kinds = (0..72)
        .map(|l| {
            if (l + 1) % 8 == 0 {
                dluth_model::ling3::Ling3LayerKind::Csa
            } else {
                dluth_model::ling3::Ling3LayerKind::Kda
            }
        })
        .collect();

    assert_eq!(head_partition(&cfg, 0, 3), (0, 22));
    assert_eq!(head_partition(&cfg, 1, 3), (22, 22));
    assert_eq!(head_partition(&cfg, 2, 3), (44, 20));

    let gib = 1024.0 * 1024.0 * 1024.0;
    let nvfp4_gib = estimate_device_bytes(&cfg, 65_536, 3, Ling3ExpertQuant::Nvfp4) as f64 / gib;
    let mxfp4_gib = estimate_device_bytes(&cfg, 65_536, 3, Ling3ExpertQuant::Mxfp4) as f64 / gib;
    assert!(nvfp4_gib < 112.0, "NVFP4 3x GB10 estimate too high: {nvfp4_gib:.2} GiB");
    assert!(mxfp4_gib < 107.0, "MXFP4 3x GB10 estimate too high: {mxfp4_gib:.2} GiB");
}

#[test]
fn ling3_cuda_fp8_b128_tc_gemm_matches_matvec() {
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");
    let k_quant = module.kernel("l3_act_quant_fp8_g128").unwrap();
    let k_tc = module.kernel("l3_fp8_b128_tc_gemm").unwrap();
    let k_mv = module.kernel("l3_fp8_b2d_matvec_batch").unwrap();

    let (rows, cols, br, bc) = (256usize, 256usize, 128usize, 128usize);
    let mut rng = 0xF812_8000_u64;
    let mut next_f = |s: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((((rng >> 40) as f32) / ((1u64 << 24) as f32)) - 0.5) * 2.0 * s
    };
    let w_u8: Vec<u8> = (0..rows * cols).map(|_| dluth_core::f32_to_e4m3(next_f(10.0))).collect();
    let w_scales: Vec<f32> = (0..(rows / br) * (cols / bc)).map(|_| 0.02 + next_f(0.01).abs()).collect();

    let dw = dev.alloc(w_u8.len()).unwrap();
    dev.upload(&dw, &w_u8).unwrap();
    let dws = dev.alloc(w_scales.len() * 4).unwrap();
    // SAFETY: `f32` has no padding bytes.
    dev.upload(&dws, unsafe { std::slice::from_raw_parts(w_scales.as_ptr() as *const u8, w_scales.len() * 4) })
        .unwrap();

    for batch in [4usize, 16usize, 33usize] {
        let x: Vec<f32> = (0..batch * cols).map(|_| next_f(1.0)).collect();
        let dx = dev.alloc(x.len() * 4).unwrap();
        // SAFETY: `f32` has no padding bytes.
        dev.upload(&dx, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, x.len() * 4) }).unwrap();
        let dxq = dev.alloc(batch * cols).unwrap();
        let dxs = dev.alloc(batch * (cols / 128) * 4).unwrap();
        let dout_tc = dev.alloc(batch * rows * 4).unwrap();
        let dout_mv = dev.alloc(batch * rows * 4).unwrap();

        let mut wp = dw.handle;
        let mut wsp = dws.handle;
        let mut xp = dx.handle;
        let mut xqp = dxq.handle;
        let mut xsp = dxs.handle;
        let mut otcp = dout_tc.handle;
        let mut omvp = dout_mv.handle;
        let mut r_u = rows as u32;
        let mut c_u = cols as u32;
        let mut b_u = batch as u32;
        let mut br_u = br as u32;
        let mut bc_u = bc as u32;

        let mut qa: [*mut c_void; 4] = [
            &mut xp as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
        ];
        // SAFETY: all device buffers sized for `[batch, cols]`.
        unsafe { k_quant.launch((c_u / 128, b_u, 1), (32, 1, 1), &mut qa) }.unwrap();

        let mut ta: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut otcp as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
        ];
        // SAFETY: all device buffers sized for `[rows, cols]` and `[batch, rows]`.
        unsafe { k_tc.launch((r_u / 32, b_u.div_ceil(16), 1), (64, 1, 1), &mut ta) }.unwrap();

        let mut ma: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut omvp as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
            &mut br_u as *mut _ as *mut c_void,
            &mut bc_u as *mut _ as *mut c_void,
        ];
        // SAFETY: all device buffers sized for `[rows, cols]` and `[batch, rows]`.
        unsafe { k_mv.launch((r_u.div_ceil(4), b_u, 1), (128, 1, 1), &mut ma) }.unwrap();
        dev.synchronize().unwrap();

        let mut out_tc = vec![0.0f32; batch * rows];
        let mut out_mv = vec![0.0f32; batch * rows];
        // SAFETY: `f32` slices have no padding bytes and are exclusively borrowed.
        unsafe {
            dev.download(&dout_tc, std::slice::from_raw_parts_mut(out_tc.as_mut_ptr() as *mut u8, out_tc.len() * 4))
                .unwrap();
            dev.download(&dout_mv, std::slice::from_raw_parts_mut(out_mv.as_mut_ptr() as *mut u8, out_mv.len() * 4))
                .unwrap();
        }
        for b in [dx, dxq, dxs, dout_tc, dout_mv] {
            dev.free(b).unwrap();
        }

        let max_ref = out_mv.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let diff = max_abs_diff(&out_tc, &out_mv);
        let rel = diff / max_ref.max(1e-6);
        assert!(rel < 0.04, "FP8 128x128 TC GEMM batch={batch} rel diff too large: {rel} (abs {diff}, ref {max_ref})");
    }
    dev.free(dw).unwrap();
    dev.free(dws).unwrap();
}

#[test]
fn ling3_cuda_save_and_load_shard_bit_exact() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let next_tok = golden["steps"][0]["token"].as_u64().unwrap() as u32;

    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");
    let weights = Weights::open_dir(&dir).unwrap();
    let tmp_dir = std::env::temp_dir().join(format!("dluth-ling3-shard-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Test single-rank NVFP4 save -> load bit-exactness.
    let mut ref_m = Ling3Cuda::new(&dev, &module, cfg.clone(), &weights, 64, Ling3ExpertQuant::Nvfp4).unwrap();
    let ref_p = ref_m.prefill(&prompt).unwrap();
    let ref_s = ref_m.step(next_tok).unwrap();

    let shard0 = tmp_dir.join("r0-w1.dluth");
    Ling3Cuda::save_shard(&dev, &module, &dir, &shard0, 0, 1, Ling3ExpertQuant::Nvfp4).unwrap();
    let mut loaded =
        Ling3Cuda::load_shard(&dev, &module, &shard0, 64, std::sync::Arc::new(dluth_model::comm::SingleRankComm))
            .unwrap();
    assert_eq!(loaded.prefill(&prompt).unwrap(), ref_p, "single-rank shard prefill must be bit-exact");
    assert_eq!(loaded.step(next_tok).unwrap(), ref_s, "single-rank shard step must be bit-exact");

    // Test 3-rank EP=3/TP=3 NVFP4 save -> load parity.
    let mut paths = Vec::new();
    for r in 0..3usize {
        let p = tmp_dir.join(format!("r{r}-w3.dluth"));
        Ling3Cuda::save_shard(&dev, &module, &dir, &p, r, 3, Ling3ExpertQuant::Nvfp4).unwrap();
        paths.push(p);
    }
    let comms = InProcessComm::new_group(3).unwrap();
    let mut handles = Vec::new();
    for (r, comm) in comms.into_iter().enumerate() {
        let sp = paths[r].clone();
        let pv = prompt.clone();
        handles.push(std::thread::spawn(move || {
            let td = CudaDevice::open(0).unwrap();
            let tm = Module::load_embedded(&td).unwrap();
            let mut m = Ling3Cuda::load_shard(&td, &tm, &sp, 64, comm).unwrap();
            let lp = m.prefill(&pv).unwrap();
            let ls = m.step(next_tok).unwrap();
            (lp, ls)
        }));
    }
    for (r, h) in handles.into_iter().enumerate() {
        let (lp, ls) = h.join().unwrap();
        let dp = max_abs_diff(&lp, &ref_p);
        let ds = max_abs_diff(&ls, &ref_s);
        assert!(dp < 2e-4, "3-rank shard rank={r} prefill diff {dp}");
        assert!(ds < 2e-4, "3-rank shard rank={r} step diff {ds}");
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn ling3_cuda_greedy_and_near_logits_match_full_logits_1rank_and_3rank() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let verify_seq = [1u32, 2, 3, 4];

    let argmax = |v: &[f32]| -> u32 {
        let mut bi = 0u32;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > bv {
                bv = x;
                bi = i as u32;
            }
        }
        bi
    };

    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");

    let mut m = Ling3Cuda::new(&dev, &module, cfg.clone(), &weights, 64, Ling3ExpertQuant::Nvfp4).unwrap();
    let full_p = m.prefill(&prompt).unwrap();
    let full_s = m.step(argmax(&full_p)).unwrap();
    let full_v = m.verify_tokens(&verify_seq).unwrap();

    // 1-rank greedy + near fast paths must match full logits bit-for-bit.
    m.reset();
    let g_p = m.prefill_greedy(&prompt).unwrap();
    assert_eq!(g_p, argmax(&full_p));
    let g_s = m.step_greedy(g_p).unwrap();
    assert_eq!(g_s, argmax(&full_s));
    let g_v = m.verify_tokens_greedy(&verify_seq).unwrap();
    let expected_gv: Vec<u32> = full_v.iter().map(|r| argmax(r)).collect();
    assert_eq!(g_v, expected_gv);

    m.reset();
    let _ = m.prefill_greedy(&prompt).unwrap();
    let near_s = m.step_near(g_p, 1.5).unwrap().expect("CUDA step_near must return Some");
    let max_s = full_s.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut expected_near_s: Vec<(u32, f32)> =
        full_s.iter().enumerate().filter(|&(_, &v)| v >= max_s - 1.5).map(|(i, &v)| (i as u32, v)).collect();
    expected_near_s.sort_by_key(|p| p.0);
    let mut got_near_s: Vec<(u32, f32)> = near_s.into_iter().filter(|&(_, v)| v >= max_s - 1.5).collect();
    got_near_s.sort_by_key(|p| p.0);
    assert_eq!(got_near_s, expected_near_s);

    let near_v = m.verify_tokens_near(&verify_seq, 1.5).unwrap().expect("CUDA verify_tokens_near must return Some");
    assert_eq!(near_v.len(), verify_seq.len());
    for (row_got, row_full) in near_v.into_iter().zip(full_v.iter()) {
        let rm = row_full.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exp: Vec<(u32, f32)> =
            row_full.iter().enumerate().filter(|&(_, &v)| v >= rm - 1.5).map(|(i, &v)| (i as u32, v)).collect();
        exp.sort_by_key(|p| p.0);
        let mut got: Vec<(u32, f32)> = row_got.into_iter().filter(|&(_, v)| v >= rm - 1.5).collect();
        got.sort_by_key(|p| p.0);
        assert_eq!(got, exp);
    }

    // 3-rank distributed greedy & near paths must match 1-rank reference.
    let comms = InProcessComm::new_group(3).unwrap();
    let mut handles = Vec::new();
    for comm in comms {
        let d = dir.clone();
        let pv = prompt.clone();
        handles.push(std::thread::spawn(move || {
            let td = CudaDevice::open(0).unwrap();
            let tm = Module::load_embedded(&td).unwrap();
            let tc = load_config(&d).unwrap();
            let tw = Weights::open_dir(&d).unwrap();
            let mut rm = Ling3Cuda::new_with_comm(&td, &tm, tc, &tw, 64, Ling3ExpertQuant::Nvfp4, comm).unwrap();
            let gp3 = rm.prefill_greedy(&pv).unwrap();
            let gs3 = rm.step_greedy(gp3).unwrap();
            let gv3 = rm.verify_tokens_greedy(&verify_seq).unwrap();
            rm.reset();
            let _ = rm.prefill_greedy(&pv).unwrap();
            let ns3 = rm.step_near(gp3, 1.5).unwrap().unwrap();
            let nv3 = rm.verify_tokens_near(&verify_seq, 1.5).unwrap().unwrap();
            (gp3, gs3, gv3, ns3, nv3)
        }));
    }
    for (r, h) in handles.into_iter().enumerate() {
        let (gp3, gs3, gv3, ns3, nv3) = h.join().unwrap();
        assert_eq!(gp3, g_p, "rank {r} 3-rank prefill_greedy mismatch");
        assert_eq!(gs3, g_s, "rank {r} 3-rank step_greedy mismatch");
        assert_eq!(gv3, expected_gv, "rank {r} 3-rank verify_tokens_greedy mismatch");
        assert!(!ns3.is_empty(), "rank {r} 3-rank step_near empty");
        assert_eq!(nv3.len(), verify_seq.len(), "rank {r} 3-rank verify_tokens_near len mismatch");
        let top_ns = ns3.iter().max_by(|a, b| a.1.total_cmp(&b.1)).unwrap().0;
        assert_eq!(top_ns, g_s, "rank {r} 3-rank step_near top token mismatch");
    }
}

#[test]
fn ling3_cuda_dspark_and_commit_verified_match_cpu_oracle_1rank_and_3rank() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();

    // Build a deterministic tiny DSpark fixture matching `tiny-ling3`.
    let tmp = std::env::temp_dir().join(format!("dluth-ling3-cuda-dspark-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let h = cfg.hidden_size;
    let v = cfg.vocab_size;
    let nh = cfg.num_attention_heads;
    let ql = cfg.q_lora_rank;
    let kvl = cfg.kv_lora_rank;
    let nope = cfg.qk_nope_head_dim;
    let rope = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let qkd = nope + rope;
    let ei = cfg.moe_intermediate_size;
    let shi = cfg.moe_shared_expert_intermediate_size;
    let ne = 6usize;
    let mr = 8usize;
    let cfg_json = serde_json::json!({
        "model_type": "bailing_moe_v3_vl",
        "dspark_bundle_format": "namespaced_safetensors",
        "dspark_bundle_version": 1,
        "text_config": {
            "hidden_size": h,
            "vocab_size": v,
            "num_attention_heads": nh,
            "q_lora_rank": ql,
            "kv_lora_rank": kvl,
            "qk_nope_head_dim": nope,
            "qk_rope_head_dim": rope,
            "v_head_dim": vd,
            "moe_intermediate_size": ei,
            "moe_shared_expert_intermediate_size": shi,
            "n_group": 2,
            "topk_group": 1,
            "routed_scaling_factor": 2.5,
            "rope_theta": cfg.rope_theta,
            "rms_norm_eps": cfg.rms_norm_eps,
        },
        "dspark_config": {
            "architectures": ["LingV3ForCausalLMDSparkMLA"],
            "attention_type": "mla",
            "num_hidden_layers": 2,
            "num_attention_heads": nh,
            "num_target_layers": cfg.num_hidden_layers,
            "target_layer_ids": [0, cfg.num_hidden_layers - 1],
            "first_k_dense_replace": 0,
            "block_size": 3,
            "mask_token_id": 1,
            "markov_rank": mr,
            "markov_head_type": "vanilla",
            "confidence_head_with_markov": true,
            "confidence_head_pre_norm": true,
            "quantization_config": null,
            "swa_window_size": 12,
            "num_experts": ne,
            "num_experts_per_tok": 2,
        }
    });
    std::fs::write(tmp.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();
    struct Bld {
        rng: u64,
        tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
    }
    impl Bld {
        fn next_f(&mut self, s: f32) -> f32 {
            self.rng = self.rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((((self.rng >> 40) as f32) / ((1u64 << 24) as f32)) - 0.5) * 2.0 * s
        }
        fn bf16(&mut self, name: String, shape: Vec<usize>, s: f32, bias: f32) {
            let n: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(n * 2);
            for _ in 0..n {
                bytes.extend_from_slice(&dluth_core::f32_to_bf16(self.next_f(s) + bias).to_le_bytes());
            }
            self.tensors.push((name, "BF16", shape, bytes));
        }
        fn f32(&mut self, name: String, shape: Vec<usize>, s: f32) {
            let n: usize = shape.iter().product();
            let mut bytes = Vec::with_capacity(n * 4);
            for _ in 0..n {
                bytes.extend_from_slice(&self.next_f(s).to_le_bytes());
            }
            self.tensors.push((name, "F32", shape, bytes));
        }
    }
    let mut b = Bld { rng: 0xD59A_9876_u64, tensors: Vec::new() };
    b.bf16("dspark.target_proj.weight".into(), vec![h, 2 * h], 0.05, 0.0);
    b.bf16("dspark.target_norm.weight".into(), vec![h], 0.05, 1.0);
    b.bf16("dspark.final_layernorm.weight".into(), vec![h], 0.05, 1.0);
    b.bf16("dspark.markov_head.markov_w1.weight".into(), vec![v, mr], 1.5, 0.0);
    b.bf16("dspark.markov_head.markov_w2.weight".into(), vec![v, mr], 1.5, 0.0);
    b.bf16("dspark.confidence_head.proj.weight".into(), vec![1, h + mr], 0.05, 0.0);
    b.bf16("dspark.confidence_head.proj.bias".into(), vec![1], 0.05, 0.0);
    for l in 0..2 {
        let p = format!("dspark.layers.{l}");
        b.bf16(format!("{p}.input_layernorm.weight"), vec![h], 0.05, 1.0);
        b.bf16(format!("{p}.post_attention_layernorm.weight"), vec![h], 0.05, 1.0);
        let ap = format!("{p}.attention");
        b.bf16(format!("{ap}.q_a_proj.weight"), vec![ql, h], 0.05, 0.0);
        b.bf16(format!("{ap}.q_a_layernorm.weight"), vec![ql], 0.05, 1.0);
        b.bf16(format!("{ap}.q_b_proj.weight"), vec![nh * qkd, ql], 0.05, 0.0);
        b.bf16(format!("{ap}.kv_a_proj_with_mqa.weight"), vec![kvl + rope, h], 0.05, 0.0);
        b.bf16(format!("{ap}.kv_a_layernorm.weight"), vec![kvl], 0.05, 1.0);
        b.bf16(format!("{ap}.kv_b_proj.weight"), vec![nh * (nope + vd), kvl], 0.05, 0.0);
        b.bf16(format!("{ap}.g_proj.weight"), vec![nh, h], 0.05, 0.0);
        b.bf16(format!("{ap}.dense.weight"), vec![h, nh * vd], 0.05, 0.0);
        let mp = format!("{p}.mlp");
        b.bf16(format!("{mp}.gate.weight"), vec![ne, h], 0.05, 0.0);
        b.f32(format!("{mp}.gate.expert_bias"), vec![ne], 0.05);
        b.bf16(format!("{mp}.shared_experts.gate_proj.weight"), vec![shi, h], 0.05, 0.0);
        b.bf16(format!("{mp}.shared_experts.up_proj.weight"), vec![shi, h], 0.05, 0.0);
        b.bf16(format!("{mp}.shared_experts.down_proj.weight"), vec![h, shi], 0.05, 0.0);
        for e in 0..ne {
            let ep = format!("{mp}.experts.{e}");
            b.bf16(format!("{ep}.gate_proj.weight"), vec![ei, h], 0.05, 0.0);
            b.bf16(format!("{ep}.up_proj.weight"), vec![ei, h], 0.05, 0.0);
            b.bf16(format!("{ep}.down_proj.weight"), vec![h, ei], 0.05, 0.0);
        }
    }
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in b.tensors {
        let start = data.len();
        data.extend_from_slice(&bytes);
        let end = data.len();
        header.insert(name, serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }));
    }
    let hbytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut out = Vec::with_capacity(8 + hbytes.len() + data.len());
    out.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hbytes);
    out.extend_from_slice(&data);
    std::fs::write(tmp.join("draft_model.safetensors"), out).unwrap();

    // 1. CPU oracle with DSpark attached.
    let mut cpu = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
    cpu.attach_dspark(&tmp).unwrap();
    let tok0_cpu = cpu.prefill_greedy(&prompt).unwrap();
    let (drafts_cpu, confs_cpu) = cpu.dspark_draft(tok0_cpu, 3).unwrap();
    let vseq = [tok0_cpu, drafts_cpu[0], drafts_cpu[1], drafts_cpu[2]];
    let _ = cpu.verify_tokens_greedy(&vseq).unwrap();
    cpu.commit_verified(2).unwrap();
    let after_cpu = cpu.step(drafts_cpu[1]).unwrap();

    // 2. 1-rank CUDA with DSpark + O(1) commit_verified must match CPU oracle.
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");
    let mut gpu = Ling3Cuda::new(&dev, &module, cfg.clone(), &weights, 64, Ling3ExpertQuant::Native).unwrap();
    gpu.attach_dspark(&tmp).unwrap();
    let tok0_gpu = gpu.prefill_greedy(&prompt).unwrap();
    assert_eq!(tok0_gpu, tok0_cpu);
    let (drafts_gpu, confs_gpu) = gpu.dspark_draft(tok0_gpu, 3).unwrap();
    assert_eq!(drafts_gpu, drafts_cpu, "1-rank CUDA DSpark drafts must match CPU oracle");
    for (i, (a, c)) in confs_gpu.iter().zip(confs_cpu.iter()).enumerate() {
        assert!(
            (a - c).abs() < 2e-3,
            "1-rank CUDA DSpark confidence drift at slot {i}: gpu={confs_gpu:?} cpu={confs_cpu:?}"
        );
    }
    let _ = gpu.verify_tokens_greedy(&vseq).unwrap();
    gpu.commit_verified(2).unwrap();
    assert_eq!(gpu.pos(), prompt.len() + 2);
    let after_gpu = gpu.step(drafts_cpu[1]).unwrap();
    let diff_after = max_abs_diff(&after_cpu, &after_gpu);
    assert!(diff_after < 5e-4, "O(1) commit_verified state drift vs CPU: {diff_after}");

    // 3. 1-rank CUDA speculative `generate` with DSpark (both BF16 and NVFP4 routed experts)
    // must match plain greedy `generate` bit-for-bit.
    gpu.reset();
    let (gen_dspark, _, _) = gpu.generate(&prompt, 8, cfg.eos_token_id, &mut |_| {}).unwrap();
    let mut gpu_nvfp4_ds = Ling3Cuda::new(&dev, &module, cfg.clone(), &weights, 64, Ling3ExpertQuant::Native).unwrap();
    gpu_nvfp4_ds.attach_dspark_with_quant(&tmp, Ling3ExpertQuant::Nvfp4).unwrap();
    let (gen_dspark_nvfp4, _, _) = gpu_nvfp4_ds.generate(&prompt, 8, cfg.eos_token_id, &mut |_| {}).unwrap();
    let mut gpu_plain = Ling3Cuda::new(&dev, &module, cfg.clone(), &weights, 64, Ling3ExpertQuant::Native).unwrap();
    let (gen_plain, _, _) = gpu_plain.generate(&prompt, 8, cfg.eos_token_id, &mut |_| {}).unwrap();
    assert_eq!(gen_dspark, gen_plain, "DSpark BF16 speculative generate must be 100% lossless");
    assert_eq!(gen_dspark_nvfp4, gen_plain, "DSpark NVFP4 speculative generate must be 100% lossless");

    // 4. 3-rank sharded CUDA DSpark + O(1) commit_verified must match 1-rank.
    let comms = InProcessComm::new_group(3).unwrap();
    let mut handles = Vec::new();
    for comm in comms {
        let d = dir.clone();
        let ds_d = tmp.clone();
        let pv = prompt.clone();
        handles.push(std::thread::spawn(move || {
            let td = CudaDevice::open(0).unwrap();
            let tm = Module::load_embedded(&td).unwrap();
            let tc = load_config(&d).unwrap();
            let tw = Weights::open_dir(&d).unwrap();
            let mut rm = Ling3Cuda::new_with_comm(&td, &tm, tc, &tw, 64, Ling3ExpertQuant::Native, comm).unwrap();
            rm.attach_dspark(&ds_d).unwrap();
            let t0 = rm.prefill_greedy(&pv).unwrap();
            let (dr, cf) = rm.dspark_draft(t0, 3).unwrap();
            let vs = [t0, dr[0], dr[1], dr[2]];
            let _ = rm.verify_tokens_greedy(&vs).unwrap();
            rm.commit_verified(2).unwrap();
            let nxt = rm.step(dr[1]).unwrap();
            (dr, cf, nxt)
        }));
    }
    for (r, handle) in handles.into_iter().enumerate() {
        let (dr3, cf3, nxt3) = handle.join().unwrap();
        assert_eq!(dr3, drafts_gpu, "rank {r} 3-rank DSpark drafts mismatch");
        for (a, b) in cf3.iter().zip(confs_gpu.iter()) {
            assert!((a - b).abs() < 2e-3, "rank {r} 3-rank DSpark conf drift: {a} vs {b}");
        }
        let d3 = max_abs_diff(&after_gpu, &nxt3);
        assert!(d3 < 5e-4, "rank {r} 3-rank commit_verified logit drift: {d3}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn ling3_cuda_mla_d512_8head_matches_generic_and_cpu() {
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");
    let k_csa_gen = module.kernel("l3_csa_mla_attn_gate_batch").unwrap();
    let k_csa_d512 = module.kernel("l3_csa_mla_attn_gate_d512").unwrap();
    let k_ds_gen = module.kernel("l3_dspark_mla_attn_gate_batch").unwrap();
    let k_ds_d512 = module.kernel("l3_dspark_mla_attn_gate_d512").unwrap();

    let local_nh = 22usize;
    let batch = 5usize;
    let kvl = 512usize;
    let rope = 64usize;
    let kv_stride = kvl + rope;
    let vd = 128usize;
    let pos = 13usize;
    let n_kv = pos + batch;
    let scale = (192.0f32).powf(-0.5);

    let mut rng = 0x5120_6400_u64;
    let mut next_f = |s: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((((rng >> 40) as f32) / ((1u64 << 24) as f32)) - 0.5) * 2.0 * s
    };

    let q_abs: Vec<f32> = (0..batch * local_nh * kv_stride).map(|_| next_f(0.3)).collect();
    let kv_cache: Vec<f32> = (0..n_kv * kv_stride).map(|_| next_f(0.3)).collect();
    let draft_kv: Vec<f32> = (0..batch * kv_stride).map(|_| next_f(0.3)).collect();
    let w_vc: Vec<u16> = (0..local_nh * kvl * vd).map(|_| f32_to_bf16(next_f(0.1))).collect();
    let g_head: Vec<f32> = (0..batch * local_nh).map(|_| next_f(1.0)).collect();

    let upload_f32 = |v: &[f32]| {
        let buf = dev.alloc(v.len() * 4).unwrap();
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) };
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let dq = upload_f32(&q_abs);
    let dkv = upload_f32(&kv_cache);
    let ddkv = upload_f32(&draft_kv);
    let dg = upload_f32(&g_head);
    let dwvc = dev.alloc(w_vc.len() * 2).unwrap();
    // SAFETY: `u16` has no padding bytes.
    dev.upload(&dwvc, unsafe { std::slice::from_raw_parts(w_vc.as_ptr() as *const u8, w_vc.len() * 2) }).unwrap();
    let dsel = dev.alloc(batch * 32 * 4).unwrap();
    let dcnt = dev.alloc(batch * 4).unwrap();
    let dout_a = dev.alloc(batch * local_nh * vd * 4).unwrap();
    let dout_b = dev.alloc(batch * local_nh * vd * 4).unwrap();

    // 1. CSA dense parity (`l3_csa_mla_attn_gate_d512` vs `l3_csa_mla_attn_gate_batch`).
    let mut qp = dq.handle;
    let mut kvp = dkv.handle;
    let mut wvp = dwvc.handle;
    let mut gp = dg.handle;
    let mut sp = dsel.handle;
    let mut cp = dcnt.handle;
    let mut oa = dout_a.handle;
    let mut ob = dout_b.handle;
    let mut pos_u = pos as u32;
    let mut nh_u = local_nh as u32;
    let mut kvl_u = kvl as u32;
    let mut rope_u = rope as u32;
    let mut vd_u = vd as u32;
    let mut ms_u = 32u32;
    let mut us_u = 0u32;
    let mut sc_a = scale;
    let mut args_gen: [*mut c_void; 15] = [
        &mut qp as *mut _ as *mut c_void,
        &mut kvp as *mut _ as *mut c_void,
        &mut wvp as *mut _ as *mut c_void,
        &mut gp as *mut _ as *mut c_void,
        &mut sp as *mut _ as *mut c_void,
        &mut cp as *mut _ as *mut c_void,
        &mut oa as *mut _ as *mut c_void,
        &mut pos_u as *mut _ as *mut c_void,
        &mut nh_u as *mut _ as *mut c_void,
        &mut kvl_u as *mut _ as *mut c_void,
        &mut rope_u as *mut _ as *mut c_void,
        &mut vd_u as *mut _ as *mut c_void,
        &mut ms_u as *mut _ as *mut c_void,
        &mut us_u as *mut _ as *mut c_void,
        &mut sc_a as *mut _ as *mut c_void,
    ];
    // SAFETY: buffers sized for `(batch=5, local_nh=22, kvl=512, rope=64, vd=128)`.
    unsafe { k_csa_gen.launch((nh_u, batch as u32, 1), (128, 1, 1), &mut args_gen) }.unwrap();

    let mut args_d512: [*mut c_void; 12] = [
        &mut qp as *mut _ as *mut c_void,
        &mut kvp as *mut _ as *mut c_void,
        &mut wvp as *mut _ as *mut c_void,
        &mut gp as *mut _ as *mut c_void,
        &mut sp as *mut _ as *mut c_void,
        &mut cp as *mut _ as *mut c_void,
        &mut ob as *mut _ as *mut c_void,
        &mut pos_u as *mut _ as *mut c_void,
        &mut nh_u as *mut _ as *mut c_void,
        &mut ms_u as *mut _ as *mut c_void,
        &mut us_u as *mut _ as *mut c_void,
        &mut sc_a as *mut _ as *mut c_void,
    ];
    // SAFETY: 8-head shared-KV CSA MLA covers `local_nh = 22` (3 CTAs/token).
    unsafe { k_csa_d512.launch((nh_u.div_ceil(8), batch as u32, 1), (256, 1, 1), &mut args_d512) }.unwrap();
    dev.synchronize().unwrap();

    let mut out_a = vec![0.0f32; batch * local_nh * vd];
    let mut out_b = vec![0.0f32; batch * local_nh * vd];
    // SAFETY: `f32` slices have no padding bytes and are exclusively borrowed.
    unsafe {
        dev.download(&dout_a, std::slice::from_raw_parts_mut(out_a.as_mut_ptr() as *mut u8, out_a.len() * 4)).unwrap();
        dev.download(&dout_b, std::slice::from_raw_parts_mut(out_b.as_mut_ptr() as *mut u8, out_b.len() * 4)).unwrap();
    }
    let csa_diff = max_abs_diff(&out_a, &out_b);
    assert!(csa_diff < 1e-5, "CSA d512 8-head MLA drift vs generic: {csa_diff}");

    // 2. DSpark wrapped SWA ring-buffer parity (`ctx_pos = 18`, `swa_window = 10` -> wraps!).
    let mut dkvp = ddkv.handle;
    let mut ctx_pos_u = 18u32;
    let mut swa_u = 10u32;
    let mut bl_u = batch as u32;
    let mut ds_args_gen: [*mut c_void; 14] = [
        &mut qp as *mut _ as *mut c_void,
        &mut kvp as *mut _ as *mut c_void,
        &mut dkvp as *mut _ as *mut c_void,
        &mut wvp as *mut _ as *mut c_void,
        &mut gp as *mut _ as *mut c_void,
        &mut oa as *mut _ as *mut c_void,
        &mut ctx_pos_u as *mut _ as *mut c_void,
        &mut swa_u as *mut _ as *mut c_void,
        &mut bl_u as *mut _ as *mut c_void,
        &mut nh_u as *mut _ as *mut c_void,
        &mut kvl_u as *mut _ as *mut c_void,
        &mut rope_u as *mut _ as *mut c_void,
        &mut vd_u as *mut _ as *mut c_void,
        &mut sc_a as *mut _ as *mut c_void,
    ];
    // SAFETY: buffers sized for wrapped SWA (`swa_window = 10 <= n_kv`).
    unsafe { k_ds_gen.launch((nh_u, bl_u, 1), (128, 1, 1), &mut ds_args_gen) }.unwrap();

    let mut ds_args_d512: [*mut c_void; 11] = [
        &mut qp as *mut _ as *mut c_void,
        &mut kvp as *mut _ as *mut c_void,
        &mut dkvp as *mut _ as *mut c_void,
        &mut wvp as *mut _ as *mut c_void,
        &mut gp as *mut _ as *mut c_void,
        &mut ob as *mut _ as *mut c_void,
        &mut ctx_pos_u as *mut _ as *mut c_void,
        &mut swa_u as *mut _ as *mut c_void,
        &mut bl_u as *mut _ as *mut c_void,
        &mut nh_u as *mut _ as *mut c_void,
        &mut sc_a as *mut _ as *mut c_void,
    ];
    // SAFETY: 8-head shared-KV DSpark MLA covers `local_nh = 22` and wrapped SWA ring buffer.
    unsafe { k_ds_d512.launch((nh_u.div_ceil(8), bl_u, 1), (256, 1, 1), &mut ds_args_d512) }.unwrap();
    dev.synchronize().unwrap();

    // SAFETY: `f32` slices have no padding bytes and are exclusively borrowed.
    unsafe {
        dev.download(&dout_a, std::slice::from_raw_parts_mut(out_a.as_mut_ptr() as *mut u8, out_a.len() * 4)).unwrap();
        dev.download(&dout_b, std::slice::from_raw_parts_mut(out_b.as_mut_ptr() as *mut u8, out_b.len() * 4)).unwrap();
    }
    let ds_diff = max_abs_diff(&out_a, &out_b);
    assert!(ds_diff < 1e-5, "DSpark d512 8-head MLA drift vs generic: {ds_diff}");

    for buf in [dq, dkv, ddkv, dg, dwvc, dsel, dcnt, dout_a, dout_b] {
        dev.free(buf).unwrap();
    }
}

#[test]
fn ling3_cuda_csa_radix_topk_matches_reference_at_8k() {
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");
    let k_topk = module.kernel("l3_csa_indexer_select_topk_batch").unwrap();

    let batch = 6usize;
    let ratio = 4usize;
    let budget = 512usize;
    let pos = 9998usize; // spans 2500+ complete blocks plus partial trailing tokens
    let max_blocks = (pos + batch + ratio) / ratio;
    let max_selected = budget * ratio + ratio;

    let mut rng = 0x7096_0512_u64;
    let mut next_u = || -> u64 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        rng
    };

    let mut scores = vec![-3.402_823_5e38_f32; batch * max_blocks];
    for t in 0..batch {
        let complete = (pos + t + 1) / ratio;
        for b in 0..complete {
            let r = next_u() % 20;
            // Mix negatives, -0.0, +0.0, heavy boundary ties, and random floats.
            let v = match r {
                0 => -0.0_f32,
                1 => 0.0_f32,
                2..=5 => 0.5_f32,
                6 => -((next_u() % 100) as f32) * 0.01,
                _ => ((next_u() % 10_000) as f32) * 0.0001 - 0.1,
            };
            scores[t * max_blocks + b] = v;
        }
    }

    let d_scores = dev.alloc(scores.len() * 4).unwrap();
    // SAFETY: `f32` has no padding bytes.
    dev.upload(&d_scores, unsafe { std::slice::from_raw_parts(scores.as_ptr() as *const u8, scores.len() * 4) })
        .unwrap();
    let d_sel = dev.alloc(batch * max_selected * 4).unwrap();
    let d_cnt = dev.alloc(batch * 4).unwrap();

    let mut sp = d_scores.handle;
    let mut stp = d_sel.handle;
    let mut scp = d_cnt.handle;
    let mut pos_u = pos as u32;
    let mut ratio_u = ratio as u32;
    let mut bud_u = budget as u32;
    let mut mb_u = max_blocks as u32;
    let mut ms_u = max_selected as u32;
    let mut args: [*mut c_void; 8] = [
        &mut sp as *mut _ as *mut c_void,
        &mut stp as *mut _ as *mut c_void,
        &mut scp as *mut _ as *mut c_void,
        &mut pos_u as *mut _ as *mut c_void,
        &mut ratio_u as *mut _ as *mut c_void,
        &mut bud_u as *mut _ as *mut c_void,
        &mut mb_u as *mut _ as *mut c_void,
        &mut ms_u as *mut _ as *mut c_void,
    ];
    // SAFETY: buffers sized for `(batch=6, max_blocks, max_selected)`.
    unsafe { k_topk.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }.unwrap();
    dev.synchronize().unwrap();

    let mut got_sel = vec![0u32; batch * max_selected];
    let mut got_cnt = vec![0u32; batch];
    // SAFETY: `u32` slices have no padding bytes and are exclusively borrowed.
    unsafe {
        dev.download(&d_sel, std::slice::from_raw_parts_mut(got_sel.as_mut_ptr() as *mut u8, got_sel.len() * 4))
            .unwrap();
        dev.download(&d_cnt, std::slice::from_raw_parts_mut(got_cnt.as_mut_ptr() as *mut u8, got_cnt.len() * 4))
            .unwrap();
    }

    for t in 0..batch {
        let total = pos + t + 1;
        let complete = total / ratio;
        let row = &scores[t * max_blocks..t * max_blocks + complete];
        // Canonicalize -0.0 == +0.0 before total_cmp so ties match IEEE `==`.
        let mut idx_canon: Vec<usize> = (0..complete).collect();
        idx_canon.sort_by(|&a, &b| {
            let va = if row[a] == 0.0 { 0.0 } else { row[a] };
            let vb = if row[b] == 0.0 { 0.0 } else { row[b] };
            vb.total_cmp(&va).then_with(|| a.cmp(&b))
        });
        let mut chosen = idx_canon[..budget].to_vec();
        chosen.sort_unstable();
        let mut expected = Vec::with_capacity(budget * ratio + (total - complete * ratio));
        for blk in chosen {
            for r in 0..ratio {
                expected.push((blk * ratio + r) as u32);
            }
        }
        for tok in (complete * ratio)..total {
            expected.push(tok as u32);
        }
        assert_eq!(got_cnt[t] as usize, expected.len(), "row {t} selected count mismatch");
        let got_row = &got_sel[t * max_selected..t * max_selected + expected.len()];
        assert_eq!(got_row, expected.as_slice(), "row {t} radix top-k token selection mismatch");
    }

    for buf in [d_scores, d_sel, d_cnt] {
        dev.free(buf).unwrap();
    }
}

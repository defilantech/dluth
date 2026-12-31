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
    let mut args: [*mut c_void; 15] = [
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
    ];
    // SAFETY: all buffers sized for `(batch=16, nh=4, d=128)`.
    unsafe { kernel.launch((nh_u, 1, 1), (256, 1, 1), &mut args) }.unwrap();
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

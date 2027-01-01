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
use dluth_cuda::ling3::{
    estimate_device_bytes, estimate_device_bytes_with_kv, head_partition, Ling3Cuda, Ling3KvQuant,
};
use dluth_cuda::{CudaDevice, Module};
use dluth_kernels::ling3::kda_recurrent_step;
use dluth_model::comm::{InProcessComm, SingleRankComm};
use dluth_model::ling3::{load_config, Ling3Cpu, Ling3ExpertQuant, Ling3Ops};
use dluth_model::weights::Weights;
use serde_json::Value;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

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
    let mut km_u = 0u32;
    let mut args_gen: [*mut c_void; 16] = [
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
        &mut km_u as *mut _ as *mut c_void,
    ];
    // SAFETY: buffers sized for `(batch=5, local_nh=22, kvl=512, rope=64, vd=128)`.
    unsafe { k_csa_gen.launch((nh_u, batch as u32, 1), (128, 1, 1), &mut args_gen) }.unwrap();

    let mut args_d512: [*mut c_void; 13] = [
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
        &mut km_u as *mut _ as *mut c_void,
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

#[test]
fn ling3_cuda_phase5a_tc_moe_fp8_64x64_and_kda_split4_match_oracles() {
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load embedded kernels cubin");

    let mut rng = 0x5A5A_1234_u64;
    let mut next_f = |s: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((((rng >> 40) as f32) / ((1u64 << 24) as f32)) - 0.5) * 2.0 * s
    };
    let upload_f32 = |v: &[f32]| {
        let buf = dev.alloc(v.len() * 4).unwrap();
        // SAFETY: `f32` has no padding bytes.
        dev.upload(&buf, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
        buf
    };
    let upload_u8 = |v: &[u8]| {
        let buf = dev.alloc(v.len()).unwrap();
        dev.upload(&buf, v).unwrap();
        buf
    };
    let upload_u16 = |v: &[u16]| {
        let buf = dev.alloc(v.len() * 2).unwrap();
        // SAFETY: `u16` has no padding bytes.
        dev.upload(&buf, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 2) }).unwrap();
        buf
    };
    let upload_u32 = |v: &[u32]| {
        let buf = dev.alloc(v.len() * 4).unwrap();
        // SAFETY: `u32` has no padding bytes.
        dev.upload(&buf, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
        buf
    };
    let download_f32 = |buf: &_, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        // SAFETY: `f32` has no padding bytes.
        unsafe { dev.download(buf, std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4)) }.unwrap();
        out
    };

    // 1. `l3_fp8_b128_tc_gemm_64x64` vs `l3_fp8_b128_tc_gemm` (`rows=256, cols=256, batch=70`).
    {
        let (rows, cols, batch) = (256usize, 256usize, 70usize);
        let w: Vec<u8> = (0..rows * cols).map(|_| dluth_core::f32_to_e4m3(next_f(4.0))).collect();
        let ws: Vec<f32> = (0..(rows / 128) * (cols / 128)).map(|_| next_f(0.1).abs() + 0.02).collect();
        let x: Vec<f32> = (0..batch * cols).map(|_| next_f(1.0)).collect();
        let dw = upload_u8(&w);
        let dws = upload_f32(&ws);
        let dx = upload_f32(&x);
        let dxq = dev.alloc(batch * cols).unwrap();
        let dxs = dev.alloc(batch * (cols / 128) * 4).unwrap();
        let dout_a = dev.alloc(batch * rows * 4).unwrap();
        let dout_b = dev.alloc(batch * rows * 4).unwrap();

        let k_q = module.kernel("l3_act_quant_fp8_g128").unwrap();
        let k_32 = module.kernel("l3_fp8_b128_tc_gemm").unwrap();
        let k_64 = module.kernel("l3_fp8_b128_tc_gemm_64x64").unwrap();
        let mut xp = dx.handle;
        let mut xqp = dxq.handle;
        let mut xsp = dxs.handle;
        let mut c_u = cols as u32;
        let mut qa: [*mut c_void; 4] = [
            &mut xp as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `(batch=70, cols=256)`.
        unsafe { k_q.launch((c_u / 128, batch as u32, 1), (32, 1, 1), &mut qa) }.unwrap();

        let mut wp = dw.handle;
        let mut wsp = dws.handle;
        let mut oa = dout_a.handle;
        let mut ob = dout_b.handle;
        let mut r_u = rows as u32;
        let mut b_u = batch as u32;
        let mut a32: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xqp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
        ];
        let mut a64 = a32;
        a64[4] = &mut ob as *mut _ as *mut c_void;
        // SAFETY: `rows=256`, `cols=256`, `batch=70`.
        unsafe {
            k_32.launch((r_u / 32, b_u.div_ceil(16), 1), (64, 1, 1), &mut a32).unwrap();
            k_64.launch((r_u / 64, b_u.div_ceil(64), 1), (128, 1, 1), &mut a64).unwrap();
        }
        dev.synchronize().unwrap();
        let d = max_abs_diff(&download_f32(&dout_a, batch * rows), &download_f32(&dout_b, batch * rows));
        assert!(d < 1e-5, "fp8 64x64 TC drift vs 32x16: {d}");
        for b in [dw, dws, dx, dxq, dxs, dout_a, dout_b] {
            dev.free(b).unwrap();
        }
    }

    // 2. `l3_fp8_b2d_gate_up_swiglu_tile8` vs `l3_fp8_b2d_gate_up_swiglu_batch` (`batch=6, limit=10.0`).
    {
        let (rows, cols, batch) = (128usize, 256usize, 6usize);
        let gw: Vec<u8> = (0..rows * cols).map(|_| dluth_core::f32_to_e4m3(next_f(4.0))).collect();
        let uw: Vec<u8> = (0..rows * cols).map(|_| dluth_core::f32_to_e4m3(next_f(4.0))).collect();
        let gs: Vec<f32> = (0..(rows / 128) * (cols / 128)).map(|_| next_f(0.1).abs() + 0.05).collect();
        let us: Vec<f32> = (0..(rows / 128) * (cols / 128)).map(|_| next_f(0.1).abs() + 0.05).collect();
        let x: Vec<f32> = (0..batch * cols).map(|_| next_f(1.5)).collect();
        let (dgw, dgs, duw, dus, dx) =
            (upload_u8(&gw), upload_f32(&gs), upload_u8(&uw), upload_f32(&us), upload_f32(&x));
        let dout_a = dev.alloc(batch * rows * 4).unwrap();
        let dout_b = dev.alloc(batch * rows * 4).unwrap();

        let k_ref = module.kernel("l3_fp8_b2d_gate_up_swiglu_batch").unwrap();
        let k_t8 = module.kernel("l3_fp8_b2d_gate_up_swiglu_tile8").unwrap();
        let (mut gwp, mut gsp, mut uwp, mut usp, mut xp) = (dgw.handle, dgs.handle, duw.handle, dus.handle, dx.handle);
        let (mut oa, mut ob) = (dout_a.handle, dout_b.handle);
        let (mut r_u, mut c_u, mut br_u, mut bc_u, mut b_u) = (rows as u32, cols as u32, 128u32, 128u32, batch as u32);
        let mut lim = 10.0f32;
        let mut ar: [*mut c_void; 11] = [
            &mut gwp as *mut _ as *mut c_void,
            &mut gsp as *mut _ as *mut c_void,
            &mut uwp as *mut _ as *mut c_void,
            &mut usp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut oa as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
            &mut br_u as *mut _ as *mut c_void,
            &mut bc_u as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        let mut at: [*mut c_void; 12] = [
            &mut gwp as *mut _ as *mut c_void,
            &mut gsp as *mut _ as *mut c_void,
            &mut uwp as *mut _ as *mut c_void,
            &mut usp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut ob as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
            &mut br_u as *mut _ as *mut c_void,
            &mut bc_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `(rows=128, cols=256, batch=6)`.
        unsafe {
            k_ref.launch((r_u.div_ceil(4), b_u, 1), (128, 1, 1), &mut ar).unwrap();
            k_t8.launch((r_u.div_ceil(4), b_u.div_ceil(8), 1), (128, 1, 1), &mut at).unwrap();
        }
        dev.synchronize().unwrap();
        let ra = download_f32(&dout_a, batch * rows);
        let rb = download_f32(&dout_b, batch * rows);
        let rel = ra.iter().zip(rb.iter()).map(|(a, b)| (a - b).abs() / a.abs().max(1.0)).fold(0.0f32, f32::max);
        assert!(rel < 1e-5, "fp8 gate_up_swiglu tile8 relative drift: {rel}");
        for b in [dgw, dgs, duw, dus, dx, dout_a, dout_b] {
            dev.free(b).unwrap();
        }
    }

    // 3. `l3_kda_prep_d128` + `l3_kda_recurrent_d128_split4` + `l3_kda_post_d128` vs `l3_kda_recurrent_d128_batch`.
    {
        let (nh, d_dim, batch) = (4usize, 128usize, 16usize);
        let q: Vec<f32> = (0..batch * nh * d_dim).map(|_| next_f(0.5)).collect();
        let k: Vec<f32> = (0..batch * nh * d_dim).map(|_| next_f(0.5)).collect();
        let v: Vec<f32> = (0..batch * nh * d_dim).map(|_| next_f(0.5)).collect();
        let f: Vec<f32> = (0..batch * nh * d_dim).map(|_| next_f(1.0)).collect();
        let b_raw: Vec<f32> = (0..batch * nh).map(|_| next_f(1.0)).collect();
        let g: Vec<f32> = (0..batch * nh * d_dim).map(|_| next_f(1.0)).collect();
        let a_log: Vec<f32> = (0..nh).map(|_| next_f(0.5)).collect();
        let dt_bias: Vec<f32> = (0..nh * d_dim).map(|_| next_f(0.5)).collect();
        let o_norm: Vec<u16> = (0..d_dim).map(|_| f32_to_bf16(1.0 + next_f(0.1))).collect();
        let state0: Vec<f32> = (0..nh * d_dim * d_dim).map(|_| next_f(0.2)).collect();

        let (dq1, dk1, dv, df1, db1, dg, dal, ddt, don) = (
            upload_f32(&q),
            upload_f32(&k),
            upload_f32(&v),
            upload_f32(&f),
            upload_f32(&b_raw),
            upload_f32(&g),
            upload_f32(&a_log),
            upload_f32(&dt_bias),
            upload_u16(&o_norm),
        );
        let (dq2, dk2, df2, db2) = (upload_f32(&q), upload_f32(&k), upload_f32(&f), upload_f32(&b_raw));
        let (dst1, dst2) = (upload_f32(&state0), upload_f32(&state0));
        let dout1 = dev.alloc(batch * nh * d_dim * 4).unwrap();
        let dout2 = dev.alloc(batch * nh * d_dim * 4).unwrap();
        let dsnap1 = dev.alloc(batch * nh * d_dim * d_dim * 4).unwrap();
        let dsnap2 = dev.alloc(batch * nh * d_dim * d_dim * 4).unwrap();

        let k_ref = module.kernel("l3_kda_recurrent_d128_batch").unwrap();
        let k_prep = module.kernel("l3_kda_prep_d128").unwrap();
        let k_sp4 = module.kernel("l3_kda_recurrent_d128_split4").unwrap();
        let k_post = module.kernel("l3_kda_post_d128").unwrap();

        let (mut qp1, mut kp1, mut vp, mut fp1, mut bp1, mut gp, mut alp, mut dtp, mut onp) =
            (dq1.handle, dk1.handle, dv.handle, df1.handle, db1.handle, dg.handle, dal.handle, ddt.handle, don.handle);
        let (mut st1, mut o1, mut sn1) = (dst1.handle, dout1.handle, dsnap1.handle);
        let (mut b_u, mut nh_u, mut lb, mut eps) = (batch as u32, nh as u32, -5.0f32, 1e-6f32);
        let mut aref: [*mut c_void; 16] = [
            &mut qp1 as *mut _ as *mut c_void,
            &mut kp1 as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut fp1 as *mut _ as *mut c_void,
            &mut bp1 as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void,
            &mut dtp as *mut _ as *mut c_void,
            &mut onp as *mut _ as *mut c_void,
            &mut st1 as *mut _ as *mut c_void,
            &mut o1 as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
            &mut sn1 as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `(nh=4, d=128, batch=16)`.
        unsafe { k_ref.launch((nh_u, 1, 1), (512, 1, 1), &mut aref) }.unwrap();

        let (mut qp2, mut kp2, mut fp2, mut bp2) = (dq2.handle, dk2.handle, df2.handle, db2.handle);
        let (mut st2, mut o2, mut sn2) = (dst2.handle, dout2.handle, dsnap2.handle);
        let mut ap: [*mut c_void; 8] = [
            &mut qp2 as *mut _ as *mut c_void,
            &mut kp2 as *mut _ as *mut c_void,
            &mut fp2 as *mut _ as *mut c_void,
            &mut bp2 as *mut _ as *mut c_void,
            &mut alp as *mut _ as *mut c_void,
            &mut dtp as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut lb as *mut _ as *mut c_void,
        ];
        let mut ar: [*mut c_void; 10] = [
            &mut qp2 as *mut _ as *mut c_void,
            &mut kp2 as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut fp2 as *mut _ as *mut c_void,
            &mut bp2 as *mut _ as *mut c_void,
            &mut st2 as *mut _ as *mut c_void,
            &mut o2 as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut sn2 as *mut _ as *mut c_void,
        ];
        let mut ao: [*mut c_void; 5] = [
            &mut o2 as *mut _ as *mut c_void,
            &mut gp as *mut _ as *mut c_void,
            &mut onp as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `(nh=4, d=128, batch=16)`.
        unsafe {
            k_prep.launch((nh_u, b_u, 1), (128, 1, 1), &mut ap).unwrap();
            k_sp4.launch((nh_u, 4, 1), (128, 1, 1), &mut ar).unwrap();
            k_post.launch((nh_u, b_u, 1), (128, 1, 1), &mut ao).unwrap();
        }
        dev.synchronize().unwrap();
        let d_out = max_abs_diff(&download_f32(&dout1, batch * nh * d_dim), &download_f32(&dout2, batch * nh * d_dim));
        let d_st = max_abs_diff(&download_f32(&dst1, nh * d_dim * d_dim), &download_f32(&dst2, nh * d_dim * d_dim));
        let d_sn = max_abs_diff(
            &download_f32(&dsnap1, batch * nh * d_dim * d_dim),
            &download_f32(&dsnap2, batch * nh * d_dim * d_dim),
        );
        assert!(d_out < 1e-5 && d_st < 1e-5 && d_sn < 1e-5, "KDA split4 drift: out={d_out} st={d_st} sn={d_sn}");
        for b in
            [dq1, dk1, dv, df1, db1, dg, dal, ddt, don, dq2, dk2, df2, db2, dst1, dst2, dout1, dout2, dsnap1, dsnap2]
        {
            dev.free(b).unwrap();
        }
    }

    // 4. Blackwell `m16n8k64` NVFP4 Tensor Core MoE (`batch=72, h=256, ei=256, top_k=4, local_exps=6`)
    //    vs grouped scalar NVFP4 MoE oracle (including SwiGLU clamping `limit = 10.0`), covering both
    //    the K=64 fallback and the full-cacheline K=256 kernels.
    {
        let (batch, h, ei, tk, n_exp, le_start, le_cnt) =
            (72usize, 256usize, 256usize, 4usize, 12usize, 3usize, 6usize);
        let total_slots = batch * tk;
        let x: Vec<f32> = (0..batch * h).map(|_| next_f(0.8)).collect();
        let mut eids = Vec::with_capacity(total_slots);
        let mut ewts = Vec::with_capacity(total_slots);
        for t in 0..batch {
            for s in 0..tk {
                eids.push(((t * 5 + s * 3) % n_exp) as u32);
                ewts.push(0.15 + 0.1 * (s as f32));
            }
        }
        let mut crng = 0xC0DE_5A5A_u64;
        let mut mk_codes = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    crng = crng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let lo = ((crng >> 32) & 0xf) as u8;
                    crng = crng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let hi = ((crng >> 32) & 0xf) as u8;
                    (hi << 4) | lo
                })
                .collect()
        };
        let gc = mk_codes(le_cnt * ei * (h / 2));
        let gs: Vec<u8> =
            (0..le_cnt * ei * (h / 16)).map(|_| dluth_core::f32_to_e4m3(next_f(1.0).abs() + 0.25) & 0x7f).collect();
        let gf: Vec<f32> = (0..le_cnt).map(|_| 0.04 + next_f(0.01).abs()).collect();
        let uc = mk_codes(le_cnt * ei * (h / 2));
        let us: Vec<u8> =
            (0..le_cnt * ei * (h / 16)).map(|_| dluth_core::f32_to_e4m3(next_f(1.0).abs() + 0.25) & 0x7f).collect();
        let uf: Vec<f32> = (0..le_cnt).map(|_| 0.04 + next_f(0.01).abs()).collect();
        let dc = mk_codes(le_cnt * h * (ei / 2));
        let ds: Vec<u8> =
            (0..le_cnt * h * (ei / 16)).map(|_| dluth_core::f32_to_e4m3(next_f(1.0).abs() + 0.25) & 0x7f).collect();
        let df: Vec<f32> = (0..le_cnt).map(|_| 0.04 + next_f(0.01).abs()).collect();

        let (dgc, dgs, dgf, duc, dus, duf, ddc, dds, ddf) = (
            upload_u8(&gc),
            upload_u8(&gs),
            upload_f32(&gf),
            upload_u8(&uc),
            upload_u8(&us),
            upload_f32(&uf),
            upload_u8(&dc),
            upload_u8(&ds),
            upload_f32(&df),
        );
        let (dx, dids, dwts) = (upload_f32(&x), upload_u32(&eids), upload_f32(&ewts));
        let dact_ref = dev.alloc(total_slots * ei * 4).unwrap();
        let dslots = dev.alloc(total_slots * h * 4).unwrap();
        let dmeta = dev.alloc(total_slots * 2 * 4).unwrap();
        let dtoks = dev.alloc(total_slots * 8 * 4).unwrap();
        let dtslots = dev.alloc(total_slots * 8 * 4).unwrap();
        let dnt = dev.alloc(4).unwrap();
        let dout_ref = upload_f32(&vec![0.0f32; batch * h]);
        let dout_tc = upload_f32(&vec![0.0f32; batch * h]);

        // Reference grouped scalar path.
        let mut idp = dids.handle;
        let mut wtp = dwts.handle;
        let mut tmp = dmeta.handle;
        let mut ttp = dtoks.handle;
        let mut tsp = dtslots.handle;
        let mut ntp = dnt.handle;
        let (mut b_u, mut tk_u, mut ls_u, mut lc_u) = (batch as u32, tk as u32, le_start as u32, le_cnt as u32);
        let (mut ei_u, mut h_u, mut lim) = (ei as u32, h as u32, 10.0f32);
        let mut b_args: [*mut c_void; 9] = [
            &mut idp as *mut _ as *mut c_void,
            &mut tmp as *mut _ as *mut c_void,
            &mut ttp as *mut _ as *mut c_void,
            &mut tsp as *mut _ as *mut c_void,
            &mut ntp as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut tk_u as *mut _ as *mut c_void,
            &mut ls_u as *mut _ as *mut c_void,
            &mut lc_u as *mut _ as *mut c_void,
        ];
        let max_tiles = total_slots as u32;
        let (mut gcp, mut gsp, mut gfp) = (dgc.handle, dgs.handle, dgf.handle);
        let (mut ucp, mut usp, mut ufp) = (duc.handle, dus.handle, duf.handle);
        let (mut dcp, mut dsp, mut dfp) = (ddc.handle, dds.handle, ddf.handle);
        let (mut xp, mut actp, mut slp, mut orp) = (dx.handle, dact_ref.handle, dslots.handle, dout_ref.handle);
        let mut g1: [*mut c_void; 16] = [
            &mut gcp as *mut _ as *mut c_void,
            &mut gsp as *mut _ as *mut c_void,
            &mut gfp as *mut _ as *mut c_void,
            &mut ucp as *mut _ as *mut c_void,
            &mut usp as *mut _ as *mut c_void,
            &mut ufp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut tmp as *mut _ as *mut c_void,
            &mut ttp as *mut _ as *mut c_void,
            &mut tsp as *mut _ as *mut c_void,
            &mut ntp as *mut _ as *mut c_void,
            &mut actp as *mut _ as *mut c_void,
            &mut ei_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
            &mut tk_u as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        let mut g2: [*mut c_void; 13] = [
            &mut dcp as *mut _ as *mut c_void,
            &mut dsp as *mut _ as *mut c_void,
            &mut dfp as *mut _ as *mut c_void,
            &mut actp as *mut _ as *mut c_void,
            &mut wtp as *mut _ as *mut c_void,
            &mut tmp as *mut _ as *mut c_void,
            &mut ttp as *mut _ as *mut c_void,
            &mut tsp as *mut _ as *mut c_void,
            &mut ntp as *mut _ as *mut c_void,
            &mut slp as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
            &mut ei_u as *mut _ as *mut c_void,
            &mut tk_u as *mut _ as *mut c_void,
        ];
        let mut gr: [*mut c_void; 7] = [
            &mut slp as *mut _ as *mut c_void,
            &mut idp as *mut _ as *mut c_void,
            &mut orp as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
            &mut tk_u as *mut _ as *mut c_void,
            &mut ls_u as *mut _ as *mut c_void,
            &mut lc_u as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `(batch=72, h=256, ei=128, tk=4)`.
        unsafe {
            module.kernel("l3_moe_build_tiles").unwrap().launch((1, 1, 1), (256, 1, 1), &mut b_args).unwrap();
            module
                .kernel("l3_moe_nvfp4_grouped_gate_up_swiglu")
                .unwrap()
                .launch((ei_u.div_ceil(8), max_tiles, 1), (128, 1, 1), &mut g1)
                .unwrap();
            module
                .kernel("l3_moe_nvfp4_grouped_down_slots")
                .unwrap()
                .launch((h_u.div_ceil(8), max_tiles, 1), (128, 1, 1), &mut g2)
                .unwrap();
            module
                .kernel("l3_moe_reduce_slots_accum")
                .unwrap()
                .launch((h_u.div_ceil(256), b_u, 1), (256, 1, 1), &mut gr)
                .unwrap();
        }

        // Blackwell `m16n8k64` NVFP4 Tensor Core MoE path.
        let max_jobs = (le_cnt + total_slots / 64).max(1);
        let djobs = dev.alloc(max_jobs * 130 * 4).unwrap();
        let dlt = dev.alloc(total_slots * 4).unwrap();
        let dlw = dev.alloc(total_slots * 4).unwrap();
        let dnj = dev.alloc(4).unwrap();
        let dlh = dev.alloc(4).unwrap();
        let dact_tc = dev.alloc(total_slots * ei * 4).unwrap();
        let dxc = dev.alloc(3 * batch * (h / 2)).unwrap();
        let dxs = dev.alloc(3 * batch * (h / 16)).unwrap();
        let dxg = dev.alloc(batch * 2 * 4).unwrap();
        let dac = dev.alloc(3 * total_slots * (ei / 2)).unwrap();
        let das = dev.alloc(3 * total_slots * (ei / 16)).unwrap();
        let dag = dev.alloc(total_slots * 2 * 4).unwrap();

        let (mut jbp, mut ltp, mut lwp, mut njp, mut lhp) =
            (djobs.handle, dlt.handle, dlw.handle, dnj.handle, dlh.handle);
        let (mut xcp, mut xsp, mut xgp) = (dxc.handle, dxs.handle, dxg.handle);
        let (mut acp, mut asp, mut agp) = (dac.handle, das.handle, dag.handle);
        let (mut atcp, mut otcp) = (dact_tc.handle, dout_tc.handle);
        let mut null_u32: u64 = 0;
        let mut ts_u = total_slots as u32;
        let mut bj: [*mut c_void; 11] = [
            &mut idp as *mut _ as *mut c_void,
            &mut wtp as *mut _ as *mut c_void,
            &mut jbp as *mut _ as *mut c_void,
            &mut ltp as *mut _ as *mut c_void,
            &mut lwp as *mut _ as *mut c_void,
            &mut njp as *mut _ as *mut c_void,
            &mut lhp as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut tk_u as *mut _ as *mut c_void,
            &mut ls_u as *mut _ as *mut c_void,
            &mut lc_u as *mut _ as *mut c_void,
        ];
        let mut qx: [*mut c_void; 7] = [
            &mut xp as *mut _ as *mut c_void,
            &mut xcp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut xgp as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut null_u32 as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
        ];
        let mut tc1: [*mut c_void; 16] = [
            &mut gcp as *mut _ as *mut c_void,
            &mut gsp as *mut _ as *mut c_void,
            &mut gfp as *mut _ as *mut c_void,
            &mut ucp as *mut _ as *mut c_void,
            &mut usp as *mut _ as *mut c_void,
            &mut ufp as *mut _ as *mut c_void,
            &mut xcp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut xgp as *mut _ as *mut c_void,
            &mut jbp as *mut _ as *mut c_void,
            &mut njp as *mut _ as *mut c_void,
            &mut atcp as *mut _ as *mut c_void,
            &mut ei_u as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        let mut qa: [*mut c_void; 7] = [
            &mut atcp as *mut _ as *mut c_void,
            &mut acp as *mut _ as *mut c_void,
            &mut asp as *mut _ as *mut c_void,
            &mut agp as *mut _ as *mut c_void,
            &mut ts_u as *mut _ as *mut c_void,
            &mut lhp as *mut _ as *mut c_void,
            &mut ei_u as *mut _ as *mut c_void,
        ];
        let mut tc2: [*mut c_void; 14] = [
            &mut dcp as *mut _ as *mut c_void,
            &mut dsp as *mut _ as *mut c_void,
            &mut dfp as *mut _ as *mut c_void,
            &mut acp as *mut _ as *mut c_void,
            &mut asp as *mut _ as *mut c_void,
            &mut agp as *mut _ as *mut c_void,
            &mut jbp as *mut _ as *mut c_void,
            &mut ltp as *mut _ as *mut c_void,
            &mut lwp as *mut _ as *mut c_void,
            &mut njp as *mut _ as *mut c_void,
            &mut otcp as *mut _ as *mut c_void,
            &mut h_u as *mut _ as *mut c_void,
            &mut ei_u as *mut _ as *mut c_void,
            &mut ts_u as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `(batch=72, h=256, ei=128, tk=4)`.
        unsafe {
            module.kernel("l3_moe_build_jobs64").unwrap().launch((1, 1, 1), (256, 1, 1), &mut bj).unwrap();
            module.kernel("l3_nvfp4_quantize_acts_3p").unwrap().launch((b_u, 1, 1), (32, 1, 1), &mut qx).unwrap();
            module
                .kernel("l3_moe_nvfp4_tc_gate_up_swiglu")
                .unwrap()
                .launch(((max_jobs * (ei / 64)) as u32, 1, 1), (256, 1, 1), &mut tc1)
                .unwrap();
            module.kernel("l3_nvfp4_quantize_acts_3p").unwrap().launch((ts_u, 1, 1), (32, 1, 1), &mut qa).unwrap();
            module
                .kernel("l3_moe_nvfp4_tc_down_accum")
                .unwrap()
                .launch(((max_jobs * (h / 64)) as u32, 1, 1), (128, 1, 1), &mut tc2)
                .unwrap();
        }
        dev.synchronize().unwrap();
        let ref_v = download_f32(&dout_ref, batch * h);
        let tc_v = download_f32(&dout_tc, batch * h);
        let d = max_abs_diff(&ref_v, &tc_v);
        assert!(d < 5e-3, "Blackwell NVFP4 TC MoE (K=64) drift vs grouped scalar oracle: {d}");

        // Full-cacheline K=256 NVFP4 TC MoE path (`h=256, ei=256`).
        let dout_k256 = upload_f32(&vec![0.0f32; batch * h]);
        let mut ok256p = dout_k256.handle;
        let mut tc2_k256 = tc2;
        tc2_k256[10] = &mut ok256p as *mut _ as *mut c_void;
        // SAFETY: `h=256, ei=256` are multiples of 256 and all buffers match `(batch=72, h=256, ei=256, tk=4)`.
        unsafe {
            module
                .kernel("l3_moe_nvfp4_tc_gate_up_swiglu_k256")
                .unwrap()
                .launch(((max_jobs * (ei / 32)) as u32, 1, 1), (128, 1, 1), &mut tc1)
                .unwrap();
            module.kernel("l3_nvfp4_quantize_acts_3p").unwrap().launch((ts_u, 1, 1), (32, 1, 1), &mut qa).unwrap();
            module
                .kernel("l3_moe_nvfp4_tc_down_accum_k256")
                .unwrap()
                .launch(((max_jobs * (h / 64)) as u32, 1, 1), (128, 1, 1), &mut tc2_k256)
                .unwrap();
        }
        dev.synchronize().unwrap();
        let k256_v = download_f32(&dout_k256, batch * h);
        let d256 = max_abs_diff(&ref_v, &k256_v);
        assert!(d256 < 5e-3, "Blackwell NVFP4 TC MoE (K=256) drift vs grouped scalar oracle: {d256}");

        for b in [
            dgc, dgs, dgf, duc, dus, duf, ddc, dds, ddf, dx, dids, dwts, dact_ref, dslots, dmeta, dtoks, dtslots, dnt,
            dout_ref, dout_tc, dout_k256, djobs, dlt, dlw, dnj, dlh, dact_tc, dxc, dxs, dxg, dac, das, dag,
        ] {
            dev.free(b).unwrap();
        }
    }
}

#[test]
fn ling3_cuda_phase5b_vision_encoder_and_multimodal_mrope_match_cpu() {
    use dluth_core::f32_to_bf16;
    use dluth_cuda::vision::CudaQwen4Vision;
    use dluth_kernels::vision::GridThw;
    use dluth_model::comm::{Comm, InProcessComm};
    use dluth_model::ling3::{Ling3Cpu, Ling3ExpertQuant, Ling3Ops, Ling3Vision, Ling3VisionConfig};
    use dluth_model::weights::Weights;
    use std::sync::Arc;

    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).unwrap();

    // 1. Build a synthetic Ling-3.3 vision safetensors file with real Blackwell `head_dim = 72`
    //    (`hidden_size = 144, num_heads = 2, intermediate_size = 256, depth = 2`) so we exercise
    //    BOTH Blackwell BF16 Tensor Core GEMMs and `vision_attend_seg_tc_d72` FlashAttention.
    let src_dir = fixture_dir();
    let dir = std::env::temp_dir().join(format!("dluth_tiny_ling3_mm_cuda_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(src_dir.join("model.safetensors"), dir.join("model.safetensors")).unwrap();
    std::fs::copy(src_dir.join("tokenizer.json"), dir.join("tokenizer.json")).unwrap();
    {
        let mut cj: serde_json::Value =
            serde_json::from_slice(&std::fs::read(src_dir.join("config.json")).unwrap()).unwrap();
        let obj = cj.as_object_mut().unwrap();
        obj.insert("image_token_id".into(), serde_json::json!(240));
        obj.insert("video_token_id".into(), serde_json::json!(241));
        obj.insert("vision_start_token_id".into(), serde_json::json!(242));
        obj.insert("vision_end_token_id".into(), serde_json::json!(243));
        obj.insert("video_start_token_id".into(), serde_json::json!(244));
        obj.insert("video_end_token_id".into(), serde_json::json!(245));
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cj).unwrap()).unwrap();
    }
    let mut cfg = dluth_model::ling3::load_config(&dir).unwrap();
    let vcfg = Ling3VisionConfig {
        depth: 2,
        hidden_size: 144,
        intermediate_size: 256,
        num_heads: 2,
        in_channels: 3,
        patch_size: 4,
        spatial_merge_size: 2,
        temporal_patch_size: 2,
        num_position_embeddings: 16,
        out_hidden_size: 576,
    };
    cfg.vision = Some(vcfg);

    let mut rng = 0x5151_5B5B_u64;
    let mut next_bf16 = |n: usize, scale: f32| -> Vec<u8> {
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let f = (((rng >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale;
            out.extend_from_slice(&f32_to_bf16(f).to_le_bytes());
        }
        out
    };
    let patch_dim = vcfg.in_channels * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size;
    let vh = vcfg.hidden_size;
    let vi = vcfg.intermediate_size;
    let merged = vcfg.out_hidden_size;
    let th = cfg.hidden_size;

    let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut add = |name: String, shape: Vec<usize>, scale: f32| {
        let n: usize = shape.iter().product();
        tensors.push((name, shape, next_bf16(n, scale)));
    };
    add("model.visual.patch_embed.proj.weight".into(), vec![vh, 3, 2, 4, 4], 0.08);
    add("model.visual.patch_embed.proj.bias".into(), vec![vh], 0.02);
    add("model.visual.pos_embed.weight".into(), vec![vcfg.num_position_embeddings, vh], 0.05);
    for b in 0..vcfg.depth {
        let p = format!("model.visual.blocks.{b}");
        add(format!("{p}.norm1.weight"), vec![vh], 0.5);
        add(format!("{p}.norm1.bias"), vec![vh], 0.02);
        add(format!("{p}.attn.qkv.weight"), vec![3 * vh, vh], 0.06);
        add(format!("{p}.attn.qkv.bias"), vec![3 * vh], 0.02);
        add(format!("{p}.attn.proj.weight"), vec![vh, vh], 0.06);
        add(format!("{p}.attn.proj.bias"), vec![vh], 0.02);
        add(format!("{p}.norm2.weight"), vec![vh], 0.5);
        add(format!("{p}.norm2.bias"), vec![vh], 0.02);
        add(format!("{p}.mlp.linear_fc1.weight"), vec![vi, vh], 0.06);
        add(format!("{p}.mlp.linear_fc1.bias"), vec![vi], 0.02);
        add(format!("{p}.mlp.linear_fc2.weight"), vec![vh, vi], 0.06);
        add(format!("{p}.mlp.linear_fc2.bias"), vec![vh], 0.02);
    }
    add("model.visual.merger.norm.weight".into(), vec![vh], 0.5);
    add("model.visual.merger.norm.bias".into(), vec![vh], 0.02);
    add("linear_proj.0.weight".into(), vec![th, merged], 0.05);
    add("linear_proj.0.bias".into(), vec![th], 0.02);
    add("linear_proj.2.weight".into(), vec![th, th], 0.05);
    add("linear_proj.2.bias".into(), vec![th], 0.02);

    // Write minimal valid safetensors file to `/tmp`.
    let tmp_path = std::env::temp_dir().join(format!("dluth_ling3_vis_test_{}.safetensors", std::process::id()));
    {
        let mut header_map = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, shape, bytes) in &tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header_map.insert(
                name.clone(),
                serde_json::json!({
                    "dtype": "BF16",
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut blob = Vec::with_capacity(8 + header_bytes.len() + data.len());
        blob.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        blob.extend_from_slice(&header_bytes);
        blob.extend_from_slice(&data);
        std::fs::write(&tmp_path, blob).unwrap();
    }
    let vw = Weights::open_file(&tmp_path).unwrap();
    let cpu_vis = Ling3Vision::load(&cfg, &vw).unwrap();
    let cuda_vis = CudaQwen4Vision::load_ling3(&dev, &module, &cfg, &vw).unwrap();
    let _ = std::fs::remove_file(&tmp_path);

    let grids = vec![GridThw { t: 1, h: 4, w: 4 }, GridThw { t: 2, h: 4, w: 4 }];
    let total_patches: usize = grids.iter().map(|g| g.t * g.h * g.w).sum();
    let patches: Vec<f32> = (0..total_patches * patch_dim).map(|i| ((i as f32) * 0.07).sin() * 0.5).collect();
    let cpu_emb = cpu_vis.encode(&patches, &grids).unwrap();
    let cuda_emb = cuda_vis.encode(&patches, &grids).unwrap();
    assert_eq!(cpu_emb.len(), cuda_emb.len());
    let vis_diff = max_abs_diff(&cpu_emb, &cuda_emb);
    assert!(vis_diff < 5e-3, "Ling-3.3 CUDA vision (d72 TC) drift vs CPU: {vis_diff}");

    // 2. Verify `Ling3Cuda::prefill_multimodal` + follow-up `step` + `snapshot`/`restore` against
    //    `Ling3Cpu::prefill_multimodal` with non-trivial 3D interleaved mRoPE (1-rank and 3-rank).
    let img_tok = cfg.image_token_id.unwrap();
    let vs = cfg.vision_start_token_id.unwrap();
    let ve = cfg.vision_end_token_id.unwrap();
    let tokens = vec![1u32, 2, vs, img_tok, img_tok, img_tok, img_tok, ve, 7, 8, 9, 10];
    let vis_tokens = &cpu_emb[..4 * th];
    let rope_positions = vec![
        [0, 0, 0],
        [1, 1, 1],
        [2, 2, 2],
        [3, 3, 3],
        [3, 3, 4],
        [3, 4, 3],
        [3, 4, 4],
        [5, 5, 5],
        [6, 6, 6],
        [7, 7, 7],
        [8, 8, 8],
        [9, 9, 9],
    ];

    let mut cpu = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
    let cpu_l0 = cpu.prefill_multimodal(&tokens, vis_tokens, &rope_positions, true).unwrap();
    let cpu_snap = cpu.snapshot().unwrap();
    let cpu_l1 = cpu.step(11).unwrap();
    let cpu_l2 = cpu.step(12).unwrap();

    // Single-rank CUDA parity.
    let mut gpu = Ling3Cuda::load(&dev, &module, &dir, 64, Ling3ExpertQuant::Native).unwrap();
    let gpu_l0 = gpu.prefill_multimodal(&tokens, vis_tokens, &rope_positions, true).unwrap();
    assert_eq!(gpu.rope_pos(), cpu_snap.rope_pos);
    let gpu_snap = gpu.snapshot().unwrap();
    assert_eq!(gpu_snap.rope_pos, cpu_snap.rope_pos);
    let gpu_l1 = gpu.step(11).unwrap();
    let gpu_l2 = gpu.step(12).unwrap();
    assert_eq!(gpu.rope_pos(), cpu.rope_pos());
    assert!(max_abs_diff(&cpu_l0, &gpu_l0) < 1e-3, "GPU multimodal prefill drift: {}", max_abs_diff(&cpu_l0, &gpu_l0));
    assert!(max_abs_diff(&cpu_l1, &gpu_l1) < 1e-3, "GPU post-vision step 1 drift: {}", max_abs_diff(&cpu_l1, &gpu_l1));
    assert!(max_abs_diff(&cpu_l2, &gpu_l2) < 1e-3, "GPU post-vision step 2 drift: {}", max_abs_diff(&cpu_l2, &gpu_l2));

    // Snapshot restore preserves `rope_pos` and reproduces post-vision step identically.
    gpu.restore(&gpu_snap).unwrap();
    assert_eq!(gpu.rope_pos(), cpu_snap.rope_pos);
    let gpu_l1_restored = gpu.step(11).unwrap();
    assert!(
        max_abs_diff(&gpu_l1, &gpu_l1_restored) < 1e-5,
        "GPU restore after multimodal drift: {}",
        max_abs_diff(&gpu_l1, &gpu_l1_restored)
    );

    // 3-rank distributed CUDA multimodal parity (each thread opens its own CUDA context).
    let comms = InProcessComm::new_group(3).unwrap();
    let handles: Vec<_> = (0..3)
        .map(|r| {
            let c: Arc<dyn Comm> = comms[r].clone();
            let dir_r = dir.clone();
            let toks = tokens.clone();
            let vt = vis_tokens.to_vec();
            let rp = rope_positions.clone();
            std::thread::spawn(move || {
                let dev_r = CudaDevice::open(0).unwrap();
                let mod_r = Module::load_embedded(&dev_r).unwrap();
                let cfg_r = load_config(&dir_r).unwrap();
                let w_r = Weights::open_dir(&dir_r).unwrap();
                let mut m =
                    Ling3Cuda::new_with_comm(&dev_r, &mod_r, cfg_r, &w_r, 64, Ling3ExpertQuant::Native, c).unwrap();
                let l0 = m.prefill_multimodal(&toks, &vt, &rp, true).unwrap();
                let l1 = m.step(11).unwrap();
                (l0, l1)
            })
        })
        .collect();
    let results: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
    assert!(
        max_abs_diff(&cpu_l0, &results[0].0) < 1e-3,
        "3-rank GPU multimodal prefill drift: {}",
        max_abs_diff(&cpu_l0, &results[0].0)
    );
    assert!(
        max_abs_diff(&cpu_l1, &results[0].1) < 1e-3,
        "3-rank GPU post-vision step drift: {}",
        max_abs_diff(&cpu_l1, &results[0].1)
    );
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ling3_cuda_phase6a_qkvfg_fused_matches_separate_tile8() {
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).unwrap();
    let k_sep = module.kernel("l3_fp8_b2d_gemm_tile8").unwrap();
    let k_fused = module.kernel("l3_fp8_b2d_qkvfg_tile8").unwrap();

    let (rows, cols, br, bc, batch) = (128usize, 256usize, 128usize, 128usize, 10usize);
    let sc_len = rows.div_ceil(br) * cols.div_ceil(bc);
    let mut rng1 = 0x6A6A_1234_u64;
    let mut rng2 = 0x6A6A_5678_u64;
    let mut next_u8 = || -> u8 {
        rng1 = rng1.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        // Valid finite E4M3 codes (avoid 0x7f/0xff NaN).
        let b = (rng1 >> 56) as u8;
        if (b & 0x7f) == 0x7f {
            0x38
        } else {
            b
        }
    };
    let mut next_f = |scale: f32| -> f32 {
        rng2 = rng2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng2 >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale
    };

    let up_u8 = |v: &[u8]| {
        let b = dev.alloc(v.len()).unwrap();
        dev.upload(&b, v).unwrap();
        b
    };
    let up_f32 = |v: &[f32]| {
        let b = dev.alloc(v.len() * 4).unwrap();
        // SAFETY: `f32` has no padding bytes.
        dev.upload(&b, unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }).unwrap();
        b
    };
    let dl_f32 = |b: &dluth_core::Buffer, n: usize| {
        let mut out = vec![0.0f32; n];
        // SAFETY: `f32` has no padding bytes and `out` is exclusively borrowed.
        unsafe { dev.download(b, std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4)) }.unwrap();
        out
    };

    let x_h: Vec<f32> = (0..batch * cols).map(|_| next_f(0.5)).collect();
    let dx = up_f32(&x_h);
    let mut dws = Vec::new();
    let mut dss = Vec::new();
    let mut dos_sep = Vec::new();
    let mut dos_fus = Vec::new();
    for _ in 0..5 {
        let w: Vec<u8> = (0..rows * cols).map(|_| next_u8()).collect();
        let s: Vec<f32> = (0..sc_len).map(|_| 0.1 + next_f(0.05).abs()).collect();
        dws.push(up_u8(&w));
        dss.push(up_f32(&s));
        dos_sep.push(dev.alloc(batch * rows * 4).unwrap());
        dos_fus.push(dev.alloc(batch * rows * 4).unwrap());
    }

    let (mut r_u, mut c_u, mut br_u, mut bc_u, mut b_u) =
        (rows as u32, cols as u32, br as u32, bc as u32, batch as u32);
    let mut xp = dx.handle;
    for i in 0..5 {
        let (mut wp, mut sp, mut op) = (dws[i].handle, dss[i].handle, dos_sep[i].handle);
        let mut args: [*mut c_void; 9] = [
            &mut wp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
            &mut br_u as *mut _ as *mut c_void,
            &mut bc_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `(rows=128, cols=256, batch=10)`.
        unsafe { k_sep.launch((r_u.div_ceil(8), b_u.div_ceil(8), 1), (128, 1, 1), &mut args) }.unwrap();
    }

    let (mut w0, mut s0, mut o0) = (dws[0].handle, dss[0].handle, dos_fus[0].handle);
    let (mut w1, mut s1, mut o1) = (dws[1].handle, dss[1].handle, dos_fus[1].handle);
    let (mut w2, mut s2, mut o2) = (dws[2].handle, dss[2].handle, dos_fus[2].handle);
    let (mut w3, mut s3, mut o3) = (dws[3].handle, dss[3].handle, dos_fus[3].handle);
    let (mut w4, mut s4, mut o4) = (dws[4].handle, dss[4].handle, dos_fus[4].handle);
    let mut fargs: [*mut c_void; 21] = [
        &mut w0 as *mut _ as *mut c_void,
        &mut s0 as *mut _ as *mut c_void,
        &mut w1 as *mut _ as *mut c_void,
        &mut s1 as *mut _ as *mut c_void,
        &mut w2 as *mut _ as *mut c_void,
        &mut s2 as *mut _ as *mut c_void,
        &mut w3 as *mut _ as *mut c_void,
        &mut s3 as *mut _ as *mut c_void,
        &mut w4 as *mut _ as *mut c_void,
        &mut s4 as *mut _ as *mut c_void,
        &mut xp as *mut _ as *mut c_void,
        &mut o0 as *mut _ as *mut c_void,
        &mut o1 as *mut _ as *mut c_void,
        &mut o2 as *mut _ as *mut c_void,
        &mut o3 as *mut _ as *mut c_void,
        &mut o4 as *mut _ as *mut c_void,
        &mut r_u as *mut _ as *mut c_void,
        &mut c_u as *mut _ as *mut c_void,
        &mut br_u as *mut _ as *mut c_void,
        &mut bc_u as *mut _ as *mut c_void,
        &mut b_u as *mut _ as *mut c_void,
    ];
    // SAFETY: all 5 FP8 matrices match `(rows=128, cols=256, batch=10)`.
    unsafe { k_fused.launch((r_u.div_ceil(4), b_u.div_ceil(8), 1), (128, 1, 1), &mut fargs) }.unwrap();
    dev.synchronize().unwrap();

    for i in 0..5 {
        let a = dl_f32(&dos_sep[i], batch * rows);
        let b = dl_f32(&dos_fus[i], batch * rows);
        let d = max_abs_diff(&a, &b);
        assert!(d < 1e-4, "fused QKVFG output #{i} drift vs separate tile8: {d}");
    }
    dev.free(dx).unwrap();
    for b in dws.into_iter().chain(dss).chain(dos_sep).chain(dos_fus) {
        dev.free(b).unwrap();
    }

    // Also verify GPU-side pre-verify checkpoint + `commit_verified` for `7..=16`-token suffix bursts
    // (both full accept `keep == 10` and partial rollback `keep == 4`) against `Ling3Cpu`.
    let dir = fixture_dir();
    let prompt = [1u32, 2, 3, 4, 5];
    let suffix10 = [6u32, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let mut cpu = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
    let _ = cpu.prefill(&prompt).unwrap();
    let cpu_keep4 = {
        let mut c = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
        let _ = c.prefill(&prompt).unwrap();
        let _ = c.prefill(&suffix10[..4]).unwrap();
        c.step(20).unwrap()
    };
    let _ = cpu.prefill(&suffix10).unwrap();
    let cpu_keep10 = cpu.step(20).unwrap();

    let mut gpu = Ling3Cuda::load(&dev, &module, &dir, 64, Ling3ExpertQuant::Native).unwrap();
    assert_eq!(gpu.verify_cap(), 16);
    let _ = gpu.prefill(&prompt).unwrap();
    let _ = gpu.verify_tokens_greedy(&suffix10).unwrap();
    gpu.commit_verified(4).unwrap();
    assert_eq!(gpu.pos(), prompt.len() + 4);
    let gpu_keep4 = gpu.step(20).unwrap();
    assert!(
        max_abs_diff(&cpu_keep4, &gpu_keep4) < 1e-3,
        "GPU 10-token suffix partial rollback (keep=4) drift vs CPU: {}",
        max_abs_diff(&cpu_keep4, &gpu_keep4)
    );

    gpu.reset();
    let _ = gpu.prefill(&prompt).unwrap();
    let _ = gpu.verify_tokens_greedy(&suffix10).unwrap();
    gpu.commit_verified(10).unwrap();
    assert_eq!(gpu.pos(), prompt.len() + 10);
    let gpu_keep10 = gpu.step(20).unwrap();
    assert!(
        max_abs_diff(&cpu_keep10, &gpu_keep10) < 1e-3,
        "GPU 10-token suffix full commit (keep=10) drift vs CPU: {}",
        max_abs_diff(&cpu_keep10, &gpu_keep10)
    );
}

#[test]
fn ling3_cuda_phase6b_fp8_128x64_compact_kv_and_sharded_embed_match_oracles() {
    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).unwrap();

    // 1. `l3_fp8_b128_tc_gemm_128x64` (2-stage cp.async XOR-swizzled, 49,664 B dyn smem) vs
    //    `l3_fp8_b128_tc_gemm_64x64` parity on `rows=256, cols=256, batch=130` (non-multiple-of-64 tail).
    let k_quant = module.kernel("l3_act_quant_fp8_g128").unwrap();
    let k_64 = module.kernel("l3_fp8_b128_tc_gemm_64x64").unwrap();
    let k_128 = module.kernel("l3_fp8_b128_tc_gemm_128x64").unwrap();
    k_128.set_max_dynamic_shared_bytes(49_664).unwrap();
    k_128.set_preferred_smem_carveout_max().unwrap();

    let (rows, cols, batch) = (256usize, 256usize, 130usize);
    let mut rng1 = 0x6B6B_2026_u64;
    let mut rng2 = 0x6B6B_9999_u64;
    let mut next_u8 = || -> u8 {
        rng1 = rng1.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let b = (rng1 >> 56) as u8;
        if (b & 0x7f) == 0x7f {
            0x38
        } else {
            b
        }
    };
    let mut next_f = |scale: f32| -> f32 {
        rng2 = rng2.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng2 >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 2.0 * scale
    };
    let w_h: Vec<u8> = (0..rows * cols).map(|_| next_u8()).collect();
    let ws_h: Vec<f32> = (0..(rows / 128) * (cols / 128)).map(|_| 0.08 + next_f(0.04).abs()).collect();
    let x_h: Vec<f32> = (0..batch * cols).map(|_| next_f(0.5)).collect();

    let dw = dev.alloc(w_h.len()).unwrap();
    let dws = dev.alloc(ws_h.len() * 4).unwrap();
    let dx = dev.alloc(x_h.len() * 4).unwrap();
    let dxq = dev.alloc(batch * cols).unwrap();
    let dxs = dev.alloc(batch * (cols / 128) * 4).unwrap();
    let do64 = dev.alloc(batch * rows * 4).unwrap();
    let do128 = dev.alloc(batch * rows * 4).unwrap();
    dev.upload(&dw, &w_h).unwrap();
    // SAFETY: `f32` slices have no padding bytes.
    unsafe {
        dev.upload(&dws, std::slice::from_raw_parts(ws_h.as_ptr() as *const u8, ws_h.len() * 4)).unwrap();
        dev.upload(&dx, std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4)).unwrap();
    }

    let (mut r_u, mut c_u, mut b_u) = (rows as u32, cols as u32, batch as u32);
    let (mut xp, mut xqp, mut xsp) = (dx.handle, dxq.handle, dxs.handle);
    let mut qargs: [*mut c_void; 4] = [
        &mut xp as *mut _ as *mut c_void,
        &mut xqp as *mut _ as *mut c_void,
        &mut xsp as *mut _ as *mut c_void,
        &mut c_u as *mut _ as *mut c_void,
    ];
    // SAFETY: buffers sized for `(batch=130, cols=256)`.
    unsafe { k_quant.launch((c_u / 128, b_u, 1), (32, 1, 1), &mut qargs) }.unwrap();

    let (mut wp, mut wsp, mut o64p, mut o128p) = (dw.handle, dws.handle, do64.handle, do128.handle);
    let mut args64: [*mut c_void; 8] = [
        &mut wp as *mut _ as *mut c_void,
        &mut wsp as *mut _ as *mut c_void,
        &mut xqp as *mut _ as *mut c_void,
        &mut xsp as *mut _ as *mut c_void,
        &mut o64p as *mut _ as *mut c_void,
        &mut r_u as *mut _ as *mut c_void,
        &mut c_u as *mut _ as *mut c_void,
        &mut b_u as *mut _ as *mut c_void,
    ];
    // SAFETY: `rows=256, cols=256, batch=130`.
    unsafe { k_64.launch((r_u / 64, b_u.div_ceil(64), 1), (128, 1, 1), &mut args64) }.unwrap();

    let mut args128: [*mut c_void; 8] = [
        &mut wp as *mut _ as *mut c_void,
        &mut wsp as *mut _ as *mut c_void,
        &mut xqp as *mut _ as *mut c_void,
        &mut xsp as *mut _ as *mut c_void,
        &mut o128p as *mut _ as *mut c_void,
        &mut r_u as *mut _ as *mut c_void,
        &mut c_u as *mut _ as *mut c_void,
        &mut b_u as *mut _ as *mut c_void,
    ];
    // SAFETY: `rows=256, cols=256, batch=130`, dynamic shared memory is `49,664` bytes.
    unsafe { k_128.launch_with_smem((r_u / 128, b_u.div_ceil(64), 1), (256, 1, 1), 49_664, &mut args128) }.unwrap();
    dev.synchronize().unwrap();

    let mut out64 = vec![0.0f32; batch * rows];
    let mut out128 = vec![0.0f32; batch * rows];
    // SAFETY: `f32` slices have no padding bytes and are exclusively borrowed.
    unsafe {
        dev.download(&do64, std::slice::from_raw_parts_mut(out64.as_mut_ptr() as *mut u8, out64.len() * 4)).unwrap();
        dev.download(&do128, std::slice::from_raw_parts_mut(out128.as_mut_ptr() as *mut u8, out128.len() * 4)).unwrap();
    }
    let tc_diff = max_abs_diff(&out64, &out128);
    assert!(tc_diff < 1e-4, "FP8 TC 128x64 drift vs 64x64: {tc_diff}");

    // 1b. `l3_bf16_tc_gemm_64x64` (`m16n8k16` BF16 TC) vs `l3_bf16_gemm_tile8` parity (`batch = 130`).
    let k_bf16_ref = module.kernel("l3_bf16_gemm_tile8").unwrap();
    let k_bf16_tc = module.kernel("l3_bf16_tc_gemm_64x64").unwrap();
    let w_bf16: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(next_f(0.4))).collect();
    let dw_bf16 = dev.alloc(w_bf16.len() * 2).unwrap();
    // SAFETY: `u16` slice has no padding bytes.
    unsafe {
        dev.upload(&dw_bf16, std::slice::from_raw_parts(w_bf16.as_ptr() as *const u8, w_bf16.len() * 2)).unwrap();
    }
    let (mut wbp, mut xfp, mut ob_ref, mut ob_tc) = (dw_bf16.handle, dx.handle, do64.handle, do128.handle);
    let mut b_ref_args: [*mut c_void; 6] = [
        &mut wbp as *mut _ as *mut c_void,
        &mut xfp as *mut _ as *mut c_void,
        &mut ob_ref as *mut _ as *mut c_void,
        &mut r_u as *mut _ as *mut c_void,
        &mut c_u as *mut _ as *mut c_void,
        &mut b_u as *mut _ as *mut c_void,
    ];
    // SAFETY: `rows=256, cols=256, batch=130`.
    unsafe { k_bf16_ref.launch((r_u.div_ceil(8), b_u.div_ceil(8), 1), (128, 1, 1), &mut b_ref_args) }.unwrap();
    let mut b_tc_args: [*mut c_void; 6] = [
        &mut wbp as *mut _ as *mut c_void,
        &mut xfp as *mut _ as *mut c_void,
        &mut ob_tc as *mut _ as *mut c_void,
        &mut r_u as *mut _ as *mut c_void,
        &mut c_u as *mut _ as *mut c_void,
        &mut b_u as *mut _ as *mut c_void,
    ];
    // SAFETY: `rows=256, cols=256, batch=130`.
    unsafe { k_bf16_tc.launch((r_u / 64, b_u.div_ceil(64), 1), (128, 1, 1), &mut b_tc_args) }.unwrap();
    dev.synchronize().unwrap();
    // SAFETY: `f32` slices have no padding bytes and are exclusively borrowed.
    unsafe {
        dev.download(&do64, std::slice::from_raw_parts_mut(out64.as_mut_ptr() as *mut u8, out64.len() * 4)).unwrap();
        dev.download(&do128, std::slice::from_raw_parts_mut(out128.as_mut_ptr() as *mut u8, out128.len() * 4)).unwrap();
    }
    let bf16_tc_diff = max_abs_diff(&out64, &out128);
    assert!(bf16_tc_diff < 5e-2, "BF16 TC 64x64 drift vs tile8: {bf16_tc_diff}");
    for b in [dw, dws, dw_bf16, dx, dxq, dxs, do64, do128] {
        dev.free(b).unwrap();
    }

    // 2. Compact CSA KV cache (`Bf16` and `Fp8`), 64-query tiled CSA scoring (`batch = 72 > 64`),
    //    `snapshot`/`restore`, and 3-rank vocab-sharded `embed_tokens` vs `Ling3Cpu` oracle.
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let prompt72: Vec<u32> = (0..72u32).map(|i| (i * 7 + 3) % (cfg.vocab_size as u32)).collect();
    let next_tok = 11u32 % (cfg.vocab_size as u32);
    let verify_seq =
        [17u32 % (cfg.vocab_size as u32), 23u32 % (cfg.vocab_size as u32), 29u32 % (cfg.vocab_size as u32)];

    let mut cpu = Ling3Cpu::load(&dir, 128, Ling3ExpertQuant::Native).unwrap();
    let cpu_pre = cpu.prefill(&prompt72).unwrap();
    let cpu_snap_logits = cpu.step(next_tok).unwrap();
    let cpu_after_keep2 = {
        let mut c = Ling3Cpu::load(&dir, 128, Ling3ExpertQuant::Native).unwrap();
        let _ = c.prefill(&prompt72).unwrap();
        let _ = c.prefill(&verify_seq[..2]).unwrap();
        c.step(next_tok).unwrap()
    };

    for (kv_q, tol) in [(Ling3KvQuant::Bf16, 2e-2f32), (Ling3KvQuant::Fp8, 8e-2f32)] {
        let mut gpu = Ling3Cuda::new_with_comm_kv(
            &dev,
            &module,
            cfg.clone(),
            &weights,
            128,
            Ling3ExpertQuant::Native,
            kv_q,
            Arc::new(SingleRankComm),
        )
        .unwrap();
        let g_pre = gpu.prefill(&prompt72).unwrap();
        let pre_diff = max_abs_diff(&cpu_pre, &g_pre);
        assert!(pre_diff < tol, "Ling3KvQuant::{kv_q:?} prefill(72) drift vs CPU: {pre_diff}");

        let snap = gpu.snapshot().unwrap();
        let g_step1 = gpu.step(next_tok).unwrap();
        assert!(
            max_abs_diff(&cpu_snap_logits, &g_step1) < tol,
            "Ling3KvQuant::{kv_q:?} step drift vs CPU: {}",
            max_abs_diff(&cpu_snap_logits, &g_step1)
        );

        // Restore snapshot and verify rollback (`keep = 2`) produces matching logits.
        gpu.restore(&snap).unwrap();
        let g_step_restored = gpu.step(next_tok).unwrap();
        assert!(
            max_abs_diff(&g_step1, &g_step_restored) < 2e-2,
            "Ling3KvQuant::{kv_q:?} snapshot/restore drift: {}",
            max_abs_diff(&g_step1, &g_step_restored)
        );

        gpu.restore(&snap).unwrap();
        let _ = gpu.verify_tokens_greedy(&verify_seq).unwrap();
        gpu.commit_verified(2).unwrap();
        let g_keep2 = gpu.step(next_tok).unwrap();
        assert!(
            max_abs_diff(&cpu_after_keep2, &g_keep2) < tol,
            "Ling3KvQuant::{kv_q:?} verify+commit(2) drift vs CPU: {}",
            max_abs_diff(&cpu_after_keep2, &g_keep2)
        );
    }

    // 3. 3-rank vocab-sharded `embed_tokens` + `Ling3KvQuant::Fp8` + `Nvfp4` (`batch=24` exercises
    //    grouped NVFP4 down projection across the `17..=31` pre-TC range inside `work_arena`).
    let mut cpu_nv24 = Ling3Cpu::load(&dir, 128, Ling3ExpertQuant::Nvfp4).unwrap();
    let cpu_nv24_pre = cpu_nv24.prefill(&prompt72[..24]).unwrap();
    let mut gpu_nv24 = Ling3Cuda::new_with_comm_kv(
        &dev,
        &module,
        cfg.clone(),
        &weights,
        128,
        Ling3ExpertQuant::Nvfp4,
        Ling3KvQuant::Fp8,
        Arc::new(SingleRankComm),
    )
    .unwrap();
    let g_nv24_pre = gpu_nv24.prefill(&prompt72[..24]).unwrap();
    assert!(
        max_abs_diff(&cpu_nv24_pre, &g_nv24_pre) < 0.25,
        "NVFP4 batch=24 grouped down projection drift vs CPU: {}",
        max_abs_diff(&cpu_nv24_pre, &g_nv24_pre)
    );

    let comms = InProcessComm::new_group(3).unwrap();
    let results: Vec<Vec<f32>> = std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .into_iter()
            .map(|c| {
                let d = &dir;
                let p = &prompt72;
                s.spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let cfg = load_config(d).unwrap();
                    let weights = Weights::open_dir(d).unwrap();
                    let mut g = Ling3Cuda::new_with_comm_kv(
                        &dev,
                        &module,
                        cfg,
                        &weights,
                        128,
                        Ling3ExpertQuant::Native,
                        Ling3KvQuant::Fp8,
                        c,
                    )
                    .unwrap();
                    let _ = g.prefill(p).unwrap();
                    g.step(next_tok).unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(
        max_abs_diff(&cpu_snap_logits, &results[0]) < 8e-2,
        "3-rank sharded-embed + FP8 KV drift vs CPU: {}",
        max_abs_diff(&cpu_snap_logits, &results[0])
    );

    // 4. Verify 512K BF16 and 512K/768K/1M FP8 memory budgets on 3x GB10 (121 GiB/node).
    let mut full_cfg = cfg.clone();
    full_cfg.num_hidden_layers = 72;
    full_cfg.hidden_size = 4096;
    full_cfg.intermediate_size = 10240;
    full_cfg.vocab_size = 157184;
    full_cfg.max_position_embeddings = 1_048_576;
    full_cfg.first_k_dense_replace = 4;
    full_cfg.num_attention_heads = 64;
    full_cfg.head_dim = 128;
    full_cfg.q_lora_rank = 1536;
    full_cfg.kv_lora_rank = 512;
    full_cfg.qk_nope_head_dim = 128;
    full_cfg.qk_rope_head_dim = 64;
    full_cfg.v_head_dim = 128;
    full_cfg.index_n_heads = 32;
    full_cfg.index_head_dim = 128;
    full_cfg.index_topk = 2048;
    full_cfg.index_compress_ratio = 4;
    full_cfg.num_experts = 512;
    full_cfg.num_experts_per_tok = 8;
    full_cfg.moe_intermediate_size = 1280;
    full_cfg.moe_shared_expert_intermediate_size = 1280;
    full_cfg.fp8_block_rows = 128;
    full_cfg.fp8_block_cols = 128;
    full_cfg.layer_kinds = (0..72)
        .map(|l| {
            if (l + 1) % 8 == 0 {
                dluth_model::ling3::Ling3LayerKind::Csa
            } else {
                dluth_model::ling3::Ling3LayerKind::Kda
            }
        })
        .collect();
    let gib = 1024.0 * 1024.0 * 1024.0;
    let bf16_512k =
        estimate_device_bytes_with_kv(&full_cfg, 524_288, 3, Ling3ExpertQuant::Nvfp4, Ling3KvQuant::Bf16) as f64 / gib;
    let fp8_512k =
        estimate_device_bytes_with_kv(&full_cfg, 524_288, 3, Ling3ExpertQuant::Nvfp4, Ling3KvQuant::Fp8) as f64 / gib;
    let fp8_1m =
        estimate_device_bytes_with_kv(&full_cfg, 1_048_576, 3, Ling3ExpertQuant::Nvfp4, Ling3KvQuant::Fp8) as f64 / gib;
    assert!(bf16_512k < 109.0, "512K BF16 should fit comfortably on 3x GB10: {bf16_512k:.2} GiB");
    assert!(fp8_512k < 107.0, "512K FP8 should fit comfortably on 3x GB10: {fp8_512k:.2} GiB");
    assert!(fp8_1m < 110.0, "1M FP8 should fit on 3x GB10: {fp8_1m:.2} GiB");
    assert!(fp8_512k < bf16_512k - 2.0, "FP8 512K ({fp8_512k:.2}) should save >2 GiB vs BF16 ({bf16_512k:.2})");
}

#[test]
fn ling3_cuda_phase7a_csa_tc_prefill_matches_scalar_oracles() {
    use std::ffi::c_void;

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    let mut rng = 0x7A00_C5A1_u64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let upload_f32 = |v: &[f32]| {
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let upload_u16 = |v: &[u16]| {
        // SAFETY: `u16` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let upload_u32 = |v: &[u32]| {
        // SAFETY: `u32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let upload_u8 = |v: &[u8]| {
        let buf = dev.alloc(v.len()).unwrap();
        dev.upload(&buf, v).unwrap();
        buf
    };
    let download_f32 = |buf: &_, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        dev.download(buf, bytes).unwrap();
        out
    };

    const NOPE: usize = 128;
    const ROPE: usize = 64;
    const QK_HD: usize = NOPE + ROPE;
    const KVL: usize = 512;
    const KV_STRIDE: usize = KVL + ROPE;
    const VD: usize = 128;
    const MLA_TC_SMEM: u32 = 81_664;

    // 1. `l3_csa_q_absorb_rope_tc_d512` vs `l3_csa_q_absorb_rope_batch` (both 1D RoPE and 3D mRoPE).
    {
        let (local_nh, batch) = (22usize, 70usize);
        let q_b: Vec<f32> = (0..batch * local_nh * QK_HD).map(|_| next_f(0.8)).collect();
        let w_kc: Vec<u16> = (0..local_nh * NOPE * KVL).map(|_| f32_to_bf16(next_f(0.15))).collect();
        let rope3d: Vec<u32> =
            (0..batch).flat_map(|t| [t as u32 + 5, (t % 7) as u32 + 1, (t % 5) as u32 + 2]).collect();

        let dqb = upload_f32(&q_b);
        let dwkc = upload_u16(&w_kc);
        let drp3 = upload_u32(&rope3d);
        let dout_ref = dev.alloc(batch * local_nh * KV_STRIDE * 4).unwrap();
        let dout_tc = dev.alloc(batch * local_nh * KV_STRIDE * 4).unwrap();

        let k_ref = module.kernel("l3_csa_q_absorb_rope_batch").unwrap();
        let k_tc = module.kernel("l3_csa_q_absorb_rope_tc_d512").unwrap();

        for use_3d in [false, true] {
            let (mut qbp, mut wkcp) = (dqb.handle, dwkc.handle);
            let (mut oref, mut otc) = (dout_ref.handle, dout_tc.handle);
            let mut rp_base = 17u32;
            let mut rp3_ptr: u64 = if use_3d { drp3.handle } else { 0 };
            let mut hw_len = if use_3d { 20u32 } else { 0u32 };
            let (mut nh_u, mut nope_u, mut rope_u, mut kvl_u, mut b_u) =
                (local_nh as u32, NOPE as u32, ROPE as u32, KVL as u32, batch as u32);
            let mut theta = 600_000.0f32;
            let mut a_ref: [*mut c_void; 11] = [
                &mut qbp as *mut _ as *mut c_void,
                &mut wkcp as *mut _ as *mut c_void,
                &mut oref as *mut _ as *mut c_void,
                &mut rp_base as *mut _ as *mut c_void,
                &mut rp3_ptr as *mut _ as *mut c_void,
                &mut hw_len as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut nope_u as *mut _ as *mut c_void,
                &mut rope_u as *mut _ as *mut c_void,
                &mut kvl_u as *mut _ as *mut c_void,
                &mut theta as *mut _ as *mut c_void,
            ];
            let mut a_tc: [*mut c_void; 9] = [
                &mut qbp as *mut _ as *mut c_void,
                &mut wkcp as *mut _ as *mut c_void,
                &mut otc as *mut _ as *mut c_void,
                &mut rp_base as *mut _ as *mut c_void,
                &mut rp3_ptr as *mut _ as *mut c_void,
                &mut hw_len as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut theta as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers cover `[batch=70, local_nh=22, 192/576]` and `[22, 128, 512]`.
            unsafe {
                k_ref.launch((nh_u, b_u, 1), (256, 1, 1), &mut a_ref).unwrap();
                k_tc.launch((nh_u, 8, b_u.div_ceil(64)), (128, 1, 1), &mut a_tc).unwrap();
            }
            dev.synchronize().unwrap();
            let r_ref = download_f32(&dout_ref, batch * local_nh * KV_STRIDE);
            let r_tc = download_f32(&dout_tc, batch * local_nh * KV_STRIDE);
            let d = max_abs_diff(&r_ref, &r_tc);
            assert!(d < 2e-2, "csa_q_absorb_rope_tc_d512 (use_3d={use_3d}) drift vs scalar: {d}");
        }
        for b in [dqb, dwkc, drp3, dout_ref, dout_tc] {
            dev.free(b).unwrap();
        }
    }

    // 2. `l3_csa_mla_ctx_tc_d512` + `l3_csa_wvc_absorb_tc_d512` vs `l3_csa_mla_attn_gate_d512`
    //    across all 3 `kv_mode`s (F32, BF16, FP8), dense & sparse, and both `local_nh=22` and `40`.
    let k_mla_ref = module.kernel("l3_csa_mla_attn_gate_d512").unwrap();
    let k_mla_tc = module.kernel("l3_csa_mla_ctx_tc_d512").unwrap();
    k_mla_tc.set_max_dynamic_shared_bytes(MLA_TC_SMEM).unwrap();
    k_mla_tc.set_preferred_smem_carveout_max().unwrap();
    let k_wvc_tc = module.kernel("l3_csa_wvc_absorb_tc_d512").unwrap();

    for &(local_nh, batch, pos) in &[(22usize, 70usize, 18usize), (40usize, 20usize, 25usize)] {
        let total_kv = pos + batch;
        let max_sel = 48usize;
        let q_abs: Vec<f32> = (0..batch * local_nh * KV_STRIDE).map(|_| next_f(0.45)).collect();
        let kv_f32: Vec<f32> = (0..total_kv * KV_STRIDE).map(|_| next_f(0.45)).collect();
        let w_vc: Vec<u16> = (0..local_nh * KVL * VD).map(|_| f32_to_bf16(next_f(0.12))).collect();
        let g_head: Vec<f32> = (0..batch * local_nh).map(|_| next_f(1.5)).collect();

        let mut sel_toks = vec![0u32; batch * max_sel];
        let mut sel_counts = vec![0u32; batch];
        for t in 0..batch {
            let avail = pos + t + 1;
            let cnt = avail.min(40);
            sel_counts[t] = cnt as u32;
            for k in 0..cnt {
                sel_toks[t * max_sel + k] = ((k * 3 + t) % avail) as u32;
            }
        }

        // Pack BF16 and FP8 variants of `kv_f32`.
        let kv_bf16: Vec<u8> = kv_f32.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        let fp8_rb = (KVL + ROPE * 2 + 4 + 15) & !15;
        let mut kv_fp8 = vec![0u8; total_kv * fp8_rb];
        for r in 0..total_kv {
            let srow = &kv_f32[r * KV_STRIDE..(r + 1) * KV_STRIDE];
            let drow = &mut kv_fp8[r * fp8_rb..(r + 1) * fp8_rb];
            let amax = srow[..KVL].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc = (amax / 448.0).max(1e-12);
            let inv = 1.0 / sc;
            for i in 0..KVL {
                drow[i] = dluth_core::f32_to_e4m3((srow[i] * inv).clamp(-448.0, 448.0));
            }
            for i in 0..ROPE {
                let b = f32_to_bf16(srow[KVL + i]).to_le_bytes();
                drow[KVL + i * 2] = b[0];
                drow[KVL + i * 2 + 1] = b[1];
            }
            drow[KVL + ROPE * 2..KVL + ROPE * 2 + 4].copy_from_slice(&sc.to_le_bytes());
        }

        let dq = upload_f32(&q_abs);
        let dkv0 = upload_f32(&kv_f32);
        let dkv1 = upload_u8(&kv_bf16);
        let dkv2 = upload_u8(&kv_fp8);
        let dwvc = upload_u16(&w_vc);
        let dgh = upload_f32(&g_head);
        let dst = upload_u32(&sel_toks);
        let dsc = upload_u32(&sel_counts);
        let dctx = dev.alloc(batch * local_nh * KVL * 2).unwrap();
        let dout_ref = dev.alloc(batch * local_nh * VD * 4).unwrap();
        let dout_tc = dev.alloc(batch * local_nh * VD * 4).unwrap();

        let kv_handles = [dkv0.handle, dkv1.handle, dkv2.handle];
        for (kv_mode, &kv_h) in kv_handles.iter().enumerate() {
            for use_sparse in [0u32, 1u32] {
                let (mut qp, mut kvp, mut wvcp, mut ghp, mut stp, mut scp) =
                    (dq.handle, kv_h, dwvc.handle, dgh.handle, dst.handle, dsc.handle);
                let (mut oref, mut ctxp, mut otc) = (dout_ref.handle, dctx.handle, dout_tc.handle);
                let (mut p_u, mut nh_u, mut ms_u, mut us_u, mut km_u, mut b_u) =
                    (pos as u32, local_nh as u32, max_sel as u32, use_sparse, kv_mode as u32, batch as u32);
                let mut scale = (QK_HD as f32).powf(-0.5);

                let mut a_ref: [*mut c_void; 13] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kvp as *mut _ as *mut c_void,
                    &mut wvcp as *mut _ as *mut c_void,
                    &mut ghp as *mut _ as *mut c_void,
                    &mut stp as *mut _ as *mut c_void,
                    &mut scp as *mut _ as *mut c_void,
                    &mut oref as *mut _ as *mut c_void,
                    &mut p_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut ms_u as *mut _ as *mut c_void,
                    &mut us_u as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut km_u as *mut _ as *mut c_void,
                ];
                let mut a_mla: [*mut c_void; 12] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kvp as *mut _ as *mut c_void,
                    &mut ghp as *mut _ as *mut c_void,
                    &mut stp as *mut _ as *mut c_void,
                    &mut scp as *mut _ as *mut c_void,
                    &mut ctxp as *mut _ as *mut c_void,
                    &mut p_u as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut ms_u as *mut _ as *mut c_void,
                    &mut us_u as *mut _ as *mut c_void,
                    &mut scale as *mut _ as *mut c_void,
                    &mut km_u as *mut _ as *mut c_void,
                ];
                let mut a_wvc: [*mut c_void; 5] = [
                    &mut ctxp as *mut _ as *mut c_void,
                    &mut wvcp as *mut _ as *mut c_void,
                    &mut otc as *mut _ as *mut c_void,
                    &mut nh_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                ];
                // SAFETY: all device buffers match `(local_nh, batch, total_kv, KVL=512, ROPE=64, VD=128)`.
                unsafe {
                    k_mla_ref.launch((nh_u.div_ceil(8), b_u, 1), (256, 1, 1), &mut a_ref).unwrap();
                    k_mla_tc
                        .launch_with_smem((nh_u.div_ceil(32), b_u, 1), (256, 1, 1), MLA_TC_SMEM, &mut a_mla)
                        .unwrap();
                    k_wvc_tc.launch((nh_u, 2, b_u.div_ceil(64)), (128, 1, 1), &mut a_wvc).unwrap();
                }
                dev.synchronize().unwrap();
                let r_ref = download_f32(&dout_ref, batch * local_nh * VD);
                let r_tc = download_f32(&dout_tc, batch * local_nh * VD);
                let d = max_abs_diff(&r_ref, &r_tc);
                assert!(
                    d < 1.5e-2,
                    "CSA TC MLA+Wvc drift (nh={local_nh}, kv_mode={kv_mode}, sparse={use_sparse}): {d}"
                );
            }
        }
        for b in [dq, dkv0, dkv1, dkv2, dwvc, dgh, dst, dsc, dctx, dout_ref, dout_tc] {
            dev.free(b).unwrap();
        }
    }
}

#[test]
fn ling3_cuda_phase7b_csa_indexer_tc_and_bf16_unpack_match_oracles() {
    use std::ffi::c_void;

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    let mut rng = 0x7B00_1D3Cu64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let upload_f32 = |v: &[f32]| {
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let upload_u16 = |v: &[u16]| {
        // SAFETY: `u16` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let upload_u8 = |v: &[u8]| {
        let buf = dev.alloc(v.len()).unwrap();
        dev.upload(&buf, v).unwrap();
        buf
    };
    let download_f32 = |buf: &_, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        dev.download(buf, bytes).unwrap();
        out
    };

    // 1. `l3_bf16_to_f32_buf` exact unpack check.
    {
        let n = 1031usize;
        let bf16_in: Vec<u16> = (0..n).map(|_| f32_to_bf16(next_f(5.0))).collect();
        let expected: Vec<f32> = bf16_in.iter().map(|&b| dluth_core::bf16_to_f32(b)).collect();
        let d_in = upload_u16(&bf16_in);
        let d_out = dev.alloc(n * 4).unwrap();
        let mut sp = d_in.handle;
        let mut dp = d_out.handle;
        let mut n_u = n as u32;
        let mut args: [*mut c_void; 3] =
            [&mut sp as *mut _ as *mut c_void, &mut dp as *mut _ as *mut c_void, &mut n_u as *mut _ as *mut c_void];
        // SAFETY: buffers hold `n` u16/f32 elements.
        unsafe {
            module.kernel("l3_bf16_to_f32_buf").unwrap().launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut args)
        }
        .unwrap();
        dev.synchronize().unwrap();
        let got = download_f32(&d_out, n);
        assert_eq!(got, expected, "l3_bf16_to_f32_buf must unpack BF16 bit-for-bit");
        dev.free(d_in).unwrap();
        dev.free(d_out).unwrap();
    }

    // 2. `l3_csa_indexer_score_blocks_tc` vs `l3_csa_indexer_score_blocks_batch` across
    //    F32/BF16/FP8 pooled keys, crossing the 256-block CTA boundary and partial causal tail.
    const INH: usize = 32;
    const IDIM: usize = 128;
    const RATIO: usize = 4;
    const QB: usize = 64;
    const MAX_BLOCKS: usize = 340;
    const POS: usize = 1136; // complete ranges from 284 to 300 across the 64 queries
    const ACTIVE_BLOCKS: usize = (POS + QB) / RATIO; // 300 blocks (1 full 256-block CTA + 44-block tail)

    let iq: Vec<f32> = (0..QB * INH * IDIM).map(|_| next_f(0.6)).collect();
    let iw: Vec<f32> = (0..QB * INH).map(|_| next_f(0.5) + 0.3).collect();
    let pk_f32: Vec<f32> = (0..ACTIVE_BLOCKS * IDIM).map(|_| next_f(0.6)).collect();
    let pk_bf16: Vec<u8> = pk_f32.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
    let fp8_rb = (IDIM + 4 + 15) & !15;
    let mut pk_fp8 = vec![0u8; ACTIVE_BLOCKS * fp8_rb];
    for b in 0..ACTIVE_BLOCKS {
        let srow = &pk_f32[b * IDIM..(b + 1) * IDIM];
        let drow = &mut pk_fp8[b * fp8_rb..(b + 1) * fp8_rb];
        let amax = srow.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let sc = (amax / 448.0).max(1e-12);
        let inv = 1.0 / sc;
        for i in 0..IDIM {
            drow[i] = dluth_core::f32_to_e4m3((srow[i] * inv).clamp(-448.0, 448.0));
        }
        drow[IDIM..IDIM + 4].copy_from_slice(&sc.to_le_bytes());
    }

    let diq = upload_f32(&iq);
    let diw = upload_f32(&iw);
    let dpk0 = upload_f32(&pk_f32);
    let dpk1 = upload_u8(&pk_bf16);
    let dpk2 = upload_u8(&pk_fp8);
    let dout_ref = dev.alloc(QB * MAX_BLOCKS * 4).unwrap();
    let dout_tc = dev.alloc(QB * MAX_BLOCKS * 4).unwrap();

    let k_ref = module.kernel("l3_csa_indexer_score_blocks_batch").unwrap();
    let k_tc = module.kernel("l3_csa_indexer_score_blocks_tc").unwrap();

    for (kv_mode, &pk_h) in [dpk0.handle, dpk1.handle, dpk2.handle].iter().enumerate() {
        let (mut iqp, mut iwp, mut pkp) = (diq.handle, diw.handle, pk_h);
        let (mut oref, mut otc) = (dout_ref.handle, dout_tc.handle);
        let (mut p_u, mut r_u, mut mb_u, mut act_u, mut inh_u, mut id_u, mut km_u) = (
            POS as u32,
            RATIO as u32,
            MAX_BLOCKS as u32,
            ACTIVE_BLOCKS as u32,
            INH as u32,
            IDIM as u32,
            kv_mode as u32,
        );
        let mut a_ref: [*mut c_void; 10] = [
            &mut iqp as *mut _ as *mut c_void,
            &mut iwp as *mut _ as *mut c_void,
            &mut pkp as *mut _ as *mut c_void,
            &mut oref as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut mb_u as *mut _ as *mut c_void,
            &mut inh_u as *mut _ as *mut c_void,
            &mut id_u as *mut _ as *mut c_void,
            &mut km_u as *mut _ as *mut c_void,
        ];
        let mut a_tc: [*mut c_void; 9] = [
            &mut iqp as *mut _ as *mut c_void,
            &mut iwp as *mut _ as *mut c_void,
            &mut pkp as *mut _ as *mut c_void,
            &mut otc as *mut _ as *mut c_void,
            &mut p_u as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut mb_u as *mut _ as *mut c_void,
            &mut act_u as *mut _ as *mut c_void,
            &mut km_u as *mut _ as *mut c_void,
        ];
        // SAFETY: all buffers match `(QB=64, INH=32, IDIM=128, ACTIVE_BLOCKS=300, MAX_BLOCKS=340)`.
        unsafe {
            k_ref.launch((act_u.div_ceil(4), QB as u32, 1), (128, 1, 1), &mut a_ref).unwrap();
            k_tc.launch((act_u.div_ceil(256), QB as u32, 1), (128, 1, 1), &mut a_tc).unwrap();
        }
        dev.synchronize().unwrap();
        let r_ref = download_f32(&dout_ref, QB * MAX_BLOCKS);
        let r_tc = download_f32(&dout_tc, QB * MAX_BLOCKS);
        let mut max_err = 0.0f32;
        for t in 0..QB {
            let complete = (POS + t + 1) / RATIO;
            for blk in 0..ACTIVE_BLOCKS {
                let a = r_ref[t * MAX_BLOCKS + blk];
                let b = r_tc[t * MAX_BLOCKS + blk];
                if blk >= complete {
                    assert!(a < -1e30 && b < -1e30, "masked block ({t}, {blk}) mismatch: ref={a} tc={b}");
                } else {
                    max_err = max_err.max((a - b).abs());
                }
            }
        }
        assert!(max_err < 0.25, "l3_csa_indexer_score_blocks_tc (kv_mode={kv_mode}) drift vs scalar: {max_err}");
    }
    for b in [diq, diw, dpk0, dpk1, dpk2, dout_ref, dout_tc] {
        dev.free(b).unwrap();
    }
}

#[test]
fn ling3_cuda_phase7c_splitk_mla_fused_kda_and_epilogues_match_oracles() {
    use std::ffi::c_void;

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    let mut rng = 0x7C00_5F17u64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let upload_f32 = |v: &[f32]| {
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let upload_u16 = |v: &[u16]| {
        // SAFETY: `u16` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let upload_u32 = |v: &[u32]| {
        // SAFETY: `u32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let upload_u8 = |v: &[u8]| {
        let buf = dev.alloc(v.len()).unwrap();
        dev.upload(&buf, v).unwrap();
        buf
    };
    let download_f32 = |buf: &_, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        dev.download(buf, bytes).unwrap();
        out
    };
    let download_u16 = |buf: &_, n: usize| -> Vec<u16> {
        let mut out = vec![0u16; n];
        // SAFETY: `u16` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 2) };
        dev.download(buf, bytes).unwrap();
        out
    };
    let download_u8 = |buf: &_, n: usize| -> Vec<u8> {
        let mut out = vec![0u8; n];
        dev.download(buf, &mut out).unwrap();
        out
    };

    // 1. Split-K CSA MLA (`l3_csa_mla_attn_gate_d512_splitk_s1` + `l3_mla_splitk_reduce_wvc_d512`)
    //    vs single-CTA `l3_csa_mla_attn_gate_d512` across F32/BF16/FP8 KV, dense/sparse, and `b=6/b=1`.
    {
        const KVL: usize = 512;
        const ROPE: usize = 64;
        const KV_STRIDE: usize = KVL + ROPE;
        const VD: usize = 128;
        const NH: usize = 22;
        const POS: usize = 517;
        const MAX_SEL: usize = 311;

        let k_ref = module.kernel("l3_csa_mla_attn_gate_d512").unwrap();
        let k_s1 = module.kernel("l3_csa_mla_attn_gate_d512_splitk_s1").unwrap();
        let k_s2 = module.kernel("l3_mla_splitk_reduce_wvc_d512").unwrap();

        let total_kv = POS + 6;
        let kv_f32: Vec<f32> = (0..total_kv * KV_STRIDE).map(|_| next_f(0.4)).collect();
        let kv_bf16: Vec<u8> = kv_f32.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        let fp8_rb = (KVL + ROPE * 2 + 4 + 15) & !15;
        let mut kv_fp8 = vec![0u8; total_kv * fp8_rb];
        for r in 0..total_kv {
            let srow = &kv_f32[r * KV_STRIDE..(r + 1) * KV_STRIDE];
            let drow = &mut kv_fp8[r * fp8_rb..(r + 1) * fp8_rb];
            let amax = srow[..KVL].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let sc = (amax / 448.0).max(1e-12);
            let inv = 1.0 / sc;
            for i in 0..KVL {
                drow[i] = dluth_core::f32_to_e4m3((srow[i] * inv).clamp(-448.0, 448.0));
            }
            for i in 0..ROPE {
                let b = f32_to_bf16(srow[KVL + i]).to_le_bytes();
                drow[KVL + i * 2] = b[0];
                drow[KVL + i * 2 + 1] = b[1];
            }
            drow[KVL + ROPE * 2..KVL + ROPE * 2 + 4].copy_from_slice(&sc.to_le_bytes());
        }
        let w_vc: Vec<u16> = (0..NH * KVL * VD).map(|_| f32_to_bf16(next_f(0.12))).collect();
        let dkv0 = upload_f32(&kv_f32);
        let dkv1 = upload_u8(&kv_bf16);
        let dkv2 = upload_u8(&kv_fp8);
        let dwvc = upload_u16(&w_vc);

        for (batch, n_splits) in [(6usize, 8usize), (1usize, 16usize)] {
            let q_abs: Vec<f32> = (0..batch * NH * KV_STRIDE).map(|_| next_f(0.4)).collect();
            let g_head: Vec<f32> = (0..batch * NH).map(|_| next_f(1.5)).collect();
            let mut sel_toks = vec![0u32; batch * MAX_SEL];
            let mut sel_counts = vec![0u32; batch];
            for t in 0..batch {
                // Include a tiny sparse count (`5 < n_splits`) on row 0 of `b=6` to exercise empty splits.
                let cnt = if batch == 6 && t == 0 { 5 } else { MAX_SEL - t * 11 };
                sel_counts[t] = cnt as u32;
                for k in 0..cnt {
                    sel_toks[t * MAX_SEL + k] = ((k * 7 + t) % (POS + t + 1)) as u32;
                }
            }
            let dq = upload_f32(&q_abs);
            let dgh = upload_f32(&g_head);
            let dst = upload_u32(&sel_toks);
            let dsc = upload_u32(&sel_counts);
            let dpctx = dev.alloc(batch * NH * n_splits * KVL * 4).unwrap();
            let dpml = dev.alloc(batch * NH * n_splits * 2 * 4).unwrap();
            let dout_ref = dev.alloc(batch * NH * VD * 4).unwrap();
            let dout_sk = dev.alloc(batch * NH * VD * 4).unwrap();

            for (kv_mode, &kv_h) in [dkv0.handle, dkv1.handle, dkv2.handle].iter().enumerate() {
                for use_sparse in [0u32, 1u32] {
                    let (mut qp, mut kvp, mut wvcp, mut ghp, mut stp, mut scp) =
                        (dq.handle, kv_h, dwvc.handle, dgh.handle, dst.handle, dsc.handle);
                    let (mut oref, mut osk, mut pctx, mut pml) =
                        (dout_ref.handle, dout_sk.handle, dpctx.handle, dpml.handle);
                    let (mut p_u, mut nh_u, mut ms_u, mut us_u, mut km_u, mut nsp_u) =
                        (POS as u32, NH as u32, MAX_SEL as u32, use_sparse, kv_mode as u32, n_splits as u32);
                    let mut scale = (192.0f32).powf(-0.5);
                    let mut a_ref: [*mut c_void; 13] = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut kvp as *mut _ as *mut c_void,
                        &mut wvcp as *mut _ as *mut c_void,
                        &mut ghp as *mut _ as *mut c_void,
                        &mut stp as *mut _ as *mut c_void,
                        &mut scp as *mut _ as *mut c_void,
                        &mut oref as *mut _ as *mut c_void,
                        &mut p_u as *mut _ as *mut c_void,
                        &mut nh_u as *mut _ as *mut c_void,
                        &mut ms_u as *mut _ as *mut c_void,
                        &mut us_u as *mut _ as *mut c_void,
                        &mut scale as *mut _ as *mut c_void,
                        &mut km_u as *mut _ as *mut c_void,
                    ];
                    let mut a_s1: [*mut c_void; 13] = [
                        &mut qp as *mut _ as *mut c_void,
                        &mut kvp as *mut _ as *mut c_void,
                        &mut stp as *mut _ as *mut c_void,
                        &mut scp as *mut _ as *mut c_void,
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pml as *mut _ as *mut c_void,
                        &mut p_u as *mut _ as *mut c_void,
                        &mut nh_u as *mut _ as *mut c_void,
                        &mut ms_u as *mut _ as *mut c_void,
                        &mut us_u as *mut _ as *mut c_void,
                        &mut nsp_u as *mut _ as *mut c_void,
                        &mut scale as *mut _ as *mut c_void,
                        &mut km_u as *mut _ as *mut c_void,
                    ];
                    let mut a_s2: [*mut c_void; 7] = [
                        &mut pctx as *mut _ as *mut c_void,
                        &mut pml as *mut _ as *mut c_void,
                        &mut wvcp as *mut _ as *mut c_void,
                        &mut ghp as *mut _ as *mut c_void,
                        &mut osk as *mut _ as *mut c_void,
                        &mut nh_u as *mut _ as *mut c_void,
                        &mut nsp_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: all device buffers match `(batch, NH=22, n_splits, KVL=512, ROPE=64, VD=128)`.
                    unsafe {
                        k_ref.launch((nh_u.div_ceil(8), batch as u32, 1), (256, 1, 1), &mut a_ref).unwrap();
                        k_s1.launch((nh_u.div_ceil(8), batch as u32, nsp_u), (256, 1, 1), &mut a_s1).unwrap();
                        k_s2.launch((nh_u, batch as u32, 1), (128, 1, 1), &mut a_s2).unwrap();
                    }
                    dev.synchronize().unwrap();
                    let r_ref = download_f32(&dout_ref, batch * NH * VD);
                    let r_sk = download_f32(&dout_sk, batch * NH * VD);
                    let d = max_abs_diff(&r_ref, &r_sk);
                    assert!(
                        d < 1e-5,
                        "split-K CSA MLA drift (b={batch}, sp={n_splits}, kv={kv_mode}, sparse={use_sparse}): {d}"
                    );
                }
            }
            for b in [dq, dgh, dst, dsc, dpctx, dpml, dout_ref, dout_sk] {
                dev.free(b).unwrap();
            }
        }
        for b in [dkv0, dkv1, dkv2, dwvc] {
            dev.free(b).unwrap();
        }
    }

    // 2. Split-K DSpark bidirectional SWA MLA (`ctx_pos = 733` wrapped around `swa_window = 512`).
    {
        const KVL: usize = 512;
        const KV_STRIDE: usize = 576;
        const VD: usize = 128;
        const NH: usize = 22;
        const SWA_WIN: usize = 512;
        const CTX_POS: usize = 733;
        const BLK: usize = 6;
        const NSPLITS: usize = 8;

        let q_abs: Vec<f32> = (0..BLK * NH * KV_STRIDE).map(|_| next_f(0.4)).collect();
        let swa_kv: Vec<f32> = (0..SWA_WIN * KV_STRIDE).map(|_| next_f(0.4)).collect();
        let draft_kv: Vec<f32> = (0..BLK * KV_STRIDE).map(|_| next_f(0.4)).collect();
        let w_vc: Vec<u16> = (0..NH * KVL * VD).map(|_| f32_to_bf16(next_f(0.12))).collect();
        let g_head: Vec<f32> = (0..BLK * NH).map(|_| next_f(1.5)).collect();

        let dq = upload_f32(&q_abs);
        let dswa = upload_f32(&swa_kv);
        let ddkv = upload_f32(&draft_kv);
        let dwvc = upload_u16(&w_vc);
        let dgh = upload_f32(&g_head);
        let dpctx = dev.alloc(BLK * NH * NSPLITS * KVL * 4).unwrap();
        let dpml = dev.alloc(BLK * NH * NSPLITS * 2 * 4).unwrap();
        let dout_ref = dev.alloc(BLK * NH * VD * 4).unwrap();
        let dout_sk = dev.alloc(BLK * NH * VD * 4).unwrap();

        let (mut qp, mut swap, mut dkvp, mut wvcp, mut ghp) =
            (dq.handle, dswa.handle, ddkv.handle, dwvc.handle, dgh.handle);
        let (mut oref, mut osk, mut pctx, mut pml) = (dout_ref.handle, dout_sk.handle, dpctx.handle, dpml.handle);
        let (mut cp_u, mut sw_u, mut bl_u, mut nh_u, mut nsp_u) =
            (CTX_POS as u32, SWA_WIN as u32, BLK as u32, NH as u32, NSPLITS as u32);
        let mut scale = (192.0f32).powf(-0.5);
        let mut a_ref: [*mut c_void; 11] = [
            &mut qp as *mut _ as *mut c_void,
            &mut swap as *mut _ as *mut c_void,
            &mut dkvp as *mut _ as *mut c_void,
            &mut wvcp as *mut _ as *mut c_void,
            &mut ghp as *mut _ as *mut c_void,
            &mut oref as *mut _ as *mut c_void,
            &mut cp_u as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut bl_u as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
        ];
        let mut a_s1: [*mut c_void; 11] = [
            &mut qp as *mut _ as *mut c_void,
            &mut swap as *mut _ as *mut c_void,
            &mut dkvp as *mut _ as *mut c_void,
            &mut pctx as *mut _ as *mut c_void,
            &mut pml as *mut _ as *mut c_void,
            &mut cp_u as *mut _ as *mut c_void,
            &mut sw_u as *mut _ as *mut c_void,
            &mut bl_u as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut nsp_u as *mut _ as *mut c_void,
            &mut scale as *mut _ as *mut c_void,
        ];
        let mut a_s2: [*mut c_void; 7] = [
            &mut pctx as *mut _ as *mut c_void,
            &mut pml as *mut _ as *mut c_void,
            &mut wvcp as *mut _ as *mut c_void,
            &mut ghp as *mut _ as *mut c_void,
            &mut osk as *mut _ as *mut c_void,
            &mut nh_u as *mut _ as *mut c_void,
            &mut nsp_u as *mut _ as *mut c_void,
        ];
        // SAFETY: all device buffers cover `(BLK=6, NH=22, SWA_WIN=512, NSPLITS=8)`.
        unsafe {
            module
                .kernel("l3_dspark_mla_attn_gate_d512")
                .unwrap()
                .launch((nh_u.div_ceil(8), bl_u, 1), (256, 1, 1), &mut a_ref)
                .unwrap();
            module
                .kernel("l3_dspark_mla_attn_gate_d512_splitk_s1")
                .unwrap()
                .launch((nh_u.div_ceil(8), bl_u, nsp_u), (256, 1, 1), &mut a_s1)
                .unwrap();
            module
                .kernel("l3_mla_splitk_reduce_wvc_d512")
                .unwrap()
                .launch((nh_u, bl_u, 1), (128, 1, 1), &mut a_s2)
                .unwrap();
        }
        dev.synchronize().unwrap();
        let r_ref = download_f32(&dout_ref, BLK * NH * VD);
        let r_sk = download_f32(&dout_sk, BLK * NH * VD);
        let d = max_abs_diff(&r_ref, &r_sk);
        assert!(d < 1e-5, "split-K DSpark MLA drift vs single-CTA oracle: {d}");
        for b in [dq, dswa, ddkv, dwvc, dgh, dpctx, dpml, dout_ref, dout_sk] {
            dev.free(b).unwrap();
        }
    }

    // 3. Fused `l3_kda_conv1d_prep_d128` + `l3_kda_conv1d_save_state` vs serial oracle across 2 chunks (`b=37`, then `b=2`).
    {
        const NH: usize = 5;
        const C: usize = NH * 128;
        const KSZ: usize = 4;
        const HIST: usize = 3;
        let qw: Vec<u16> = (0..C * KSZ).map(|_| f32_to_bf16(next_f(0.4))).collect();
        let kw: Vec<u16> = (0..C * KSZ).map(|_| f32_to_bf16(next_f(0.4))).collect();
        let vw: Vec<u16> = (0..C * KSZ).map(|_| f32_to_bf16(next_f(0.4))).collect();
        let a_log: Vec<f32> = (0..NH).map(|_| next_f(0.5)).collect();
        let dt_bias: Vec<f32> = (0..C).map(|_| next_f(0.5)).collect();
        let qs_init: Vec<f32> = (0..C * HIST).map(|_| next_f(0.8)).collect();
        let ks_init: Vec<f32> = (0..C * HIST).map(|_| next_f(0.8)).collect();
        let vs_init: Vec<f32> = (0..C * HIST).map(|_| next_f(0.8)).collect();

        let dqw = upload_u16(&qw);
        let dkw = upload_u16(&kw);
        let dvw = upload_u16(&vw);
        let dal = upload_f32(&a_log);
        let ddt = upload_f32(&dt_bias);
        let dqs_ref = upload_f32(&qs_init);
        let dks_ref = upload_f32(&ks_init);
        let dvs_ref = upload_f32(&vs_init);
        let dqs_new = upload_f32(&qs_init);
        let dks_new = upload_f32(&ks_init);
        let dvs_new = upload_f32(&vs_init);

        for batch in [37usize, 2usize] {
            let qi: Vec<f32> = (0..batch * C).map(|_| next_f(1.2)).collect();
            let ki: Vec<f32> = (0..batch * C).map(|_| next_f(1.2)).collect();
            let vi: Vec<f32> = (0..batch * C).map(|_| next_f(1.2)).collect();
            let fi: Vec<f32> = (0..batch * C).map(|_| next_f(1.0)).collect();
            let bi: Vec<f32> = (0..batch * NH).map(|_| next_f(1.0)).collect();

            let dqi = upload_f32(&qi);
            let dki = upload_f32(&ki);
            let dvi = upload_f32(&vi);
            let df_ref = upload_f32(&fi);
            let db_ref = upload_f32(&bi);
            let df_new = upload_f32(&fi);
            let db_new = upload_f32(&bi);
            let dqo_ref = dev.alloc(batch * C * 4).unwrap();
            let dko_ref = dev.alloc(batch * C * 4).unwrap();
            let dvo_ref = dev.alloc(batch * C * 4).unwrap();
            let dqo_new = dev.alloc(batch * C * 4).unwrap();
            let dko_new = dev.alloc(batch * C * 4).unwrap();
            let dvo_new = dev.alloc(batch * C * 4).unwrap();

            let (mut qip, mut kip, mut vip) = (dqi.handle, dki.handle, dvi.handle);
            let (mut qwp, mut kwp, mut vwp) = (dqw.handle, dkw.handle, dvw.handle);
            let (mut qsr, mut ksr, mut vsr) = (dqs_ref.handle, dks_ref.handle, dvs_ref.handle);
            let (mut qsn, mut ksn, mut vsn) = (dqs_new.handle, dks_new.handle, dvs_new.handle);
            let (mut qor, mut kor, mut vor) = (dqo_ref.handle, dko_ref.handle, dvo_ref.handle);
            let (mut qon, mut kon, mut von) = (dqo_new.handle, dko_new.handle, dvo_new.handle);
            let (mut frp, mut brp, mut fnp, mut bnp) = (df_ref.handle, db_ref.handle, df_new.handle, db_new.handle);
            let (mut alp, mut dtp) = (dal.handle, ddt.handle);
            let (mut b_u, mut c_u, mut k_u, mut nh_u) = (batch as u32, C as u32, KSZ as u32, NH as u32);
            let mut null_snap: u64 = 0;
            let mut lb = -10.0f32;

            let mut a_conv: [*mut c_void; 16] = [
                &mut qip as *mut _ as *mut c_void,
                &mut kip as *mut _ as *mut c_void,
                &mut vip as *mut _ as *mut c_void,
                &mut qwp as *mut _ as *mut c_void,
                &mut kwp as *mut _ as *mut c_void,
                &mut vwp as *mut _ as *mut c_void,
                &mut qsr as *mut _ as *mut c_void,
                &mut ksr as *mut _ as *mut c_void,
                &mut vsr as *mut _ as *mut c_void,
                &mut qor as *mut _ as *mut c_void,
                &mut kor as *mut _ as *mut c_void,
                &mut vor as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut c_u as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
                &mut null_snap as *mut _ as *mut c_void,
            ];
            let mut a_prep: [*mut c_void; 8] = [
                &mut qor as *mut _ as *mut c_void,
                &mut kor as *mut _ as *mut c_void,
                &mut frp as *mut _ as *mut c_void,
                &mut brp as *mut _ as *mut c_void,
                &mut alp as *mut _ as *mut c_void,
                &mut dtp as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut lb as *mut _ as *mut c_void,
            ];
            let mut a_fused: [*mut c_void; 18] = [
                &mut qip as *mut _ as *mut c_void,
                &mut kip as *mut _ as *mut c_void,
                &mut vip as *mut _ as *mut c_void,
                &mut qwp as *mut _ as *mut c_void,
                &mut kwp as *mut _ as *mut c_void,
                &mut vwp as *mut _ as *mut c_void,
                &mut qsn as *mut _ as *mut c_void,
                &mut ksn as *mut _ as *mut c_void,
                &mut vsn as *mut _ as *mut c_void,
                &mut qon as *mut _ as *mut c_void,
                &mut kon as *mut _ as *mut c_void,
                &mut von as *mut _ as *mut c_void,
                &mut fnp as *mut _ as *mut c_void,
                &mut bnp as *mut _ as *mut c_void,
                &mut alp as *mut _ as *mut c_void,
                &mut dtp as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut lb as *mut _ as *mut c_void,
            ];
            let mut a_save: [*mut c_void; 8] = [
                &mut qip as *mut _ as *mut c_void,
                &mut kip as *mut _ as *mut c_void,
                &mut vip as *mut _ as *mut c_void,
                &mut qsn as *mut _ as *mut c_void,
                &mut ksn as *mut _ as *mut c_void,
                &mut vsn as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
                &mut c_u as *mut _ as *mut c_void,
            ];
            // SAFETY: all buffers match `(batch, NH=5, C=640, KSZ=4, HIST=3)`.
            unsafe {
                module
                    .kernel("l3_kda_conv1d_silu_qkv_batch")
                    .unwrap()
                    .launch((c_u.div_ceil(256), 3, 1), (256, 1, 1), &mut a_conv)
                    .unwrap();
                module.kernel("l3_kda_prep_d128").unwrap().launch((nh_u, b_u, 1), (128, 1, 1), &mut a_prep).unwrap();
                module
                    .kernel("l3_kda_conv1d_prep_d128")
                    .unwrap()
                    .launch((nh_u, b_u, 1), (128, 1, 1), &mut a_fused)
                    .unwrap();
                module
                    .kernel("l3_kda_conv1d_save_state")
                    .unwrap()
                    .launch((c_u.div_ceil(256), 3, 1), (256, 1, 1), &mut a_save)
                    .unwrap();
            }
            dev.synchronize().unwrap();
            assert_eq!(download_f32(&dqo_ref, batch * C), download_f32(&dqo_new, batch * C), "q_out b={batch}");
            assert_eq!(download_f32(&dko_ref, batch * C), download_f32(&dko_new, batch * C), "k_out b={batch}");
            assert_eq!(download_f32(&dvo_ref, batch * C), download_f32(&dvo_new, batch * C), "v_out b={batch}");
            assert_eq!(download_f32(&df_ref, batch * C), download_f32(&df_new, batch * C), "f b={batch}");
            assert_eq!(download_f32(&db_ref, batch * NH), download_f32(&db_new, batch * NH), "b_raw b={batch}");
            assert_eq!(download_f32(&dqs_ref, C * HIST), download_f32(&dqs_new, C * HIST), "q_state b={batch}");
            assert_eq!(download_f32(&dks_ref, C * HIST), download_f32(&dks_new, C * HIST), "k_state b={batch}");
            assert_eq!(download_f32(&dvs_ref, C * HIST), download_f32(&dvs_new, C * HIST), "v_state b={batch}");

            for b in
                [dqi, dki, dvi, df_ref, db_ref, df_new, db_new, dqo_ref, dko_ref, dvo_ref, dqo_new, dko_new, dvo_new]
            {
                dev.free(b).unwrap();
            }
        }
        for b in [dqw, dkw, dvw, dal, ddt, dqs_ref, dks_ref, dvs_ref, dqs_new, dks_new, dvs_new] {
            dev.free(b).unwrap();
        }
    }

    // 4. Fused `l3_add_residual_bf16_rmsnorm_quant_e4m3_batch` vs separate norm + `l3_act_quant_fp8_g128`.
    {
        const B: usize = 35;
        const DIM: usize = 4096;
        const NG: usize = DIM / 128;
        let h_init: Vec<f32> = (0..B * DIM).map(|_| next_f(1.5)).collect();
        let src_bf16: Vec<u16> = (0..B * DIM).map(|_| f32_to_bf16(next_f(1.0))).collect();
        let w_bf16: Vec<u16> = (0..DIM).map(|_| f32_to_bf16(next_f(0.8) + 1.0)).collect();

        let dh_ref = upload_f32(&h_init);
        let dh_new = upload_f32(&h_init);
        let ds = upload_u16(&src_bf16);
        let dw = upload_u16(&w_bf16);
        let dn_ref = dev.alloc(B * DIM * 4).unwrap();
        let dn_new = dev.alloc(B * DIM * 4).unwrap();
        let dq_ref = dev.alloc(B * DIM).unwrap();
        let dq_new = dev.alloc(B * DIM).unwrap();
        let dsc_ref = dev.alloc(B * NG * 4).unwrap();
        let dsc_new = dev.alloc(B * NG * 4).unwrap();

        let (mut hr, mut hn, mut sp, mut wp) = (dh_ref.handle, dh_new.handle, ds.handle, dw.handle);
        let (mut nr, mut nn, mut qr, mut qn) = (dn_ref.handle, dn_new.handle, dq_ref.handle, dq_new.handle);
        let (mut scr, mut scn) = (dsc_ref.handle, dsc_new.handle);
        let mut d_u = DIM as u32;
        let mut eps = 1e-6f32;

        let mut a_rn: [*mut c_void; 6] = [
            &mut hr as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut nr as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        let mut a_aq: [*mut c_void; 4] = [
            &mut nr as *mut _ as *mut c_void,
            &mut qr as *mut _ as *mut c_void,
            &mut scr as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
        ];
        let mut a_fused: [*mut c_void; 8] = [
            &mut hn as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut nn as *mut _ as *mut c_void,
            &mut qn as *mut _ as *mut c_void,
            &mut scn as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: all buffers match `(B=35, DIM=4096, NG=32)`.
        unsafe {
            module
                .kernel("l3_add_residual_bf16_rmsnorm_batch")
                .unwrap()
                .launch((B as u32, 1, 1), (256, 1, 1), &mut a_rn)
                .unwrap();
            module
                .kernel("l3_act_quant_fp8_g128")
                .unwrap()
                .launch((NG as u32, B as u32, 1), (32, 1, 1), &mut a_aq)
                .unwrap();
            module
                .kernel("l3_add_residual_bf16_rmsnorm_quant_e4m3_batch")
                .unwrap()
                .launch((B as u32, 1, 1), (256, 1, 1), &mut a_fused)
                .unwrap();
        }
        dev.synchronize().unwrap();
        assert_eq!(download_f32(&dh_ref, B * DIM), download_f32(&dh_new, B * DIM), "hidden must match bit-for-bit");
        let dn = max_abs_diff(&download_f32(&dn_ref, B * DIM), &download_f32(&dn_new, B * DIM));
        assert!(dn < 2e-6, "fused residual+rmsnorm+quant normed drift: {dn}");
        let dsc = max_abs_diff(&download_f32(&dsc_ref, B * NG), &download_f32(&dsc_new, B * NG));
        assert!(dsc < 1e-7, "fused residual+rmsnorm+quant scale drift: {dsc}");
        let qr_b = download_u8(&dq_ref, B * DIM);
        let qn_b = download_u8(&dq_new, B * DIM);
        let mut max_e4m3_diff = 0.0f32;
        for (&a, &b) in qr_b.iter().zip(&qn_b) {
            max_e4m3_diff = max_e4m3_diff.max((dluth_core::e4m3_to_f32(a) - dluth_core::e4m3_to_f32(b)).abs());
        }
        assert!(max_e4m3_diff <= 1e-4, "fused e4m3 output drift: {max_e4m3_diff}");
        for b in [dh_ref, dh_new, ds, dw, dn_ref, dn_new, dq_ref, dq_new, dsc_ref, dsc_new] {
            dev.free(b).unwrap();
        }
    }

    // 5. Direct-BF16 `l3_fp8_b128_tc_gemm_128x64_bf16` vs `l3_fp8_b128_tc_gemm_128x64` + `l3_f32_to_bf16_buf`.
    {
        const ROWS: usize = 256;
        const COLS: usize = 256;
        const B: usize = 70;
        const SMEM: u32 = 49_664;
        let w_e4m3: Vec<u8> = (0..ROWS * COLS).map(|_| dluth_core::f32_to_e4m3(next_f(10.0))).collect();
        let w_sc: Vec<f32> = (0..(ROWS / 128) * (COLS / 128)).map(|_| next_f(0.05).abs() + 0.01).collect();
        let x_e4m3: Vec<u8> = (0..B * COLS).map(|_| dluth_core::f32_to_e4m3(next_f(10.0))).collect();
        let x_sc: Vec<f32> = (0..B * (COLS / 128)).map(|_| next_f(0.05).abs() + 0.01).collect();

        let dw = upload_u8(&w_e4m3);
        let dws = upload_f32(&w_sc);
        let dx = upload_u8(&x_e4m3);
        let dxs = upload_f32(&x_sc);
        let df32 = dev.alloc(B * ROWS * 4).unwrap();
        let dbf_ref = dev.alloc(B * ROWS * 2).unwrap();
        let dbf_new = dev.alloc(B * ROWS * 2).unwrap();

        let k_f32 = module.kernel("l3_fp8_b128_tc_gemm_128x64").unwrap();
        k_f32.set_max_dynamic_shared_bytes(SMEM).unwrap();
        let k_bf16 = module.kernel("l3_fp8_b128_tc_gemm_128x64_bf16").unwrap();
        k_bf16.set_max_dynamic_shared_bytes(SMEM).unwrap();

        let (mut wp, mut wsp, mut xp, mut xsp) = (dw.handle, dws.handle, dx.handle, dxs.handle);
        let (mut f32p, mut bfrp, mut bfnp) = (df32.handle, dbf_ref.handle, dbf_new.handle);
        let (mut r_u, mut c_u, mut b_u, mut n_u) = (ROWS as u32, COLS as u32, B as u32, (B * ROWS) as u32);
        let mut a_f32: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut f32p as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
        ];
        let mut a_cvt: [*mut c_void; 3] =
            [&mut f32p as *mut _ as *mut c_void, &mut bfrp as *mut _ as *mut c_void, &mut n_u as *mut _ as *mut c_void];
        let mut a_bf16: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut bfnp as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
            &mut b_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `ROWS=256, COLS=256, B=70`; all buffers match dimensions.
        unsafe {
            k_f32.launch_with_smem((r_u / 128, b_u.div_ceil(64), 1), (256, 1, 1), SMEM, &mut a_f32).unwrap();
            module
                .kernel("l3_f32_to_bf16_buf")
                .unwrap()
                .launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut a_cvt)
                .unwrap();
            k_bf16.launch_with_smem((r_u / 128, b_u.div_ceil(64), 1), (256, 1, 1), SMEM, &mut a_bf16).unwrap();
        }
        dev.synchronize().unwrap();
        assert_eq!(
            download_u16(&dbf_ref, B * ROWS),
            download_u16(&dbf_new, B * ROWS),
            "l3_fp8_b128_tc_gemm_128x64_bf16 must match F32 + l3_f32_to_bf16_buf bit-for-bit"
        );
        for b in [dw, dws, dx, dxs, df32, dbf_ref, dbf_new] {
            dev.free(b).unwrap();
        }
    }
}

#[test]
fn ling3_cuda_phase7d_interleaved_moe_batched_indexer_and_kda_replay_match_oracles() {
    use dluth_core::{f32_to_bf16, f32_to_e4m3};
    use dluth_model::comm::{Comm, InProcessComm};
    use dluth_model::ling3::{Ling3Cpu, Ling3ExpertQuant, Ling3Ops};
    use std::ffi::c_void;
    use std::sync::Arc;

    let dev = CudaDevice::open(0).expect("open CUDA device 0");
    let module = Module::load_embedded(&dev).unwrap();

    let mut rng: u64 = 0x7D50_CAFE_BABE_1234;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };
    let upload_f32 = |v: &[f32]| {
        let b = dev.alloc(v.len() * 4).unwrap();
        // SAFETY: `f32` slice bytes match device buffer size.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        dev.upload(&b, bytes).unwrap();
        b
    };
    let upload_u16 = |v: &[u16]| {
        let b = dev.alloc(v.len() * 2).unwrap();
        // SAFETY: `u16` slice bytes match device buffer size.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 2) };
        dev.upload(&b, bytes).unwrap();
        b
    };
    let upload_u32 = |v: &[u32]| {
        let b = dev.alloc(v.len() * 4).unwrap();
        // SAFETY: `u32` slice bytes match device buffer size.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), v.len() * 4) };
        dev.upload(&b, bytes).unwrap();
        b
    };
    let upload_u8 = |v: &[u8]| {
        let b = dev.alloc(v.len()).unwrap();
        dev.upload(&b, v).unwrap();
        b
    };
    let download_f32 = |b: &_, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        // SAFETY: `f32` slice bytes match device buffer size.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), n * 4) };
        dev.download(b, bytes).unwrap();
        out
    };

    // 1. Multi-query `l3_csa_indexer_score_blocks_tc_batch` vs `l3_csa_indexer_score_blocks_tc`
    //    across all 3 KV precisions (`kv_mode = 0/1/2`) and `qb = 6, 15`.
    {
        const INH: usize = 32;
        const IDIM: usize = 128;
        const RATIO: u32 = 4;
        const MAX_BLOCKS: usize = 320;
        const POS: u32 = 1201;
        let pk_f32: Vec<f32> = (0..MAX_BLOCKS * IDIM).map(|_| next_f(1.2)).collect();
        let pk_bf16: Vec<u16> = pk_f32.iter().map(|&v| f32_to_bf16(v)).collect();
        const PK_FP8_STRIDE: usize = (IDIM + 4).next_multiple_of(16);
        let mut pk_fp8 = vec![0u8; MAX_BLOCKS * PK_FP8_STRIDE];
        for b in 0..MAX_BLOCKS {
            let row = &pk_f32[b * IDIM..(b + 1) * IDIM];
            let amax = row.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-6);
            let sc = amax / 448.0;
            let inv = 1.0 / sc;
            let dst = &mut pk_fp8[b * PK_FP8_STRIDE..(b + 1) * PK_FP8_STRIDE];
            for d in 0..IDIM {
                dst[d] = f32_to_e4m3(row[d] * inv);
            }
            dst[IDIM..IDIM + 4].copy_from_slice(&sc.to_le_bytes());
        }
        let dpk0 = upload_f32(&pk_f32);
        let dpk1 = upload_u16(&pk_bf16);
        let dpk2 = upload_u8(&pk_fp8);

        for qb in [6usize, 15usize] {
            let iq: Vec<f32> = (0..qb * INH * IDIM).map(|_| next_f(1.1)).collect();
            let iw: Vec<f32> = (0..qb * INH).map(|_| next_f(0.8) + 0.3).collect();
            let diq = upload_f32(&iq);
            let diw = upload_f32(&iw);
            let active_blocks = ((POS as usize + qb) / RATIO as usize).max(1) as u32;
            let dbs_ref = dev.alloc(qb * MAX_BLOCKS * 4).unwrap();
            let dbs_bat = dev.alloc(qb * MAX_BLOCKS * 4).unwrap();

            for (kv_mode, dpk) in [(0u32, &dpk0), (1u32, &dpk1), (2u32, &dpk2)] {
                let (mut iqp, mut iwp, mut pkp) = (diq.handle, diw.handle, dpk.handle);
                let (mut bsr, mut bsb) = (dbs_ref.handle, dbs_bat.handle);
                let (mut p_u, mut r_u, mut mb_u, mut act_u, mut qb_u, mut km_u) =
                    (POS, RATIO, MAX_BLOCKS as u32, active_blocks, qb as u32, kv_mode);
                let mut a_ref: [*mut c_void; 9] = [
                    &mut iqp as *mut _ as *mut c_void,
                    &mut iwp as *mut _ as *mut c_void,
                    &mut pkp as *mut _ as *mut c_void,
                    &mut bsr as *mut _ as *mut c_void,
                    &mut p_u as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut mb_u as *mut _ as *mut c_void,
                    &mut act_u as *mut _ as *mut c_void,
                    &mut km_u as *mut _ as *mut c_void,
                ];
                let mut a_bat: [*mut c_void; 10] = [
                    &mut iqp as *mut _ as *mut c_void,
                    &mut iwp as *mut _ as *mut c_void,
                    &mut pkp as *mut _ as *mut c_void,
                    &mut bsb as *mut _ as *mut c_void,
                    &mut p_u as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut mb_u as *mut _ as *mut c_void,
                    &mut act_u as *mut _ as *mut c_void,
                    &mut qb_u as *mut _ as *mut c_void,
                    &mut km_u as *mut _ as *mut c_void,
                ];
                // SAFETY: all buffers match `(INH=32, IDIM=128, MAX_BLOCKS=320, qb, kv_mode)`.
                unsafe {
                    module
                        .kernel("l3_csa_indexer_score_blocks_tc")
                        .unwrap()
                        .launch((act_u.div_ceil(256), qb_u, 1), (128, 1, 1), &mut a_ref)
                        .unwrap();
                    module
                        .kernel("l3_csa_indexer_score_blocks_tc_batch")
                        .unwrap()
                        .launch((act_u.div_ceil(256), 1, 1), (128, 1, 1), &mut a_bat)
                        .unwrap();
                }
                dev.synchronize().unwrap();
                let ref_v = download_f32(&dbs_ref, qb * MAX_BLOCKS);
                let bat_v = download_f32(&dbs_bat, qb * MAX_BLOCKS);
                for t in 0..qb {
                    let row_ref = &ref_v[t * MAX_BLOCKS..t * MAX_BLOCKS + active_blocks as usize];
                    let row_bat = &bat_v[t * MAX_BLOCKS..t * MAX_BLOCKS + active_blocks as usize];
                    assert_eq!(
                        row_ref, row_bat,
                        "l3_csa_indexer_score_blocks_tc_batch mismatch for qb={qb}, kv_mode={kv_mode}, t={t}"
                    );
                }
            }
            for b in [diq, diw, dbs_ref, dbs_bat] {
                dev.free(b).unwrap();
            }
        }
        for b in [dpk0, dpk1, dpk2] {
            dev.free(b).unwrap();
        }
    }

    // 2. Zero-snapshot `l3_kda_recurrent_d128_replay` vs `l3_kda_recurrent_d128_batch` (`0 ULP`).
    {
        const NH: usize = 5;
        const D: usize = 128;
        const C: usize = NH * D;
        const MAX_B: usize = 12;
        let q: Vec<f32> = (0..MAX_B * C).map(|_| next_f(1.0)).collect();
        let k: Vec<f32> = (0..MAX_B * C).map(|_| next_f(1.0)).collect();
        let v: Vec<f32> = (0..MAX_B * C).map(|_| next_f(1.0)).collect();
        let f: Vec<f32> = (0..MAX_B * C).map(|_| next_f(1.0)).collect();
        let br: Vec<f32> = (0..MAX_B * NH).map(|_| next_f(1.0)).collect();
        let g: Vec<f32> = (0..MAX_B * C).map(|_| next_f(1.0)).collect();
        let al: Vec<f32> = (0..NH).map(|_| next_f(0.4)).collect();
        let dt: Vec<f32> = (0..C).map(|_| next_f(0.5)).collect();
        let on: Vec<u16> = (0..D).map(|_| f32_to_bf16(1.0)).collect();
        let pre: Vec<f32> = (0..NH * D * D).map(|_| next_f(0.25)).collect();

        let (dq, dk, dv, df, dbr, dg, dal, ddt, don, dpre) = (
            upload_f32(&q),
            upload_f32(&k),
            upload_f32(&v),
            upload_f32(&f),
            upload_f32(&br),
            upload_f32(&g),
            upload_f32(&al),
            upload_f32(&dt),
            upload_u16(&on),
            upload_f32(&pre),
        );
        let dout_y = dev.alloc(MAX_B * C * 4).unwrap();
        let dst_rep = dev.alloc(NH * D * D * 4).unwrap();

        for keep in [1u32, 3, 6, 11] {
            let dst_ref = upload_f32(&pre);
            let (mut qp, mut kp, mut vp, mut fp, mut bp, mut gp) =
                (dq.handle, dk.handle, dv.handle, df.handle, dbr.handle, dg.handle);
            let (mut alp, mut dtp, mut onp, mut srp, mut yp) =
                (dal.handle, ddt.handle, don.handle, dst_ref.handle, dout_y.handle);
            let (mut prep, mut repp) = (dpre.handle, dst_rep.handle);
            let (mut k_u, mut nh_u) = (keep, NH as u32);
            let (mut lb, mut eps) = (-10.0f32, 1e-6f32);
            let mut null_snap: u64 = 0;

            let mut a_ref: [*mut c_void; 16] = [
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut fp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut alp as *mut _ as *mut c_void,
                &mut dtp as *mut _ as *mut c_void,
                &mut onp as *mut _ as *mut c_void,
                &mut srp as *mut _ as *mut c_void,
                &mut yp as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut lb as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut null_snap as *mut _ as *mut c_void,
            ];
            let mut a_rep: [*mut c_void; 11] = [
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut fp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut alp as *mut _ as *mut c_void,
                &mut dtp as *mut _ as *mut c_void,
                &mut prep as *mut _ as *mut c_void,
                &mut repp as *mut _ as *mut c_void,
                &mut k_u as *mut _ as *mut c_void,
                &mut nh_u as *mut _ as *mut c_void,
                &mut lb as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers match `(NH=5, D=128, keep <= 12)`.
            unsafe {
                module
                    .kernel("l3_kda_recurrent_d128_batch")
                    .unwrap()
                    .launch((nh_u, 1, 1), (512, 1, 1), &mut a_ref)
                    .unwrap();
                module
                    .kernel("l3_kda_recurrent_d128_replay")
                    .unwrap()
                    .launch((nh_u, 1, 1), (512, 1, 1), &mut a_rep)
                    .unwrap();
            }
            dev.synchronize().unwrap();
            assert_eq!(
                download_f32(&dst_ref, NH * D * D),
                download_f32(&dst_rep, NH * D * D),
                "l3_kda_recurrent_d128_replay must match l3_kda_recurrent_d128_batch bit-for-bit at keep={keep}"
            );
            dev.free(dst_ref).unwrap();
        }
        for b in [dq, dk, dv, df, dbr, dg, dal, ddt, don, dpre, dout_y, dst_rep] {
            dev.free(b).unwrap();
        }
    }

    // 3. Interleaved MoE (`e % 3 == rank`) across 3 ranks vs contiguous 9-expert single-rank oracle
    //    for both grouped decode (`batch = 6`) and Blackwell K=256 TC prefill (`batch = 72`).
    {
        const N_EXP: usize = 9;
        const WORLD: usize = 3;
        const H: usize = 256;
        const EI: usize = 256;
        const TK: usize = 4;
        let mut crng: u64 = 0x517C_C1B7_2722_0A95;
        let mut mk_codes = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    crng = crng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    let lo = ((crng >> 32) & 0xf) as u8;
                    crng = crng.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let hi = ((crng >> 32) & 0xf) as u8;
                    (hi << 4) | lo
                })
                .collect()
        };
        let gc = mk_codes(N_EXP * EI * (H / 2));
        let gs: Vec<u8> = (0..N_EXP * EI * (H / 16)).map(|_| f32_to_e4m3(next_f(1.0).abs() + 0.25) & 0x7f).collect();
        let gf: Vec<f32> = (0..N_EXP).map(|_| 0.04 + next_f(0.01).abs()).collect();
        let uc = mk_codes(N_EXP * EI * (H / 2));
        let us: Vec<u8> = (0..N_EXP * EI * (H / 16)).map(|_| f32_to_e4m3(next_f(1.0).abs() + 0.25) & 0x7f).collect();
        let uf: Vec<f32> = (0..N_EXP).map(|_| 0.04 + next_f(0.01).abs()).collect();
        let dc = mk_codes(N_EXP * H * (EI / 2));
        let ds: Vec<u8> = (0..N_EXP * H * (EI / 16)).map(|_| f32_to_e4m3(next_f(1.0).abs() + 0.25) & 0x7f).collect();
        let df: Vec<f32> = (0..N_EXP).map(|_| 0.04 + next_f(0.01).abs()).collect();

        let slice_interleaved = |all: &[u8], per_exp: usize, r: usize| -> Vec<u8> {
            let mut out = Vec::new();
            for e in (r..N_EXP).step_by(WORLD) {
                out.extend_from_slice(&all[e * per_exp..(e + 1) * per_exp]);
            }
            out
        };
        let slice_interleaved_f32 =
            |all: &[f32], r: usize| -> Vec<f32> { (r..N_EXP).step_by(WORLD).map(|e| all[e]).collect() };

        for (batch, use_tc) in [(6usize, false), (72usize, true)] {
            let total_slots = batch * TK;
            let x: Vec<f32> = (0..batch * H).map(|_| next_f(0.7)).collect();
            let eids: Vec<u32> =
                (0..batch).flat_map(|t| (0..TK).map(move |k| ((t * 3 + k * 2) % N_EXP) as u32)).collect();
            let ewts: Vec<f32> = (0..total_slots).map(|_| 0.15 + next_f(0.1).abs()).collect();
            let (dx, dids, dwts) = (upload_f32(&x), upload_u32(&eids), upload_f32(&ewts));

            let run_one = |gcv: &[u8],
                           gsv: &[u8],
                           gfv: &[f32],
                           ucv: &[u8],
                           usv: &[u8],
                           ufv: &[f32],
                           dcv: &[u8],
                           dsv: &[u8],
                           dfv: &[f32],
                           ls_encoded: u32,
                           lc: usize|
             -> Vec<f32> {
                let (dgc, dgs, dgf) = (upload_u8(gcv), upload_u8(gsv), upload_f32(gfv));
                let (duc, dus, duf) = (upload_u8(ucv), upload_u8(usv), upload_f32(ufv));
                let (ddc, dds, ddf) = (upload_u8(dcv), upload_u8(dsv), upload_f32(dfv));
                let dout = upload_f32(&vec![0.0f32; batch * H]);
                let (mut gcp, mut gsp, mut gfp) = (dgc.handle, dgs.handle, dgf.handle);
                let (mut ucp, mut usp, mut ufp) = (duc.handle, dus.handle, duf.handle);
                let (mut dcp, mut dsp, mut dfp) = (ddc.handle, dds.handle, ddf.handle);
                let (mut xp, mut idp, mut wtp, mut op) = (dx.handle, dids.handle, dwts.handle, dout.handle);
                let (mut b_u, mut tk_u, mut ls_u, mut lc_u) = (batch as u32, TK as u32, ls_encoded, lc as u32);
                let (mut ei_u, mut h_u, mut lim) = (EI as u32, H as u32, 10.0f32);

                if !use_tc {
                    let dact = dev.alloc(total_slots * EI * 4).unwrap();
                    let dslots = dev.alloc(total_slots * H * 4).unwrap();
                    let dmeta = dev.alloc(total_slots * 2 * 4).unwrap();
                    let dtoks = dev.alloc(total_slots * 8 * 4).unwrap();
                    let dtslots = dev.alloc(total_slots * 8 * 4).unwrap();
                    let dnt = dev.alloc(4).unwrap();
                    let (mut actp, mut slp, mut tmp, mut ttp, mut tsp, mut ntp) =
                        (dact.handle, dslots.handle, dmeta.handle, dtoks.handle, dtslots.handle, dnt.handle);
                    let mut b_args: [*mut c_void; 9] = [
                        &mut idp as *mut _ as *mut c_void,
                        &mut tmp as *mut _ as *mut c_void,
                        &mut ttp as *mut _ as *mut c_void,
                        &mut tsp as *mut _ as *mut c_void,
                        &mut ntp as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                        &mut tk_u as *mut _ as *mut c_void,
                        &mut ls_u as *mut _ as *mut c_void,
                        &mut lc_u as *mut _ as *mut c_void,
                    ];
                    let mut g1: [*mut c_void; 16] = [
                        &mut gcp as *mut _ as *mut c_void,
                        &mut gsp as *mut _ as *mut c_void,
                        &mut gfp as *mut _ as *mut c_void,
                        &mut ucp as *mut _ as *mut c_void,
                        &mut usp as *mut _ as *mut c_void,
                        &mut ufp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut tmp as *mut _ as *mut c_void,
                        &mut ttp as *mut _ as *mut c_void,
                        &mut tsp as *mut _ as *mut c_void,
                        &mut ntp as *mut _ as *mut c_void,
                        &mut actp as *mut _ as *mut c_void,
                        &mut ei_u as *mut _ as *mut c_void,
                        &mut h_u as *mut _ as *mut c_void,
                        &mut tk_u as *mut _ as *mut c_void,
                        &mut lim as *mut _ as *mut c_void,
                    ];
                    let mut g2: [*mut c_void; 13] = [
                        &mut dcp as *mut _ as *mut c_void,
                        &mut dsp as *mut _ as *mut c_void,
                        &mut dfp as *mut _ as *mut c_void,
                        &mut actp as *mut _ as *mut c_void,
                        &mut wtp as *mut _ as *mut c_void,
                        &mut tmp as *mut _ as *mut c_void,
                        &mut ttp as *mut _ as *mut c_void,
                        &mut tsp as *mut _ as *mut c_void,
                        &mut ntp as *mut _ as *mut c_void,
                        &mut slp as *mut _ as *mut c_void,
                        &mut h_u as *mut _ as *mut c_void,
                        &mut ei_u as *mut _ as *mut c_void,
                        &mut tk_u as *mut _ as *mut c_void,
                    ];
                    let mut gr: [*mut c_void; 7] = [
                        &mut slp as *mut _ as *mut c_void,
                        &mut idp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut h_u as *mut _ as *mut c_void,
                        &mut tk_u as *mut _ as *mut c_void,
                        &mut ls_u as *mut _ as *mut c_void,
                        &mut lc_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: grouped MoE buffers match `(batch, H=256, EI=256, TK=4)`.
                    unsafe {
                        module
                            .kernel("l3_moe_build_tiles")
                            .unwrap()
                            .launch((1, 1, 1), (256, 1, 1), &mut b_args)
                            .unwrap();
                        module
                            .kernel("l3_moe_nvfp4_grouped_gate_up_swiglu")
                            .unwrap()
                            .launch((ei_u.div_ceil(8), total_slots as u32, 1), (128, 1, 1), &mut g1)
                            .unwrap();
                        module
                            .kernel("l3_moe_nvfp4_grouped_down_slots")
                            .unwrap()
                            .launch((h_u.div_ceil(8), total_slots as u32, 1), (128, 1, 1), &mut g2)
                            .unwrap();
                        module
                            .kernel("l3_moe_reduce_slots_accum")
                            .unwrap()
                            .launch((h_u.div_ceil(256), b_u, 1), (256, 1, 1), &mut gr)
                            .unwrap();
                    }
                    dev.synchronize().unwrap();
                    for b in [dact, dslots, dmeta, dtoks, dtslots, dnt] {
                        dev.free(b).unwrap();
                    }
                } else {
                    let max_jobs = (lc + total_slots / 64).max(1);
                    let djobs = dev.alloc(max_jobs * 130 * 4).unwrap();
                    let dlt = dev.alloc(total_slots * 4).unwrap();
                    let dlw = dev.alloc(total_slots * 4).unwrap();
                    let dnj = dev.alloc(4).unwrap();
                    let dlh = dev.alloc(4).unwrap();
                    let dact = dev.alloc(total_slots * EI * 4).unwrap();
                    let dxc = dev.alloc(3 * batch * (H / 2)).unwrap();
                    let dxs = dev.alloc(3 * batch * (H / 16)).unwrap();
                    let dxg = dev.alloc(batch * 2 * 4).unwrap();
                    let dac = dev.alloc(3 * total_slots * (EI / 2)).unwrap();
                    let das = dev.alloc(3 * total_slots * (EI / 16)).unwrap();
                    let dag = dev.alloc(total_slots * 2 * 4).unwrap();
                    let (mut jbp, mut ltp, mut lwp, mut njp, mut lhp) =
                        (djobs.handle, dlt.handle, dlw.handle, dnj.handle, dlh.handle);
                    let (mut xcp, mut xsp, mut xgp) = (dxc.handle, dxs.handle, dxg.handle);
                    let (mut acp, mut asp, mut agp) = (dac.handle, das.handle, dag.handle);
                    let mut actp = dact.handle;
                    let mut null_u32: u64 = 0;
                    let mut ts_u = total_slots as u32;
                    let mut bj: [*mut c_void; 11] = [
                        &mut idp as *mut _ as *mut c_void,
                        &mut wtp as *mut _ as *mut c_void,
                        &mut jbp as *mut _ as *mut c_void,
                        &mut ltp as *mut _ as *mut c_void,
                        &mut lwp as *mut _ as *mut c_void,
                        &mut njp as *mut _ as *mut c_void,
                        &mut lhp as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                        &mut tk_u as *mut _ as *mut c_void,
                        &mut ls_u as *mut _ as *mut c_void,
                        &mut lc_u as *mut _ as *mut c_void,
                    ];
                    let mut qx: [*mut c_void; 7] = [
                        &mut xp as *mut _ as *mut c_void,
                        &mut xcp as *mut _ as *mut c_void,
                        &mut xsp as *mut _ as *mut c_void,
                        &mut xgp as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                        &mut null_u32 as *mut _ as *mut c_void,
                        &mut h_u as *mut _ as *mut c_void,
                    ];
                    let mut tc1: [*mut c_void; 16] = [
                        &mut gcp as *mut _ as *mut c_void,
                        &mut gsp as *mut _ as *mut c_void,
                        &mut gfp as *mut _ as *mut c_void,
                        &mut ucp as *mut _ as *mut c_void,
                        &mut usp as *mut _ as *mut c_void,
                        &mut ufp as *mut _ as *mut c_void,
                        &mut xcp as *mut _ as *mut c_void,
                        &mut xsp as *mut _ as *mut c_void,
                        &mut xgp as *mut _ as *mut c_void,
                        &mut jbp as *mut _ as *mut c_void,
                        &mut njp as *mut _ as *mut c_void,
                        &mut actp as *mut _ as *mut c_void,
                        &mut ei_u as *mut _ as *mut c_void,
                        &mut h_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                        &mut lim as *mut _ as *mut c_void,
                    ];
                    let mut qa: [*mut c_void; 7] = [
                        &mut actp as *mut _ as *mut c_void,
                        &mut acp as *mut _ as *mut c_void,
                        &mut asp as *mut _ as *mut c_void,
                        &mut agp as *mut _ as *mut c_void,
                        &mut ts_u as *mut _ as *mut c_void,
                        &mut lhp as *mut _ as *mut c_void,
                        &mut ei_u as *mut _ as *mut c_void,
                    ];
                    let mut tc2: [*mut c_void; 14] = [
                        &mut dcp as *mut _ as *mut c_void,
                        &mut dsp as *mut _ as *mut c_void,
                        &mut dfp as *mut _ as *mut c_void,
                        &mut acp as *mut _ as *mut c_void,
                        &mut asp as *mut _ as *mut c_void,
                        &mut agp as *mut _ as *mut c_void,
                        &mut jbp as *mut _ as *mut c_void,
                        &mut ltp as *mut _ as *mut c_void,
                        &mut lwp as *mut _ as *mut c_void,
                        &mut njp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut h_u as *mut _ as *mut c_void,
                        &mut ei_u as *mut _ as *mut c_void,
                        &mut ts_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: TC K=256 MoE buffers match `(batch=72, H=256, EI=256, TK=4)`.
                    unsafe {
                        module.kernel("l3_moe_build_jobs64").unwrap().launch((1, 1, 1), (256, 1, 1), &mut bj).unwrap();
                        module
                            .kernel("l3_nvfp4_quantize_acts_3p")
                            .unwrap()
                            .launch((b_u, 1, 1), (32, 1, 1), &mut qx)
                            .unwrap();
                        module
                            .kernel("l3_moe_nvfp4_tc_gate_up_swiglu_k256")
                            .unwrap()
                            .launch(((max_jobs * (EI / 32)) as u32, 1, 1), (128, 1, 1), &mut tc1)
                            .unwrap();
                        module
                            .kernel("l3_nvfp4_quantize_acts_3p")
                            .unwrap()
                            .launch((ts_u, 1, 1), (32, 1, 1), &mut qa)
                            .unwrap();
                        module
                            .kernel("l3_moe_nvfp4_tc_down_accum_k256")
                            .unwrap()
                            .launch(((max_jobs * (H / 64)) as u32, 1, 1), (128, 1, 1), &mut tc2)
                            .unwrap();
                    }
                    dev.synchronize().unwrap();
                    for b in [djobs, dlt, dlw, dnj, dlh, dact, dxc, dxs, dxg, dac, das, dag] {
                        dev.free(b).unwrap();
                    }
                }
                let out = download_f32(&dout, batch * H);
                for b in [dgc, dgs, dgf, duc, dus, duf, ddc, dds, ddf, dout] {
                    dev.free(b).unwrap();
                }
                out
            };

            let oracle = run_one(&gc, &gs, &gf, &uc, &us, &uf, &dc, &ds, &df, 0, N_EXP);
            let mut sum = vec![0.0f32; batch * H];
            for r in 0..WORLD {
                let ls_interleaved = 0x8000_0000u32 | ((r as u32) << 16) | (WORLD as u32);
                let part = run_one(
                    &slice_interleaved(&gc, EI * (H / 2), r),
                    &slice_interleaved(&gs, EI * (H / 16), r),
                    &slice_interleaved_f32(&gf, r),
                    &slice_interleaved(&uc, EI * (H / 2), r),
                    &slice_interleaved(&us, EI * (H / 16), r),
                    &slice_interleaved_f32(&uf, r),
                    &slice_interleaved(&dc, H * (EI / 2), r),
                    &slice_interleaved(&ds, H * (EI / 16), r),
                    &slice_interleaved_f32(&df, r),
                    ls_interleaved,
                    N_EXP / WORLD,
                );
                for (a, b) in sum.iter_mut().zip(part) {
                    *a += b;
                }
            }
            let diff = max_abs_diff(&oracle, &sum);
            assert!(
                diff < 1e-4,
                "interleaved EP=3 MoE (batch={batch}, tc={use_tc}) drift vs contiguous oracle: {diff}"
            );
            for b in [dx, dids, dwts] {
                dev.free(b).unwrap();
            }
        }
    }

    // 4. End-to-end 3-rank shard v2 (`save_shard` -> `load_shard`) + 12-token verify with partial
    //    O(1) `commit_verified(7)` matches `Ling3Cpu` oracle.
    {
        let dir = fixture_dir();
        let tmp = std::env::temp_dir().join(format!("dluth_ling3_p7d_v2_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let prompt: Vec<u32> = vec![3, 17, 42, 9, 88, 12];
        let verify_seq: Vec<u32> = vec![5, 11, 23, 7, 19, 31, 41, 53, 61, 71, 83, 97];
        let keep = 7usize;
        let next_tok = 29u32;

        let mut cpu = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
        let _ = cpu.prefill(&prompt).unwrap();
        let _ = cpu.prefill(&verify_seq[..keep]).unwrap();
        let cpu_after = cpu.step(next_tok).unwrap();

        // Save v2 interleaved shards for all 3 ranks and verify header version == 2.
        let shard_paths: Vec<std::path::PathBuf> = (0..3)
            .map(|r| {
                let p = tmp.join(format!("rank{r}.dluth"));
                Ling3Cuda::save_shard(&dev, &module, &dir, &p, r, 3, Ling3ExpertQuant::Native).unwrap();
                let hdr = std::fs::read(&p).unwrap();
                assert_eq!(&hdr[0..8], b"DLUTH3S1");
                assert_eq!(u32::from_le_bytes(hdr[8..12].try_into().unwrap()), 2, "world=3 shard must be version 2");
                p
            })
            .collect();

        let comms = InProcessComm::new_group(3).unwrap();
        let handles: Vec<_> = (0..3)
            .map(|r| {
                let p = shard_paths[r].clone();
                let c: Arc<dyn Comm> = comms[r].clone();
                let pr = prompt.clone();
                let vs = verify_seq.clone();
                std::thread::spawn(move || {
                    let d = CudaDevice::open(0).unwrap();
                    let m = Module::load_embedded(&d).unwrap();
                    let mut gpu = Ling3Cuda::load_shard(&d, &m, &p, 64, c).unwrap();
                    assert_eq!(gpu.verify_cap(), 16, "O(1) verify_cap must cover 16 tokens");
                    let _ = gpu.prefill(&pr).unwrap();
                    let _ = gpu.verify_tokens_greedy(&vs).unwrap();
                    gpu.commit_verified(keep).unwrap();
                    assert_eq!(gpu.pos(), pr.len() + keep);
                    gpu.step(next_tok).unwrap()
                })
            })
            .collect();
        let r0_after = handles.into_iter().map(|h| h.join().unwrap()).next().unwrap();
        let d_after = max_abs_diff(&cpu_after, &r0_after);
        assert!(d_after < 5e-3, "3-rank shard v2 + 12-token partial commit_verified(7) drift vs CPU: {d_after}");
        let _ = std::fs::remove_dir_all(&tmp);
    }
}

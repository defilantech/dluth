//! GPU-vs-CPU parity tests for NemoChonk on AMD Strix Halo (`gfx1151`).
//!
//! 1. `tiny_nemochonk_gpu_matches_cpu_oracle_and_golden`: compares `HipNemoChonkOps` against
//!    `NemoChonkCpu` AND `tests/fixtures/tiny-nemochonk/golden.json` across the 6-token prompt
//!    and 6 greedy decode steps (exercising GDP Householder-3, Wide Residuals, DSA sparse
//!    selection with `seq > topk`, dense clamped squared-ReLU FFN, and MXFP4 Shortcut MoE).
//! 2. `real_nemochonk_gpu_matches_cpu_and_measures_decode` (`#[ignore]`): loads the real 95.2B
//!    checkpoint from `DLUTH_NEMOCHONK_95B` onto `gfx1151`, checks coherent reasoning/output,
//!    and prints measured prefill and decode throughput.

use dluth_hip::{HipDevice, HipNemoChonk, HipNemoChonkOps, HipNemoChonkVision, Module, NemoChonkLinearQuant};
use dluth_model::nemochonk::{
    encode_single_turn, load_config, CpuNemoChonkVision, NemoChonkCpu, NemoChonkEffort, NemoChonkOps,
    NemoChonkVisionEncoder, SpecialTokenPolicy, TekkenTokenizer,
};
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;
use std::time::Instant;

fn tiny_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-nemochonk")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

#[test]
fn tiny_nemochonk_gpu_matches_cpu_oracle_and_golden() {
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let dir = tiny_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let mut cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let gpu_ops = HipNemoChonkOps::load(&dev, &module, cfg, &weights, 64).unwrap();
    let mut gpu = HipNemoChonk::from_ops(gpu_ops);

    let mut cpu_logits = cpu.step_batch(&prompt).unwrap();
    let mut gpu_logits = gpu.step_batch(&prompt).unwrap();

    for (step_idx, step) in steps.iter().enumerate() {
        let max_diff = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "step {step_idx}: GPU vs CPU max logit diff {max_diff}");

        let lp = log_softmax(&gpu_logits);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "step {step_idx}: GPU top token mismatch");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(diff <= 1e-4, "step {step_idx} token {id}: GPU logprob {} vs golden {want_lp}", lp[id]);
        }

        if step_idx + 1 < steps.len() {
            cpu_logits = cpu.step(want_tok).unwrap();
            gpu_logits = gpu.step(want_tok).unwrap();
        }
    }

    // Also verify reset + step_greedy matches golden tokens identically.
    gpu.reset();
    let (&last, prefix) = prompt.split_last().unwrap();
    for &tid in prefix {
        gpu.step_no_logits(tid).unwrap();
    }
    let mut cur = last;
    for (step_idx, step) in steps.iter().enumerate() {
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got = gpu.ops_mut().step_greedy(cur).unwrap();
        assert_eq!(got, want_tok, "step_greedy mismatch at step {step_idx}");
        cur = want_tok;
    }
}

#[test]
fn tiny_nemochonk_gpu_mtp_and_speculative_match_cpu_oracle() {
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let dir = tiny_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let first_tok = golden["steps"][0]["token"].as_u64().unwrap() as u32;
    let mtp_steps = golden["mtp_steps"].as_array().unwrap();

    let mut cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let gpu_ops = HipNemoChonkOps::load(&dev, &module, cfg.clone(), &weights, 64).unwrap();
    let mut gpu = HipNemoChonk::from_ops(gpu_ops);

    let cpu_p = cpu.step_batch(&prompt).unwrap();
    let gpu_p = gpu.step_batch(&prompt).unwrap();
    let p_diff = cpu_p.iter().zip(&gpu_p).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(p_diff < 1e-4, "batched prefill GPU vs CPU max diff {p_diff}");

    let (cpu_d, cpu_dl) = cpu.ops_mut().draft_mtp(first_tok, 3, true).unwrap();
    let (gpu_d, gpu_dl) = gpu.ops_mut().draft_mtp(first_tok, 3, true).unwrap();
    assert_eq!(gpu_d, cpu_d, "GPU vs CPU MTP draft token mismatch");
    for (d, step) in mtp_steps.iter().enumerate() {
        let want_tok = step["token"].as_u64().unwrap() as u32;
        assert_eq!(gpu_d[d], want_tok, "MTP depth {d}: GPU top token mismatch");
        let max_diff = cpu_dl[d].iter().zip(&gpu_dl[d]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "MTP depth {d}: GPU vs CPU max logit diff {max_diff}");
    }

    // GPU speculative greedy decode must match plain greedy decode AND CPU oracle token for token.
    let mut cpu_toks = Vec::new();
    cpu.generate_speculative(&prompt, 12, 2, 0, &mut |t| cpu_toks.push(t)).unwrap();

    let mut gpu_plain = Vec::new();
    let s0 = gpu.ops_mut().generate_greedy_speculative(&prompt, 12, 2, 0, &mut |t| gpu_plain.push(t)).unwrap();
    assert_eq!(gpu_plain, cpu_toks, "GPU plain greedy must match CPU");
    assert_eq!(s0.drafted, 0);

    let mut gpu_spec = Vec::new();
    let s3 = gpu.ops_mut().generate_greedy_speculative(&prompt, 12, 2, 3, &mut |t| gpu_spec.push(t)).unwrap();
    assert_eq!(gpu_spec, cpu_toks, "GPU MTP speculative decode must match CPU/plain token for token");
    assert!(s3.drafted > 0, "GPU MTP speculative decode must draft tokens");

    // Verify explicit partial rollback (accept = 0, 1, 2) matches CPU oracle within 1e-4.
    for accept in 0..=2usize {
        let mut ref_cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
        let _ = ref_cpu.step_batch(&prompt).unwrap();
        gpu.reset();
        let _ = gpu.step_batch(&prompt).unwrap();

        let verify_seq = [10u32, 20, 30, 40];
        let v_cpu = ref_cpu.ops_mut().verify_batch(&verify_seq).unwrap();
        let v_gpu = gpu.ops_mut().verify_batch(&verify_seq).unwrap();
        for (i, (c, g)) in v_cpu.iter().zip(&v_gpu).enumerate() {
            let diff = c.iter().zip(g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(diff < 1e-4, "verify_batch[{i}] GPU vs CPU diff {diff}");
        }
        ref_cpu.ops_mut().commit_verified(accept).unwrap();
        gpu.ops_mut().commit_verified(accept).unwrap();

        let ref_next = ref_cpu.step(55).unwrap();
        let gpu_next = gpu.step(55).unwrap();
        let next_diff = ref_next.iter().zip(&gpu_next).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(next_diff < 1e-4, "post-rollback(accept={accept}) target diff {next_diff}");

        let (rd, rdl) = ref_cpu.ops_mut().draft_mtp(77, 2, true).unwrap();
        let (gd, gdl) = gpu.ops_mut().draft_mtp(77, 2, true).unwrap();
        assert_eq!(gd, rd, "post-rollback(accept={accept}) MTP draft tokens diverged");
        for d in 0..2 {
            let mdiff = rdl[d].iter().zip(&gdl[d]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(mdiff < 1e-4, "post-rollback(accept={accept}) MTP depth {d} diff {mdiff}");
        }
    }
}

#[test]
fn tiny_nemochonk_gpu_vision_and_multimodal_match_cpu_oracle() {
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let dir = tiny_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let vis = &golden["vision"];
    let grid_h = vis["grid_h"].as_u64().unwrap() as usize;
    let grid_w = vis["grid_w"].as_u64().unwrap() as usize;
    let patches: Vec<f32> = vis["patches"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32))
        .collect();

    let cpu_vis = CpuNemoChonkVision::load(&cfg, &weights).unwrap();
    let gpu_vis = HipNemoChonkVision::load(&dev, &module, &cfg, &weights).unwrap();
    let cpu_embeds = cpu_vis.encode(&patches, grid_h, grid_w).unwrap();
    let gpu_embeds = gpu_vis.encode(&patches, grid_h, grid_w).unwrap();
    assert_eq!(gpu_embeds.len(), cpu_embeds.len());
    let emb_diff = cpu_embeds.iter().zip(&gpu_embeds).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(emb_diff < 1e-4, "GPU vs CPU vision embeddings max diff {emb_diff}");

    let mm_tokens: Vec<u32> = vis["mm_tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want_tok = vis["mm_step"]["token"].as_u64().unwrap() as u32;
    let image_token_id = cfg.vision.unwrap().image_token_id;

    let mut cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let gpu_ops = HipNemoChonkOps::load(&dev, &module, cfg, &weights, 64).unwrap();
    let mut gpu = HipNemoChonk::from_ops(gpu_ops);

    let cpu_logits = cpu.step_mixed_batch(&mm_tokens, image_token_id, &cpu_embeds).unwrap();
    let gpu_logits = gpu.step_mixed_batch(&mm_tokens, image_token_id, &gpu_embeds).unwrap();
    let ldiff = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(ldiff < 1e-4, "GPU vs CPU multimodal prefill logits max diff {ldiff}");
    let got_tok = gpu_logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
    assert_eq!(got_tok, want_tok, "GPU multimodal step top token mismatch");

    // Verify MTP drafting right after multimodal prefill matches CPU oracle within 1e-4.
    let (cd, cdl) = cpu.ops_mut().draft_mtp(want_tok, 2, true).unwrap();
    let (gd, gdl) = gpu.ops_mut().draft_mtp(want_tok, 2, true).unwrap();
    assert_eq!(gd, cd, "post-multimodal MTP draft tokens diverged");
    for d in 0..2 {
        let mdiff = cdl[d].iter().zip(&gdl[d]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(mdiff < 1e-4, "post-multimodal MTP depth {d} GPU vs CPU diff {mdiff}");
    }
}

#[test]
fn nemochonk_gpu_prefill_fast_paths_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use dluth_kernels::nemochonk::{
        clamped_relu2_inplace, gdp_step, rmsnorm_gated_after, sparse_mqa_step, GdpDims, GdpState,
    };
    use std::ffi::c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let ptr_arg = |p: &mut u64| -> *mut c_void { (p as *mut u64).cast() };
    let u32_arg = |v: &mut u32| -> *mut c_void { (v as *mut u32).cast() };
    let f32_arg = |v: &mut f32| -> *mut c_void { (v as *mut f32).cast() };

    let upload_f32 = |data: &[f32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u16 = |data: &[u16]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 2).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u32 = |data: &[u32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u8 = |data: &[u8]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len()).unwrap();
        dev.upload(&buf, data).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };
    let download_u32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<u32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
    };

    let mut seed: u64 = 0x5EED_C0DE_1151_952Bu64;
    let mut next_f32 = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // 1. Software-pipelined `f32_to_bf16` + `matmul_bf16_wmma` (`BM=128, BN=64, BK=64`)
    //    with non-tile-aligned batch=144, rows=144 and 3 K-tiles (cols=192), relu2=false and true.
    {
        let (batch, rows, cols) = (144usize, 144usize, 192usize);
        let x: Vec<f32> = (0..batch * cols).map(|_| next_f32(0.5)).collect();
        let w_f32: Vec<f32> = (0..rows * cols).map(|_| next_f32(0.25)).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let d_x = upload_f32(&x);
        let d_x_bf16 = dev.alloc(batch * cols * 2).unwrap();
        let d_w = upload_u16(&w_bf16);
        let d_out = dev.alloc(batch * rows * 4).unwrap();

        let k_cast = module.kernel("nemochonk_f32_to_bf16").unwrap();
        let k_wmma = module.kernel("nemochonk_matmul_bf16_wmma").unwrap();

        let mut src_p = d_x.handle;
        let mut dst_p = d_x_bf16.handle;
        let mut n = (batch * cols) as u32;
        let mut c_args = [ptr_arg(&mut src_p), ptr_arg(&mut dst_p), u32_arg(&mut n)];
        // SAFETY: `d_x` holds `n` f32s and `d_x_bf16` holds `n` u16s (`n % 8 == 0`).
        unsafe { k_cast.launch(((n / 8).div_ceil(256), 1, 1), (256, 1, 1), &mut c_args) }.unwrap();

        for relu2 in [false, true] {
            let mut w_p = d_w.handle;
            let mut xb_p = d_x_bf16.handle;
            let mut o_p = d_out.handle;
            let mut r = rows as u32;
            let mut c = cols as u32;
            let mut b = batch as u32;
            let mut apply = u32::from(relu2);
            let mut clamp = 15.0f32;
            let mut args = [
                ptr_arg(&mut w_p),
                ptr_arg(&mut xb_p),
                ptr_arg(&mut o_p),
                u32_arg(&mut r),
                u32_arg(&mut c),
                u32_arg(&mut b),
                u32_arg(&mut apply),
                f32_arg(&mut clamp),
            ];
            // SAFETY: `cols % 64 == 0`, buffers match `rows`, `cols`, `batch`.
            unsafe { k_wmma.launch((b.div_ceil(128), r.div_ceil(64), 1), (256, 1, 1), &mut args) }.unwrap();
            let got = download_f32(&d_out, batch * rows);

            let mut max_diff = 0.0f32;
            for bi in 0..batch {
                let mut ref_row = vec![0.0f32; rows];
                for (ri, out_slot) in ref_row.iter_mut().enumerate() {
                    let mut sum = 0.0f32;
                    for ci in 0..cols {
                        let xv = bf16_to_f32(f32_to_bf16(x[bi * cols + ci]));
                        let wv = bf16_to_f32(w_bf16[ri * cols + ci]);
                        sum += xv * wv;
                    }
                    *out_slot = sum;
                }
                if relu2 {
                    clamped_relu2_inplace(&mut ref_row, clamp);
                }
                for ri in 0..rows {
                    max_diff = max_diff.max((got[bi * rows + ri] - ref_row[ri]).abs());
                }
            }
            assert!(max_diff < 5e-4, "matmul_bf16_wmma (relu2={relu2}) max diff {max_diff}");
        }
        dev.free(d_x).unwrap();
        dev.free(d_x_bf16).unwrap();
        dev.free(d_w).unwrap();
        dev.free(d_out).unwrap();
    }

    // 2. Load-balanced `moe_group_slots` (`tile_m = 32`) + chained BF16-mid `moe_mxfp4_grouped_wmma`
    //    (`w1` writes BF16 `exp_mid`, `w2` reads BF16 `exp_mid` and writes FP32 `exp_out`).
    {
        let (batch, top_k, num_experts) = (64usize, 4usize, 6usize);
        let (latent_dim, hidden_dim) = (128usize, 256usize);
        let total_slots = batch * top_k;
        let max_tiles = total_slots.min(num_experts) + total_slots / 32 + 1;

        let e2m1_lut: [f32; 16] =
            [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
        let e8m0 = |code: u8| -> f32 { f32::from_bits((code as u32) << 23) };

        let x: Vec<f32> = (0..batch * latent_dim).map(|_| next_f32(0.4)).collect();
        let topk_ids: Vec<u32> = (0..total_slots)
            .map(|s| {
                // Force expert 0 to exceed 32 slots (multi-tile splitting) while covering all 6 experts.
                if s % 4 == 0 {
                    0
                } else {
                    ((s * 5 + 1) % num_experts) as u32
                }
            })
            .collect();

        let make_mxfp4 = |ne: usize, r: usize, c: usize, seed_ref: &mut u64| -> (Vec<u8>, Vec<u8>) {
            let mut codes = vec![0u8; ne * r * (c / 2)];
            let mut scales = vec![0u8; ne * r * (c / 32)];
            for b in &mut codes {
                *seed_ref = seed_ref.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (*seed_ref >> 56) as u8;
            }
            for s in &mut scales {
                *seed_ref = seed_ref.wrapping_mul(6364136223846793005).wrapping_add(1);
                *s = 122 + ((*seed_ref >> 60) as u8 % 5);
            }
            (codes, scales)
        };
        let mut m_seed: u64 = 0x1234_5678_9ABC_DEF0u64;
        let (w1_codes, w1_scales) = make_mxfp4(num_experts, hidden_dim, latent_dim, &mut m_seed);
        let (w2_codes, w2_scales) = make_mxfp4(num_experts, latent_dim, hidden_dim, &mut m_seed);

        let d_x = upload_f32(&x);
        let d_x_bf16 = dev.alloc(batch * latent_dim * 2).unwrap();
        let d_ids = upload_u32(&topk_ids);
        let d_off = dev.alloc((num_experts + 1) * 4).unwrap();
        let d_ss = dev.alloc(total_slots * 4).unwrap();
        let d_act = dev.alloc(num_experts * 4).unwrap();
        let d_nact = dev.alloc(4).unwrap();
        let d_teid = dev.alloc(max_tiles * 4).unwrap();
        let d_tstart = dev.alloc(max_tiles * 4).unwrap();
        let d_tcnt = dev.alloc(max_tiles * 4).unwrap();
        let d_nt = dev.alloc(4).unwrap();
        let d_w1c = upload_u8(&w1_codes);
        let d_w1s = upload_u8(&w1_scales);
        let d_w2c = upload_u8(&w2_codes);
        let d_w2s = upload_u8(&w2_scales);
        let d_mid = dev.alloc(total_slots * hidden_dim * 4).unwrap();
        let d_out = dev.alloc(total_slots * latent_dim * 4).unwrap();

        let k_cast = module.kernel("nemochonk_f32_to_bf16").unwrap();
        let k_grp = module.kernel("nemochonk_moe_group_slots").unwrap();
        let k_moe = module.kernel("nemochonk_moe_mxfp4_grouped_wmma").unwrap();

        let mut sp = d_x.handle;
        let mut dp = d_x_bf16.handle;
        let mut n = (batch * latent_dim) as u32;
        let mut ca = [ptr_arg(&mut sp), ptr_arg(&mut dp), u32_arg(&mut n)];
        // SAFETY: `d_x` holds `n` f32s and `d_x_bf16` holds `n` u16s.
        unsafe { k_cast.launch(((n / 8).div_ceil(256), 1, 1), (256, 1, 1), &mut ca) }.unwrap();

        let mut p_ids = d_ids.handle;
        let mut p_off = d_off.handle;
        let mut p_ss = d_ss.handle;
        let mut p_act = d_act.handle;
        let mut p_nact = d_nact.handle;
        let mut p_teid = d_teid.handle;
        let mut p_tstart = d_tstart.handle;
        let mut p_tcnt = d_tcnt.handle;
        let mut p_nt = d_nt.handle;
        let mut ts = total_slots as u32;
        let mut ne = num_experts as u32;
        let mut tm = 32u32;
        let mut g_args = [
            ptr_arg(&mut p_ids),
            ptr_arg(&mut p_off),
            ptr_arg(&mut p_ss),
            ptr_arg(&mut p_act),
            ptr_arg(&mut p_nact),
            ptr_arg(&mut p_teid),
            ptr_arg(&mut p_tstart),
            ptr_arg(&mut p_tcnt),
            ptr_arg(&mut p_nt),
            u32_arg(&mut ts),
            u32_arg(&mut ne),
            u32_arg(&mut tm),
        ];
        // SAFETY: tile buffers hold `max_tiles`, `num_experts <= 512`.
        unsafe { k_grp.launch((1, 1, 1), (256, 1, 1), &mut g_args) }.unwrap();

        let clamp = 15.0f32;
        let mut tk = top_k as u32;
        // w1: BF16 input -> clamped relu2 -> BF16 `exp_mid`
        {
            let mut c_p = d_w1c.handle;
            let mut s_p = d_w1s.handle;
            let mut x_p = d_x_bf16.handle;
            let mut o_p = d_mid.handle;
            let mut rows = hidden_dim as u32;
            let mut cols = latent_dim as u32;
            let mut per_slot = 0u32;
            let mut relu2 = 1u32;
            let mut cl = clamp;
            let mut out_bf16 = 1u32;
            let mut args = [
                ptr_arg(&mut c_p),
                ptr_arg(&mut s_p),
                ptr_arg(&mut p_teid),
                ptr_arg(&mut p_tstart),
                ptr_arg(&mut p_tcnt),
                ptr_arg(&mut p_nt),
                ptr_arg(&mut p_ss),
                ptr_arg(&mut x_p),
                ptr_arg(&mut o_p),
                u32_arg(&mut rows),
                u32_arg(&mut cols),
                u32_arg(&mut tk),
                u32_arg(&mut per_slot),
                u32_arg(&mut relu2),
                f32_arg(&mut cl),
                u32_arg(&mut out_bf16),
            ];
            // SAFETY: all MoE tile and activation buffers match `hidden_dim`, `latent_dim`, `max_tiles`.
            unsafe { k_moe.launch((rows.div_ceil(128), max_tiles as u32, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        // w2: BF16 `exp_mid` -> FP32 `exp_out`
        {
            let mut c_p = d_w2c.handle;
            let mut s_p = d_w2s.handle;
            let mut x_p = d_mid.handle;
            let mut o_p = d_out.handle;
            let mut rows = latent_dim as u32;
            let mut cols = hidden_dim as u32;
            let mut per_slot = 1u32;
            let mut relu2 = 0u32;
            let mut cl = clamp;
            let mut out_bf16 = 0u32;
            let mut args = [
                ptr_arg(&mut c_p),
                ptr_arg(&mut s_p),
                ptr_arg(&mut p_teid),
                ptr_arg(&mut p_tstart),
                ptr_arg(&mut p_tcnt),
                ptr_arg(&mut p_nt),
                ptr_arg(&mut p_ss),
                ptr_arg(&mut x_p),
                ptr_arg(&mut o_p),
                u32_arg(&mut rows),
                u32_arg(&mut cols),
                u32_arg(&mut tk),
                u32_arg(&mut per_slot),
                u32_arg(&mut relu2),
                f32_arg(&mut cl),
                u32_arg(&mut out_bf16),
            ];
            // SAFETY: `d_mid` holds `total_slots * hidden_dim` BF16s from `w1`, `d_out` holds FP32s.
            unsafe { k_moe.launch((rows.div_ceil(128), max_tiles as u32, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let got_out = download_f32(&d_out, total_slots * latent_dim);

        let mut max_diff = 0.0f32;
        for slot in 0..total_slots {
            let eid = topk_ids[slot] as usize;
            let tok = slot / top_k;
            let mut mid_ref = vec![0.0f32; hidden_dim];
            for (r, mid_slot) in mid_ref.iter_mut().enumerate() {
                let mut acc = 0.0f32;
                let cb = (eid * hidden_dim + r) * (latent_dim / 2);
                let sb = (eid * hidden_dim + r) * (latent_dim / 32);
                for blk in 0..(latent_dim / 32) {
                    let sc = e8m0(w1_scales[sb + blk]);
                    for j in 0..16 {
                        let byte = w1_codes[cb + blk * 16 + j];
                        let x0 = bf16_to_f32(f32_to_bf16(x[tok * latent_dim + blk * 32 + j * 2]));
                        let x1 = bf16_to_f32(f32_to_bf16(x[tok * latent_dim + blk * 32 + j * 2 + 1]));
                        acc += (e2m1_lut[(byte & 0xF) as usize] * sc) * x0 + (e2m1_lut[(byte >> 4) as usize] * sc) * x1;
                    }
                }
                *mid_slot = acc;
            }
            clamped_relu2_inplace(&mut mid_ref, clamp);
            for v in &mut mid_ref {
                *v = bf16_to_f32(f32_to_bf16(*v));
            }
            for r in 0..latent_dim {
                let mut acc = 0.0f32;
                let cb = (eid * latent_dim + r) * (hidden_dim / 2);
                let sb = (eid * latent_dim + r) * (hidden_dim / 32);
                for blk in 0..(hidden_dim / 32) {
                    let sc = e8m0(w2_scales[sb + blk]);
                    for j in 0..16 {
                        let byte = w2_codes[cb + blk * 16 + j];
                        acc += (e2m1_lut[(byte & 0xF) as usize] * sc) * mid_ref[blk * 32 + j * 2]
                            + (e2m1_lut[(byte >> 4) as usize] * sc) * mid_ref[blk * 32 + j * 2 + 1];
                    }
                }
                max_diff = max_diff.max((got_out[slot * latent_dim + r] - acc).abs());
            }
        }
        assert!(max_diff < 5e-3, "moe_mxfp4_grouped_wmma chained w1->w2 max diff {max_diff}");
        for b in [
            d_x, d_x_bf16, d_ids, d_off, d_ss, d_act, d_nact, d_teid, d_tstart, d_tcnt, d_nt, d_w1c, d_w1s, d_w2c,
            d_w2s, d_mid, d_out,
        ] {
            dev.free(b).unwrap();
        }
    }

    // 3. Split GDP prefill pipeline (`gdp_conv1d_silu_prefill` + `gdp_prep_prefill` +
    //    `gdp_prefill_split` + `gdp_post_norm_batch`) vs CPU `gdp_step` + `rmsnorm_gated_after`.
    {
        let batch = 48usize;
        let d = GdpDims { heads_qk: 2, heads_v: 2, qk_dim: 128, v_dim: 64, conv_kernel: 4, num_householder: 3 };
        let eps = 1e-5f32;
        let mut cpu_st = GdpState::zeros(d);
        for v in &mut cpu_st.q_conv {
            *v = next_f32(0.3);
        }
        for v in &mut cpu_st.k_conv {
            *v = next_f32(0.3);
        }
        for v in &mut cpu_st.v_conv {
            *v = next_f32(0.3);
        }
        for v in &mut cpu_st.recurrent {
            *v = next_f32(0.1);
        }

        let q_raw: Vec<f32> = (0..batch * d.q_dim()).map(|_| next_f32(0.5)).collect();
        let k_raw: Vec<f32> = (0..batch * d.k_dim()).map(|_| next_f32(0.5)).collect();
        let v_raw: Vec<f32> = (0..batch * d.v_dim_total()).map(|_| next_f32(0.5)).collect();
        let gate: Vec<f32> = (0..batch * d.o_dim()).map(|_| next_f32(0.5)).collect();
        let decay: Vec<f32> = (0..batch * d.heads_v).map(|_| next_f32(0.5)).collect();
        let beta: Vec<f32> = (0..batch * d.beta_dim()).map(|_| next_f32(0.5)).collect();
        let q_cw: Vec<f32> = (0..d.q_dim() * d.conv_kernel).map(|_| next_f32(0.4)).collect();
        let k_cw: Vec<f32> = (0..d.k_dim() * d.conv_kernel).map(|_| next_f32(0.4)).collect();
        let v_cw: Vec<f32> = (0..d.v_dim_total() * d.conv_kernel).map(|_| next_f32(0.4)).collect();
        let a_log: Vec<f32> = (0..d.heads_v).map(|_| next_f32(0.5)).collect();
        let dt_bias: Vec<f32> = (0..d.heads_v).map(|_| next_f32(0.3)).collect();
        let o_norm: Vec<f32> = (0..d.o_dim()).map(|_| 1.0 + next_f32(0.2)).collect();

        let d_q_oh = upload_f32(&cpu_st.q_conv);
        let d_q_h = upload_f32(&cpu_st.q_conv);
        let d_k_oh = upload_f32(&cpu_st.k_conv);
        let d_k_h = upload_f32(&cpu_st.k_conv);
        let d_v_oh = upload_f32(&cpu_st.v_conv);
        let d_v_h = upload_f32(&cpu_st.v_conv);
        let d_rec = upload_f32(&cpu_st.recurrent);
        let d_qr = upload_f32(&q_raw);
        let d_kr = upload_f32(&k_raw);
        let d_vr = upload_f32(&v_raw);
        let d_q = dev.alloc(q_raw.len() * 4).unwrap();
        let d_k = dev.alloc(k_raw.len() * 4).unwrap();
        let d_v = dev.alloc(v_raw.len() * 4).unwrap();
        let d_gate = upload_f32(&gate);
        let d_decay = upload_f32(&decay);
        let d_beta = upload_f32(&beta);
        let d_qcw = upload_f32(&q_cw);
        let d_kcw = upload_f32(&k_cw);
        let d_vcw = upload_f32(&v_cw);
        let d_alog = upload_f32(&a_log);
        let d_dt = upload_f32(&dt_bias);
        let d_on = upload_f32(&o_norm);
        let d_out = dev.alloc(batch * d.o_dim() * 4).unwrap();

        let k_conv = module.kernel("nemochonk_gdp_conv1d_silu_prefill").unwrap();
        let k_prep = module.kernel("nemochonk_gdp_prep_prefill").unwrap();
        let k_split = module.kernel("nemochonk_gdp_prefill_split").unwrap();
        let k_pnorm = module.kernel("nemochonk_gdp_post_norm_batch").unwrap();

        for (oh, h, xr, cw, out_b, ch) in [
            (&d_q_oh, &d_q_h, &d_qr, &d_qcw, &d_q, d.q_dim()),
            (&d_k_oh, &d_k_h, &d_kr, &d_kcw, &d_k, d.k_dim()),
            (&d_v_oh, &d_v_h, &d_vr, &d_vcw, &d_v, d.v_dim_total()),
        ] {
            let mut oh_p = oh.handle;
            let mut h_p = h.handle;
            let mut x_p = xr.handle;
            let mut w_p = cw.handle;
            let mut o_p = out_b.handle;
            let mut c = ch as u32;
            let mut ksz = d.conv_kernel as u32;
            let mut nb = batch as u32;
            let mut args = [
                ptr_arg(&mut oh_p),
                ptr_arg(&mut h_p),
                ptr_arg(&mut x_p),
                ptr_arg(&mut w_p),
                ptr_arg(&mut o_p),
                u32_arg(&mut c),
                u32_arg(&mut ksz),
                u32_arg(&mut nb),
            ];
            // SAFETY: conv history, weights, and batched inputs match `ch`, `ksz`, `batch`.
            unsafe { k_conv.launch((c.div_ceil(256), nb.div_ceil(16), 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let mut hv = d.heads_v as u32;
        let mut nb = batch as u32;
        {
            let mut qp = d_q.handle;
            let mut kp = d_k.handle;
            let mut dp = d_decay.handle;
            let mut bp = d_beta.handle;
            let mut ap = d_alog.handle;
            let mut dtp = d_dt.handle;
            let mut args = [
                ptr_arg(&mut qp),
                ptr_arg(&mut kp),
                ptr_arg(&mut dp),
                ptr_arg(&mut bp),
                ptr_arg(&mut ap),
                ptr_arg(&mut dtp),
                u32_arg(&mut hv),
                u32_arg(&mut nb),
            ];
            // SAFETY: `heads_qk == heads_v`, `qk_dim == 128`, `num_householder == 3`.
            unsafe { k_prep.launch((hv, nb, 1), (128, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut rp = d_rec.handle;
            let mut qp = d_q.handle;
            let mut kp = d_k.handle;
            let mut vp = d_v.handle;
            let mut gp = d_gate.handle;
            let mut dp = d_decay.handle;
            let mut bp = d_beta.handle;
            let mut op = d_out.handle;
            let mut args = [
                ptr_arg(&mut rp),
                ptr_arg(&mut qp),
                ptr_arg(&mut kp),
                ptr_arg(&mut vp),
                ptr_arg(&mut gp),
                ptr_arg(&mut dp),
                ptr_arg(&mut bp),
                ptr_arg(&mut op),
                u32_arg(&mut hv),
                u32_arg(&mut nb),
            ];
            // SAFETY: `v_dim == 64`, `qk_dim == 128`, `num_householder == 3`.
            unsafe { k_split.launch((16, hv, 1), (32, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut op = d_out.handle;
            let mut nw = d_on.handle;
            let mut e = eps;
            let mut args = [ptr_arg(&mut op), ptr_arg(&mut nw), u32_arg(&mut hv), u32_arg(&mut nb), f32_arg(&mut e)];
            // SAFETY: `d_out` holds `batch * heads_v * 64` f32s; `d_on` holds `heads_v * 64` f32s.
            unsafe { k_pnorm.launch((nb, hv.div_ceil(4), 1), (128, 1, 1), &mut args) }.unwrap();
        }

        let got_out = download_f32(&d_out, batch * d.o_dim());
        let got_rec = download_f32(&d_rec, cpu_st.recurrent.len());
        let got_qh = download_f32(&d_q_h, cpu_st.q_conv.len());

        let mut max_out_diff = 0.0f32;
        let mut raw_o = vec![0.0f32; d.o_dim()];
        let mut normed_o = vec![0.0f32; d.o_dim()];
        for b in 0..batch {
            gdp_step(
                &mut cpu_st,
                &q_raw[b * d.q_dim()..(b + 1) * d.q_dim()],
                &k_raw[b * d.k_dim()..(b + 1) * d.k_dim()],
                &v_raw[b * d.v_dim_total()..(b + 1) * d.v_dim_total()],
                &decay[b * d.heads_v..(b + 1) * d.heads_v],
                &beta[b * d.beta_dim()..(b + 1) * d.beta_dim()],
                &q_cw,
                &k_cw,
                &v_cw,
                &a_log,
                &dt_bias,
                d,
                &mut raw_o,
            );
            rmsnorm_gated_after(
                &raw_o,
                &gate[b * d.o_dim()..(b + 1) * d.o_dim()],
                &o_norm,
                d.heads_v,
                d.v_dim,
                eps,
                &mut normed_o,
            );
            for i in 0..d.o_dim() {
                max_out_diff = max_out_diff.max((got_out[b * d.o_dim() + i] - normed_o[i]).abs());
            }
        }
        let rec_diff = got_rec.iter().zip(&cpu_st.recurrent).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let hist_diff = got_qh.iter().zip(&cpu_st.q_conv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_out_diff < 1e-4, "gdp_prefill_split output diff {max_out_diff}");
        assert!(rec_diff < 1e-4, "gdp_prefill_split recurrent state diff {rec_diff}");
        assert!(hist_diff < 1e-6, "gdp_conv1d_silu_prefill history diff {hist_diff}");
        for b in [
            d_q_oh, d_q_h, d_k_oh, d_k_h, d_v_oh, d_v_h, d_rec, d_qr, d_kr, d_vr, d_q, d_k, d_v, d_gate, d_decay,
            d_beta, d_qcw, d_kcw, d_vcw, d_alog, d_dt, d_on, d_out,
        ] {
            dev.free(b).unwrap();
        }
    }

    // 4. 16-wave Shared-KV FlashAttention MQA (`nemochonk_dsa_mqa_prefill`) vs CPU `sparse_mqa_step`.
    {
        let (batch, start_pos, n_heads, head_dim) = (32usize, 8usize, 16usize, 256usize);
        let total_kv = start_pos + batch;
        let q: Vec<f32> = (0..batch * n_heads * head_dim).map(|_| next_f32(0.5)).collect();
        let kc: Vec<f32> = (0..total_kv * head_dim).map(|_| next_f32(0.5)).collect();
        let vc: Vec<f32> = (0..total_kv * head_dim).map(|_| next_f32(0.5)).collect();

        let d_q = upload_f32(&q);
        let d_kc = upload_f32(&kc);
        let d_vc = upload_f32(&vc);
        let d_out = dev.alloc(batch * n_heads * head_dim * 4).unwrap();

        let k_mqa = module.kernel("nemochonk_dsa_mqa_prefill").unwrap();
        let mut qp = d_q.handle;
        let mut kp = d_kc.handle;
        let mut vp = d_vc.handle;
        let mut op = d_out.handle;
        let mut sp = start_pos as u32;
        let mut nb = batch as u32;
        let mut args = [
            ptr_arg(&mut qp),
            ptr_arg(&mut kp),
            ptr_arg(&mut vp),
            ptr_arg(&mut op),
            u32_arg(&mut sp),
            u32_arg(&mut nb),
        ];
        // SAFETY: `n_heads == 16`, `head_dim == 256`, KV caches cover `start_pos + batch`.
        unsafe { k_mqa.launch((nb, 1, 1), (512, 1, 1), &mut args) }.unwrap();
        let got = download_f32(&d_out, batch * n_heads * head_dim);

        let mut max_diff = 0.0f32;
        let mut ref_o = vec![0.0f32; n_heads * head_dim];
        for b in 0..batch {
            let sel: Vec<usize> = (0..=(start_pos + b)).collect();
            sparse_mqa_step(
                &q[b * n_heads * head_dim..(b + 1) * n_heads * head_dim],
                &kc,
                &vc,
                &sel,
                n_heads,
                1,
                head_dim,
                &mut ref_o,
            );
            for i in 0..n_heads * head_dim {
                max_diff = max_diff.max((got[b * n_heads * head_dim + i] - ref_o[i]).abs());
            }
        }
        assert!(max_diff < 1e-4, "dsa_mqa_prefill max diff {max_diff}");
        for b in [d_q, d_kc, d_vc, d_out] {
            dev.free(b).unwrap();
        }
    }

    // 5. Two-stage parallel argmax (`argmax_part` + `argmax_reduce`) including tie-breaking.
    {
        let (batch, vocab, parts) = (4usize, 4096usize, 64u32);
        let mut logits: Vec<f32> = (0..batch * vocab).map(|_| next_f32(1.0)).collect();
        let expected = [0u32, 1777u32, 4095u32, 512u32];
        for (b, &win) in expected.iter().enumerate() {
            logits[b * vocab + win as usize] = 9.5;
        }
        // Tie on row 3 at a later index: lowest index (512) must win.
        logits[3 * vocab + 3000] = 9.5;

        let d_l = upload_f32(&logits);
        let d_pv = dev.alloc(batch * parts as usize * 4).unwrap();
        let d_pi = dev.alloc(batch * parts as usize * 4).unwrap();
        let d_tok = dev.alloc(batch * 4).unwrap();

        let k_part = module.kernel("nemochonk_argmax_part").unwrap();
        let k_red = module.kernel("nemochonk_argmax_reduce").unwrap();
        let mut lp = d_l.handle;
        let mut pvp = d_pv.handle;
        let mut pip = d_pi.handle;
        let mut tp = d_tok.handle;
        let mut nb = batch as u32;
        let mut v = vocab as u32;
        let mut np = parts;
        let mut a1 = [ptr_arg(&mut lp), ptr_arg(&mut pvp), ptr_arg(&mut pip), u32_arg(&mut nb), u32_arg(&mut v)];
        // SAFETY: `d_l` holds `batch * vocab` f32s; `d_pv`/`d_pi` hold `batch * 64` entries.
        unsafe { k_part.launch((parts, nb, 1), (256, 1, 1), &mut a1) }.unwrap();
        let mut a2 = [ptr_arg(&mut pvp), ptr_arg(&mut pip), ptr_arg(&mut tp), u32_arg(&mut nb), u32_arg(&mut np)];
        // SAFETY: `d_pv`/`d_pi` hold `batch * 64` entries; `d_tok` holds `batch` u32s.
        unsafe { k_red.launch((nb, 1, 1), (64, 1, 1), &mut a2) }.unwrap();

        let got = download_u32(&d_tok, batch);
        assert_eq!(got, expected, "two-stage argmax mismatch");
        for b in [d_l, d_pv, d_pi, d_tok] {
            dev.free(b).unwrap();
        }
    }

    // 6. Batched >topk DSA indexer + O(seq_len) radix top-k selection (with exact tie-breaking
    //    at 0.0) + 16-wave shared-KV sparse MQA vs CPU `dsa_indexer_select` + `sparse_mqa_step`.
    {
        use dluth_kernels::nemochonk::dsa_indexer_select;
        let (sub, start_pos, topk, n_heads, head_dim) = (8usize, 260usize, 128usize, 16usize, 256usize);
        let (idx_nh, idx_hd) = (4usize, 128usize);
        let max_sl = start_pos + sub;
        let q: Vec<f32> = (0..sub * n_heads * head_dim).map(|_| next_f32(0.5)).collect();
        let kc: Vec<f32> = (0..max_sl * head_dim).map(|_| next_f32(0.5)).collect();
        let vc: Vec<f32> = (0..max_sl * head_dim).map(|_| next_f32(0.5)).collect();
        let idx_q: Vec<f32> = (0..sub * idx_nh * idx_hd).map(|_| next_f32(0.5)).collect();
        let idx_w: Vec<f32> = (0..sub * idx_nh).map(|_| next_f32(0.5)).collect();
        let mut idx_k: Vec<f32> = (0..max_sl * idx_hd).map(|_| next_f32(0.5)).collect();
        // Force a large block of zero-valued keys to exercise exact lowest-index tie-breaking at 0.0.
        for v in &mut idx_k[100 * idx_hd..180 * idx_hd] {
            *v = 0.0;
        }

        let d_q = upload_f32(&q);
        let d_kc = upload_f32(&kc);
        let d_vc = upload_f32(&vc);
        let d_iq = upload_f32(&idx_q);
        let d_iw = upload_f32(&idx_w);
        let d_ik = upload_f32(&idx_k);
        let d_sc = dev.alloc(sub * max_sl * 4).unwrap();
        let d_sel = dev.alloc(sub * topk * 4).unwrap();
        let d_out = dev.alloc(sub * n_heads * head_dim * 4).unwrap();

        let k_idx = module.kernel("nemochonk_dsa_indexer_scores_batch").unwrap();
        let k_sel = module.kernel("nemochonk_dsa_select_topk_batch").unwrap();
        let k_mqa = module.kernel("nemochonk_dsa_mqa_selected_batch").unwrap();

        let mut p_iq = d_iq.handle;
        let mut p_iw = d_iw.handle;
        let mut p_ik = d_ik.handle;
        let mut p_sc = d_sc.handle;
        let mut sp = start_pos as u32;
        let mut sb = sub as u32;
        let mut ss = max_sl as u32;
        let mut tk = topk as u32;
        let mut nh = idx_nh as u32;
        let mut hd = idx_hd as u32;
        let mut w_scale = (idx_hd as f32).powf(-0.5) * (idx_nh as f32).powf(-0.5);
        let mut a1 = [
            ptr_arg(&mut p_iq),
            ptr_arg(&mut p_iw),
            ptr_arg(&mut p_ik),
            ptr_arg(&mut p_sc),
            u32_arg(&mut sp),
            u32_arg(&mut sb),
            u32_arg(&mut ss),
            u32_arg(&mut tk),
            u32_arg(&mut nh),
            u32_arg(&mut hd),
            f32_arg(&mut w_scale),
        ];
        // SAFETY: `d_sc` holds `sub * max_sl` f32s; `d_ik` holds `max_sl * idx_hd` f32s.
        unsafe { k_idx.launch((ss.div_ceil(4), sb, 1), (128, 1, 1), &mut a1) }.unwrap();

        let mut p_sel = d_sel.handle;
        let mut a2 = [
            ptr_arg(&mut p_sc),
            ptr_arg(&mut p_sel),
            u32_arg(&mut sp),
            u32_arg(&mut sb),
            u32_arg(&mut ss),
            u32_arg(&mut tk),
        ];
        // SAFETY: `d_sel` holds `sub * topk` u32s.
        unsafe { k_sel.launch((sb, 1, 1), (256, 1, 1), &mut a2) }.unwrap();

        let mut p_q = d_q.handle;
        let mut p_kc = d_kc.handle;
        let mut p_vc = d_vc.handle;
        let mut p_out = d_out.handle;
        let mut a3 = [
            ptr_arg(&mut p_q),
            ptr_arg(&mut p_kc),
            ptr_arg(&mut p_vc),
            ptr_arg(&mut p_sel),
            ptr_arg(&mut p_out),
            u32_arg(&mut sp),
            u32_arg(&mut sb),
            u32_arg(&mut tk),
        ];
        // SAFETY: `n_heads == 16`, `head_dim == 256`, `d_sel` holds `sub * topk` u32s.
        unsafe { k_mqa.launch((sb, 1, 1), (512, 1, 1), &mut a3) }.unwrap();

        let got_sel = download_u32(&d_sel, sub * topk);
        let got_out = download_f32(&d_out, sub * n_heads * head_dim);

        let mut max_diff = 0.0f32;
        let mut ref_o = vec![0.0f32; n_heads * head_dim];
        let mut cpu_sel = Vec::new();
        for b in 0..sub {
            let sl = start_pos + b + 1;
            dsa_indexer_select(
                &idx_q[b * idx_nh * idx_hd..(b + 1) * idx_nh * idx_hd],
                &idx_w[b * idx_nh..(b + 1) * idx_nh],
                &idx_k,
                sl,
                idx_nh,
                idx_hd,
                topk,
                &mut cpu_sel,
            );
            let mut gpu_sorted: Vec<usize> = got_sel[b * topk..(b + 1) * topk].iter().map(|&x| x as usize).collect();
            let mut cpu_sorted = cpu_sel.clone();
            gpu_sorted.sort_unstable();
            cpu_sorted.sort_unstable();
            assert_eq!(gpu_sorted, cpu_sorted, "batched radix top-k selection mismatch on slot {b}");

            sparse_mqa_step(
                &q[b * n_heads * head_dim..(b + 1) * n_heads * head_dim],
                &kc,
                &vc,
                &cpu_sel,
                n_heads,
                1,
                head_dim,
                &mut ref_o,
            );
            for i in 0..n_heads * head_dim {
                max_diff = max_diff.max((got_out[b * n_heads * head_dim + i] - ref_o[i]).abs());
            }
        }
        assert!(max_diff < 1e-4, "dsa_mqa_selected_batch max diff {max_diff}");
        for b in [d_q, d_kc, d_vc, d_iq, d_iw, d_ik, d_sc, d_sel, d_out] {
            dev.free(b).unwrap();
        }
    }

    // 7. Native packed FP8-E4M3+UE8M0 DSA cache + BF16 WMMA tiled indexer (`n_heads == 4`, prefill +
    //    persistent d_pos) + 2-stage 8-way d_pos radix top-k (including forced ties) + packed FP8 sparse
    //    MQA (`dpos_fp8` & `shared_fp8`) vs CPU oracle.
    {
        use dluth_kernels::nemochonk::{dsa_indexer_select, quantize_dequant_fp8_ue8m0};
        // `start_pos = 420 > 8 * topk (384)` exercises 2-stage 8-way d_pos top-k; `sub = 67` exercises
        // `blockIdx.y > 0` (>64 tokens) AND partial 4-token quad (`67 % 4 == 3`).
        let (sub, start_pos, topk, n_heads, head_dim) = (67usize, 420usize, 48usize, 16usize, 256usize);
        let (idx_nh, idx_hd) = (4usize, 128usize);
        let max_sl = start_pos + sub;
        let q: Vec<f32> = (0..sub * n_heads * head_dim).map(|_| next_f32(0.5)).collect();
        // Use wide scale range (0.2..8.0) across rows so UE8M0 scale errors cannot hide.
        let kc_raw: Vec<f32> =
            (0..max_sl * head_dim).map(|i| next_f32(if (i / 128) % 2 == 0 { 8.0 } else { 0.25 })).collect();
        let vc_raw: Vec<f32> =
            (0..max_sl * head_dim).map(|i| next_f32(if (i / 128) % 2 == 0 { 6.0 } else { 0.2 })).collect();
        let idx_q_raw: Vec<f32> = (0..sub * idx_nh * idx_hd).map(|_| next_f32(1.5)).collect();
        let idx_w: Vec<f32> = (0..sub * idx_nh).map(|_| next_f32(1.0)).collect();
        let mut idx_k_raw: Vec<f32> =
            (0..max_sl * idx_hd).map(|i| next_f32(if (i / 128) % 3 == 0 { 10.0 } else { 0.4 })).collect();
        // Force a zero block spanning Stage-1 slices so 2-stage tie-breaking is also exercised.
        for v in &mut idx_k_raw[120 * idx_hd..240 * idx_hd] {
            *v = 0.0;
        }

        // CPU oracle: per-128 UE8M0 FP8 round-trip of K, V, idx_k, and idx_q.
        let mut kc_ref = vec![0.0f32; kc_raw.len()];
        let mut vc_ref = vec![0.0f32; vc_raw.len()];
        let mut idx_k_ref = vec![0.0f32; idx_k_raw.len()];
        let mut idx_q_ref = vec![0.0f32; idx_q_raw.len()];
        quantize_dequant_fp8_ue8m0(&kc_raw, 128, 0.0, &mut kc_ref);
        quantize_dequant_fp8_ue8m0(&vc_raw, 128, 0.0, &mut vc_ref);
        quantize_dequant_fp8_ue8m0(&idx_k_raw, 128, 1e-4, &mut idx_k_ref);
        quantize_dequant_fp8_ue8m0(&idx_q_raw, 128, 1e-4, &mut idx_q_ref);

        let d_q = upload_f32(&q);
        let d_kc_raw = upload_f32(&kc_raw);
        let d_vc_raw = upload_f32(&vc_raw);
        let d_ik_raw = upload_f32(&idx_k_raw);
        let d_iq = upload_f32(&idx_q_ref);
        let d_iw = upload_f32(&idx_w);
        let d_iq_bf16 = dev.alloc(sub * idx_nh * idx_hd * 2).unwrap();
        let d_kq = dev.alloc(max_sl * head_dim).unwrap();
        let d_ksc = dev.alloc(max_sl * (head_dim / 128) * 4).unwrap();
        let d_vq = dev.alloc(max_sl * head_dim).unwrap();
        let d_vsc = dev.alloc(max_sl * (head_dim / 128) * 4).unwrap();
        let d_ikq = dev.alloc(max_sl * idx_hd).unwrap();
        let d_iksc = dev.alloc(max_sl * 4).unwrap();
        let d_sc = dev.alloc(sub * max_sl * 4).unwrap();
        let d_sel = dev.alloc(sub * topk * 4).unwrap();
        let d_s1_sc = dev.alloc(4 * 8 * topk * 4).unwrap();
        let d_s1_idx = dev.alloc(4 * 8 * topk * 4).unwrap();
        let d_out_shared = dev.alloc(sub * n_heads * head_dim * 4).unwrap();
        let d_out_dpos = dev.alloc(4 * n_heads * head_dim * 4).unwrap();
        let d_pos = dev.alloc(4).unwrap();

        let k_write = module.kernel("nemochonk_dsa_cache_write_fp8_128").unwrap();
        let k_cast = module.kernel("nemochonk_f32_to_bf16").unwrap();
        let k_wmma = module.kernel("nemochonk_dsa_indexer_scores_wmma").unwrap();
        let k_sel_b = module.kernel("nemochonk_dsa_select_topk_batch").unwrap();
        let k_sel_d1 = module.kernel("nemochonk_dsa_select_topk_dpos_s1").unwrap();
        let k_sel_d2 = module.kernel("nemochonk_dsa_select_topk_dpos").unwrap();
        let k_mqa_sh = module.kernel("nemochonk_dsa_mqa_shared_fp8").unwrap();
        let k_mqa_dp = module.kernel("nemochonk_dsa_sparse_mqa_dpos_fp8").unwrap();

        // Write K, V, and idx_k into native packed FP8 caches.
        for (src_h, dst_q, dst_sc, dim, fl) in [
            (d_kc_raw.handle, d_kq.handle, d_ksc.handle, head_dim as u32, 0.0f32),
            (d_vc_raw.handle, d_vq.handle, d_vsc.handle, head_dim as u32, 0.0f32),
            (d_ik_raw.handle, d_ikq.handle, d_iksc.handle, idx_hd as u32, 1e-4f32),
        ] {
            let mut s = src_h;
            let mut qh = dst_q;
            let mut sch = dst_sc;
            let mut pp = 0u64;
            let mut po = 0u32;
            let mut nb = max_sl as u32;
            let mut dm = dim;
            let mut af = fl;
            let mut args = [
                ptr_arg(&mut s),
                ptr_arg(&mut qh),
                ptr_arg(&mut sch),
                ptr_arg(&mut pp),
                u32_arg(&mut po),
                u32_arg(&mut nb),
                u32_arg(&mut dm),
                f32_arg(&mut af),
            ];
            let gx = nb * (dm / 128);
            // SAFETY: buffers hold `max_sl * dim` packed FP8 bytes and `max_sl * (dim / 128)` scales.
            unsafe { k_write.launch((gx, 1, 1), (128, 1, 1), &mut args) }.unwrap();
        }

        // Cast `idx_q_ref` -> BF16 (exact because E4M3*UE8M0 has <= 3 mantissa bits).
        {
            let mut s = d_iq.handle;
            let mut dst = d_iq_bf16.handle;
            let mut n = (sub * idx_nh * idx_hd) as u32;
            let mut args = [ptr_arg(&mut s), ptr_arg(&mut dst), u32_arg(&mut n)];
            // SAFETY: `n` is a multiple of 8 and buffers fit `n` elements.
            unsafe { k_cast.launch(((n / 8).div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        // Prefill mode (`pos_ptr == null`): 35 tokens (> 32 so 2 blocks in Y + odd tail) x 165 keys (> 64).
        let w_scale = (idx_hd as f32).powf(-0.5) * (idx_nh as f32).powf(-0.5);
        {
            let mut iq = d_iq_bf16.handle;
            let mut iw = d_iw.handle;
            let mut ikq = d_ikq.handle;
            let mut iksc = d_iksc.handle;
            let mut ikf = 0u64;
            let mut sc = d_sc.handle;
            let mut pp = 0u64;
            let mut po = start_pos as u32;
            let mut sb = sub as u32;
            let mut ss = max_sl as u32;
            let mut tk = topk as u32;
            let mut ws = w_scale;
            let mut args = [
                ptr_arg(&mut iq),
                ptr_arg(&mut iw),
                ptr_arg(&mut ikq),
                ptr_arg(&mut iksc),
                ptr_arg(&mut ikf),
                ptr_arg(&mut sc),
                ptr_arg(&mut pp),
                u32_arg(&mut po),
                u32_arg(&mut sb),
                u32_arg(&mut ss),
                u32_arg(&mut tk),
                f32_arg(&mut ws),
            ];
            // SAFETY: `d_sc` holds `sub * max_sl` f32s; `d_iq_bf16` holds `sub * 4 * 128` u16s.
            unsafe { k_wmma.launch((ss.div_ceil(64), sb.div_ceil(64), 1), (256, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut sc = d_sc.handle;
            let mut sel = d_sel.handle;
            let mut sp = start_pos as u32;
            let mut sb = sub as u32;
            let mut ss = max_sl as u32;
            let mut tk = topk as u32;
            let mut args = [
                ptr_arg(&mut sc),
                ptr_arg(&mut sel),
                u32_arg(&mut sp),
                u32_arg(&mut sb),
                u32_arg(&mut ss),
                u32_arg(&mut tk),
            ];
            // SAFETY: `d_sel` holds `sub * topk` u32s.
            unsafe { k_sel_b.launch((sb, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut qp = d_q.handle;
            let mut kq = d_kq.handle;
            let mut ksc = d_ksc.handle;
            let mut vq = d_vq.handle;
            let mut vsc = d_vsc.handle;
            let mut sel = d_sel.handle;
            let mut out = d_out_shared.handle;
            let mut sp = start_pos as u32;
            let mut sb = sub as u32;
            let mut tk = topk as u32;
            let mut args = [
                ptr_arg(&mut qp),
                ptr_arg(&mut kq),
                ptr_arg(&mut ksc),
                ptr_arg(&mut vq),
                ptr_arg(&mut vsc),
                ptr_arg(&mut sel),
                ptr_arg(&mut out),
                u32_arg(&mut sp),
                u32_arg(&mut sb),
                u32_arg(&mut tk),
            ];
            // SAFETY: `n_heads == 16`, `head_dim == 256`, packed FP8 KV covers `max_sl`.
            unsafe { k_mqa_sh.launch((sb, 1, 1), (512, 1, 1), &mut args) }.unwrap();
        }

        let got_sel = download_u32(&d_sel, sub * topk);
        let got_shared = download_f32(&d_out_shared, sub * n_heads * head_dim);

        // Persistent `d_pos` HIP-Graph mode on the first 4 tokens (`batch = 4`).
        dev.upload(&d_pos, &(start_pos as u32).to_le_bytes()).unwrap();
        dev.zero_async(&d_sc).unwrap();
        dev.zero_async(&d_sel).unwrap();
        {
            let mut iq = d_iq_bf16.handle;
            let mut iw = d_iw.handle;
            let mut ikq = d_ikq.handle;
            let mut iksc = d_iksc.handle;
            let mut ikf = 0u64;
            let mut sc = d_sc.handle;
            let mut pp = d_pos.handle;
            let mut po = 0u32;
            let mut sb = 4u32;
            let mut ss = max_sl as u32;
            let mut tk = topk as u32;
            let mut ws = w_scale;
            let mut args = [
                ptr_arg(&mut iq),
                ptr_arg(&mut iw),
                ptr_arg(&mut ikq),
                ptr_arg(&mut iksc),
                ptr_arg(&mut ikf),
                ptr_arg(&mut sc),
                ptr_arg(&mut pp),
                u32_arg(&mut po),
                u32_arg(&mut sb),
                u32_arg(&mut ss),
                u32_arg(&mut tk),
                f32_arg(&mut ws),
            ];
            // SAFETY: persistent grid `(160, 1, 1)`, block `(128, 1, 1)` scores `4` tokens into `d_sc[4, max_sl]`.
            unsafe { k_wmma.launch((160, 1, 1), (128, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut sc = d_sc.handle;
            let mut s1_sc = d_s1_sc.handle;
            let mut s1_idx = d_s1_idx.handle;
            let mut sel = d_sel.handle;
            let mut pp = d_pos.handle;
            let mut po = 0u32;
            let mut sb = 4u32;
            let mut ss = max_sl as u32;
            let mut tk = topk as u32;
            let mut a1 = [
                ptr_arg(&mut sc),
                ptr_arg(&mut s1_sc),
                ptr_arg(&mut s1_idx),
                ptr_arg(&mut sel),
                ptr_arg(&mut pp),
                u32_arg(&mut po),
                u32_arg(&mut sb),
                u32_arg(&mut ss),
                u32_arg(&mut tk),
            ];
            // SAFETY: `d_s1_sc`/`d_s1_idx` hold `4 * 8 * topk` candidates.
            unsafe { k_sel_d1.launch((8, 4, 1), (256, 1, 1), &mut a1) }.unwrap();
            let mut a2 = [
                ptr_arg(&mut s1_sc),
                ptr_arg(&mut s1_idx),
                ptr_arg(&mut sel),
                ptr_arg(&mut pp),
                u32_arg(&mut po),
                u32_arg(&mut sb),
                u32_arg(&mut tk),
            ];
            // SAFETY: `d_sel` holds `4 * topk` u32s.
            unsafe { k_sel_d2.launch((4, 1, 1), (256, 1, 1), &mut a2) }.unwrap();
        }
        {
            let mut qp = d_q.handle;
            let mut kq = d_kq.handle;
            let mut ksc = d_ksc.handle;
            let mut vq = d_vq.handle;
            let mut vsc = d_vsc.handle;
            let mut sel = d_sel.handle;
            let mut pp = d_pos.handle;
            let mut po = 0u32;
            let mut out = d_out_dpos.handle;
            let mut sb = 4u32;
            let mut tk = topk as u32;
            let mut nh = n_heads as u32;
            let mut args = [
                ptr_arg(&mut qp),
                ptr_arg(&mut kq),
                ptr_arg(&mut ksc),
                ptr_arg(&mut vq),
                ptr_arg(&mut vsc),
                ptr_arg(&mut sel),
                ptr_arg(&mut pp),
                u32_arg(&mut po),
                ptr_arg(&mut out),
                u32_arg(&mut sb),
                u32_arg(&mut tk),
                u32_arg(&mut nh),
            ];
            // SAFETY: `n_heads == 16`, `head_dim == 256`, `d_out_dpos` holds `4 * n_heads * 256` f32s.
            unsafe { k_mqa_dp.launch((nh, 4, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        let got_sel_dpos = download_u32(&d_sel, 4 * topk);
        let got_dpos = download_f32(&d_out_dpos, 4 * n_heads * head_dim);

        let mut max_shared_diff = 0.0f32;
        let mut max_dpos_diff = 0.0f32;
        let mut ref_o = vec![0.0f32; n_heads * head_dim];
        let mut cpu_sel = Vec::new();
        for b in 0..sub {
            let sl = start_pos + b + 1;
            dsa_indexer_select(
                &idx_q_ref[b * idx_nh * idx_hd..(b + 1) * idx_nh * idx_hd],
                &idx_w[b * idx_nh..(b + 1) * idx_nh],
                &idx_k_ref,
                sl,
                idx_nh,
                idx_hd,
                topk,
                &mut cpu_sel,
            );
            let mut gpu_sorted: Vec<usize> = got_sel[b * topk..(b + 1) * topk].iter().map(|&x| x as usize).collect();
            let mut cpu_sorted = cpu_sel.clone();
            gpu_sorted.sort_unstable();
            cpu_sorted.sort_unstable();
            assert_eq!(gpu_sorted, cpu_sorted, "WMMA FP8 indexer top-k mismatch on slot {b}");

            sparse_mqa_step(
                &q[b * n_heads * head_dim..(b + 1) * n_heads * head_dim],
                &kc_ref,
                &vc_ref,
                &cpu_sel,
                n_heads,
                1,
                head_dim,
                &mut ref_o,
            );
            for i in 0..n_heads * head_dim {
                max_shared_diff = max_shared_diff.max((got_shared[b * n_heads * head_dim + i] - ref_o[i]).abs());
            }
            if b < 4 {
                let mut dpos_sorted: Vec<usize> =
                    got_sel_dpos[b * topk..(b + 1) * topk].iter().map(|&x| x as usize).collect();
                dpos_sorted.sort_unstable();
                assert_eq!(dpos_sorted, cpu_sorted, "persistent d_pos WMMA top-k mismatch on slot {b}");
                for i in 0..n_heads * head_dim {
                    max_dpos_diff = max_dpos_diff.max((got_dpos[b * n_heads * head_dim + i] - ref_o[i]).abs());
                }
            }
        }
        assert!(max_shared_diff < 1e-4, "dsa_mqa_shared_fp8 max diff {max_shared_diff}");
        assert!(max_dpos_diff < 1e-4, "dsa_sparse_mqa_dpos_fp8 max diff {max_dpos_diff}");
        for b in [
            d_q,
            d_kc_raw,
            d_vc_raw,
            d_ik_raw,
            d_iq,
            d_iw,
            d_iq_bf16,
            d_kq,
            d_ksc,
            d_vq,
            d_vsc,
            d_ikq,
            d_iksc,
            d_sc,
            d_sel,
            d_s1_sc,
            d_s1_idx,
            d_out_shared,
            d_out_dpos,
            d_pos,
        ] {
            dev.free(b).unwrap();
        }
    }
}

#[test]
#[ignore = "micro-benchmarks 250K-context DSA kernels on Strix Halo (gfx1151)"]
fn bench_dsa_long_context_kernels_250k() {
    use dluth_core::Backend;
    use std::ffi::c_void;
    let ptr_arg = |v: &mut u64| v as *mut u64 as *mut c_void;
    let u32_arg = |v: &mut u32| v as *mut u32 as *mut c_void;
    let f32_arg = |v: &mut f32| v as *mut f32 as *mut c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let (seq_len, sub, topk, n_heads, head_dim) = (250_000usize, 64usize, 2048usize, 16usize, 256usize);
    let (idx_nh, idx_hd) = (4usize, 128usize);
    let max_sl = seq_len + sub;

    let mut rng: u64 = 0x1234_5678_9abc_def0;
    let mut next_u32 = || {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };
    let d_q = dev.alloc(sub * n_heads * head_dim * 4).unwrap();
    let d_iq_bf16 = dev.alloc(sub * idx_nh * idx_hd * 2).unwrap();
    let d_iw = dev.alloc(sub * idx_nh * 4).unwrap();
    let d_kq = dev.alloc(max_sl * head_dim).unwrap();
    let d_ksc = dev.alloc(max_sl * 2 * 4).unwrap();
    let d_vq = dev.alloc(max_sl * head_dim).unwrap();
    let d_vsc = dev.alloc(max_sl * 2 * 4).unwrap();
    let d_ikq = dev.alloc(max_sl * idx_hd).unwrap();
    let d_iksc = dev.alloc(max_sl * 4).unwrap();
    let d_sc = dev.alloc(sub * max_sl * 4).unwrap();
    let d_sel = dev.alloc(sub * topk * 4).unwrap();
    let d_s1_sc = dev.alloc(4 * 8 * topk * 4).unwrap();
    let d_s1_idx = dev.alloc(4 * 8 * topk * 4).unwrap();
    let d_out = dev.alloc(sub * n_heads * head_dim * 4).unwrap();
    let d_pos = dev.alloc(4).unwrap();

    let mut rand_bytes = vec![0u8; max_sl * idx_hd];
    for chunk in rand_bytes.as_chunks_mut::<4>().0 {
        *chunk = (next_u32() & 0x7E7E_7E7E).to_le_bytes();
    }
    dev.upload(&d_ikq, &rand_bytes).unwrap();
    let scales = vec![1.0f32; max_sl];
    // SAFETY: `scales` is a valid contiguous `f32` slice of `max_sl` elements.
    dev.upload(&d_iksc, unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4) }).unwrap();
    let kv_scales = vec![1.0f32; max_sl * 2];
    // SAFETY: `kv_scales` is a valid contiguous `f32` slice of `max_sl * 2` elements.
    let kv_scale_bytes = unsafe { std::slice::from_raw_parts(kv_scales.as_ptr() as *const u8, kv_scales.len() * 4) };
    dev.upload(&d_ksc, kv_scale_bytes).unwrap();
    dev.upload(&d_vsc, kv_scale_bytes).unwrap();
    let iq_bytes: Vec<u8> =
        (0..sub * idx_nh * idx_hd).flat_map(|_| (0x3F80u16 ^ ((next_u32() & 0x807F) as u16)).to_le_bytes()).collect();
    dev.upload(&d_iq_bf16, &iq_bytes).unwrap();
    let iw_vals: Vec<f32> = (0..sub * idx_nh).map(|_| ((next_u32() & 0xFF) as f32) / 255.0).collect();
    // SAFETY: `iw_vals` is a valid contiguous `f32` slice.
    dev.upload(&d_iw, unsafe { std::slice::from_raw_parts(iw_vals.as_ptr() as *const u8, iw_vals.len() * 4) }).unwrap();
    dev.upload(&d_pos, &(seq_len as u32).to_le_bytes()).unwrap();
    dev.zero_async(&d_q).unwrap();
    dev.zero_async(&d_kq).unwrap();
    dev.zero_async(&d_vq).unwrap();
    dev.synchronize().unwrap();

    let k_wmma = module.kernel("nemochonk_dsa_indexer_scores_wmma").unwrap();
    let k_sel_b = module.kernel("nemochonk_dsa_select_topk_batch").unwrap();
    let k_sel_d1 = module.kernel("nemochonk_dsa_select_topk_dpos_s1").unwrap();
    let k_sel_d2 = module.kernel("nemochonk_dsa_select_topk_dpos").unwrap();
    let k_mqa_sh = module.kernel("nemochonk_dsa_mqa_shared_fp8").unwrap();
    let k_mqa_dp = module.kernel("nemochonk_dsa_sparse_mqa_dpos_fp8").unwrap();
    let w_scale = (idx_hd as f32).powf(-0.5) * (idx_nh as f32).powf(-0.5);

    let time_it = |label: &str, iters: usize, f: &mut dyn FnMut()| {
        f();
        dev.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f();
        }
        dev.synchronize().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        eprintln!("{label}: {ms:.3} ms/call");
        ms
    };

    let ms_idx_64 = time_it("wmma_indexer_h4 (prefill sub=64, 250K)", 5, &mut || {
        let (mut iq, mut iw, mut ikq, mut iksc, mut ikf, mut sc, mut pp) =
            (d_iq_bf16.handle, d_iw.handle, d_ikq.handle, d_iksc.handle, 0u64, d_sc.handle, 0u64);
        let (mut po, mut sb, mut ss, mut tk, mut ws) =
            (seq_len as u32, sub as u32, max_sl as u32, topk as u32, w_scale);
        let mut args = [
            ptr_arg(&mut iq),
            ptr_arg(&mut iw),
            ptr_arg(&mut ikq),
            ptr_arg(&mut iksc),
            ptr_arg(&mut ikf),
            ptr_arg(&mut sc),
            ptr_arg(&mut pp),
            u32_arg(&mut po),
            u32_arg(&mut sb),
            u32_arg(&mut ss),
            u32_arg(&mut tk),
            f32_arg(&mut ws),
        ];
        // SAFETY: benchmark buffers sized for `sub * max_sl`.
        unsafe { k_wmma.launch((ss.div_ceil(64), sb.div_ceil(64), 1), (256, 1, 1), &mut args) }.unwrap();
    });
    let ms_sel_64 = time_it("select_topk_batch (prefill sub=64, 250K)", 5, &mut || {
        let (mut sc, mut sel) = (d_sc.handle, d_sel.handle);
        let (mut sp, mut sb, mut ss, mut tk) = (seq_len as u32, sub as u32, max_sl as u32, topk as u32);
        let mut args = [
            ptr_arg(&mut sc),
            ptr_arg(&mut sel),
            u32_arg(&mut sp),
            u32_arg(&mut sb),
            u32_arg(&mut ss),
            u32_arg(&mut tk),
        ];
        // SAFETY: benchmark buffers sized for `sub * topk`.
        unsafe { k_sel_b.launch((sb, 1, 1), (256, 1, 1), &mut args) }.unwrap();
    });
    let ms_mqa_64 = time_it("mqa_shared_fp8 (prefill sub=64, topk=2048)", 5, &mut || {
        let (mut qp, mut kq, mut ksc, mut vq, mut vsc, mut sel, mut out) =
            (d_q.handle, d_kq.handle, d_ksc.handle, d_vq.handle, d_vsc.handle, d_sel.handle, d_out.handle);
        let (mut sp, mut sb, mut tk) = (seq_len as u32, sub as u32, topk as u32);
        let mut args = [
            ptr_arg(&mut qp),
            ptr_arg(&mut kq),
            ptr_arg(&mut ksc),
            ptr_arg(&mut vq),
            ptr_arg(&mut vsc),
            ptr_arg(&mut sel),
            ptr_arg(&mut out),
            u32_arg(&mut sp),
            u32_arg(&mut sb),
            u32_arg(&mut tk),
        ];
        // SAFETY: benchmark buffers sized for `sub * 16 * 256`.
        unsafe { k_mqa_sh.launch((sb, 1, 1), (512, 1, 1), &mut args) }.unwrap();
    });
    let ms_idx_4 = time_it("wmma_indexer_h4_dpos (verify b=4, 250K)", 10, &mut || {
        let (mut iq, mut iw, mut ikq, mut iksc, mut ikf, mut sc, mut pp) =
            (d_iq_bf16.handle, d_iw.handle, d_ikq.handle, d_iksc.handle, 0u64, d_sc.handle, d_pos.handle);
        let (mut po, mut sb, mut ss, mut tk, mut ws) = (0u32, 4u32, max_sl as u32, topk as u32, w_scale);
        let mut args = [
            ptr_arg(&mut iq),
            ptr_arg(&mut iw),
            ptr_arg(&mut ikq),
            ptr_arg(&mut iksc),
            ptr_arg(&mut ikf),
            ptr_arg(&mut sc),
            ptr_arg(&mut pp),
            u32_arg(&mut po),
            u32_arg(&mut sb),
            u32_arg(&mut ss),
            u32_arg(&mut tk),
            f32_arg(&mut ws),
        ];
        // SAFETY: persistent grid `(160, 1, 1)`, block `(128, 1, 1)` scores `4` tokens.
        unsafe { k_wmma.launch((160, 1, 1), (128, 1, 1), &mut args) }.unwrap();
    });
    let ms_sel_4 = time_it("select_topk_dpos_2stage (verify b=4, 250K)", 10, &mut || {
        let (mut sc, mut s1_sc, mut s1_idx, mut sel, mut pp) =
            (d_sc.handle, d_s1_sc.handle, d_s1_idx.handle, d_sel.handle, d_pos.handle);
        let (mut po, mut sb, mut ss, mut tk) = (0u32, 4u32, max_sl as u32, topk as u32);
        let mut a1 = [
            ptr_arg(&mut sc),
            ptr_arg(&mut s1_sc),
            ptr_arg(&mut s1_idx),
            ptr_arg(&mut sel),
            ptr_arg(&mut pp),
            u32_arg(&mut po),
            u32_arg(&mut sb),
            u32_arg(&mut ss),
            u32_arg(&mut tk),
        ];
        // SAFETY: benchmark buffers sized for `4 * 8 * topk`.
        unsafe { k_sel_d1.launch((8, 4, 1), (256, 1, 1), &mut a1) }.unwrap();
        let mut a2 = [
            ptr_arg(&mut s1_sc),
            ptr_arg(&mut s1_idx),
            ptr_arg(&mut sel),
            ptr_arg(&mut pp),
            u32_arg(&mut po),
            u32_arg(&mut sb),
            u32_arg(&mut tk),
        ];
        // SAFETY: benchmark buffers sized for `4 * topk`.
        unsafe { k_sel_d2.launch((4, 1, 1), (256, 1, 1), &mut a2) }.unwrap();
    });
    let ms_mqa_4 = time_it("sparse_mqa_dpos_fp8 (verify b=4, topk=2048)", 10, &mut || {
        let (mut qp, mut kq, mut ksc, mut vq, mut vsc, mut sel, mut pp, mut out) = (
            d_q.handle,
            d_kq.handle,
            d_ksc.handle,
            d_vq.handle,
            d_vsc.handle,
            d_sel.handle,
            d_pos.handle,
            d_out.handle,
        );
        let (mut po, mut sb, mut tk, mut nh) = (0u32, 4u32, topk as u32, n_heads as u32);
        let mut args = [
            ptr_arg(&mut qp),
            ptr_arg(&mut kq),
            ptr_arg(&mut ksc),
            ptr_arg(&mut vq),
            ptr_arg(&mut vsc),
            ptr_arg(&mut sel),
            ptr_arg(&mut pp),
            u32_arg(&mut po),
            ptr_arg(&mut out),
            u32_arg(&mut sb),
            u32_arg(&mut tk),
            u32_arg(&mut nh),
        ];
        // SAFETY: benchmark buffers sized for `4 * 16 * 256`.
        unsafe { k_mqa_dp.launch((nh, 4, 1), (256, 1, 1), &mut args) }.unwrap();
    });

    eprintln!(
        "=== 9-LAYER TOTALS AT 250K ===\n  1024-tok prefill DSA: idx={:.1} ms + topk={:.1} ms + mqa={:.1} ms = {:.1} ms\n  b=4 verify sweep DSA: idx={:.2} ms + topk={:.2} ms + mqa={:.2} ms = {:.2} ms",
        ms_idx_64 * 16.0 * 9.0,
        ms_sel_64 * 16.0 * 9.0,
        ms_mqa_64 * 16.0 * 9.0,
        (ms_idx_64 + ms_sel_64 + ms_mqa_64) * 16.0 * 9.0,
        ms_idx_4 * 9.0,
        ms_sel_4 * 9.0,
        ms_mqa_4 * 9.0,
        (ms_idx_4 + ms_sel_4 + ms_mqa_4) * 9.0,
    );

    for b in
        [d_q, d_iq_bf16, d_iw, d_kq, d_ksc, d_vq, d_vsc, d_ikq, d_iksc, d_sc, d_sel, d_s1_sc, d_s1_idx, d_out, d_pos]
    {
        dev.free(b).unwrap();
    }
}

#[test]
#[ignore = "requires DLUTH_NEMOCHONK_95B real checkpoint and a Strix Halo (gfx1151) GPU"]
fn real_nemochonk_gpu_generates_and_measures_throughput() {
    let Ok(dir) = std::env::var("DLUTH_NEMOCHONK_95B") else {
        eprintln!("skip: DLUTH_NEMOCHONK_95B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tok = TekkenTokenizer::from_dir(&dir).unwrap();
    let eos = tok.eos_id().unwrap();
    let think_id = tok.require_special_token("[THINK]").unwrap();

    let t_load = Instant::now();
    let ops = HipNemoChonkOps::load(&dev, &module, cfg, &weights, 4608).unwrap();
    let mut gpu = HipNemoChonk::from_ops(ops);
    eprintln!("loaded 95.2B NemoChonk (+MTP) onto gfx1151 in {:.2}s", t_load.elapsed().as_secs_f64());

    let prompt = encode_single_turn(
        &tok,
        "Write a concise Rust function that merges overlapping half-open intervals and include a brief explanation.",
        NemoChonkEffort::Low,
    )
    .unwrap();
    eprintln!("prompt length: {} tokens", prompt.len());

    // Warm up GPU clocks / page tables before timing guesses = 0..3.
    let _ = gpu.ops_mut().generate_greedy_speculative(&prompt, 4, eos, 0, &mut |_| {}).unwrap();

    // 1. Plain greedy baseline (guesses=0) with batched prefill.
    let mut plain_ids = Vec::new();
    let mut ttft_plain = 0.0f64;
    let t0 = Instant::now();
    let mut t_dec = Instant::now();
    let s0 = gpu
        .ops_mut()
        .generate_greedy_speculative(&prompt, 128, eos, 0, &mut |tid| {
            if plain_ids.is_empty() {
                ttft_plain = t0.elapsed().as_secs_f64();
                t_dec = Instant::now();
            }
            plain_ids.push(tid);
        })
        .unwrap();
    let dec_s0 = t_dec.elapsed().as_secs_f64();
    let rate0 = plain_ids.len().saturating_sub(1) as f64 / dec_s0.max(1e-9);
    let ms_sw0 = 1000.0 * dec_s0 / s0.sweeps.saturating_sub(1).max(1) as f64;
    eprintln!(
        "guesses=0: produced={} sweeps={} ttft={:.2}s ({:.1} prompt tok/s) decode={:.2} tok/s ({:.1} ms/sweep)",
        s0.produced,
        s0.sweeps,
        ttft_plain,
        prompt.len() as f64 / ttft_plain.max(1e-9),
        rate0,
        ms_sw0
    );
    assert_eq!(plain_ids[0], think_id);

    // 2. Built-in MoE MTP speculative decoding for guesses = 1, 2, 3 (must match guesses=0 token for token).
    for g in [1usize, 2, 3] {
        let mut spec_ids = Vec::new();
        let mut ttft_g = 0.0f64;
        let t0 = Instant::now();
        let mut t_dec = Instant::now();
        let sg = gpu
            .ops_mut()
            .generate_greedy_speculative(&prompt, 128, eos, g, &mut |tid| {
                if spec_ids.is_empty() {
                    ttft_g = t0.elapsed().as_secs_f64();
                    t_dec = Instant::now();
                }
                spec_ids.push(tid);
            })
            .unwrap();
        let dec_sg = t_dec.elapsed().as_secs_f64();
        let rate_g = spec_ids.len().saturating_sub(1) as f64 / dec_sg.max(1e-9);
        let ms_sw = 1000.0 * dec_sg / sg.sweeps.saturating_sub(1).max(1) as f64;
        let acc_pct = if sg.drafted > 0 { 100.0 * sg.accepted as f64 / sg.drafted as f64 } else { 0.0 };
        eprintln!(
            "guesses={g}: produced={} sweeps={} accepted={}/{} ({:.1}%) ttft={:.2}s decode={:.2} tok/s ({:.1} ms/sweep, {:.2}x vs plain)",
            sg.produced,
            sg.sweeps,
            sg.accepted,
            sg.drafted,
            acc_pct,
            ttft_g,
            rate_g,
            ms_sw,
            rate_g / rate0.max(1e-9)
        );
        assert_eq!(spec_ids, plain_ids, "MTP guesses={g} must match guesses=0 token for token!");
    }

    // 3. Measure batched prefill throughput on ~250-token and ~1024-token prompts.
    for (reps, label) in [(18usize, "250-tok"), (75usize, "1024-tok")] {
        let long_text = "Explain how a hash map resolves collisions using Robin Hood open addressing. ".repeat(reps);
        let long_prompt = encode_single_turn(&tok, &long_text, NemoChonkEffort::Low).unwrap();
        gpu.reset();
        let t_lp = Instant::now();
        let _ = gpu.ops_mut().prefill_greedy(&long_prompt).unwrap();
        let lp_s = t_lp.elapsed().as_secs_f64();
        eprintln!(
            "batched prefill ({label}): {} tokens in {:.2}s ({:.1} prompt tok/s)",
            long_prompt.len(),
            lp_s,
            long_prompt.len() as f64 / lp_s.max(1e-9)
        );
    }

    let rendered = tok.decode(&plain_ids, SpecialTokenPolicy::Keep).unwrap();
    eprintln!("sample output:\n{rendered}");
}

#[test]
#[ignore = "requires DLUTH_NEMOCHONK_95B real checkpoint and a Strix Halo (gfx1151) GPU"]
fn real_nemochonk_gpu_vision_understands_synthetic_image() {
    use dluth_model::inkling::prompt::{ContentPart, Message, Role};
    use dluth_model::nemochonk::{encode_chat_multimodal, preprocess_image_bytes, DEFAULT_MAX_IMAGE_PIXELS};

    let Ok(dir) = std::env::var("DLUTH_NEMOCHONK_95B") else {
        eprintln!("skip: DLUTH_NEMOCHONK_95B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let cfg = load_config(&dir).unwrap();
    let vcfg = cfg.vision.expect("real NemoChonk checkpoint must include vision_encoder");
    let weights = Weights::open_dir(&dir).unwrap();
    let tok = TekkenTokenizer::from_dir(&dir).unwrap();
    let eos = tok.eos_id().unwrap();

    // Build a 256x256 BMP with a bright red square centered on a solid blue background.
    let (w, h) = (256u32, 256u32);
    let row_bytes = (w * 3).next_multiple_of(4);
    let file_size = 54 + row_bytes * h;
    let mut bmp = Vec::with_capacity(file_size as usize);
    bmp.extend_from_slice(b"BM");
    bmp.extend_from_slice(&file_size.to_le_bytes());
    bmp.extend_from_slice(&0u32.to_le_bytes());
    bmp.extend_from_slice(&54u32.to_le_bytes());
    bmp.extend_from_slice(&40u32.to_le_bytes());
    bmp.extend_from_slice(&w.to_le_bytes());
    bmp.extend_from_slice(&h.to_le_bytes());
    bmp.extend_from_slice(&1u16.to_le_bytes());
    bmp.extend_from_slice(&24u16.to_le_bytes());
    bmp.extend_from_slice(&[0u8; 24]);
    for y in 0..h {
        for x in 0..w {
            let in_square = (80..176).contains(&x) && (80..176).contains(&y);
            if in_square {
                bmp.extend_from_slice(&[10, 10, 240]); // BGR red
            } else {
                bmp.extend_from_slice(&[240, 20, 10]); // BGR blue
            }
        }
    }

    let t_vload = Instant::now();
    let vision = HipNemoChonkVision::load(&dev, &module, &cfg, &weights).unwrap();
    let vload_s = t_vload.elapsed().as_secs_f64();

    let prep = preprocess_image_bytes(&bmp, &vcfg, DEFAULT_MAX_IMAGE_PIXELS).unwrap();
    let t_enc = Instant::now();
    let embeds = vision.encode(&prep.patches, prep.grid_h, prep.grid_w).unwrap();
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "real vision: loaded in {:.2}s, encoded {}x{} patches ({} merged tokens) in {:.1} ms",
        vload_s,
        prep.grid_h,
        prep.grid_w,
        prep.num_merged_tokens(),
        enc_ms
    );

    let msg = Message::with_parts(
        Role::User,
        vec![
            ContentPart::Image { bytes: bmp, sha256: [0; 32] },
            ContentPart::Text("Describe the exact shape and colors in this image in one short sentence.".into()),
        ],
    );
    let prompt_ids = encode_chat_multimodal(&tok, Some(&vcfg), &[msg], &[], Some(NemoChonkEffort::Low), |_, _| {
        Ok((prep.merged_h, prep.merged_w))
    })
    .unwrap();

    let gpu_ops = HipNemoChonkOps::load(&dev, &module, cfg, &weights, 2048).unwrap();
    let mut gpu = HipNemoChonk::from_ops(gpu_ops);
    let mut out_ids = Vec::new();
    let t_gen = Instant::now();
    let stats = gpu
        .ops_mut()
        .generate_greedy_speculative_mixed(&prompt_ids, Some((vcfg.image_token_id, &embeds)), 96, eos, 3, &mut |tid| {
            out_ids.push(tid);
        })
        .unwrap();
    let total_s = t_gen.elapsed().as_secs_f64();
    let rendered = tok.decode(&out_ids, SpecialTokenPolicy::Keep).unwrap();
    eprintln!(
        "real vision reply ({} prompt toks, {} gen toks, accepted {}/{}, {:.2}s):\n{rendered}",
        prompt_ids.len(),
        stats.produced,
        stats.accepted,
        stats.drafted,
        total_s
    );
    let lower = rendered.to_lowercase();
    assert!(lower.contains("red"), "expected model to mention red in: {rendered}");
    assert!(lower.contains("blue"), "expected model to mention blue in: {rendered}");
    assert!(lower.contains("square") || lower.contains("rectangle"), "expected shape in: {rendered}");
}

#[test]
#[ignore = "requires DLUTH_NEMOCHONK_95B real checkpoint and a Strix Halo (gfx1151) GPU"]
fn real_nemochonk_gpu_profile_kernels() {
    let Ok(dir) = std::env::var("DLUTH_NEMOCHONK_95B") else {
        eprintln!("skip: DLUTH_NEMOCHONK_95B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tok = TekkenTokenizer::from_dir(&dir).unwrap();
    let eos = tok.eos_id().unwrap();

    let t_load = Instant::now();
    let ops = HipNemoChonkOps::load(&dev, &module, cfg, &weights, 4608).unwrap();
    let mut gpu = HipNemoChonk::from_ops(ops);
    eprintln!("profile: loaded 95.2B in {:.2}s", t_load.elapsed().as_secs_f64());

    let prompt = encode_single_turn(
        &tok,
        "Write a concise Rust function that merges overlapping half-open intervals and include a brief explanation.",
        NemoChonkEffort::Low,
    )
    .unwrap();
    let _ = gpu.ops_mut().generate_greedy_speculative(&prompt, 4, eos, 0, &mut |_| {}).unwrap();

    let print_top = |label: &str, dev: &HipDevice, wall_ms: f64| {
        let mut by_name: std::collections::HashMap<String, (f64, usize)> = std::collections::HashMap::new();
        let mut total_k = 0.0f64;
        let mut total_calls = 0usize;
        for ((name, _blocks), (dur, cnt)) in dev.kernel_times() {
            let ms = dur.as_secs_f64() * 1000.0;
            let e = by_name.entry(name).or_default();
            e.0 += ms;
            e.1 += cnt;
            total_k += ms;
            total_calls += cnt;
        }
        let mut rows: Vec<(String, f64, usize)> = by_name.into_iter().map(|(n, (ms, c))| (n, ms, c)).collect();
        rows.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!(
            "\n=== PROFILE {label}: wall={wall_ms:.1} ms, kernels={total_k:.1} ms ({:.1}%), calls={total_calls} ===",
            100.0 * total_k / wall_ms.max(1e-6)
        );
        for (name, ms, cnt) in rows.iter().take(18) {
            eprintln!(
                "  {:42} {:8.2} ms ({:5.1}%)  {:6} calls  ({:.3} ms/call)",
                name,
                ms,
                100.0 * ms / wall_ms.max(1e-6),
                cnt,
                ms / (*cnt).max(1) as f64
            );
        }
    };

    // 1. Plain decode (16 tokens)
    gpu.reset();
    let first = gpu.ops_mut().prefill_greedy(&prompt).unwrap();
    dev.time_kernels(true);
    let t0 = Instant::now();
    let mut tok_id = first;
    for _ in 0..16 {
        tok_id = gpu.ops_mut().step_greedy_target_only(tok_id).unwrap();
    }
    let wall = t0.elapsed().as_secs_f64() * 1000.0;
    print_top("B=1 decode (16 tok)", &dev, wall);
    dev.time_kernels(false);

    // 2. MTP guesses=3 (8 sweeps = ~20 tokens)
    gpu.reset();
    let mut anchor = gpu.ops_mut().prefill_greedy(&prompt).unwrap();
    dev.time_kernels(true);
    let t0 = Instant::now();
    for _ in 0..8 {
        let (drafts, _) = gpu.ops_mut().draft_mtp(anchor, 3, false).unwrap();
        let mut vt = Vec::with_capacity(4);
        vt.push(anchor);
        vt.extend_from_slice(&drafts);
        let ver = gpu.ops_mut().verify_batch_greedy(&vt).unwrap();
        let mut acc = 0usize;
        for (j, &d) in drafts.iter().enumerate() {
            if ver[j] == d {
                acc += 1;
            } else {
                break;
            }
        }
        anchor = ver[acc];
        gpu.ops_mut().commit_verified(acc).unwrap();
    }
    let wall = t0.elapsed().as_secs_f64() * 1000.0;
    print_top("MTP guesses=3 (8 sweeps)", &dev, wall);
    dev.time_kernels(false);

    // 3. Batched prefill (250 tokens, ~1000 tokens, and ~4096 tokens)
    for reps in [18usize, 75usize, 310usize] {
        let long_text = "Explain how a hash map resolves collisions using Robin Hood open addressing. ".repeat(reps);
        let long_prompt = encode_single_turn(&tok, &long_text, NemoChonkEffort::Low).unwrap();
        gpu.reset();
        dev.time_kernels(true);
        let t0 = Instant::now();
        let _ = gpu.ops_mut().prefill_greedy(&long_prompt).unwrap();
        let wall = t0.elapsed().as_secs_f64() * 1000.0;
        print_top(&format!("Batched prefill ({} tok)", long_prompt.len()), &dev, wall);
        dev.time_kernels(false);
    }
}

#[test]
fn nemochonk_gpu_batch4096_wmma_and_moe_decode_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use dluth_kernels::nemochonk::clamped_relu2_inplace;
    use std::ffi::c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let ptr_arg = |p: &mut u64| -> *mut c_void { (p as *mut u64).cast() };
    let u32_arg = |v: &mut u32| -> *mut c_void { (v as *mut u32).cast() };
    let f32_arg = |v: &mut f32| -> *mut c_void { (v as *mut f32).cast() };

    let upload_f32 = |data: &[f32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u16 = |data: &[u16]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 2).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u32 = |data: &[u32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u8 = |data: &[u8]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len()).unwrap();
        dev.upload(&buf, data).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };

    let mut seed: u64 = 0xB47C_4096_1151_ABCDu64;
    let mut next_f32 = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // 1. L2-swizzled `matmul_bf16_wmma_128` (`BM=128, BN=128, BK=64`, `GROUP_M=4`):
    //    `batch = 528` (5 M-tiles -> exercises full 4-tile group + 1-tile tail group!),
    //    `rows = 272` (3 N-tiles -> non-aligned tail), `cols = 192` (3 K-tiles), relu2=false/true.
    {
        let (batch, rows, cols) = (528usize, 272usize, 192usize);
        let x: Vec<f32> = (0..batch * cols).map(|_| next_f32(0.4)).collect();
        let w_f32: Vec<f32> = (0..rows * cols).map(|_| next_f32(0.25)).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let d_x = upload_f32(&x);
        let d_x_bf16 = dev.alloc(batch * cols * 2).unwrap();
        let d_w = upload_u16(&w_bf16);
        let d_out = dev.alloc(batch * rows * 4).unwrap();

        let k_cast = module.kernel("nemochonk_f32_to_bf16").unwrap();
        let k_wmma128 = module.kernel("nemochonk_matmul_bf16_wmma_128").unwrap();

        let mut src_p = d_x.handle;
        let mut dst_p = d_x_bf16.handle;
        let mut n = (batch * cols) as u32;
        let mut c_args = [ptr_arg(&mut src_p), ptr_arg(&mut dst_p), u32_arg(&mut n)];
        // SAFETY: `d_x` holds `n` f32s and `d_x_bf16` holds `n` u16s (`n % 8 == 0`).
        unsafe { k_cast.launch(((n / 8).div_ceil(256), 1, 1), (256, 1, 1), &mut c_args) }.unwrap();

        for relu2 in [false, true] {
            for out_bf16 in [false, true] {
                let mut w_p = d_w.handle;
                let mut xb_p = d_x_bf16.handle;
                let mut o_p = d_out.handle;
                let mut r = rows as u32;
                let mut c = cols as u32;
                let mut b = batch as u32;
                let mut apply = u32::from(relu2);
                let mut clamp = 15.0f32;
                let mut ob = u32::from(out_bf16);
                let mut args = [
                    ptr_arg(&mut w_p),
                    ptr_arg(&mut xb_p),
                    ptr_arg(&mut o_p),
                    u32_arg(&mut r),
                    u32_arg(&mut c),
                    u32_arg(&mut b),
                    u32_arg(&mut apply),
                    f32_arg(&mut clamp),
                    u32_arg(&mut ob),
                ];
                // SAFETY: `cols % 64 == 0`, buffers match `rows`, `cols`, `batch`.
                unsafe { k_wmma128.launch((b.div_ceil(128), r.div_ceil(128), 1), (256, 1, 1), &mut args) }.unwrap();

                let got_f32 = if !out_bf16 { Some(download_f32(&d_out, batch * rows)) } else { None };
                let got_bf16 = if out_bf16 {
                    let mut bytes = vec![0u8; batch * rows * 2];
                    dev.download(&d_out, &mut bytes).unwrap();
                    Some(bytes.as_chunks::<2>().0.iter().map(|&ch| u16::from_le_bytes(ch)).collect::<Vec<u16>>())
                } else {
                    None
                };

                let mut max_diff = 0.0f32;
                let mut max_ulp = 0u32;
                for bi in 0..batch {
                    let mut ref_row = vec![0.0f32; rows];
                    for (ri, out_slot) in ref_row.iter_mut().enumerate() {
                        let mut sum = 0.0f32;
                        for ci in 0..cols {
                            let xv = bf16_to_f32(f32_to_bf16(x[bi * cols + ci]));
                            let wv = bf16_to_f32(w_bf16[ri * cols + ci]);
                            sum += xv * wv;
                        }
                        *out_slot = sum;
                    }
                    if relu2 {
                        clamped_relu2_inplace(&mut ref_row, clamp);
                    }
                    if let Some(ref gf) = got_f32 {
                        for ri in 0..rows {
                            max_diff = max_diff.max((gf[bi * rows + ri] - ref_row[ri]).abs());
                        }
                    }
                    if let Some(ref gb) = got_bf16 {
                        for ri in 0..rows {
                            let want_b = f32_to_bf16(ref_row[ri]);
                            let got_b = gb[bi * rows + ri];
                            if (bf16_to_f32(got_b) - ref_row[ri]).abs() > 1e-5 {
                                max_ulp = max_ulp.max(want_b.abs_diff(got_b) as u32);
                            }
                        }
                    }
                }
                if out_bf16 {
                    assert!(max_ulp <= 1, "matmul_bf16_wmma_128 (relu2={relu2}, bf16) max ULP {max_ulp}");
                } else {
                    assert!(max_diff < 5e-4, "matmul_bf16_wmma_128 (relu2={relu2}) max diff {max_diff}");
                }
            }
        }
        dev.free(d_x).unwrap();
        dev.free(d_x_bf16).unwrap();
        dev.free(d_w).unwrap();
        dev.free(d_out).unwrap();
    }

    let e2m1_lut: [f32; 16] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0];
    let e8m0 = |code: u8| -> f32 { f32::from_bits((code as u32) << 23) };
    let make_mxfp4 = |ne: usize, r: usize, c: usize, seed_ref: &mut u64| -> (Vec<u8>, Vec<u8>) {
        let mut codes = vec![0u8; ne * r * (c / 2)];
        let mut scales = vec![0u8; ne * r * (c / 32)];
        for b in &mut codes {
            *seed_ref = seed_ref.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (*seed_ref >> 56) as u8;
        }
        for s in &mut scales {
            *seed_ref = seed_ref.wrapping_mul(6364136223846793005).wrapping_add(1);
            *s = 122 + ((*seed_ref >> 60) as u8 % 5);
        }
        (codes, scales)
    };
    let cpu_mxfp4_dot =
        |codes: &[u8], scales: &[u8], eid: usize, rows: usize, cols: usize, r: usize, xv: &[f32]| -> f32 {
            let row_c = &codes[(eid * rows + r) * (cols / 2)..(eid * rows + r + 1) * (cols / 2)];
            let row_s = &scales[(eid * rows + r) * (cols / 32)..(eid * rows + r + 1) * (cols / 32)];
            let mut sum = 0.0f32;
            for blk in 0..(cols / 32) {
                let sc = e8m0(row_s[blk]);
                let mut p = 0.0f32;
                for byte_i in 0..16 {
                    let byte = row_c[blk * 16 + byte_i];
                    let lo = e2m1_lut[(byte & 0xF) as usize];
                    let hi = e2m1_lut[(byte >> 4) as usize];
                    p += lo * xv[blk * 32 + byte_i * 2] + hi * xv[blk * 32 + byte_i * 2 + 1];
                }
                sum += p * sc;
            }
            sum
        };

    // 2. Chained `moe_mxfp4_grouped_wmma_m64` (`tile_m=64`) and `moe_mxfp4_grouped_wmma_m128` (`tile_m=128`):
    //    exercise multi-tile hot experts (>tile_m), partial middle experts (`active0 && !active1` and
    //    `!active0`), and chained BF16 `exp_mid` with `clamped_relu2` -> FP32 `exp_out`.
    let k_cast = module.kernel("nemochonk_f32_to_bf16").unwrap();
    let k_grp = module.kernel("nemochonk_moe_group_slots").unwrap();
    for (tile_m, k_name, batch) in [
        (64usize, "nemochonk_moe_mxfp4_grouped_wmma_m64", 96usize),
        (128usize, "nemochonk_moe_mxfp4_grouped_wmma_m128", 160usize),
    ] {
        let (top_k, num_experts) = (4usize, 6usize);
        let (latent_dim, hidden_dim) = (128usize, 256usize);
        let total_slots = batch * top_k;
        let max_tiles = total_slots.min(num_experts) + total_slots / tile_m + 1;

        let x: Vec<f32> = (0..batch * latent_dim).map(|_| next_f32(0.35)).collect();
        // Expert 0 gets >tile_m slots (multi-tile), expert 1 gets ~78 slots (exercises wave_m=2 half-active),
        // expert 2 gets ~45 slots, experts 3..5 get small counts (<32).
        let topk_ids: Vec<u32> = (0..total_slots)
            .map(|s| {
                if s % 3 == 0 {
                    0
                } else if s < 240 && s % 3 == 1 {
                    1
                } else if s < 380 && s % 3 == 2 {
                    2
                } else {
                    (3 + (s % 3)) as u32
                }
            })
            .collect();
        let mut m_seed: u64 = 0x5678_1234_9ABC_0000u64 + tile_m as u64;
        let (w1_codes, w1_scales) = make_mxfp4(num_experts, hidden_dim, latent_dim, &mut m_seed);
        let (w2_codes, w2_scales) = make_mxfp4(num_experts, latent_dim, hidden_dim, &mut m_seed);

        let d_x = upload_f32(&x);
        let d_x_bf16 = dev.alloc(batch * latent_dim * 2).unwrap();
        let d_ids = upload_u32(&topk_ids);
        let d_off = dev.alloc((num_experts + 1) * 4).unwrap();
        let d_ss = dev.alloc(total_slots * 4).unwrap();
        let d_act = dev.alloc(num_experts * 4).unwrap();
        let d_nact = dev.alloc(4).unwrap();
        let d_teid = dev.alloc(max_tiles * 4).unwrap();
        let d_tstart = dev.alloc(max_tiles * 4).unwrap();
        let d_tcnt = dev.alloc(max_tiles * 4).unwrap();
        let d_nt = dev.alloc(4).unwrap();
        let d_w1c = upload_u8(&w1_codes);
        let d_w1s = upload_u8(&w1_scales);
        let d_w2c = upload_u8(&w2_codes);
        let d_w2s = upload_u8(&w2_scales);
        let d_mid = dev.alloc(total_slots * hidden_dim * 2).unwrap();
        let d_out = dev.alloc(total_slots * latent_dim * 4).unwrap();

        let k_moe = module.kernel(k_name).unwrap();
        {
            let mut src_p = d_x.handle;
            let mut dst_p = d_x_bf16.handle;
            let mut n = (batch * latent_dim) as u32;
            let mut c_args = [ptr_arg(&mut src_p), ptr_arg(&mut dst_p), u32_arg(&mut n)];
            // SAFETY: `d_x` and `d_x_bf16` hold `n` elements (`n % 8 == 0`).
            unsafe { k_cast.launch(((n / 8).div_ceil(256), 1, 1), (256, 1, 1), &mut c_args) }.unwrap();
        }
        {
            let mut ids = d_ids.handle;
            let mut off = d_off.handle;
            let mut ss = d_ss.handle;
            let mut act = d_act.handle;
            let mut nact = d_nact.handle;
            let mut teid = d_teid.handle;
            let mut tstart = d_tstart.handle;
            let mut tcnt = d_tcnt.handle;
            let mut nt = d_nt.handle;
            let mut ts = total_slots as u32;
            let mut ne = num_experts as u32;
            let mut tm = tile_m as u32;
            let mut g_args = [
                ptr_arg(&mut ids),
                ptr_arg(&mut off),
                ptr_arg(&mut ss),
                ptr_arg(&mut act),
                ptr_arg(&mut nact),
                ptr_arg(&mut teid),
                ptr_arg(&mut tstart),
                ptr_arg(&mut tcnt),
                ptr_arg(&mut nt),
                u32_arg(&mut ts),
                u32_arg(&mut ne),
                u32_arg(&mut tm),
            ];
            // SAFETY: tile buffers hold `max_tiles` u32s.
            unsafe { k_grp.launch((1, 1, 1), (256, 1, 1), &mut g_args) }.unwrap();
        }
        let clamp = 15.0f32;
        {
            let mut c = d_w1c.handle;
            let mut s = d_w1s.handle;
            let mut teid = d_teid.handle;
            let mut tstart = d_tstart.handle;
            let mut tcnt = d_tcnt.handle;
            let mut nt = d_nt.handle;
            let mut ss = d_ss.handle;
            let mut xp = d_x_bf16.handle;
            let mut op = d_mid.handle;
            let mut rows = hidden_dim as u32;
            let mut cols = latent_dim as u32;
            let mut tk = top_k as u32;
            let mut per_slot = 0u32;
            let mut relu2 = 1u32;
            let mut cl = clamp;
            let mut out_bf16 = 1u32;
            let mut args = [
                ptr_arg(&mut c),
                ptr_arg(&mut s),
                ptr_arg(&mut teid),
                ptr_arg(&mut tstart),
                ptr_arg(&mut tcnt),
                ptr_arg(&mut nt),
                ptr_arg(&mut ss),
                ptr_arg(&mut xp),
                ptr_arg(&mut op),
                u32_arg(&mut rows),
                u32_arg(&mut cols),
                u32_arg(&mut tk),
                u32_arg(&mut per_slot),
                u32_arg(&mut relu2),
                f32_arg(&mut cl),
                u32_arg(&mut out_bf16),
            ];
            // SAFETY: `d_mid` holds `total_slots * hidden_dim` BF16s.
            unsafe { k_moe.launch((rows.div_ceil(128), max_tiles as u32, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut c = d_w2c.handle;
            let mut s = d_w2s.handle;
            let mut teid = d_teid.handle;
            let mut tstart = d_tstart.handle;
            let mut tcnt = d_tcnt.handle;
            let mut nt = d_nt.handle;
            let mut ss = d_ss.handle;
            let mut xp = d_mid.handle;
            let mut op = d_out.handle;
            let mut rows = latent_dim as u32;
            let mut cols = hidden_dim as u32;
            let mut tk = top_k as u32;
            let mut per_slot = 1u32;
            let mut relu2 = 0u32;
            let mut cl = clamp;
            let mut out_bf16 = 0u32;
            let mut args = [
                ptr_arg(&mut c),
                ptr_arg(&mut s),
                ptr_arg(&mut teid),
                ptr_arg(&mut tstart),
                ptr_arg(&mut tcnt),
                ptr_arg(&mut nt),
                ptr_arg(&mut ss),
                ptr_arg(&mut xp),
                ptr_arg(&mut op),
                u32_arg(&mut rows),
                u32_arg(&mut cols),
                u32_arg(&mut tk),
                u32_arg(&mut per_slot),
                u32_arg(&mut relu2),
                f32_arg(&mut cl),
                u32_arg(&mut out_bf16),
            ];
            // SAFETY: `d_out` holds `total_slots * latent_dim` f32s.
            unsafe { k_moe.launch((rows.div_ceil(128), max_tiles as u32, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let got_mid: Vec<u16> = {
            let mut bytes = vec![0u8; total_slots * hidden_dim * 2];
            dev.download(&d_mid, &mut bytes).unwrap();
            bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
        };
        let got = download_f32(&d_out, total_slots * latent_dim);
        let mut max_w1_ulp = 0u32;
        let mut max_w2_diff = 0.0f32;
        for slot in 0..total_slots {
            let b_idx = slot / top_k;
            let eid = topk_ids[slot] as usize;
            let x_bf16_f32: Vec<f32> =
                x[b_idx * latent_dim..(b_idx + 1) * latent_dim].iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
            let mut mid_ref = vec![0.0f32; hidden_dim];
            for (r, m_slot) in mid_ref.iter_mut().enumerate() {
                *m_slot = cpu_mxfp4_dot(&w1_codes, &w1_scales, eid, hidden_dim, latent_dim, r, &x_bf16_f32);
            }
            clamped_relu2_inplace(&mut mid_ref, clamp);
            let mut mid_gpu_f32 = vec![0.0f32; hidden_dim];
            for r in 0..hidden_dim {
                let want_b = f32_to_bf16(mid_ref[r]);
                let got_b = got_mid[slot * hidden_dim + r];
                let got_f = bf16_to_f32(got_b);
                if (got_f - mid_ref[r]).abs() > 1e-5 {
                    max_w1_ulp = max_w1_ulp.max(want_b.abs_diff(got_b) as u32);
                }
                mid_gpu_f32[r] = got_f;
            }
            for r in 0..latent_dim {
                let want = cpu_mxfp4_dot(&w2_codes, &w2_scales, eid, latent_dim, hidden_dim, r, &mid_gpu_f32);
                max_w2_diff = max_w2_diff.max((got[slot * latent_dim + r] - want).abs());
            }
        }
        assert!(max_w1_ulp <= 1, "{k_name} w1 BF16 max ULP {max_w1_ulp}");
        assert!(max_w2_diff < 5e-4, "{k_name} w2 FP32 max diff {max_w2_diff}");
        for buf in [
            d_x, d_x_bf16, d_ids, d_off, d_ss, d_act, d_nact, d_teid, d_tstart, d_tcnt, d_nt, d_w1c, d_w1s, d_w2c,
            d_w2s, d_mid, d_out,
        ] {
            dev.free(buf).unwrap();
        }
    }

    // 3. Decode-path grouped MXFP4 kernels: `nemochonk_moe_mxfp4_grouped_8l` (cols=768 -> 24 blocks,
    //    8 lanes/row with 2x prefetch) and upgraded `nemochonk_moe_mxfp4_grouped` (cols=2048 -> 64 blocks,
    //    32 lanes/row with 2x prefetch + ALU E2M1 decode), exercising `nb = 1, 2, 3, 4, 5` slots/expert.
    let k_moe_8l = module.kernel("nemochonk_moe_mxfp4_grouped_8l").unwrap();
    let k_moe_32l = module.kernel("nemochonk_moe_mxfp4_grouped").unwrap();
    {
        let (batch, top_k, num_experts) = (5usize, 3usize, 6usize);
        let total_slots = batch * top_k; // 15 slots: counts = [5, 4, 3, 2, 1, 0]
        let topk_ids: Vec<u32> = vec![0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 4];
        for (cols, rows, use_8l, relu2) in [(768usize, 80usize, true, true), (2048usize, 48usize, false, false)] {
            let x: Vec<f32> = (0..batch * cols).map(|_| next_f32(0.3)).collect();
            let mut m_seed: u64 = 0xDEAD_BEEF_0000_0000u64 + cols as u64;
            let (codes, scales) = make_mxfp4(num_experts, rows, cols, &mut m_seed);

            let d_x = upload_f32(&x);
            let d_ids = upload_u32(&topk_ids);
            let d_off = dev.alloc((num_experts + 1) * 4).unwrap();
            let d_ss = dev.alloc(total_slots * 4).unwrap();
            let d_act = dev.alloc(num_experts * 4).unwrap();
            let d_nact = dev.alloc(4).unwrap();
            let d_teid = dev.alloc(8 * 4).unwrap();
            let d_tstart = dev.alloc(8 * 4).unwrap();
            let d_tcnt = dev.alloc(8 * 4).unwrap();
            let d_nt = dev.alloc(4).unwrap();
            let d_c = upload_u8(&codes);
            let d_s = upload_u8(&scales);
            let d_out = dev.alloc(total_slots * rows * 4).unwrap();

            {
                let mut ids = d_ids.handle;
                let mut off = d_off.handle;
                let mut ss = d_ss.handle;
                let mut act = d_act.handle;
                let mut nact = d_nact.handle;
                let mut teid = d_teid.handle;
                let mut tstart = d_tstart.handle;
                let mut tcnt = d_tcnt.handle;
                let mut nt = d_nt.handle;
                let mut ts = total_slots as u32;
                let mut ne = num_experts as u32;
                let mut tm = 0u32;
                let mut g_args = [
                    ptr_arg(&mut ids),
                    ptr_arg(&mut off),
                    ptr_arg(&mut ss),
                    ptr_arg(&mut act),
                    ptr_arg(&mut nact),
                    ptr_arg(&mut teid),
                    ptr_arg(&mut tstart),
                    ptr_arg(&mut tcnt),
                    ptr_arg(&mut nt),
                    u32_arg(&mut ts),
                    u32_arg(&mut ne),
                    u32_arg(&mut tm),
                ];
                // SAFETY: `num_experts <= 512`, `tile_m == 0`.
                unsafe { k_grp.launch((1, 1, 1), (256, 1, 1), &mut g_args) }.unwrap();
            }

            let clamp = 15.0f32;
            let mut c_p = d_c.handle;
            let mut s_p = d_s.handle;
            let mut act_p = d_act.handle;
            let mut nact_p = d_nact.handle;
            let mut off_p = d_off.handle;
            let mut ss_p = d_ss.handle;
            let mut x_p = d_x.handle;
            let mut o_p = d_out.handle;
            let mut r_u = rows as u32;
            let mut c_u = cols as u32;
            let mut tk_u = top_k as u32;
            let mut per_slot = 0u32;
            let mut relu_u = u32::from(relu2);
            let mut cl = clamp;
            let mut args = [
                ptr_arg(&mut c_p),
                ptr_arg(&mut s_p),
                ptr_arg(&mut act_p),
                ptr_arg(&mut nact_p),
                ptr_arg(&mut off_p),
                ptr_arg(&mut ss_p),
                ptr_arg(&mut x_p),
                ptr_arg(&mut o_p),
                u32_arg(&mut r_u),
                u32_arg(&mut c_u),
                u32_arg(&mut tk_u),
                u32_arg(&mut per_slot),
                u32_arg(&mut relu_u),
                f32_arg(&mut cl),
            ];
            let ne_grid = total_slots.min(num_experts) as u32;
            if use_8l {
                // SAFETY: `cols % 256 == 0`, buffers hold `total_slots * rows` f32s.
                unsafe { k_moe_8l.launch((r_u.div_ceil(16), ne_grid, 1), (128, 1, 1), &mut args) }.unwrap();
            } else {
                // SAFETY: `cols % 32 == 0`, buffers hold `total_slots * rows` f32s.
                unsafe { k_moe_32l.launch((r_u.div_ceil(4), ne_grid, 1), (128, 1, 1), &mut args) }.unwrap();
            }

            let got = download_f32(&d_out, total_slots * rows);
            let mut max_diff = 0.0f32;
            for slot in 0..total_slots {
                let b_idx = slot / top_k;
                let eid = topk_ids[slot] as usize;
                let xv = &x[b_idx * cols..(b_idx + 1) * cols];
                let mut want_row = vec![0.0f32; rows];
                for (r, w_slot) in want_row.iter_mut().enumerate() {
                    *w_slot = cpu_mxfp4_dot(&codes, &scales, eid, rows, cols, r, xv);
                }
                if relu2 {
                    clamped_relu2_inplace(&mut want_row, clamp);
                }
                for r in 0..rows {
                    max_diff = max_diff.max((got[slot * rows + r] - want_row[r]).abs());
                }
            }
            let label = if use_8l { "moe_mxfp4_grouped_8l" } else { "moe_mxfp4_grouped (32l ALU+2x)" };
            assert!(max_diff < 1e-4, "{label} max diff {max_diff}");
            for buf in [d_x, d_ids, d_off, d_ss, d_act, d_nact, d_teid, d_tstart, d_tcnt, d_nt, d_c, d_s, d_out] {
                dev.free(buf).unwrap();
            }
        }
    }
}

#[test]
fn nemochonk_gpu_gdp_wy_and_fused_wide_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use dluth_kernels::cpu::rmsnorm;
    use dluth_kernels::nemochonk::{
        gdp_step, rmsnorm_gated_after, wide_residual_read, wide_residual_write, GdpDims, GdpState,
    };
    use std::ffi::c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let ptr_arg = |p: &mut u64| -> *mut c_void { (p as *mut u64).cast() };
    let u32_arg = |v: &mut u32| -> *mut c_void { (v as *mut u32).cast() };
    let f32_arg = |v: &mut f32| -> *mut c_void { (v as *mut f32).cast() };

    let upload_f32 = |data: &[f32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };
    let download_u16 = |buf: &dluth_core::Buffer, n: usize| -> Vec<u16> {
        let mut bytes = vec![0u8; n * 2];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
    };

    let mut seed: u64 = 0x6D90_C160_1151_55AAu64;
    let mut next_f32 = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // 1. Zero-copy `nemochonk_gdp_conv1d_prep_hm` + all-in-LDS WMMA `nemochonk_gdp_wy_all_in_one_c16`:
    //    `heads_v = 4`, `batch = 53` (3 full 16-token chunks + 5-token tail), pre-populated non-zero
    //    conv histories and recurrent state, tested with both FP32 and BF16 fused outputs.
    {
        let heads_v = 4usize;
        let batch = 53usize;
        let gdims = GdpDims { heads_qk: heads_v, heads_v, qk_dim: 128, v_dim: 64, num_householder: 3, conv_kernel: 4 };
        let q_dim = gdims.q_dim();
        let k_dim = gdims.k_dim();
        let v_dim = gdims.v_dim_total();
        let o_dim = gdims.o_dim();
        let dec_dim = heads_v;
        let bet_dim = gdims.beta_dim();
        let fused_stride = q_dim + k_dim + v_dim + o_dim + dec_dim + bet_dim;
        let gate_off = q_dim + k_dim + v_dim;
        let eps = 1e-5f32;

        let fused_in: Vec<f32> = (0..batch * fused_stride).map(|_| next_f32(0.4)).collect();
        let q_conv_w: Vec<f32> = (0..q_dim * 4).map(|_| next_f32(0.3)).collect();
        let k_conv_w: Vec<f32> = (0..k_dim * 4).map(|_| next_f32(0.3)).collect();
        let v_conv_w: Vec<f32> = (0..v_dim * 4).map(|_| next_f32(0.3)).collect();
        let a_log: Vec<f32> = (0..heads_v).map(|_| -2.0 + next_f32(0.5)).collect();
        let dt_bias: Vec<f32> = (0..heads_v).map(|_| -1.0 + next_f32(0.5)).collect();
        let o_norm_w: Vec<f32> = (0..o_dim).map(|_| 1.0 + next_f32(0.25)).collect();

        let init_q_hist: Vec<f32> = (0..q_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_k_hist: Vec<f32> = (0..k_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_v_hist: Vec<f32> = (0..v_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_rec: Vec<f32> = (0..heads_v * 64 * 128).map(|_| next_f32(0.1)).collect();

        let mut cpu_state = GdpState::zeros(gdims);
        cpu_state.q_conv.copy_from_slice(&init_q_hist);
        cpu_state.k_conv.copy_from_slice(&init_k_hist);
        cpu_state.v_conv.copy_from_slice(&init_v_hist);
        cpu_state.recurrent.copy_from_slice(&init_rec);

        let mut cpu_out = vec![0.0f32; batch * o_dim];
        let mut step_raw = vec![0.0f32; o_dim];
        for t in 0..batch {
            let row = &fused_in[t * fused_stride..(t + 1) * fused_stride];
            let q_raw = &row[0..q_dim];
            let k_raw = &row[q_dim..q_dim + k_dim];
            let v_raw = &row[q_dim + k_dim..gate_off];
            let gate_raw = &row[gate_off..gate_off + o_dim];
            let dec_raw = &row[gate_off + o_dim..gate_off + o_dim + dec_dim];
            let bet_raw = &row[gate_off + o_dim + dec_dim..fused_stride];
            gdp_step(
                &mut cpu_state,
                q_raw,
                k_raw,
                v_raw,
                dec_raw,
                bet_raw,
                &q_conv_w,
                &k_conv_w,
                &v_conv_w,
                &a_log,
                &dt_bias,
                gdims,
                &mut step_raw,
            );
            rmsnorm_gated_after(
                &step_raw,
                gate_raw,
                &o_norm_w,
                heads_v,
                64,
                eps,
                &mut cpu_out[t * o_dim..(t + 1) * o_dim],
            );
        }

        let k_prep = module.kernel("nemochonk_gdp_conv1d_prep_hm").unwrap();
        let k_wy = module.kernel("nemochonk_gdp_wy_all_in_one_c16").unwrap();

        let d_fused = upload_f32(&fused_in);
        let d_qcw = upload_f32(&q_conv_w);
        let d_kcw = upload_f32(&k_conv_w);
        let d_vcw = upload_f32(&v_conv_w);
        let d_alog = upload_f32(&a_log);
        let d_dtb = upload_f32(&dt_bias);
        let d_onw = upload_f32(&o_norm_w);
        let d_qhi = upload_f32(&init_q_hist);
        let d_khi = upload_f32(&init_k_hist);
        let d_vhi = upload_f32(&init_v_hist);
        let d_qho = dev.alloc(init_q_hist.len() * 4).unwrap();
        let d_kho = dev.alloc(init_k_hist.len() * 4).unwrap();
        let d_vho = dev.alloc(init_v_hist.len() * 4).unwrap();
        let d_qhm = dev.alloc(batch * q_dim * 2).unwrap();
        let d_khm = dev.alloc(batch * k_dim * 2).unwrap();
        let d_vhm = dev.alloc(batch * v_dim * 2).unwrap();
        let d_ldhm = dev.alloc(batch * heads_v * 4).unwrap();
        let d_bthm = dev.alloc(batch * bet_dim * 4).unwrap();
        let d_out = dev.alloc(batch * o_dim * 4).unwrap();

        {
            let mut fused = d_fused.handle;
            let mut qhi = d_qhi.handle;
            let mut khi = d_khi.handle;
            let mut vhi = d_vhi.handle;
            let mut qcw = d_qcw.handle;
            let mut kcw = d_kcw.handle;
            let mut vcw = d_vcw.handle;
            let mut alog = d_alog.handle;
            let mut dtb = d_dtb.handle;
            let mut qho = d_qho.handle;
            let mut kho = d_kho.handle;
            let mut vho = d_vho.handle;
            let mut qhm = d_qhm.handle;
            let mut khm = d_khm.handle;
            let mut vhm = d_vhm.handle;
            let mut ldhm = d_ldhm.handle;
            let mut bthm = d_bthm.handle;
            let mut hv = heads_v as u32;
            let mut nb = batch as u32;
            let mut fs = fused_stride as u32;
            let mut args = [
                ptr_arg(&mut fused),
                ptr_arg(&mut qhi),
                ptr_arg(&mut khi),
                ptr_arg(&mut vhi),
                ptr_arg(&mut qcw),
                ptr_arg(&mut kcw),
                ptr_arg(&mut vcw),
                ptr_arg(&mut alog),
                ptr_arg(&mut dtb),
                ptr_arg(&mut qho),
                ptr_arg(&mut kho),
                ptr_arg(&mut vho),
                ptr_arg(&mut qhm),
                ptr_arg(&mut khm),
                ptr_arg(&mut vhm),
                ptr_arg(&mut ldhm),
                ptr_arg(&mut bthm),
                u32_arg(&mut hv),
                u32_arg(&mut nb),
                u32_arg(&mut fs),
            ];
            // SAFETY: all GDP prep buffers match `heads_v`, `batch`, and `fused_stride`.
            unsafe { k_prep.launch((hv, nb.div_ceil(16), 1), (128, 1, 1), &mut args) }.unwrap();
        }

        let got_qh = download_f32(&d_qho, init_q_hist.len());
        let got_kh = download_f32(&d_kho, init_k_hist.len());
        let got_vh = download_f32(&d_vho, init_v_hist.len());
        let qh_diff = got_qh.iter().zip(&cpu_state.q_conv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let kh_diff = got_kh.iter().zip(&cpu_state.k_conv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let vh_diff = got_vh.iter().zip(&cpu_state.v_conv).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            qh_diff < 1e-6 && kh_diff < 1e-6 && vh_diff < 1e-6,
            "conv hist diffs: q={qh_diff} k={kh_diff} v={vh_diff}"
        );

        for out_bf16 in [false, true] {
            let d_rec = upload_f32(&init_rec);
            let mut rec = d_rec.handle;
            let mut qhm = d_qhm.handle;
            let mut khm = d_khm.handle;
            let mut vhm = d_vhm.handle;
            let mut fused = d_fused.handle;
            let mut ldhm = d_ldhm.handle;
            let mut bthm = d_bthm.handle;
            let mut onw = d_onw.handle;
            let mut op = d_out.handle;
            let mut hv = heads_v as u32;
            let mut nb = batch as u32;
            let mut fs = fused_stride as u32;
            let mut go = gate_off as u32;
            let mut ep = eps;
            let mut ob = u32::from(out_bf16);
            let mut args = [
                ptr_arg(&mut rec),
                ptr_arg(&mut qhm),
                ptr_arg(&mut khm),
                ptr_arg(&mut vhm),
                ptr_arg(&mut fused),
                ptr_arg(&mut ldhm),
                ptr_arg(&mut bthm),
                ptr_arg(&mut onw),
                ptr_arg(&mut op),
                u32_arg(&mut hv),
                u32_arg(&mut nb),
                u32_arg(&mut fs),
                u32_arg(&mut go),
                f32_arg(&mut ep),
                u32_arg(&mut ob),
            ];
            // SAFETY: all WY buffers match `heads_v`, `batch`, `fused_stride`, and `out_bf16`.
            unsafe { k_wy.launch((hv, 1, 1), (256, 1, 1), &mut args) }.unwrap();

            let got_rec = download_f32(&d_rec, init_rec.len());
            let rec_diff = got_rec.iter().zip(&cpu_state.recurrent).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(rec_diff < 2e-3, "gdp_wy_all_in_one_c16 (bf16={out_bf16}) state max diff {rec_diff}");

            if out_bf16 {
                let got_b = download_u16(&d_out, batch * o_dim);
                let out_diff =
                    got_b.iter().zip(&cpu_out).map(|(&g, &r)| (bf16_to_f32(g) - r).abs()).fold(0.0f32, f32::max);
                assert!(out_diff < 2e-2, "gdp_wy_all_in_one_c16 (bf16=true) output max diff {out_diff}");
            } else {
                let got_f = download_f32(&d_out, batch * o_dim);
                let out_diff = got_f.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(out_diff < 5e-3, "gdp_wy_all_in_one_c16 (bf16=false) output max diff {out_diff}");
            }
            dev.free(d_rec).unwrap();
        }

        for buf in [
            d_fused, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw, d_qhi, d_khi, d_vhi, d_qho, d_kho, d_vho, d_qhm, d_khm,
            d_vhm, d_ldhm, d_bthm, d_out,
        ] {
            dev.free(buf).unwrap();
        }
    }

    // 2. Fused `nemochonk_wide_write_read_rmsnorm_batch`:
    //    test both the `float4` 3-register fast path (`dim = 3072`) and the general fallback (`dim = 70`),
    //    covering write (`update + extra_update`) + dual-read (FP32+BF16 and BF16-only) as well as read-only.
    {
        let k_wide = module.kernel("nemochonk_wide_write_read_rmsnorm_batch").unwrap();
        let (batch, num_streams, eps, max_forget) = (5usize, 4usize, 1e-5f32, 0.25f32);
        for dim in [3072usize, 70usize] {
            let init_streams: Vec<f32> = (0..batch * num_streams * dim).map(|_| next_f32(0.5)).collect();
            let update: Vec<f32> = (0..batch * dim).map(|_| next_f32(0.4)).collect();
            let extra: Vec<f32> = (0..batch * dim).map(|_| next_f32(0.3)).collect();
            let wl: Vec<f32> = (0..num_streams).map(|_| next_f32(1.0)).collect();
            let retl: Vec<f32> = (0..num_streams).map(|_| next_f32(1.0)).collect();
            let rl1: Vec<f32> = (0..num_streams).map(|_| next_f32(1.0)).collect();
            let rl2: Vec<f32> = (0..num_streams).map(|_| next_f32(1.0)).collect();
            let nw1: Vec<f32> = (0..dim).map(|_| 1.0 + next_f32(0.2)).collect();
            let nw2: Vec<f32> = (0..dim).map(|_| 1.0 + next_f32(0.2)).collect();

            let mut ref_streams = init_streams.clone();
            let mut ref_o1 = vec![0.0f32; batch * dim];
            let mut ref_o2 = vec![0.0f32; batch * dim];
            let mut tmp = vec![0.0f32; dim];
            for b in 0..batch {
                let comb: Vec<f32> = (0..dim).map(|i| update[b * dim + i] + extra[b * dim + i]).collect();
                let sb = &mut ref_streams[b * num_streams * dim..(b + 1) * num_streams * dim];
                wide_residual_write(sb, &comb, &wl, &retl, max_forget, num_streams, dim);
                wide_residual_read(sb, &rl1, num_streams, dim, &mut tmp);
                rmsnorm(&tmp, &nw1, eps, &mut ref_o1[b * dim..(b + 1) * dim]);
                wide_residual_read(sb, &rl2, num_streams, dim, &mut tmp);
                rmsnorm(&tmp, &nw2, eps, &mut ref_o2[b * dim..(b + 1) * dim]);
            }

            let d_st = upload_f32(&init_streams);
            let d_upd = upload_f32(&update);
            let d_ext = upload_f32(&extra);
            let d_wl = upload_f32(&wl);
            let d_retl = upload_f32(&retl);
            let d_rl1 = upload_f32(&rl1);
            let d_rl2 = upload_f32(&rl2);
            let d_nw1 = upload_f32(&nw1);
            let d_nw2 = upload_f32(&nw2);
            let d_o1f = dev.alloc(batch * dim * 4).unwrap();
            let d_o1b = dev.alloc(batch * dim * 2).unwrap();
            let d_o2b = dev.alloc(batch * dim * 2).unwrap();

            let mut st_p = d_st.handle;
            let mut upd_p = d_upd.handle;
            let mut ext_p = d_ext.handle;
            let mut wl_p = d_wl.handle;
            let mut retl_p = d_retl.handle;
            let mut mf = max_forget;
            let mut rl1_p = d_rl1.handle;
            let mut nw1_p = d_nw1.handle;
            let mut o1f_p = d_o1f.handle;
            let mut o1b_p = d_o1b.handle;
            let mut rl2_p = d_rl2.handle;
            let mut nw2_p = d_nw2.handle;
            let mut o2f_p = 0u64;
            let mut o2b_p = d_o2b.handle;
            let mut nb = batch as u32;
            let mut ns = num_streams as u32;
            let mut dm = dim as u32;
            let mut ep = eps;
            let mut args = [
                ptr_arg(&mut st_p),
                ptr_arg(&mut upd_p),
                ptr_arg(&mut ext_p),
                ptr_arg(&mut wl_p),
                ptr_arg(&mut retl_p),
                f32_arg(&mut mf),
                ptr_arg(&mut rl1_p),
                ptr_arg(&mut nw1_p),
                ptr_arg(&mut o1f_p),
                ptr_arg(&mut o1b_p),
                ptr_arg(&mut rl2_p),
                ptr_arg(&mut nw2_p),
                ptr_arg(&mut o2f_p),
                ptr_arg(&mut o2b_p),
                u32_arg(&mut nb),
                u32_arg(&mut ns),
                u32_arg(&mut dm),
                f32_arg(&mut ep),
            ];
            // SAFETY: all wide write+dual-read buffers match `batch`, `num_streams`, and `dim`.
            unsafe { k_wide.launch((nb, 1, 1), (256, 1, 1), &mut args) }.unwrap();

            let got_st = download_f32(&d_st, ref_streams.len());
            let got_o1f = download_f32(&d_o1f, batch * dim);
            let got_o1b = download_u16(&d_o1b, batch * dim);
            let got_o2b = download_u16(&d_o2b, batch * dim);

            let st_diff = got_st.iter().zip(&ref_streams).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let o1f_diff = got_o1f.iter().zip(&ref_o1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let mut o1b_ulp = 0u32;
            let mut o2b_ulp = 0u32;
            for i in 0..batch * dim {
                if (bf16_to_f32(got_o1b[i]) - ref_o1[i]).abs() > 1e-5 {
                    o1b_ulp = o1b_ulp.max(f32_to_bf16(ref_o1[i]).abs_diff(got_o1b[i]) as u32);
                }
                if (bf16_to_f32(got_o2b[i]) - ref_o2[i]).abs() > 1e-5 {
                    o2b_ulp = o2b_ulp.max(f32_to_bf16(ref_o2[i]).abs_diff(got_o2b[i]) as u32);
                }
            }
            assert!(st_diff < 1e-5, "wide_write_read (dim={dim}) streams max diff {st_diff}");
            assert!(o1f_diff < 1e-5, "wide_write_read (dim={dim}) out1_f32 max diff {o1f_diff}");
            assert!(o1b_ulp <= 1, "wide_write_read (dim={dim}) out1_bf16 max ULP {o1b_ulp}");
            assert!(o2b_ulp <= 1, "wide_write_read (dim={dim}) out2_bf16 max ULP {o2b_ulp}");

            for buf in [d_st, d_upd, d_ext, d_wl, d_retl, d_rl1, d_rl2, d_nw1, d_nw2, d_o1f, d_o1b, d_o2b] {
                dev.free(buf).unwrap();
            }
        }
    }

    // 3. Upgraded `nemochonk_moe_reduce_rmsnorm_batch` (3-register fast path + fused BF16 output).
    {
        let k_red = module.kernel("nemochonk_moe_reduce_rmsnorm_batch").unwrap();
        let (batch, top_k, latent_dim, eps) = (4usize, 6usize, 768usize, 1e-5f32);
        let slot_outs: Vec<f32> = (0..batch * top_k * latent_dim).map(|_| next_f32(0.5)).collect();
        let weights: Vec<f32> = (0..batch * top_k).map(|_| 0.1 + next_f32(0.2).abs()).collect();
        let norm_w: Vec<f32> = (0..latent_dim).map(|_| 1.0 + next_f32(0.2)).collect();

        let mut ref_out = vec![0.0f32; batch * latent_dim];
        for b in 0..batch {
            let mut acc = vec![0.0f32; latent_dim];
            for k in 0..top_k {
                let w = weights[b * top_k + k];
                let src = &slot_outs[(b * top_k + k) * latent_dim..(b * top_k + k + 1) * latent_dim];
                for i in 0..latent_dim {
                    acc[i] += w * src[i];
                }
            }
            rmsnorm(&acc, &norm_w, eps, &mut ref_out[b * latent_dim..(b + 1) * latent_dim]);
        }

        let d_so = upload_f32(&slot_outs);
        let d_ws = upload_f32(&weights);
        let d_nw = upload_f32(&norm_w);
        let d_of = dev.alloc(batch * latent_dim * 4).unwrap();
        let d_ob = dev.alloc(batch * latent_dim * 2).unwrap();

        let mut so_p = d_so.handle;
        let mut ws_p = d_ws.handle;
        let mut nw_p = d_nw.handle;
        let mut of_p = d_of.handle;
        let mut ob_p = d_ob.handle;
        let mut nb = batch as u32;
        let mut tk = top_k as u32;
        let mut ld = latent_dim as u32;
        let mut ep = eps;
        let mut args = [
            ptr_arg(&mut so_p),
            ptr_arg(&mut ws_p),
            ptr_arg(&mut nw_p),
            ptr_arg(&mut of_p),
            ptr_arg(&mut ob_p),
            u32_arg(&mut nb),
            u32_arg(&mut tk),
            u32_arg(&mut ld),
            f32_arg(&mut ep),
        ];
        // SAFETY: `latent_dim <= 768`, buffers match `batch`, `top_k`, and `latent_dim`.
        unsafe { k_red.launch((nb, 1, 1), (256, 1, 1), &mut args) }.unwrap();

        let got_f = download_f32(&d_of, batch * latent_dim);
        let got_b = download_u16(&d_ob, batch * latent_dim);
        let f_diff = got_f.iter().zip(&ref_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let mut b_ulp = 0u32;
        for i in 0..batch * latent_dim {
            if (bf16_to_f32(got_b[i]) - ref_out[i]).abs() > 1e-5 {
                b_ulp = b_ulp.max(f32_to_bf16(ref_out[i]).abs_diff(got_b[i]) as u32);
            }
        }
        assert!(f_diff < 1e-5, "moe_reduce_rmsnorm_batch f32 max diff {f_diff}");
        assert!(b_ulp <= 1, "moe_reduce_rmsnorm_batch bf16 max ULP {b_ulp}");
        for buf in [d_so, d_ws, d_nw, d_of, d_ob] {
            dev.free(buf).unwrap();
        }
    }
}

#[test]
fn nemochonk_gpu_spec_decode_q4_b8_top2_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use dluth_kernels::nemochonk::clamped_relu2_inplace;
    use std::ffi::c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let ptr_arg = |p: &mut u64| -> *mut c_void { (p as *mut u64).cast() };
    let u32_arg = |v: &mut u32| -> *mut c_void { (v as *mut u32).cast() };
    let f32_arg = |v: &mut f32| -> *mut c_void { (v as *mut f32).cast() };

    let upload_f32 = |data: &[f32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u16 = |data: &[u16]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 2).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };
    let download_u32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<u32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
    };
    let download_u16 = |buf: &dluth_core::Buffer, n: usize| -> Vec<u16> {
        let mut bytes = vec![0u8; n * 2];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
    };

    let mut seed: u64 = 0x59EC_D3C0_1151_7788u64;
    let mut next_f32 = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // 1. Single-weight-pass `nemochonk_matmul_bf16_b8` across `batch = 5, 7, 8, 9` (aligned and tail).
    {
        let k_b8 = module.kernel("nemochonk_matmul_bf16_b8").unwrap();
        let (rows, cols) = (73usize, 128usize);
        let w_bf16: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(next_f32(0.3))).collect();
        let d_w = upload_u16(&w_bf16);
        for batch in [5usize, 7, 8, 9] {
            let x: Vec<f32> = (0..batch * cols).map(|_| next_f32(0.4)).collect();
            let d_x = upload_f32(&x);
            let d_out = dev.alloc(batch * rows * 4).unwrap();
            for relu2 in [false, true] {
                let mut wp = d_w.handle;
                let mut xp = d_x.handle;
                let mut op = d_out.handle;
                let mut r = rows as u32;
                let mut c = cols as u32;
                let mut b = batch as u32;
                let mut apply = u32::from(relu2);
                let mut clamp = 15.0f32;
                let mut args = [
                    ptr_arg(&mut wp),
                    ptr_arg(&mut xp),
                    ptr_arg(&mut op),
                    u32_arg(&mut r),
                    u32_arg(&mut c),
                    u32_arg(&mut b),
                    u32_arg(&mut apply),
                    f32_arg(&mut clamp),
                ];
                // SAFETY: buffers match `rows`, `cols`, `batch`.
                unsafe { k_b8.launch((r.div_ceil(4), b.div_ceil(8), 1), (128, 1, 1), &mut args) }.unwrap();
                let got = download_f32(&d_out, batch * rows);
                let mut max_diff = 0.0f32;
                for bi in 0..batch {
                    let mut ref_row = vec![0.0f32; rows];
                    for (ri, slot) in ref_row.iter_mut().enumerate() {
                        let mut sum = 0.0f32;
                        for ci in 0..cols {
                            sum += bf16_to_f32(w_bf16[ri * cols + ci]) * x[bi * cols + ci];
                        }
                        *slot = sum;
                    }
                    if relu2 {
                        clamped_relu2_inplace(&mut ref_row, clamp);
                    }
                    for ri in 0..rows {
                        max_diff = max_diff.max((got[bi * rows + ri] - ref_row[ri]).abs());
                    }
                }
                assert!(max_diff < 5e-4, "matmul_bf16_b8 (batch={batch}, relu2={relu2}) max diff {max_diff}");
            }
            dev.free(d_x).unwrap();
            dev.free(d_out).unwrap();
        }
        dev.free(d_w).unwrap();
    }

    // 2. Draft-only Q4_0 quantizer + GEMV (`nemochonk_quantize_bf16_to_q4` + `nemochonk_matvec_q4`):
    //    `rows = 128, cols = 3072` (exact 95.2B hidden dim -> 96 blocks = 3 blocks/lane).
    {
        let k_q4 = module.kernel("nemochonk_quantize_bf16_to_q4").unwrap();
        let k_mv = module.kernel("nemochonk_matvec_q4").unwrap();
        let (rows, cols) = (128usize, 3072usize);
        let num_blocks = cols / 32;
        let w_bf16: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(next_f32(0.25))).collect();
        let x: Vec<f32> = (0..cols).map(|_| next_f32(0.5)).collect();

        let d_w = upload_u16(&w_bf16);
        let d_codes = dev.alloc(rows * (cols / 2)).unwrap();
        let d_scales = dev.alloc(rows * num_blocks * 2).unwrap();
        let d_x = upload_f32(&x);
        let d_out = dev.alloc(rows * 4).unwrap();

        {
            let mut sp = d_w.handle;
            let mut cp = d_codes.handle;
            let mut scp = d_scales.handle;
            let mut r = rows as u32;
            let mut c = cols as u32;
            let mut args = [ptr_arg(&mut sp), ptr_arg(&mut cp), ptr_arg(&mut scp), u32_arg(&mut r), u32_arg(&mut c)];
            // SAFETY: `cols % 32 == 0`, buffers hold `rows * cols/2` u8 codes and `rows * num_blocks` u16 scales.
            unsafe { k_q4.launch((r, (num_blocks as u32).div_ceil(8), 1), (256, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut cp = d_codes.handle;
            let mut scp = d_scales.handle;
            let mut xp = d_x.handle;
            let mut op = d_out.handle;
            let mut r = rows as u32;
            let mut c = cols as u32;
            let mut apply = 0u32;
            let mut clamp = 15.0f32;
            let mut args = [
                ptr_arg(&mut cp),
                ptr_arg(&mut scp),
                ptr_arg(&mut xp),
                ptr_arg(&mut op),
                u32_arg(&mut r),
                u32_arg(&mut c),
                u32_arg(&mut apply),
                f32_arg(&mut clamp),
            ];
            // SAFETY: Q4 buffers match `rows` and `cols`.
            unsafe { k_mv.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.unwrap();
        }

        let mut codes_host = vec![0u8; rows * (cols / 2)];
        dev.download(&d_codes, &mut codes_host).unwrap();
        let scales_host = download_u16(&d_scales, rows * num_blocks);
        let got = download_f32(&d_out, rows);

        let mut max_dequant_diff = 0.0f32;
        for ri in 0..rows {
            let mut sum = 0.0f32;
            for blk in 0..num_blocks {
                let sc = bf16_to_f32(scales_host[ri * num_blocks + blk]);
                let base_c = ri * (cols / 2) + blk * 16;
                for i in 0..16 {
                    let byte = codes_host[base_c + i];
                    let q0 = (byte & 0xF) as i32 - 8;
                    let q1 = (byte >> 4) as i32 - 8;
                    sum += (q0 as f32 * sc) * x[blk * 32 + i * 2] + (q1 as f32 * sc) * x[blk * 32 + i * 2 + 1];
                }
            }
            max_dequant_diff = max_dequant_diff.max((got[ri] - sum).abs());
        }
        assert!(max_dequant_diff < 5e-4, "matvec_q4 vs CPU Q4 dequant max diff {max_dequant_diff}");
        for buf in [d_w, d_codes, d_scales, d_x, d_out] {
            dev.free(buf).unwrap();
        }
    }

    // 3. Margin-reporting top-2 argmax (`nemochonk_argmax_part_top2` + `nemochonk_argmax_reduce_top2`):
    //    `batch = 4, vocab = 131_072`, checking exact top-1 index (with tie-breaking) and exact `top1 - top2`.
    {
        let k_p2 = module.kernel("nemochonk_argmax_part_top2").unwrap();
        let k_r2 = module.kernel("nemochonk_argmax_reduce_top2").unwrap();
        let (batch, vocab) = (4usize, 131_072usize);
        let mut logits = vec![-10.0f32; batch * vocab];
        let planted = [
            (17usize, 9.5f32, 81_921usize, 7.25f32),
            (65_535usize, 4.0f32, 65_536usize, 4.0f32), // exact tie -> lower index wins, margin = 0.0
            (131_071usize, 12.0f32, 0usize, 11.75f32),
            (4096usize, 3.5f32, 4096usize + 64 * 256, 1.0f32), // same thread sees v1 then v2 -> exercises per-thread v2 update
        ];
        for (b, &(i1, v1, i2, v2)) in planted.iter().enumerate() {
            logits[b * vocab + i1] = v1;
            logits[b * vocab + i2] = v2;
        }
        let d_lg = upload_f32(&logits);
        let d_pv1 = dev.alloc(batch * 64 * 4).unwrap();
        let d_pi1 = dev.alloc(batch * 64 * 4).unwrap();
        let d_pv2 = dev.alloc(batch * 64 * 4).unwrap();
        let d_tok = dev.alloc(batch * 4).unwrap();
        let d_mar = dev.alloc(batch * 4).unwrap();
        let mut lg = d_lg.handle;
        let mut pv1 = d_pv1.handle;
        let mut pi1 = d_pi1.handle;
        let mut pv2 = d_pv2.handle;
        let mut nb = batch as u32;
        let mut vs = vocab as u32;
        let mut a1 = [
            ptr_arg(&mut lg),
            ptr_arg(&mut pv1),
            ptr_arg(&mut pi1),
            ptr_arg(&mut pv2),
            u32_arg(&mut nb),
            u32_arg(&mut vs),
        ];
        // SAFETY: `d_lg[4, 131072]` and partial buffers `[4, 64]` are valid.
        unsafe { k_p2.launch((64, nb, 1), (256, 1, 1), &mut a1) }.unwrap();
        let mut ot = d_tok.handle;
        let mut om = d_mar.handle;
        let mut np = 64u32;
        let mut a2 = [
            ptr_arg(&mut pv1),
            ptr_arg(&mut pi1),
            ptr_arg(&mut pv2),
            ptr_arg(&mut ot),
            ptr_arg(&mut om),
            u32_arg(&mut nb),
            u32_arg(&mut np),
        ];
        // SAFETY: partial buffers `[4, 64]` and output buffers `[4]` are valid.
        unsafe { k_r2.launch((nb, 1, 1), (64, 1, 1), &mut a2) }.unwrap();

        let got_tok = download_u32(&d_tok, batch);
        let got_mar = download_f32(&d_mar, batch);
        for (b, &(i1, v1, _, v2)) in planted.iter().enumerate() {
            assert_eq!(got_tok[b] as usize, i1, "argmax_top2 token mismatch at batch {b}");
            assert!(
                (got_mar[b] - (v1 - v2)).abs() < 1e-5,
                "argmax_top2 margin mismatch at batch {b}: got {}",
                got_mar[b]
            );
        }
        for buf in [d_lg, d_pv1, d_pi1, d_pv2, d_tok, d_mar] {
            dev.free(buf).unwrap();
        }
    }

    // 4. End-to-end 7-guess strided GDP rollback + HIP Graph `verify_batch_argmax` + `draft_mtp_adaptive`
    //    on the tiny NemoChonk GPU model vs exact sequential greedy CPU oracle.
    {
        let dir = tiny_dir();
        let cfg = load_config(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
        let prompt: Vec<u32> =
            golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();

        let mut cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
        let mut gpu = HipNemoChonk::from_ops(HipNemoChonkOps::load(&dev, &module, cfg, &weights, 64).unwrap());
        assert!(gpu.ops().max_verify_guesses() >= 7);

        let mut cpu_tok = cpu
            .ops_mut()
            .prefill_batch(&prompt, true)
            .unwrap()
            .unwrap()
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i as u32)
            .unwrap();
        let mut cpu_seq = vec![cpu_tok];
        for _ in 0..14 {
            let l = cpu.step(cpu_tok).unwrap();
            cpu_tok = l.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
            cpu_seq.push(cpu_tok);
        }

        // First exercise a 7-token verify batch (anchor + 6 guesses, deliberate mismatch at slot 2 -> rollback slot 2),
        // then finish via `draft_mtp_adaptive` + `verify_batch_argmax`.
        let mut anchor = gpu.ops_mut().prefill_greedy(&prompt).unwrap();
        let mut gpu_seq = vec![anchor];
        let mut fake_batch = vec![anchor, cpu_seq[1], cpu_seq[2], cpu_seq[3] ^ 1, 0, 1, 2];
        let verified = gpu.ops_mut().verify_batch_argmax(&fake_batch).unwrap();
        assert_eq!(verified[0], cpu_seq[1]);
        assert_eq!(verified[1], cpu_seq[2]);
        assert_eq!(verified[2], cpu_seq[3]);
        gpu.ops_mut().commit_verified(2).unwrap();
        gpu_seq.push(cpu_seq[1]);
        gpu_seq.push(cpu_seq[2]);
        gpu_seq.push(verified[2]);
        anchor = verified[2];

        // Now exercise full 6-of-6 acceptance on a 7-token verify batch (using exact `matmul_bf16_b8`).
        fake_batch = vec![anchor, cpu_seq[4], cpu_seq[5], cpu_seq[6], cpu_seq[7], cpu_seq[8], cpu_seq[9]];
        let verified2 = gpu.ops_mut().verify_batch_argmax(&fake_batch).unwrap();
        for j in 0..6 {
            assert_eq!(verified2[j], cpu_seq[4 + j], "7-tok verify mismatch at slot {j}");
        }
        assert_eq!(verified2[6], cpu_seq[10]);
        gpu.ops_mut().commit_verified(6).unwrap();
        gpu_seq.extend_from_slice(&cpu_seq[4..=10]);
        anchor = cpu_seq[10];

        // Finish remaining steps with `draft_mtp_adaptive` + `verify_batch_argmax`.
        while gpu_seq.len() < cpu_seq.len() {
            let rem = cpu_seq.len() - gpu_seq.len();
            let want = 5usize.min(rem.saturating_sub(1));
            if want == 0 {
                anchor = gpu.ops_mut().step_argmax(anchor).unwrap();
                gpu_seq.push(anchor);
                break;
            }
            let drafts = gpu.ops_mut().draft_mtp_adaptive(anchor, want).unwrap();
            assert!(!drafts.is_empty());
            let mut vb = Vec::with_capacity(1 + drafts.len());
            vb.push(anchor);
            vb.extend_from_slice(&drafts);
            let res = gpu.ops_mut().verify_batch_argmax(&vb).unwrap();
            let mut acc = 0usize;
            for (j, &d) in drafts.iter().enumerate() {
                if res[j] == d {
                    acc += 1;
                } else {
                    break;
                }
            }
            gpu.ops_mut().commit_verified(acc).unwrap();
            gpu_seq.extend_from_slice(&drafts[..acc]);
            anchor = res[acc];
            gpu_seq.push(anchor);
        }
        assert_eq!(gpu_seq, cpu_seq, "7-guess rollback + adaptive MTP must match CPU greedy oracle token for token");
    }
}

#[test]
fn nemochonk_gpu_snapshot_restore_matches_cpu_and_survives_longer_pollution() {
    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");
    let dir = tiny_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();

    let mut cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let mut gpu = HipNemoChonk::from_ops(HipNemoChonkOps::load(&dev, &module, cfg.clone(), &weights, 64).unwrap());

    // Reference: continuous CPU run over `prompt` + 10 generated tokens.
    let mut ref_tok = cpu
        .step_batch(&prompt)
        .unwrap()
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, _)| i as u32)
        .unwrap();
    let mut ref_seq = vec![ref_tok];
    for _ in 0..9 {
        let l = cpu.step(ref_tok).unwrap();
        ref_tok = l.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        ref_seq.push(ref_tok);
    }

    // 1. Prefill `prompt`, take GPU snapshot, verify byte-size estimate matches actual snapshot.
    let first = gpu.ops_mut().prefill_greedy(&prompt).unwrap();
    assert_eq!(first, ref_seq[0]);
    let est = gpu.estimate_snapshot_bytes();
    let snap = gpu.snapshot().unwrap();
    assert_eq!(snap.pos, prompt.len());
    assert_eq!(est, snap.byte_size(), "GPU snapshot byte estimate must match actual snapshot size");

    // 2. Pollute GPU GDP, DSA, and MTP caches with a much longer unrelated sequence (`pos = 36`).
    gpu.reset();
    let noise: Vec<u32> = (0..36u32).map(|i| (i * 13 + 5) % cfg.vocab_size as u32).collect();
    let _ = gpu.ops_mut().prefill_greedy(&noise).unwrap();
    assert_eq!(gpu.cached(), 36);

    // 3. Restore shorter snapshot and verify plain decode matches CPU oracle bit-for-bit.
    gpu.restore(&snap).unwrap();
    assert_eq!(gpu.cached(), prompt.len());
    let mut plain_seq = vec![first];
    let mut tok = first;
    for _ in 0..9 {
        tok = gpu.ops_mut().step_argmax(tok).unwrap();
        plain_seq.push(tok);
    }
    assert_eq!(plain_seq, ref_seq, "plain decode after GPU snapshot restore must match CPU oracle");

    // 4. Restore again and verify speculative adaptive MTP + verify_batch_argmax matches CPU oracle.
    gpu.restore(&snap).unwrap();
    let mut spec_seq = vec![first];
    let mut anchor = first;
    while spec_seq.len() < ref_seq.len() {
        let rem = ref_seq.len() - spec_seq.len();
        let want = 5usize.min(rem.saturating_sub(1));
        if want == 0 {
            anchor = gpu.ops_mut().step_argmax(anchor).unwrap();
            spec_seq.push(anchor);
            break;
        }
        let drafts = gpu.ops_mut().draft_mtp_adaptive(anchor, want).unwrap();
        if drafts.is_empty() {
            anchor = gpu.ops_mut().step_argmax(anchor).unwrap();
            spec_seq.push(anchor);
            continue;
        }
        let mut vb = Vec::with_capacity(1 + drafts.len());
        vb.push(anchor);
        vb.extend_from_slice(&drafts);
        let verified = gpu.ops_mut().verify_batch_argmax(&vb).unwrap();
        let mut acc = 0usize;
        for (j, &d) in drafts.iter().enumerate() {
            if verified[j] == d {
                acc += 1;
            } else {
                break;
            }
        }
        gpu.ops_mut().commit_verified(acc).unwrap();
        spec_seq.extend_from_slice(&drafts[..acc]);
        anchor = verified[acc];
        spec_seq.push(anchor);
    }
    assert_eq!(spec_seq, ref_seq, "speculative MTP decode after GPU snapshot restore must match CPU oracle");

    // 5. Validation checks: pending verify refuses snapshot; oversized snapshot position refuses restore.
    let _ = gpu.ops_mut().verify_batch_argmax(&[anchor, 0]).unwrap();
    assert!(gpu.snapshot().is_err(), "snapshot must refuse pending verify_batch");
    gpu.ops_mut().commit_verified(0).unwrap();

    let mut bad = snap.clone();
    bad.pos = 999;
    assert!(gpu.restore(&bad).is_err(), "restore must refuse position exceeding max_seq");
}

#[test]
fn nemochonk_gpu_q8_linears_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend, Buffer};
    use dluth_kernels::blockfloat::{matvec_q8, quantize_bf16_to_q8};
    use dluth_kernels::nemochonk::clamped_relu2_inplace;
    use std::ffi::c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let upload_f32 = |vals: &[f32]| -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u16 = |vals: &[u16]| -> Buffer {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let download_f32 = |buf: &Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };
    let download_u16 = |buf: &Buffer, n: usize| -> Vec<u16> {
        let mut bytes = vec![0u8; n * 2];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
    };

    // 1. Direct kernel parity: `quantize_bf16_to_q8`, `matvec_q8`, `matmul_q8_b8`, and
    //    `matmul_q8_wmma_128` (non-multiple-of-128 rows & batch, FP32 & BF16 epilogues, relu2).
    {
        let rows = 192usize;
        let cols = 256usize;
        let num_blocks = cols / 32;
        let mut w_bf16_bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = if r == 7 && c < 32 {
                    0.0f32
                } else {
                    (((r * 41 + c * 17) as f32 * 0.031).sin() * 0.9) + (((r * 13 - c * 7) as f32 * 0.019).cos() * 0.4)
                };
                w_bf16_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        let (cpu_codes, cpu_scales) = quantize_bf16_to_q8(&w_bf16_bytes, rows, cols);

        let d_w_bf16 = dev.alloc(w_bf16_bytes.len()).unwrap();
        dev.upload(&d_w_bf16, &w_bf16_bytes).unwrap();
        let d_codes = dev.alloc(rows * cols).unwrap();
        let d_scales = dev.alloc(rows * num_blocks * 4).unwrap();

        let k_q8 = module.kernel("nemochonk_quantize_bf16_to_q8").unwrap();
        let mut p_src = d_w_bf16.handle;
        let mut p_c = d_codes.handle;
        let mut p_sc = d_scales.handle;
        let mut r_u = rows as u32;
        let mut c_u = cols as u32;
        let mut q_args = [
            &mut p_src as *mut u64 as *mut c_void,
            &mut p_c as *mut u64 as *mut c_void,
            &mut p_sc as *mut u64 as *mut c_void,
            &mut r_u as *mut u32 as *mut c_void,
            &mut c_u as *mut u32 as *mut c_void,
        ];
        // SAFETY: buffers match `[rows, cols]` BF16, `[rows, cols]` i8, `[rows, cols/32]` f32.
        unsafe { k_q8.launch((r_u, (num_blocks as u32).div_ceil(8), 1), (256, 1, 1), &mut q_args) }.unwrap();

        let mut got_codes = vec![0u8; rows * cols];
        dev.download(&d_codes, &mut got_codes).unwrap();
        let got_scales = download_f32(&d_scales, rows * num_blocks);
        for (i, (&gc, &cc)) in got_codes.iter().zip(&cpu_codes).enumerate() {
            let diff = (gc as i8 as i32 - cc as i32).abs();
            assert!(diff <= 1, "Q8 code mismatch at {i}: gpu={} cpu={cc}", gc as i8);
        }
        for (i, (&gs, &cs)) in got_scales.iter().zip(&cpu_scales).enumerate() {
            assert!((gs - cs).abs() <= 1e-6 * cs.abs().max(1.0), "Q8 scale mismatch at {i}: gpu={gs} cpu={cs}");
        }

        // 1a. `nemochonk_matvec_q8` (batch = 1) and `nemochonk_matmul_q8_b8` (batch = 2, 5, 6, 8)
        let k_mv = module.kernel("nemochonk_matvec_q8").unwrap();
        let k_b8 = module.kernel("nemochonk_matmul_q8_b8").unwrap();
        for batch in [1usize, 2, 5, 6, 8] {
            for relu2 in [false, true] {
                let x: Vec<f32> = (0..batch * cols).map(|i| ((i * 23 + 5) as f32 * 0.037).cos() * 0.7).collect();
                let d_x = upload_f32(&x);
                let d_out = dev.alloc(batch * rows * 4).unwrap();
                let mut p_c = d_codes.handle;
                let mut p_sc = d_scales.handle;
                let mut p_x = d_x.handle;
                let mut p_o = d_out.handle;
                let mut r_u = rows as u32;
                let mut c_u = cols as u32;
                let mut b_u = batch as u32;
                let mut ap = u32::from(relu2);
                let mut cl = 16.0f32;
                if batch == 1 {
                    let mut args = [
                        &mut p_c as *mut u64 as *mut c_void,
                        &mut p_sc as *mut u64 as *mut c_void,
                        &mut p_x as *mut u64 as *mut c_void,
                        &mut p_o as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut c_u as *mut u32 as *mut c_void,
                        &mut ap as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                    ];
                    // SAFETY: valid device buffers matching `[rows, cols]` Q8, `[cols]` f32, `[rows]` f32.
                    unsafe { k_mv.launch((r_u.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.unwrap();
                } else {
                    let mut args = [
                        &mut p_c as *mut u64 as *mut c_void,
                        &mut p_sc as *mut u64 as *mut c_void,
                        &mut p_x as *mut u64 as *mut c_void,
                        &mut p_o as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut c_u as *mut u32 as *mut c_void,
                        &mut b_u as *mut u32 as *mut c_void,
                        &mut ap as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                    ];
                    // SAFETY: valid device buffers matching `[rows, cols]` Q8, `[batch, cols]` f32, `[batch, rows]` f32.
                    unsafe { k_b8.launch((r_u.div_ceil(4), b_u.div_ceil(8), 1), (128, 1, 1), &mut args) }.unwrap();
                }
                let got = download_f32(&d_out, batch * rows);
                let mut ref_row = vec![0.0f32; rows];
                for bi in 0..batch {
                    matvec_q8(&cpu_codes, &cpu_scales, rows, cols, &x[bi * cols..(bi + 1) * cols], &mut ref_row);
                    if relu2 {
                        clamped_relu2_inplace(&mut ref_row, cl);
                    }
                    for r in 0..rows {
                        let g = got[bi * rows + r];
                        let w = ref_row[r];
                        assert!(
                            (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                            "q8_b8 batch={batch} relu2={relu2} ({bi},{r}): gpu={g} cpu={w}"
                        );
                    }
                }
                dev.free(d_x).unwrap();
                dev.free(d_out).unwrap();
            }
        }

        // 1b. `nemochonk_matmul_q8_wmma_128` (batch = 150, rows = 192, cols = 256, FP32 & BF16 epilogues)
        let k_wmma = module.kernel("nemochonk_matmul_q8_wmma_128").unwrap();
        let batch = 150usize;
        let x_bf16: Vec<u16> =
            (0..batch * cols).map(|i| f32_to_bf16(((i * 19 + 3) as f32 * 0.023).sin() * 0.8)).collect();
        let x_f32: Vec<f32> = x_bf16.iter().map(|&b| bf16_to_f32(b)).collect();
        let d_x_bf16 = upload_u16(&x_bf16);
        for (out_is_bf16, relu2) in [(false, false), (true, true)] {
            let d_out = dev.alloc(batch * rows * if out_is_bf16 { 2 } else { 4 }).unwrap();
            let mut p_c = d_codes.handle;
            let mut p_sc = d_scales.handle;
            let mut p_x = d_x_bf16.handle;
            let mut p_o = d_out.handle;
            let mut r_u = rows as u32;
            let mut c_u = cols as u32;
            let mut b_u = batch as u32;
            let mut ap = u32::from(relu2);
            let mut cl = 16.0f32;
            let mut ob = u32::from(out_is_bf16);
            let mut args = [
                &mut p_c as *mut u64 as *mut c_void,
                &mut p_sc as *mut u64 as *mut c_void,
                &mut p_x as *mut u64 as *mut c_void,
                &mut p_o as *mut u64 as *mut c_void,
                &mut r_u as *mut u32 as *mut c_void,
                &mut c_u as *mut u32 as *mut c_void,
                &mut b_u as *mut u32 as *mut c_void,
                &mut ap as *mut u32 as *mut c_void,
                &mut cl as *mut f32 as *mut c_void,
                &mut ob as *mut u32 as *mut c_void,
            ];
            // SAFETY: `cols % 64 == 0`, valid device buffers for `matmul_q8_wmma_128`.
            unsafe { k_wmma.launch((b_u.div_ceil(128), r_u.div_ceil(128), 1), (256, 1, 1), &mut args) }.unwrap();

            let got: Vec<f32> = if out_is_bf16 {
                download_u16(&d_out, batch * rows).into_iter().map(bf16_to_f32).collect()
            } else {
                download_f32(&d_out, batch * rows)
            };
            let tol = if out_is_bf16 { 0.08 } else { 0.03 };
            let mut ref_row = vec![0.0f32; rows];
            for bi in [0usize, 17, 127, 128, 149] {
                matvec_q8(&cpu_codes, &cpu_scales, rows, cols, &x_f32[bi * cols..(bi + 1) * cols], &mut ref_row);
                if relu2 {
                    clamped_relu2_inplace(&mut ref_row, cl);
                }
                for r in 0..rows {
                    let g = got[bi * rows + r];
                    let w = ref_row[r];
                    assert!(
                        (g - w).abs() <= tol * w.abs().max(1.0),
                        "q8_wmma_128 out_bf16={out_is_bf16} relu2={relu2} ({bi},{r}): gpu={g} cpu={w}"
                    );
                }
            }
            dev.free(d_out).unwrap();
        }
        for buf in [d_w_bf16, d_codes, d_scales, d_x_bf16] {
            dev.free(buf).unwrap();
        }
    }

    // 2. End-to-end tiny NemoChonk with `NemoChonkLinearQuant::Q8`: speculative adaptive MTP +
    //    `verify_batch_argmax` + `snapshot`/`restore` must match its own plain Q8 greedy sequence
    //    token-for-token and stay close to the BF16 CPU oracle.
    {
        let dir = tiny_dir();
        let cfg = load_config(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
        let prompt: Vec<u32> =
            golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();

        let mut cpu = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
        let mut gpu_q8 = HipNemoChonk::from_ops(
            HipNemoChonkOps::load_with_quant(&dev, &module, cfg, &weights, 64, NemoChonkLinearQuant::Q8).unwrap(),
        );

        let cpu_logits = cpu.step_batch(&prompt).unwrap();
        let q8_logits = gpu_q8.step_batch(&prompt).unwrap();
        let max_logit_err = cpu_logits.iter().zip(&q8_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_logit_err < 0.15, "tiny Q8 prompt logits drifted too far from BF16 CPU: {max_logit_err}");

        // Plain greedy sequence on Q8
        let first =
            q8_logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        let snap = gpu_q8.snapshot().unwrap();
        let mut plain_seq = vec![first];
        let mut tok = first;
        for _ in 0..9 {
            tok = gpu_q8.ops_mut().step_argmax(tok).unwrap();
            plain_seq.push(tok);
        }

        // Restore snapshot and run speculative adaptive MTP + verify_batch_argmax on Q8
        gpu_q8.restore(&snap).unwrap();
        let mut spec_seq = vec![first];
        let mut anchor = first;
        while spec_seq.len() < plain_seq.len() {
            let rem = plain_seq.len() - spec_seq.len();
            let want = 5usize.min(rem.saturating_sub(1));
            if want == 0 {
                anchor = gpu_q8.ops_mut().step_argmax(anchor).unwrap();
                spec_seq.push(anchor);
                break;
            }
            let drafts = gpu_q8.ops_mut().draft_mtp_adaptive(anchor, want).unwrap();
            let mut vb = Vec::with_capacity(1 + drafts.len());
            vb.push(anchor);
            vb.extend_from_slice(&drafts);
            let res = gpu_q8.ops_mut().verify_batch_argmax(&vb).unwrap();
            let mut acc = 0usize;
            for (j, &d) in drafts.iter().enumerate() {
                if res[j] == d {
                    acc += 1;
                } else {
                    break;
                }
            }
            gpu_q8.ops_mut().commit_verified(acc).unwrap();
            spec_seq.extend_from_slice(&drafts[..acc]);
            anchor = res[acc];
            spec_seq.push(anchor);
        }
        assert_eq!(spec_seq, plain_seq, "Q8 speculative MTP decode must match Q8 plain decode token for token");
    }
}

#[test]
fn nemochonk_gpu_wmma_mqa_and_row_k_rotation_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use dluth_kernels::blockfloat::{matvec_q8, quantize_bf16_to_q8};
    use dluth_kernels::nemochonk::clamped_relu2_inplace;
    use std::ffi::c_void;

    let matvec_bf16 = |w_bytes: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]| {
        let chunks = w_bytes.as_chunks::<2>().0;
        for (r, o) in out.iter_mut().enumerate().take(rows) {
            let row = &chunks[r * cols..(r + 1) * cols];
            let mut acc = 0.0f32;
            for (c, &xv) in x.iter().enumerate().take(cols) {
                acc += bf16_to_f32(u16::from_le_bytes(row[c])) * xv;
            }
            *o = acc;
        }
    };

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let upload_f32 = |v: &[f32]| -> dluth_core::Buffer {
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for &x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u16 = |v: &[u16]| -> dluth_core::Buffer {
        let mut bytes = Vec::with_capacity(v.len() * 2);
        for &x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u32 = |v: &[u32]| -> dluth_core::Buffer {
        let mut bytes = Vec::with_capacity(v.len() * 4);
        for &x in v {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };

    // 1. WMMA Shared-KV FP8 FlashMQA (`nemochonk_dsa_mqa_shared_fp8_wmma`) vs FP32 scalar oracle
    //    (`nemochonk_dsa_mqa_shared_fp8`) on both causal (`selected == nullptr`) and sparse cases
    //    spanning multiple 32-key softmax tiles so `sh_alpha` rescaling is actively exercised.
    {
        let n_heads = 16usize;
        let hd = 256usize;
        let max_seq = 160usize;
        let q_dim = n_heads * hd;
        let k_write = module.kernel("nemochonk_dsa_cache_write_fp8_128").unwrap();
        let k_ref = module.kernel("nemochonk_dsa_mqa_shared_fp8").unwrap();
        let k_wmma = module.kernel("nemochonk_dsa_mqa_shared_fp8_wmma").unwrap();

        let k_src: Vec<f32> = (0..max_seq * hd).map(|i| ((i * 13 + 7) as f32 * 0.041).sin() * 0.8).collect();
        let v_src: Vec<f32> = (0..max_seq * hd).map(|i| ((i * 19 + 3) as f32 * 0.037).cos() * 0.9).collect();
        let d_k_src = upload_f32(&k_src);
        let d_v_src = upload_f32(&v_src);
        let d_kq = dev.alloc(max_seq * hd).unwrap();
        let d_ksc = dev.alloc(max_seq * (hd / 128) * 4).unwrap();
        let d_vq = dev.alloc(max_seq * hd).unwrap();
        let d_vsc = dev.alloc(max_seq * (hd / 128) * 4).unwrap();

        for (src, cq, csc) in [(&d_k_src, &d_kq, &d_ksc), (&d_v_src, &d_vq, &d_vsc)] {
            let mut s = src.handle;
            let mut q = cq.handle;
            let mut sc = csc.handle;
            let mut pp = 0u64;
            let mut po = 0u32;
            let mut nb = max_seq as u32;
            let mut dm = hd as u32;
            let mut fl = 0.0f32;
            let mut args = [
                &mut s as *mut u64 as *mut c_void,
                &mut q as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut pp as *mut u64 as *mut c_void,
                &mut po as *mut u32 as *mut c_void,
                &mut nb as *mut u32 as *mut c_void,
                &mut dm as *mut u32 as *mut c_void,
                &mut fl as *mut f32 as *mut c_void,
            ];
            // SAFETY: `k_src`/`v_src` hold `max_seq * 256` f32s; cache buffers match packed FP8 layout.
            unsafe { k_write.launch((nb * 2, 1, 1), (128, 1, 1), &mut args) }.unwrap();
        }

        for (label, start_pos, sub, topk, sparse) in
            [("causal", 16usize, 37usize, 128usize, false), ("sparse", 96usize, 16usize, 64usize, true)]
        {
            let q_vals: Vec<f32> = (0..sub * q_dim)
                .map(|i| ((i * 29 + 11) as f32 * 0.023).sin() * 1.4 + ((i * 7) as f32 * 0.011).cos() * 0.5)
                .collect();
            let d_q = upload_f32(&q_vals);
            let mut sel_vals = Vec::new();
            if sparse {
                for b in 0..sub {
                    let sl = start_pos + b + 1;
                    for j in 0..topk {
                        sel_vals.push(((j * 37 + b * 11) % sl) as u32);
                    }
                }
            }
            let d_sel = if sparse { Some(upload_u32(&sel_vals)) } else { None };
            let d_out_ref = dev.alloc(sub * q_dim * 4).unwrap();
            let d_out_wmma = dev.alloc(sub * q_dim * 4).unwrap();

            for (kern, block_x, out_buf) in [(&k_ref, 512u32, &d_out_ref), (&k_wmma, 128u32, &d_out_wmma)] {
                let mut qp = d_q.handle;
                let mut kq = d_kq.handle;
                let mut ksc = d_ksc.handle;
                let mut vq = d_vq.handle;
                let mut vsc = d_vsc.handle;
                let mut sel = d_sel.as_ref().map_or(0u64, |b| b.handle);
                let mut out = out_buf.handle;
                let mut sp = start_pos as u32;
                let mut sb = sub as u32;
                let mut tk = topk as u32;
                let mut args = [
                    &mut qp as *mut u64 as *mut c_void,
                    &mut kq as *mut u64 as *mut c_void,
                    &mut ksc as *mut u64 as *mut c_void,
                    &mut vq as *mut u64 as *mut c_void,
                    &mut vsc as *mut u64 as *mut c_void,
                    &mut sel as *mut u64 as *mut c_void,
                    &mut out as *mut u64 as *mut c_void,
                    &mut sp as *mut u32 as *mut c_void,
                    &mut sb as *mut u32 as *mut c_void,
                    &mut tk as *mut u32 as *mut c_void,
                ];
                // SAFETY: `n_heads == 16`, `head_dim == 256`, `sel` covers `sub * topk` when non-null.
                unsafe { kern.launch((sb, 1, 1), (block_x, 1, 1), &mut args) }.unwrap();
            }

            let got_ref = download_f32(&d_out_ref, sub * q_dim);
            let got_wmma = download_f32(&d_out_wmma, sub * q_dim);
            let max_diff = got_ref.iter().zip(&got_wmma).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "dsa_mqa_shared_fp8_wmma ({label}) max_diff={max_diff} >= 1e-3");

            dev.free(d_q).unwrap();
            if let Some(s) = d_sel {
                dev.free(s).unwrap();
            }
            dev.free(d_out_ref).unwrap();
            dev.free(d_out_wmma).unwrap();
        }
        for b in [d_k_src, d_v_src, d_kq, d_ksc, d_vq, d_vsc] {
            dev.free(b).unwrap();
        }
    }

    // 2. Zero-byte per-row circular K-rotation on `cols = 4096` for BF16 & Q8_0 (`DevLinear`)
    //    across decode (`matvec`, `matmul`, `matmul_b8`), rotated `f32_to_bf16_rot`, `wmma` (64x64),
    //    `wmma_128`, and chained `w1 (out_is_bf16 = 2) -> w2 (x_rot + w_rot)`.
    {
        let rows = 160usize;
        let cols = 4096usize;
        let num_blocks = cols / 32;
        let mut w_bf16_bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 37 + c * 13) as f32 * 0.017).sin() * 0.35)
                    + (((r * 11 - c * 5) as f32 * 0.029).cos() * 0.25);
                w_bf16_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        let (cpu_q8_codes, cpu_q8_scales) = quantize_bf16_to_q8(&w_bf16_bytes, rows, cols);

        let d_w_bf16 = dev.alloc(w_bf16_bytes.len()).unwrap();
        dev.upload(&d_w_bf16, &w_bf16_bytes).unwrap();
        let k_rot = module.kernel("nemochonk_rotate_rows_in_place").unwrap();
        let k_q8 = module.kernel("nemochonk_quantize_bf16_to_q8").unwrap();
        {
            let mut ptr = d_w_bf16.handle;
            let mut tr = rows as u32;
            let mut rpm = rows as u32;
            let mut rb = (cols * 2) as u32;
            let mut ub = 128u32;
            let mut args = [
                &mut ptr as *mut u64 as *mut c_void,
                &mut tr as *mut u32 as *mut c_void,
                &mut rpm as *mut u32 as *mut c_void,
                &mut rb as *mut u32 as *mut c_void,
                &mut ub as *mut u32 as *mut c_void,
            ];
            // SAFETY: `d_w_bf16` holds `rows * (cols * 2)` bytes with `row_bytes = 8192 <= 24576`.
            unsafe { k_rot.launch((tr, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let d_q8_codes = dev.alloc(rows * cols).unwrap();
        let d_q8_scales = dev.alloc(rows * num_blocks * 4).unwrap();
        {
            let mut s = d_w_bf16.handle;
            let mut c = d_q8_codes.handle;
            let mut sc = d_q8_scales.handle;
            let mut r_u = rows as u32;
            let mut c_u = cols as u32;
            let mut args = [
                &mut s as *mut u64 as *mut c_void,
                &mut c as *mut u64 as *mut c_void,
                &mut sc as *mut u64 as *mut c_void,
                &mut r_u as *mut u32 as *mut c_void,
                &mut c_u as *mut u32 as *mut c_void,
            ];
            // SAFETY: rotated `d_w_bf16` quantizes cleanly into rotated `d_q8_codes`/`d_q8_scales`.
            unsafe { k_q8.launch((r_u, (num_blocks as u32).div_ceil(8), 1), (256, 1, 1), &mut args) }.unwrap();
        }

        // 2a. Decode BF16 (`B=1, 3, 6`) and Q8 (`B=1, 6`) with `w_rot = 2`.
        let k_mv_bf16 = module.kernel("nemochonk_matvec_bf16").unwrap();
        let k_mm_bf16 = module.kernel("nemochonk_matmul_bf16").unwrap();
        let k_b8_bf16 = module.kernel("nemochonk_matmul_bf16_b8").unwrap();
        let k_mv_q8 = module.kernel("nemochonk_matvec_q8").unwrap();
        let k_b8_q8 = module.kernel("nemochonk_matmul_q8_b8").unwrap();
        for batch in [1usize, 3, 6] {
            let x: Vec<f32> = (0..batch * cols).map(|i| ((i * 17 + 9) as f32 * 0.019).cos() * 0.4).collect();
            let d_x = upload_f32(&x);
            let d_out = dev.alloc(batch * rows * 4).unwrap();
            let mut w_p = d_w_bf16.handle;
            let mut x_p = d_x.handle;
            let mut o_p = d_out.handle;
            let mut r_u = rows as u32;
            let mut c_u = cols as u32;
            let mut b_u = batch as u32;
            let mut ap = 2u32; // w_rot = 1, relu2 = 0
            let mut cl = 16.0f32;
            if batch == 1 {
                let mut args = [
                    &mut w_p as *mut u64 as *mut c_void,
                    &mut x_p as *mut u64 as *mut c_void,
                    &mut o_p as *mut u64 as *mut c_void,
                    &mut r_u as *mut u32 as *mut c_void,
                    &mut c_u as *mut u32 as *mut c_void,
                    &mut ap as *mut u32 as *mut c_void,
                    &mut cl as *mut f32 as *mut c_void,
                ];
                // SAFETY: rotated BF16 weight `[rows, cols]`, `[cols]` f32, `[rows]` f32.
                unsafe { k_mv_bf16.launch((r_u.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.unwrap();
            } else if batch == 3 {
                let mut args = [
                    &mut w_p as *mut u64 as *mut c_void,
                    &mut x_p as *mut u64 as *mut c_void,
                    &mut o_p as *mut u64 as *mut c_void,
                    &mut r_u as *mut u32 as *mut c_void,
                    &mut c_u as *mut u32 as *mut c_void,
                    &mut b_u as *mut u32 as *mut c_void,
                    &mut ap as *mut u32 as *mut c_void,
                    &mut cl as *mut f32 as *mut c_void,
                ];
                // SAFETY: rotated BF16 weight `[rows, cols]`, `[batch, cols]` f32, `[batch, rows]` f32.
                unsafe { k_mm_bf16.launch((r_u.div_ceil(4), b_u.div_ceil(4), 1), (128, 1, 1), &mut args) }.unwrap();
            } else {
                let mut args = [
                    &mut w_p as *mut u64 as *mut c_void,
                    &mut x_p as *mut u64 as *mut c_void,
                    &mut o_p as *mut u64 as *mut c_void,
                    &mut r_u as *mut u32 as *mut c_void,
                    &mut c_u as *mut u32 as *mut c_void,
                    &mut b_u as *mut u32 as *mut c_void,
                    &mut ap as *mut u32 as *mut c_void,
                    &mut cl as *mut f32 as *mut c_void,
                ];
                // SAFETY: rotated BF16 weight `[rows, cols]`, `[batch, cols]` f32, `[batch, rows]` f32.
                unsafe { k_b8_bf16.launch((r_u.div_ceil(4), b_u.div_ceil(8), 1), (128, 1, 1), &mut args) }.unwrap();
            }
            let got_bf16 = download_f32(&d_out, batch * rows);
            let mut ref_row = vec![0.0f32; rows];
            for bi in 0..batch {
                matvec_bf16(&w_bf16_bytes, rows, cols, &x[bi * cols..(bi + 1) * cols], &mut ref_row);
                for r in 0..rows {
                    let g = got_bf16[bi * rows + r];
                    let w = ref_row[r];
                    assert!(
                        (g - w).abs() <= 1e-3 * w.abs().max(1.0),
                        "rot BF16 decode batch={batch} ({bi},{r}): gpu={g} cpu={w}"
                    );
                }
            }

            if batch == 1 || batch == 6 {
                let mut qc_p = d_q8_codes.handle;
                let mut qs_p = d_q8_scales.handle;
                if batch == 1 {
                    let mut args = [
                        &mut qc_p as *mut u64 as *mut c_void,
                        &mut qs_p as *mut u64 as *mut c_void,
                        &mut x_p as *mut u64 as *mut c_void,
                        &mut o_p as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut c_u as *mut u32 as *mut c_void,
                        &mut ap as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                    ];
                    // SAFETY: rotated Q8 weight `[rows, cols]`, `[cols]` f32, `[rows]` f32.
                    unsafe { k_mv_q8.launch((r_u.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.unwrap();
                } else {
                    let mut args = [
                        &mut qc_p as *mut u64 as *mut c_void,
                        &mut qs_p as *mut u64 as *mut c_void,
                        &mut x_p as *mut u64 as *mut c_void,
                        &mut o_p as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut c_u as *mut u32 as *mut c_void,
                        &mut b_u as *mut u32 as *mut c_void,
                        &mut ap as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                    ];
                    // SAFETY: rotated Q8 weight `[rows, cols]`, `[batch, cols]` f32, `[batch, rows]` f32.
                    unsafe { k_b8_q8.launch((r_u.div_ceil(4), b_u.div_ceil(8), 1), (128, 1, 1), &mut args) }.unwrap();
                }
                let got_q8 = download_f32(&d_out, batch * rows);
                for bi in 0..batch {
                    matvec_q8(&cpu_q8_codes, &cpu_q8_scales, rows, cols, &x[bi * cols..(bi + 1) * cols], &mut ref_row);
                    for r in 0..rows {
                        let g = got_q8[bi * rows + r];
                        let w = ref_row[r];
                        assert!(
                            (g - w).abs() <= 2e-3 * w.abs().max(1.0),
                            "rot Q8 decode batch={batch} ({bi},{r}): gpu={g} cpu={w}"
                        );
                    }
                }
            }
            dev.free(d_x).unwrap();
            dev.free(d_out).unwrap();
        }

        // 2b. Prefill `f32_to_bf16_rot` -> `matmul_bf16_wmma`, `matmul_bf16_wmma_128`, and `matmul_q8_wmma_128`
        //     with both `w_rot` and `x_rot` (`apply = 6`), plus chained `out_is_bf16 = 2` -> `x_rot + w_rot`.
        let k_f2b_rot = module.kernel("nemochonk_f32_to_bf16_rot").unwrap();
        let k_wmma64 = module.kernel("nemochonk_matmul_bf16_wmma").unwrap();
        let k_wmma128 = module.kernel("nemochonk_matmul_bf16_wmma_128").unwrap();
        let k_q8_128 = module.kernel("nemochonk_matmul_q8_wmma_128").unwrap();
        let batch = 150usize;
        let x_f32: Vec<f32> = (0..batch * cols).map(|i| ((i * 23 + 3) as f32 * 0.013).sin() * 0.4).collect();
        let d_x_f32 = upload_f32(&x_f32);
        let d_x_bf16_rot = dev.alloc(batch * cols * 2).unwrap();
        {
            let mut s = d_x_f32.handle;
            let mut d = d_x_bf16_rot.handle;
            let mut b_u = batch as u32;
            let mut c_u = cols as u32;
            let mut args = [
                &mut s as *mut u64 as *mut c_void,
                &mut d as *mut u64 as *mut c_void,
                &mut b_u as *mut u32 as *mut c_void,
                &mut c_u as *mut u32 as *mut c_void,
            ];
            // SAFETY: `d_x_f32` and `d_x_bf16_rot` hold `batch * cols` elements.
            unsafe { k_f2b_rot.launch((c_u.div_ceil(256), b_u, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let d_out = dev.alloc(batch * rows * 4).unwrap();
        let mut ref_row = vec![0.0f32; rows];
        for (label, mode) in [("bf16_wmma64", 0u32), ("bf16_wmma128", 1u32), ("q8_wmma128", 2u32)] {
            let mut w_p = d_w_bf16.handle;
            let mut qc_p = d_q8_codes.handle;
            let mut qs_p = d_q8_scales.handle;
            let mut x_p = d_x_bf16_rot.handle;
            let mut o_p = d_out.handle;
            let mut r_u = rows as u32;
            let mut c_u = cols as u32;
            let mut b_u = batch as u32;
            let mut ap = 6u32; // w_rot (2) | x_rot (4)
            let mut cl = 16.0f32;
            let mut ob = 0u32;
            match mode {
                0 => {
                    let mut args = [
                        &mut w_p as *mut u64 as *mut c_void,
                        &mut x_p as *mut u64 as *mut c_void,
                        &mut o_p as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut c_u as *mut u32 as *mut c_void,
                        &mut b_u as *mut u32 as *mut c_void,
                        &mut ap as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                    ];
                    // SAFETY: rotated BF16 weight & rotated BF16 input `[batch, cols]`.
                    unsafe { k_wmma64.launch((b_u.div_ceil(128), r_u.div_ceil(64), 1), (256, 1, 1), &mut args) }
                        .unwrap();
                }
                1 => {
                    let mut args = [
                        &mut w_p as *mut u64 as *mut c_void,
                        &mut x_p as *mut u64 as *mut c_void,
                        &mut o_p as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut c_u as *mut u32 as *mut c_void,
                        &mut b_u as *mut u32 as *mut c_void,
                        &mut ap as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                        &mut ob as *mut u32 as *mut c_void,
                    ];
                    // SAFETY: rotated BF16 weight & rotated BF16 input `[batch, cols]`.
                    unsafe { k_wmma128.launch((b_u.div_ceil(128), r_u.div_ceil(128), 1), (256, 1, 1), &mut args) }
                        .unwrap();
                }
                _ => {
                    let mut args = [
                        &mut qc_p as *mut u64 as *mut c_void,
                        &mut qs_p as *mut u64 as *mut c_void,
                        &mut x_p as *mut u64 as *mut c_void,
                        &mut o_p as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut c_u as *mut u32 as *mut c_void,
                        &mut b_u as *mut u32 as *mut c_void,
                        &mut ap as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                        &mut ob as *mut u32 as *mut c_void,
                    ];
                    // SAFETY: rotated Q8 weight & rotated BF16 input `[batch, cols]`.
                    unsafe { k_q8_128.launch((b_u.div_ceil(128), r_u.div_ceil(128), 1), (256, 1, 1), &mut args) }
                        .unwrap();
                }
            }
            let got = download_f32(&d_out, batch * rows);
            for bi in [0usize, 1, 31, 32, 127, 149] {
                if mode == 2 {
                    matvec_q8(
                        &cpu_q8_codes,
                        &cpu_q8_scales,
                        rows,
                        cols,
                        &x_f32[bi * cols..(bi + 1) * cols],
                        &mut ref_row,
                    );
                } else {
                    matvec_bf16(&w_bf16_bytes, rows, cols, &x_f32[bi * cols..(bi + 1) * cols], &mut ref_row);
                }
                for r in 0..rows {
                    let g = got[bi * rows + r];
                    let w = ref_row[r];
                    assert!((g - w).abs() <= 0.05 * w.abs().max(1.0), "rot {label} ({bi},{r}): gpu={g} cpu={w}");
                }
            }
        }

        // 2c. Chained `w1 (out_is_bf16 = 2, relu2 = 1) -> w2 (x_rot | w_rot)` on BF16 and Q8 `wmma_128`.
        let in_dim = 128usize;
        let mut w1_bytes = Vec::with_capacity(cols * in_dim * 2);
        for r in 0..cols {
            for c in 0..in_dim {
                let v = (((r * 19 + c * 7) as f32 * 0.021).sin() * 0.3) + 0.05;
                w1_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        let d_w1_bf16 = dev.alloc(w1_bytes.len()).unwrap();
        dev.upload(&d_w1_bf16, &w1_bytes).unwrap();
        let x1_bf16: Vec<u16> =
            (0..batch * in_dim).map(|i| f32_to_bf16(((i * 13 + 5) as f32 * 0.031).cos() * 0.6)).collect();
        let x1_f32: Vec<f32> = x1_bf16.iter().map(|&u| bf16_to_f32(u)).collect();
        let d_x1 = upload_u16(&x1_bf16);
        let d_mid_rot = dev.alloc(batch * cols * 2).unwrap();
        {
            let mut w_p = d_w1_bf16.handle;
            let mut x_p = d_x1.handle;
            let mut m_p = d_mid_rot.handle;
            let mut r_u = cols as u32;
            let mut c_u = in_dim as u32;
            let mut b_u = batch as u32;
            let mut ap = 1u32; // relu2 = 1
            let mut cl = 16.0f32;
            let mut ob = 2u32; // BF16 rotated right by `(m & 31) * 64`
            let mut args = [
                &mut w_p as *mut u64 as *mut c_void,
                &mut x_p as *mut u64 as *mut c_void,
                &mut m_p as *mut u64 as *mut c_void,
                &mut r_u as *mut u32 as *mut c_void,
                &mut c_u as *mut u32 as *mut c_void,
                &mut b_u as *mut u32 as *mut c_void,
                &mut ap as *mut u32 as *mut c_void,
                &mut cl as *mut f32 as *mut c_void,
                &mut ob as *mut u32 as *mut c_void,
            ];
            // SAFETY: `w1[cols, in_dim]`, `x1[batch, in_dim]`, `mid[batch, cols]` BF16 rotated.
            unsafe { k_wmma128.launch((b_u.div_ceil(128), r_u.div_ceil(128), 1), (256, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut w_p = d_w_bf16.handle;
            let mut m_p = d_mid_rot.handle;
            let mut o_p = d_out.handle;
            let mut r_u = rows as u32;
            let mut c_u = cols as u32;
            let mut b_u = batch as u32;
            let mut ap = 6u32; // w_rot | x_rot
            let mut cl = 16.0f32;
            let mut ob = 0u32;
            let mut args = [
                &mut w_p as *mut u64 as *mut c_void,
                &mut m_p as *mut u64 as *mut c_void,
                &mut o_p as *mut u64 as *mut c_void,
                &mut r_u as *mut u32 as *mut c_void,
                &mut c_u as *mut u32 as *mut c_void,
                &mut b_u as *mut u32 as *mut c_void,
                &mut ap as *mut u32 as *mut c_void,
                &mut cl as *mut f32 as *mut c_void,
                &mut ob as *mut u32 as *mut c_void,
            ];
            // SAFETY: rotated `w2[rows, cols]` and rotated `mid[batch, cols]`.
            unsafe { k_wmma128.launch((b_u.div_ceil(128), r_u.div_ceil(128), 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let got_chain = download_f32(&d_out, batch * rows);
        let mut mid_ref = vec![0.0f32; cols];
        for bi in [0usize, 1, 31, 63, 128, 149] {
            matvec_bf16(&w1_bytes, cols, in_dim, &x1_f32[bi * in_dim..(bi + 1) * in_dim], &mut mid_ref);
            clamped_relu2_inplace(&mut mid_ref, 16.0);
            matvec_bf16(&w_bf16_bytes, rows, cols, &mid_ref, &mut ref_row);
            for r in 0..rows {
                let g = got_chain[bi * rows + r];
                let w = ref_row[r];
                assert!((g - w).abs() <= 0.08 * w.abs().max(1.0), "chained rot FFN ({bi},{r}): gpu={g} cpu={w}");
            }
        }
        for b in [d_w_bf16, d_q8_codes, d_q8_scales, d_x_f32, d_x_bf16_rot, d_out, d_w1_bf16, d_x1, d_mid_rot] {
            dev.free(b).unwrap();
        }
    }

    // 3. Zero-byte per-row circular K-rotation on MXFP4 MoE (`w2` with `cols = 4096`) across
    //    `moe_mxfp4_matvec`, `moe_mxfp4_matvec_batch`, `moe_mxfp4_grouped`, `m32`, `m64`, and
    //    chained `w1 (out_is_bf16 = 2) -> w2 (x_is_per_slot = 7)` on `m128`.
    {
        let num_experts = 4usize;
        let top_k = 2usize;
        let latent = 128usize;
        let hidden = 4096usize;
        let k_rot = module.kernel("nemochonk_rotate_rows_in_place").unwrap();
        let k_grp_slots = module.kernel("nemochonk_moe_group_slots").unwrap();
        let k_mv = module.kernel("nemochonk_moe_mxfp4_matvec").unwrap();
        let k_mv_b = module.kernel("nemochonk_moe_mxfp4_matvec_batch").unwrap();
        let k_grp = module.kernel("nemochonk_moe_mxfp4_grouped").unwrap();
        let k_m32 = module.kernel("nemochonk_moe_mxfp4_grouped_wmma").unwrap();
        let k_m64 = module.kernel("nemochonk_moe_mxfp4_grouped_wmma_m64").unwrap();
        let k_m128 = module.kernel("nemochonk_moe_mxfp4_grouped_wmma_m128").unwrap();

        let w1_codes: Vec<u8> = (0..num_experts * hidden * (latent / 2))
            .map(|i| (((i * 29 + 7) & 0xF) | (((i * 13 + 3) & 0xF) << 4)) as u8)
            .collect();
        let w1_scales: Vec<u8> = (0..num_experts * hidden * (latent / 32)).map(|i| 122u8 + (i % 5) as u8).collect();
        let w2_codes: Vec<u8> = (0..num_experts * latent * (hidden / 2))
            .map(|i| (((i * 31 + 11) & 0xF) | (((i * 17 + 5) & 0xF) << 4)) as u8)
            .collect();
        let w2_scales: Vec<u8> = (0..num_experts * latent * (hidden / 32)).map(|i| 121u8 + (i % 4) as u8).collect();

        let d_w1c = dev.alloc(w1_codes.len()).unwrap();
        dev.upload(&d_w1c, &w1_codes).unwrap();
        let d_w1s = dev.alloc(w1_scales.len()).unwrap();
        dev.upload(&d_w1s, &w1_scales).unwrap();
        let d_w2c_ref = dev.alloc(w2_codes.len()).unwrap();
        dev.upload(&d_w2c_ref, &w2_codes).unwrap();
        let d_w2s_ref = dev.alloc(w2_scales.len()).unwrap();
        dev.upload(&d_w2s_ref, &w2_scales).unwrap();
        let d_w2c_rot = dev.alloc(w2_codes.len()).unwrap();
        dev.upload(&d_w2c_rot, &w2_codes).unwrap();
        let d_w2s_rot = dev.alloc(w2_scales.len()).unwrap();
        dev.upload(&d_w2s_rot, &w2_scales).unwrap();

        for (buf, rb, ub) in [(&d_w2c_rot, hidden / 2, 32usize), (&d_w2s_rot, hidden / 32, 2usize)] {
            let mut ptr = buf.handle;
            let mut tr = (num_experts * latent) as u32;
            let mut rpm = latent as u32;
            let mut rb_u = rb as u32;
            let mut ub_u = ub as u32;
            let mut args = [
                &mut ptr as *mut u64 as *mut c_void,
                &mut tr as *mut u32 as *mut c_void,
                &mut rpm as *mut u32 as *mut c_void,
                &mut rb_u as *mut u32 as *mut c_void,
                &mut ub_u as *mut u32 as *mut c_void,
            ];
            // SAFETY: `d_w2c_rot`/`d_w2s_rot` hold `num_experts * latent` rows of `rb` bytes.
            unsafe { k_rot.launch((tr, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        // 3a. Decode `matvec` (`B=1`), `matvec_batch` (`B=3`), and `grouped` (`B=6`) with rotated `w2` (`per_slot = 5`).
        for batch in [1usize, 3, 6] {
            let total_slots = batch * top_k;
            let topk_ids: Vec<u32> = (0..total_slots).map(|s| ((s * 3 + 1) % num_experts) as u32).collect();
            let x_f32: Vec<f32> =
                (0..total_slots * hidden).map(|i| ((i * 19 + 3) as f32 * 0.017).sin() * 0.3).collect();
            let d_ids = upload_u32(&topk_ids);
            let d_x = upload_f32(&x_f32);
            let d_out_ref = dev.alloc(total_slots * latent * 4).unwrap();
            let d_out_rot = dev.alloc(total_slots * latent * 4).unwrap();
            let d_off = dev.alloc((num_experts + 1) * 4).unwrap();
            let d_ss = dev.alloc(total_slots * 4).unwrap();
            let d_act = dev.alloc(num_experts * 4).unwrap();
            let d_nact = dev.alloc(4).unwrap();
            let d_teid = dev.alloc(total_slots * 4).unwrap();
            let d_tstart = dev.alloc(total_slots * 4).unwrap();
            let d_tcnt = dev.alloc(total_slots * 4).unwrap();
            let d_nt = dev.alloc(4).unwrap();

            if batch == 6 {
                let mut ids = d_ids.handle;
                let mut off = d_off.handle;
                let mut ss = d_ss.handle;
                let mut act = d_act.handle;
                let mut nact = d_nact.handle;
                let mut teid = d_teid.handle;
                let mut tstart = d_tstart.handle;
                let mut tcnt = d_tcnt.handle;
                let mut nt = d_nt.handle;
                let mut ts = total_slots as u32;
                let mut ne = num_experts as u32;
                let mut tm = 0u32;
                let mut args = [
                    &mut ids as *mut u64 as *mut c_void,
                    &mut off as *mut u64 as *mut c_void,
                    &mut ss as *mut u64 as *mut c_void,
                    &mut act as *mut u64 as *mut c_void,
                    &mut nact as *mut u64 as *mut c_void,
                    &mut teid as *mut u64 as *mut c_void,
                    &mut tstart as *mut u64 as *mut c_void,
                    &mut tcnt as *mut u64 as *mut c_void,
                    &mut nt as *mut u64 as *mut c_void,
                    &mut ts as *mut u32 as *mut c_void,
                    &mut ne as *mut u32 as *mut c_void,
                    &mut tm as *mut u32 as *mut c_void,
                ];
                // SAFETY: grouping scratch sized for `num_experts = 4` and `total_slots = 12`.
                unsafe { k_grp_slots.launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
            }

            for (wc, ws, per_slot, out_buf) in
                [(&d_w2c_ref, &d_w2s_ref, 1u32, &d_out_ref), (&d_w2c_rot, &d_w2s_rot, 5u32, &d_out_rot)]
            {
                let mut c_p = wc.handle;
                let mut s_p = ws.handle;
                let mut ids_p = d_ids.handle;
                let mut x_p = d_x.handle;
                let mut o_p = out_buf.handle;
                let mut r_u = latent as u32;
                let mut col_u = hidden as u32;
                let mut tk_u = top_k as u32;
                let mut ps_u = per_slot;
                let mut relu_u = 0u32;
                let mut cl = 16.0f32;
                if batch == 1 {
                    let mut args = [
                        &mut c_p as *mut u64 as *mut c_void,
                        &mut s_p as *mut u64 as *mut c_void,
                        &mut ids_p as *mut u64 as *mut c_void,
                        &mut x_p as *mut u64 as *mut c_void,
                        &mut o_p as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut col_u as *mut u32 as *mut c_void,
                        &mut ps_u as *mut u32 as *mut c_void,
                        &mut relu_u as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                    ];
                    // SAFETY: `w2` and `exp_mid`/`exp_out` cover `top_k` slots.
                    unsafe { k_mv.launch((r_u.div_ceil(4), tk_u, 1), (128, 1, 1), &mut args) }.unwrap();
                } else if batch == 3 {
                    let mut args = [
                        &mut c_p as *mut u64 as *mut c_void,
                        &mut s_p as *mut u64 as *mut c_void,
                        &mut ids_p as *mut u64 as *mut c_void,
                        &mut x_p as *mut u64 as *mut c_void,
                        &mut o_p as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut col_u as *mut u32 as *mut c_void,
                        &mut tk_u as *mut u32 as *mut c_void,
                        &mut ps_u as *mut u32 as *mut c_void,
                        &mut relu_u as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                    ];
                    // SAFETY: `w2` and `exp_mid`/`exp_out` cover `batch * top_k` slots.
                    unsafe { k_mv_b.launch((r_u.div_ceil(4), tk_u, batch as u32), (128, 1, 1), &mut args) }.unwrap();
                } else {
                    let mut act = d_act.handle;
                    let mut nact = d_nact.handle;
                    let mut off = d_off.handle;
                    let mut ss = d_ss.handle;
                    let mut args = [
                        &mut c_p as *mut u64 as *mut c_void,
                        &mut s_p as *mut u64 as *mut c_void,
                        &mut act as *mut u64 as *mut c_void,
                        &mut nact as *mut u64 as *mut c_void,
                        &mut off as *mut u64 as *mut c_void,
                        &mut ss as *mut u64 as *mut c_void,
                        &mut x_p as *mut u64 as *mut c_void,
                        &mut o_p as *mut u64 as *mut c_void,
                        &mut r_u as *mut u32 as *mut c_void,
                        &mut col_u as *mut u32 as *mut c_void,
                        &mut tk_u as *mut u32 as *mut c_void,
                        &mut ps_u as *mut u32 as *mut c_void,
                        &mut relu_u as *mut u32 as *mut c_void,
                        &mut cl as *mut f32 as *mut c_void,
                    ];
                    // SAFETY: grouped slots cover all `batch * top_k` slots.
                    unsafe { k_grp.launch((r_u.div_ceil(4), num_experts as u32, 1), (128, 1, 1), &mut args) }.unwrap();
                }
            }
            let got_ref = download_f32(&d_out_ref, total_slots * latent);
            let got_rot = download_f32(&d_out_rot, total_slots * latent);
            let max_diff = got_ref.iter().zip(&got_rot).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "rot MoE w2 decode batch={batch} max_diff={max_diff} >= 1e-4");

            for b in [d_ids, d_x, d_out_ref, d_out_rot, d_off, d_ss, d_act, d_nact, d_teid, d_tstart, d_tcnt, d_nt] {
                dev.free(b).unwrap();
            }
        }

        // 3b. Prefill WMMA `m32`, `m64` (`w_rot = 4`, unrotated `exp_mid`), and `m128` chained
        //     `w1 (out_is_bf16 = 2) -> w2 (per_slot = 7)` matching unrotated `m128` reference.
        let batch = 96usize;
        let total_slots = batch * top_k;
        let topk_ids: Vec<u32> = (0..total_slots).map(|s| ((s * 3 + 1) % num_experts) as u32).collect();
        let x_lat: Vec<u16> =
            (0..batch * latent).map(|i| f32_to_bf16(((i * 17 + 7) as f32 * 0.023).sin() * 0.5)).collect();
        let d_ids = upload_u32(&topk_ids);
        let d_xlat = upload_u16(&x_lat);
        let d_mid_ref = dev.alloc(total_slots * hidden * 2).unwrap();
        let d_mid_rot = dev.alloc(total_slots * hidden * 2).unwrap();
        let d_out_ref = dev.alloc(total_slots * latent * 4).unwrap();
        let d_out_rot = dev.alloc(total_slots * latent * 4).unwrap();
        let d_off = dev.alloc((num_experts + 1) * 4).unwrap();
        let d_ss = dev.alloc(total_slots * 4).unwrap();
        let d_act = dev.alloc(num_experts * 4).unwrap();
        let d_nact = dev.alloc(4).unwrap();
        let max_tiles = num_experts + total_slots / 32 + 1;
        let d_teid = dev.alloc(max_tiles * 4).unwrap();
        let d_tstart = dev.alloc(max_tiles * 4).unwrap();
        let d_tcnt = dev.alloc(max_tiles * 4).unwrap();
        let d_nt = dev.alloc(4).unwrap();

        for (label, tile_m, kern, use_rot_mid) in
            [("m32", 32u32, &k_m32, false), ("m64", 64u32, &k_m64, false), ("m128_chain", 128u32, &k_m128, true)]
        {
            let mut ids = d_ids.handle;
            let mut off = d_off.handle;
            let mut ss = d_ss.handle;
            let mut act = d_act.handle;
            let mut nact = d_nact.handle;
            let mut teid = d_teid.handle;
            let mut tstart = d_tstart.handle;
            let mut tcnt = d_tcnt.handle;
            let mut nt = d_nt.handle;
            let mut ts = total_slots as u32;
            let mut ne = num_experts as u32;
            let mut tm = tile_m;
            let mut g_args = [
                &mut ids as *mut u64 as *mut c_void,
                &mut off as *mut u64 as *mut c_void,
                &mut ss as *mut u64 as *mut c_void,
                &mut act as *mut u64 as *mut c_void,
                &mut nact as *mut u64 as *mut c_void,
                &mut teid as *mut u64 as *mut c_void,
                &mut tstart as *mut u64 as *mut c_void,
                &mut tcnt as *mut u64 as *mut c_void,
                &mut nt as *mut u64 as *mut c_void,
                &mut ts as *mut u32 as *mut c_void,
                &mut ne as *mut u32 as *mut c_void,
                &mut tm as *mut u32 as *mut c_void,
            ];
            // SAFETY: tile buffers hold `max_tiles`.
            unsafe { k_grp_slots.launch((1, 1, 1), (256, 1, 1), &mut g_args) }.unwrap();

            let launch_w = |wc: &dluth_core::Buffer,
                            ws: &dluth_core::Buffer,
                            x_b: &dluth_core::Buffer,
                            o_b: &dluth_core::Buffer,
                            r: usize,
                            c: usize,
                            ps: u32,
                            relu: u32,
                            ob: u32| {
                let mut c_p = wc.handle;
                let mut s_p = ws.handle;
                let mut te = d_teid.handle;
                let mut ts_p = d_tstart.handle;
                let mut tc_p = d_tcnt.handle;
                let mut nt_p = d_nt.handle;
                let mut ss_p = d_ss.handle;
                let mut x_p = x_b.handle;
                let mut o_p = o_b.handle;
                let mut r_u = r as u32;
                let mut c_u = c as u32;
                let mut tk_u = top_k as u32;
                let mut ps_u = ps;
                let mut relu_u = relu;
                let mut cl = 16.0f32;
                let mut ob_u = ob;
                let mut args = [
                    &mut c_p as *mut u64 as *mut c_void,
                    &mut s_p as *mut u64 as *mut c_void,
                    &mut te as *mut u64 as *mut c_void,
                    &mut ts_p as *mut u64 as *mut c_void,
                    &mut tc_p as *mut u64 as *mut c_void,
                    &mut nt_p as *mut u64 as *mut c_void,
                    &mut ss_p as *mut u64 as *mut c_void,
                    &mut x_p as *mut u64 as *mut c_void,
                    &mut o_p as *mut u64 as *mut c_void,
                    &mut r_u as *mut u32 as *mut c_void,
                    &mut c_u as *mut u32 as *mut c_void,
                    &mut tk_u as *mut u32 as *mut c_void,
                    &mut ps_u as *mut u32 as *mut c_void,
                    &mut relu_u as *mut u32 as *mut c_void,
                    &mut cl as *mut f32 as *mut c_void,
                    &mut ob_u as *mut u32 as *mut c_void,
                ];
                // SAFETY: `r` and `c` are multiples of 64; tile worklist has `<= max_tiles`.
                unsafe { kern.launch((r_u.div_ceil(128), max_tiles as u32, 1), (256, 1, 1), &mut args) }.unwrap();
            };

            // Reference unrotated w1 -> w2
            launch_w(&d_w1c, &d_w1s, &d_xlat, &d_mid_ref, hidden, latent, 0, 1, 1);
            launch_w(&d_w2c_ref, &d_w2s_ref, &d_mid_ref, &d_out_ref, latent, hidden, 1, 0, 0);

            // Rotated path
            if use_rot_mid {
                launch_w(&d_w1c, &d_w1s, &d_xlat, &d_mid_rot, hidden, latent, 0, 1, 2);
                launch_w(&d_w2c_rot, &d_w2s_rot, &d_mid_rot, &d_out_rot, latent, hidden, 7, 0, 0);
            } else {
                launch_w(&d_w2c_rot, &d_w2s_rot, &d_mid_ref, &d_out_rot, latent, hidden, 5, 0, 0);
            }

            let got_ref = download_f32(&d_out_ref, total_slots * latent);
            let got_rot = download_f32(&d_out_rot, total_slots * latent);
            let max_diff = got_ref.iter().zip(&got_rot).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-3, "rot MoE WMMA ({label}) max_diff={max_diff} >= 1e-3");
        }

        for b in [
            d_w1c, d_w1s, d_w2c_ref, d_w2s_ref, d_w2c_rot, d_w2s_rot, d_ids, d_xlat, d_mid_ref, d_mid_rot, d_out_ref,
            d_out_rot, d_off, d_ss, d_act, d_nact, d_teid, d_tstart, d_tcnt, d_nt,
        ] {
            dev.free(b).unwrap();
        }
    }
}

#[test]
fn nemochonk_gpu_gdp_wy_split_and_moe_n256_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use dluth_kernels::blockfloat::matvec_mxfp4;
    use dluth_kernels::nemochonk::{clamped_relu2_inplace, gdp_step, rmsnorm_gated_after, GdpDims, GdpState};
    use std::ffi::c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let ptr_arg = |p: &mut u64| -> *mut c_void { (p as *mut u64).cast() };
    let u32_arg = |v: &mut u32| -> *mut c_void { (v as *mut u32).cast() };
    let f32_arg = |v: &mut f32| -> *mut c_void { (v as *mut f32).cast() };

    let upload_f32 = |data: &[f32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u32 = |data: &[u32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u16 = |data: &[u16]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 2).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };
    let download_u16 = |buf: &dluth_core::Buffer, n: usize| -> Vec<u16> {
        let mut bytes = vec![0u8; n * 2];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
    };

    let mut seed: u64 = 0x7E10_C160_1151_A55Au64;
    let mut next_f32 = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // 1. Fused parallel Phase-1 + slim Phase-2 Chunked WY GDP (`nemochonk_gdp_prep_wy_p1_c16` +
    //    `nemochonk_gdp_wy_p2_c16`) vs CPU `gdp_step` + `rmsnorm_gated_after` across `batch = 53`
    //    (3 full 16-token chunks + 5-token partial tail), non-zero initial conv histories and
    //    recurrent state `S`, checking both FP32 and BF16 fused outputs, final `S`, and conv histories.
    {
        let heads_v = 4usize;
        let batch = 53usize;
        let num_chunks = batch.div_ceil(16);
        let gdims = GdpDims { heads_qk: heads_v, heads_v, qk_dim: 128, v_dim: 64, num_householder: 3, conv_kernel: 4 };
        let q_dim = gdims.q_dim();
        let k_dim = gdims.k_dim();
        let v_dim = gdims.v_dim_total();
        let o_dim = gdims.o_dim();
        let dec_dim = heads_v;
        let bet_dim = gdims.beta_dim();
        let fused_stride = q_dim + k_dim + v_dim + o_dim + dec_dim + bet_dim;
        let gate_off = q_dim + k_dim + v_dim;
        let eps = 1e-5f32;

        let fused_in: Vec<f32> = (0..batch * fused_stride).map(|_| next_f32(0.4)).collect();
        let q_conv_w: Vec<f32> = (0..q_dim * 4).map(|_| next_f32(0.3)).collect();
        let k_conv_w: Vec<f32> = (0..k_dim * 4).map(|_| next_f32(0.3)).collect();
        let v_conv_w: Vec<f32> = (0..v_dim * 4).map(|_| next_f32(0.3)).collect();
        let a_log: Vec<f32> = (0..heads_v).map(|_| -2.0 + next_f32(0.5)).collect();
        let dt_bias: Vec<f32> = (0..heads_v).map(|_| -1.0 + next_f32(0.5)).collect();
        let o_norm_w: Vec<f32> = (0..o_dim).map(|_| 1.0 + next_f32(0.25)).collect();

        let init_q_hist: Vec<f32> = (0..q_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_k_hist: Vec<f32> = (0..k_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_v_hist: Vec<f32> = (0..v_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_rec: Vec<f32> = (0..heads_v * 64 * 128).map(|_| next_f32(0.1)).collect();

        let mut cpu_state = GdpState::zeros(gdims);
        cpu_state.q_conv.copy_from_slice(&init_q_hist);
        cpu_state.k_conv.copy_from_slice(&init_k_hist);
        cpu_state.v_conv.copy_from_slice(&init_v_hist);
        cpu_state.recurrent.copy_from_slice(&init_rec);

        let mut cpu_out = vec![0.0f32; batch * o_dim];
        let mut step_raw = vec![0.0f32; o_dim];
        for t in 0..batch {
            let row = &fused_in[t * fused_stride..(t + 1) * fused_stride];
            let q_raw = &row[0..q_dim];
            let k_raw = &row[q_dim..q_dim + k_dim];
            let v_raw = &row[q_dim + k_dim..gate_off];
            let gate_raw = &row[gate_off..gate_off + o_dim];
            let dec_raw = &row[gate_off + o_dim..gate_off + o_dim + dec_dim];
            let bet_raw = &row[gate_off + o_dim + dec_dim..fused_stride];
            gdp_step(
                &mut cpu_state,
                q_raw,
                k_raw,
                v_raw,
                dec_raw,
                bet_raw,
                &q_conv_w,
                &k_conv_w,
                &v_conv_w,
                &a_log,
                &dt_bias,
                gdims,
                &mut step_raw,
            );
            rmsnorm_gated_after(
                &step_raw,
                gate_raw,
                &o_norm_w,
                heads_v,
                64,
                eps,
                &mut cpu_out[t * o_dim..(t + 1) * o_dim],
            );
        }

        let k_p1 = module.kernel("nemochonk_gdp_prep_wy_p1_c16").unwrap();
        let k_p2 = module.kernel("nemochonk_gdp_wy_p2_c16").unwrap();

        let d_fused = upload_f32(&fused_in);
        let d_qcw = upload_f32(&q_conv_w);
        let d_kcw = upload_f32(&k_conv_w);
        let d_vcw = upload_f32(&v_conv_w);
        let d_alog = upload_f32(&a_log);
        let d_dtb = upload_f32(&dt_bias);
        let d_onw = upload_f32(&o_norm_w);
        let d_qhi = upload_f32(&init_q_hist);
        let d_khi = upload_f32(&init_k_hist);
        let d_vhi = upload_f32(&init_v_hist);
        let d_qho = dev.alloc(init_q_hist.len() * 4).unwrap();
        let d_kho = dev.alloc(init_k_hist.len() * 4).unwrap();
        let d_vho = dev.alloc(init_v_hist.len() * 4).unwrap();
        let d_qhm = dev.alloc(batch * q_dim * 2).unwrap();
        let d_kdhm = dev.alloc(batch * k_dim * 2).unwrap();
        let d_u0hm = dev.alloc(batch * v_dim * 2).unwrap();
        let d_expg = dev.alloc(batch * heads_v * 4).unwrap();
        let d_w = dev.alloc(heads_v * batch * 384 * 2).unwrap();
        let d_at = dev.alloc(heads_v * num_chunks * 16 * 48 * 2).unwrap();
        let d_out = dev.alloc(batch * o_dim * 4).unwrap();

        {
            let mut fused = d_fused.handle;
            let mut qhi = d_qhi.handle;
            let mut khi = d_khi.handle;
            let mut vhi = d_vhi.handle;
            let mut qcw = d_qcw.handle;
            let mut kcw = d_kcw.handle;
            let mut vcw = d_vcw.handle;
            let mut alog = d_alog.handle;
            let mut dtb = d_dtb.handle;
            let mut qho = d_qho.handle;
            let mut kho = d_kho.handle;
            let mut vho = d_vho.handle;
            let mut qhm = d_qhm.handle;
            let mut kdhm = d_kdhm.handle;
            let mut u0hm = d_u0hm.handle;
            let mut expg = d_expg.handle;
            let mut w_p = d_w.handle;
            let mut at_p = d_at.handle;
            let mut hv = heads_v as u32;
            let mut nb = batch as u32;
            let mut fs = fused_stride as u32;
            let mut args = [
                ptr_arg(&mut fused),
                ptr_arg(&mut qhi),
                ptr_arg(&mut khi),
                ptr_arg(&mut vhi),
                ptr_arg(&mut qcw),
                ptr_arg(&mut kcw),
                ptr_arg(&mut vcw),
                ptr_arg(&mut alog),
                ptr_arg(&mut dtb),
                ptr_arg(&mut qho),
                ptr_arg(&mut kho),
                ptr_arg(&mut vho),
                ptr_arg(&mut qhm),
                ptr_arg(&mut kdhm),
                ptr_arg(&mut u0hm),
                ptr_arg(&mut expg),
                ptr_arg(&mut w_p),
                ptr_arg(&mut at_p),
                u32_arg(&mut hv),
                u32_arg(&mut nb),
                u32_arg(&mut fs),
            ];
            // SAFETY: all buffers match `heads_v = 4`, `batch = 53`, `fused_stride`.
            unsafe { k_p1.launch((hv, num_chunks as u32, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        for (label, got_h, want_h) in [
            ("q_conv_hist", download_f32(&d_qho, init_q_hist.len()), &cpu_state.q_conv),
            ("k_conv_hist", download_f32(&d_kho, init_k_hist.len()), &cpu_state.k_conv),
            ("v_conv_hist", download_f32(&d_vho, init_v_hist.len()), &cpu_state.v_conv),
        ] {
            let max_d = got_h.iter().zip(want_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 1e-6, "gdp_prep_wy_p1_c16 {label} max_diff={max_d}");
        }

        for out_is_bf16 in [0u32, 1u32] {
            let d_rec = upload_f32(&init_rec);
            let mut rec = d_rec.handle;
            let mut qhm = d_qhm.handle;
            let mut kdhm = d_kdhm.handle;
            let mut u0hm = d_u0hm.handle;
            let mut w_p = d_w.handle;
            let mut at_p = d_at.handle;
            let mut fused = d_fused.handle;
            let mut expg = d_expg.handle;
            let mut onw = d_onw.handle;
            let mut out_p = d_out.handle;
            let mut hv = heads_v as u32;
            let mut nb = batch as u32;
            let mut fs = fused_stride as u32;
            let mut go = gate_off as u32;
            let mut e = eps;
            let mut ob = out_is_bf16;
            let mut args = [
                ptr_arg(&mut rec),
                ptr_arg(&mut qhm),
                ptr_arg(&mut kdhm),
                ptr_arg(&mut u0hm),
                ptr_arg(&mut w_p),
                ptr_arg(&mut at_p),
                ptr_arg(&mut fused),
                ptr_arg(&mut expg),
                ptr_arg(&mut onw),
                ptr_arg(&mut out_p),
                u32_arg(&mut hv),
                u32_arg(&mut nb),
                u32_arg(&mut fs),
                u32_arg(&mut go),
                f32_arg(&mut e),
                u32_arg(&mut ob),
            ];
            // SAFETY: all Phase-2 inputs come from `gdp_prep_wy_p1_c16` with matching `heads_v = 4`, `batch = 53`.
            unsafe { k_p2.launch((hv, 1, 1), (256, 1, 1), &mut args) }.unwrap();

            let got_rec = download_f32(&d_rec, init_rec.len());
            let rec_diff = got_rec.iter().zip(&cpu_state.recurrent).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(rec_diff < 2e-2, "gdp_wy_p2_c16 (bf16={out_is_bf16}) recurrent max_diff={rec_diff}");

            let got_out: Vec<f32> = if out_is_bf16 == 1 {
                download_u16(&d_out, batch * o_dim).into_iter().map(bf16_to_f32).collect()
            } else {
                download_f32(&d_out, batch * o_dim)
            };
            let out_diff = got_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let tol = if out_is_bf16 == 1 { 4e-2 } else { 3e-2 };
            assert!(out_diff < tol, "gdp_wy_p2_c16 (bf16={out_is_bf16}) out max_diff={out_diff} >= {tol}");
            dev.free(d_rec).unwrap();
        }

        for b in [
            d_fused, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw, d_qhi, d_khi, d_vhi, d_qho, d_kho, d_vho, d_qhm,
            d_kdhm, d_u0hm, d_expg, d_w, d_at, d_out,
        ] {
            dev.free(b).unwrap();
        }
    }

    // 2. 512-thread `BM=128, BN=256, BK=64` MXFP4 MoE WMMA (`nemochonk_moe_mxfp4_grouped_wmma_m128_n256`)
    //    on rotated `w1 (out_is_bf16 = 2, relu2 = 1) -> w2 (x_is_per_slot = 7)` AND non-multiple-of-256
    //    `rows = 300`, matching `nemochonk_moe_mxfp4_grouped_wmma_m128` + CPU reference.
    {
        let num_experts = 4usize;
        let top_k = 2usize;
        let latent = 300usize; // non-multiple of 256 to exercise partial N-tile tail on w2
        let latent_k = 128usize; // cols for w1 must be multiple of 64
        let hidden = 4096usize;
        let batch = 96usize;
        let total_slots = batch * top_k;
        let max_tiles = num_experts + total_slots / 32 + 1;

        let k_rot = module.kernel("nemochonk_rotate_rows_in_place").unwrap();
        let k_grp_slots = module.kernel("nemochonk_moe_group_slots").unwrap();
        let k_m128 = module.kernel("nemochonk_moe_mxfp4_grouped_wmma_m128").unwrap();
        let k_n256 = module.kernel("nemochonk_moe_mxfp4_grouped_wmma_m128_n256").unwrap();

        let w1_codes: Vec<u8> = (0..num_experts * hidden * (latent_k / 2))
            .map(|i| (((i * 23 + 5) & 0xF) | (((i * 11 + 9) & 0xF) << 4)) as u8)
            .collect();
        let w1_scales: Vec<u8> = (0..num_experts * hidden * (latent_k / 32)).map(|i| 122u8 + (i % 5) as u8).collect();
        let w2_codes: Vec<u8> = (0..num_experts * latent * (hidden / 2))
            .map(|i| (((i * 29 + 13) & 0xF) | (((i * 19 + 3) & 0xF) << 4)) as u8)
            .collect();
        let w2_scales: Vec<u8> = (0..num_experts * latent * (hidden / 32)).map(|i| 121u8 + (i % 4) as u8).collect();
        let topk_ids: Vec<u32> = (0..total_slots).map(|s| ((s * 3 + 1) % num_experts) as u32).collect();
        let x_lat: Vec<u16> =
            (0..batch * latent_k).map(|i| f32_to_bf16(((i * 17 + 7) as f32 * 0.023).sin() * 0.5)).collect();

        let d_w1c = dev.alloc(w1_codes.len()).unwrap();
        dev.upload(&d_w1c, &w1_codes).unwrap();
        let d_w1s = dev.alloc(w1_scales.len()).unwrap();
        dev.upload(&d_w1s, &w1_scales).unwrap();
        let d_w2c_ref = dev.alloc(w2_codes.len()).unwrap();
        dev.upload(&d_w2c_ref, &w2_codes).unwrap();
        let d_w2s_ref = dev.alloc(w2_scales.len()).unwrap();
        dev.upload(&d_w2s_ref, &w2_scales).unwrap();
        let d_w2c_rot = dev.alloc(w2_codes.len()).unwrap();
        dev.upload(&d_w2c_rot, &w2_codes).unwrap();
        let d_w2s_rot = dev.alloc(w2_scales.len()).unwrap();
        dev.upload(&d_w2s_rot, &w2_scales).unwrap();

        for (buf, rb, ub) in [(&d_w2c_rot, hidden / 2, 32usize), (&d_w2s_rot, hidden / 32, 2usize)] {
            let mut ptr = buf.handle;
            let mut tr = (num_experts * latent) as u32;
            let mut rpm = latent as u32;
            let mut rb_u = rb as u32;
            let mut ub_u = ub as u32;
            let mut args =
                [ptr_arg(&mut ptr), u32_arg(&mut tr), u32_arg(&mut rpm), u32_arg(&mut rb_u), u32_arg(&mut ub_u)];
            // SAFETY: rotated `w2` codes/scales have `num_experts * latent` rows of `rb` bytes.
            unsafe { k_rot.launch((tr, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        let d_ids = upload_u32(&topk_ids);
        let d_xlat = upload_u16(&x_lat);
        let d_mid_ref = dev.alloc(total_slots * hidden * 2).unwrap();
        let d_mid_rot = dev.alloc(total_slots * hidden * 2).unwrap();
        let d_out_ref = dev.alloc(total_slots * latent * 4).unwrap();
        let d_out_n256 = dev.alloc(total_slots * latent * 4).unwrap();
        let d_off = dev.alloc((num_experts + 1) * 4).unwrap();
        let d_ss = dev.alloc(total_slots * 4).unwrap();
        let d_act = dev.alloc(num_experts * 4).unwrap();
        let d_nact = dev.alloc(4).unwrap();
        let d_teid = dev.alloc(max_tiles * 4).unwrap();
        let d_tstart = dev.alloc(max_tiles * 4).unwrap();
        let d_tcnt = dev.alloc(max_tiles * 4).unwrap();
        let d_nt = dev.alloc(4).unwrap();

        {
            let mut ids = d_ids.handle;
            let mut off = d_off.handle;
            let mut ss = d_ss.handle;
            let mut act = d_act.handle;
            let mut nact = d_nact.handle;
            let mut teid = d_teid.handle;
            let mut tstart = d_tstart.handle;
            let mut tcnt = d_tcnt.handle;
            let mut nt = d_nt.handle;
            let mut ts = total_slots as u32;
            let mut ne = num_experts as u32;
            let mut tm = 128u32;
            let mut args = [
                ptr_arg(&mut ids),
                ptr_arg(&mut off),
                ptr_arg(&mut ss),
                ptr_arg(&mut act),
                ptr_arg(&mut nact),
                ptr_arg(&mut teid),
                ptr_arg(&mut tstart),
                ptr_arg(&mut tcnt),
                ptr_arg(&mut nt),
                u32_arg(&mut ts),
                u32_arg(&mut ne),
                u32_arg(&mut tm),
            ];
            // SAFETY: tile buffers hold `max_tiles`.
            unsafe { k_grp_slots.launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        let launch_wmma = |kern: &dluth_hip::Kernel<'_>,
                           bn: u32,
                           threads: u32,
                           wc: &dluth_core::Buffer,
                           ws: &dluth_core::Buffer,
                           x_b: &dluth_core::Buffer,
                           o_b: &dluth_core::Buffer,
                           r: usize,
                           c: usize,
                           ps: u32,
                           relu: u32,
                           ob: u32| {
            let mut c_p = wc.handle;
            let mut s_p = ws.handle;
            let mut te = d_teid.handle;
            let mut ts_p = d_tstart.handle;
            let mut tc_p = d_tcnt.handle;
            let mut nt_p = d_nt.handle;
            let mut ss_p = d_ss.handle;
            let mut x_p = x_b.handle;
            let mut o_p = o_b.handle;
            let mut r_u = r as u32;
            let mut c_u = c as u32;
            let mut tk_u = top_k as u32;
            let mut ps_u = ps;
            let mut relu_u = relu;
            let mut cl = 16.0f32;
            let mut ob_u = ob;
            let mut args = [
                ptr_arg(&mut c_p),
                ptr_arg(&mut s_p),
                ptr_arg(&mut te),
                ptr_arg(&mut ts_p),
                ptr_arg(&mut tc_p),
                ptr_arg(&mut nt_p),
                ptr_arg(&mut ss_p),
                ptr_arg(&mut x_p),
                ptr_arg(&mut o_p),
                u32_arg(&mut r_u),
                u32_arg(&mut c_u),
                u32_arg(&mut tk_u),
                u32_arg(&mut ps_u),
                u32_arg(&mut relu_u),
                f32_arg(&mut cl),
                u32_arg(&mut ob_u),
            ];
            // SAFETY: `c % 64 == 0`; tile worklist has `<= max_tiles`.
            unsafe { kern.launch((r_u.div_ceil(bn), max_tiles as u32, 1), (threads, 1, 1), &mut args) }.unwrap();
        };

        // Reference unrotated `m128` w1 -> w2
        launch_wmma(&k_m128, 128, 256, &d_w1c, &d_w1s, &d_xlat, &d_mid_ref, hidden, latent_k, 0, 1, 1);
        launch_wmma(&k_m128, 128, 256, &d_w2c_ref, &d_w2s_ref, &d_mid_ref, &d_out_ref, latent, hidden, 1, 0, 0);

        // Chained rotated `m128_n256` w1 (out_is_bf16 = 2) -> w2 (x_is_per_slot = 7, rows = 300)
        launch_wmma(&k_n256, 256, 512, &d_w1c, &d_w1s, &d_xlat, &d_mid_rot, hidden, latent_k, 0, 1, 2);
        launch_wmma(&k_n256, 256, 512, &d_w2c_rot, &d_w2s_rot, &d_mid_rot, &d_out_n256, latent, hidden, 7, 0, 0);

        let got_ref = download_f32(&d_out_ref, total_slots * latent);
        let got_n256 = download_f32(&d_out_n256, total_slots * latent);
        let max_diff = got_ref.iter().zip(&got_n256).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-3, "moe_mxfp4_grouped_wmma_m128_n256 vs m128 max_diff={max_diff} >= 1e-3");

        // Spot-check against CPU `matvec_mxfp4` + `clamped_relu2_inplace` oracle on 4 slots.
        let mut mid_cpu = vec![0.0f32; hidden];
        let mut out_cpu = vec![0.0f32; latent];
        for s in [0usize, 17, 95, total_slots - 1] {
            let eid = topk_ids[s] as usize;
            let b_idx = s / top_k;
            let x_row: Vec<f32> =
                x_lat[b_idx * latent_k..(b_idx + 1) * latent_k].iter().copied().map(bf16_to_f32).collect();
            let w1c = &w1_codes[eid * hidden * (latent_k / 2)..(eid + 1) * hidden * (latent_k / 2)];
            let w1s = &w1_scales[eid * hidden * (latent_k / 32)..(eid + 1) * hidden * (latent_k / 32)];
            matvec_mxfp4(w1c, w1s, hidden, latent_k, &x_row, &mut mid_cpu);
            clamped_relu2_inplace(&mut mid_cpu, 16.0);
            for v in &mut mid_cpu {
                *v = bf16_to_f32(f32_to_bf16(*v));
            }
            let w2c = &w2_codes[eid * latent * (hidden / 2)..(eid + 1) * latent * (hidden / 2)];
            let w2s = &w2_scales[eid * latent * (hidden / 32)..(eid + 1) * latent * (hidden / 32)];
            matvec_mxfp4(w2c, w2s, latent, hidden, &mid_cpu, &mut out_cpu);
            let slot_d = got_n256[s * latent..(s + 1) * latent]
                .iter()
                .zip(&out_cpu)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(slot_d < 0.08, "moe_mxfp4_grouped_wmma_m128_n256 vs CPU slot {s} max_diff={slot_d}");
        }

        for b in [
            d_w1c, d_w1s, d_w2c_ref, d_w2s_ref, d_w2c_rot, d_w2s_rot, d_ids, d_xlat, d_mid_ref, d_mid_rot, d_out_ref,
            d_out_n256, d_off, d_ss, d_act, d_nact, d_teid, d_tstart, d_tcnt, d_nt,
        ] {
            dev.free(b).unwrap();
        }
    }

    // 3. Low-VGPR `count == 1` + 2-slot chunked `nemochonk_moe_mxfp4_grouped` (32-lane, rotated `w2`)
    //    and `nemochonk_moe_mxfp4_grouped_8l` (8-lane, `w1`) across expert slot counts `1, 2, 3, 5`.
    {
        let num_experts = 4usize;
        // Expert counts: eid 0 -> 1 slot (`count == 1` fast path), eid 1 -> 2 slots, eid 2 -> 3 slots, eid 3 -> 5 slots.
        let topk_ids: Vec<u32> = vec![0, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3];
        let total_slots = topk_ids.len();
        let top_k = 1usize;

        let k_rot = module.kernel("nemochonk_rotate_rows_in_place").unwrap();
        let k_grp_slots = module.kernel("nemochonk_moe_group_slots").unwrap();
        let k_grp32 = module.kernel("nemochonk_moe_mxfp4_grouped").unwrap();
        let k_grp8 = module.kernel("nemochonk_moe_mxfp4_grouped_8l").unwrap();

        let d_ids = upload_u32(&topk_ids);
        let d_off = dev.alloc((num_experts + 1) * 4).unwrap();
        let d_ss = dev.alloc(total_slots * 4).unwrap();
        let d_act = dev.alloc(num_experts * 4).unwrap();
        let d_nact = dev.alloc(4).unwrap();
        let d_teid = dev.alloc(total_slots * 4).unwrap();
        let d_tstart = dev.alloc(total_slots * 4).unwrap();
        let d_tcnt = dev.alloc(total_slots * 4).unwrap();
        let d_nt = dev.alloc(4).unwrap();
        {
            let mut ids = d_ids.handle;
            let mut off = d_off.handle;
            let mut ss = d_ss.handle;
            let mut act = d_act.handle;
            let mut nact = d_nact.handle;
            let mut teid = d_teid.handle;
            let mut tstart = d_tstart.handle;
            let mut tcnt = d_tcnt.handle;
            let mut nt = d_nt.handle;
            let mut ts = total_slots as u32;
            let mut ne = num_experts as u32;
            let mut tm = 0u32;
            let mut args = [
                ptr_arg(&mut ids),
                ptr_arg(&mut off),
                ptr_arg(&mut ss),
                ptr_arg(&mut act),
                ptr_arg(&mut nact),
                ptr_arg(&mut teid),
                ptr_arg(&mut tstart),
                ptr_arg(&mut tcnt),
                ptr_arg(&mut nt),
                u32_arg(&mut ts),
                u32_arg(&mut ne),
                u32_arg(&mut tm),
            ];
            // SAFETY: grouping buffers hold `num_experts = 4` and `total_slots = 11`.
            unsafe { k_grp_slots.launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        for (label, kern, rows_per_wg, rows, cols, rotate_w, apply_relu2) in [
            ("grouped_8l_w1", &k_grp8, 16u32, 128usize, 768usize, false, 1u32),
            ("grouped_32l_w2_rot", &k_grp32, 4u32, 96usize, 4096usize, true, 0u32),
        ] {
            let codes: Vec<u8> = (0..num_experts * rows * (cols / 2))
                .map(|i| (((i * 31 + 7) & 0xF) | (((i * 13 + 11) & 0xF) << 4)) as u8)
                .collect();
            let scales: Vec<u8> = (0..num_experts * rows * (cols / 32)).map(|i| 122u8 + (i % 5) as u8).collect();
            let x_f32: Vec<f32> = (0..total_slots * cols).map(|_| next_f32(0.4)).collect();

            let d_c = dev.alloc(codes.len()).unwrap();
            dev.upload(&d_c, &codes).unwrap();
            let d_s = dev.alloc(scales.len()).unwrap();
            dev.upload(&d_s, &scales).unwrap();
            if rotate_w {
                for (buf, rb, ub) in [(&d_c, cols / 2, 32usize), (&d_s, cols / 32, 2usize)] {
                    let mut ptr = buf.handle;
                    let mut tr = (num_experts * rows) as u32;
                    let mut rpm = rows as u32;
                    let mut rb_u = rb as u32;
                    let mut ub_u = ub as u32;
                    let mut args = [
                        ptr_arg(&mut ptr),
                        u32_arg(&mut tr),
                        u32_arg(&mut rpm),
                        u32_arg(&mut rb_u),
                        u32_arg(&mut ub_u),
                    ];
                    // SAFETY: rotated `w2` rows have `rb` bytes.
                    unsafe { k_rot.launch((tr, 1, 1), (256, 1, 1), &mut args) }.unwrap();
                }
            }
            let d_x = upload_f32(&x_f32);
            let d_out = dev.alloc(total_slots * rows * 4).unwrap();
            {
                let mut c_p = d_c.handle;
                let mut s_p = d_s.handle;
                let mut act = d_act.handle;
                let mut nact = d_nact.handle;
                let mut off = d_off.handle;
                let mut ss = d_ss.handle;
                let mut x_p = d_x.handle;
                let mut o_p = d_out.handle;
                let mut r_u = rows as u32;
                let mut c_u = cols as u32;
                let mut tk_u = top_k as u32;
                let mut ps_u = 1u32 | (u32::from(rotate_w) << 2);
                let mut relu_u = apply_relu2;
                let mut cl = 16.0f32;
                let mut args = [
                    ptr_arg(&mut c_p),
                    ptr_arg(&mut s_p),
                    ptr_arg(&mut act),
                    ptr_arg(&mut nact),
                    ptr_arg(&mut off),
                    ptr_arg(&mut ss),
                    ptr_arg(&mut x_p),
                    ptr_arg(&mut o_p),
                    u32_arg(&mut r_u),
                    u32_arg(&mut c_u),
                    u32_arg(&mut tk_u),
                    u32_arg(&mut ps_u),
                    u32_arg(&mut relu_u),
                    f32_arg(&mut cl),
                ];
                // SAFETY: active expert count `<= num_experts`, buffers cover `total_slots`.
                unsafe { kern.launch((r_u.div_ceil(rows_per_wg), num_experts as u32, 1), (128, 1, 1), &mut args) }
                    .unwrap();
            }
            let got = download_f32(&d_out, total_slots * rows);
            let mut want = vec![0.0f32; rows];
            for s in 0..total_slots {
                let eid = topk_ids[s] as usize;
                let wc = &codes[eid * rows * (cols / 2)..(eid + 1) * rows * (cols / 2)];
                let ws = &scales[eid * rows * (cols / 32)..(eid + 1) * rows * (cols / 32)];
                matvec_mxfp4(wc, ws, rows, cols, &x_f32[s * cols..(s + 1) * cols], &mut want);
                if apply_relu2 != 0 {
                    clamped_relu2_inplace(&mut want, 16.0);
                }
                let slot_d =
                    got[s * rows..(s + 1) * rows].iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(slot_d < 1e-4, "{label} slot {s} (eid={eid}) max_diff={slot_d} >= 1e-4");
            }
            for b in [d_c, d_s, d_x, d_out] {
                dev.free(b).unwrap();
            }
        }

        for b in [d_ids, d_off, d_ss, d_act, d_nact, d_teid, d_tstart, d_tcnt, d_nt] {
            dev.free(b).unwrap();
        }
    }
}

#[test]
fn nemochonk_gpu_pr8_fp32_mqa_wmma256_fused_gdp_and_b16_indexer_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use dluth_kernels::nemochonk::{
        clamped_relu2_inplace, gdp_step, rmsnorm_gated_after, sparse_mqa_step, GdpDims, GdpState,
    };
    use std::ffi::c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let ptr_arg = |p: &mut u64| -> *mut c_void { (p as *mut u64).cast() };
    let u32_arg = |v: &mut u32| -> *mut c_void { (v as *mut u32).cast() };
    let f32_arg = |v: &mut f32| -> *mut c_void { (v as *mut f32).cast() };

    let upload_f32 = |data: &[f32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u16 = |data: &[u16]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 2).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u32 = |data: &[u32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };
    let download_u16 = |buf: &dluth_core::Buffer, n: usize| -> Vec<u16> {
        let mut bytes = vec![0u8; n * 2];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
    };

    let mut seed: u64 = 0x9888_1151_5A5A_C3C3u64;
    let mut next_f32 = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // 1. Unified 4-barrier `nemochonk_dsa_mqa_shared_fp8_wmma` with FP32 KV (`k_sc == null`),
    //    exercising both causal (`selected == null`) and sparse (`selected != null`) modes vs CPU.
    {
        let (batch, start_pos, topk, n_heads, head_dim) = (12usize, 70usize, 37usize, 16usize, 256usize);
        let total_kv = start_pos + batch;
        let q: Vec<f32> = (0..batch * n_heads * head_dim).map(|_| next_f32(0.5)).collect();
        let kc: Vec<f32> = (0..total_kv * head_dim).map(|_| next_f32(0.5)).collect();
        let vc: Vec<f32> = (0..total_kv * head_dim).map(|_| next_f32(0.5)).collect();
        let mut sel_u32 = vec![0u32; batch * topk];
        for b in 0..batch {
            let sl = start_pos + b + 1;
            for j in 0..topk {
                sel_u32[b * topk + j] = ((j * 2 + (b % 3)) % sl) as u32;
            }
        }

        let d_q = upload_f32(&q);
        let d_kc = upload_f32(&kc);
        let d_vc = upload_f32(&vc);
        let d_sel = upload_u32(&sel_u32);
        let d_out = dev.alloc(batch * n_heads * head_dim * 4).unwrap();
        let k_mqa = module.kernel("nemochonk_dsa_mqa_shared_fp8_wmma").unwrap();

        for sparse in [false, true] {
            let mut qp = d_q.handle;
            let mut kq = d_kc.handle;
            let mut ksc = 0u64;
            let mut vq = d_vc.handle;
            let mut vsc = 0u64;
            let mut sel_p = if sparse { d_sel.handle } else { 0u64 };
            let mut op = d_out.handle;
            let mut sp = start_pos as u32;
            let mut nb = batch as u32;
            let mut tk = topk as u32;
            let mut args = [
                ptr_arg(&mut qp),
                ptr_arg(&mut kq),
                ptr_arg(&mut ksc),
                ptr_arg(&mut vq),
                ptr_arg(&mut vsc),
                ptr_arg(&mut sel_p),
                ptr_arg(&mut op),
                u32_arg(&mut sp),
                u32_arg(&mut nb),
                u32_arg(&mut tk),
            ];
            // SAFETY: FP32 KV caches cover `start_pos + batch`, `k_sc == v_sc == null` selects FP32 KV path.
            unsafe { k_mqa.launch((nb, 1, 1), (128, 1, 1), &mut args) }.unwrap();
            let got = download_f32(&d_out, batch * n_heads * head_dim);
            let mut max_diff = 0.0f32;
            let mut ref_o = vec![0.0f32; n_heads * head_dim];
            for b in 0..batch {
                let sel: Vec<usize> = if sparse {
                    sel_u32[b * topk..(b + 1) * topk].iter().map(|&v| v as usize).collect()
                } else {
                    (0..=(start_pos + b)).collect()
                };
                sparse_mqa_step(
                    &q[b * n_heads * head_dim..(b + 1) * n_heads * head_dim],
                    &kc,
                    &vc,
                    &sel,
                    n_heads,
                    1,
                    head_dim,
                    &mut ref_o,
                );
                for i in 0..n_heads * head_dim {
                    max_diff = max_diff.max((got[b * n_heads * head_dim + i] - ref_o[i]).abs());
                }
            }
            assert!(max_diff < 5e-3, "dsa_mqa_shared_fp8_wmma FP32 KV (sparse={sparse}) max_diff={max_diff}");
        }
        for b in [d_q, d_kc, d_vc, d_sel, d_out] {
            dev.free(b).unwrap();
        }
    }

    // 2. `nemochonk_dsa_indexer_scores_wmma` with `pos_ptr != null` and `batch = 12` (> 4 and > 8),
    //    verifying all 12 query slots across both Y-blocks (`0..7` and `8..11`) match the CPU oracle.
    {
        let (batch, start_pos, topk, idx_nh, idx_hd) = (12usize, 140usize, 32usize, 4usize, 128usize);
        let total_kv = start_pos + batch;
        let score_stride = total_kv;
        let iq_bf16: Vec<u16> = (0..batch * idx_nh * idx_hd).map(|_| f32_to_bf16(next_f32(0.5))).collect();
        let iw: Vec<f32> = (0..batch * idx_nh).map(|_| next_f32(0.5)).collect();
        let ik_f32: Vec<f32> = (0..total_kv * idx_hd).map(|_| next_f32(0.5)).collect();
        let w_scale = (idx_hd as f32).powf(-0.5) * (idx_nh as f32).powf(-0.5);

        let d_iq = upload_u16(&iq_bf16);
        let d_iw = upload_f32(&iw);
        let d_ik = upload_f32(&ik_f32);
        let d_pos = upload_u32(&[start_pos as u32]);
        let d_sc = upload_f32(&vec![-999.0f32; batch * score_stride]);

        let k_wmma = module.kernel("nemochonk_dsa_indexer_scores_wmma").unwrap();
        {
            let mut iq_p = d_iq.handle;
            let mut iw_p = d_iw.handle;
            let mut ikq_p = 0u64;
            let mut iksc_p = 0u64;
            let mut ikf_p = d_ik.handle;
            let mut sc_p = d_sc.handle;
            let mut pp = d_pos.handle;
            let mut po = 0u32;
            let mut sb = batch as u32;
            let mut ss = score_stride as u32;
            let mut tk = topk as u32;
            let mut ws = w_scale;
            let mut args = [
                ptr_arg(&mut iq_p),
                ptr_arg(&mut iw_p),
                ptr_arg(&mut ikq_p),
                ptr_arg(&mut iksc_p),
                ptr_arg(&mut ikf_p),
                ptr_arg(&mut sc_p),
                ptr_arg(&mut pp),
                u32_arg(&mut po),
                u32_arg(&mut sb),
                u32_arg(&mut ss),
                u32_arg(&mut tk),
                f32_arg(&mut ws),
            ];
            // SAFETY: `pos_ptr` holds `start_pos`, `d_sc` holds `batch * score_stride` f32s, `blockDim.x == 128`.
            unsafe { k_wmma.launch((160, sb.div_ceil(8), 1), (128, 1, 1), &mut args) }.unwrap();
        }
        let got_sc = download_f32(&d_sc, batch * score_stride);
        let mut max_diff = 0.0f32;
        for b in 0..batch {
            let sl_b = start_pos + b + 1;
            for t in 0..sl_b {
                let mut ref_s = 0.0f32;
                for h in 0..idx_nh {
                    let mut dot = 0.0f32;
                    for d in 0..idx_hd {
                        let qv = bf16_to_f32(iq_bf16[(b * idx_nh + h) * idx_hd + d]);
                        let kv = bf16_to_f32(f32_to_bf16(ik_f32[t * idx_hd + d]));
                        dot += qv * kv;
                    }
                    if dot > 0.0 {
                        ref_s += dot * iw[b * idx_nh + h] * w_scale;
                    }
                }
                max_diff = max_diff.max((got_sc[b * score_stride + t] - ref_s).abs());
            }
        }
        assert!(max_diff < 5e-3, "dsa_indexer_scores_wmma dpos batch=12 max_diff={max_diff}");
        for b in [d_iq, d_iw, d_ik, d_pos, d_sc] {
            dev.free(b).unwrap();
        }
    }

    // 3. 512-thread `BM=128, BN=256, BK=64` target linears (`nemochonk_matmul_bf16_wmma_256` and
    //    `nemochonk_matmul_q8_wmma_256`) with non-multiple-of-256 `rows = 300`, `batch = 140`,
    //    covering FP32 output, BF16 output, rotated BF16 output + rotated `w`/`x`, and `relu2 = 1`.
    {
        let (rows, cols, batch, clamp) = (300usize, 128usize, 140usize, 15.0f32);
        let w_bf16: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(next_f32(0.35))).collect();
        let x_bf16: Vec<u16> = (0..batch * cols).map(|_| f32_to_bf16(next_f32(0.45))).collect();
        let d_w = upload_u16(&w_bf16);
        let d_x = upload_u16(&x_bf16);
        let d_out = dev.alloc(batch * rows * 4).unwrap();

        let k_bf16 = module.kernel("nemochonk_matmul_bf16_wmma_256").unwrap();
        let k_q8_quant = module.kernel("nemochonk_quantize_bf16_to_q8").unwrap();
        let k_q8 = module.kernel("nemochonk_matmul_q8_wmma_256").unwrap();

        let d_q8c = dev.alloc(rows * cols).unwrap();
        let d_q8s = dev.alloc(rows * (cols / 32) * 4).unwrap();
        {
            let mut sp = d_w.handle;
            let mut cp = d_q8c.handle;
            let mut scp = d_q8s.handle;
            let mut r = rows as u32;
            let mut c = cols as u32;
            let mut args = [ptr_arg(&mut sp), ptr_arg(&mut cp), ptr_arg(&mut scp), u32_arg(&mut r), u32_arg(&mut c)];
            // SAFETY: `cols % 32 == 0`, Q8 buffers match `rows * cols`.
            unsafe { k_q8_quant.launch((r, ((cols / 32) as u32).div_ceil(8), 1), (256, 1, 1), &mut args) }.unwrap();
        }

        // Compute CPU oracle for `relu2 = false` and `relu2 = true`.
        let mut ref_plain = vec![0.0f32; batch * rows];
        let mut ref_relu = vec![0.0f32; batch * rows];
        for b in 0..batch {
            for r in 0..rows {
                let mut acc = 0.0f32;
                for c in 0..cols {
                    acc += bf16_to_f32(x_bf16[b * cols + c]) * bf16_to_f32(w_bf16[r * cols + c]);
                }
                ref_plain[b * rows + r] = acc;
            }
            let mut row_r = ref_plain[b * rows..(b + 1) * rows].to_vec();
            clamped_relu2_inplace(&mut row_r, clamp);
            ref_relu[b * rows..(b + 1) * rows].copy_from_slice(&row_r);
        }

        for (out_bf16, relu2) in [(0u32, 0u32), (1u32, 1u32)] {
            let want = if relu2 != 0 { &ref_relu } else { &ref_plain };
            // BF16 WMMA 256
            {
                let mut wp = d_w.handle;
                let mut xp = d_x.handle;
                let mut op = d_out.handle;
                let mut r = rows as u32;
                let mut c = cols as u32;
                let mut nb = batch as u32;
                let mut fl = relu2;
                let mut cl = clamp;
                let mut ob = out_bf16;
                let mut args = [
                    ptr_arg(&mut wp),
                    ptr_arg(&mut xp),
                    ptr_arg(&mut op),
                    u32_arg(&mut r),
                    u32_arg(&mut c),
                    u32_arg(&mut nb),
                    u32_arg(&mut fl),
                    f32_arg(&mut cl),
                    u32_arg(&mut ob),
                ];
                // SAFETY: `cols % 64 == 0`, output buffer holds `batch * rows` elements.
                unsafe { k_bf16.launch((nb.div_ceil(128), r.div_ceil(256), 1), (512, 1, 1), &mut args) }.unwrap();
                let got: Vec<f32> = if out_bf16 != 0 {
                    download_u16(&d_out, batch * rows).into_iter().map(bf16_to_f32).collect()
                } else {
                    download_f32(&d_out, batch * rows)
                };
                let max_d = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let tol = if out_bf16 != 0 { 2e-2 } else { 5e-3 };
                assert!(max_d < tol, "matmul_bf16_wmma_256 (bf16={out_bf16}, relu={relu2}) max_diff={max_d}");
            }
            // Q8_0 WMMA 256
            {
                let mut cp = d_q8c.handle;
                let mut scp = d_q8s.handle;
                let mut xp = d_x.handle;
                let mut op = d_out.handle;
                let mut r = rows as u32;
                let mut c = cols as u32;
                let mut nb = batch as u32;
                let mut fl = relu2;
                let mut cl = clamp;
                let mut ob = out_bf16;
                let mut args = [
                    ptr_arg(&mut cp),
                    ptr_arg(&mut scp),
                    ptr_arg(&mut xp),
                    ptr_arg(&mut op),
                    u32_arg(&mut r),
                    u32_arg(&mut c),
                    u32_arg(&mut nb),
                    u32_arg(&mut fl),
                    f32_arg(&mut cl),
                    u32_arg(&mut ob),
                ];
                // SAFETY: `cols % 64 == 0`, Q8 weights and output buffer match `rows`, `cols`, `batch`.
                unsafe { k_q8.launch((nb.div_ceil(128), r.div_ceil(256), 1), (512, 1, 1), &mut args) }.unwrap();
                let got: Vec<f32> = if out_bf16 != 0 {
                    download_u16(&d_out, batch * rows).into_iter().map(bf16_to_f32).collect()
                } else {
                    download_f32(&d_out, batch * rows)
                };
                let max_d = got.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                let tol = if relu2 != 0 { 6e-2 } else { 3e-2 };
                assert!(max_d < tol, "matmul_q8_wmma_256 (bf16={out_bf16}, relu={relu2}) max_diff={max_d}");
            }
        }
        for b in [d_w, d_x, d_out, d_q8c, d_q8s] {
            dev.free(b).unwrap();
        }
    }

    // 4. Parallel GDP WY split (`gdp_prep_wy_p1_c16` + `gdp_wy_p2_c16`) reading BF16 `fused_out`
    //    (bit 31 set on `fused_stride`) AND decode zero-deinterleave (`gdp_conv1d_silu_fused_batch`
    //    + `gdp_recurrent_norm_batch` with `gdb_stride = fused_stride` and snapshots) vs CPU oracle.
    {
        let heads_v = 4usize;
        let batch_wy = 37usize;
        let batch_dec = 6usize;
        let gdims = GdpDims { heads_qk: heads_v, heads_v, qk_dim: 128, v_dim: 64, num_householder: 3, conv_kernel: 4 };
        let q_dim = gdims.q_dim();
        let k_dim = gdims.k_dim();
        let v_dim = gdims.v_dim_total();
        let o_dim = gdims.o_dim();
        let dec_dim = heads_v;
        let bet_dim = gdims.beta_dim();
        let fused_stride = q_dim + k_dim + v_dim + o_dim + dec_dim + bet_dim;
        let gate_off = q_dim + k_dim + v_dim;
        let eps = 1e-5f32;

        let fused_wy_bf16: Vec<u16> = (0..batch_wy * fused_stride).map(|_| f32_to_bf16(next_f32(0.4))).collect();
        let fused_wy_f32: Vec<f32> = fused_wy_bf16.iter().copied().map(bf16_to_f32).collect();
        let q_conv_w: Vec<f32> = (0..q_dim * 4).map(|_| next_f32(0.3)).collect();
        let k_conv_w: Vec<f32> = (0..k_dim * 4).map(|_| next_f32(0.3)).collect();
        let v_conv_w: Vec<f32> = (0..v_dim * 4).map(|_| next_f32(0.3)).collect();
        let a_log: Vec<f32> = (0..heads_v).map(|_| -2.0 + next_f32(0.5)).collect();
        let dt_bias: Vec<f32> = (0..heads_v).map(|_| -1.0 + next_f32(0.5)).collect();
        let o_norm_w: Vec<f32> = (0..o_dim).map(|_| 1.0 + next_f32(0.25)).collect();
        let init_qh: Vec<f32> = (0..q_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_kh: Vec<f32> = (0..k_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_vh: Vec<f32> = (0..v_dim * 3).map(|_| next_f32(0.2)).collect();
        let init_rec: Vec<f32> = (0..heads_v * 64 * 128).map(|_| next_f32(0.1)).collect();

        // 4a. BF16 `fused_out` into `gdp_prep_wy_p1_c16` + `gdp_wy_p2_c16`
        {
            let mut cpu_state = GdpState::zeros(gdims);
            cpu_state.q_conv.copy_from_slice(&init_qh);
            cpu_state.k_conv.copy_from_slice(&init_kh);
            cpu_state.v_conv.copy_from_slice(&init_vh);
            cpu_state.recurrent.copy_from_slice(&init_rec);
            let mut cpu_out = vec![0.0f32; batch_wy * o_dim];
            let mut step_raw = vec![0.0f32; o_dim];
            for t in 0..batch_wy {
                let row = &fused_wy_f32[t * fused_stride..(t + 1) * fused_stride];
                gdp_step(
                    &mut cpu_state,
                    &row[0..q_dim],
                    &row[q_dim..q_dim + k_dim],
                    &row[q_dim + k_dim..gate_off],
                    &row[gate_off + o_dim..gate_off + o_dim + dec_dim],
                    &row[gate_off + o_dim + dec_dim..fused_stride],
                    &q_conv_w,
                    &k_conv_w,
                    &v_conv_w,
                    &a_log,
                    &dt_bias,
                    gdims,
                    &mut step_raw,
                );
                rmsnorm_gated_after(
                    &step_raw,
                    &row[gate_off..gate_off + o_dim],
                    &o_norm_w,
                    heads_v,
                    64,
                    eps,
                    &mut cpu_out[t * o_dim..(t + 1) * o_dim],
                );
            }

            let num_chunks = batch_wy.div_ceil(16);
            let d_fused = upload_u16(&fused_wy_bf16);
            let d_qcw = upload_f32(&q_conv_w);
            let d_kcw = upload_f32(&k_conv_w);
            let d_vcw = upload_f32(&v_conv_w);
            let d_alog = upload_f32(&a_log);
            let d_dtb = upload_f32(&dt_bias);
            let d_onw = upload_f32(&o_norm_w);
            let d_qhi = upload_f32(&init_qh);
            let d_khi = upload_f32(&init_kh);
            let d_vhi = upload_f32(&init_vh);
            let d_qho = dev.alloc(init_qh.len() * 4).unwrap();
            let d_kho = dev.alloc(init_kh.len() * 4).unwrap();
            let d_vho = dev.alloc(init_vh.len() * 4).unwrap();
            let d_qhm = dev.alloc(batch_wy * q_dim * 2).unwrap();
            let d_kdhm = dev.alloc(batch_wy * k_dim * 2).unwrap();
            let d_u0hm = dev.alloc(batch_wy * v_dim * 2).unwrap();
            let d_expg = dev.alloc(batch_wy * heads_v * 4).unwrap();
            let d_w = dev.alloc(heads_v * batch_wy * 384 * 2).unwrap();
            let d_at = dev.alloc(heads_v * num_chunks * 16 * 48 * 2).unwrap();
            let d_rec = upload_f32(&init_rec);
            let d_out = dev.alloc(batch_wy * o_dim * 2).unwrap();

            let k_p1 = module.kernel("nemochonk_gdp_prep_wy_p1_c16_bf16").unwrap();
            let k_p2 = module.kernel("nemochonk_gdp_wy_p2_c16").unwrap();
            let fs_bf16 = (fused_stride as u32) | 0x8000_0000u32;
            {
                let mut fused = d_fused.handle;
                let mut qhi = d_qhi.handle;
                let mut khi = d_khi.handle;
                let mut vhi = d_vhi.handle;
                let mut qcw = d_qcw.handle;
                let mut kcw = d_kcw.handle;
                let mut vcw = d_vcw.handle;
                let mut alog = d_alog.handle;
                let mut dtb = d_dtb.handle;
                let mut qho = d_qho.handle;
                let mut kho = d_kho.handle;
                let mut vho = d_vho.handle;
                let mut qhm = d_qhm.handle;
                let mut kdhm = d_kdhm.handle;
                let mut u0hm = d_u0hm.handle;
                let mut expg = d_expg.handle;
                let mut wp = d_w.handle;
                let mut atp = d_at.handle;
                let mut hv = heads_v as u32;
                let mut nb = batch_wy as u32;
                let mut fs = fs_bf16;
                let mut args = [
                    ptr_arg(&mut fused),
                    ptr_arg(&mut qhi),
                    ptr_arg(&mut khi),
                    ptr_arg(&mut vhi),
                    ptr_arg(&mut qcw),
                    ptr_arg(&mut kcw),
                    ptr_arg(&mut vcw),
                    ptr_arg(&mut alog),
                    ptr_arg(&mut dtb),
                    ptr_arg(&mut qho),
                    ptr_arg(&mut kho),
                    ptr_arg(&mut vho),
                    ptr_arg(&mut qhm),
                    ptr_arg(&mut kdhm),
                    ptr_arg(&mut u0hm),
                    ptr_arg(&mut expg),
                    ptr_arg(&mut wp),
                    ptr_arg(&mut atp),
                    u32_arg(&mut hv),
                    u32_arg(&mut nb),
                    u32_arg(&mut fs),
                ];
                // SAFETY: BF16 `fused_out` indicated by bit 31 of `fs`.
                unsafe { k_p1.launch((hv, num_chunks as u32, 1), (256, 1, 1), &mut args) }.unwrap();
            }
            {
                let mut rec = d_rec.handle;
                let mut qhm = d_qhm.handle;
                let mut kdhm = d_kdhm.handle;
                let mut u0hm = d_u0hm.handle;
                let mut wp = d_w.handle;
                let mut atp = d_at.handle;
                let mut fused = d_fused.handle;
                let mut expg = d_expg.handle;
                let mut onw = d_onw.handle;
                let mut op = d_out.handle;
                let mut hv = heads_v as u32;
                let mut nb = batch_wy as u32;
                let mut fs = fs_bf16;
                let mut go = gate_off as u32;
                let mut ep = eps;
                let mut ob = 1u32;
                let mut args = [
                    ptr_arg(&mut rec),
                    ptr_arg(&mut qhm),
                    ptr_arg(&mut kdhm),
                    ptr_arg(&mut u0hm),
                    ptr_arg(&mut wp),
                    ptr_arg(&mut atp),
                    ptr_arg(&mut fused),
                    ptr_arg(&mut expg),
                    ptr_arg(&mut onw),
                    ptr_arg(&mut op),
                    u32_arg(&mut hv),
                    u32_arg(&mut nb),
                    u32_arg(&mut fs),
                    u32_arg(&mut go),
                    f32_arg(&mut ep),
                    u32_arg(&mut ob),
                ];
                // SAFETY: BF16 `fused_out` gate slice indicated by bit 31 of `fs`.
                unsafe { k_p2.launch((hv, 1, 1), (256, 1, 1), &mut args) }.unwrap();
            }
            let got_out: Vec<f32> = download_u16(&d_out, batch_wy * o_dim).into_iter().map(bf16_to_f32).collect();
            let out_diff = got_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(out_diff < 4e-2, "gdp_wy_p1_p2 BF16 fused_out max_diff={out_diff}");
            for b in [
                d_fused, d_qcw, d_kcw, d_vcw, d_alog, d_dtb, d_onw, d_qhi, d_khi, d_vhi, d_qho, d_kho, d_vho, d_qhm,
                d_kdhm, d_u0hm, d_expg, d_w, d_at, d_rec, d_out,
            ] {
                dev.free(b).unwrap();
            }
        }

        // 4b. Zero-deinterleave decode GDP (`gdp_conv1d_silu_fused_batch` + `gdp_recurrent_norm_batch`
        //     with `gdb_stride = fused_stride` and snapshots) vs CPU oracle.
        {
            let fused_dec: Vec<f32> = (0..batch_dec * fused_stride).map(|_| next_f32(0.4)).collect();
            let mut cpu_state = GdpState::zeros(gdims);
            cpu_state.q_conv.copy_from_slice(&init_qh);
            cpu_state.k_conv.copy_from_slice(&init_kh);
            cpu_state.v_conv.copy_from_slice(&init_vh);
            cpu_state.recurrent.copy_from_slice(&init_rec);
            let mut cpu_out = vec![0.0f32; batch_dec * o_dim];
            let mut step_raw = vec![0.0f32; o_dim];
            let mut snap2_kh = Vec::new();
            let mut snap2_rec = Vec::new();
            for t in 0..batch_dec {
                let row = &fused_dec[t * fused_stride..(t + 1) * fused_stride];
                gdp_step(
                    &mut cpu_state,
                    &row[0..q_dim],
                    &row[q_dim..q_dim + k_dim],
                    &row[q_dim + k_dim..gate_off],
                    &row[gate_off + o_dim..gate_off + o_dim + dec_dim],
                    &row[gate_off + o_dim + dec_dim..fused_stride],
                    &q_conv_w,
                    &k_conv_w,
                    &v_conv_w,
                    &a_log,
                    &dt_bias,
                    gdims,
                    &mut step_raw,
                );
                rmsnorm_gated_after(
                    &step_raw,
                    &row[gate_off..gate_off + o_dim],
                    &o_norm_w,
                    heads_v,
                    64,
                    eps,
                    &mut cpu_out[t * o_dim..(t + 1) * o_dim],
                );
                if t == 2 {
                    snap2_kh = cpu_state.k_conv.clone();
                    snap2_rec = cpu_state.recurrent.clone();
                }
            }

            let max_snaps = 5usize;
            let d_fused = upload_f32(&fused_dec);
            let d_qh = upload_f32(&init_qh);
            let d_kh = upload_f32(&init_kh);
            let d_vh = upload_f32(&init_vh);
            let d_qcw = upload_f32(&q_conv_w);
            let d_kcw = upload_f32(&k_conv_w);
            let d_vcw = upload_f32(&v_conv_w);
            let d_qo = dev.alloc(batch_dec * q_dim * 4).unwrap();
            let d_ko = dev.alloc(batch_dec * k_dim * 4).unwrap();
            let d_vo = dev.alloc(batch_dec * v_dim * 4).unwrap();
            let d_qsnap = dev.alloc(max_snaps * init_qh.len() * 4).unwrap();
            let d_ksnap = dev.alloc(max_snaps * init_kh.len() * 4).unwrap();
            let d_vsnap = dev.alloc(max_snaps * init_vh.len() * 4).unwrap();
            let d_rec = upload_f32(&init_rec);
            let d_rsnap = dev.alloc(max_snaps * init_rec.len() * 4).unwrap();
            let d_alog = upload_f32(&a_log);
            let d_dtb = upload_f32(&dt_bias);
            let d_onw = upload_f32(&o_norm_w);
            let d_out = dev.alloc(batch_dec * o_dim * 4).unwrap();

            let k_conv = module.kernel("nemochonk_gdp_conv1d_silu_fused_batch").unwrap();
            let k_rec = module.kernel("nemochonk_gdp_recurrent_norm_batch").unwrap();
            {
                let mut f_p = d_fused.handle;
                let mut qh = d_qh.handle;
                let mut kh = d_kh.handle;
                let mut vh = d_vh.handle;
                let mut qw = d_qcw.handle;
                let mut kw = d_kcw.handle;
                let mut vw = d_vcw.handle;
                let mut qo = d_qo.handle;
                let mut ko = d_ko.handle;
                let mut vo = d_vo.handle;
                let mut qs = d_qsnap.handle;
                let mut ks = d_ksnap.handle;
                let mut vs = d_vsnap.handle;
                let mut ms = max_snaps as u32;
                let mut qd = q_dim as u32;
                let mut kd = k_dim as u32;
                let mut vd = v_dim as u32;
                let mut fs = fused_stride as u32;
                let mut kk = 4u32;
                let mut nb = batch_dec as u32;
                let mut args = [
                    ptr_arg(&mut f_p),
                    ptr_arg(&mut qh),
                    ptr_arg(&mut kh),
                    ptr_arg(&mut vh),
                    ptr_arg(&mut qw),
                    ptr_arg(&mut kw),
                    ptr_arg(&mut vw),
                    ptr_arg(&mut qo),
                    ptr_arg(&mut ko),
                    ptr_arg(&mut vo),
                    ptr_arg(&mut qs),
                    ptr_arg(&mut ks),
                    ptr_arg(&mut vs),
                    u32_arg(&mut ms),
                    u32_arg(&mut qd),
                    u32_arg(&mut kd),
                    u32_arg(&mut vd),
                    u32_arg(&mut fs),
                    u32_arg(&mut kk),
                    u32_arg(&mut nb),
                ];
                let total_ch = (q_dim + k_dim + v_dim) as u32;
                // SAFETY: all Q/K/V conv buffers and snapshots match `batch_dec` and `max_snaps`.
                unsafe { k_conv.launch((total_ch.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.unwrap();
            }
            {
                let mut rec = d_rec.handle;
                let mut qo = d_qo.handle;
                let mut ko = d_ko.handle;
                let mut vo = d_vo.handle;
                let mut g_p = d_fused.handle + (gate_off * 4) as u64;
                let mut d_p = d_fused.handle + ((gate_off + o_dim) * 4) as u64;
                let mut bt_p = d_fused.handle + ((gate_off + o_dim + dec_dim) * 4) as u64;
                let mut al = d_alog.handle;
                let mut dt = d_dtb.handle;
                let mut on = d_onw.handle;
                let mut op = d_out.handle;
                let mut rs = d_rsnap.handle;
                let mut ms = max_snaps as u32;
                let mut hq = heads_v as u32;
                let mut hv = heads_v as u32;
                let mut qkd = 128u32;
                let mut vd = 64u32;
                let mut nh = 3u32;
                let mut nb = batch_dec as u32;
                let mut ep = eps;
                let mut gs = fused_stride as u32;
                let mut args = [
                    ptr_arg(&mut rec),
                    ptr_arg(&mut qo),
                    ptr_arg(&mut ko),
                    ptr_arg(&mut vo),
                    ptr_arg(&mut g_p),
                    ptr_arg(&mut d_p),
                    ptr_arg(&mut bt_p),
                    ptr_arg(&mut al),
                    ptr_arg(&mut dt),
                    ptr_arg(&mut on),
                    ptr_arg(&mut op),
                    ptr_arg(&mut rs),
                    u32_arg(&mut ms),
                    u32_arg(&mut hq),
                    u32_arg(&mut hv),
                    u32_arg(&mut qkd),
                    u32_arg(&mut vd),
                    u32_arg(&mut nh),
                    u32_arg(&mut nb),
                    f32_arg(&mut ep),
                    u32_arg(&mut gs),
                ];
                // SAFETY: `g_p`/`d_p`/`bt_p` point into `d_fused` with stride `fused_stride`.
                unsafe { k_rec.launch((hv, 1, 1), (256, 1, 1), &mut args) }.unwrap();
            }

            let got_out = download_f32(&d_out, batch_dec * o_dim);
            let got_rec = download_f32(&d_rec, init_rec.len());
            let got_ksnap = download_f32(&d_ksnap, max_snaps * init_kh.len());
            let got_rsnap = download_f32(&d_rsnap, max_snaps * init_rec.len());
            let out_d = got_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let rec_d = got_rec.iter().zip(&cpu_state.recurrent).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let ksnap2_d = got_ksnap[2 * init_kh.len()..3 * init_kh.len()]
                .iter()
                .zip(&snap2_kh)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let rsnap2_d = got_rsnap[2 * init_rec.len()..3 * init_rec.len()]
                .iter()
                .zip(&snap2_rec)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(out_d < 5e-4, "fused_gdp decode out max_diff={out_d}");
            assert!(rec_d < 5e-4, "fused_gdp decode rec max_diff={rec_d}");
            assert!(ksnap2_d < 1e-6, "fused_gdp k_conv snap[2] max_diff={ksnap2_d}");
            assert!(rsnap2_d < 5e-4, "fused_gdp rec snap[2] max_diff={rsnap2_d}");

            for b in [
                d_fused, d_qh, d_kh, d_vh, d_qcw, d_kcw, d_vcw, d_qo, d_ko, d_vo, d_qsnap, d_ksnap, d_vsnap, d_rec,
                d_rsnap, d_alog, d_dtb, d_onw, d_out,
            ] {
                dev.free(b).unwrap();
            }
        }
    }
}

#[test]
fn nemochonk_gpu_pr9_dot2_strided_moe_and_near_logits_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use dluth_kernels::blockfloat::matvec_mxfp4;
    use dluth_kernels::nemochonk::{clamped_relu2_inplace, sigmoid_score_bias_route};
    use dluth_model::inkling::sample::{Sampler, Sampling};
    use std::ffi::c_void;

    let dev = HipDevice::open(0).expect("open AMD HIP device 0");
    let module = Module::load_embedded(&dev).expect("load embedded gfx1151 HSACO");

    let ptr_arg = |p: &mut u64| -> *mut c_void { (p as *mut u64).cast() };
    let u32_arg = |v: &mut u32| -> *mut c_void { (v as *mut u32).cast() };
    let f32_arg = |v: &mut f32| -> *mut c_void { (v as *mut f32).cast() };

    let upload_f32 = |data: &[f32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u16 = |data: &[u16]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 2).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u32 = |data: &[u32]| -> dluth_core::Buffer {
        let buf = dev.alloc(data.len() * 4).unwrap();
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };
    let download_u16 = |buf: &dluth_core::Buffer, n: usize| -> Vec<u16> {
        let mut bytes = vec![0u8; n * 2];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect()
    };
    let download_u32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<u32> {
        let mut bytes = vec![0u8; n * 4];
        dev.download(buf, &mut bytes).unwrap();
        bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect()
    };

    let mut seed: u64 = 0x9999_1151_ABCD_1234u64;
    let mut next_f32 = |scale: f32| -> f32 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((seed >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // 1. Hardware `v_dot2_f32_bf16` Q8 (`b8`, `b16`) and BF16 (`b16`) single-pass decode/verify
    //    kernels (both unrotated and K-rotated weights, with and without `clamped_relu2`) vs CPU.
    {
        let (rows, cols, clamp) = (73usize, 4096usize, 15.0f32);
        let w_bf16: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(next_f32(0.35))).collect();
        let d_w = upload_u16(&w_bf16);
        let d_w_rot = upload_u16(&w_bf16);
        let d_q8c = dev.alloc(rows * cols).unwrap();
        let d_q8s = dev.alloc(rows * (cols / 32) * 4).unwrap();
        let d_q8c_rot = dev.alloc(rows * cols).unwrap();
        let d_q8s_rot = dev.alloc(rows * (cols / 32) * 4).unwrap();

        let k_q8_quant = module.kernel("nemochonk_quantize_bf16_to_q8").unwrap();
        let k_rot = module.kernel("nemochonk_rotate_rows_in_place").unwrap();
        let k_q8_d8 = module.kernel("nemochonk_matmul_q8_dot2_b8").unwrap();
        let k_q8_d12 = module.kernel("nemochonk_matmul_q8_dot2_b12").unwrap();
        let k_q8_d16 = module.kernel("nemochonk_matmul_q8_dot2_b16").unwrap();
        let k_bf16_d12 = module.kernel("nemochonk_matmul_bf16_dot2_b12").unwrap();
        let k_bf16_d16 = module.kernel("nemochonk_matmul_bf16_dot2_b16").unwrap();

        {
            let mut sp = d_w.handle;
            let mut cp = d_q8c.handle;
            let mut scp = d_q8s.handle;
            let mut r = rows as u32;
            let mut c = cols as u32;
            let mut args = [ptr_arg(&mut sp), ptr_arg(&mut cp), ptr_arg(&mut scp), u32_arg(&mut r), u32_arg(&mut c)];
            // SAFETY: Q8 buffers hold `rows * cols` codes and `rows * cols/32` scales.
            unsafe { k_q8_quant.launch((r, ((cols / 32) as u32).div_ceil(8), 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let mut q8_codes = vec![0u8; rows * cols];
        dev.download(&d_q8c, &mut q8_codes).unwrap();
        let q8_scales = download_f32(&d_q8s, rows * (cols / 32));
        dev.copy_dto_d(&d_q8c_rot, 0, &d_q8c, 0, rows * cols).unwrap();
        dev.copy_dto_d(&d_q8s_rot, 0, &d_q8s, 0, rows * (cols / 32) * 4).unwrap();
        for (buf, rb, ub) in
            [(&d_w_rot, cols * 2, 128usize), (&d_q8c_rot, cols, 64usize), (&d_q8s_rot, (cols / 32) * 4, 8usize)]
        {
            let mut ptr = buf.handle;
            let mut tr = rows as u32;
            let mut rpm = rows as u32;
            let mut rb_u = rb as u32;
            let mut ub_u = ub as u32;
            let mut args =
                [ptr_arg(&mut ptr), u32_arg(&mut tr), u32_arg(&mut rpm), u32_arg(&mut rb_u), u32_arg(&mut ub_u)];
            // SAFETY: each row has `rb` bytes, multiple of `ub`.
            unsafe { k_rot.launch((tr, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        for (batch, w_rot, relu2) in [(6usize, false, false), (12, true, true), (16, false, true)] {
            let x_bf16: Vec<u16> = (0..batch * cols).map(|_| f32_to_bf16(next_f32(0.4))).collect();
            let d_x = upload_u16(&x_bf16);
            let d_out = dev.alloc(batch * rows * 4).unwrap();
            let mut ref_out = vec![0.0f32; batch * rows];
            let mut ref_q8_out = vec![0.0f32; batch * rows];
            for b in 0..batch {
                let mut row_v = vec![0.0f32; rows];
                let mut row_q8 = vec![0.0f32; rows];
                for r in 0..rows {
                    let mut sum = 0.0f32;
                    let mut sum_q8 = 0.0f32;
                    for c in 0..cols {
                        let xv = bf16_to_f32(x_bf16[b * cols + c]);
                        sum += xv * bf16_to_f32(w_bf16[r * cols + c]);
                        let qv = (q8_codes[r * cols + c] as i8 as f32) * q8_scales[r * (cols / 32) + (c / 32)];
                        sum_q8 += xv * bf16_to_f32(f32_to_bf16(qv));
                    }
                    row_v[r] = sum;
                    row_q8[r] = sum_q8;
                }
                if relu2 {
                    clamped_relu2_inplace(&mut row_v, clamp);
                    clamped_relu2_inplace(&mut row_q8, clamp);
                }
                ref_out[b * rows..(b + 1) * rows].copy_from_slice(&row_v);
                ref_q8_out[b * rows..(b + 1) * rows].copy_from_slice(&row_q8);
            }

            // Q8 dot2 (`b8` for 6, `b16` for 12 and 16)
            {
                let mut cp = if w_rot { d_q8c_rot.handle } else { d_q8c.handle };
                let mut scp = if w_rot { d_q8s_rot.handle } else { d_q8s.handle };
                let mut xp = d_x.handle;
                let mut op = d_out.handle;
                let mut r = rows as u32;
                let mut c = cols as u32;
                let mut nb = batch as u32;
                let mut fl = u32::from(relu2) | (u32::from(w_rot) << 1);
                let mut cl = clamp;
                let mut args = [
                    ptr_arg(&mut cp),
                    ptr_arg(&mut scp),
                    ptr_arg(&mut xp),
                    ptr_arg(&mut op),
                    u32_arg(&mut r),
                    u32_arg(&mut c),
                    u32_arg(&mut nb),
                    u32_arg(&mut fl),
                    f32_arg(&mut cl),
                ];
                let kern = if batch <= 8 {
                    &k_q8_d8
                } else if batch <= 12 {
                    &k_q8_d12
                } else {
                    &k_q8_d16
                };
                // SAFETY: `cols % 32 == 0`, Q8 weights and `d_x`/`d_out` match `rows`, `cols`, `batch`.
                unsafe { kern.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.unwrap();
                let got = download_f32(&d_out, batch * rows);
                let max_d = got.iter().zip(&ref_q8_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_d < 1e-2, "q8_dot2 (B={batch}, rot={w_rot}, relu={relu2}) max_diff={max_d}");
            }

            // BF16 dot2 (`b16` for 12 and 16)
            if batch >= 9 {
                let mut wp = if w_rot { d_w_rot.handle } else { d_w.handle };
                let mut xp = d_x.handle;
                let mut op = d_out.handle;
                let mut r = rows as u32;
                let mut c = cols as u32;
                let mut nb = batch as u32;
                let mut fl = u32::from(relu2) | (u32::from(w_rot) << 1);
                let mut cl = clamp;
                let mut args = [
                    ptr_arg(&mut wp),
                    ptr_arg(&mut xp),
                    ptr_arg(&mut op),
                    u32_arg(&mut r),
                    u32_arg(&mut c),
                    u32_arg(&mut nb),
                    u32_arg(&mut fl),
                    f32_arg(&mut cl),
                ];
                let kern = if batch <= 12 { &k_bf16_d12 } else { &k_bf16_d16 };
                // SAFETY: `cols % 32 == 0`, BF16 weights and `d_x`/`d_out` match `rows`, `cols`, `batch`.
                unsafe { kern.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.unwrap();
                let got = download_f32(&d_out, batch * rows);
                let max_d = got.iter().zip(&ref_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_d < 5e-3, "bf16_dot2_b16 (B={batch}, rot={w_rot}, relu={relu2}) max_diff={max_d}");
            }
            dev.free(d_x).unwrap();
            dev.free(d_out).unwrap();
        }
        for b in [d_w, d_w_rot, d_q8c, d_q8s, d_q8c_rot, d_q8s_rot] {
            dev.free(b).unwrap();
        }
    }

    // 2. Zero-deinterleave MoE: strided `nemochonk_sigmoid_score_bias_route_batch`,
    //    `nemochonk_f32_to_bf16_strided`, and strided `nemochonk_moe_mxfp4_grouped_8l` reading directly
    //    from fused `[router_logits (ne) | latent (lat)]` vs CPU oracle.
    {
        let (batch, ne, top_k, lat, hid, scale, clamp) = (5usize, 16usize, 4usize, 256usize, 64usize, 1.5f32, 16.0f32);
        let gd_rows = ne + lat;
        let fused: Vec<f32> = (0..batch * gd_rows).map(|_| next_f32(0.8)).collect();
        let biases: Vec<f32> = (0..ne).map(|_| next_f32(0.2)).collect();
        let w1_codes: Vec<u8> =
            (0..ne * hid * (lat / 2)).map(|i| (((i * 23 + 5) & 0xF) | (((i * 11 + 9) & 0xF) << 4)) as u8).collect();
        let w1_scales: Vec<u8> = (0..ne * hid * (lat / 32)).map(|i| 122u8 + (i % 4) as u8).collect();

        let d_fused = upload_f32(&fused);
        let d_bias = upload_f32(&biases);
        let d_ids = dev.alloc(batch * top_k * 4).unwrap();
        let d_ws = dev.alloc(batch * top_k * 4).unwrap();
        let d_lat_bf16 = dev.alloc(batch * lat * 2).unwrap();
        let d_w1c = dev.alloc(w1_codes.len()).unwrap();
        dev.upload(&d_w1c, &w1_codes).unwrap();
        let d_w1s = dev.alloc(w1_scales.len()).unwrap();
        dev.upload(&d_w1s, &w1_scales).unwrap();
        let d_off = dev.alloc((ne + 1) * 4).unwrap();
        let d_ss = dev.alloc(batch * top_k * 4).unwrap();
        let d_act = dev.alloc(ne * 4).unwrap();
        let d_nact = dev.alloc(4).unwrap();
        let d_teid = dev.alloc(batch * top_k * 4).unwrap();
        let d_tstart = dev.alloc(batch * top_k * 4).unwrap();
        let d_tcnt = dev.alloc(batch * top_k * 4).unwrap();
        let d_nt = dev.alloc(4).unwrap();
        let d_out = dev.alloc(batch * top_k * hid * 4).unwrap();

        let k_route = module.kernel("nemochonk_sigmoid_score_bias_route_batch").unwrap();
        let k_strided_bf16 = module.kernel("nemochonk_f32_to_bf16_strided").unwrap();
        let k_grp = module.kernel("nemochonk_moe_group_slots").unwrap();
        let k_8l = module.kernel("nemochonk_moe_mxfp4_grouped_8l").unwrap();

        {
            let mut rl = d_fused.handle;
            let mut rb = d_bias.handle;
            let mut ids = d_ids.handle;
            let mut ws = d_ws.handle;
            let mut b = batch as u32;
            let mut ne_p = (ne as u32) | ((gd_rows as u32) << 16);
            let mut tk = top_k as u32;
            let mut rs = scale;
            let mut args = [
                ptr_arg(&mut rl),
                ptr_arg(&mut rb),
                ptr_arg(&mut ids),
                ptr_arg(&mut ws),
                u32_arg(&mut b),
                u32_arg(&mut ne_p),
                u32_arg(&mut tk),
                f32_arg(&mut rs),
            ];
            // SAFETY: strided router logits read `ne` entries every `gd_rows` floats.
            unsafe { k_route.launch((b, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut sp = d_fused.handle + (ne * 4) as u64;
            let mut dp = d_lat_bf16.handle;
            let mut nb = batch as u32;
            let mut c = lat as u32;
            let mut st = gd_rows as u32;
            let mut args = [ptr_arg(&mut sp), ptr_arg(&mut dp), u32_arg(&mut nb), u32_arg(&mut c), u32_arg(&mut st)];
            let total_v8 = (batch * (lat / 8)) as u32;
            // SAFETY: `lat % 8 == 0`, source slice sits at offset `ne` inside `d_fused`.
            unsafe { k_strided_bf16.launch((total_v8.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut ids = d_ids.handle;
            let mut off = d_off.handle;
            let mut ss = d_ss.handle;
            let mut act = d_act.handle;
            let mut nact = d_nact.handle;
            let mut teid = d_teid.handle;
            let mut tstart = d_tstart.handle;
            let mut tcnt = d_tcnt.handle;
            let mut nt = d_nt.handle;
            let mut ts = (batch * top_k) as u32;
            let mut ne_u = ne as u32;
            let mut tm = 0u32;
            let mut args = [
                ptr_arg(&mut ids),
                ptr_arg(&mut off),
                ptr_arg(&mut ss),
                ptr_arg(&mut act),
                ptr_arg(&mut nact),
                ptr_arg(&mut teid),
                ptr_arg(&mut tstart),
                ptr_arg(&mut tcnt),
                ptr_arg(&mut nt),
                u32_arg(&mut ts),
                u32_arg(&mut ne_u),
                u32_arg(&mut tm),
            ];
            // SAFETY: grouping scratch matches `ne` and `batch * top_k`.
            unsafe { k_grp.launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        {
            let mut c = d_w1c.handle;
            let mut s = d_w1s.handle;
            let mut act = d_act.handle;
            let mut nact = d_nact.handle;
            let mut off = d_off.handle;
            let mut ss = d_ss.handle;
            let mut x = d_fused.handle + (ne * 4) as u64;
            let mut out = d_out.handle;
            let mut r = hid as u32;
            let mut cl_u = lat as u32;
            let mut tk = top_k as u32;
            let mut ps = (gd_rows as u32) << 16;
            let mut relu = 1u32;
            let mut cl = clamp;
            let mut args = [
                ptr_arg(&mut c),
                ptr_arg(&mut s),
                ptr_arg(&mut act),
                ptr_arg(&mut nact),
                ptr_arg(&mut off),
                ptr_arg(&mut ss),
                ptr_arg(&mut x),
                ptr_arg(&mut out),
                u32_arg(&mut r),
                u32_arg(&mut cl_u),
                u32_arg(&mut tk),
                u32_arg(&mut ps),
                u32_arg(&mut relu),
                f32_arg(&mut cl),
            ];
            // SAFETY: strided `x` reads `lat` floats per batch row with stride `gd_rows`.
            unsafe { k_8l.launch((r.div_ceil(16), ne as u32, 1), (128, 1, 1), &mut args) }.unwrap();
        }

        let got_ids = download_u32(&d_ids, batch * top_k);
        let got_ws = download_f32(&d_ws, batch * top_k);
        let got_bf16 = download_u16(&d_lat_bf16, batch * lat);
        let got_out = download_f32(&d_out, batch * top_k * hid);
        let mut ref_hid = vec![0.0f32; hid];
        for b in 0..batch {
            let row = &fused[b * gd_rows..(b + 1) * gd_rows];
            let routed = sigmoid_score_bias_route(&row[..ne], &biases, top_k, scale);
            for (k, &(eid, rw)) in routed.iter().enumerate() {
                assert_eq!(got_ids[b * top_k + k] as usize, eid, "strided route id mismatch b={b} k={k}");
                assert!((got_ws[b * top_k + k] - rw).abs() < 1e-5, "strided route weight mismatch");
                let wc = &w1_codes[eid * hid * (lat / 2)..(eid + 1) * hid * (lat / 2)];
                let ws = &w1_scales[eid * hid * (lat / 32)..(eid + 1) * hid * (lat / 32)];
                matvec_mxfp4(wc, ws, hid, lat, &row[ne..], &mut ref_hid);
                clamped_relu2_inplace(&mut ref_hid, clamp);
                let slot = b * top_k + k;
                let d = got_out[slot * hid..(slot + 1) * hid]
                    .iter()
                    .zip(&ref_hid)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                assert!(d < 1e-4, "strided moe_8l slot={slot} max_diff={d}");
            }
            for i in 0..lat {
                assert_eq!(got_bf16[b * lat + i], f32_to_bf16(row[ne + i]), "f32_to_bf16_strided mismatch");
            }
        }
        for b in [
            d_fused, d_bias, d_ids, d_ws, d_lat_bf16, d_w1c, d_w1s, d_off, d_ss, d_act, d_nact, d_teid, d_tstart,
            d_tcnt, d_nt, d_out,
        ] {
            dev.free(b).unwrap();
        }
    }

    // 3. Device-side near-best candidate filter (`nemochonk_filter_near_logits`) + `Sampler::pick_from_top`
    //    matches full-vocabulary `Sampler::pick` bit-for-bit across `batch = 4`, `vocab = 4096`.
    {
        let (batch, vocab, num_parts, cap) = (4usize, 4096usize, 64usize, 2048usize);
        let mut logits = vec![-25.0f32; batch * vocab];
        for b in 0..batch {
            for i in 0..vocab {
                logits[b * vocab + i] = -30.0 + next_f32(6.0);
            }
            // Plant 15 high-probability candidates across the vocabulary including ties.
            for j in 0..15 {
                let id = (b * 97 + j * 251) % vocab;
                logits[b * vocab + id] = 4.0 - (j as f32) * 0.4;
            }
        }
        let d_logits = upload_f32(&logits);
        let d_pv = dev.alloc(batch * num_parts * 4).unwrap();
        let d_pi = dev.alloc(batch * num_parts * 4).unwrap();
        let d_pairs = dev.alloc(batch * cap * 8).unwrap();
        let d_counts = upload_u32(&vec![0u32; batch]);

        let k_part = module.kernel("nemochonk_argmax_part").unwrap();
        let k_filter = module.kernel("nemochonk_filter_near_logits").unwrap();

        {
            let mut lp = d_logits.handle;
            let mut pv = d_pv.handle;
            let mut pi = d_pi.handle;
            let mut b = batch as u32;
            let mut v = vocab as u32;
            let mut args = [ptr_arg(&mut lp), ptr_arg(&mut pv), ptr_arg(&mut pi), u32_arg(&mut b), u32_arg(&mut v)];
            // SAFETY: partial argmax buffers hold `batch * num_parts`.
            unsafe { k_part.launch((num_parts as u32, b, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let sampling = Sampling { temperature: 0.7, top_p: 0.95, top_k: 0, presence_penalty: 0.0, seed: 42 };
        let mut s_full = Sampler::new(sampling);
        let mut s_near = Sampler::new(sampling);
        let delta = s_near.near_reach_delta().expect("temp > 0 and penalty == 0");
        {
            let mut lp = d_logits.handle;
            let mut pv = d_pv.handle;
            let mut op = d_pairs.handle;
            let mut oc = d_counts.handle;
            let mut b = batch as u32;
            let mut v = vocab as u32;
            let mut np = num_parts as u32;
            let mut dl = delta;
            let mut cp = cap as u32;
            let mut args = [
                ptr_arg(&mut lp),
                ptr_arg(&mut pv),
                ptr_arg(&mut op),
                ptr_arg(&mut oc),
                u32_arg(&mut b),
                u32_arg(&mut v),
                u32_arg(&mut np),
                f32_arg(&mut dl),
                u32_arg(&mut cp),
            ];
            // SAFETY: `d_pairs` holds `batch * cap` uint2s, `d_counts` holds `batch` u32s.
            unsafe { k_filter.launch((64, b, 1), (256, 1, 1), &mut args) }.unwrap();
        }
        let counts = download_u32(&d_counts, batch);
        for b in 0..batch {
            let cnt = counts[b] as usize;
            assert!(cnt >= 15 && cnt <= cap, "filter_near_logits row {b} unexpected count {cnt}");
            let mut bytes = vec![0u8; cnt * 8];
            dev.download_at(&d_pairs, b * cap * 8, &mut bytes).unwrap();
            let pairs: Vec<(u32, f32)> = bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| (u32::from_le_bytes([c[0], c[1], c[2], c[3]]), f32::from_le_bytes([c[4], c[5], c[6], c[7]])))
                .collect();
            let want = s_full.pick(&logits[b * vocab..(b + 1) * vocab]);
            let got = s_near.pick_from_top(&pairs);
            assert_eq!(got, want, "filter_near_logits + pick_from_top diverged from full pick on row {b}");
        }
        for b in [d_logits, d_pv, d_pi, d_pairs, d_counts] {
            dev.free(b).unwrap();
        }
    }
}

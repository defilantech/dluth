//! GPU oracle tests for `DeepseekV41Cuda` against the CPU reference and PyTorch golden fixture.

use dluth_core::Backend;
use dluth_cuda::deepseek_v41::{estimate_device_bytes, DeepseekV41Cuda};
use dluth_cuda::{CudaDevice, Module};
use dluth_kernels::deepseek_attn;
use dluth_model::comm::{Comm, InProcessComm};
use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu, DeepseekV41Model, EngramOpts};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

#[test]
fn tiny_deepseek_v41_cuda_matches_cpu_oracle_and_golden() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    assert!(estimate_device_bytes(&cfg, 64, 1) > 0);

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let mut gpu = DeepseekV41Cuda::load(&dev, &module, &dir, cfg.clone(), &weights, &tok, 64).unwrap();
    let mut cpu = DeepseekV41Cpu::new(cfg, &weights, &tok, 64).unwrap();

    let mut gpu_logits = Vec::new();
    let mut cpu_logits = Vec::new();
    for &tid in &prompt {
        gpu_logits = gpu.step(tid).unwrap();
        cpu_logits = cpu.step(tid).unwrap();
    }

    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&gpu_logits);
        let cpu_lp = log_softmax(&cpu_logits);
        let max_vs_cpu = lp.iter().zip(&cpu_lp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_vs_cpu <= 5e-4, "step {step_idx}: GPU vs CPU max logprob diff {max_vs_cpu}");

        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "step {step_idx}: top token mismatch");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(diff <= 5e-4, "step {step_idx} token {id}: diff {diff}");
        }

        if step_idx + 1 < steps.len() {
            gpu_logits = gpu.step(want_tok).unwrap();
            cpu_logits = cpu.step(want_tok).unwrap();
        }
    }

    // Verify lossless GPU snapshot / restore roundtrip.
    let snap = gpu.snapshot().unwrap();
    gpu.reset();
    gpu.restore(&snap).unwrap();
    let a = gpu.step(1).unwrap();
    let b = cpu.step(1).unwrap();
    let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(diff <= 5e-4, "post-restore GPU vs CPU logit diff {diff}");

    // Verify batched `prefill_tokens` (including multi-chunk `compute_logits=false` + `true`)
    // produces identical logits AND KV/compressor/Engram state to token-by-token `step()`.
    gpu.reset();
    cpu.reset();
    let mid = prompt.len() / 2;
    let empty = gpu.prefill_tokens(&prompt[..mid], false).unwrap();
    assert!(empty.is_empty());
    let mut batch_logits = gpu.prefill_tokens(&prompt[mid..], true).unwrap();
    let mut cpu_ref = Vec::new();
    for &tid in &prompt {
        cpu_ref = cpu.step(tid).unwrap();
    }
    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&batch_logits);
        let cpu_lp = log_softmax(&cpu_ref);
        let max_diff = lp.iter().zip(&cpu_lp).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff <= 5e-4, "batched prefill step {step_idx}: GPU vs CPU max logprob diff {max_diff}");
        if step_idx + 1 < steps.len() {
            let want_tok = step["token"].as_u64().unwrap() as u32;
            batch_logits = gpu.step(want_tok).unwrap();
            cpu_ref = cpu.step(want_tok).unwrap();
        }
    }
}

#[test]
fn tiny_deepseek_v41_cuda_three_threads_ep3_matches_golden() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let group = InProcessComm::new_group(3).unwrap();
    let rank_logits: Vec<Vec<Vec<f32>>> = std::thread::scope(|s| {
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let dir = &dir;
                let cfg = cfg.clone();
                let weights = &weights;
                let tok = &tok;
                let prompt = &prompt;
                s.spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut gpu = DeepseekV41Cuda::load_with_comm(
                        &dev,
                        &module,
                        dir,
                        cfg,
                        weights,
                        tok,
                        64,
                        comm_dyn,
                        EngramOpts::default(),
                    )
                    .unwrap();
                    let mut out = Vec::with_capacity(steps.len());
                    let mut logits = gpu.prefill_tokens(prompt, true).unwrap();
                    for (step_idx, step) in steps.iter().enumerate() {
                        out.push(logits.clone());
                        if step_idx + 1 < steps.len() {
                            let want_tok = step["token"].as_u64().unwrap() as u32;
                            logits = gpu.step(want_tok).unwrap();
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert_eq!(rank_logits[0], rank_logits[1]);
    assert_eq!(rank_logits[0], rank_logits[2]);
    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&rank_logits[0][step_idx]);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "GPU EP=3 step {step_idx}: top token mismatch");
    }
}

#[test]
fn gpu_indexer_and_radix_topk_match_cpu_oracle() {
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let k_scores = module.kernel("ds_indexer_scores").unwrap();
    let k_cands = module.kernel("ds_select_candidate_blocks").unwrap();
    let k_topk = module.kernel("ds_select_topk_compressed").unwrap();

    let ih = 32usize;
    let idim = 128usize;
    let comp_len = 1024usize;
    let block_size = 32usize;
    let topk_blocks = 8usize;
    let topk = 256usize;
    let offset = 2048usize;

    // Deliberately include ties, negative scores, and varying magnitudes across heads.
    let iq: Vec<f32> = (0..ih * idim).map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.05).collect();
    let ik: Vec<f32> = (0..comp_len * idim)
        .map(|i| {
            let slot = i / idim;
            let d = i % idim;
            // Force exact duplicate keys every 17 slots to exercise radix tie-breaking!
            let key_group = slot % 17;
            (((key_group * 13 + d * 3) % 23) as f32 - 11.0) * 0.04
        })
        .collect();
    let iw: Vec<f32> = (0..ih).map(|h| if h % 3 == 0 { -0.2 } else { 0.15 + (h as f32) * 0.01 }).collect();

    let mut cpu_scores = vec![0.0f32; comp_len];
    deepseek_attn::indexer_scores(&iq, &ik, &iw, ih, idim, comp_len, &mut cpu_scores);

    let as_bytes = |s: &[f32]| -> &[u8] {
        // SAFETY: `f32` has no padding bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    };
    let d_iq = dev.alloc(iq.len() * 4).unwrap();
    let d_ik = dev.alloc(ik.len() * 4).unwrap();
    let d_iw = dev.alloc(iw.len() * 4).unwrap();
    let d_scores = dev.alloc(comp_len * 4).unwrap();
    let d_bscores = dev.alloc(comp_len * 4).unwrap();
    let d_cmask = dev.alloc(comp_len).unwrap();
    let d_out = dev.alloc(topk * 4).unwrap();
    dev.upload(&d_iq, as_bytes(&iq)).unwrap();
    dev.upload(&d_ik, as_bytes(&ik)).unwrap();
    dev.upload(&d_iw, as_bytes(&iw)).unwrap();

    {
        let mut p_iq = d_iq.handle;
        let mut p_ik = d_ik.handle;
        let mut p_iw = d_iw.handle;
        let mut p_cm = 0u64;
        let mut p_sc = d_scores.handle;
        let mut ihu = ih as u32;
        let mut idu = idim as u32;
        let mut clu = comp_len as u32;
        let mut args: [*mut c_void; 8] = [
            &mut p_iq as *mut _ as *mut c_void,
            &mut p_ik as *mut _ as *mut c_void,
            &mut p_iw as *mut _ as *mut c_void,
            &mut p_cm as *mut _ as *mut c_void,
            &mut p_sc as *mut _ as *mut c_void,
            &mut ihu as *mut _ as *mut c_void,
            &mut idu as *mut _ as *mut c_void,
            &mut clu as *mut _ as *mut c_void,
        ];
        // SAFETY: test buffers match `[ih, idim]`, `[comp_len, idim]`, `[ih]`, `[comp_len]`.
        unsafe { k_scores.launch((clu.div_ceil(8), 1, 1), (32, 8, 1), &mut args) }.unwrap();
    }

    let mut gpu_scores_b = vec![0u8; comp_len * 4];
    dev.download(&d_scores, &mut gpu_scores_b).unwrap();
    let gpu_scores: Vec<f32> = gpu_scores_b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let max_score_diff = cpu_scores.iter().zip(&gpu_scores).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_score_diff < 1e-5, "ds_indexer_scores max diff {max_score_diff}");

    // Upload CPU scores so candidate-block & radix-topk tie-breaking are checked bit-for-bit identically.
    dev.upload(&d_scores, as_bytes(&cpu_scores)).unwrap();
    let cpu_cands = deepseek_attn::select_candidate_blocks(&cpu_scores, comp_len, topk_blocks, block_size);
    {
        let mut p_sc = d_scores.handle;
        let mut p_bs = d_bscores.handle;
        let mut p_cm = d_cmask.handle;
        let mut clu = comp_len as u32;
        let mut tkb = topk_blocks as u32;
        let mut bsz = block_size as u32;
        let mut args: [*mut c_void; 6] = [
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_bs as *mut _ as *mut c_void,
            &mut p_cm as *mut _ as *mut c_void,
            &mut clu as *mut _ as *mut c_void,
            &mut tkb as *mut _ as *mut c_void,
            &mut bsz as *mut _ as *mut c_void,
        ];
        // SAFETY: test buffers sized for `comp_len`.
        unsafe { k_cands.launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
    }
    let mut gpu_cands_u8 = vec![0u8; comp_len];
    dev.download(&d_cmask, &mut gpu_cands_u8).unwrap();
    let gpu_cands: Vec<bool> = gpu_cands_u8.iter().map(|&b| b != 0).collect();
    assert_eq!(gpu_cands, cpu_cands, "ds_select_candidate_blocks mismatch");

    // Check masked top-k AND unmasked top-k.
    for use_mask in [false, true] {
        let cpu_topk = deepseek_attn::select_topk_compressed(
            &cpu_scores,
            comp_len,
            use_mask.then_some(cpu_cands.as_slice()),
            topk,
            offset,
        );
        let mut p_sc = d_scores.handle;
        let mut p_cm = if use_mask { d_cmask.handle } else { 0u64 };
        let mut p_out = d_out.handle;
        let mut clu = comp_len as u32;
        let mut tku = topk as u32;
        let mut offu = offset as u32;
        let mut args: [*mut c_void; 6] = [
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_cm as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut clu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut offu as *mut _ as *mut c_void,
        ];
        // SAFETY: test buffers sized for `comp_len` and `topk`.
        unsafe { k_topk.launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        let mut gpu_out_b = vec![0u8; topk * 4];
        dev.download(&d_out, &mut gpu_out_b).unwrap();
        let gpu_topk: Vec<i32> = gpu_out_b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
        assert_eq!(gpu_topk, cpu_topk, "ds_select_topk_compressed mismatch (use_mask={use_mask})");
    }
}

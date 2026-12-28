//! GPU-vs-CPU parity tests for NemoChonk on AMD Strix Halo (`gfx1151`).
//!
//! 1. `tiny_nemochonk_gpu_matches_cpu_oracle_and_golden`: compares `HipNemoChonkOps` against
//!    `NemoChonkCpu` AND `tests/fixtures/tiny-nemochonk/golden.json` across the 6-token prompt
//!    and 6 greedy decode steps (exercising GDP Householder-3, Wide Residuals, DSA sparse
//!    selection with `seq > topk`, dense clamped squared-ReLU FFN, and MXFP4 Shortcut MoE).
//! 2. `real_nemochonk_gpu_matches_cpu_and_measures_decode` (`#[ignore]`): loads the real 95.2B
//!    checkpoint from `DLUTH_NEMOCHONK_95B` onto `gfx1151`, checks coherent reasoning/output,
//!    and prints measured prefill and decode throughput.

use dluth_hip::{HipDevice, HipNemoChonk, HipNemoChonkOps, Module};
use dluth_model::nemochonk::{
    encode_single_turn, load_config, NemoChonkCpu, NemoChonkEffort, SpecialTokenPolicy, TekkenTokenizer,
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
    let ops = HipNemoChonkOps::load(&dev, &module, cfg, &weights, 512).unwrap();
    let mut gpu = HipNemoChonk::from_ops(ops);
    eprintln!("loaded 95.2B NemoChonk onto gfx1151 in {:.2}s", t_load.elapsed().as_secs_f64());

    let prompt = encode_single_turn(&tok, "What is the capital of France?", NemoChonkEffort::Low).unwrap();
    let t_prefill = Instant::now();
    let (&last, prefix) = prompt.split_last().unwrap();
    for &tid in prefix {
        gpu.step_no_logits(tid).unwrap();
    }
    let first = gpu.ops_mut().step_greedy(last).unwrap();
    let ttft = t_prefill.elapsed().as_secs_f64();

    let mut out_ids = vec![first];
    let t_decode = Instant::now();
    let mut cur = first;
    for _ in 1..64 {
        if cur == eos {
            break;
        }
        cur = gpu.ops_mut().step_greedy(cur).unwrap();
        out_ids.push(cur);
    }
    let decode_secs = t_decode.elapsed().as_secs_f64();
    let decode_toks = out_ids.len().saturating_sub(1);
    let rendered = tok.decode(&out_ids, SpecialTokenPolicy::Keep).unwrap();
    eprintln!(
        "gfx1151 output ({} tokens, ttft={:.2}s, decode={:.2} tok/s):\n{rendered}",
        out_ids.len(),
        ttft,
        decode_toks as f64 / decode_secs.max(1e-9)
    );
    assert_eq!(out_ids[0], think_id);
    assert!(rendered.contains("Paris"), "expected Paris in GPU output: {rendered:?}");
}

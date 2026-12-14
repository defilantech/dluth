//! End-to-end golden test for the DeepSeek-V4.1-Flash CPU reference forward pass:
//! verifies both single-rank and simulated 3-rank EP=3 execution against the PyTorch reference's
//! top-5 log-probabilities and greedy tokens in `tests/fixtures/tiny-deepseek-v41/golden.json`.

use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

fn verify_run(ep_size: usize) {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();

    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let mut model = DeepseekV41Cpu::new(cfg, &weights, &tok, 64).unwrap();
    let mut logits = Vec::new();
    for &tid in &prompt {
        logits = model.step_with_ep(tid, ep_size).unwrap();
    }

    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&logits);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "ep={ep_size} step {step_idx}: top token mismatch");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(
                diff <= 5e-4,
                "ep={ep_size} step {step_idx} token {id}: logprob {} vs reference {want_lp} (diff {diff})",
                lp[id]
            );
        }

        // Feed the reference's token back so one disagreement cannot cascade.
        if step_idx + 1 < steps.len() {
            logits = model.step_with_ep(want_tok, ep_size).unwrap();
        }
    }
}

#[test]
fn tiny_deepseek_v41_cpu_matches_reference_top5_logprobs_and_tokens() {
    verify_run(1);
}

#[test]
fn tiny_deepseek_v41_ep3_matches_single_rank_and_reference() {
    verify_run(3);
}

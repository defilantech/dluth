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

#[test]
fn tiny_deepseek_v41_three_threads_in_process_ep3_matches_reference() {
    use dluth_model::comm::{Comm, InProcessComm};
    use std::sync::Arc;

    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let group = InProcessComm::new_group(3).unwrap();
    let all_rank_logits: Vec<Vec<Vec<f32>>> = std::thread::scope(|s| {
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let cfg = cfg.clone();
                let weights = &weights;
                let tok = &tok;
                let prompt = &prompt;
                s.spawn(move || {
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut model = DeepseekV41Cpu::new_with_comm(cfg, weights, tok, 64, comm_dyn).unwrap();
                    let mut out_steps = Vec::with_capacity(steps.len());
                    let mut logits = Vec::new();
                    for &tid in prompt {
                        logits = model.step(tid).unwrap();
                    }
                    for (step_idx, step) in steps.iter().enumerate() {
                        out_steps.push(logits.clone());
                        if step_idx + 1 < steps.len() {
                            let want_tok = step["token"].as_u64().unwrap() as u32;
                            logits = model.step(want_tok).unwrap();
                        }
                    }
                    out_steps
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert_eq!(all_rank_logits[0], all_rank_logits[1], "rank 0 and rank 1 logits must match bit-for-bit");
    assert_eq!(all_rank_logits[0], all_rank_logits[2], "rank 0 and rank 2 logits must match bit-for-bit");

    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&all_rank_logits[0][step_idx]);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "threaded ep=3 step {step_idx}: top token mismatch");
        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(diff <= 5e-4, "threaded ep=3 step {step_idx} token {id}: diff {diff}");
        }
    }
}

//! Real-checkpoint golden parity test for `Muse-Glimmer-1.5-30B-NVFP4`.
//!
//! Needs the checkpoint: set `DLUTH_MUSE_GLIMMER_30B` and run with `--release`.
//! Compares `MuseGlimmerCpu` against `tests/fixtures/muse-glimmer-1.5-30b-greedy.json`
//! (greedy token match and top-5 log-probabilities within tolerance).

use dluth_model::muse_glimmer::{load_config, MuseGlimmerCpu};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use std::path::Path;

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = x.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
    x.iter().map(|v| v - max - log_sum).collect()
}

fn top5(lp: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let mut ranked: Vec<(usize, f32)> = lp.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(5);
    let ids = ranked.iter().map(|&(i, _)| i as u32).collect();
    let vals = ranked.iter().map(|&(_, v)| v).collect();
    (ids, vals)
}

#[test]
fn real_muse_glimmer_matches_recorded_greedy_and_logprobs() {
    let Ok(dir) = std::env::var("DLUTH_MUSE_GLIMMER_30B") else {
        eprintln!("skip: DLUTH_MUSE_GLIMMER_30B not set");
        return;
    };
    let dir = Path::new(&dir);
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/muse-glimmer-1.5-30b-greedy.json");

    let cfg = load_config(dir).unwrap();
    let tok = Tokenizer::from_dir(dir).unwrap();
    let weights = Weights::open_dir(dir).unwrap();

    if std::env::var("DLUTH_MUSE_GLIMMER_RECORD").as_deref() == Ok("1") {
        let prompt_str = "<|begin_of_text|>The capital of Ireland is";
        let prompt_ids = tok.encode(prompt_str).unwrap();
        let n_steps = 6usize;
        let mut model = MuseGlimmerCpu::new(cfg, &weights, prompt_ids.len() + n_steps).unwrap();
        let mut logits = model.step_batch(&prompt_ids).unwrap();
        let mut generated_ids = Vec::with_capacity(n_steps);
        let mut top5_entries = Vec::with_capacity(n_steps);
        for step in 0..n_steps {
            let lp = log_softmax(&logits);
            let (ids, lps) = top5(&lp);
            let next = ids[0];
            generated_ids.push(next);
            top5_entries.push(serde_json::json!({ "ids": ids, "logprobs": lps }));
            if step + 1 < n_steps {
                logits = model.step(next).unwrap();
            }
        }
        let generated_text = tok.decode(&generated_ids);
        let doc = serde_json::json!({
            "model": "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            "reference_dtype": "f32_cpu_oracle",
            "cases": [{
                "prompt": prompt_str,
                "prompt_ids": prompt_ids,
                "generated_ids": generated_ids,
                "generated_text": generated_text,
                "top5": top5_entries,
            }]
        });
        std::fs::write(&fixture, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
        eprintln!("recorded {fixture:?}: {generated_text:?} ({generated_ids:?})");
        return;
    }

    let golden: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fixture).expect("the recorded fixture is committed")).unwrap();
    assert_eq!(golden["reference_dtype"], "f32_cpu_oracle");
    let tol = 1e-4f32;

    let cases = golden["cases"].as_array().expect("cases");
    assert!(!cases.is_empty());
    for case in cases {
        let prompt: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
        let want: Vec<u32> = serde_json::from_value(case["generated_ids"].clone()).unwrap();
        let mut model = MuseGlimmerCpu::new(cfg.clone(), &weights, prompt.len() + want.len()).unwrap();
        let mut logits = model.step_batch(&prompt).unwrap();
        let mut max_diff = 0.0f32;
        for (step, &expected) in want.iter().enumerate() {
            let lp = log_softmax(&logits);
            let got = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
            assert_eq!(got, expected, "{}: step {step} chose {got} instead of {expected}", case["prompt"]);
            let ids: Vec<u32> = serde_json::from_value(case["top5"][step]["ids"].clone()).unwrap();
            let lps: Vec<f32> = serde_json::from_value(case["top5"][step]["logprobs"].clone()).unwrap();
            for (&id, &want_lp) in ids.iter().zip(&lps) {
                let diff = (lp[id as usize] - want_lp).abs();
                assert!(
                    diff <= tol,
                    "{}: step {step} token {id} logprob {} vs {want_lp} (diff {diff})",
                    case["prompt"],
                    lp[id as usize]
                );
                max_diff = max_diff.max(diff);
            }
            if step + 1 < want.len() {
                logits = model.step(expected).unwrap();
            }
        }
        eprintln!("{}: {} tokens matched within {max_diff} (bar {tol})", case["prompt"], want.len());
    }
}

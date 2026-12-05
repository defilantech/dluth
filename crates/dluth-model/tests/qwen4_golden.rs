//! The recorded BF16 reference run of the real Qwen4-35B-A3B checkpoint.
//! Needs the checkpoint: set DLUTH_QWEN4_35B_A3B and run with --release.

use dluth_model::qwen4::{load_config, Qwen4Cpu};
use dluth_model::weights::Weights;
use std::path::Path;

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = x.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
    x.iter().map(|v| v - max - log_sum).collect()
}

fn argmax(x: &[f32]) -> u32 {
    (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() as u32
}

#[test]
fn real_qwen4_matches_recorded_greedy_and_logprobs() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B not set");
        return;
    };
    let dir = Path::new(&dir);
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qwen4-35b-a3b-greedy.json");
    let golden: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&fixture).expect("the recorded fixture is committed")).unwrap();
    assert_eq!(golden["reference_dtype"], "bfloat16");
    // BF16 rounds every intermediate, so the reference disagrees with itself between a
    // whole-sequence pass and its own decode path: 0.072 on the chosen token, and 1.5 on
    // the tail candidates, whose log-probabilities are -3 to -8. Only the chosen token is
    // compared, at four times the reference's own difference from itself.
    let noise = golden["reference_self_check"]["top1"].as_f64().unwrap() as f32;
    assert!(
        noise > 0.0 && noise <= 0.25,
        "the BF16 reference moves by {noise} on the chosen token; the bar would prove nothing"
    );
    let tol = 0.005f32.max(4.0 * noise);

    let weights = Weights::open_dir(dir).unwrap();
    let cases = golden["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 1);
    for case in cases {
        let mut max_diff = 0.0f32;
        let prompt: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
        let want: Vec<u32> = serde_json::from_value(case["generated_ids"].clone()).unwrap();
        let mut model = Qwen4Cpu::new(load_config(dir).unwrap(), &weights, prompt.len() + want.len()).unwrap();
        let mut pos = 0;
        let mut logits = Vec::new();
        for &token in &prompt {
            logits = model.forward_token(token, pos).unwrap();
            pos += 1;
        }
        for (step, &expected) in want.iter().enumerate() {
            let ours = log_softmax(&logits);
            let recorded_id: u32 = serde_json::from_value(case["top5"][step]["ids"][0].clone()).unwrap();
            assert_eq!(recorded_id, expected, "{}: fixture is inconsistent at step {step}", case["prompt"]);
            let recorded: f32 = serde_json::from_value(case["top5"][step]["logprobs"][0].clone()).unwrap();
            assert_eq!(argmax(&ours), expected, "{}: step {step} chose a different token", case["prompt"]);
            let diff = (ours[expected as usize] - recorded).abs();
            assert!(
                diff < tol,
                "{}: step {step} log-probability {} vs reference {recorded}",
                case["prompt"],
                ours[expected as usize]
            );
            max_diff = max_diff.max(diff);
            if step + 1 < want.len() {
                logits = model.forward_token(expected, pos).unwrap();
                pos += 1;
            }
        }
        eprintln!("{}: {} tokens matched within {max_diff} (bar {tol})", case["prompt"], want.len());
    }
}

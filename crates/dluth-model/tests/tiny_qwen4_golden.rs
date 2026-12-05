//! The Qwen4 forward pass against the reference implementation on the committed tiny
//! fixture, so this check runs everywhere, including CI.

mod common;

use dluth_model::error::ModelError;
use dluth_model::qwen4::{load_config, Qwen4Config, Qwen4Cpu};
use dluth_model::weights::Weights;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4")
}

fn golden() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../tests/fixtures/tiny-qwen4/golden.json")).unwrap()
}

fn open() -> (Weights, Qwen4Config) {
    let dir = fixture();
    (Weights::open_dir(&dir).unwrap(), load_config(&dir).unwrap())
}

fn prompt_ids(golden: &serde_json::Value) -> Vec<u32> {
    serde_json::from_value(golden["model"]["cases"][0]["prompt_ids"].clone()).unwrap()
}

fn capacity_message<T: std::fmt::Debug>(r: Result<T, ModelError>) -> String {
    match r {
        Err(ModelError::Capacity(m)) => m,
        other => panic!("expected Capacity, got {other:?}"),
    }
}

#[test]
fn tiny_qwen4_matches_reference_greedy_and_logprobs() {
    let golden = golden();
    let model = &golden["model"];
    // The recording is f32, so the reference's own two ways of computing the same
    // sequence should agree almost exactly. Four times that, never below 1e-4, is the bar.
    let noise = model["reference_self_difference"].as_f64().unwrap() as f32;
    assert!(noise <= 2.5e-5, "the reference differs from itself by {noise}");
    let tol = 1e-4f32.max(4.0 * noise);
    let (weights, cfg) = open();
    let cases = model["cases"].as_array().expect("cases");
    assert_eq!(cases.len(), 1);
    for case in cases {
        let mut model = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
        let report = common::check_case(&mut |token, pos| model.forward_token(token, pos).unwrap(), case, tol);
        eprintln!("golden {}: {report:?}", case["prompt"]);
        assert_eq!(report.tokens_checked, 8, "tie at {:?}", report.tie_at);
        assert_eq!(report.tie_at, None);
    }
}

#[test]
fn feed_matches_token_by_token() {
    let golden = golden();
    let ids = prompt_ids(&golden);
    let (weights, cfg) = open();
    let mut fed = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    fed.feed(&ids, 0).unwrap();
    assert_eq!(fed.next_position(), ids.len());
    let after_feed = fed.next_scores().unwrap();

    // A second batch that continues the sequence must compute the same thing.
    let cut = ids.len() / 2;
    let mut split = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    split.feed(&ids[..cut], 0).unwrap();
    split.feed(&ids[cut..], cut).unwrap();
    assert_eq!(split.next_position(), ids.len());
    assert_eq!(split.next_scores().unwrap(), after_feed, "a continuation batch must match one batch");

    let mut stepped = Qwen4Cpu::new(cfg, &weights, 64).unwrap();
    let mut after_step = Vec::new();
    for (pos, &token) in ids.iter().enumerate() {
        after_step = stepped.forward_token(token, pos).unwrap();
    }
    assert_eq!(after_feed, after_step, "a batch must compute what token-by-token computes");
}

#[test]
fn reset_makes_a_second_run_identical() {
    let golden = golden();
    let ids = prompt_ids(&golden);
    let (weights, cfg) = open();
    let mut model = Qwen4Cpu::new(cfg, &weights, 64).unwrap();
    let mut first = Vec::new();
    for (pos, &token) in ids.iter().enumerate() {
        first = model.forward_token(token, pos).unwrap();
    }
    model.reset().unwrap();
    assert_eq!(model.next_position(), 0);
    let mut second = Vec::new();
    for (pos, &token) in ids.iter().enumerate() {
        second = model.forward_token(token, pos).unwrap();
    }
    assert_eq!(first, second, "reset must clear GDN, QSA, PLE and the token history");
}

#[test]
fn capacity_is_refused_before_computing() {
    let (weights, cfg) = open();
    let limit = cfg.max_position_embeddings;
    let s = capacity_message(Qwen4Cpu::new(cfg.clone(), &weights, 0).map(|_| ()));
    assert!(s.contains('0') && s.contains(&limit.to_string()), "{s}");
    let over = limit + 1;
    let s = capacity_message(Qwen4Cpu::new(cfg.clone(), &weights, over).map(|_| ()));
    assert!(s.contains(&over.to_string()) && s.contains(&limit.to_string()), "{s}");

    let mut model = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    let s = capacity_message(model.forward_token(3, 64));
    assert!(s.contains("64") && s.contains("position"), "{s}");
    // Skipping ahead would attend over state that was never written.
    let s = capacity_message(model.forward_token(3, 2));
    assert!(s.contains('2') && s.contains("position"), "{s}");

    let long = vec![3u32; 60];
    let s = capacity_message(model.generate_greedy_with(&long, 8, 10_000, |_| {}));
    assert!(s.contains("exceeds"), "{s}");
    assert!(matches!(model.feed(&[], 0), Err(ModelError::Capacity(_))));

    let mut fresh = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    let s = capacity_message(fresh.next_scores());
    assert!(s.contains("fed"), "{s}");
    let outside = cfg.vocab_size as u32;
    let s = capacity_message(fresh.forward_token(outside, 0));
    assert!(s.contains(&outside.to_string()) && s.contains("vocabulary"), "{s}");
    // A bad token anywhere in a batch must leave the sequence where it was.
    let s = capacity_message(fresh.feed(&[3, outside], 0));
    assert!(s.contains("vocabulary"), "{s}");
    assert_eq!(fresh.next_position(), 0);
}

#[test]
fn the_prompt_exercises_the_sparse_indexer() {
    let golden = golden();
    let ids = prompt_ids(&golden);
    let (_, cfg) = open();
    assert!(
        ids.len() > cfg.indexer_budget,
        "a {} token prompt cannot reach the budget of {}",
        ids.len(),
        cfg.indexer_budget
    );
}

#[test]
fn stops_on_either_end_token() {
    let golden = golden();
    let ids = prompt_ids(&golden);
    let (weights, cfg) = open();
    let mut model = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    let first = model.generate_greedy_with(&ids[..1], 1, 10_000, |_| {}).unwrap()[0];
    let mut model = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    assert_eq!(model.generate_greedy_with(&ids[..1], 8, first, |_| {}).unwrap(), vec![first]);

    // The model's own end token also stops generation, without being passed in. The
    // fixture's end token is not one this random model chooses, so try the tokens its
    // golden run does choose with the configuration's end token set to each in turn.
    let chosen: Vec<u32> = serde_json::from_value(golden["model"]["cases"][0]["generated_ids"].clone()).unwrap();
    let mut proved = false;
    for end in chosen {
        let mut changed = cfg.clone();
        changed.eos_token_id = end;
        let mut model = Qwen4Cpu::new(changed, &weights, 64).unwrap();
        let got = model.generate_greedy_with(&ids, 8, 10_000, |_| {}).unwrap();
        if got == vec![end] {
            proved = true;
            break;
        }
    }
    assert!(proved, "the configuration's end token must stop generation on its own");
}

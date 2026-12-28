//! Real-checkpoint greedy forward-pass check for Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview.
//! Needs the model directory: set DLUTH_NEMOCHONK_95B.

use dluth_model::nemochonk::{
    encode_single_turn, load_config, NemoChonkCpu, NemoChonkEffort, SpecialTokenPolicy, TekkenTokenizer,
};
use dluth_model::weights::Weights;
use std::path::PathBuf;

#[test]
fn real_nemochonk_cpu_greedy_answers_capital_of_france() {
    let Ok(dir) = std::env::var("DLUTH_NEMOCHONK_95B") else {
        eprintln!("skip: DLUTH_NEMOCHONK_95B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let tok = TekkenTokenizer::from_dir(&dir).unwrap();
    let eos = tok.eos_id().unwrap();
    let think_id = tok.require_special_token("[THINK]").unwrap();

    let prompt = encode_single_turn(&tok, "What is the capital of France?", NemoChonkEffort::Low).unwrap();
    let mut model = NemoChonkCpu::new(cfg, &weights, 128).unwrap();
    let mut out_ids = Vec::new();
    let produced = model.generate(&prompt, 16, eos, &mut |id| out_ids.push(id)).unwrap();
    assert_eq!(produced, 16);
    assert_eq!(out_ids[0], think_id, "expected reasoning to open with [THINK], got {out_ids:?}");

    let rendered = tok.decode(&out_ids, SpecialTokenPolicy::Keep).unwrap();
    assert!(rendered.contains("Paris"), "expected coherent reasoning mentioning Paris, got: {rendered:?}");
}

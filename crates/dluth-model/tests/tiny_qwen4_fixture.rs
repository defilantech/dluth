//! The checked-in tiny Qwen4 directory loads through the real loader.

use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::qwen4::config::{load_config, validate_weights};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use std::path::Path;

fn fixture() -> &'static Path {
    Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/fixtures/tiny-qwen4"))
}

#[test]
fn loads_the_tiny_qwen4_directory() {
    let dir = fixture();
    assert_eq!(model_kind(dir).unwrap(), ModelKind::Qwen4Moe);
    let cfg = load_config(dir).unwrap();
    assert_eq!((cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size), (32, 4, 260));
    assert_eq!(cfg.ple_layers, [1]);
    assert_eq!((cfg.ngram_size, cfg.heads_per_ngram, cfg.split_ngram_parts), (3, 4, 4));
    let weights = Weights::open_dir(dir).unwrap();
    validate_weights(&cfg, &weights).unwrap();
    let tokenizer = Tokenizer::from_dir(dir).unwrap();
    let ids = tokenizer.encode("<|im_start|>user\nhello<|im_end|>\n").unwrap();
    assert!(!ids.is_empty());
    assert!(ids.iter().all(|&id| (id as usize) < cfg.vocab_size), "tokenizer ids {ids:?} fit vocab {}", cfg.vocab_size);
}

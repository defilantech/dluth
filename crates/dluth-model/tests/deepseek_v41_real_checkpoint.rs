//! Checks the released DeepSeek-V4.1-Flash checkpoint against what the engine expects of it.
//! Needs the model directory: set DLUTH_DEEPSEEK_V41_FLASH. Reads headers and tokenizer only.

use dluth_model::deepseek_v41::{
    build_compressed_token_map, load_config, validate_dspark_weights, validate_vision_weights, validate_weights,
    DeepseekV41WeightFormat, ScoringFunc,
};
use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use std::path::PathBuf;

#[test]
fn the_released_tokenizer_and_engram_map_pass_validation() {
    let Ok(dir) = std::env::var("DLUTH_DEEPSEEK_V41_FLASH") else {
        eprintln!("skip: DLUTH_DEEPSEEK_V41_FLASH not set");
        return;
    };
    let dir = PathBuf::from(dir);
    assert_eq!(model_kind(&dir).unwrap(), ModelKind::DeepseekV41);
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    assert_eq!(tok.token_id("<｜begin▁of▁sentence｜>"), Some(cfg.bos_token_id));
    assert_eq!(tok.token_id("<｜end▁of▁sentence｜>"), Some(cfg.eos_token_id));
    let sample = "Hello 123456 世界!";
    let ids = tok.encode(sample).unwrap();
    assert_eq!(tok.decode(&ids), sample);

    // Exact match to DeepSeek-V4.1-Flash-1214/inference/engram.py (99,092 compressed tokens).
    let (map, size) = build_compressed_token_map(&tok, cfg.engram_compressed_vocab_size).unwrap();
    assert_eq!(size, 99_092);
    assert_eq!(map.len(), tok.vocab_len());
}

#[test]
fn the_released_checkpoint_passes_validation() {
    let Ok(dir) = std::env::var("DLUTH_DEEPSEEK_V41_FLASH") else {
        eprintln!("skip: DLUTH_DEEPSEEK_V41_FLASH not set");
        return;
    };
    let dir = PathBuf::from(dir);
    assert_eq!(model_kind(&dir).unwrap(), ModelKind::DeepseekV41);
    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, DeepseekV41WeightFormat::Fp8Mxfp4);
    assert_eq!((cfg.vocab_size, cfg.hidden_size, cfg.num_hidden_layers), (129_280, 5120, 40));
    assert_eq!((cfg.num_attention_heads, cfg.head_dim, cfg.qk_rope_head_dim), (64, 512, 64));
    assert_eq!((cfg.q_lora_rank, cfg.o_lora_rank, cfg.o_groups), (1280, 1024, 8));
    assert_eq!((cfg.n_routed_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size), (384, 6, 2304));
    assert_eq!(cfg.scoring_func, ScoringFunc::SqrtSoftplus);
    assert_eq!(cfg.kv_source_layer_ids, [2, 8, 14, 20]);
    assert_eq!(cfg.index_source_layer_ids, [2, 8, 14, 20, 24, 28, 32, 36]);
    assert_eq!(cfg.engram_layer_ids, [1, 14]);
    assert_eq!(cfg.engram_compressed_vocab_size, 99_092);
    assert_eq!(cfg.num_nextn_predict_layers, 3);
    assert!(cfg.vision.is_some());

    let tok = Tokenizer::from_dir(&dir).unwrap();
    assert_eq!(tok.token_id("<｜begin▁of▁sentence｜>"), Some(cfg.bos_token_id));
    assert_eq!(tok.token_id("<｜end▁of▁sentence｜>"), Some(cfg.eos_token_id));
    let sample = "Hello 123456 世界!";
    let ids = tok.encode(sample).unwrap();
    assert_eq!(tok.decode(&ids), sample);

    let weights = Weights::open_dir(&dir).unwrap();
    validate_weights(&weights, &cfg).unwrap();
    validate_dspark_weights(&weights, &cfg).unwrap();
    validate_vision_weights(&weights, &cfg).unwrap();
    assert_eq!(weights.names().count(), 96_085);
}

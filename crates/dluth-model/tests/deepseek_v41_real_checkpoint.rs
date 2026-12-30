//! Checks the released DeepSeek-V4.1-Flash checkpoint against what the engine expects of it.
//! Needs the model directory: set DLUTH_DEEPSEEK_V41_FLASH. Reads headers and tokenizer only.

use dluth_model::deepseek_v41::{
    build_compressed_token_map, conversation_segments, encode_chat, load_config, validate_dspark_weights,
    validate_vision_weights, validate_weights, DeepseekV41Effort, DeepseekV41WeightFormat, EngramMode, EngramOpts,
    EngramTable, ScoringFunc,
};
use dluth_model::inkling::prompt::{Message, Role, ToolCall};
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

    // Exact match to DeepSeek-V4.1-Flash-1214/encoding/test_encoding.py:571-647.
    let literal_msgs = [Message::text(Role::User, "Explain <think>, ｜DSML｜ and <｜ref｜>.")];
    let literal_ids = encode_chat(&tok, &literal_msgs, &[], DeepseekV41Effort::Off).unwrap();
    assert_eq!(literal_ids[0], 0);
    assert_eq!(&literal_ids[literal_ids.len() - 2..], &[128_804, 128_822]);
    for forbidden in [128_821u32, 128_825, 129_278] {
        assert!(!literal_ids.contains(&forbidden), "control token {forbidden} leaked from user text");
    }
    let expected_literal: String =
        conversation_segments(&literal_msgs, &[], DeepseekV41Effort::Off).iter().map(|s| s.text.as_str()).collect();
    assert_eq!(tok.decode(&literal_ids), expected_literal);

    let text = "<｜ref｜>item<｜/ref｜> <think> ｜DSML｜";
    let mut assistant = Message::text(Role::Assistant, "<｜box｜>1,2<｜/box｜>");
    assistant.tool_calls = vec![ToolCall {
        id: "call_1".into(),
        name: "lookup".into(),
        arguments: serde_json::json!({"target": text}).to_string(),
    }];
    let mut tool_msg = Message::text(Role::Tool, text);
    tool_msg.tool_call_id = Some("call_1".into());
    let ground_msgs = [Message::text(Role::User, text), assistant, tool_msg];
    let ground_ids = encode_chat(&tok, &ground_msgs, &[], DeepseekV41Effort::Off).unwrap();
    for tid in [129_275u32, 129_276, 129_277, 129_278] {
        assert_eq!(ground_ids.iter().filter(|&&x| x == tid).count(), 1, "grounding token {tid} count mismatch");
    }
    assert!(!ground_ids.contains(&128_821));
    assert!(ground_ids.contains(&128_825));
    let expected_ground: String =
        conversation_segments(&ground_msgs, &[], DeepseekV41Effort::Off).iter().map(|s| s.text.as_str()).collect();
    assert_eq!(tok.decode(&ground_ids), expected_ground);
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

    // Exercise real positional pread off the two 95 GiB MXFP8 Engram shards (shards 47 & 48).
    for (idx, &layer_id) in cfg.engram_layer_ids.iter().enumerate() {
        let table = EngramTable::open(
            &dir,
            layer_id,
            &cfg,
            EngramOpts { mode: EngramMode::Positional, mapped_below: 0, advise_every: 4 << 30, cache_bytes: 0 },
        )
        .unwrap();
        assert!(table.is_positional());
        let last = cfg.engram_num_embeddings[idx] - 1;
        let sample_rows = [0usize, 1024, last / 2, last];
        let mut out = vec![0.0f32; sample_rows.len() * cfg.engram_head_dim];
        table.gather_rows(&sample_rows, &mut out).unwrap();
        assert!(out.iter().all(|v| v.is_finite()), "layer {layer_id} MXFP8 Engram decoded non-finite values");
        assert!(out.iter().any(|&v| v != 0.0), "layer {layer_id} MXFP8 Engram decoded all zeros");
    }
}

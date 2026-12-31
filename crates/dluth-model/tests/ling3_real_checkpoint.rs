//! Checks the released Ling-3.3-flash checkpoint against what the engine expects of it.
//! Needs the model directory: set DLUTH_LING3_3_FLASH. Reads headers and tokenizer only.

use dluth_model::inkling::prompt::{Message, Role, Tool, ToolCall};
use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::ling3::{
    encode_chat, load_config, load_dspark_config, render_chat, validate_dspark_weights, validate_vision_weights,
    validate_weights, Ling3ChatOptions, Ling3LayerKind, Ling3WeightFormat,
};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use std::path::PathBuf;

#[test]
fn the_released_ling3_checkpoint_passes_validation() {
    let Ok(dir) = std::env::var("DLUTH_LING3_3_FLASH") else {
        eprintln!("skip: DLUTH_LING3_3_FLASH not set");
        return;
    };
    let dir = PathBuf::from(dir);
    assert_eq!(model_kind(&dir).unwrap(), ModelKind::Ling3);

    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, Ling3WeightFormat::Fp8Block128);
    assert_eq!((cfg.fp8_block_rows, cfg.fp8_block_cols), (128, 128));
    assert_eq!((cfg.vocab_size, cfg.hidden_size, cfg.num_hidden_layers), (157_184, 4096, 72));
    assert_eq!((cfg.first_k_dense_replace, cfg.intermediate_size, cfg.moe_intermediate_size), (4, 10_240, 1280));
    assert_eq!((cfg.num_attention_heads, cfg.head_dim, cfg.q_lora_rank, cfg.kv_lora_rank), (64, 128, 1536, 512));
    assert_eq!((cfg.num_experts, cfg.num_experts_per_tok, cfg.n_group, cfg.topk_group), (512, 8, 8, 4));
    assert_eq!(cfg.layer_kinds.iter().filter(|&&k| k == Ling3LayerKind::Kda).count(), 63);
    assert_eq!(cfg.layer_kinds.iter().filter(|&&k| k == Ling3LayerKind::Csa).count(), 9);
    assert_eq!(cfg.expert_swiglu_limits[63], 0.0);
    assert_eq!(cfg.expert_swiglu_limits[64], 10.0);
    assert!(cfg.vision.is_some());

    let tok = Tokenizer::from_dir(&dir).unwrap();
    assert_eq!(tok.token_id("<|role_end|>"), Some(cfg.eos_token_id));
    assert_eq!(tok.token_id("<|endoftext|>"), Some(cfg.pad_token_id));
    assert_eq!(tok.token_id("<role>"), Some(157_151));
    assert_eq!(tok.token_id("</role>"), Some(157_152));
    assert_eq!(tok.token_id("<think>"), Some(156_903));
    assert_eq!(tok.token_id("</think>"), Some(156_904));

    let sample = "Hello 123456 世界! Kimi Delta Attention + CSA.";
    let ids = tok.encode(sample).unwrap();
    assert_eq!(tok.decode(&ids), sample);

    // Chat encoding separates protocol control tokens from user text.
    let tool = Tool {
        name: "lookup".into(),
        definition: serde_json::json!({
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "Look up a symbol",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}
            }
        }),
    };
    let mut asst = Message::text(Role::Assistant, "");
    asst.reasoning = Some("Calling lookup.".into());
    asst.tool_calls = vec![ToolCall { id: "c1".into(), name: "lookup".into(), arguments: r#"{"q":"x"}"#.into() }];
    let mut obs = Message::text(Role::Tool, "found");
    obs.tool_call_id = Some("c1".into());
    let msgs = [Message::text(Role::User, "Find <role> and <|role_end|> literally."), asst, obs];
    let opts = Ling3ChatOptions::default();
    let encoded = encode_chat(&tok, &msgs, std::slice::from_ref(&tool), opts).unwrap();
    let rendered = render_chat(&msgs, std::slice::from_ref(&tool), opts, true).unwrap();
    assert_eq!(tok.decode(&encoded), rendered);
    // User text containing "<|role_end|>" must not emit the EOS control token inside the user turn.
    let eos_count = encoded.iter().filter(|&&id| id == cfg.eos_token_id).count();
    assert_eq!(eos_count, 4, "expected exactly 4 protocol <|role_end|> tokens (system, human, assistant, observation)");

    let weights = Weights::open_dir(&dir).unwrap();
    validate_weights(&weights, &cfg).unwrap();
    validate_vision_weights(&weights, &cfg).unwrap();
}

#[test]
fn the_released_ling3_dspark_checkpoint_passes_validation() {
    let Ok(dir) = std::env::var("DLUTH_LING3_DSPARK") else {
        eprintln!("skip: DLUTH_LING3_DSPARK not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let target_dir = std::env::var("DLUTH_LING3_3_FLASH").map(PathBuf::from).unwrap_or_else(|_| dir.clone());
    let target_cfg = load_config(&target_dir).unwrap();
    let ds_cfg = load_dspark_config(&dir, &target_cfg).unwrap();
    assert_eq!(ds_cfg.num_hidden_layers, 3);
    assert_eq!(ds_cfg.target_layer_ids, vec![55, 63, 71]);
    assert_eq!(ds_cfg.block_size, 5);
    assert_eq!(ds_cfg.mask_token_id, 156_894);
    assert_eq!(ds_cfg.markov_rank, 256);
    assert_eq!(ds_cfg.swa_window_size, 2048);
    assert_eq!((ds_cfg.num_experts, ds_cfg.num_experts_per_tok), (128, 4));
    let w = Weights::open_dir(&dir).unwrap();
    validate_dspark_weights(&ds_cfg, &w).unwrap();
}

//! Checks the released Muse-Glimmer-1.5-30B-NVFP4 checkpoint against what the engine expects.
//! Needs the model directory: set DLUTH_MUSE_GLIMMER_30B. Reads headers and tokenizer only.

use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::muse_glimmer::{
    load_config, validate_vision_weights, validate_weights, MuseGlimmerLayerKind, MuseGlimmerWeightFormat,
};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use std::path::PathBuf;

#[test]
fn the_released_muse_glimmer_checkpoint_passes_validation() {
    let Ok(dir) = std::env::var("DLUTH_MUSE_GLIMMER_30B") else {
        eprintln!("skip: DLUTH_MUSE_GLIMMER_30B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    assert_eq!(model_kind(&dir).unwrap(), ModelKind::MuseGlimmer);

    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, MuseGlimmerWeightFormat::ModelOptNvfp4);
    assert_eq!(
        (cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers),
        (202_048, 6656, 19_968, 52)
    );
    assert_eq!((cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim), (32, 2, 128));
    assert_eq!(cfg.sliding_window, 2048);
    assert_eq!(cfg.max_position_embeddings, 1_048_576);
    assert_eq!(cfg.bos_token_id, 200_000);
    assert_eq!(cfg.primary_eos(), 200_001);
    assert_eq!(cfg.pad_token_id, 200_018);
    assert_eq!(cfg.image_token_id, Some(200_092));
    assert_eq!(cfg.video_token_id, Some(200_091));

    let full_layers: Vec<usize> =
        (0..cfg.num_hidden_layers).filter(|&i| cfg.layer_types[i] == MuseGlimmerLayerKind::FullAttention).collect();
    let nope_layers: Vec<usize> = (0..cfg.num_hidden_layers).filter(|&i| cfg.is_nope(i)).collect();
    assert_eq!(full_layers, vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51]);
    assert_eq!(nope_layers, full_layers);

    let vis = cfg.vision.as_ref().expect("released checkpoint includes vision_config");
    assert_eq!(
        (vis.num_hidden_layers, vis.hidden_size, vis.intermediate_size, vis.num_attention_heads),
        (50, 1536, 8960, 16)
    );
    assert_eq!((vis.out_hidden_size, vis.projector_hidden_size), (6144, 4096));

    let tok = Tokenizer::from_dir(&dir).unwrap();
    assert_eq!(tok.token_id("<|begin_of_text|>"), Some(200_000));
    assert_eq!(tok.token_id("<|end_of_text|>"), Some(200_001));
    assert_eq!(tok.token_id("<|eom|>"), Some(200_007));
    assert_eq!(tok.token_id("<|eot|>"), Some(200_008));
    assert_eq!(tok.token_id("<|start|>"), Some(200_022));
    assert_eq!(tok.token_id("<|message|>"), Some(200_023));
    let sample = "Hello 123456 世界! fn main() { println!(\"ok\"); }";
    let ids = tok.encode(sample).unwrap();
    assert_eq!(tok.decode(&ids), sample);

    let weights = Weights::open_dir(&dir).unwrap();
    validate_weights(&weights, &cfg).unwrap();
    validate_vision_weights(&weights, &cfg).unwrap();
    assert_eq!(weights.names().count(), 2778);

    if let Ok(draft_dir) = std::env::var("DLUTH_MUSE_GLIMMER_30B_DRAFT") {
        let draft_dir = PathBuf::from(draft_dir);
        let dcfg = dluth_model::muse_glimmer::load_dflash2_config(&draft_dir, &cfg).unwrap();
        assert_eq!(dcfg.weight_format, dluth_model::muse_glimmer::MuseGlimmerDFlashWeightFormat::W4A16Nvfp4);
        assert_eq!((dcfg.num_hidden_layers, dcfg.block_size, dcfg.sliding_window), (5, 16, 2048));
        assert!(!dcfg.is_causal);
        assert_eq!(dcfg.target_layer_ids, vec![1, 13, 25, 37, 49]);
        let dweights = Weights::open_dir(&draft_dir).unwrap();
        dluth_model::muse_glimmer::validate_dflash2_weights(&dweights, &dcfg).unwrap();
        assert_eq!(dweights.names().count(), 153);
    }
}

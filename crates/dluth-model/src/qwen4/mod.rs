//! Qwen4: the text model's configuration, weight validation, chat encoding and CPU pass.

pub mod config;
pub mod dflash2;
pub mod model;
pub mod prompt;
pub mod vision;

pub use config::{
    load_config, load_generation_defaults, validate_vision_weights, validate_weights, GenerationDefaults, LayerKind,
    Qwen4Config, Qwen4VisionConfig, Qwen4WeightFormat,
};
pub use dflash2::{load_dflash2_config, validate_dflash2_weights, CpuDFlash2Drafter, DFlash2Config, Qwen4DFlash};
pub use model::{
    Attention, Layer, MtpWeights, Nvfp4Expert, Qwen4, Qwen4Cpu, Qwen4DraftStats, Qwen4Ops, Qwen4Snapshot,
    RoutedExperts, VerifyBatch, VerifyLogits, MAX_DRAFT,
};
pub use prompt::{
    chat_segments, chat_segments_with_tools, encode_chat, encode_chat_with_tools, encode_more_turns,
    encode_more_turns_after, encode_segments, encode_tokens, more_turns_segments, more_turns_segments_after, segments,
    Qwen4Effort, Segment,
};
pub use vision::{compute_rope_index, Qwen4Vision, RopeIndex};

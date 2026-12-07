//! Qwen4: the text model's configuration, weight validation, chat encoding and CPU pass.

pub mod config;
pub mod model;
pub mod prompt;

pub use config::{load_config, validate_weights, LayerKind, Qwen4Config, Qwen4WeightFormat};
pub use model::{Nvfp4Expert, Qwen4, Qwen4Cpu, Qwen4Ops, RoutedExperts};
pub use prompt::{
    chat_segments, encode_chat, encode_more_turns, encode_segments, encode_tokens, more_turns_segments, segments,
    Qwen4Effort, Segment,
};

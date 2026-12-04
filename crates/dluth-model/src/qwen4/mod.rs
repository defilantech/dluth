//! Qwen4: the text model's configuration, weight validation and chat encoding.

pub mod config;
pub mod prompt;

pub use config::{load_config, validate_weights, LayerKind, Qwen4Config};
pub use prompt::{encode_tokens, segments, Qwen4Effort, Segment};

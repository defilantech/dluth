//! Mistral 5 Nano / NemoChonk model family: `params.json` configuration, strict weight
//! validation, pure-Rust Tekken v15 tokenizer, and InstructTokenizerV15 chat/tool prompt
//! formatting.

pub mod config;
pub mod model;
pub mod prompt;
pub mod tekken;

pub use config::{
    load_config, validate_mtp_weights, validate_vision_weights, validate_weights, NemoChonkBlock, NemoChonkBlockKind,
    NemoChonkConfig, NemoChonkDsaConfig, NemoChonkGdpConfig, NemoChonkMoeConfig, NemoChonkMtpConfig,
    NemoChonkQuantConfig, NemoChonkVisionConfig, NemoChonkWeightFormat, NemoChonkWideResidualConfig,
};
pub use model::{CpuNemoChonkOps, NemoChonk, NemoChonkCpu, NemoChonkOps, SpecStats};
pub use prompt::{encode_chat, encode_single_turn, parse_completion, NemoChonkEffort, ParsedNemoChonkCompletion};
pub use tekken::{SpecialTokenInfo, SpecialTokenPolicy, TekkenImageConfig, TekkenModelSettings, TekkenTokenizer};

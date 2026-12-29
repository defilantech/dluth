//! Mistral 5 Nano / NemoChonk model family: `params.json` configuration, strict weight
//! validation, pure-Rust Tekken v15 tokenizer, and InstructTokenizerV15 chat/tool prompt
//! formatting.

pub mod config;
pub mod model;
pub mod prompt;
pub mod tekken;
pub mod vision;

pub use config::{
    load_config, validate_mtp_weights, validate_vision_weights, validate_weights, NemoChonkBlock, NemoChonkBlockKind,
    NemoChonkConfig, NemoChonkDsaConfig, NemoChonkGdpConfig, NemoChonkMoeConfig, NemoChonkMtpConfig,
    NemoChonkQuantConfig, NemoChonkVisionConfig, NemoChonkWeightFormat, NemoChonkWideResidualConfig,
};
pub use model::{
    CpuNemoChonkOps, NemoChonk, NemoChonkCpu, NemoChonkDsaBufSnapshot, NemoChonkDsaSnapshot, NemoChonkGdpSnapshot,
    NemoChonkMtpSnapshot, NemoChonkOps, NemoChonkSnapshot, SpecStats,
};
pub use prompt::{
    encode_chat, encode_chat_more_turns_after_multimodal, encode_chat_multimodal, encode_chat_multimodal_with_spans,
    encode_single_turn, parse_completion, tool_calls_equivalent, EncodedNemoChonkPrompt, NemoChonkEffort,
    NemoChonkImageSpan, ParsedNemoChonkCompletion,
};
pub use tekken::{SpecialTokenInfo, SpecialTokenPolicy, TekkenImageConfig, TekkenModelSettings, TekkenTokenizer};
pub use vision::{
    precompute_rope_2d, preprocess_image_bytes, preprocess_image_file, target_image_dimensions, CpuNemoChonkVision,
    NemoChonkVisionEncoder, PreparedNemoChonkImage, DEFAULT_MAX_IMAGE_PIXELS, PIXTRAL_IMAGE_MEAN, PIXTRAL_IMAGE_STD,
    VISION_NORM_EPS,
};

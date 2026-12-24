//! Muse-Glimmer-1.5 dense multimodal transformer (`model_type = "muse_glimmer"`).

pub mod config;
pub mod dflash2;
pub mod model;
pub mod prompt;

pub use config::{
    load_config, validate_vision_weights, validate_weights, MuseGlimmerConfig, MuseGlimmerLayerKind,
    MuseGlimmerVisionConfig, MuseGlimmerVisionLayerKind, MuseGlimmerWeightFormat,
};
pub use dflash2::{
    load_dflash2_config, validate_dflash2_weights, CpuMuseGlimmerDFlash, MuseGlimmerDFlashConfig,
    MuseGlimmerDFlashWeightFormat, MUSE_GLIMMER_MAX_DRAFT,
};
pub use model::{
    escape_user_text, single_turn_prompt, CpuMuseGlimmerOps, MuseGlimmer, MuseGlimmerCpu, MuseGlimmerEffort,
    MuseGlimmerKvMode, MuseGlimmerOps,
};
pub use prompt::{encode_chat, encode_more_turns_after, render_chat, render_more_turns_after};

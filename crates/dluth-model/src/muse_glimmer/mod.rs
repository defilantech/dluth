//! Muse-Glimmer-1.5 dense multimodal transformer (`model_type = "muse_glimmer"`).

pub mod config;
pub mod model;

pub use config::{
    load_config, validate_vision_weights, validate_weights, MuseGlimmerConfig, MuseGlimmerLayerKind,
    MuseGlimmerVisionConfig, MuseGlimmerVisionLayerKind, MuseGlimmerWeightFormat,
};
pub use model::{
    escape_user_text, single_turn_prompt, CpuMuseGlimmerOps, MuseGlimmer, MuseGlimmerCpu, MuseGlimmerEffort,
    MuseGlimmerOps,
};

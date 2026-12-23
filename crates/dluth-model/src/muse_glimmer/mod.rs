//! Muse-Glimmer-1.5 dense multimodal transformer (`model_type = "muse_glimmer"`).

pub mod config;

pub use config::{
    load_config, validate_vision_weights, validate_weights, MuseGlimmerConfig, MuseGlimmerLayerKind,
    MuseGlimmerVisionConfig, MuseGlimmerVisionLayerKind, MuseGlimmerWeightFormat,
};

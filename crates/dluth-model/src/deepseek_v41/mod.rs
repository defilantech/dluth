//! DeepSeek-V4.1-Flash model family: configuration, weight validation, and (in subsequent
//! slices) forward pass and prompt formatting.

pub mod config;

pub use config::{
    load_config, validate_dspark_weights, validate_vision_weights, validate_weights, DeepseekV41Config,
    DeepseekV41VisionConfig, DeepseekV41WeightFormat, RopeScaling, ScoringFunc,
};

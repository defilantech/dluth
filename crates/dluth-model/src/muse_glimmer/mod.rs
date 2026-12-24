//! Muse-Glimmer-1.5 dense multimodal transformer (`model_type = "muse_glimmer"`).

pub mod config;
pub mod dflash2;
pub mod model;
pub mod prompt;
pub mod vision;

pub use config::{
    load_config, validate_vision_weights, validate_weights, MuseGlimmerConfig, MuseGlimmerLayerKind,
    MuseGlimmerVisionConfig, MuseGlimmerVisionLayerKind, MuseGlimmerWeightFormat,
};
pub use dflash2::{
    load_dflash2_config, validate_dflash2_weights, CpuMuseGlimmerDFlash, MuseGlimmerDFlashConfig,
    MuseGlimmerDFlashWeightFormat, MUSE_GLIMMER_DFLASH_RING_SLACK, MUSE_GLIMMER_MAX_DRAFT,
};
pub use model::{
    escape_user_text, single_turn_prompt, CpuMuseGlimmerOps, MuseGlimmer, MuseGlimmerCpu, MuseGlimmerEffort,
    MuseGlimmerKvMode, MuseGlimmerOps,
};
pub use prompt::{
    encode_chat, encode_chat_multimodal, encode_more_turns_after, encode_more_turns_after_multimodal, render_chat,
    render_more_turns_after, MuseGlimmerVideoPromptLayout, MuseGlimmerVisionTokens,
};
pub use vision::{
    load_processor_configs, muse_glimmer_pixel_shuffle_index, muse_glimmer_pos_embed_interpolation,
    muse_glimmer_position_ids, muse_glimmer_window_index, preprocess_image_bytes, preprocess_image_file,
    preprocess_image_rgb, preprocess_video_file, preprocess_video_frame_bytes, preprocess_video_source,
    resize_rgb_lanczos3, smart_resize_muse_glimmer, CpuMuseGlimmerVision, MuseGlimmerImagePreprocessorConfig,
    MuseGlimmerVideoPreprocessorConfig, MuseGlimmerVisionEncoder, PreprocessedMuseGlimmerImage,
    PreprocessedMuseGlimmerVideo,
};

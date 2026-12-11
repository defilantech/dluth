//! Qwen4: the text model's configuration, weight validation, chat encoding and CPU pass.

pub mod config;
pub mod dflash2;
pub mod image;
pub mod model;
pub mod prompt;
pub mod video;
pub mod vision;

pub use config::{
    load_config, load_generation_defaults, validate_vision_weights, validate_weights, GenerationDefaults, LayerKind,
    Qwen4Config, Qwen4VisionConfig, Qwen4WeightFormat,
};
pub use dflash2::{load_dflash2_config, validate_dflash2_weights, CpuDFlash2Drafter, DFlash2Config, Qwen4DFlash};
pub use dluth_kernels::vision::GridThw;
pub use image::{
    load_image_preprocessor_config, patchify_rgb, preprocess_image_bytes, preprocess_image_file, preprocess_rgb,
    resize_rgb_bicubic, smart_resize, PreprocessedImage, Qwen4ImagePreprocessorConfig, DEFAULT_MAX_IMAGE_PIXELS,
    MAX_ENCODED_IMAGE_BYTES,
};
pub use model::{
    Attention, Layer, LmHeadBatchResult, LmHeadOut, LmHeadReq, MtpWeights, Nvfp4Expert, Qwen4, Qwen4Cpu,
    Qwen4DraftStats, Qwen4Ops, Qwen4Snapshot, Qwen4SweepStep, RoutedExperts, SlotStep, StepBatchSlotsResult,
    VerifyBatch, VerifyLogits, MAX_DRAFT,
};
pub use prompt::{
    chat_segments, chat_segments_with_tools, encode_chat, encode_chat_with_tools, encode_chat_with_tools_multimodal,
    encode_more_turns, encode_more_turns_after, encode_more_turns_after_multimodal, encode_segments, encode_tokens,
    encode_user_with_images, encode_user_with_media, more_turns_segments, more_turns_segments_after, segments,
    EncodedMultimodal, ImageSpan, Qwen4Effort, Segment, VideoPromptLayout, VideoSpan,
};
pub use video::{
    calculate_timestamps, load_video_preprocessor_config, patchify_video_rgb, preprocess_sampled_rgb_frames,
    preprocess_video_container_bytes, preprocess_video_file, preprocess_video_frame_bytes, sample_frame_indices,
    smart_resize_video, PreprocessedVideo, Qwen4VideoPreprocessorConfig, DEFAULT_FALLBACK_SOURCE_FPS,
    DEFAULT_MAX_VIDEO_FRAMES, DEFAULT_MAX_VIDEO_PIXELS, DEFAULT_MIN_VIDEO_FRAMES, DEFAULT_VIDEO_FPS,
    MAX_ENCODED_VIDEO_BYTES,
};
pub use vision::{compute_rope_index, Qwen4Vision, RopeIndex, VisionEncoder};

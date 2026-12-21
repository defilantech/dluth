//! DeepSeek-V4.1-Flash model family: configuration, weight validation, and (in subsequent
//! slices) forward pass and prompt formatting.

pub mod config;
pub mod coord;
pub mod engram;
pub mod engram_io;
pub mod model;
pub mod prompt;
pub mod vision;

pub use config::{
    load_config, validate_dspark_weights, validate_vision_weights, validate_weights, DeepseekV41Config,
    DeepseekV41VisionConfig, DeepseekV41WeightFormat, RopeScaling, ScoringFunc,
};
pub use coord::{run_deepseek_v41_worker, shutdown_deepseek_v41_workers, CoordinatedDeepseekV41, WorkerStats};
pub use engram::build_compressed_token_map;
pub use engram_io::{EngramMode, EngramOpts, EngramTable};
pub use model::{trim_host_heap, DeepseekV41Cpu, DeepseekV41Model, DeepseekV41Snapshot};
pub use prompt::{
    conversation_segments, encode_chat, encode_chat_multimodal, encode_more_turns_after,
    encode_more_turns_after_multimodal, encode_single_turn, parse_completion, parse_dsml_calls_body,
    single_turn_segments, DeepseekImageSpan, DeepseekV41Effort, EncodedDeepseekMultimodal, ParsedCompletion,
};
pub use vision::{
    num_image_tokens, plan_image_grid, preprocess_image_bytes, preprocess_image_file, preprocess_rgb_image,
    vision_cos_sin, DeepseekV41Vision, DeepseekV41VisionEncoder, ImagePlan, PreparedImage,
};

//! Ling-3.3-flash (`model_type = "bailing_moe_v3_vl"` / `"bailing_hybrid"`) hybrid KDA + CSA MoE model.

pub mod config;
pub mod coord;
pub mod dspark;
pub mod model;
pub mod prompt;
pub mod vision;

pub use config::{
    load_config, validate_vision_weights, validate_weights, Ling3Config, Ling3LayerKind, Ling3VisionConfig,
    Ling3WeightFormat,
};
pub use coord::{run_ling3_worker, shutdown_ling3_workers, CoordinatedLing3, Ling3WorkerStats};
pub use dspark::{
    load_dspark_config, parse_dspark_config_bytes, validate_dspark_weights, Ling3DsparkConfig, Ling3DsparkCpu,
    Ling3DsparkSnapshot,
};
pub use model::{CsaLayerState, KdaLayerState, Ling3Cpu, Ling3ExpertQuant, Ling3Ops, Ling3Snapshot};
pub use prompt::{
    conversation_segments, encode_chat, encode_chat_multimodal, encode_more_turns_after,
    encode_more_turns_after_multimodal, parse_ling3_reply, render_chat, EncodedLing3Multimodal, Ling3ChatOptions,
    ParsedLing3Reply, ASSISTANT_ROLE, BOS_TOKEN, EOS_TOKEN, HUMAN_ROLE, IMAGE_PAD_TOKEN, OBSERVATION_ROLE, PAD_TOKEN,
    ROLE_END, ROLE_OPEN, SYSTEM_ROLE, THINK_END, THINK_START, VIDEO_END_TOKEN, VIDEO_PAD_TOKEN, VIDEO_START_TOKEN,
    VISION_END_TOKEN, VISION_START_TOKEN,
};
pub use vision::{
    apply_ling3_mrope_interleaved, compute_ling3_mrope_positions, ling3_mrope_cos_sin, load_ling3_image_preprocessor,
    load_ling3_video_preprocessor, Ling3RopePos, Ling3Vision,
};

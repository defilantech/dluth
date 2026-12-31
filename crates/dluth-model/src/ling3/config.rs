//! Configuration and strict weight validation for Ling-3.3-flash
//! (`model_type = "bailing_moe_v3_vl"` or `"bailing_hybrid"`).
//!
//! Ling-3.3-flash combines:
//! - 72-layer 7:1 hybrid backbone: 63 Kimi Delta Attention (KDA) linear-attention layers and
//!   9 Compressed Sparse Attention (CSA = absorbed MLA + 4x softmax-weighted-pooling indexer) layers;
//! - 4 dense SwiGLU layers followed by 68 MoE layers (512 routed experts, top-8 with group-limited
//!   routing `8 -> 4`, sigmoid + expert_bias, 1 shared expert, per-layer SwiGLU clamp `10.0` on
//!   layers 64..71);
//! - Block-wise `128x128` FP8 E4M3 quantized linear layers (with optional pre-quantized NVFP4
//!   routed experts) and an optional 27-layer `qwen3_moe_vit` vision encoder + 2-layer projector.
//!
//! The loader refuses any field value the engine does not implement.

use crate::error::ModelError;
use crate::weights::Weights;
use dluth_core::DType::{self, BF16, F32, F8E4M3, U8};
use serde::Deserialize;
use std::path::Path;

/// Stored weight format of a Ling-3.3-flash checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ling3WeightFormat {
    /// Unquantized BF16 checkpoint (no `quantization_config`, e.g. tiny debugging fixtures).
    Bf16,
    /// Released checkpoint: `128x128` block-wise FP8 E4M3 (`F8E4M3` weights + `F32`
    /// `weight_scale_inv`) on linear projections and routed experts, BF16 on norms/routers/
    /// embeddings/`lm_head`/CSA `w_kc`/`w_vc`/`g_proj`/indexer/vision.
    Fp8Block128,
    /// Hybrid checkpoint: `128x128` block-wise FP8 E4M3 on non-expert linears and ModelOpt NVFP4
    /// (`U8` packed E2M1 + `F8E4M3` `weight_scale` + `F32` `weight_scale_2`) on routed experts.
    Fp8Block128Nvfp4Experts,
}

/// Per-layer attention type derived from `layer_group_size`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ling3LayerKind {
    /// Kimi Delta Attention (linear recurrent attention, `layer_group_size[l] == 1`).
    Kda,
    /// Compressed Sparse Attention (absorbed MLA + 4x weighted-pooling indexer, `layer_group_size[l] == 0`).
    Csa,
}

/// Configuration of the 27-layer `qwen3_moe_vit` vision encoder (`vision_config`), when present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ling3VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub num_position_embeddings: usize,
    pub out_hidden_size: usize,
}

/// Validated configuration of a Ling-3.3-flash checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct Ling3Config {
    pub weight_format: Ling3WeightFormat,
    pub fp8_block_rows: usize,
    pub fp8_block_cols: usize,

    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub vision_start_token_id: Option<u32>,
    pub vision_end_token_id: Option<u32>,
    pub video_start_token_id: Option<u32>,
    pub video_end_token_id: Option<u32>,

    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub first_k_dense_replace: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub mrope_section: [usize; 3],
    pub use_interleaved_frame_timestamp: bool,

    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub short_conv_kernel_size: usize,
    pub kda_lower_bound: f32,

    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub index_compress_ratio: usize,
    pub index_k_norm_eps: f32,

    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub num_shared_experts: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,

    pub layer_kinds: Vec<Ling3LayerKind>,
    /// Per-layer SwiGLU clamp limit for routed experts (`0.0` = unclamped).
    pub expert_swiglu_limits: Vec<f32>,
    /// Per-layer SwiGLU clamp limit for shared experts (`0.0` = unclamped).
    pub share_expert_swiglu_limits: Vec<f32>,

    pub vision: Option<Ling3VisionConfig>,
}

impl Ling3Config {
    /// KDA projection width (`num_attention_heads * head_dim`).
    pub fn kda_proj_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    /// CSA query head width (`qk_nope_head_dim + qk_rope_head_dim`).
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    /// Number of 4-token (compressed) blocks kept by the CSA indexer (`index_topk / index_compress_ratio`).
    pub fn index_block_budget(&self) -> usize {
        self.index_topk / self.index_compress_ratio
    }

    /// Returns `true` when layer `layer_idx` uses routed + shared MoE instead of a dense MLP.
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        layer_idx >= self.first_k_dense_replace
    }
}

#[derive(Deserialize)]
struct RawRoot {
    model_type: String,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    norm_query_embeds: Option<bool>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    vision_end_token_id: Option<u32>,
    #[serde(default)]
    video_start_token_id: Option<u32>,
    #[serde(default)]
    video_end_token_id: Option<u32>,
    #[serde(default)]
    text_config: Option<RawTextConfig>,
    #[serde(default)]
    vision_config: Option<RawVisionConfig>,
    #[serde(default)]
    quantization_config: Option<RawQuantConfig>,
    // Text-only root (`model_type = "bailing_hybrid"`) flattens text fields at the top level.
    #[serde(flatten)]
    flat_text: Option<RawTextConfig>,
}

#[derive(Deserialize)]
struct RawVisionConfig {
    model_type: String,
    depth: usize,
    hidden_size: usize,
    hidden_act: String,
    intermediate_size: usize,
    num_heads: usize,
    in_channels: usize,
    patch_size: usize,
    spatial_merge_size: usize,
    temporal_patch_size: usize,
    num_position_embeddings: usize,
    out_hidden_size: usize,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
    #[serde(default)]
    disable_merger_proj: bool,
}

#[derive(Deserialize)]
struct RawQuantConfig {
    quant_method: String,
    #[serde(default)]
    fmt: Option<String>,
    #[serde(default)]
    activation_scheme: Option<String>,
    #[serde(default)]
    weight_block_size: Option<Vec<usize>>,
    #[serde(default)]
    expert_quant_method: Option<String>,
}

#[derive(Deserialize)]
struct RawTextConfig {
    #[serde(default)]
    model_type: Option<String>,
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    first_k_dense_replace: usize,
    eos_token_id: u32,
    pad_token_id: u32,

    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    q_lora_rank: usize,
    kv_lora_rank: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    v_head_dim: usize,
    #[serde(default)]
    qk_head_dim: Option<usize>,
    rope_theta: f32,
    rms_norm_eps: f32,
    #[serde(default)]
    rotary_dim: Option<usize>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
    #[serde(default = "default_true")]
    rope_interleave: bool,
    #[serde(default)]
    rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    use_interleaved_frame_timestamp: bool,

    layer_group_size: Vec<u8>,
    #[serde(default = "default_one")]
    group_norm_size: usize,
    #[serde(default = "default_true")]
    linear_silu: bool,
    #[serde(default)]
    use_mla_nope: bool,
    short_conv_kernel_size: usize,
    #[serde(default)]
    gated_attention_proj_granularity_type: Option<String>,
    #[serde(default)]
    no_kda_lora: bool,
    #[serde(default)]
    kda_safe_gate: bool,
    #[serde(default = "default_kda_lower_bound")]
    kda_lower_bound: f32,

    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    index_compress_ratio: usize,
    #[serde(default)]
    index_weighted_pooling: bool,
    #[serde(default)]
    index_k_norm_type: Option<String>,
    #[serde(default)]
    index_k_norm_eps: Option<f32>,
    #[serde(default = "default_true")]
    indexer_rope_interleave: bool,

    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    moe_shared_expert_intermediate_size: usize,
    #[serde(default = "default_one")]
    num_shared_experts: usize,
    n_group: usize,
    topk_group: usize,
    #[serde(default)]
    score_function: Option<String>,
    #[serde(default)]
    scoring_func: Option<String>,
    #[serde(default)]
    topk_method: Option<String>,
    #[serde(default)]
    moe_router_enable_expert_bias: bool,
    #[serde(default)]
    norm_topk_prob: bool,
    routed_scaling_factor: f32,

    #[serde(default)]
    hidden_act: Option<String>,
    #[serde(default)]
    use_qkv_bias: bool,
    #[serde(default)]
    use_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    #[serde(default)]
    use_attention_residual: bool,
    #[serde(default)]
    use_power_adaptive_activation: bool,
    #[serde(default)]
    use_latent_moe: bool,
    #[serde(default)]
    num_nextn_predict_layers: usize,
    #[serde(default)]
    expert_swiglu_limit_list: Option<Vec<f32>>,
    #[serde(default)]
    share_expert_swiglu_limit_list: Option<Vec<f32>>,
}

fn default_true() -> bool {
    true
}

fn default_one() -> usize {
    1
}

fn default_kda_lower_bound() -> f32 {
    -5.0
}

fn unsupported(msg: impl Into<String>) -> ModelError {
    ModelError::Unsupported(format!("config.json: {}", msg.into()))
}

fn format_err(msg: impl Into<String>) -> ModelError {
    ModelError::Format(format!("config.json: {}", msg.into()))
}

fn positive(name: &str, v: usize) -> Result<usize, ModelError> {
    if v == 0 {
        return Err(format_err(format!("{name} must be > 0")));
    }
    Ok(v)
}

fn positive_f32(name: &str, v: f32) -> Result<f32, ModelError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(format_err(format!("{name} must be finite and > 0, got {v}")));
    }
    Ok(v)
}

fn parse_quant_config(qc: Option<RawQuantConfig>) -> Result<(Ling3WeightFormat, usize, usize), ModelError> {
    let Some(q) = qc else {
        return Ok((Ling3WeightFormat::Bf16, 0, 0));
    };
    if q.quant_method != "fp8" {
        return Err(unsupported(format!(
            "quantization_config.quant_method is {:?}, only \"fp8\" (or unquantized BF16) is supported",
            q.quant_method
        )));
    }
    if let Some(fmt) = &q.fmt {
        if fmt != "e4m3" {
            return Err(unsupported(format!("quantization_config.fmt is {fmt:?}, expected \"e4m3\"")));
        }
    }
    if let Some(scheme) = &q.activation_scheme {
        if scheme != "dynamic" {
            return Err(unsupported(format!(
                "quantization_config.activation_scheme is {scheme:?}, expected \"dynamic\""
            )));
        }
    }
    let (br, bc) = match q.weight_block_size.as_deref() {
        Some([r, c]) if *r > 0 && *c > 0 && *r == *c && (*r == 128 || *r == 32 || *r == 16) => (*r, *c),
        other => {
            return Err(unsupported(format!(
                "quantization_config.weight_block_size is {other:?}, expected [128, 128] (or [32, 32]/[16, 16] in fixtures)"
            )));
        }
    };
    let fmt = match q.expert_quant_method.as_deref() {
        None => Ling3WeightFormat::Fp8Block128,
        Some("nvfp4") => Ling3WeightFormat::Fp8Block128Nvfp4Experts,
        Some(other) => {
            return Err(unsupported(format!(
                "quantization_config.expert_quant_method is {other:?}, only \"nvfp4\" is supported"
            )));
        }
    };
    Ok((fmt, br, bc))
}

fn parse_vision_config(vc: RawVisionConfig, hidden_size: usize) -> Result<Ling3VisionConfig, ModelError> {
    if vc.model_type != "qwen3_moe_vit" {
        return Err(unsupported(format!(
            "vision_config.model_type is {:?}, expected \"qwen3_moe_vit\"",
            vc.model_type
        )));
    }
    if vc.hidden_act != "gelu_pytorch_tanh" {
        return Err(unsupported(format!(
            "vision_config.hidden_act is {:?}, expected \"gelu_pytorch_tanh\"",
            vc.hidden_act
        )));
    }
    if !vc.deepstack_visual_indexes.is_empty() {
        return Err(unsupported("vision_config.deepstack_visual_indexes must be empty"));
    }
    if !vc.disable_merger_proj {
        return Err(unsupported("vision_config.disable_merger_proj must be true (projector lives in linear_proj)"));
    }
    let depth = positive("vision_config.depth", vc.depth)?;
    let v_hidden = positive("vision_config.hidden_size", vc.hidden_size)?;
    let intermediate_size = positive("vision_config.intermediate_size", vc.intermediate_size)?;
    let num_heads = positive("vision_config.num_heads", vc.num_heads)?;
    let in_channels = positive("vision_config.in_channels", vc.in_channels)?;
    let patch_size = positive("vision_config.patch_size", vc.patch_size)?;
    let spatial_merge_size = positive("vision_config.spatial_merge_size", vc.spatial_merge_size)?;
    let temporal_patch_size = positive("vision_config.temporal_patch_size", vc.temporal_patch_size)?;
    let num_position_embeddings = positive("vision_config.num_position_embeddings", vc.num_position_embeddings)?;
    let out_hidden_size = positive("vision_config.out_hidden_size", vc.out_hidden_size)?;
    if !v_hidden.is_multiple_of(num_heads) {
        return Err(format_err(format!(
            "vision_config.hidden_size ({v_hidden}) must be divisible by num_heads ({num_heads})"
        )));
    }
    let expected_out = v_hidden
        .checked_mul(spatial_merge_size)
        .and_then(|v| v.checked_mul(spatial_merge_size))
        .ok_or_else(|| format_err("vision_config out_hidden_size overflow"))?;
    if out_hidden_size != expected_out {
        return Err(format_err(format!(
            "vision_config.out_hidden_size ({out_hidden_size}) != hidden_size * spatial_merge_size^2 ({expected_out})"
        )));
    }
    let _ = hidden_size;
    Ok(Ling3VisionConfig {
        depth,
        hidden_size: v_hidden,
        intermediate_size,
        num_heads,
        in_channels,
        patch_size,
        spatial_merge_size,
        temporal_patch_size,
        num_position_embeddings,
        out_hidden_size,
    })
}

fn parse_swiglu_limits(name: &str, raw: Option<Vec<f32>>, num_hidden_layers: usize) -> Result<Vec<f32>, ModelError> {
    let Some(list) = raw else {
        return Ok(vec![0.0; num_hidden_layers]);
    };
    if list.len() != num_hidden_layers {
        return Err(format_err(format!("{name} has {} entries, expected {num_hidden_layers}", list.len())));
    }
    for (i, &v) in list.iter().enumerate() {
        if !v.is_finite() || v < 0.0 {
            return Err(format_err(format!("{name}[{i}] must be finite and >= 0, got {v}")));
        }
    }
    Ok(list)
}

/// Loads and validates `config.json` from a Ling-3.3-flash model directory.
pub fn load_config(dir: &Path) -> Result<Ling3Config, ModelError> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    parse_config_bytes(&bytes)
}

/// Parses and validates a Ling-3.3-flash `config.json` byte slice.
pub fn parse_config_bytes(bytes: &[u8]) -> Result<Ling3Config, ModelError> {
    let root: RawRoot = serde_json::from_slice(bytes).map_err(|e| format_err(e.to_string()))?;

    let is_vl = match root.model_type.as_str() {
        "bailing_moe_v3_vl" => true,
        "bailing_hybrid" => false,
        other => {
            return Err(unsupported(format!(
                "model_type is {other:?}, expected \"bailing_moe_v3_vl\" or \"bailing_hybrid\""
            )));
        }
    };
    if root.tie_word_embeddings == Some(true) {
        return Err(unsupported("tie_word_embeddings must be false"));
    }
    if root.norm_query_embeds == Some(true) {
        return Err(unsupported("norm_query_embeds=true is not supported"));
    }

    let t = if is_vl {
        root.text_config.ok_or_else(|| format_err("bailing_moe_v3_vl requires text_config"))?
    } else {
        root.flat_text.ok_or_else(|| format_err("bailing_hybrid missing text fields"))?
    };

    if let Some(sub) = &t.model_type {
        if sub != "bailing_hybrid" {
            return Err(unsupported(format!("text_config.model_type is {sub:?}, expected \"bailing_hybrid\"")));
        }
    }

    let (weight_format, fp8_block_rows, fp8_block_cols) = parse_quant_config(root.quantization_config)?;

    // Reject unsupported architectural flags explicitly.
    if t.tie_word_embeddings {
        return Err(unsupported("text_config.tie_word_embeddings must be false"));
    }
    if t.use_qkv_bias {
        return Err(unsupported("use_qkv_bias=true is not supported"));
    }
    if t.use_bias {
        return Err(unsupported("use_bias=true is not supported"));
    }
    if t.use_attention_residual {
        return Err(unsupported("use_attention_residual=true is not supported"));
    }
    if t.use_power_adaptive_activation {
        return Err(unsupported("use_power_adaptive_activation=true is not supported"));
    }
    if t.use_latent_moe {
        return Err(unsupported("use_latent_moe=true is not supported"));
    }
    if t.use_mla_nope {
        return Err(unsupported("use_mla_nope=true is not supported"));
    }
    if !t.no_kda_lora {
        return Err(unsupported("no_kda_lora=false (low-rank KDA f/g projections) is not supported"));
    }
    if !t.kda_safe_gate {
        return Err(unsupported("kda_safe_gate=false is not supported"));
    }
    if !t.linear_silu {
        return Err(unsupported("linear_silu=false is not supported"));
    }
    if t.group_norm_size != 1 {
        return Err(unsupported(format!("group_norm_size is {}, expected 1", t.group_norm_size)));
    }
    if !t.rope_interleave || !t.indexer_rope_interleave {
        return Err(unsupported("non-interleaved RoPE is not supported for Ling-3.3"));
    }
    if t.rope_scaling.is_some() {
        return Err(unsupported("rope_scaling is not supported for Ling-3.3"));
    }
    if t.num_nextn_predict_layers != 0 {
        return Err(unsupported(format!(
            "num_nextn_predict_layers is {}; use external DSpark draft model via --draft",
            t.num_nextn_predict_layers
        )));
    }
    if let Some(act) = &t.hidden_act {
        if act != "silu" {
            return Err(unsupported(format!("hidden_act is {act:?}, expected \"silu\"")));
        }
    }
    if let Some(gran) = &t.gated_attention_proj_granularity_type {
        if gran != "head_wise" {
            return Err(unsupported(format!(
                "gated_attention_proj_granularity_type is {gran:?}, expected \"head_wise\""
            )));
        }
    }
    if !t.index_weighted_pooling {
        return Err(unsupported("index_weighted_pooling=false is not supported"));
    }
    if let Some(kn) = &t.index_k_norm_type {
        if kn != "LayerNorm" {
            return Err(unsupported(format!("index_k_norm_type is {kn:?}, expected \"LayerNorm\"")));
        }
    }
    for (field, val) in [("score_function", &t.score_function), ("scoring_func", &t.scoring_func)] {
        if let Some(s) = val {
            if s != "sigmoid" {
                return Err(unsupported(format!("{field} is {s:?}, expected \"sigmoid\"")));
            }
        }
    }
    if let Some(tm) = &t.topk_method {
        if tm != "noaux_tc" {
            return Err(unsupported(format!("topk_method is {tm:?}, expected \"noaux_tc\"")));
        }
    }
    if !t.moe_router_enable_expert_bias {
        return Err(unsupported("moe_router_enable_expert_bias=false is not supported"));
    }
    if !t.norm_topk_prob {
        return Err(unsupported("norm_topk_prob=false is not supported"));
    }
    if t.num_shared_experts != 1 {
        return Err(unsupported(format!("num_shared_experts is {}, expected 1", t.num_shared_experts)));
    }

    let num_hidden_layers = positive("num_hidden_layers", t.num_hidden_layers)?;
    let hidden_size = positive("hidden_size", t.hidden_size)?;
    let intermediate_size = positive("intermediate_size", t.intermediate_size)?;
    let vocab_size = positive("vocab_size", t.vocab_size)?;
    let max_position_embeddings = positive("max_position_embeddings", t.max_position_embeddings)?;
    if t.first_k_dense_replace > num_hidden_layers {
        return Err(format_err(format!(
            "first_k_dense_replace ({}) > num_hidden_layers ({num_hidden_layers})",
            t.first_k_dense_replace
        )));
    }

    let num_attention_heads = positive("num_attention_heads", t.num_attention_heads)?;
    let num_key_value_heads = positive("num_key_value_heads", t.num_key_value_heads)?;
    if num_key_value_heads != num_attention_heads {
        return Err(unsupported(format!(
            "num_key_value_heads ({num_key_value_heads}) != num_attention_heads ({num_attention_heads})"
        )));
    }
    let head_dim = positive("head_dim", t.head_dim)?;
    let q_lora_rank = positive("q_lora_rank", t.q_lora_rank)?;
    let kv_lora_rank = positive("kv_lora_rank", t.kv_lora_rank)?;
    let qk_nope_head_dim = positive("qk_nope_head_dim", t.qk_nope_head_dim)?;
    let qk_rope_head_dim = positive("qk_rope_head_dim", t.qk_rope_head_dim)?;
    let v_head_dim = positive("v_head_dim", t.v_head_dim)?;
    if !qk_rope_head_dim.is_multiple_of(2) {
        return Err(format_err(format!("qk_rope_head_dim ({qk_rope_head_dim}) must be even")));
    }
    if let Some(qkh) = t.qk_head_dim {
        if qkh != qk_nope_head_dim + qk_rope_head_dim {
            return Err(format_err(format!(
                "qk_head_dim ({qkh}) != qk_nope_head_dim + qk_rope_head_dim ({})",
                qk_nope_head_dim + qk_rope_head_dim
            )));
        }
    }
    if let Some(rdim) = t.rotary_dim {
        if rdim != qk_rope_head_dim {
            return Err(format_err(format!("rotary_dim ({rdim}) != qk_rope_head_dim ({qk_rope_head_dim})")));
        }
    }
    if let Some(prf) = t.partial_rotary_factor {
        if !prf.is_finite() || prf <= 0.0 || prf > 1.0 {
            return Err(format_err(format!("partial_rotary_factor ({prf}) out of (0, 1]")));
        }
    }
    let short_conv_kernel_size = positive("short_conv_kernel_size", t.short_conv_kernel_size)?;
    if !t.kda_lower_bound.is_finite() || t.kda_lower_bound >= 0.0 {
        return Err(format_err(format!("kda_lower_bound must be finite and < 0, got {}", t.kda_lower_bound)));
    }

    let index_n_heads = positive("index_n_heads", t.index_n_heads)?;
    let index_head_dim = positive("index_head_dim", t.index_head_dim)?;
    let index_topk = positive("index_topk", t.index_topk)?;
    let index_compress_ratio = positive("index_compress_ratio", t.index_compress_ratio)?;
    if qk_rope_head_dim > index_head_dim {
        return Err(format_err(format!(
            "qk_rope_head_dim ({qk_rope_head_dim}) must be <= index_head_dim ({index_head_dim})"
        )));
    }
    if !index_topk.is_multiple_of(index_compress_ratio) {
        return Err(format_err(format!(
            "index_topk ({index_topk}) must be divisible by index_compress_ratio ({index_compress_ratio})"
        )));
    }

    let num_experts = positive("num_experts", t.num_experts)?;
    let num_experts_per_tok = positive("num_experts_per_tok", t.num_experts_per_tok)?;
    let moe_intermediate_size = positive("moe_intermediate_size", t.moe_intermediate_size)?;
    let moe_shared_expert_intermediate_size =
        positive("moe_shared_expert_intermediate_size", t.moe_shared_expert_intermediate_size)?;
    let n_group = positive("n_group", t.n_group)?;
    let topk_group = positive("topk_group", t.topk_group)?;
    if !num_experts.is_multiple_of(n_group) {
        return Err(format_err(format!("num_experts ({num_experts}) must be divisible by n_group ({n_group})")));
    }
    if topk_group > n_group {
        return Err(format_err(format!("topk_group ({topk_group}) > n_group ({n_group})")));
    }
    if num_experts_per_tok > topk_group * (num_experts / n_group) {
        return Err(format_err(format!(
            "num_experts_per_tok ({num_experts_per_tok}) exceeds selected group capacity {}",
            topk_group * (num_experts / n_group)
        )));
    }

    let rms_norm_eps = positive_f32("rms_norm_eps", t.rms_norm_eps)?;
    let index_k_norm_eps = positive_f32("index_k_norm_eps", t.index_k_norm_eps.unwrap_or(rms_norm_eps))?;
    let rope_theta = positive_f32("rope_theta", t.rope_theta)?;
    let routed_scaling_factor = positive_f32("routed_scaling_factor", t.routed_scaling_factor)?;

    if t.layer_group_size.len() != num_hidden_layers {
        return Err(format_err(format!(
            "layer_group_size has {} entries, expected {num_hidden_layers}",
            t.layer_group_size.len()
        )));
    }
    let mut layer_kinds = Vec::with_capacity(num_hidden_layers);
    for (i, &g) in t.layer_group_size.iter().enumerate() {
        match g {
            1 => layer_kinds.push(Ling3LayerKind::Kda),
            0 => layer_kinds.push(Ling3LayerKind::Csa),
            other => {
                return Err(unsupported(format!("layer_group_size[{i}] is {other}, expected 0 (CSA) or 1 (KDA)")));
            }
        }
    }

    let expert_swiglu_limits =
        parse_swiglu_limits("expert_swiglu_limit_list", t.expert_swiglu_limit_list, num_hidden_layers)?;
    let share_expert_swiglu_limits =
        parse_swiglu_limits("share_expert_swiglu_limit_list", t.share_expert_swiglu_limit_list, num_hidden_layers)?;

    let mrope_section = match t.mrope_section {
        None => [qk_rope_head_dim / 6, qk_rope_head_dim / 6, qk_rope_head_dim / 2 - 2 * (qk_rope_head_dim / 6)],
        Some(v) => {
            if v.len() != 3 {
                return Err(format_err(format!("mrope_section has {} entries, expected 3", v.len())));
            }
            let sum = v[0] + v[1] + v[2];
            if sum * 2 != qk_rope_head_dim {
                return Err(format_err(format!(
                    "2 * sum(mrope_section) ({}) != qk_rope_head_dim ({qk_rope_head_dim})",
                    sum * 2
                )));
            }
            [v[0], v[1], v[2]]
        }
    };

    let vision = match root.vision_config {
        None => None,
        Some(vc) => Some(parse_vision_config(vc, hidden_size)?),
    };

    Ok(Ling3Config {
        weight_format,
        fp8_block_rows,
        fp8_block_cols,
        eos_token_id: t.eos_token_id,
        pad_token_id: t.pad_token_id,
        image_token_id: root.image_token_id,
        video_token_id: root.video_token_id,
        vision_start_token_id: root.vision_start_token_id,
        vision_end_token_id: root.vision_end_token_id,
        video_start_token_id: root.video_start_token_id,
        video_end_token_id: root.video_end_token_id,
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        first_k_dense_replace: t.first_k_dense_replace,
        max_position_embeddings,
        rms_norm_eps,
        rope_theta,
        mrope_section,
        use_interleaved_frame_timestamp: t.use_interleaved_frame_timestamp,
        num_attention_heads,
        head_dim,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        short_conv_kernel_size,
        kda_lower_bound: t.kda_lower_bound,
        index_n_heads,
        index_head_dim,
        index_topk,
        index_compress_ratio,
        index_k_norm_eps,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        moe_shared_expert_intermediate_size,
        num_shared_experts: t.num_shared_experts,
        n_group,
        topk_group,
        routed_scaling_factor,
        layer_kinds,
        expert_swiglu_limits,
        share_expert_swiglu_limits,
        vision,
    })
}

fn check_tensor(weights: &Weights, name: &str, dtype: DType, shape: &[usize]) -> Result<(), ModelError> {
    let info = weights.info(name)?;
    if info.dtype != dtype {
        return Err(ModelError::Format(format!("{name}: dtype is {:?}, expected {dtype:?}", info.dtype)));
    }
    if info.shape != shape {
        return Err(ModelError::Format(format!("{name}: shape is {:?}, expected {shape:?}", info.shape)));
    }
    Ok(())
}

fn check_scalar_f32(weights: &Weights, name: &str) -> Result<(), ModelError> {
    let info = weights.info(name)?;
    if info.dtype != F32 {
        return Err(ModelError::Format(format!("{name}: dtype is {:?}, expected F32", info.dtype)));
    }
    if !info.shape.is_empty() && info.shape.as_slice() != [1] {
        return Err(ModelError::Format(format!("{name}: shape is {:?}, expected [] or [1]", info.shape)));
    }
    Ok(())
}

fn check_linear(
    weights: &Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
    cfg: &Ling3Config,
) -> Result<(), ModelError> {
    let wname = format!("{prefix}.weight");
    match cfg.weight_format {
        Ling3WeightFormat::Bf16 => check_tensor(weights, &wname, BF16, &[rows, cols]),
        Ling3WeightFormat::Fp8Block128 | Ling3WeightFormat::Fp8Block128Nvfp4Experts => {
            check_tensor(weights, &wname, F8E4M3, &[rows, cols])?;
            let sname = format!("{prefix}.weight_scale_inv");
            let sr = rows.div_ceil(cfg.fp8_block_rows);
            let sc = cols.div_ceil(cfg.fp8_block_cols);
            check_tensor(weights, &sname, F32, &[sr, sc])
        }
    }
}

fn check_routed_expert_linear(
    weights: &Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
    cfg: &Ling3Config,
) -> Result<(), ModelError> {
    match cfg.weight_format {
        Ling3WeightFormat::Bf16 | Ling3WeightFormat::Fp8Block128 => check_linear(weights, prefix, rows, cols, cfg),
        Ling3WeightFormat::Fp8Block128Nvfp4Experts => {
            if !cols.is_multiple_of(16) {
                return Err(ModelError::Format(format!("{prefix}: NVFP4 cols ({cols}) must be a multiple of 16")));
            }
            check_tensor(weights, &format!("{prefix}.weight"), U8, &[rows, cols / 2])?;
            check_tensor(weights, &format!("{prefix}.weight_scale"), F8E4M3, &[rows, cols / 16])?;
            check_scalar_f32(weights, &format!("{prefix}.weight_scale_2"))
        }
    }
}

/// Validates every text backbone tensor implied by `cfg` (names, dtypes, and shapes).
pub fn validate_weights(weights: &Weights, cfg: &Ling3Config) -> Result<(), ModelError> {
    let h = cfg.hidden_size;
    check_tensor(weights, "model.word_embeddings.weight", BF16, &[cfg.vocab_size, h])?;
    check_tensor(weights, "model.norm.weight", BF16, &[h])?;
    check_tensor(weights, "lm_head.weight", BF16, &[cfg.vocab_size, h])?;

    let kda_dim = cfg.kda_proj_dim();
    let q_b_out = cfg.num_attention_heads * cfg.qk_head_dim();
    let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
    let csa_v_out = cfg.num_attention_heads * cfg.v_head_dim;

    for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
        let lp = format!("model.layers.{l}");
        check_tensor(weights, &format!("{lp}.input_layernorm.weight"), BF16, &[h])?;
        check_tensor(weights, &format!("{lp}.post_attention_layernorm.weight"), BF16, &[h])?;

        let ap = format!("{lp}.attention");
        match kind {
            Ling3LayerKind::Kda => {
                check_linear(weights, &format!("{ap}.q_proj"), kda_dim, h, cfg)?;
                check_linear(weights, &format!("{ap}.k_proj"), kda_dim, h, cfg)?;
                check_linear(weights, &format!("{ap}.v_proj"), kda_dim, h, cfg)?;
                check_linear(weights, &format!("{ap}.f_proj"), kda_dim, h, cfg)?;
                check_linear(weights, &format!("{ap}.g_proj"), kda_dim, h, cfg)?;
                check_linear(weights, &format!("{ap}.o_proj"), h, kda_dim, cfg)?;
                check_tensor(weights, &format!("{ap}.b_proj.weight"), BF16, &[cfg.num_attention_heads, h])?;
                check_tensor(
                    weights,
                    &format!("{ap}.q_conv1d.weight"),
                    BF16,
                    &[kda_dim, 1, cfg.short_conv_kernel_size],
                )?;
                check_tensor(
                    weights,
                    &format!("{ap}.k_conv1d.weight"),
                    BF16,
                    &[kda_dim, 1, cfg.short_conv_kernel_size],
                )?;
                check_tensor(
                    weights,
                    &format!("{ap}.v_conv1d.weight"),
                    BF16,
                    &[kda_dim, 1, cfg.short_conv_kernel_size],
                )?;
                check_tensor(weights, &format!("{ap}.A_log"), F32, &[cfg.num_attention_heads])?;
                check_tensor(weights, &format!("{ap}.dt_bias"), F32, &[kda_dim])?;
                check_tensor(weights, &format!("{ap}.o_norm.weight"), BF16, &[cfg.head_dim])?;
            }
            Ling3LayerKind::Csa => {
                check_linear(weights, &format!("{ap}.q_a_proj"), cfg.q_lora_rank, h, cfg)?;
                check_tensor(weights, &format!("{ap}.q_a_layernorm.weight"), BF16, &[cfg.q_lora_rank])?;
                check_linear(weights, &format!("{ap}.q_b_proj"), q_b_out, cfg.q_lora_rank, cfg)?;
                check_linear(weights, &format!("{ap}.kv_a_proj_with_mqa"), kv_a_out, h, cfg)?;
                check_tensor(weights, &format!("{ap}.kv_a_layernorm.weight"), BF16, &[cfg.kv_lora_rank])?;
                check_tensor(
                    weights,
                    &format!("{ap}.w_kc"),
                    BF16,
                    &[cfg.num_attention_heads, cfg.qk_nope_head_dim, cfg.kv_lora_rank],
                )?;
                check_tensor(
                    weights,
                    &format!("{ap}.w_vc"),
                    BF16,
                    &[cfg.num_attention_heads, cfg.kv_lora_rank, cfg.v_head_dim],
                )?;
                check_tensor(weights, &format!("{ap}.g_proj.weight"), BF16, &[cfg.num_attention_heads, h])?;
                check_linear(weights, &format!("{ap}.dense"), h, csa_v_out, cfg)?;

                let ip = format!("{ap}.indexer");
                check_tensor(
                    weights,
                    &format!("{ip}.wq_b.weight"),
                    BF16,
                    &[cfg.index_n_heads * cfg.index_head_dim, cfg.q_lora_rank],
                )?;
                check_tensor(weights, &format!("{ip}.wk.weight"), BF16, &[cfg.index_head_dim, h])?;
                check_tensor(weights, &format!("{ip}.wk_gate.weight"), BF16, &[cfg.index_head_dim, h])?;
                check_tensor(
                    weights,
                    &format!("{ip}.wk_gate_ape"),
                    BF16,
                    &[cfg.index_compress_ratio, cfg.index_head_dim],
                )?;
                check_tensor(weights, &format!("{ip}.k_norm.weight"), BF16, &[cfg.index_head_dim])?;
                check_tensor(weights, &format!("{ip}.k_norm.bias"), BF16, &[cfg.index_head_dim])?;
                check_tensor(weights, &format!("{ip}.weights_proj.weight"), BF16, &[cfg.index_n_heads, h])?;
            }
        }

        let mp = format!("{lp}.mlp");
        if !cfg.is_moe_layer(l) {
            check_linear(weights, &format!("{mp}.gate_proj"), cfg.intermediate_size, h, cfg)?;
            check_linear(weights, &format!("{mp}.up_proj"), cfg.intermediate_size, h, cfg)?;
            check_linear(weights, &format!("{mp}.down_proj"), h, cfg.intermediate_size, cfg)?;
        } else {
            check_tensor(weights, &format!("{mp}.gate.weight"), BF16, &[cfg.num_experts, h])?;
            check_tensor(weights, &format!("{mp}.gate.expert_bias"), F32, &[cfg.num_experts])?;
            let si = cfg.moe_shared_expert_intermediate_size;
            check_linear(weights, &format!("{mp}.shared_experts.gate_proj"), si, h, cfg)?;
            check_linear(weights, &format!("{mp}.shared_experts.up_proj"), si, h, cfg)?;
            check_linear(weights, &format!("{mp}.shared_experts.down_proj"), h, si, cfg)?;
            let ei = cfg.moe_intermediate_size;
            for e in 0..cfg.num_experts {
                let ep = format!("{mp}.experts.{e}");
                check_routed_expert_linear(weights, &format!("{ep}.gate_proj"), ei, h, cfg)?;
                check_routed_expert_linear(weights, &format!("{ep}.up_proj"), ei, h, cfg)?;
                check_routed_expert_linear(weights, &format!("{ep}.down_proj"), h, ei, cfg)?;
            }
        }
    }
    Ok(())
}

/// Validates every vision encoder and multimodal projector tensor implied by `cfg.vision`.
pub fn validate_vision_weights(weights: &Weights, cfg: &Ling3Config) -> Result<(), ModelError> {
    let Some(v) = cfg.vision else {
        return Ok(());
    };
    let vh = v.hidden_size;
    let vi = v.intermediate_size;
    check_tensor(
        weights,
        "model.visual.patch_embed.proj.weight",
        BF16,
        &[vh, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size],
    )?;
    check_tensor(weights, "model.visual.patch_embed.proj.bias", BF16, &[vh])?;
    check_tensor(weights, "model.visual.pos_embed.weight", BF16, &[v.num_position_embeddings, vh])?;
    check_tensor(weights, "model.visual.merger.norm.weight", BF16, &[vh])?;
    check_tensor(weights, "model.visual.merger.norm.bias", BF16, &[vh])?;

    for b in 0..v.depth {
        let bp = format!("model.visual.blocks.{b}");
        check_tensor(weights, &format!("{bp}.norm1.weight"), BF16, &[vh])?;
        check_tensor(weights, &format!("{bp}.norm1.bias"), BF16, &[vh])?;
        check_tensor(weights, &format!("{bp}.norm2.weight"), BF16, &[vh])?;
        check_tensor(weights, &format!("{bp}.norm2.bias"), BF16, &[vh])?;
        check_tensor(weights, &format!("{bp}.attn.qkv.weight"), BF16, &[3 * vh, vh])?;
        check_tensor(weights, &format!("{bp}.attn.qkv.bias"), BF16, &[3 * vh])?;
        check_tensor(weights, &format!("{bp}.attn.proj.weight"), BF16, &[vh, vh])?;
        check_tensor(weights, &format!("{bp}.attn.proj.bias"), BF16, &[vh])?;
        check_tensor(weights, &format!("{bp}.mlp.linear_fc1.weight"), BF16, &[vi, vh])?;
        check_tensor(weights, &format!("{bp}.mlp.linear_fc1.bias"), BF16, &[vi])?;
        check_tensor(weights, &format!("{bp}.mlp.linear_fc2.weight"), BF16, &[vh, vi])?;
        check_tensor(weights, &format!("{bp}.mlp.linear_fc2.bias"), BF16, &[vh])?;
    }

    let h = cfg.hidden_size;
    check_tensor(weights, "linear_proj.0.weight", BF16, &[h, v.out_hidden_size])?;
    check_tensor(weights, "linear_proj.0.bias", BF16, &[h])?;
    check_tensor(weights, "linear_proj.2.weight", BF16, &[h, h])?;
    check_tensor(weights, "linear_proj.2.bias", BF16, &[h])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::{model_kind, ModelKind};
    use crate::testutil::{TempDir, TinyModel};

    fn write_json(dir: &TempDir, val: &serde_json::Value) {
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec_pretty(val).unwrap()).unwrap();
    }

    #[test]
    fn loads_and_validates_tiny_bf16_and_fp8_fixtures() {
        let d_bf16 = TinyModel::ling3().write();
        assert_eq!(model_kind(d_bf16.path()).unwrap(), ModelKind::Ling3);
        let cfg = load_config(d_bf16.path()).unwrap();
        assert_eq!(cfg.weight_format, Ling3WeightFormat::Bf16);
        assert_eq!(cfg.num_hidden_layers, 4);
        assert_eq!(cfg.first_k_dense_replace, 1);
        assert_eq!(
            cfg.layer_kinds,
            vec![Ling3LayerKind::Kda, Ling3LayerKind::Kda, Ling3LayerKind::Kda, Ling3LayerKind::Csa]
        );
        assert_eq!(cfg.expert_swiglu_limits, vec![0.0, 0.0, 10.0, 10.0]);
        assert!(cfg.vision.is_some());
        let w = Weights::open_dir(d_bf16.path()).unwrap();
        validate_weights(&w, &cfg).unwrap();
        validate_vision_weights(&w, &cfg).unwrap();

        let d_fp8 = TinyModel::ling3_fp8().write();
        assert_eq!(model_kind(d_fp8.path()).unwrap(), ModelKind::Ling3);
        let cfg_fp8 = load_config(d_fp8.path()).unwrap();
        assert_eq!(cfg_fp8.weight_format, Ling3WeightFormat::Fp8Block128);
        assert_eq!((cfg_fp8.fp8_block_rows, cfg_fp8.fp8_block_cols), (16, 16));
        let w_fp8 = Weights::open_dir(d_fp8.path()).unwrap();
        validate_weights(&w_fp8, &cfg_fp8).unwrap();
        validate_vision_weights(&w_fp8, &cfg_fp8).unwrap();
    }

    #[test]
    fn rejects_unsupported_config_options() {
        let d = TinyModel::ling3().write();
        let base: serde_json::Value =
            serde_json::from_slice(&std::fs::read(d.path().join("config.json")).unwrap()).unwrap();

        let bad_cases: &[(&str, serde_json::Value)] = &[
            ("use_attention_residual", serde_json::json!(true)),
            ("use_power_adaptive_activation", serde_json::json!(true)),
            ("use_latent_moe", serde_json::json!(true)),
            ("no_kda_lora", serde_json::json!(false)),
            ("kda_safe_gate", serde_json::json!(false)),
            ("use_mla_nope", serde_json::json!(true)),
            ("use_bias", serde_json::json!(true)),
            ("use_qkv_bias", serde_json::json!(true)),
            ("rope_interleave", serde_json::json!(false)),
            ("index_weighted_pooling", serde_json::json!(false)),
            ("moe_router_enable_expert_bias", serde_json::json!(false)),
            ("norm_topk_prob", serde_json::json!(false)),
            ("score_function", serde_json::json!("softmax")),
            ("gated_attention_proj_granularity_type", serde_json::json!("element_wise")),
            ("num_shared_experts", serde_json::json!(2)),
            ("num_nextn_predict_layers", serde_json::json!(1)),
            ("layer_group_size", serde_json::json!([1, 1, 2, 0])),
        ];

        for (key, val) in bad_cases {
            let mut v = base.clone();
            v["text_config"][*key] = val.clone();
            write_json(&d, &v);
            assert!(load_config(d.path()).is_err(), "config loader must reject text_config.{key} = {val}");
        }

        // Also refuse non-empty deepstack_visual_indexes and bad quant_method.
        let mut v = base.clone();
        v["vision_config"]["deepstack_visual_indexes"] = serde_json::json!([0]);
        write_json(&d, &v);
        assert!(load_config(d.path()).is_err());

        let mut v = base;
        v["quantization_config"] = serde_json::json!({"quant_method": "awq", "weight_block_size": [128, 128]});
        write_json(&d, &v);
        assert!(load_config(d.path()).is_err());
    }

    #[test]
    fn rejects_mismatched_scale_shape_in_fp8_weights() {
        let d = TinyModel::ling3_fp8().write();
        let mut cfg = load_config(d.path()).unwrap();
        let w = Weights::open_dir(d.path()).unwrap();
        validate_weights(&w, &cfg).unwrap();
        // Mismatched FP8 block size must fail scale shape validation.
        cfg.fp8_block_rows = 128;
        cfg.fp8_block_cols = 128;
        assert!(validate_weights(&w, &cfg).is_err());
    }
}

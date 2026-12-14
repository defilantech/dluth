//! Configuration and strict weight validation for DeepSeek-V4.1-Flash (`model_type = "deepseek_v41"`).
//!
//! DeepSeek-V4.1-Flash combines:
//! - 40-layer MoE backbone (384 routed experts, 1 shared expert, `sqrtsoftplus` + bias routing,
//!   clamped SwiGLU) with lagged 4-stream Sinkhorn hyper-connections;
//! - Sliding-window latent attention paired with 4 shared compressed-KV sources (`compress_ratios`
//!   2 and 1), 8 two-level sparse indexers, YaRN RoPE, per-head attention sinks, and grouped
//!   low-rank output projections;
//! - Engram n-gram conditional memory tables at selected layers (MXFP8 on disk);
//! - Optional 32-layer ViT (`vision_config`) and 3-layer DSpark draft stack (`mtp.*`).
//!
//! The loader refuses any field value the engine does not implement.

use crate::error::ModelError;
use crate::weights::Weights;
use dluth_core::DType::{self, BF16, F32, F8E4M3, F8E8M0, I8};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::Path;

/// Stored weight format of a DeepSeek-V4.1-Flash checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeepseekV41WeightFormat {
    /// Unquantized BF16 checkpoint (no `quantization_config`, e.g. tiny debugging fixtures).
    Bf16,
    /// Released mixed-precision checkpoint: 2D `[32, 32]` UE8M0 FP8 dense/attention/shared
    /// linears, `1x32` UE8M0 MXFP4 (`I8` packed E2M1) routed experts, and `1x32` UE8M0 MXFP8
    /// Engram embedding tables.
    Fp8Mxfp4,
}

/// MoE router scoring function (`scoring_func`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoringFunc {
    SqrtSoftplus,
    Sigmoid,
    Softmax,
}

/// YaRN rotary position scaling for compressed-KV attention layers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RopeScaling {
    pub factor: f32,
    pub beta_fast: f32,
    pub beta_slow: f32,
    pub original_max_position_embeddings: usize,
}

/// Configuration of the DeepSeek-V4.1 Vision Transformer (`vision_config`), when present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeepseekV41VisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
    pub downsample_ratio: usize,
    pub max_image_tokens: usize,
    pub min_pixels: usize,
    pub max_wh_ratio: Option<usize>,
}

/// Validated configuration of a DeepSeek-V4.1-Flash checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct DeepseekV41Config {
    pub weight_format: DeepseekV41WeightFormat,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub pad_token_id: u32,
    pub image_token_id: Option<u32>,

    pub vocab_size: usize,
    pub hidden_size: usize,
    pub moe_intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub q_lora_rank: usize,
    pub o_lora_rank: usize,
    pub o_groups: usize,
    pub swiglu_limit: f32,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: usize,
    pub rope_theta: f32,
    pub rope_scaling: Option<RopeScaling>,

    pub n_routed_experts: usize,
    pub n_shared_experts: usize,
    pub num_experts_per_tok: usize,
    pub scoring_func: ScoringFunc,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor: f32,

    pub sliding_window: usize,
    pub compress_ratios: Vec<usize>,
    pub compress_rope_theta: f32,
    pub kv_source_layer_ids: Vec<usize>,
    pub index_source_layer_ids: Vec<usize>,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub candidate_source_layer_id: Option<usize>,
    pub candidate_topk_blocks: usize,
    pub candidate_block_size: usize,

    pub hc_mult: usize,
    pub hc_sinkhorn_iters: usize,
    pub hc_eps: f32,

    pub engram_layer_ids: Vec<usize>,
    pub engram_num_embeddings: Vec<usize>,
    pub engram_max_ngram_size: usize,
    pub engram_vocab_size: usize,
    pub engram_n_heads: usize,
    pub engram_head_dim: usize,
    pub engram_pad_token_id: u32,
    pub engram_compressed_vocab_size: usize,

    pub num_nextn_predict_layers: usize,
    pub dspark_block_size: usize,
    pub dspark_noise_token_id: u32,
    pub dspark_target_layer_ids: Vec<usize>,
    pub dspark_markov_rank: usize,
    pub dspark_n_routed_experts: usize,
    pub dspark_num_experts_per_tok: usize,

    pub vision: Option<DeepseekV41VisionConfig>,
}

impl DeepseekV41Config {
    /// Number of heads per output-projection group (`num_attention_heads / o_groups`).
    pub fn heads_per_o_group(&self) -> usize {
        self.num_attention_heads / self.o_groups
    }

    /// Number of hyper-connection projection outputs (`(2 + hc_mult) * hc_mult`).
    pub fn mix_hc(&self) -> usize {
        (2 + self.hc_mult) * self.hc_mult
    }

    /// Engram projection input width (`(engram_max_ngram_size - 1) * engram_n_heads * engram_head_dim`).
    pub fn engram_in_dim(&self) -> usize {
        self.engram_max_ngram_size.saturating_sub(1) * self.engram_n_heads * self.engram_head_dim
    }

    /// Engram projection output width (`(hc_mult + 1) * hidden_size`).
    pub fn engram_out_dim(&self) -> usize {
        (self.hc_mult + 1) * self.hidden_size
    }
}

#[derive(Deserialize)]
struct RawRoot {
    model_type: String,
    #[serde(default)]
    architectures: Option<Vec<String>>,
    #[serde(default)]
    dtype: Option<String>,
    #[serde(default)]
    torch_dtype: Option<String>,
    bos_token_id: u32,
    eos_token_id: u32,
    #[serde(default)]
    pad_token_id: Option<u32>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    quantization_config: Option<RawQuantConfig>,
    text_config: RawTextConfig,
    #[serde(default)]
    vision_config: Option<RawVisionConfig>,
}

#[derive(Deserialize)]
struct RawQuantConfig {
    quant_method: String,
    activation_scheme: String,
    weight_block_size: Vec<usize>,
    scale_fmt: String,
    expert_dtype: String,
}

#[derive(Deserialize)]
struct RawRopeScaling {
    rope_type: String,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    original_max_position_embeddings: usize,
}

#[derive(Deserialize)]
struct RawTextConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    moe_intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    qk_rope_head_dim: usize,
    q_lora_rank: usize,
    o_lora_rank: usize,
    o_groups: usize,
    hidden_act: String,
    #[serde(default)]
    swiglu_limit: f32,
    rms_norm_eps: f32,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    attention_dropout: f32,
    #[serde(default)]
    tie_word_embeddings: bool,
    max_position_embeddings: usize,
    rope_theta: f32,
    #[serde(default)]
    rope_scaling: Option<RawRopeScaling>,

    n_routed_experts: usize,
    n_shared_experts: usize,
    num_experts_per_tok: usize,
    scoring_func: String,
    topk_method: String,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,

    sliding_window: usize,
    compress_ratios: Vec<usize>,
    compress_rope_theta: f32,
    kv_source_layer_ids: Vec<usize>,
    index_source_layer_ids: Vec<usize>,
    index_n_heads: usize,
    index_head_dim: usize,
    index_topk: usize,
    #[serde(default)]
    candidate_source_layer_id: Option<i64>,
    #[serde(default)]
    candidate_topk_blocks: usize,
    #[serde(default)]
    candidate_block_size: usize,

    hc_mult: usize,
    hc_sinkhorn_iters: usize,
    hc_eps: f32,

    #[serde(default)]
    engram_layer_ids: Vec<usize>,
    #[serde(default)]
    engram_num_embeddings: Vec<usize>,
    #[serde(default)]
    engram_max_ngram_size: usize,
    #[serde(default)]
    engram_vocab_size: usize,
    #[serde(default)]
    engram_n_heads: usize,
    #[serde(default)]
    engram_head_dim: usize,
    #[serde(default)]
    engram_pad_token_id: u32,
    #[serde(default)]
    engram_compressed_vocab_size: usize,

    #[serde(default)]
    num_nextn_predict_layers: usize,
    #[serde(default)]
    dspark_block_size: usize,
    #[serde(default)]
    dspark_noise_token_id: u32,
    #[serde(default)]
    dspark_target_layer_ids: Vec<usize>,
    #[serde(default)]
    dspark_markov_rank: usize,
    #[serde(default)]
    dspark_n_routed_experts: usize,
    #[serde(default)]
    dspark_num_experts_per_tok: usize,
}

#[derive(Deserialize)]
struct RawVisionConfig {
    model_type: String,
    num_hidden_layers: usize,
    hidden_size: usize,
    num_attention_heads: usize,
    intermediate_size: usize,
    patch_size: usize,
    rope_theta: f32,
    downsample_ratio: usize,
    max_image_tokens: usize,
    min_pixels: usize,
    #[serde(default)]
    max_wh_ratio: Option<usize>,
}

fn unsupported(msg: impl Into<String>) -> ModelError {
    ModelError::Unsupported(format!("config.json: {}", msg.into()))
}

fn positive(name: &str, v: usize) -> Result<usize, ModelError> {
    if v == 0 {
        return Err(ModelError::Format(format!("config.json: {name} must be positive")));
    }
    Ok(v)
}

fn positive_f32(name: &str, v: f32) -> Result<f32, ModelError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(ModelError::Format(format!("config.json: {name} must be finite and positive, got {v}")));
    }
    Ok(v)
}

fn check_sorted_unique(name: &str, ids: &[usize], upper: usize) -> Result<(), ModelError> {
    for (i, &id) in ids.iter().enumerate() {
        if id >= upper {
            return Err(ModelError::Format(format!("config.json: {name} entry {id} is out of range 0..{upper}")));
        }
        if i > 0 && id <= ids[i - 1] {
            return Err(ModelError::Format(format!("config.json: {name} must be strictly ascending: {ids:?}")));
        }
    }
    Ok(())
}

fn check_block32(name: &str, v: usize) -> Result<(), ModelError> {
    if !v.is_multiple_of(32) {
        return Err(unsupported(format!("{name} = {v} must be a multiple of 32 for FP8/MXFP4 block scaling")));
    }
    Ok(())
}

/// Reads and validates `<dir>/config.json` for a DeepSeek-V4.1-Flash checkpoint.
pub fn load_config(dir: &Path) -> Result<DeepseekV41Config, ModelError> {
    let path = dir.join("config.json");
    let text = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    let raw: RawRoot = serde_json::from_slice(&text).map_err(|e| ModelError::Format(format!("config.json: {e}")))?;

    if raw.model_type != "deepseek_v41" {
        return Err(unsupported(format!("model_type is {:?}, expected \"deepseek_v41\"", raw.model_type)));
    }
    if let Some(archs) = &raw.architectures {
        if !archs.iter().any(|a| a == "DeepseekV41ForCausalLM") {
            return Err(unsupported(format!("architectures {archs:?} does not include \"DeepseekV41ForCausalLM\"")));
        }
    }
    let dtype = raw.dtype.as_deref().or(raw.torch_dtype.as_deref()).unwrap_or("bfloat16");
    if dtype != "bfloat16" {
        return Err(unsupported(format!("dtype is {dtype:?}, expected \"bfloat16\"")));
    }

    let weight_format = match raw.quantization_config {
        None => DeepseekV41WeightFormat::Bf16,
        Some(q) => {
            if q.quant_method != "fp8" {
                return Err(unsupported(format!("quant_method is {:?}, expected \"fp8\"", q.quant_method)));
            }
            if q.activation_scheme != "dynamic" {
                return Err(unsupported(format!(
                    "activation_scheme is {:?}, expected \"dynamic\"",
                    q.activation_scheme
                )));
            }
            if q.weight_block_size != [32, 32] {
                return Err(unsupported(format!("weight_block_size is {:?}, expected [32, 32]", q.weight_block_size)));
            }
            if q.scale_fmt != "ue8m0" {
                return Err(unsupported(format!("scale_fmt is {:?}, expected \"ue8m0\"", q.scale_fmt)));
            }
            if q.expert_dtype != "fp4" {
                return Err(unsupported(format!("expert_dtype is {:?}, expected \"fp4\"", q.expert_dtype)));
            }
            DeepseekV41WeightFormat::Fp8Mxfp4
        }
    };

    let t = raw.text_config;
    if t.model_type != "deepseek_v41_text" {
        return Err(unsupported(format!(
            "text_config.model_type is {:?}, expected \"deepseek_v41_text\"",
            t.model_type
        )));
    }
    if t.hidden_act != "silu" {
        return Err(unsupported(format!("hidden_act is {:?}, expected \"silu\"", t.hidden_act)));
    }
    if t.attention_bias {
        return Err(unsupported("attention_bias = true is not supported"));
    }
    if t.attention_dropout != 0.0 {
        return Err(unsupported(format!("attention_dropout = {} must be 0.0", t.attention_dropout)));
    }
    if t.tie_word_embeddings {
        return Err(unsupported("tie_word_embeddings = true is not supported"));
    }
    if t.num_key_value_heads != 1 {
        return Err(unsupported(format!("num_key_value_heads is {}, expected 1 (latent KV)", t.num_key_value_heads)));
    }
    if t.n_shared_experts != 1 {
        return Err(unsupported(format!("n_shared_experts is {}, expected 1", t.n_shared_experts)));
    }
    if t.topk_method != "noaux_tc" {
        return Err(unsupported(format!("topk_method is {:?}, expected \"noaux_tc\"", t.topk_method)));
    }
    let scoring_func = match t.scoring_func.as_str() {
        "sqrtsoftplus" => ScoringFunc::SqrtSoftplus,
        "sigmoid" => ScoringFunc::Sigmoid,
        "softmax" => ScoringFunc::Softmax,
        other => return Err(unsupported(format!("scoring_func {other:?} is not supported"))),
    };

    let vocab_size = positive("vocab_size", t.vocab_size)?;
    let hidden_size = positive("hidden_size", t.hidden_size)?;
    let moe_intermediate_size = positive("moe_intermediate_size", t.moe_intermediate_size)?;
    let num_hidden_layers = positive("num_hidden_layers", t.num_hidden_layers)?;
    let num_attention_heads = positive("num_attention_heads", t.num_attention_heads)?;
    let head_dim = positive("head_dim", t.head_dim)?;
    let qk_rope_head_dim = positive("qk_rope_head_dim", t.qk_rope_head_dim)?;
    let q_lora_rank = positive("q_lora_rank", t.q_lora_rank)?;
    let o_lora_rank = positive("o_lora_rank", t.o_lora_rank)?;
    let o_groups = positive("o_groups", t.o_groups)?;
    let max_position_embeddings = positive("max_position_embeddings", t.max_position_embeddings)?;
    let n_routed_experts = positive("n_routed_experts", t.n_routed_experts)?;
    let num_experts_per_tok = positive("num_experts_per_tok", t.num_experts_per_tok)?;
    let sliding_window = positive("sliding_window", t.sliding_window)?;
    let index_n_heads = positive("index_n_heads", t.index_n_heads)?;
    let index_head_dim = positive("index_head_dim", t.index_head_dim)?;
    let index_topk = positive("index_topk", t.index_topk)?;
    let hc_mult = positive("hc_mult", t.hc_mult)?;
    let hc_sinkhorn_iters = positive("hc_sinkhorn_iters", t.hc_sinkhorn_iters)?;

    if !num_attention_heads.is_multiple_of(o_groups) {
        return Err(ModelError::Format(format!(
            "config.json: num_attention_heads ({num_attention_heads}) must be divisible by o_groups ({o_groups})"
        )));
    }
    if qk_rope_head_dim >= head_dim || !qk_rope_head_dim.is_multiple_of(2) {
        return Err(ModelError::Format(format!(
            "config.json: qk_rope_head_dim ({qk_rope_head_dim}) must be even and < head_dim ({head_dim})"
        )));
    }
    if qk_rope_head_dim > index_head_dim {
        return Err(ModelError::Format(format!(
            "config.json: qk_rope_head_dim ({qk_rope_head_dim}) must be <= index_head_dim ({index_head_dim})"
        )));
    }
    if num_experts_per_tok > n_routed_experts {
        return Err(ModelError::Format(format!(
            "config.json: num_experts_per_tok ({num_experts_per_tok}) > n_routed_experts ({n_routed_experts})"
        )));
    }
    if !t.swiglu_limit.is_finite() || t.swiglu_limit < 0.0 {
        return Err(ModelError::Format(format!(
            "config.json: swiglu_limit must be finite and >= 0, got {}",
            t.swiglu_limit
        )));
    }
    let rms_norm_eps = positive_f32("rms_norm_eps", t.rms_norm_eps)?;
    let rope_theta = positive_f32("rope_theta", t.rope_theta)?;
    let compress_rope_theta = positive_f32("compress_rope_theta", t.compress_rope_theta)?;
    let routed_scaling_factor = positive_f32("routed_scaling_factor", t.routed_scaling_factor)?;
    let hc_eps = positive_f32("hc_eps", t.hc_eps)?;

    let rope_scaling = match t.rope_scaling {
        None => None,
        Some(rs) => {
            if rs.rope_type != "yarn" {
                return Err(unsupported(format!("rope_scaling.rope_type is {:?}, expected \"yarn\"", rs.rope_type)));
            }
            Some(RopeScaling {
                factor: positive_f32("rope_scaling.factor", rs.factor)?,
                beta_fast: positive_f32("rope_scaling.beta_fast", rs.beta_fast)?,
                beta_slow: positive_f32("rope_scaling.beta_slow", rs.beta_slow)?,
                original_max_position_embeddings: positive(
                    "rope_scaling.original_max_position_embeddings",
                    rs.original_max_position_embeddings,
                )?,
            })
        }
    };

    let expected_ratios = num_hidden_layers + t.num_nextn_predict_layers;
    if t.compress_ratios.len() != expected_ratios {
        return Err(ModelError::Format(format!(
            "config.json: compress_ratios has {} entries, expected {expected_ratios}",
            t.compress_ratios.len()
        )));
    }
    for (i, &r) in t.compress_ratios.iter().enumerate() {
        if r > 2 {
            return Err(unsupported(format!("compress_ratios[{i}] = {r}, only 0, 1, 2 are supported")));
        }
        if i >= num_hidden_layers && r != 0 {
            return Err(unsupported(format!("MTP layer {i} compress_ratio must be 0, got {r}")));
        }
    }
    check_sorted_unique("kv_source_layer_ids", &t.kv_source_layer_ids, num_hidden_layers)?;
    check_sorted_unique("index_source_layer_ids", &t.index_source_layer_ids, num_hidden_layers)?;
    let kv_set: BTreeSet<usize> = t.kv_source_layer_ids.iter().copied().collect();
    let idx_set: BTreeSet<usize> = t.index_source_layer_ids.iter().copied().collect();
    for &l in &t.kv_source_layer_ids {
        if t.compress_ratios[l] == 0 {
            return Err(ModelError::Format(format!("config.json: kv_source_layer {l} has compress_ratio 0")));
        }
        if !idx_set.contains(&l) {
            return Err(ModelError::Format(format!(
                "config.json: kv_source_layer {l} must also be in index_source_layer_ids"
            )));
        }
    }
    for &l in &t.index_source_layer_ids {
        if t.compress_ratios[l] == 0 {
            return Err(ModelError::Format(format!("config.json: index_source_layer {l} has compress_ratio 0")));
        }
    }
    // Every layer with compress_ratio > 0 must have an active KV source and index source at or before it.
    let mut active_ratio = 0usize;
    for (l, &r) in t.compress_ratios.iter().enumerate().take(num_hidden_layers) {
        if r > 0 {
            if kv_set.contains(&l) {
                active_ratio = r;
            } else if active_ratio != r {
                return Err(ModelError::Format(format!(
                    "config.json: layer {l} has compress_ratio {r} with no preceding kv_source of the same ratio"
                )));
            }
        }
    }

    let candidate_source_layer_id = match t.candidate_source_layer_id {
        None => None,
        Some(v) if v < 0 => None,
        Some(v) => {
            let l = usize::try_from(v).map_err(|_| ModelError::Format("candidate_source_layer_id overflow".into()))?;
            if !idx_set.contains(&l) {
                return Err(ModelError::Format(format!(
                    "config.json: candidate_source_layer_id ({l}) must be in index_source_layer_ids"
                )));
            }
            positive("candidate_topk_blocks", t.candidate_topk_blocks)?;
            positive("candidate_block_size", t.candidate_block_size)?;
            Some(l)
        }
    };

    check_sorted_unique("engram_layer_ids", &t.engram_layer_ids, num_hidden_layers)?;
    if t.engram_layer_ids.len() != t.engram_num_embeddings.len() {
        return Err(ModelError::Format(format!(
            "config.json: engram_layer_ids ({}) and engram_num_embeddings ({}) lengths differ",
            t.engram_layer_ids.len(),
            t.engram_num_embeddings.len()
        )));
    }
    if !t.engram_layer_ids.is_empty() {
        if t.engram_max_ngram_size < 2 {
            return Err(ModelError::Format("config.json: engram_max_ngram_size must be >= 2".into()));
        }
        positive("engram_vocab_size", t.engram_vocab_size)?;
        positive("engram_n_heads", t.engram_n_heads)?;
        positive("engram_head_dim", t.engram_head_dim)?;
        positive("engram_compressed_vocab_size", t.engram_compressed_vocab_size)?;
        for (i, &rows) in t.engram_num_embeddings.iter().enumerate() {
            positive(&format!("engram_num_embeddings[{i}]"), rows)?;
        }
    }

    if t.num_nextn_predict_layers > 0 {
        positive("dspark_block_size", t.dspark_block_size)?;
        positive("dspark_markov_rank", t.dspark_markov_rank)?;
        let d_routed = positive("dspark_n_routed_experts", t.dspark_n_routed_experts)?;
        let d_active = positive("dspark_num_experts_per_tok", t.dspark_num_experts_per_tok)?;
        if d_active > d_routed {
            return Err(ModelError::Format("config.json: dspark_num_experts_per_tok > dspark_n_routed_experts".into()));
        }
        if t.dspark_target_layer_ids.is_empty() {
            return Err(ModelError::Format("config.json: dspark_target_layer_ids must be non-empty".into()));
        }
        check_sorted_unique("dspark_target_layer_ids", &t.dspark_target_layer_ids, num_hidden_layers)?;
    }

    if weight_format == DeepseekV41WeightFormat::Fp8Mxfp4 {
        check_block32("hidden_size", hidden_size)?;
        check_block32("moe_intermediate_size", moe_intermediate_size)?;
        check_block32("head_dim", head_dim)?;
        check_block32("q_lora_rank", q_lora_rank)?;
        check_block32("o_lora_rank", o_lora_rank)?;
        check_block32("o_groups * o_lora_rank", o_groups * o_lora_rank)?;
        check_block32("heads_per_o_group * head_dim", (num_attention_heads / o_groups) * head_dim)?;
        check_block32("index_n_heads * index_head_dim", index_n_heads * index_head_dim)?;
        if !t.engram_layer_ids.is_empty() {
            check_block32("engram_head_dim", t.engram_head_dim)?;
            check_block32("engram_in_dim", (t.engram_max_ngram_size - 1) * t.engram_n_heads * t.engram_head_dim)?;
        }
    }

    let vision = match raw.vision_config {
        None => None,
        Some(v) => {
            if v.model_type != "deepseek_v41_vision" {
                return Err(unsupported(format!(
                    "vision_config.model_type is {:?}, expected \"deepseek_v41_vision\"",
                    v.model_type
                )));
            }
            let v_hidden = positive("vision_config.hidden_size", v.hidden_size)?;
            let v_heads = positive("vision_config.num_attention_heads", v.num_attention_heads)?;
            if !v_hidden.is_multiple_of(v_heads) || !(v_hidden / v_heads).is_multiple_of(4) {
                return Err(ModelError::Format(format!(
                    "config.json: vision head_dim ({v_hidden} / {v_heads}) must be a multiple of 4 for 2D RoPE"
                )));
            }
            Some(DeepseekV41VisionConfig {
                num_hidden_layers: positive("vision_config.num_hidden_layers", v.num_hidden_layers)?,
                hidden_size: v_hidden,
                num_attention_heads: v_heads,
                intermediate_size: positive("vision_config.intermediate_size", v.intermediate_size)?,
                patch_size: positive("vision_config.patch_size", v.patch_size)?,
                rope_theta: positive_f32("vision_config.rope_theta", v.rope_theta)?,
                downsample_ratio: positive("vision_config.downsample_ratio", v.downsample_ratio)?,
                max_image_tokens: positive("vision_config.max_image_tokens", v.max_image_tokens)?,
                min_pixels: positive("vision_config.min_pixels", v.min_pixels)?,
                max_wh_ratio: v.max_wh_ratio,
            })
        }
    };

    Ok(DeepseekV41Config {
        weight_format,
        bos_token_id: raw.bos_token_id,
        eos_token_id: raw.eos_token_id,
        pad_token_id: raw.pad_token_id.unwrap_or(raw.eos_token_id),
        image_token_id: raw.image_token_id,
        vocab_size,
        hidden_size,
        moe_intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        head_dim,
        qk_rope_head_dim,
        q_lora_rank,
        o_lora_rank,
        o_groups,
        swiglu_limit: t.swiglu_limit,
        rms_norm_eps,
        max_position_embeddings,
        rope_theta,
        rope_scaling,
        n_routed_experts,
        n_shared_experts: t.n_shared_experts,
        num_experts_per_tok,
        scoring_func,
        norm_topk_prob: t.norm_topk_prob,
        routed_scaling_factor,
        sliding_window,
        compress_ratios: t.compress_ratios,
        compress_rope_theta,
        kv_source_layer_ids: t.kv_source_layer_ids,
        index_source_layer_ids: t.index_source_layer_ids,
        index_n_heads,
        index_head_dim,
        index_topk,
        candidate_source_layer_id,
        candidate_topk_blocks: t.candidate_topk_blocks,
        candidate_block_size: t.candidate_block_size,
        hc_mult,
        hc_sinkhorn_iters,
        hc_eps,
        engram_layer_ids: t.engram_layer_ids,
        engram_num_embeddings: t.engram_num_embeddings,
        engram_max_ngram_size: t.engram_max_ngram_size,
        engram_vocab_size: t.engram_vocab_size,
        engram_n_heads: t.engram_n_heads,
        engram_head_dim: t.engram_head_dim,
        engram_pad_token_id: t.engram_pad_token_id,
        engram_compressed_vocab_size: t.engram_compressed_vocab_size,
        num_nextn_predict_layers: t.num_nextn_predict_layers,
        dspark_block_size: t.dspark_block_size,
        dspark_noise_token_id: t.dspark_noise_token_id,
        dspark_target_layer_ids: t.dspark_target_layer_ids,
        dspark_markov_rank: t.dspark_markov_rank,
        dspark_n_routed_experts: t.dspark_n_routed_experts,
        dspark_num_experts_per_tok: t.dspark_num_experts_per_tok,
        vision,
    })
}

fn need(w: &Weights, name: impl AsRef<str>, shape: &[usize], dtype: DType) -> Result<(), ModelError> {
    let name = name.as_ref();
    let info = w.info(name)?;
    if info.shape != shape {
        return Err(ModelError::Format(format!("{name}: shape is {:?}, expected {shape:?}", info.shape)));
    }
    if info.dtype != dtype {
        return Err(ModelError::Format(format!("{name}: stored as {:?}, expected {dtype:?}", info.dtype)));
    }
    Ok(())
}

fn need_linear(
    w: &Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
    fmt: DeepseekV41WeightFormat,
) -> Result<(), ModelError> {
    match fmt {
        DeepseekV41WeightFormat::Bf16 => need(w, format!("{prefix}.weight"), &[rows, cols], BF16),
        DeepseekV41WeightFormat::Fp8Mxfp4 => {
            need(w, format!("{prefix}.weight"), &[rows, cols], F8E4M3)?;
            need(w, format!("{prefix}.scale"), &[rows / 32, cols / 32], F8E8M0)
        }
    }
}

fn need_expert_linear(
    w: &Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
    fmt: DeepseekV41WeightFormat,
) -> Result<(), ModelError> {
    match fmt {
        DeepseekV41WeightFormat::Bf16 => need(w, format!("{prefix}.weight"), &[rows, cols], BF16),
        DeepseekV41WeightFormat::Fp8Mxfp4 => {
            need(w, format!("{prefix}.weight"), &[rows, cols / 2], I8)?;
            need(w, format!("{prefix}.scale"), &[rows, cols / 32], F8E8M0)
        }
    }
}

fn validate_block_common(
    w: &Weights,
    p: &str,
    cfg: &DeepseekV41Config,
    n_routed: usize,
    has_bias_vl: bool,
) -> Result<(), ModelError> {
    let h = cfg.hidden_size;
    let d = cfg.head_dim;
    let fmt = cfg.weight_format;
    let mix_hc = cfg.mix_hc();
    let hc_dim = cfg.hc_mult * h;

    need(w, format!("{p}.attn_norm.weight"), &[h], BF16)?;
    need(w, format!("{p}.ffn_norm.weight"), &[h], BF16)?;
    need(w, format!("{p}.attn.attn_sink"), &[cfg.num_attention_heads], F32)?;
    need(w, format!("{p}.attn.q_norm.weight"), &[cfg.q_lora_rank], BF16)?;
    need(w, format!("{p}.attn.kv_norm.weight"), &[d], BF16)?;

    need_linear(w, &format!("{p}.attn.wq_a"), cfg.q_lora_rank, h, fmt)?;
    need_linear(w, &format!("{p}.attn.wq_b"), cfg.num_attention_heads * d, cfg.q_lora_rank, fmt)?;
    need_linear(w, &format!("{p}.attn.wkv"), d, h, fmt)?;
    need_linear(w, &format!("{p}.attn.wo_a"), cfg.o_groups * cfg.o_lora_rank, cfg.heads_per_o_group() * d, fmt)?;
    need_linear(w, &format!("{p}.attn.wo_b"), h, cfg.o_groups * cfg.o_lora_rank, fmt)?;

    need(w, format!("{p}.ffn.gate.weight"), &[n_routed, h], BF16)?;
    need(w, format!("{p}.ffn.gate.bias"), &[n_routed], F32)?;
    if has_bias_vl {
        need(w, format!("{p}.ffn.gate.bias_vl"), &[n_routed], F32)?;
    }

    let inter = cfg.moe_intermediate_size;
    need_linear(w, &format!("{p}.ffn.shared_experts.w1"), inter, h, fmt)?;
    need_linear(w, &format!("{p}.ffn.shared_experts.w2"), h, inter, fmt)?;
    need_linear(w, &format!("{p}.ffn.shared_experts.w3"), inter, h, fmt)?;

    for e in 0..n_routed {
        let ep = format!("{p}.ffn.experts.{e}");
        need_expert_linear(w, &format!("{ep}.w1"), inter, h, fmt)?;
        need_expert_linear(w, &format!("{ep}.w2"), h, inter, fmt)?;
        need_expert_linear(w, &format!("{ep}.w3"), inter, h, fmt)?;
    }

    for sub in ["attn", "ffn"] {
        need(w, format!("{p}.hc_{sub}_fn"), &[mix_hc, hc_dim], F32)?;
        need(w, format!("{p}.hc_{sub}_base"), &[mix_hc], F32)?;
        need(w, format!("{p}.hc_{sub}_scale"), &[3], F32)?;
    }
    Ok(())
}

/// Validates every tensor of the DeepSeek-V4.1-Flash text backbone (40 layers, Engram tables
/// and projections, token embedding, final norm, and output head).
pub fn validate_weights(w: &Weights, cfg: &DeepseekV41Config) -> Result<(), ModelError> {
    let h = cfg.hidden_size;
    let d = cfg.head_dim;
    let fmt = cfg.weight_format;
    let has_vl = cfg.vision.is_some();

    need(w, "embed.weight", &[cfg.vocab_size, h], BF16)?;
    need(w, "norm.weight", &[h], BF16)?;
    need(w, "head.weight", &[cfg.vocab_size, h], BF16)?;

    let kv_sources: BTreeSet<usize> = cfg.kv_source_layer_ids.iter().copied().collect();
    let idx_sources: BTreeSet<usize> = cfg.index_source_layer_ids.iter().copied().collect();

    for l in 0..cfg.num_hidden_layers {
        let p = format!("layers.{l}");
        validate_block_common(w, &p, cfg, cfg.n_routed_experts, has_vl)?;

        if kv_sources.contains(&l) {
            need(w, format!("{p}.attn.compressor.norm.weight"), &[d], BF16)?;
            need(w, format!("{p}.attn.compressor.wkv.weight"), &[d, h], BF16)?;
            if cfg.compress_ratios[l] > 1 {
                need(w, format!("{p}.attn.compressor.wgate.weight"), &[d, h], BF16)?;
            }
        }
        if idx_sources.contains(&l) {
            need_linear(
                w,
                &format!("{p}.attn.indexer.wq_b"),
                cfg.index_n_heads * cfg.index_head_dim,
                cfg.q_lora_rank,
                fmt,
            )?;
            need(w, format!("{p}.attn.indexer.weights_proj.weight"), &[cfg.index_n_heads, h], BF16)?;
            if kv_sources.contains(&l) {
                need(w, format!("{p}.attn.indexer.wk.weight"), &[cfg.index_head_dim, d], BF16)?;
                need(w, format!("{p}.attn.indexer.k_norm.weight"), &[cfg.index_head_dim], BF16)?;
            }
        }
    }

    for (&l, &rows) in cfg.engram_layer_ids.iter().zip(&cfg.engram_num_embeddings) {
        let ep = format!("layers.{l}.engram");
        match fmt {
            DeepseekV41WeightFormat::Bf16 => need(w, format!("{ep}.embed.weight"), &[rows, cfg.engram_head_dim], BF16)?,
            DeepseekV41WeightFormat::Fp8Mxfp4 => {
                need(w, format!("{ep}.embed.weight"), &[rows, cfg.engram_head_dim], F8E4M3)?;
                need(w, format!("{ep}.embed.scale"), &[rows, cfg.engram_head_dim / 32], F8E8M0)?;
            }
        }
        need_linear(w, &format!("{ep}.wkv"), cfg.engram_out_dim(), cfg.engram_in_dim(), fmt)?;
        need(w, format!("{ep}.k_weight"), &[cfg.hc_mult, h], BF16)?;
        need(w, format!("{ep}.q_weight"), &[cfg.hc_mult, h], BF16)?;
    }

    Ok(())
}

/// Validates the optional DSpark draft stack (`mtp.0..num_nextn_predict_layers`).
pub fn validate_dspark_weights(w: &Weights, cfg: &DeepseekV41Config) -> Result<(), ModelError> {
    if cfg.num_nextn_predict_layers == 0 {
        return Ok(());
    }
    let h = cfg.hidden_size;
    let has_vl = cfg.vision.is_some();
    let last = cfg.num_nextn_predict_layers - 1;

    need(w, "mtp.0.main_norm.weight", &[h], BF16)?;
    need_linear(w, "mtp.0.main_proj", h, cfg.dspark_target_layer_ids.len() * h, cfg.weight_format)?;

    for i in 0..cfg.num_nextn_predict_layers {
        let p = format!("mtp.{i}");
        validate_block_common(w, &p, cfg, cfg.dspark_n_routed_experts, has_vl)?;
    }

    let lp = format!("mtp.{last}");
    need(w, format!("{lp}.norm.weight"), &[h], BF16)?;
    need(w, format!("{lp}.markov_head.embed.weight"), &[cfg.vocab_size, cfg.dspark_markov_rank], BF16)?;
    need(w, format!("{lp}.markov_head.head.weight"), &[cfg.vocab_size, cfg.dspark_markov_rank], BF16)?;
    need(w, format!("{lp}.confidence_head.proj.weight"), &[1, h + cfg.dspark_markov_rank], BF16)?;
    Ok(())
}

/// Validates the optional DeepSeek-V4.1 vision encoder (`vision.*`, `aligner.*`, and `image_*`).
pub fn validate_vision_weights(w: &Weights, cfg: &DeepseekV41Config) -> Result<(), ModelError> {
    let Some(v) = cfg.vision else {
        return Ok(());
    };
    let h = cfg.hidden_size;
    let vd = v.hidden_size;
    let patch_dim = 3 * v.patch_size * v.patch_size;
    let align_in = vd * v.downsample_ratio * v.downsample_ratio;

    need(w, "vision.patch_embed.proj.weight", &[vd, patch_dim], BF16)?;
    need(w, "vision.patch_embed.proj.bias", &[vd], BF16)?;
    need(w, "vision.norm.weight", &[vd], BF16)?;

    for i in 0..v.num_hidden_layers {
        let bp = format!("vision.blocks.{i}");
        need(w, format!("{bp}.norm1.weight"), &[vd], BF16)?;
        need(w, format!("{bp}.norm2.weight"), &[vd], BF16)?;
        need(w, format!("{bp}.attn.wqkv.weight"), &[3 * vd, vd], BF16)?;
        need(w, format!("{bp}.attn.wqkv.bias"), &[3 * vd], BF16)?;
        need(w, format!("{bp}.attn.wo.weight"), &[vd, vd], BF16)?;
        need(w, format!("{bp}.attn.wo.bias"), &[vd], BF16)?;
        need(w, format!("{bp}.mlp.w1.weight"), &[2 * v.intermediate_size, vd], BF16)?;
        need(w, format!("{bp}.mlp.w2.weight"), &[vd, v.intermediate_size], BF16)?;
    }

    need(w, "aligner.w1.weight", &[h, align_in], BF16)?;
    need(w, "aligner.w1.bias", &[h], BF16)?;
    need(w, "aligner.w2.weight", &[h, h], BF16)?;
    need(w, "aligner.w2.bias", &[h], BF16)?;
    need(w, "image_start", &[h], BF16)?;
    need(w, "image_end", &[h], BF16)?;
    need(w, "image_newline", &[h], BF16)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::TempDir;
    use serde_json::{json, Value};

    fn real_1214_config_json() -> Value {
        serde_json::from_str(
            r#"{
            "architectures": ["DeepseekV41ForCausalLM"],
            "model_type": "deepseek_v41",
            "dtype": "bfloat16",
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 2,
            "image_token_id": 129264,
            "quantization_config": {
                "quant_method": "fp8",
                "activation_scheme": "dynamic",
                "weight_block_size": [32, 32],
                "scale_fmt": "ue8m0",
                "expert_dtype": "fp4"
            },
            "text_config": {
                "model_type": "deepseek_v41_text",
                "vocab_size": 129280,
                "hidden_size": 5120,
                "moe_intermediate_size": 2304,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "qk_rope_head_dim": 64,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "hidden_act": "silu",
                "swiglu_limit": 10.0,
                "rms_norm_eps": 1e-20,
                "attention_bias": false,
                "attention_dropout": 0.0,
                "tie_word_embeddings": false,
                "max_position_embeddings": 1048576,
                "rope_theta": 10000,
                "rope_scaling": {
                    "rope_type": "yarn",
                    "factor": 16,
                    "beta_fast": 32,
                    "beta_slow": 1,
                    "original_max_position_embeddings": 65536
                },
                "n_routed_experts": 384,
                "n_shared_experts": 1,
                "num_experts_per_tok": 6,
                "scoring_func": "sqrtsoftplus",
                "topk_method": "noaux_tc",
                "norm_topk_prob": true,
                "routed_scaling_factor": 1.5,
                "sliding_window": 128,
                "compress_ratios": [
                    0, 0,
                    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
                    0, 0, 0
                ],
                "compress_rope_theta": 160000,
                "kv_source_layer_ids": [2, 8, 14, 20],
                "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
                "index_n_heads": 32,
                "index_head_dim": 128,
                "index_topk": 512,
                "candidate_source_layer_id": 20,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 8,
                "hc_mult": 4,
                "hc_sinkhorn_iters": 20,
                "hc_eps": 1e-6,
                "engram_layer_ids": [1, 14],
                "engram_num_embeddings": [384006168, 384016682],
                "engram_max_ngram_size": 4,
                "engram_vocab_size": 16000000,
                "engram_n_heads": 8,
                "engram_head_dim": 256,
                "engram_pad_token_id": 2,
                "engram_compressed_vocab_size": 99092,
                "num_nextn_predict_layers": 3,
                "dspark_block_size": 5,
                "dspark_noise_token_id": 128799,
                "dspark_target_layer_ids": [37, 38, 39],
                "dspark_markov_rank": 256,
                "dspark_n_routed_experts": 128,
                "dspark_num_experts_per_tok": 3
            },
            "vision_config": {
                "model_type": "deepseek_v41_vision",
                "num_hidden_layers": 32,
                "hidden_size": 1024,
                "num_attention_heads": 16,
                "intermediate_size": 2816,
                "patch_size": 14,
                "rope_theta": 10000,
                "downsample_ratio": 3,
                "max_image_tokens": 1024,
                "min_pixels": 295936,
                "max_wh_ratio": null
            }
        }"#,
        )
        .unwrap()
    }

    fn write_cfg(v: &Value) -> TempDir {
        let d = TempDir::new();
        std::fs::write(d.path().join("config.json"), serde_json::to_vec(v).unwrap()).unwrap();
        d
    }

    #[test]
    fn loads_the_published_1214_config() {
        let d = write_cfg(&real_1214_config_json());
        let cfg = load_config(d.path()).unwrap();
        assert_eq!(cfg.weight_format, DeepseekV41WeightFormat::Fp8Mxfp4);
        assert_eq!(cfg.num_hidden_layers, 40);
        assert_eq!(cfg.n_routed_experts, 384);
        assert_eq!(cfg.scoring_func, ScoringFunc::SqrtSoftplus);
        assert_eq!(cfg.engram_in_dim(), 6144);
        assert_eq!(cfg.engram_out_dim(), 25600);
        assert_eq!(cfg.mix_hc(), 24);
        assert_eq!(cfg.heads_per_o_group(), 8);
        assert!(cfg.vision.is_some());
        assert_eq!(crate::inkling::model_kind(d.path()).unwrap(), crate::inkling::ModelKind::DeepseekV41);
    }

    #[test]
    fn rejects_unsupported_fields() {
        let mut v = real_1214_config_json();
        v["quantization_config"]["weight_block_size"] = json!([128, 128]);
        assert!(matches!(load_config(write_cfg(&v).path()), Err(ModelError::Unsupported(_))));

        let mut v = real_1214_config_json();
        v["text_config"]["num_key_value_heads"] = json!(2);
        assert!(matches!(load_config(write_cfg(&v).path()), Err(ModelError::Unsupported(_))));

        let mut v = real_1214_config_json();
        v["text_config"]["attention_bias"] = json!(true);
        assert!(matches!(load_config(write_cfg(&v).path()), Err(ModelError::Unsupported(_))));

        let mut v = real_1214_config_json();
        v["text_config"]["rope_scaling"]["rope_type"] = json!("linear");
        assert!(matches!(load_config(write_cfg(&v).path()), Err(ModelError::Unsupported(_))));

        let mut v = real_1214_config_json();
        v["text_config"]["kv_source_layer_ids"] = json!([8, 2]);
        assert!(matches!(load_config(write_cfg(&v).path()), Err(ModelError::Format(_))));

        let mut v = real_1214_config_json();
        v["text_config"]["engram_num_embeddings"] = json!([100]);
        assert!(matches!(load_config(write_cfg(&v).path()), Err(ModelError::Format(_))));
    }

    #[test]
    fn validates_a_tiny_quantized_checkpoint_and_catches_bad_shapes() {
        let mut v = real_1214_config_json();
        v["vision_config"] = json!({
            "model_type": "deepseek_v41_vision",
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "num_attention_heads": 4,
            "intermediate_size": 64,
            "patch_size": 2,
            "rope_theta": 10000,
            "downsample_ratio": 2,
            "max_image_tokens": 16,
            "min_pixels": 16,
            "max_wh_ratio": null
        });
        v["text_config"] = serde_json::from_str(
            r#"{
            "model_type": "deepseek_v41_text",
            "vocab_size": 64,
            "hidden_size": 32,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "head_dim": 32,
            "qk_rope_head_dim": 8,
            "q_lora_rank": 32,
            "o_lora_rank": 32,
            "o_groups": 2,
            "hidden_act": "silu",
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "attention_bias": false,
            "attention_dropout": 0.0,
            "tie_word_embeddings": false,
            "max_position_embeddings": 128,
            "rope_theta": 10000,
            "n_routed_experts": 3,
            "n_shared_experts": 1,
            "num_experts_per_tok": 2,
            "scoring_func": "sqrtsoftplus",
            "topk_method": "noaux_tc",
            "norm_topk_prob": true,
            "routed_scaling_factor": 1.5,
            "sliding_window": 16,
            "compress_ratios": [0, 2, 1, 0],
            "compress_rope_theta": 160000,
            "kv_source_layer_ids": [1, 2],
            "index_source_layer_ids": [1, 2],
            "index_n_heads": 2,
            "index_head_dim": 32,
            "index_topk": 4,
            "candidate_source_layer_id": 2,
            "candidate_topk_blocks": 4,
            "candidate_block_size": 2,
            "hc_mult": 4,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [16],
            "engram_max_ngram_size": 3,
            "engram_vocab_size": 8,
            "engram_n_heads": 2,
            "engram_head_dim": 32,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": 32,
            "num_nextn_predict_layers": 1,
            "dspark_block_size": 2,
            "dspark_noise_token_id": 63,
            "dspark_target_layer_ids": [2],
            "dspark_markov_rank": 16,
            "dspark_n_routed_experts": 2,
            "dspark_num_experts_per_tok": 1
        }"#,
        )
        .unwrap();
        let d = write_cfg(&v);
        let cfg = load_config(d.path()).unwrap();

        // Build a complete safetensors file matching the tiny quantized config.
        let mut records: Vec<(String, &'static str, Vec<usize>)> = Vec::new();
        let mut add = |name: String, dt: &'static str, shape: Vec<usize>| records.push((name, dt, shape));
        let add_lin = |records: &mut Vec<(String, &'static str, Vec<usize>)>, p: &str, r: usize, c: usize| {
            records.push((format!("{p}.weight"), "F8_E4M3", vec![r, c]));
            records.push((format!("{p}.scale"), "F8_E8M0", vec![r / 32, c / 32]));
        };
        let add_exp = |records: &mut Vec<(String, &'static str, Vec<usize>)>, p: &str, r: usize, c: usize| {
            records.push((format!("{p}.weight"), "I8", vec![r, c / 2]));
            records.push((format!("{p}.scale"), "F8_E8M0", vec![r, c / 32]));
        };
        add("embed.weight".into(), "BF16", vec![64, 32]);
        add("norm.weight".into(), "BF16", vec![32]);
        add("head.weight".into(), "BF16", vec![64, 32]);

        let add_block = |records: &mut Vec<(String, &'static str, Vec<usize>)>, p: &str, n_routed: usize| {
            records.push((format!("{p}.attn_norm.weight"), "BF16", vec![32]));
            records.push((format!("{p}.ffn_norm.weight"), "BF16", vec![32]));
            records.push((format!("{p}.attn.attn_sink"), "F32", vec![4]));
            records.push((format!("{p}.attn.q_norm.weight"), "BF16", vec![32]));
            records.push((format!("{p}.attn.kv_norm.weight"), "BF16", vec![32]));
            add_lin(records, &format!("{p}.attn.wq_a"), 32, 32);
            add_lin(records, &format!("{p}.attn.wq_b"), 128, 32);
            add_lin(records, &format!("{p}.attn.wkv"), 32, 32);
            add_lin(records, &format!("{p}.attn.wo_a"), 64, 64);
            add_lin(records, &format!("{p}.attn.wo_b"), 32, 64);
            records.push((format!("{p}.ffn.gate.weight"), "BF16", vec![n_routed, 32]));
            records.push((format!("{p}.ffn.gate.bias"), "F32", vec![n_routed]));
            records.push((format!("{p}.ffn.gate.bias_vl"), "F32", vec![n_routed]));
            add_lin(records, &format!("{p}.ffn.shared_experts.w1"), 32, 32);
            add_lin(records, &format!("{p}.ffn.shared_experts.w2"), 32, 32);
            add_lin(records, &format!("{p}.ffn.shared_experts.w3"), 32, 32);
            for e in 0..n_routed {
                add_exp(records, &format!("{p}.ffn.experts.{e}.w1"), 32, 32);
                add_exp(records, &format!("{p}.ffn.experts.{e}.w2"), 32, 32);
                add_exp(records, &format!("{p}.ffn.experts.{e}.w3"), 32, 32);
            }
            for sub in ["attn", "ffn"] {
                records.push((format!("{p}.hc_{sub}_fn"), "F32", vec![24, 128]));
                records.push((format!("{p}.hc_{sub}_base"), "F32", vec![24]));
                records.push((format!("{p}.hc_{sub}_scale"), "F32", vec![3]));
            }
        };

        for l in 0..3 {
            add_block(&mut records, &format!("layers.{l}"), 3);
        }
        for l in [1usize, 2] {
            records.push((format!("layers.{l}.attn.compressor.norm.weight"), "BF16", vec![32]));
            records.push((format!("layers.{l}.attn.compressor.wkv.weight"), "BF16", vec![32, 32]));
            if l == 1 {
                records.push((format!("layers.{l}.attn.compressor.wgate.weight"), "BF16", vec![32, 32]));
            }
            add_lin(&mut records, &format!("layers.{l}.attn.indexer.wq_b"), 64, 32);
            records.push((format!("layers.{l}.attn.indexer.weights_proj.weight"), "BF16", vec![2, 32]));
            records.push((format!("layers.{l}.attn.indexer.wk.weight"), "BF16", vec![32, 32]));
            records.push((format!("layers.{l}.attn.indexer.k_norm.weight"), "BF16", vec![32]));
        }
        records.push(("layers.1.engram.embed.weight".into(), "F8_E4M3", vec![16, 32]));
        records.push(("layers.1.engram.embed.scale".into(), "F8_E8M0", vec![16, 1]));
        add_lin(&mut records, "layers.1.engram.wkv", 160, 128);
        records.push(("layers.1.engram.k_weight".into(), "BF16", vec![4, 32]));
        records.push(("layers.1.engram.q_weight".into(), "BF16", vec![4, 32]));

        // DSpark (mtp.0)
        records.push(("mtp.0.main_norm.weight".into(), "BF16", vec![32]));
        add_lin(&mut records, "mtp.0.main_proj", 32, 32);
        add_block(&mut records, "mtp.0", 2);
        records.push(("mtp.0.norm.weight".into(), "BF16", vec![32]));
        records.push(("mtp.0.markov_head.embed.weight".into(), "BF16", vec![64, 16]));
        records.push(("mtp.0.markov_head.head.weight".into(), "BF16", vec![64, 16]));
        records.push(("mtp.0.confidence_head.proj.weight".into(), "BF16", vec![1, 48]));

        // Vision + aligner
        records.push(("vision.patch_embed.proj.weight".into(), "BF16", vec![32, 12]));
        records.push(("vision.patch_embed.proj.bias".into(), "BF16", vec![32]));
        records.push(("vision.norm.weight".into(), "BF16", vec![32]));
        records.push(("vision.blocks.0.norm1.weight".into(), "BF16", vec![32]));
        records.push(("vision.blocks.0.norm2.weight".into(), "BF16", vec![32]));
        records.push(("vision.blocks.0.attn.wqkv.weight".into(), "BF16", vec![96, 32]));
        records.push(("vision.blocks.0.attn.wqkv.bias".into(), "BF16", vec![96]));
        records.push(("vision.blocks.0.attn.wo.weight".into(), "BF16", vec![32, 32]));
        records.push(("vision.blocks.0.attn.wo.bias".into(), "BF16", vec![32]));
        records.push(("vision.blocks.0.mlp.w1.weight".into(), "BF16", vec![128, 32]));
        records.push(("vision.blocks.0.mlp.w2.weight".into(), "BF16", vec![32, 64]));
        records.push(("aligner.w1.weight".into(), "BF16", vec![32, 128]));
        records.push(("aligner.w1.bias".into(), "BF16", vec![32]));
        records.push(("aligner.w2.weight".into(), "BF16", vec![32, 32]));
        records.push(("aligner.w2.bias".into(), "BF16", vec![32]));
        records.push(("image_start".into(), "BF16", vec![32]));
        records.push(("image_end".into(), "BF16", vec![32]));
        records.push(("image_newline".into(), "BF16", vec![32]));

        let write_st = |path: &Path, recs: &[(String, &'static str, Vec<usize>)]| {
            let mut header = serde_json::Map::new();
            let mut offset = 0usize;
            for (name, dt, shape) in recs {
                let elem_bytes = match *dt {
                    "BF16" => 2,
                    "F32" => 4,
                    _ => 1,
                };
                let nbytes: usize = shape.iter().product::<usize>() * elem_bytes;
                header.insert(
                    name.clone(),
                    json!({"dtype": dt, "shape": shape, "data_offsets": [offset, offset + nbytes]}),
                );
                offset += nbytes;
            }
            let hbytes = serde_json::to_vec(&Value::Object(header)).unwrap();
            let mut buf = Vec::with_capacity(8 + hbytes.len() + offset);
            buf.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
            buf.extend_from_slice(&hbytes);
            buf.resize(buf.len() + offset, 0);
            std::fs::write(path, buf).unwrap();
        };

        write_st(&d.path().join("model.safetensors"), &records);
        let w = Weights::open_dir(d.path()).unwrap();
        validate_weights(&w, &cfg).unwrap();
        validate_dspark_weights(&w, &cfg).unwrap();
        validate_vision_weights(&w, &cfg).unwrap();

        // Corrupting a single expert weight dtype is caught immediately.
        let mut bad = records.clone();
        let pos = bad.iter().position(|(n, _, _)| n == "layers.0.ffn.experts.0.w1.weight").unwrap();
        bad[pos].1 = "U8";
        write_st(&d.path().join("model.safetensors"), &bad);
        let w_bad = Weights::open_dir(d.path()).unwrap();
        assert!(matches!(validate_weights(&w_bad, &cfg), Err(ModelError::Format(m)) if m.contains("experts.0.w1")));
    }
}

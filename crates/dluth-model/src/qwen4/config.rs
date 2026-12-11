//! The configuration of a Qwen4 mixture-of-experts model (text and optional vision encoder),
//! and the check that the weights on disk hold every tensor that configuration implies, with
//! the expected shape and stored type. When `vision_config` is absent (or `language_model_only`
//! is true), `model.visual.*` tensors are ignored. When `mtp_num_hidden_layers` is 1, the 31
//! `mtp.*` tensors are also validated.
//!
//! Qwen4 alternates Gated DeltaNet layers with indexed (sparse) attention layers, uses
//! hyper-connections instead of a plain residual stream, and adds per-layer n-gram embeddings
//! (PLE) to some layers. The published `ple_layer_ids` are 1-based layer numbers; this module
//! stores them 0-based.

use crate::error::ModelError;
use crate::weights::Weights;
use dluth_core::DType::{self, BF16, F32, F8E4M3, I64, U8};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Which stored weight format a Qwen4 checkpoint uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4WeightFormat {
    /// Unquantized BF16 checkpoint (no `hf_quant_config.json`).
    Bf16,
    /// NVIDIA ModelOpt mixed-precision checkpoint: unfused NVFP4 (`group_size = 16`) routed
    /// MoE experts, scalar-scaled `F8_E4M3` PLE n-gram shards, and BF16 core weights.
    ModelOptNvfp4,
}

/// Sampling defaults from a checkpoint's optional `generation_config.json`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerationDefaults {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
}

#[derive(Deserialize)]
struct RawGenerationConfig {
    #[serde(default)]
    do_sample: Option<bool>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<usize>,
}

/// Reads optional sampling defaults from `<dir>/generation_config.json`.
/// Returns `Ok(None)` when the file is absent.
pub fn load_generation_defaults(dir: &Path) -> Result<Option<GenerationDefaults>, ModelError> {
    let path = dir.join("generation_config.json");
    if !path.exists() {
        return Ok(None);
    }
    let text = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    let raw: RawGenerationConfig =
        serde_json::from_slice(&text).map_err(|e| ModelError::Format(format!("generation_config.json: {e}")))?;
    let temperature = if raw.do_sample == Some(false) {
        Some(0.0)
    } else {
        if let Some(t) = raw.temperature {
            if !t.is_finite() || t < 0.0 {
                return Err(ModelError::Format(format!(
                    "generation_config.json: temperature must be finite and >= 0, got {t}"
                )));
            }
        }
        raw.temperature
    };
    if let Some(p) = raw.top_p {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(ModelError::Format(format!("generation_config.json: top_p must be in (0, 1], got {p}")));
        }
    }
    Ok(Some(GenerationDefaults { temperature, top_p: raw.top_p, top_k: raw.top_k }))
}

/// Which attention a layer uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    LinearAttention,
    FullAttention,
}

/// Configuration of the Qwen4 Vision Transformer (`vision_config`), when present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub rope_theta: f32,
    pub image_token_id: u32,
    pub video_token_id: u32,
    pub vision_start_token_id: u32,
    pub vision_end_token_id: u32,
}

impl Qwen4VisionConfig {
    /// Converts this model config to the kernel-level `dluth_kernels::vision::Config`.
    pub fn kernel_config(&self) -> dluth_kernels::vision::Config {
        dluth_kernels::vision::Config {
            depth: self.depth,
            hidden_size: self.hidden_size,
            num_heads: self.num_heads,
            intermediate_size: self.intermediate_size,
            in_channels: self.in_channels,
            patch_size: self.patch_size,
            temporal_patch_size: self.temporal_patch_size,
            spatial_merge_size: self.spatial_merge_size,
            out_hidden_size: self.out_hidden_size,
            num_position_embeddings: self.num_position_embeddings,
            rope_theta: self.rope_theta,
            eps: 1e-6,
        }
    }
}

/// The numbers that fix a Qwen4 text model's shape and arithmetic.
#[derive(Clone, Debug)]
pub struct Qwen4Config {
    /// Width of the hidden state.
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    /// The attention kind of every layer, in order.
    pub layer_types: Vec<LayerKind>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_head_dim: usize,
    pub indexer_kv_heads: usize,
    pub indexer_n_heads: usize,
    /// Width of the hyper-connection stream: `hc_count` copies of the hidden state.
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    /// Layers with PLE, 0-based and ascending.
    pub ple_layers: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub split_ngram_parts: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub partial_rotary_factor: f32,
    pub rope_theta: f32,
    pub mrope_interleaved: bool,
    pub mrope_section: Vec<usize>,
    pub rms_norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    /// Whether the router renormalizes the chosen experts' softmax weights.
    pub norm_topk_prob: bool,
    /// Whether routed experts and PLE shards are BF16 or ModelOpt NVFP4 + FP8.
    pub weight_format: Qwen4WeightFormat,
    /// Number of built-in Multi-Token Prediction (MTP) layers (`0` or `1`).
    pub mtp_num_hidden_layers: usize,
    /// Vision encoder configuration when the checkpoint carries `vision_config` and
    /// `language_model_only` is not true.
    pub vision: Option<Qwen4VisionConfig>,
}

impl Qwen4Config {
    /// Whether layer `i` uses indexed (sparse) attention.
    pub fn is_full(&self, layer: usize) -> bool {
        self.layer_types[layer] == LayerKind::FullAttention
    }

    /// Position of layer `i` among the PLE layers, or `None` when it has no PLE.
    pub fn ple_layer_index(&self, layer: usize) -> Option<usize> {
        self.ple_layers.binary_search(&layer).ok()
    }

    /// The three `[t, h, w]` interleaved mRoPE section widths.
    pub fn mrope_section_array(&self) -> [usize; 3] {
        [self.mrope_section[0], self.mrope_section[1], self.mrope_section[2]]
    }
}

/// Upper limit on any one size in the configuration. Larger values are refused because tensor
/// shapes are products of several sizes.
const MAX_SIZE: usize = u32::MAX as usize;

/// Upper limit on the derived number of n-gram heads summed over every PLE layer. The real
/// checkpoint derives 16; this bounds the prime walk in `ngram_shard_shapes`.
const MAX_TOTAL_NGRAM_HEADS: usize = 4_096;

#[derive(Deserialize)]
struct RawKind {
    model_type: String,
}

#[derive(Deserialize)]
struct RawVisionRope {
    #[serde(default = "default_axial_rope_type")]
    rope_type: String,
    #[serde(default = "default_vision_rope_theta")]
    rope_theta: f32,
}

fn default_axial_rope_type() -> String {
    "axial".into()
}

fn default_vision_rope_theta() -> f32 {
    10_000.0
}

#[derive(Deserialize)]
struct RawVision {
    #[serde(default)]
    model_type: Option<String>,
    depth: usize,
    hidden_size: usize,
    num_heads: usize,
    intermediate_size: usize,
    in_channels: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    spatial_merge_size: usize,
    out_hidden_size: usize,
    num_position_embeddings: usize,
    hidden_act: String,
    #[serde(default)]
    deepstack_visual_indexes: Vec<usize>,
    #[serde(default)]
    rope_parameters: Option<RawVisionRope>,
}

#[derive(Deserialize)]
struct RawTop {
    text_config: RawText,
    #[serde(default)]
    vision_config: Option<RawVision>,
    #[serde(default)]
    language_model_only: bool,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    vision_start_token_id: Option<u32>,
    #[serde(default)]
    vision_end_token_id: Option<u32>,
}

#[derive(Deserialize)]
struct RawRope {
    #[serde(default = "default_rope_type")]
    rope_type: String,
    rope_theta: f32,
    mrope_interleaved: bool,
    mrope_section: Vec<usize>,
    #[serde(default)]
    partial_rotary_factor: Option<f32>,
}

fn default_rope_type() -> String {
    "default".into()
}

#[derive(Deserialize)]
struct RawMtp {
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    #[serde(default)]
    mtp_use_hidden_state_from_layer: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f32>,
}

#[derive(Deserialize)]
struct RawText {
    model_type: String,
    hidden_size: usize,
    num_hidden_layers: usize,
    layer_types: Vec<String>,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    linear_conv_kernel_dim: usize,
    linear_key_head_dim: usize,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_value_head_dim: usize,
    indexer_budget: usize,
    indexer_compress_ratio: usize,
    indexer_head_dim: usize,
    indexer_kv_heads: usize,
    indexer_n_heads: usize,
    hc_count: usize,
    hc_lowrank: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    #[serde(default)]
    ple_layer_ids: Vec<usize>,
    ple_embed_dim: usize,
    ple_conv_kernel_size: usize,
    ngram_size: usize,
    heads_per_ngram: usize,
    ngram_vocab_size_base: usize,
    split_ngram_parts: usize,
    make_ngram_vocab_size_divisible_by: usize,
    partial_rotary_factor: f32,
    rope_parameters: RawRope,
    rms_norm_eps: f32,
    vocab_size: usize,
    max_position_embeddings: usize,
    bos_token_id: u32,
    eos_token_id: u32,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    tie_word_embeddings: bool,
    hidden_act: String,
    output_gate_type: String,
    mamba_ssm_dtype: String,
    #[serde(default = "default_true")]
    norm_topk_prob: bool,
    #[serde(default)]
    mtp_num_hidden_layers: usize,
    #[serde(default)]
    mtp_use_dedicated_embeddings: bool,
    #[serde(default)]
    mtp: Option<RawMtp>,
}

fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
struct RawQuantLayer {
    quant_algo: String,
    #[serde(default)]
    group_size: Option<usize>,
}

#[derive(Deserialize)]
struct RawQuantization {
    quant_algo: String,
    #[serde(default)]
    kv_cache_quant_algo: Option<String>,
    #[serde(default)]
    quantized_layers: BTreeMap<String, RawQuantLayer>,
}

#[derive(Deserialize)]
struct RawQuantConfig {
    quantization: RawQuantization,
}

/// Detects and validates `hf_quant_config.json` when present. Returns `Bf16` when the file
/// is absent, `ModelOptNvfp4` for the supported ModelOpt mixed-precision schema, and refuses
/// every other quantization format.
fn load_weight_format(
    dir: &Path,
    num_hidden_layers: usize,
    ple_layers: &[usize],
    hidden_size: usize,
    moe_intermediate_size: usize,
) -> Result<Qwen4WeightFormat, ModelError> {
    let path = dir.join("hf_quant_config.json");
    if !path.exists() {
        return Ok(Qwen4WeightFormat::Bf16);
    }
    let text = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    let raw: RawQuantConfig =
        serde_json::from_slice(&text).map_err(|e| ModelError::Format(format!("hf_quant_config.json: {e}")))?;
    let q = raw.quantization;
    let refuse = |what: String| Err(ModelError::Unsupported(format!("hf_quant_config.json: {what}")));
    if q.quant_algo != "MIXED_PRECISION" {
        return refuse(format!("quant_algo is {:?}, only \"MIXED_PRECISION\" is supported", q.quant_algo));
    }
    if let Some(kv) = q.kv_cache_quant_algo {
        return refuse(format!("kv_cache_quant_algo is {kv:?}, only null is supported"));
    }
    if !hidden_size.is_multiple_of(16) || !moe_intermediate_size.is_multiple_of(16) {
        return refuse(format!(
            "NVFP4 requires hidden_size ({hidden_size}) and moe_intermediate_size ({moe_intermediate_size}) to be multiples of 16"
        ));
    }
    let mut expected = BTreeSet::new();
    for layer in 0..num_hidden_layers {
        let key = format!("model.language_model.layers.{layer}.mlp.experts");
        let Some(entry) = q.quantized_layers.get(&key) else {
            return refuse(format!("missing quantized_layers entry {key:?}"));
        };
        if entry.quant_algo != "NVFP4" || entry.group_size != Some(16) {
            return refuse(format!(
                "{key}: quant_algo {:?} with group_size {:?}; only NVFP4 with group_size 16 is supported",
                entry.quant_algo, entry.group_size
            ));
        }
        expected.insert(key);
    }
    for &layer in ple_layers {
        let key = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
        let Some(entry) = q.quantized_layers.get(&key) else {
            return refuse(format!("missing quantized_layers entry {key:?}"));
        };
        if entry.quant_algo != "FP8" {
            return refuse(format!("{key}: quant_algo {:?}, only \"FP8\" is supported", entry.quant_algo));
        }
        expected.insert(key);
    }
    for key in q.quantized_layers.keys() {
        if !expected.contains(key) {
            return refuse(format!("quantized_layers contains unsupported module {key:?}"));
        }
    }
    Ok(Qwen4WeightFormat::ModelOptNvfp4)
}

/// Reads `config.json` from a model directory and refuses anything that is not a Qwen4 text
/// model of the kind this engine implements.
pub fn load_config(dir: &Path) -> Result<Qwen4Config, ModelError> {
    let path = dir.join("config.json");
    let text = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    let format = |e: serde_json::Error| ModelError::Format(format!("config.json: {e}"));
    let kind: RawKind = serde_json::from_slice(&text).map_err(format)?;
    let refuse = |what: String| Err(ModelError::Unsupported(format!("config.json: {what}")));
    if kind.model_type != "qwen4_moe" {
        return refuse(format!("model_type is {:?}, only \"qwen4_moe\" is supported", kind.model_type));
    }
    let top: RawTop = serde_json::from_slice(&text).map_err(format)?;
    let t = top.text_config;
    if t.model_type != "qwen4_moe_text" {
        return refuse(format!("text_config.model_type is {:?}, only \"qwen4_moe_text\" is supported", t.model_type));
    }
    for (name, on, wanted) in [
        ("attention_bias", t.attention_bias, false),
        ("tie_word_embeddings", t.tie_word_embeddings, false),
        ("norm_topk_prob", t.norm_topk_prob, true),
    ] {
        if on != wanted {
            return refuse(format!("{name} is {on}, only {wanted} is supported"));
        }
    }
    if t.hidden_act != "silu" {
        return refuse(format!("hidden_act is {:?}, only \"silu\" is supported", t.hidden_act));
    }
    if t.output_gate_type != "sigmoid" {
        return refuse(format!("output_gate_type is {:?}, only \"sigmoid\" is supported", t.output_gate_type));
    }
    if t.mamba_ssm_dtype != "float32" {
        return refuse(format!("mamba_ssm_dtype is {:?}, only \"float32\" is supported", t.mamba_ssm_dtype));
    }
    if t.rope_parameters.rope_type != "default" {
        return refuse(format!(
            "rope_parameters.rope_type is {:?}, only \"default\" is supported",
            t.rope_parameters.rope_type
        ));
    }
    if !t.rope_parameters.mrope_interleaved {
        return refuse("rope_parameters.mrope_interleaved is false".into());
    }
    if t.layer_types.len() != t.num_hidden_layers {
        return refuse(format!("layer_types has {} entries for {} layers", t.layer_types.len(), t.num_hidden_layers));
    }
    let mut layer_types = Vec::with_capacity(t.layer_types.len());
    for kind in &t.layer_types {
        layer_types.push(match kind.as_str() {
            "linear_attention" => LayerKind::LinearAttention,
            "full_attention" => LayerKind::FullAttention,
            other => {
                return refuse(format!(
                    "layer_types contains {other:?}; supported are \"linear_attention\" and \"full_attention\""
                ))
            }
        });
    }

    for (name, value) in [
        ("hidden_size", t.hidden_size),
        ("num_hidden_layers", t.num_hidden_layers),
        ("num_attention_heads", t.num_attention_heads),
        ("num_key_value_heads", t.num_key_value_heads),
        ("head_dim", t.head_dim),
        ("linear_conv_kernel_dim", t.linear_conv_kernel_dim),
        ("linear_key_head_dim", t.linear_key_head_dim),
        ("linear_num_key_heads", t.linear_num_key_heads),
        ("linear_num_value_heads", t.linear_num_value_heads),
        ("linear_value_head_dim", t.linear_value_head_dim),
        ("indexer_budget", t.indexer_budget),
        ("indexer_compress_ratio", t.indexer_compress_ratio),
        ("indexer_head_dim", t.indexer_head_dim),
        ("indexer_kv_heads", t.indexer_kv_heads),
        ("indexer_n_heads", t.indexer_n_heads),
        ("hc_count", t.hc_count),
        ("hc_lowrank", t.hc_lowrank),
        ("num_experts", t.num_experts),
        ("num_experts_per_tok", t.num_experts_per_tok),
        ("moe_intermediate_size", t.moe_intermediate_size),
        ("shared_expert_intermediate_size", t.shared_expert_intermediate_size),
        ("ple_embed_dim", t.ple_embed_dim),
        ("ple_conv_kernel_size", t.ple_conv_kernel_size),
        ("ngram_size", t.ngram_size),
        ("heads_per_ngram", t.heads_per_ngram),
        ("ngram_vocab_size_base", t.ngram_vocab_size_base),
        ("split_ngram_parts", t.split_ngram_parts),
        ("make_ngram_vocab_size_divisible_by", t.make_ngram_vocab_size_divisible_by),
        ("vocab_size", t.vocab_size),
        ("max_position_embeddings", t.max_position_embeddings),
    ] {
        if value == 0 {
            return refuse(format!("{name} is 0"));
        }
        if value > MAX_SIZE {
            return refuse(format!("{name} is {value}, more than this engine accepts ({MAX_SIZE})"));
        }
    }
    // Written so that NaN is refused too.
    for (name, value) in [
        ("rms_norm_eps", t.rms_norm_eps),
        ("rope_theta", t.rope_parameters.rope_theta),
        ("partial_rotary_factor", t.partial_rotary_factor),
    ] {
        if !(value > 0.0 && value.is_finite()) {
            return refuse(format!("{name} is {value}, it must be positive"));
        }
    }
    if let Some(nested) = t.rope_parameters.partial_rotary_factor {
        if nested != t.partial_rotary_factor {
            return refuse(format!(
                "rope_parameters.partial_rotary_factor is {nested} but text_config.partial_rotary_factor is {}",
                t.partial_rotary_factor
            ));
        }
    }
    if t.partial_rotary_factor > 1.0 {
        return refuse(format!("partial_rotary_factor is {}, it must be at most 1", t.partial_rotary_factor));
    }
    let rotary_dim = (t.head_dim as f32 * t.partial_rotary_factor) as usize;
    if !rotary_dim.is_multiple_of(2) {
        return refuse(format!(
            "partial_rotary_factor {} of head_dim {} gives an odd rotary width {rotary_dim}",
            t.partial_rotary_factor, t.head_dim
        ));
    }
    if rotary_dim > t.indexer_head_dim {
        return refuse(format!("the rotary width {rotary_dim} is wider than indexer_head_dim {}", t.indexer_head_dim));
    }
    if !t.num_attention_heads.is_multiple_of(t.num_key_value_heads) {
        return refuse(format!(
            "num_attention_heads {} is not a multiple of num_key_value_heads {}",
            t.num_attention_heads, t.num_key_value_heads
        ));
    }
    if !t.linear_num_value_heads.is_multiple_of(t.linear_num_key_heads) {
        return refuse(format!(
            "linear_num_value_heads {} is not a multiple of linear_num_key_heads {}",
            t.linear_num_value_heads, t.linear_num_key_heads
        ));
    }
    if !t.head_dim.is_multiple_of(2) {
        return refuse(format!("head_dim {} is odd; rotary position encoding needs pairs", t.head_dim));
    }
    if t.num_experts_per_tok > t.num_experts {
        return refuse(format!(
            "num_experts_per_tok {} is more than num_experts {}",
            t.num_experts_per_tok, t.num_experts
        ));
    }
    if t.indexer_kv_heads != 1 {
        return refuse(format!("indexer_kv_heads is {}, only 1 is supported", t.indexer_kv_heads));
    }
    if !t.indexer_budget.is_multiple_of(t.indexer_compress_ratio) {
        return refuse(format!(
            "indexer_budget {} is not a multiple of indexer_compress_ratio {}",
            t.indexer_budget, t.indexer_compress_ratio
        ));
    }
    let ngram_heads = (t.ngram_size - 1)
        .checked_mul(t.heads_per_ngram)
        .ok_or_else(|| ModelError::Unsupported("config.json: n-gram head count overflows".into()))?;
    if ngram_heads == 0 {
        return refuse(format!("ngram_size {} gives no n-gram heads", t.ngram_size));
    }
    if !t.ple_embed_dim.is_multiple_of(ngram_heads) {
        return refuse(format!("ple_embed_dim {} is not divisible by the {ngram_heads} n-gram heads", t.ple_embed_dim));
    }
    let total_heads = ngram_heads
        .checked_mul(t.ple_layer_ids.len())
        .ok_or_else(|| ModelError::Unsupported("config.json: n-gram head count overflows".into()))?;
    if total_heads > MAX_TOTAL_NGRAM_HEADS {
        return refuse(format!(
            "{total_heads} n-gram heads from ngram_size {}, heads_per_ngram {} and {} PLE layers exceed this engine's limit ({MAX_TOTAL_NGRAM_HEADS})",
            t.ngram_size,
            t.heads_per_ngram,
            t.ple_layer_ids.len()
        ));
    }

    let mut ple_layers = Vec::with_capacity(t.ple_layer_ids.len());
    let mut previous = 0;
    for id in &t.ple_layer_ids {
        if *id < 1 || *id > t.num_hidden_layers {
            return refuse(format!(
                "ple_layer_ids contains {id}; the ids are 1-based layer numbers no larger than {}",
                t.num_hidden_layers
            ));
        }
        if *id <= previous {
            return refuse("ple_layer_ids must be strictly ascending".into());
        }
        previous = *id;
        ple_layers.push(id - 1);
    }
    if t.mtp_num_hidden_layers > 1 {
        return refuse(format!("mtp_num_hidden_layers is {}, only 0 or 1 is supported", t.mtp_num_hidden_layers));
    }
    if t.mtp_use_dedicated_embeddings {
        return refuse("mtp_use_dedicated_embeddings is true, only shared embeddings are supported".into());
    }
    if t.mtp_num_hidden_layers == 1 {
        if let Some(mtp) = &t.mtp {
            if mtp.num_hidden_layers != 1 {
                return refuse(format!(
                    "mtp.num_hidden_layers is {}, must match mtp_num_hidden_layers (1)",
                    mtp.num_hidden_layers
                ));
            }
            if mtp.layer_types.len() != 1 || mtp.layer_types[0] != "full_attention" {
                return refuse(format!(
                    "mtp.layer_types is {:?}, only [\"full_attention\"] is supported",
                    mtp.layer_types
                ));
            }
            if mtp.mtp_use_hidden_state_from_layer.is_some() {
                return refuse("mtp.mtp_use_hidden_state_from_layer must be null".into());
            }
            if let Some(theta) = mtp.rope_theta {
                if theta != t.rope_parameters.rope_theta {
                    return refuse(format!(
                        "mtp.rope_theta is {theta}, must match rope_parameters.rope_theta ({})",
                        t.rope_parameters.rope_theta
                    ));
                }
            }
        }
    }
    let weight_format =
        load_weight_format(dir, t.num_hidden_layers, &ple_layers, t.hidden_size, t.moe_intermediate_size)?;

    let vision = if top.language_model_only {
        None
    } else if let Some(v) = top.vision_config {
        if let Some(ref mt) = v.model_type {
            if mt != "qwen4_moe_vision" {
                return refuse(format!("vision_config.model_type is {mt:?}, only \"qwen4_moe_vision\" is supported"));
            }
        }
        if v.hidden_act != "gelu_pytorch_tanh" {
            return refuse(format!(
                "vision_config.hidden_act is {:?}, only \"gelu_pytorch_tanh\" is supported",
                v.hidden_act
            ));
        }
        if !v.deepstack_visual_indexes.is_empty() {
            return refuse(format!(
                "vision_config.deepstack_visual_indexes is {:?}, only empty is supported",
                v.deepstack_visual_indexes
            ));
        }
        let rope_theta = match v.rope_parameters {
            Some(r) => {
                if r.rope_type != "axial" {
                    return refuse(format!(
                        "vision_config.rope_parameters.rope_type is {:?}, only \"axial\" is supported",
                        r.rope_type
                    ));
                }
                if !r.rope_theta.is_finite() || r.rope_theta <= 0.0 {
                    return refuse(format!("vision_config.rope_parameters.rope_theta is {}", r.rope_theta));
                }
                r.rope_theta
            }
            None => default_vision_rope_theta(),
        };
        for (name, value) in [
            ("vision_config.depth", v.depth),
            ("vision_config.hidden_size", v.hidden_size),
            ("vision_config.num_heads", v.num_heads),
            ("vision_config.intermediate_size", v.intermediate_size),
            ("vision_config.in_channels", v.in_channels),
            ("vision_config.patch_size", v.patch_size),
            ("vision_config.temporal_patch_size", v.temporal_patch_size),
            ("vision_config.spatial_merge_size", v.spatial_merge_size),
            ("vision_config.out_hidden_size", v.out_hidden_size),
            ("vision_config.num_position_embeddings", v.num_position_embeddings),
        ] {
            if value == 0 || value > MAX_SIZE {
                return refuse(format!("{name} is {value}"));
            }
        }
        if !v.hidden_size.is_multiple_of(v.num_heads) {
            return refuse(format!(
                "vision_config.hidden_size {} is not divisible by num_heads {}",
                v.hidden_size, v.num_heads
            ));
        }
        let v_head_dim = v.hidden_size / v.num_heads;
        if !v_head_dim.is_multiple_of(4) {
            return refuse(format!("vision_config head_dim {v_head_dim} must be a multiple of 4 for axial 2D RoPE"));
        }
        let side = v.num_position_embeddings.isqrt();
        if side * side != v.num_position_embeddings {
            return refuse(format!(
                "vision_config.num_position_embeddings {} must be a perfect square",
                v.num_position_embeddings
            ));
        }
        if v.out_hidden_size != t.hidden_size {
            return refuse(format!(
                "vision_config.out_hidden_size {} does not match text_config.hidden_size {}",
                v.out_hidden_size, t.hidden_size
            ));
        }
        if t.rope_parameters.mrope_section.len() != 3 {
            return refuse(format!(
                "rope_parameters.mrope_section has {} entries, expected 3 when vision_config is present",
                t.rope_parameters.mrope_section.len()
            ));
        }
        let section_sum: usize = t.rope_parameters.mrope_section.iter().sum();
        if section_sum != rotary_dim / 2 {
            return refuse(format!(
                "rope_parameters.mrope_section {:?} sums to {section_sum}, expected {} when vision_config is present",
                t.rope_parameters.mrope_section,
                rotary_dim / 2
            ));
        }
        let token = |name: &str, id: Option<u32>| -> Result<u32, ModelError> {
            let id = id.ok_or_else(|| {
                ModelError::Unsupported(format!("config.json: {name} is required when vision_config is present"))
            })?;
            if (id as usize) >= t.vocab_size {
                return Err(ModelError::Unsupported(format!(
                    "config.json: {name} {id} is outside vocab_size {}",
                    t.vocab_size
                )));
            }
            Ok(id)
        };
        let image_token_id = token("image_token_id", top.image_token_id)?;
        let video_token_id = token("video_token_id", top.video_token_id)?;
        let vision_start_token_id = token("vision_start_token_id", top.vision_start_token_id)?;
        let vision_end_token_id = token("vision_end_token_id", top.vision_end_token_id)?;
        let ids = [image_token_id, video_token_id, vision_start_token_id, vision_end_token_id];
        if ids.iter().collect::<BTreeSet<_>>().len() != ids.len() {
            return refuse(format!("vision special token ids must be distinct, got {ids:?}"));
        }
        Some(Qwen4VisionConfig {
            depth: v.depth,
            hidden_size: v.hidden_size,
            num_heads: v.num_heads,
            intermediate_size: v.intermediate_size,
            in_channels: v.in_channels,
            patch_size: v.patch_size,
            temporal_patch_size: v.temporal_patch_size,
            spatial_merge_size: v.spatial_merge_size,
            out_hidden_size: v.out_hidden_size,
            num_position_embeddings: v.num_position_embeddings,
            rope_theta,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            vision_end_token_id,
        })
    } else {
        None
    };

    Ok(Qwen4Config {
        hidden_size: t.hidden_size,
        num_hidden_layers: t.num_hidden_layers,
        layer_types,
        num_attention_heads: t.num_attention_heads,
        num_key_value_heads: t.num_key_value_heads,
        head_dim: t.head_dim,
        linear_conv_kernel_dim: t.linear_conv_kernel_dim,
        linear_key_head_dim: t.linear_key_head_dim,
        linear_num_key_heads: t.linear_num_key_heads,
        linear_num_value_heads: t.linear_num_value_heads,
        linear_value_head_dim: t.linear_value_head_dim,
        indexer_budget: t.indexer_budget,
        indexer_compress_ratio: t.indexer_compress_ratio,
        indexer_head_dim: t.indexer_head_dim,
        indexer_kv_heads: t.indexer_kv_heads,
        indexer_n_heads: t.indexer_n_heads,
        hc_count: t.hc_count,
        hc_lowrank: t.hc_lowrank,
        num_experts: t.num_experts,
        num_experts_per_tok: t.num_experts_per_tok,
        moe_intermediate_size: t.moe_intermediate_size,
        shared_expert_intermediate_size: t.shared_expert_intermediate_size,
        ple_layers,
        ple_embed_dim: t.ple_embed_dim,
        ple_conv_kernel_size: t.ple_conv_kernel_size,
        ngram_size: t.ngram_size,
        heads_per_ngram: t.heads_per_ngram,
        ngram_vocab_size_base: t.ngram_vocab_size_base,
        split_ngram_parts: t.split_ngram_parts,
        make_ngram_vocab_size_divisible_by: t.make_ngram_vocab_size_divisible_by,
        partial_rotary_factor: t.partial_rotary_factor,
        rope_theta: t.rope_parameters.rope_theta,
        mrope_interleaved: t.rope_parameters.mrope_interleaved,
        mrope_section: t.rope_parameters.mrope_section,
        rms_norm_eps: t.rms_norm_eps,
        vocab_size: t.vocab_size,
        max_position_embeddings: t.max_position_embeddings,
        bos_token_id: t.bos_token_id,
        eos_token_id: t.eos_token_id,
        norm_topk_prob: t.norm_topk_prob,
        weight_format,
        mtp_num_hidden_layers: t.mtp_num_hidden_layers,
        vision,
    })
}

fn is_prime(value: usize) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let limit = value.isqrt();
    let mut divisor = 3;
    while divisor <= limit {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// Shapes of the n-gram embedding shards, one per PLE layer: rows are the padded total
/// vocabulary split evenly, columns are `ple_embed_dim / ngram_heads`. The primes are one
/// ascending sequence across all layers. Returns the shapes and the head count per layer.
pub(crate) fn ngram_shard_shapes(cfg: &Qwen4Config) -> Result<(Vec<(usize, usize)>, usize), ModelError> {
    let ngram_heads = cfg
        .ngram_size
        .checked_sub(1)
        .and_then(|n| n.checked_mul(cfg.heads_per_ngram))
        .ok_or_else(|| ModelError::Unsupported("ngram_size and heads_per_ngram overflow".into()))?;
    if ngram_heads == 0 {
        return Err(ModelError::Unsupported("ngram_size and heads_per_ngram give no n-gram heads".into()));
    }
    if !cfg.ple_embed_dim.is_multiple_of(ngram_heads) {
        return Err(ModelError::Unsupported("ple_embed_dim is not divisible by the n-gram head count".into()));
    }
    let divisor = cfg.make_ngram_vocab_size_divisible_by;
    if divisor == 0 || cfg.split_ngram_parts == 0 {
        return Err(ModelError::Unsupported("the n-gram split sizes are 0".into()));
    }
    let mut prime = cfg
        .ngram_vocab_size_base
        .checked_sub(1)
        .ok_or_else(|| ModelError::Unsupported("ngram_vocab_size_base is 0".into()))?;
    let column = cfg.ple_embed_dim / ngram_heads;
    let mut shapes = Vec::with_capacity(cfg.ple_layers.len());
    for _ in 0..cfg.ple_layers.len() {
        let mut total = 0usize;
        for _ in 0..ngram_heads {
            loop {
                prime = prime
                    .checked_add(1)
                    .ok_or_else(|| ModelError::Unsupported("the n-gram prime search overflows".into()))?;
                if is_prime(prime) {
                    break;
                }
            }
            total =
                total.checked_add(prime).ok_or_else(|| ModelError::Unsupported("ngram vocabulary overflows".into()))?;
        }
        let padded = total
            .div_ceil(divisor)
            .checked_mul(divisor)
            .ok_or_else(|| ModelError::Unsupported("ngram vocabulary overflows".into()))?;
        if !padded.is_multiple_of(cfg.split_ngram_parts) {
            return Err(ModelError::Unsupported(format!(
                "the {padded}-row ngram vocabulary does not split into {} equal shards",
                cfg.split_ngram_parts
            )));
        }
        shapes.push((padded / cfg.split_ngram_parts, column));
    }
    Ok((shapes, ngram_heads))
}

fn need(w: &Weights, name: String, shape: &[usize], dtype: DType) -> Result<(), ModelError> {
    let info = w.info(&name)?;
    if info.shape != shape {
        return Err(ModelError::ShapeMismatch { name, expected: shape.to_vec(), got: info.shape.clone() });
    }
    if info.dtype != dtype {
        return Err(ModelError::Unsupported(format!("{name}: stored as {:?}, expected {dtype:?}", info.dtype)));
    }
    Ok(())
}

/// Validates a scalar `f32` scale tensor (`shape == []` or `[1]`) and returns its value.
pub(crate) fn read_scalar_f32(w: &Weights, name: &str) -> Result<f32, ModelError> {
    let info = w.info(name)?;
    if info.dtype != F32 {
        return Err(ModelError::Unsupported(format!("{name}: stored as {:?}, expected F32", info.dtype)));
    }
    if !(info.shape.is_empty() || info.shape == [1]) {
        return Err(ModelError::ShapeMismatch { name: name.to_string(), expected: vec![1], got: info.shape.clone() });
    }
    let bytes = w.bytes(name)?;
    let val = f32::from_le_bytes(
        bytes.try_into().map_err(|_| ModelError::Format(format!("{name}: {} bytes for one F32", bytes.len())))?,
    );
    if !val.is_finite() || val <= 0.0 {
        return Err(ModelError::Format(format!("{name}: scale {val} must be finite and positive")));
    }
    Ok(val)
}

/// Checks that the weights hold every tensor the configuration implies, with the expected shape
/// and stored type. Tensors are checked one at a time, so an absurd layer count fails at the
/// first missing layer. `model.visual.*` tensors are validated when `cfg.vision` is `Some`;
/// `mtp.*` tensors are validated when `cfg.mtp_num_hidden_layers == 1`.
pub fn validate_weights(cfg: &Qwen4Config, w: &Weights) -> Result<(), ModelError> {
    let h = cfg.hidden_size;
    let hc = cfg.hc_count.checked_mul(h).ok_or_else(|| ModelError::Unsupported("hidden width overflows".into()))?;
    let q = cfg
        .num_attention_heads
        .checked_mul(cfg.head_dim)
        .ok_or_else(|| ModelError::Unsupported("query width overflows".into()))?;
    let q2 = q.checked_mul(2).ok_or_else(|| ModelError::Unsupported("query width overflows".into()))?;
    let kv = cfg
        .num_key_value_heads
        .checked_mul(cfg.head_dim)
        .ok_or_else(|| ModelError::Unsupported("key-value width overflows".into()))?;
    let linear_key = cfg
        .linear_num_key_heads
        .checked_mul(cfg.linear_key_head_dim)
        .ok_or_else(|| ModelError::Unsupported("linear key width overflows".into()))?;
    let linear_value = cfg
        .linear_num_value_heads
        .checked_mul(cfg.linear_value_head_dim)
        .ok_or_else(|| ModelError::Unsupported("linear value width overflows".into()))?;
    let conv_dim = linear_key
        .checked_mul(2)
        .and_then(|v| v.checked_add(linear_value))
        .ok_or_else(|| ModelError::Unsupported("linear convolution width overflows".into()))?;
    let indexer_heads = cfg
        .indexer_n_heads
        .checked_add(cfg.indexer_kv_heads)
        .ok_or_else(|| ModelError::Unsupported("indexer head count overflows".into()))?;
    let indexer_width = indexer_heads
        .checked_mul(cfg.indexer_head_dim)
        .ok_or_else(|| ModelError::Unsupported("indexer width overflows".into()))?;
    let gate_up = cfg
        .moe_intermediate_size
        .checked_mul(2)
        .ok_or_else(|| ModelError::Unsupported("expert width overflows".into()))?;

    let m = "model.language_model";
    need(w, format!("{m}.embed_tokens.weight"), &[cfg.vocab_size, h], BF16)?;
    need(w, "lm_head.weight".into(), &[cfg.vocab_size, h], BF16)?;
    let mixer = format!("{m}.hyper_connection_mixer");
    need(w, format!("{mixer}.hc_norm.weight"), &[hc], BF16)?;
    need(w, format!("{mixer}.input_mix_weight_down.weight"), &[cfg.hc_lowrank, hc], BF16)?;
    need(w, format!("{mixer}.input_mix_weight_up.weight"), &[hc, cfg.hc_lowrank], BF16)?;

    let (ngram_shapes, ngram_heads) = ngram_shard_shapes(cfg)?;
    for layer in 0..cfg.num_hidden_layers {
        let p = format!("{m}.layers.{layer}");
        for part in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let x = format!("{p}.{part}");
            need(w, format!("{x}.hc_norm.weight"), &[hc], BF16)?;
            need(w, format!("{x}.input_mix_weight_down.weight"), &[cfg.hc_lowrank, hc], BF16)?;
            need(w, format!("{x}.input_mix_weight_up.weight"), &[hc, cfg.hc_lowrank], BF16)?;
            need(w, format!("{x}.block_inject_weight.weight"), &[cfg.hc_count, hc], BF16)?;
        }
        if cfg.is_full(layer) {
            let x = format!("{p}.self_attn");
            need(w, format!("{x}.q_proj.weight"), &[q2, h], BF16)?;
            need(w, format!("{x}.k_proj.weight"), &[kv, h], BF16)?;
            need(w, format!("{x}.v_proj.weight"), &[kv, h], BF16)?;
            need(w, format!("{x}.o_proj.weight"), &[h, q], BF16)?;
            need(w, format!("{x}.q_norm.weight"), &[cfg.head_dim], BF16)?;
            need(w, format!("{x}.k_norm.weight"), &[cfg.head_dim], BF16)?;
            let indexer = format!("{x}.indexer");
            need(w, format!("{indexer}.index_qk_proj.weight"), &[indexer_width, h], BF16)?;
            need(w, format!("{indexer}.q_layernorm.weight"), &[cfg.indexer_head_dim], BF16)?;
            need(w, format!("{indexer}.k_layernorm.weight"), &[cfg.indexer_head_dim], BF16)?;
        } else {
            let x = format!("{p}.linear_attn");
            need(w, format!("{x}.in_proj_qkv.weight"), &[conv_dim, h], BF16)?;
            need(w, format!("{x}.in_proj_z.weight"), &[linear_value, h], BF16)?;
            need(w, format!("{x}.in_proj_a.weight"), &[cfg.linear_num_value_heads, h], BF16)?;
            need(w, format!("{x}.in_proj_b.weight"), &[cfg.linear_num_value_heads, h], BF16)?;
            need(w, format!("{x}.conv1d.weight"), &[conv_dim, 1, cfg.linear_conv_kernel_dim], BF16)?;
            need(w, format!("{x}.A_log"), &[cfg.linear_num_value_heads], BF16)?;
            need(w, format!("{x}.dt_bias"), &[cfg.linear_num_value_heads], BF16)?;
            need(w, format!("{x}.norm.weight"), &[cfg.linear_value_head_dim], BF16)?;
            need(w, format!("{x}.out_proj.weight"), &[h, linear_value], BF16)?;
        }

        let mlp = format!("{p}.mlp");
        need(w, format!("{mlp}.gate.weight"), &[cfg.num_experts, h], BF16)?;
        match cfg.weight_format {
            Qwen4WeightFormat::Bf16 => {
                need(w, format!("{mlp}.experts.gate_up_proj"), &[cfg.num_experts, gate_up, h], BF16)?;
                need(w, format!("{mlp}.experts.down_proj"), &[cfg.num_experts, h, cfg.moe_intermediate_size], BF16)?;
            }
            Qwen4WeightFormat::ModelOptNvfp4 => {
                let inter = cfg.moe_intermediate_size;
                for e in 0..cfg.num_experts {
                    let ep = format!("{mlp}.experts.{e}");
                    for proj in ["gate_proj", "up_proj"] {
                        need(w, format!("{ep}.{proj}.weight"), &[inter, h / 2], U8)?;
                        need(w, format!("{ep}.{proj}.weight_scale"), &[inter, h / 16], F8E4M3)?;
                        read_scalar_f32(w, &format!("{ep}.{proj}.weight_scale_2"))?;
                    }
                    need(w, format!("{ep}.down_proj.weight"), &[h, inter / 2], U8)?;
                    need(w, format!("{ep}.down_proj.weight_scale"), &[h, inter / 16], F8E4M3)?;
                    read_scalar_f32(w, &format!("{ep}.down_proj.weight_scale_2"))?;
                }
            }
        }
        need(w, format!("{mlp}.shared_expert.gate_proj.weight"), &[cfg.shared_expert_intermediate_size, h], BF16)?;
        need(w, format!("{mlp}.shared_expert.up_proj.weight"), &[cfg.shared_expert_intermediate_size, h], BF16)?;
        need(w, format!("{mlp}.shared_expert.down_proj.weight"), &[h, cfg.shared_expert_intermediate_size], BF16)?;
        need(w, format!("{mlp}.shared_expert_gate.weight"), &[1, h], BF16)?;

        if let Some(ple_index) = cfg.ple_layer_index(layer) {
            let (rows, dim) = ngram_shapes[ple_index];
            let x = format!("{p}.ple");
            need(w, format!("{x}.key_proj.weight"), &[hc, cfg.ple_embed_dim], BF16)?;
            need(w, format!("{x}.value_proj.weight"), &[h, cfg.ple_embed_dim], BF16)?;
            need(w, format!("{x}.norm_key.weight"), &[hc], BF16)?;
            need(w, format!("{x}.norm_query.weight"), &[hc], BF16)?;
            need(w, format!("{x}.norm_conv.weight"), &[hc], BF16)?;
            need(w, format!("{x}.conv1d.weight"), &[hc, 1, cfg.ple_conv_kernel_size], BF16)?;
            let embedding = format!("{x}.ple_embedding");
            need(w, format!("{embedding}.layer_multipliers"), &[cfg.ngram_size], I64)?;
            need(w, format!("{embedding}.ngram_heads_offsets"), &[ngram_heads], I64)?;
            need(w, format!("{embedding}.ngram_heads_vocab_sizes"), &[ngram_heads], I64)?;
            match cfg.weight_format {
                Qwen4WeightFormat::Bf16 => {
                    for shard in 0..cfg.split_ngram_parts {
                        need(w, format!("{embedding}.ngram_embedding.shard_{shard}.weight"), &[rows, dim], BF16)?;
                    }
                }
                Qwen4WeightFormat::ModelOptNvfp4 => {
                    read_scalar_f32(w, &format!("{embedding}.ngram_embedding.weight_scale"))?;
                    for shard in 0..cfg.split_ngram_parts {
                        need(w, format!("{embedding}.ngram_embedding.shard_{shard}.weight"), &[rows, dim], F8E4M3)?;
                    }
                }
            }
        }
    }
    if cfg.mtp_num_hidden_layers == 1 {
        need(w, "mtp.pre_fc_norm_embedding.weight".into(), &[h], BF16)?;
        need(w, "mtp.pre_fc_norm_hidden.weight".into(), &[hc], BF16)?;
        need(w, "mtp.fc_embedding.weight".into(), &[h, h], BF16)?;
        need(w, "mtp.fc_hidden.weight".into(), &[h, h], BF16)?;
        let p = "mtp.layers.0";
        for part in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let x = format!("{p}.{part}");
            need(w, format!("{x}.hc_norm.weight"), &[hc], BF16)?;
            need(w, format!("{x}.input_mix_weight_down.weight"), &[cfg.hc_lowrank, hc], BF16)?;
            need(w, format!("{x}.input_mix_weight_up.weight"), &[hc, cfg.hc_lowrank], BF16)?;
            need(w, format!("{x}.block_inject_weight.weight"), &[cfg.hc_count, hc], BF16)?;
        }
        let sa = format!("{p}.self_attn");
        need(w, format!("{sa}.q_proj.weight"), &[q2, h], BF16)?;
        need(w, format!("{sa}.k_proj.weight"), &[kv, h], BF16)?;
        need(w, format!("{sa}.v_proj.weight"), &[kv, h], BF16)?;
        need(w, format!("{sa}.o_proj.weight"), &[h, q], BF16)?;
        need(w, format!("{sa}.q_norm.weight"), &[cfg.head_dim], BF16)?;
        need(w, format!("{sa}.k_norm.weight"), &[cfg.head_dim], BF16)?;
        let indexer = format!("{sa}.indexer");
        need(w, format!("{indexer}.index_qk_proj.weight"), &[indexer_width, h], BF16)?;
        need(w, format!("{indexer}.q_layernorm.weight"), &[cfg.indexer_head_dim], BF16)?;
        need(w, format!("{indexer}.k_layernorm.weight"), &[cfg.indexer_head_dim], BF16)?;
        let mlp = format!("{p}.mlp");
        need(w, format!("{mlp}.gate.weight"), &[cfg.num_experts, h], BF16)?;
        // MTP routed experts remain stacked BF16 even in ModelOpt NVFP4 checkpoints.
        need(w, format!("{mlp}.experts.gate_up_proj"), &[cfg.num_experts, gate_up, h], BF16)?;
        need(w, format!("{mlp}.experts.down_proj"), &[cfg.num_experts, h, cfg.moe_intermediate_size], BF16)?;
        need(w, format!("{mlp}.shared_expert.gate_proj.weight"), &[cfg.shared_expert_intermediate_size, h], BF16)?;
        need(w, format!("{mlp}.shared_expert.up_proj.weight"), &[cfg.shared_expert_intermediate_size, h], BF16)?;
        need(w, format!("{mlp}.shared_expert.down_proj.weight"), &[h, cfg.shared_expert_intermediate_size], BF16)?;
        need(w, format!("{mlp}.shared_expert_gate.weight"), &[1, h], BF16)?;
        let mixer = "mtp.hyper_connection_mixer";
        need(w, format!("{mixer}.hc_norm.weight"), &[hc], BF16)?;
        need(w, format!("{mixer}.input_mix_weight_down.weight"), &[cfg.hc_lowrank, hc], BF16)?;
        need(w, format!("{mixer}.input_mix_weight_up.weight"), &[hc, cfg.hc_lowrank], BF16)?;
    }
    if let Some(v) = &cfg.vision {
        validate_vision_weights(v, w)?;
    }
    Ok(())
}

/// Validates all `model.visual.*` BF16 tensors required by `v`.
pub fn validate_vision_weights(v: &Qwen4VisionConfig, w: &Weights) -> Result<(), ModelError> {
    let vh = v.hidden_size;
    let vh3 = vh.checked_mul(3).ok_or_else(|| ModelError::Unsupported("vision qkv width overflows".into()))?;
    let inter = v.intermediate_size;
    let merge_unit = v
        .spatial_merge_size
        .checked_mul(v.spatial_merge_size)
        .ok_or_else(|| ModelError::Unsupported("vision spatial merge unit overflows".into()))?;
    let merged_h =
        vh.checked_mul(merge_unit).ok_or_else(|| ModelError::Unsupported("vision merged width overflows".into()))?;

    let vis = "model.visual";
    need(
        w,
        format!("{vis}.patch_embed.proj.weight"),
        &[vh, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size],
        BF16,
    )?;
    need(w, format!("{vis}.patch_embed.proj.bias"), &[vh], BF16)?;
    need(w, format!("{vis}.pos_embed.weight"), &[v.num_position_embeddings, vh], BF16)?;
    for blk in 0..v.depth {
        let p = format!("{vis}.blocks.{blk}");
        need(w, format!("{p}.norm1.weight"), &[vh], BF16)?;
        need(w, format!("{p}.norm1.bias"), &[vh], BF16)?;
        need(w, format!("{p}.attn.qkv.weight"), &[vh3, vh], BF16)?;
        need(w, format!("{p}.attn.qkv.bias"), &[vh3], BF16)?;
        need(w, format!("{p}.attn.proj.weight"), &[vh, vh], BF16)?;
        need(w, format!("{p}.attn.proj.bias"), &[vh], BF16)?;
        need(w, format!("{p}.norm2.weight"), &[vh], BF16)?;
        need(w, format!("{p}.norm2.bias"), &[vh], BF16)?;
        need(w, format!("{p}.mlp.linear_fc1.weight"), &[inter, vh], BF16)?;
        need(w, format!("{p}.mlp.linear_fc1.bias"), &[inter], BF16)?;
        need(w, format!("{p}.mlp.linear_fc2.weight"), &[vh, inter], BF16)?;
        need(w, format!("{p}.mlp.linear_fc2.bias"), &[vh], BF16)?;
    }
    need(w, format!("{vis}.merger.norm.weight"), &[vh], BF16)?;
    need(w, format!("{vis}.merger.norm.bias"), &[vh], BF16)?;
    need(w, format!("{vis}.merger.linear_fc1.weight"), &[merged_h, merged_h], BF16)?;
    need(w, format!("{vis}.merger.linear_fc1.bias"), &[merged_h], BF16)?;
    need(w, format!("{vis}.merger.linear_fc2.weight"), &[v.out_hidden_size, merged_h], BF16)?;
    need(w, format!("{vis}.merger.linear_fc2.bias"), &[v.out_hidden_size], BF16)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::ModelKind;
    use crate::testutil::{safetensors_bytes, TempDir};
    use crate::weights::Weights;
    use serde_json::json;

    fn minimal_config() -> serde_json::Value {
        // Built in pieces: one literal with every key is deeper than the JSON macro allows.
        let mut text = json!({
            "model_type": "qwen4_moe_text",
            "hidden_size": 4,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 2,
            "vocab_size": 8,
            "max_position_embeddings": 16,
            "bos_token_id": 1,
            "eos_token_id": 1,
            "rms_norm_eps": 1e-6,
            "attention_bias": false,
            "tie_word_embeddings": false,
            "hidden_act": "silu",
            "output_gate_type": "sigmoid",
            "mamba_ssm_dtype": "float32"
        });
        let linear = json!({
            "linear_conv_kernel_dim": 2,
            "linear_key_head_dim": 2,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_value_head_dim": 2,
            "indexer_budget": 4,
            "indexer_compress_ratio": 2,
            "indexer_head_dim": 2,
            "indexer_kv_heads": 1,
            "indexer_n_heads": 2,
            "hc_count": 2,
            "hc_lowrank": 2
        });
        let moe = json!({
            "num_experts": 2,
            "num_experts_per_tok": 1,
            "moe_intermediate_size": 2,
            "shared_expert_intermediate_size": 2,
            "ple_layer_ids": [2],
            "ple_embed_dim": 4,
            "ple_conv_kernel_size": 2,
            "ngram_size": 3,
            "heads_per_ngram": 1,
            "ngram_vocab_size_base": 10,
            "split_ngram_parts": 2,
            "make_ngram_vocab_size_divisible_by": 8,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 1000000,
                "mrope_interleaved": true,
                "mrope_section": [1, 1, 1],
                "partial_rotary_factor": 0.25
            }
        });
        for part in [linear, moe] {
            for (key, value) in part.as_object().expect("an object") {
                text[key] = value.clone();
            }
        }
        json!({"model_type": "qwen4_moe", "text_config": text})
    }

    fn config_dir(config: &serde_json::Value) -> TempDir {
        let d = TempDir::new();
        std::fs::write(d.path().join("config.json"), config.to_string()).unwrap();
        d
    }

    fn weights_dir(config: &serde_json::Value, tensors: &[(&str, Vec<usize>, &str)]) -> TempDir {
        let d = config_dir(config);
        let mut header = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, shape, dtype) in tensors {
            let elem = match *dtype {
                "BF16" => 2,
                "F32" => 4,
                "I64" => 8,
                other => panic!("test model: no element size for {other}"),
            };
            let n: usize = shape.iter().product();
            let start = data.len();
            data.resize(start + n * elem, 0);
            header
                .insert(name.to_string(), json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let bytes = safetensors_bytes(&serde_json::Value::Object(header).to_string(), &data);
        std::fs::write(d.path().join("model.safetensors"), bytes).unwrap();
        d
    }

    fn weights_dir_owned(config: &serde_json::Value, tensors: &[(String, Vec<usize>, &str)]) -> TempDir {
        let borrowed: Vec<(&str, Vec<usize>, &str)> =
            tensors.iter().map(|(name, shape, dtype)| (name.as_str(), shape.clone(), *dtype)).collect();
        weights_dir(config, &borrowed)
    }

    fn refusal(config: serde_json::Value) -> String {
        let d = config_dir(&config);
        match load_config(d.path()) {
            Err(ModelError::Unsupported(msg)) => msg,
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn loads_the_minimal_config() {
        let d = config_dir(&minimal_config());
        let cfg = load_config(d.path()).unwrap();
        assert_eq!((cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size), (4, 2, 8));
        assert_eq!(cfg.layer_types, vec![LayerKind::LinearAttention, LayerKind::FullAttention]);
        assert_eq!((cfg.num_experts, cfg.num_experts_per_tok, cfg.moe_intermediate_size), (2, 1, 2));
        assert_eq!(cfg.ple_layers, [1]);
        assert!(cfg.is_full(1) && !cfg.is_full(0));
        assert_eq!(cfg.ple_layer_index(1), Some(0));
        assert_eq!((cfg.ngram_size, cfg.heads_per_ngram, cfg.split_ngram_parts), (3, 1, 2));
        assert_eq!((cfg.rope_theta, cfg.partial_rotary_factor, cfg.mrope_interleaved), (1_000_000.0, 0.25, true));
        assert_eq!((cfg.bos_token_id, cfg.eos_token_id), (1, 1));
    }

    #[test]
    fn model_kind_reports_qwen4_moe() {
        let d = config_dir(&minimal_config());
        assert_eq!(crate::inkling::model_kind(d.path()).unwrap(), ModelKind::Qwen4Moe);
    }

    #[test]
    fn rejects_wrong_model_types() {
        let mut c = minimal_config();
        c["model_type"] = "llama".into();
        assert!(refusal(c).contains("llama"));

        let mut c = minimal_config();
        c["text_config"]["model_type"] = "qwen4_moe".into();
        assert!(refusal(c).contains("qwen4_moe_text"));

        // A Qwen3 or Llama file has no Qwen4 text_config, so it must be refused as
        // unsupported rather than reported as a malformed Qwen4 file.
        assert!(refusal(json!({"model_type": "llama", "hidden_size": 4096})).contains("llama"));
    }

    #[test]
    fn rejects_fields_the_forward_pass_does_not_implement() {
        for (key, value, word) in [
            ("attention_bias", json!(true), "attention_bias"),
            ("tie_word_embeddings", json!(true), "tie_word_embeddings"),
            ("hidden_act", json!("gelu"), "hidden_act"),
            ("output_gate_type", json!("none"), "output_gate_type"),
            ("mamba_ssm_dtype", json!("bfloat16"), "mamba_ssm_dtype"),
            ("norm_topk_prob", json!(false), "norm_topk_prob"),
        ] {
            let mut c = minimal_config();
            c["text_config"][key] = value;
            assert!(refusal(c).contains(word), "{key}");
        }
    }

    #[test]
    fn rejects_attention_bias() {
        let mut c = minimal_config();
        c["text_config"]["attention_bias"] = json!(true);
        assert!(refusal(c).contains("attention_bias"));
    }

    #[test]
    fn rejects_an_odd_or_over_wide_rotary_width() {
        let mut c = minimal_config();
        c["text_config"]["partial_rotary_factor"] = json!(0.5);
        c["text_config"]["rope_parameters"]["partial_rotary_factor"] = json!(0.5);
        assert!(refusal(c).contains("odd rotary width"));

        let mut c = minimal_config();
        c["text_config"]["head_dim"] = json!(4);
        c["text_config"]["partial_rotary_factor"] = json!(1.0);
        c["text_config"]["rope_parameters"]["partial_rotary_factor"] = json!(1.0);
        assert!(refusal(c).contains("indexer_head_dim"));
    }

    #[test]
    fn rejects_non_default_rope_and_non_interleaved_mrope() {
        let mut c = minimal_config();
        c["text_config"]["rope_parameters"]["rope_type"] = "yarn".into();
        assert!(refusal(c).contains("rope_type"));

        let mut c = minimal_config();
        c["text_config"]["rope_parameters"]["mrope_interleaved"] = json!(false);
        assert!(refusal(c).contains("mrope_interleaved"));
    }

    #[test]
    fn rejects_unknown_layer_types() {
        let mut c = minimal_config();
        c["text_config"]["layer_types"] = json!(["sliding_attention", "full_attention"]);
        assert!(refusal(c).contains("sliding_attention"));

        let mut c = minimal_config();
        c["text_config"]["layer_types"] = json!(["linear_attention"]);
        assert!(refusal(c).contains("layer_types"));
    }

    #[test]
    fn rejects_zero_and_oversized_dimensions() {
        let mut c = minimal_config();
        c["text_config"]["hidden_size"] = json!(0);
        assert!(refusal(c).contains("hidden_size"));

        let mut c = minimal_config();
        c["text_config"]["vocab_size"] = json!(1u64 << 40);
        let msg = refusal(c);
        assert!(msg.contains("vocab_size") && msg.contains("more than"), "{msg}");
    }

    #[test]
    fn rejects_ple_layers_and_head_widths_that_do_not_fit() {
        for ids in [json!([0]), json!([3]), json!([2, 1])] {
            let mut c = minimal_config();
            c["text_config"]["ple_layer_ids"] = ids.clone();
            assert!(refusal(c).contains("ple_layer_ids"), "{ids}");
        }
        let mut c = minimal_config();
        c["text_config"]["ple_embed_dim"] = json!(3);
        assert!(refusal(c).contains("ple_embed_dim"));
    }

    #[test]
    fn rejects_an_absurd_number_of_ngram_heads() {
        let mut c = minimal_config();
        c["text_config"]["heads_per_ngram"] = json!(8_388_608);
        c["text_config"]["ple_embed_dim"] = json!(16_777_216);
        let msg = refusal(c);
        assert!(msg.contains("n-gram heads") && msg.contains("ngram_size") && msg.contains("4096"), "{msg}");

        // More PLE layers multiply the total, even when each layer is under the cap.
        let mut c = minimal_config();
        c["text_config"]["ple_layer_ids"] = json!([1, 2]);
        c["text_config"]["ngram_size"] = json!(2);
        c["text_config"]["heads_per_ngram"] = json!(3000);
        c["text_config"]["ple_embed_dim"] = json!(3000);
        let msg = refusal(c);
        assert!(msg.contains("6000") && msg.contains("4096"), "{msg}");
    }

    #[test]
    fn ngram_shard_shapes_uses_one_global_prime_sequence() {
        let mut c = minimal_config();
        c["text_config"]["ple_layer_ids"] = json!([1, 2]);
        let d = config_dir(&c);
        let cfg = load_config(d.path()).unwrap();
        // base 10, two heads: layer 0 uses 11 + 13, layer 1 uses 17 + 19.
        let (shapes, heads) = ngram_shard_shapes(&cfg).unwrap();
        assert_eq!(heads, 2);
        assert_eq!(shapes, vec![(12, 2), (20, 2)]);
    }

    #[test]
    fn rejects_partial_rotary_factor_above_one() {
        let mut c = minimal_config();
        c["text_config"]["partial_rotary_factor"] = json!(2.0);
        c["text_config"]["rope_parameters"]["partial_rotary_factor"] = json!(2.0);
        assert!(refusal(c).contains("partial_rotary_factor"));
    }

    #[test]
    fn rejects_gdn_value_heads_that_do_not_group() {
        let mut c = minimal_config();
        c["text_config"]["linear_num_value_heads"] = json!(3);
        assert!(refusal(c).contains("linear_num_value_heads"));
    }

    #[test]
    fn rejects_conflicting_partial_rotary_factor() {
        let mut c = minimal_config();
        c["text_config"]["rope_parameters"]["partial_rotary_factor"] = json!(0.5);
        assert!(refusal(c).contains("partial_rotary_factor"));
    }

    #[test]
    fn missing_field_is_a_format_error_naming_it() {
        let mut c = minimal_config();
        c["text_config"].as_object_mut().unwrap().remove("hidden_size");
        let d = config_dir(&c);
        assert!(matches!(load_config(d.path()), Err(ModelError::Format(msg)) if msg.contains("hidden_size")));
    }

    #[test]
    fn missing_config_file_names_the_path() {
        let d = TempDir::new();
        let e = load_config(d.path()).unwrap_err();
        assert!(matches!(e, ModelError::Io { .. }) && e.to_string().contains("config.json"), "{e}");
    }

    #[test]
    fn names_a_missing_tensor() {
        let d = weights_dir(&minimal_config(), &[]);
        let cfg = load_config(d.path()).unwrap();
        let w = Weights::open_dir(d.path()).unwrap();
        assert!(matches!(
            validate_weights(&cfg, &w),
            Err(ModelError::MissingTensor(n)) if n == "model.language_model.embed_tokens.weight"
        ));
    }

    #[test]
    fn names_a_misshaped_tensor() {
        let d = weights_dir(&minimal_config(), &[("model.language_model.embed_tokens.weight", vec![7, 4], "BF16")]);
        let cfg = load_config(d.path()).unwrap();
        let w = Weights::open_dir(d.path()).unwrap();
        match validate_weights(&cfg, &w) {
            Err(ModelError::ShapeMismatch { name, expected, got }) => {
                assert_eq!(name, "model.language_model.embed_tokens.weight");
                assert_eq!((expected, got), (vec![8, 4], vec![7, 4]));
            }
            other => panic!("expected ShapeMismatch, got {other:?}"),
        }
    }

    #[test]
    fn rejects_weights_that_are_not_bf16() {
        let d = weights_dir(&minimal_config(), &[("model.language_model.embed_tokens.weight", vec![8, 4], "F32")]);
        let cfg = load_config(d.path()).unwrap();
        let w = Weights::open_dir(d.path()).unwrap();
        assert!(
            matches!(validate_weights(&cfg, &w), Err(ModelError::Unsupported(m)) if m.contains("embed_tokens.weight") && m.contains("F32"))
        );
    }

    /// Every text tensor the minimal configuration implies, plus a visual and an mtp tensor.
    fn full_tensors() -> Vec<(String, Vec<usize>, &'static str)> {
        let mut t: Vec<(String, Vec<usize>, &'static str)> = vec![
            ("model.language_model.embed_tokens.weight".to_string(), vec![8, 4], "BF16"),
            ("lm_head.weight".to_string(), vec![8, 4], "BF16"),
            ("model.language_model.hyper_connection_mixer.hc_norm.weight".to_string(), vec![8], "BF16"),
            (
                "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".to_string(),
                vec![2, 8],
                "BF16",
            ),
            ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".to_string(), vec![8, 2], "BF16"),
        ];
        for layer in 0..2 {
            let p = format!("model.language_model.layers.{layer}");
            for part in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let x = format!("{p}.{part}");
                for (suffix, shape) in [
                    ("hc_norm.weight", vec![8]),
                    ("input_mix_weight_down.weight", vec![2, 8]),
                    ("input_mix_weight_up.weight", vec![8, 2]),
                    ("block_inject_weight.weight", vec![2, 8]),
                ] {
                    t.push((format!("{x}.{suffix}"), shape, "BF16"));
                }
            }
            let mlp = format!("{p}.mlp");
            for (suffix, shape) in [
                ("gate.weight", vec![2, 4]),
                ("experts.gate_up_proj", vec![2, 4, 4]),
                ("experts.down_proj", vec![2, 4, 2]),
                ("shared_expert.gate_proj.weight", vec![2, 4]),
                ("shared_expert.up_proj.weight", vec![2, 4]),
                ("shared_expert.down_proj.weight", vec![4, 2]),
                ("shared_expert_gate.weight", vec![1, 4]),
            ] {
                t.push((format!("{mlp}.{suffix}"), shape, "BF16"));
            }
        }
        for (suffix, shape) in [
            ("in_proj_qkv.weight", vec![12, 4]),
            ("in_proj_z.weight", vec![4, 4]),
            ("in_proj_a.weight", vec![2, 4]),
            ("in_proj_b.weight", vec![2, 4]),
            ("conv1d.weight", vec![12, 1, 2]),
            ("A_log", vec![2]),
            ("dt_bias", vec![2]),
            ("norm.weight", vec![2]),
            ("out_proj.weight", vec![4, 4]),
        ] {
            t.push((format!("model.language_model.layers.0.linear_attn.{suffix}"), shape, "BF16"));
        }
        for (suffix, shape) in [
            ("q_proj.weight", vec![8, 4]),
            ("k_proj.weight", vec![2, 4]),
            ("v_proj.weight", vec![2, 4]),
            ("o_proj.weight", vec![4, 4]),
            ("q_norm.weight", vec![2]),
            ("k_norm.weight", vec![2]),
            ("indexer.index_qk_proj.weight", vec![6, 4]),
            ("indexer.q_layernorm.weight", vec![2]),
            ("indexer.k_layernorm.weight", vec![2]),
        ] {
            t.push((format!("model.language_model.layers.1.self_attn.{suffix}"), shape, "BF16"));
        }
        for (suffix, shape) in [
            ("key_proj.weight", vec![8, 4]),
            ("value_proj.weight", vec![4, 4]),
            ("norm_key.weight", vec![8]),
            ("norm_query.weight", vec![8]),
            ("norm_conv.weight", vec![8]),
            ("conv1d.weight", vec![8, 1, 2]),
        ] {
            t.push((format!("model.language_model.layers.1.ple.{suffix}"), shape, "BF16"));
        }
        for (suffix, shape, dtype) in [
            ("layer_multipliers", vec![3], "I64"),
            ("ngram_heads_offsets", vec![2], "I64"),
            ("ngram_heads_vocab_sizes", vec![2], "I64"),
            ("ngram_embedding.shard_0.weight", vec![12, 2], "BF16"),
            ("ngram_embedding.shard_1.weight", vec![12, 2], "BF16"),
        ] {
            t.push((format!("model.language_model.layers.1.ple.ple_embedding.{suffix}"), shape, dtype));
        }
        t.push(("model.visual.dummy.weight".to_string(), vec![1], "BF16"));
        t.push(("mtp.dummy.weight".to_string(), vec![1], "BF16"));
        t
    }

    #[test]
    fn a_complete_checkpoint_validates_and_extras_are_ignored() {
        let d = weights_dir_owned(&minimal_config(), &full_tensors());
        let cfg = load_config(d.path()).unwrap();
        let w = Weights::open_dir(d.path()).unwrap();
        validate_weights(&cfg, &w).unwrap();
    }

    #[test]
    fn rejects_ple_metadata_that_is_not_i64() {
        let mut tensors = full_tensors();
        for t in &mut tensors {
            if t.0.ends_with("ple_embedding.layer_multipliers") {
                t.2 = "BF16";
            }
        }
        let d = weights_dir_owned(&minimal_config(), &tensors);
        let cfg = load_config(d.path()).unwrap();
        let w = Weights::open_dir(d.path()).unwrap();
        assert!(matches!(
            validate_weights(&cfg, &w),
            Err(ModelError::Unsupported(m)) if m.contains("layer_multipliers") && m.contains("I64")
        ));
    }

    #[test]
    fn loads_and_validates_generation_defaults() {
        let dir = TempDir::new();
        assert_eq!(load_generation_defaults(dir.path()).unwrap(), None);

        std::fs::write(
            dir.path().join("generation_config.json"),
            r#"{"bos_token_id": 248044, "do_sample": true, "temperature": 1.0, "top_p": 0.95, "top_k": 20}"#,
        )
        .unwrap();
        assert_eq!(
            load_generation_defaults(dir.path()).unwrap(),
            Some(GenerationDefaults { temperature: Some(1.0), top_p: Some(0.95), top_k: Some(20) })
        );

        std::fs::write(dir.path().join("generation_config.json"), r#"{"do_sample": false, "temperature": 0.8}"#)
            .unwrap();
        assert_eq!(
            load_generation_defaults(dir.path()).unwrap(),
            Some(GenerationDefaults { temperature: Some(0.0), top_p: None, top_k: None })
        );

        for bad in
            [r#"{"temperature": -0.5}"#, r#"{"top_p": 0.0}"#, r#"{"top_p": 1.5}"#, r#"{"top_k": -1}"#, r#"{not json"#]
        {
            std::fs::write(dir.path().join("generation_config.json"), bad).unwrap();
            assert!(matches!(load_generation_defaults(dir.path()), Err(ModelError::Format(_))), "{bad}");
        }
    }

    #[test]
    fn validates_real_qwen4_checkpoint() {
        let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B") else {
            eprintln!("skip: DLUTH_QWEN4_35B_A3B not set");
            return;
        };
        let dir = std::path::Path::new(&dir);
        assert_eq!(crate::inkling::model_kind(dir).unwrap(), ModelKind::Qwen4Moe);
        let cfg = load_config(dir).unwrap();
        assert_eq!((cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size), (2048, 40, 248320));
        assert_eq!(cfg.ple_layers, [1]);
        let w = Weights::open_dir(dir).unwrap();
        validate_weights(&cfg, &w).unwrap();
    }
}

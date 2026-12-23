//! Configuration and strict weight validation for Muse-Glimmer-1.5 (`model_type = "muse_glimmer"`).
//!
//! Muse-Glimmer-1.5 is a dense causal transformer (52 layers, hidden 6656, intermediate 19968,
//! 32Q/2KV GQA with head_dim 128) paired with an optional 50-layer ViT-G/14 perception encoder:
//! - Alternating local sliding-window RoPE attention (39 layers, window 2048, theta 500,000)
//!   and global NoPE attention (13 layers, `layer_rope_theta = 0`);
//! - Weightless RMSNorm on `embed_tokens` and Q/K (`qk_scale_factor = 3.87` applied to Q),
//!   four centered RMSNorms (`1 + weight`) per decoder layer (`rms_norm_eps` pre, `post_norm_eps`
//!   post), sigmoid attention output gating (`self_attn.gate_proj`), plain final RMSNorm, and
//!   `final_logit_softcapping * tanh(logits * output_multiplier / final_logit_softcapping)`;
//! - Either unquantized BF16 (e.g. tiny fixtures) or ModelOpt `MIXED_PRECISION` NVFP4 (`group_size = 16`,
//!   W4A4 MLP with `input_scale`, W4A16 attention/`embed_tokens`/`lm_head`, and MXFP8 + W4A16 NVFP4
//!   vision encoder).
//!
//! The loader refuses any field value the engine does not implement.

use crate::error::ModelError;
use crate::weights::Weights;
use dluth_core::DType::{self, BF16, F32, F8E4M3, U8};
use serde::Deserialize;
use std::collections::BTreeMap;
use std::path::Path;

/// Stored weight format of a Muse-Glimmer checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseGlimmerWeightFormat {
    /// Unquantized BF16 checkpoint (no `quantization_config`).
    Bf16,
    /// ModelOpt `MIXED_PRECISION` checkpoint: NVFP4 (`group_size = 16`) for all text linears,
    /// `embed_tokens`, and `lm_head` (W4A4 with `input_scale` on MLP, W4A16 elsewhere), plus
    /// MXFP8 (`group_size = 32`) + W4A16 NVFP4 in the vision encoder.
    ModelOptNvfp4,
}

/// Attention kind for one text decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseGlimmerLayerKind {
    SlidingAttention,
    FullAttention,
}

/// Attention kind for one vision encoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseGlimmerVisionLayerKind {
    WindowAttention,
    FullAttention,
}

/// Configuration of the Muse-Glimmer ViT-G/14 perception encoder (`vision_config`), when present.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerVisionConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub patch_size: usize,
    pub patch_temporal: usize,
    pub merge_size: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub rope_theta: f32,
    pub video_compression_ratio: usize,
    pub layer_types: Vec<MuseGlimmerVisionLayerKind>,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
}

impl MuseGlimmerVisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn patch_input_dim(&self) -> usize {
        self.patch_temporal * 3 * self.patch_size * self.patch_size
    }
}

/// Validated configuration of a Muse-Glimmer checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerConfig {
    pub weight_format: MuseGlimmerWeightFormat,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: u32,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,

    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
    pub final_logit_softcapping: f32,
    pub rope_theta: f32,
    pub sliding_window: usize,
    pub layer_types: Vec<MuseGlimmerLayerKind>,
    /// Per-layer RoPE base theta; `0.0` means NoPE (no rotary embedding).
    pub layer_rope_theta: Vec<f32>,

    pub vision: Option<MuseGlimmerVisionConfig>,
}

impl MuseGlimmerConfig {
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn kv_groups(&self) -> usize {
        self.num_attention_heads / self.num_key_value_heads
    }

    pub fn is_sliding(&self, layer: usize) -> bool {
        self.layer_types[layer] == MuseGlimmerLayerKind::SlidingAttention
    }

    pub fn is_nope(&self, layer: usize) -> bool {
        self.layer_rope_theta[layer] == 0.0
    }

    pub fn primary_eos(&self) -> u32 {
        self.eos_token_ids[0]
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum EosField {
    One(u32),
    Many(Vec<u32>),
}

#[derive(Deserialize)]
struct RawRopeParameters {
    rope_theta: f32,
    #[serde(default = "default_rope_type")]
    rope_type: String,
}

fn default_rope_type() -> String {
    "default".to_string()
}

#[derive(Deserialize)]
struct RawQuantLayer {
    quant_algo: String,
    #[serde(default)]
    group_size: Option<usize>,
}

#[derive(Deserialize)]
struct RawQuantConfig {
    quant_method: String,
    quant_algo: String,
    #[serde(default)]
    kv_cache_quant_algo: Option<String>,
    #[serde(default)]
    quantized_layers: BTreeMap<String, RawQuantLayer>,
}

#[derive(Deserialize)]
struct RawTextConfig {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    hidden_activation: String,
    max_position_embeddings: usize,
    rms_norm_eps: f32,
    post_norm_eps: f32,
    qk_scale_factor: f32,
    output_multiplier: f32,
    final_logit_softcapping: f32,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    attention_dropout: f32,
    #[serde(default)]
    tie_word_embeddings: bool,
    rope_parameters: RawRopeParameters,
    #[serde(default)]
    sliding_window: Option<usize>,
    layer_types: Vec<String>,
    layer_rope_theta: Vec<f32>,
    bos_token_id: u32,
    eos_token_id: EosField,
    #[serde(default)]
    pad_token_id: Option<u32>,
}

#[derive(Deserialize)]
struct RawVisionConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    patch_size: usize,
    patch_temporal: usize,
    merge_size: usize,
    pos_emb_height: usize,
    pos_emb_width: usize,
    max_position_embeddings: usize,
    layer_norm_eps: f32,
    hidden_act: String,
    #[serde(default)]
    use_ij_pos_encoding: bool,
    #[serde(default = "default_video_compression")]
    video_compression_ratio: usize,
    rope_parameters: RawRopeParameters,
    layer_types: Vec<String>,
}

fn default_video_compression() -> usize {
    1
}

#[derive(Deserialize)]
struct RawRootConfig {
    model_type: String,
    #[serde(default)]
    text_config: Option<RawTextConfig>,
    #[serde(default)]
    vision_config: Option<RawVisionConfig>,
    #[serde(default)]
    quantization_config: Option<RawQuantConfig>,
    #[serde(default)]
    image_token_id: Option<u32>,
    #[serde(default)]
    video_token_id: Option<u32>,
    #[serde(default)]
    out_hidden_size: Option<usize>,
    #[serde(default)]
    projector_hidden_size: Option<usize>,
    #[serde(default)]
    projector_hidden_act: Option<String>,
}

fn unsupported(msg: impl Into<String>) -> ModelError {
    ModelError::Unsupported(format!("config.json: {}", msg.into()))
}

fn format_err(msg: impl Into<String>) -> ModelError {
    ModelError::Format(format!("config.json: {}", msg.into()))
}

fn positive(name: &str, v: usize) -> Result<usize, ModelError> {
    if v == 0 {
        return Err(format_err(format!("{name} must be positive")));
    }
    Ok(v)
}

fn positive_f32(name: &str, v: f32) -> Result<f32, ModelError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(format_err(format!("{name} must be finite and positive, got {v}")));
    }
    Ok(v)
}

fn check_multiple(name: &str, v: usize, factor: usize) -> Result<(), ModelError> {
    if !v.is_multiple_of(factor) {
        return Err(format_err(format!("{name} ({v}) must be a multiple of {factor}")));
    }
    Ok(())
}

fn parse_quant_format(
    quant: Option<&RawQuantConfig>,
    num_layers: usize,
    vision_layers: Option<usize>,
) -> Result<MuseGlimmerWeightFormat, ModelError> {
    let Some(q) = quant else {
        return Ok(MuseGlimmerWeightFormat::Bf16);
    };
    if q.quant_method != "modelopt" {
        return Err(unsupported(format!(
            "quantization_config.quant_method is {:?}, expected \"modelopt\"",
            q.quant_method
        )));
    }
    if q.quant_algo != "MIXED_PRECISION" {
        return Err(unsupported(format!(
            "quantization_config.quant_algo is {:?}, expected \"MIXED_PRECISION\"",
            q.quant_algo
        )));
    }
    if let Some(ref kv) = q.kv_cache_quant_algo {
        return Err(unsupported(format!("quantization_config.kv_cache_quant_algo is {kv:?}, expected null")));
    }
    if q.quantized_layers.is_empty() {
        return Err(format_err("quantization_config.quantized_layers is empty"));
    }

    let check_entry = |key: &str, expected_algo: &str, expected_group: usize| -> Result<(), ModelError> {
        let Some(entry) = q.quantized_layers.get(key) else {
            return Err(unsupported(format!("quantization_config.quantized_layers missing {key:?}")));
        };
        if entry.quant_algo != expected_algo || entry.group_size != Some(expected_group) {
            return Err(unsupported(format!(
                "quantization_config.quantized_layers[{key:?}] is ({:?}, {:?}), expected ({expected_algo:?}, Some({expected_group}))",
                entry.quant_algo, entry.group_size
            )));
        }
        Ok(())
    };

    check_entry("model.language_model.embed_tokens", "W4A16_NVFP4", 16)?;
    check_entry("lm_head", "W4A16_NVFP4", 16)?;
    for i in 0..num_layers {
        let p = format!("model.language_model.layers.{i}");
        for attn in ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"] {
            check_entry(&format!("{p}.self_attn.{attn}"), "W4A16_NVFP4", 16)?;
        }
        for mlp in ["gate_proj", "up_proj", "down_proj"] {
            check_entry(&format!("{p}.mlp.{mlp}"), "NVFP4", 16)?;
        }
    }
    if let Some(vl) = vision_layers {
        for i in 0..vl {
            let p = format!("model.vision_tower.layers.{i}");
            for attn in ["q_proj", "k_proj", "v_proj", "proj"] {
                check_entry(&format!("{p}.attn.{attn}"), "MXFP8", 32)?;
            }
            check_entry(&format!("{p}.mlp.fc1"), "W4A16_NVFP4", 16)?;
            check_entry(&format!("{p}.mlp.fc2"), "MXFP8", 32)?;
        }
    }
    Ok(MuseGlimmerWeightFormat::ModelOptNvfp4)
}

/// Reads and validates `<dir>/config.json` for a Muse-Glimmer checkpoint.
pub fn load_config(dir: &Path) -> Result<MuseGlimmerConfig, ModelError> {
    let path = dir.join("config.json");
    let bytes = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    let raw: RawRootConfig = serde_json::from_slice(&bytes).map_err(|e| format_err(e.to_string()))?;

    let (t, vision_raw) = match raw.model_type.as_str() {
        "muse_glimmer" => {
            let t = raw.text_config.ok_or_else(|| format_err("muse_glimmer config missing text_config"))?;
            (t, raw.vision_config)
        }
        "muse_glimmer_text" => {
            let t: RawTextConfig = serde_json::from_slice(&bytes).map_err(|e| format_err(e.to_string()))?;
            (t, None)
        }
        other => {
            return Err(unsupported(format!(
                "model_type is {other:?}, expected \"muse_glimmer\" or \"muse_glimmer_text\""
            )));
        }
    };

    if t.model_type != "muse_glimmer_text" {
        return Err(unsupported(format!(
            "text_config.model_type is {:?}, expected \"muse_glimmer_text\"",
            t.model_type
        )));
    }
    if t.hidden_activation != "silu" {
        return Err(unsupported(format!("hidden_activation is {:?}, only \"silu\" is supported", t.hidden_activation)));
    }
    if t.attention_bias {
        return Err(unsupported("attention_bias is true"));
    }
    if t.attention_dropout != 0.0 {
        return Err(unsupported(format!("attention_dropout is {}, expected 0.0", t.attention_dropout)));
    }
    if t.tie_word_embeddings {
        return Err(unsupported("tie_word_embeddings is true"));
    }
    if t.rope_parameters.rope_type != "default" {
        return Err(unsupported(format!(
            "rope_parameters.rope_type is {:?}, only \"default\" is supported",
            t.rope_parameters.rope_type
        )));
    }

    let vocab_size = positive("vocab_size", t.vocab_size)?;
    let hidden_size = positive("hidden_size", t.hidden_size)?;
    let intermediate_size = positive("intermediate_size", t.intermediate_size)?;
    let num_hidden_layers = positive("num_hidden_layers", t.num_hidden_layers)?;
    let num_attention_heads = positive("num_attention_heads", t.num_attention_heads)?;
    let num_key_value_heads = positive("num_key_value_heads", t.num_key_value_heads)?;
    let head_dim = positive("head_dim", t.head_dim)?;
    let max_position_embeddings = positive("max_position_embeddings", t.max_position_embeddings)?;

    if !num_attention_heads.is_multiple_of(num_key_value_heads) {
        return Err(format_err(format!(
            "num_attention_heads ({num_attention_heads}) must be divisible by num_key_value_heads ({num_key_value_heads})"
        )));
    }
    if !head_dim.is_multiple_of(2) {
        return Err(format_err(format!("head_dim ({head_dim}) must be even for RoPE")));
    }
    let q_dim = num_attention_heads
        .checked_mul(head_dim)
        .ok_or_else(|| format_err("num_attention_heads * head_dim overflows"))?;
    let kv_dim = num_key_value_heads
        .checked_mul(head_dim)
        .ok_or_else(|| format_err("num_key_value_heads * head_dim overflows"))?;

    let rms_norm_eps = positive_f32("rms_norm_eps", t.rms_norm_eps)?;
    let post_norm_eps = positive_f32("post_norm_eps", t.post_norm_eps)?;
    let qk_scale_factor = positive_f32("qk_scale_factor", t.qk_scale_factor)?;
    let output_multiplier = positive_f32("output_multiplier", t.output_multiplier)?;
    let final_logit_softcapping = positive_f32("final_logit_softcapping", t.final_logit_softcapping)?;
    let rope_theta = positive_f32("rope_parameters.rope_theta", t.rope_parameters.rope_theta)?;

    if t.layer_types.len() != num_hidden_layers {
        return Err(format_err(format!(
            "layer_types length ({}) != num_hidden_layers ({num_hidden_layers})",
            t.layer_types.len()
        )));
    }
    let mut layer_types = Vec::with_capacity(num_hidden_layers);
    let mut any_sliding = false;
    for (i, kind) in t.layer_types.iter().enumerate() {
        match kind.as_str() {
            "sliding_attention" => {
                any_sliding = true;
                layer_types.push(MuseGlimmerLayerKind::SlidingAttention);
            }
            "full_attention" => layer_types.push(MuseGlimmerLayerKind::FullAttention),
            other => {
                return Err(unsupported(format!(
                    "layer_types[{i}] is {other:?}, expected \"sliding_attention\" or \"full_attention\""
                )));
            }
        }
    }
    let sliding_window = if any_sliding {
        positive("sliding_window", t.sliding_window.unwrap_or(0))?
    } else {
        t.sliding_window.unwrap_or(0)
    };

    if t.layer_rope_theta.len() != num_hidden_layers {
        return Err(format_err(format!(
            "layer_rope_theta length ({}) != num_hidden_layers ({num_hidden_layers})",
            t.layer_rope_theta.len()
        )));
    }
    for (i, &theta) in t.layer_rope_theta.iter().enumerate() {
        if !theta.is_finite() || theta < 0.0 {
            return Err(format_err(format!("layer_rope_theta[{i}] must be finite and >= 0, got {theta}")));
        }
    }

    let eos_token_ids = match t.eos_token_id {
        EosField::One(id) => vec![id],
        EosField::Many(ids) => {
            if ids.is_empty() {
                return Err(format_err("eos_token_id list is empty"));
            }
            ids
        }
    };
    let pad_token_id = t.pad_token_id.unwrap_or(eos_token_ids[0]);

    let vision = match vision_raw {
        None => None,
        Some(v) => {
            if v.model_type != "muse_glimmer_vision" {
                return Err(unsupported(format!(
                    "vision_config.model_type is {:?}, expected \"muse_glimmer_vision\"",
                    v.model_type
                )));
            }
            if v.hidden_act != "gelu" {
                return Err(unsupported(format!(
                    "vision_config.hidden_act is {:?}, only \"gelu\" is supported",
                    v.hidden_act
                )));
            }
            if !v.use_ij_pos_encoding {
                return Err(unsupported("vision_config.use_ij_pos_encoding is false"));
            }
            if v.rope_parameters.rope_type != "default" && v.rope_parameters.rope_type != "axial" {
                return Err(unsupported(format!(
                    "vision_config.rope_parameters.rope_type is {:?}, expected \"default\" or \"axial\"",
                    v.rope_parameters.rope_type
                )));
            }
            if let Some(ref act) = raw.projector_hidden_act {
                if act != "gelu" {
                    return Err(unsupported(format!("projector_hidden_act is {act:?}, only \"gelu\" is supported")));
                }
            }
            let v_layers = positive("vision_config.num_hidden_layers", v.num_hidden_layers)?;
            let v_hidden = positive("vision_config.hidden_size", v.hidden_size)?;
            let v_inter = positive("vision_config.intermediate_size", v.intermediate_size)?;
            let v_heads = positive("vision_config.num_attention_heads", v.num_attention_heads)?;
            let patch_size = positive("vision_config.patch_size", v.patch_size)?;
            let patch_temporal = positive("vision_config.patch_temporal", v.patch_temporal)?;
            let merge_size = positive("vision_config.merge_size", v.merge_size)?;
            let pos_emb_height = positive("vision_config.pos_emb_height", v.pos_emb_height)?;
            let pos_emb_width = positive("vision_config.pos_emb_width", v.pos_emb_width)?;
            let v_max_pos = positive("vision_config.max_position_embeddings", v.max_position_embeddings)?;
            let v_ln_eps = positive_f32("vision_config.layer_norm_eps", v.layer_norm_eps)?;
            let v_rope_theta = positive_f32("vision_config.rope_parameters.rope_theta", v.rope_parameters.rope_theta)?;
            let video_compression_ratio = positive("vision_config.video_compression_ratio", v.video_compression_ratio)?;

            if !v_hidden.is_multiple_of(v_heads) || !(v_hidden / v_heads).is_multiple_of(4) {
                return Err(format_err(format!(
                    "vision_config head_dim ({v_hidden} / {v_heads}) must be a multiple of 4 for axial 2D RoPE"
                )));
            }
            if pos_emb_height != pos_emb_width {
                return Err(unsupported(format!(
                    "vision_config non-square pos_emb grid ({pos_emb_height}x{pos_emb_width})"
                )));
            }
            if pos_emb_height.checked_mul(pos_emb_width) != Some(v_max_pos) {
                return Err(format_err(format!(
                    "vision_config.max_position_embeddings ({v_max_pos}) != pos_emb_height * pos_emb_width ({pos_emb_height} * {pos_emb_width})"
                )));
            }
            if v.layer_types.len() != v_layers {
                return Err(format_err(format!(
                    "vision_config.layer_types length ({}) != vision_config.num_hidden_layers ({v_layers})",
                    v.layer_types.len()
                )));
            }
            let mut v_layer_types = Vec::with_capacity(v_layers);
            for (i, kind) in v.layer_types.iter().enumerate() {
                match kind.as_str() {
                    "window_attention" => v_layer_types.push(MuseGlimmerVisionLayerKind::WindowAttention),
                    "full_attention" => v_layer_types.push(MuseGlimmerVisionLayerKind::FullAttention),
                    other => {
                        return Err(unsupported(format!(
                            "vision_config.layer_types[{i}] is {other:?}, expected \"window_attention\" or \"full_attention\""
                        )));
                    }
                }
            }
            let expected_out = v_hidden
                .checked_mul(merge_size)
                .and_then(|x| x.checked_mul(merge_size))
                .ok_or_else(|| format_err("vision out_hidden_size overflows"))?;
            let out_hidden_size = positive("out_hidden_size", raw.out_hidden_size.unwrap_or(expected_out))?;
            if out_hidden_size != expected_out {
                return Err(format_err(format!(
                    "out_hidden_size ({out_hidden_size}) != vision hidden_size * merge_size^2 ({expected_out})"
                )));
            }
            let projector_hidden_size = positive("projector_hidden_size", raw.projector_hidden_size.unwrap_or(0))?;

            Some(MuseGlimmerVisionConfig {
                num_hidden_layers: v_layers,
                hidden_size: v_hidden,
                intermediate_size: v_inter,
                num_attention_heads: v_heads,
                patch_size,
                patch_temporal,
                merge_size,
                pos_emb_height,
                pos_emb_width,
                max_position_embeddings: v_max_pos,
                layer_norm_eps: v_ln_eps,
                rope_theta: v_rope_theta,
                video_compression_ratio,
                layer_types: v_layer_types,
                out_hidden_size,
                projector_hidden_size,
            })
        }
    };

    let weight_format = parse_quant_format(
        raw.quantization_config.as_ref(),
        num_hidden_layers,
        vision.as_ref().map(|v| v.num_hidden_layers),
    )?;

    if weight_format == MuseGlimmerWeightFormat::ModelOptNvfp4 {
        check_multiple("hidden_size", hidden_size, 16)?;
        check_multiple("intermediate_size", intermediate_size, 16)?;
        check_multiple("q_dim", q_dim, 16)?;
        check_multiple("kv_dim", kv_dim, 16)?;
        if let Some(ref v) = vision {
            check_multiple("vision_config.hidden_size", v.hidden_size, 32)?;
            check_multiple("vision_config.intermediate_size", v.intermediate_size, 32)?;
        }
    }

    Ok(MuseGlimmerConfig {
        weight_format,
        bos_token_id: t.bos_token_id,
        eos_token_ids,
        pad_token_id,
        image_token_id: raw.image_token_id,
        video_token_id: raw.video_token_id,
        vocab_size,
        hidden_size,
        intermediate_size,
        num_hidden_layers,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        max_position_embeddings,
        rms_norm_eps,
        post_norm_eps,
        qk_scale_factor,
        output_multiplier,
        final_logit_softcapping,
        rope_theta,
        sliding_window,
        layer_types,
        layer_rope_theta: t.layer_rope_theta,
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

/// Checks a single-element F32 scalar scale tensor, accepting either 0-D `[]` or 1-D `[1]`.
fn need_f32_scalar(w: &Weights, name: impl AsRef<str>) -> Result<(), ModelError> {
    let name = name.as_ref();
    let info = w.info(name)?;
    if info.dtype != F32 {
        return Err(ModelError::Format(format!("{name}: stored as {:?}, expected F32", info.dtype)));
    }
    if !info.shape.is_empty() && info.shape.as_slice() != [1] {
        return Err(ModelError::Format(format!("{name}: shape is {:?}, expected [] or [1]", info.shape)));
    }
    Ok(())
}

fn need_nvfp4(w: &Weights, prefix: &str, rows: usize, cols: usize, need_input_scale: bool) -> Result<(), ModelError> {
    need(w, format!("{prefix}.weight"), &[rows, cols / 2], U8)?;
    need(w, format!("{prefix}.weight_scale"), &[rows, cols / 16], F8E4M3)?;
    need_f32_scalar(w, format!("{prefix}.weight_scale_2"))?;
    if need_input_scale {
        need_f32_scalar(w, format!("{prefix}.input_scale"))?;
    }
    Ok(())
}

fn need_mxfp8(w: &Weights, prefix: &str, rows: usize, cols: usize) -> Result<(), ModelError> {
    need(w, format!("{prefix}.weight"), &[rows, cols], F8E4M3)?;
    need(w, format!("{prefix}.weight_scale_inv"), &[rows, cols / 32], U8)
}

fn need_text_linear(
    w: &Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
    fmt: MuseGlimmerWeightFormat,
    need_input_scale: bool,
) -> Result<(), ModelError> {
    match fmt {
        MuseGlimmerWeightFormat::Bf16 => need(w, format!("{prefix}.weight"), &[rows, cols], BF16),
        MuseGlimmerWeightFormat::ModelOptNvfp4 => need_nvfp4(w, prefix, rows, cols, need_input_scale),
    }
}

/// Validates every text-backbone tensor implied by `cfg` against `weights`.
pub fn validate_weights(weights: &Weights, cfg: &MuseGlimmerConfig) -> Result<(), ModelError> {
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let q_dim = cfg.q_dim();
    let kv_dim = cfg.kv_dim();
    let fmt = cfg.weight_format;

    need_text_linear(weights, "model.language_model.embed_tokens", cfg.vocab_size, h, fmt, false)?;
    need_text_linear(weights, "lm_head", cfg.vocab_size, h, fmt, false)?;
    need(weights, "model.language_model.norm.weight", &[h], BF16)?;

    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.language_model.layers.{i}");
        need(weights, format!("{p}.input_layernorm.weight"), &[h], BF16)?;
        need(weights, format!("{p}.post_attention_layernorm.weight"), &[h], BF16)?;
        need(weights, format!("{p}.pre_feedforward_layernorm.weight"), &[h], BF16)?;
        need(weights, format!("{p}.post_feedforward_layernorm.weight"), &[h], BF16)?;

        need_text_linear(weights, &format!("{p}.self_attn.q_proj"), q_dim, h, fmt, false)?;
        need_text_linear(weights, &format!("{p}.self_attn.k_proj"), kv_dim, h, fmt, false)?;
        need_text_linear(weights, &format!("{p}.self_attn.v_proj"), kv_dim, h, fmt, false)?;
        need_text_linear(weights, &format!("{p}.self_attn.gate_proj"), q_dim, h, fmt, false)?;
        need_text_linear(weights, &format!("{p}.self_attn.o_proj"), h, q_dim, fmt, false)?;

        need_text_linear(weights, &format!("{p}.mlp.gate_proj"), inter, h, fmt, true)?;
        need_text_linear(weights, &format!("{p}.mlp.up_proj"), inter, h, fmt, true)?;
        need_text_linear(weights, &format!("{p}.mlp.down_proj"), h, inter, fmt, true)?;
    }
    Ok(())
}

/// Validates every vision-encoder, adapter, and projection tensor implied by `cfg.vision`.
pub fn validate_vision_weights(weights: &Weights, cfg: &MuseGlimmerConfig) -> Result<(), ModelError> {
    let Some(ref v) = cfg.vision else {
        return Ok(());
    };
    let vh = v.hidden_size;
    let vi = v.intermediate_size;
    let fmt = cfg.weight_format;

    need(weights, "model.vision_tower.patch_embedder.patch_embedding.weight", &[vh, v.patch_input_dim()], BF16)?;
    need(
        weights,
        "model.vision_tower.patch_embedder.position_embedding_table.weight",
        &[v.max_position_embeddings, vh],
        BF16,
    )?;
    for ln in ["ln_pre", "ln_post"] {
        need(weights, format!("model.vision_tower.{ln}.weight"), &[vh], BF16)?;
        need(weights, format!("model.vision_tower.{ln}.bias"), &[vh], BF16)?;
    }

    for i in 0..v.num_hidden_layers {
        let p = format!("model.vision_tower.layers.{i}");
        for ln in ["norm1", "norm2"] {
            need(weights, format!("{p}.{ln}.weight"), &[vh], BF16)?;
            need(weights, format!("{p}.{ln}.bias"), &[vh], BF16)?;
        }
        for attn in ["q_proj", "k_proj", "v_proj", "proj"] {
            let prefix = format!("{p}.attn.{attn}");
            need(weights, format!("{prefix}.bias"), &[vh], BF16)?;
            match fmt {
                MuseGlimmerWeightFormat::Bf16 => need(weights, format!("{prefix}.weight"), &[vh, vh], BF16)?,
                MuseGlimmerWeightFormat::ModelOptNvfp4 => need_mxfp8(weights, &prefix, vh, vh)?,
            }
        }
        need(weights, format!("{p}.mlp.fc1.bias"), &[vi], BF16)?;
        need(weights, format!("{p}.mlp.fc2.bias"), &[vh], BF16)?;
        match fmt {
            MuseGlimmerWeightFormat::Bf16 => {
                need(weights, format!("{p}.mlp.fc1.weight"), &[vi, vh], BF16)?;
                need(weights, format!("{p}.mlp.fc2.weight"), &[vh, vi], BF16)?;
            }
            MuseGlimmerWeightFormat::ModelOptNvfp4 => {
                need_nvfp4(weights, &format!("{p}.mlp.fc1"), vi, vh, false)?;
                need_mxfp8(weights, &format!("{p}.mlp.fc2"), vh, vi)?;
            }
        }
    }

    need(weights, "model.vision_adapter.fc1.weight", &[v.projector_hidden_size, v.out_hidden_size], BF16)?;
    need(weights, "model.vision_adapter.fc2.weight", &[v.projector_hidden_size, v.projector_hidden_size], BF16)?;
    need(weights, "model.vision_projection.weight", &[cfg.hidden_size, v.projector_hidden_size], BF16)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::{model_kind, ModelKind};
    use crate::testutil::{safetensors_bytes, TempDir};
    use serde_json::{json, Value};

    fn tiny_bf16_json() -> Value {
        json!({
            "model_type": "muse_glimmer",
            "image_token_id": 200092,
            "video_token_id": 200091,
            "out_hidden_size": 128,
            "projector_hidden_size": 64,
            "projector_hidden_act": "gelu",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 4,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "hidden_activation": "silu",
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 3.87,
                "output_multiplier": 0.25,
                "final_logit_softcapping": 20.0,
                "attention_bias": false,
                "attention_dropout": 0.0,
                "tie_word_embeddings": false,
                "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
                "sliding_window": 16,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
                "bos_token_id": 0,
                "eos_token_id": [1, 2],
                "pad_token_id": 3
            },
            "vision_config": {
                "model_type": "muse_glimmer_vision",
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "patch_size": 2,
                "patch_temporal": 2,
                "merge_size": 2,
                "pos_emb_height": 4,
                "pos_emb_width": 4,
                "max_position_embeddings": 16,
                "layer_norm_eps": 1e-5,
                "hidden_act": "gelu",
                "use_ij_pos_encoding": true,
                "video_compression_ratio": 4,
                "rope_parameters": { "rope_theta": 10000.0, "rope_type": "default" },
                "layer_types": ["window_attention", "full_attention"]
            }
        })
    }

    fn tiny_nvfp4_json() -> Value {
        let mut root = tiny_bf16_json();
        let mut q = serde_json::Map::new();
        q.insert("model.language_model.embed_tokens".into(), json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}));
        q.insert("lm_head".into(), json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}));
        for i in 0..4 {
            let p = format!("model.language_model.layers.{i}");
            for a in ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"] {
                q.insert(format!("{p}.self_attn.{a}"), json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}));
            }
            for m in ["gate_proj", "up_proj", "down_proj"] {
                q.insert(format!("{p}.mlp.{m}"), json!({"quant_algo": "NVFP4", "group_size": 16}));
            }
        }
        for i in 0..2 {
            let p = format!("model.vision_tower.layers.{i}");
            for a in ["q_proj", "k_proj", "v_proj", "proj"] {
                q.insert(format!("{p}.attn.{a}"), json!({"quant_algo": "MXFP8", "group_size": 32}));
            }
            q.insert(format!("{p}.mlp.fc1"), json!({"quant_algo": "W4A16_NVFP4", "group_size": 16}));
            q.insert(format!("{p}.mlp.fc2"), json!({"quant_algo": "MXFP8", "group_size": 32}));
        }
        root["quantization_config"] = json!({
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": null,
            "quantized_layers": q
        });
        root
    }

    fn write_cfg(val: &Value) -> TempDir {
        let dir = TempDir::new();
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec_pretty(val).unwrap()).unwrap();
        dir
    }

    fn write_safetensors_file(path: &Path, tensors: &[(String, &str, Vec<usize>, Vec<u8>)]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dt, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                name.clone(),
                json!({
                    "dtype": dt,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_str = serde_json::to_string(&header).unwrap();
        std::fs::write(path, safetensors_bytes(&header_str, &data)).unwrap();
    }

    #[test]
    fn loads_bf16_and_nvfp4_configs() {
        let d_bf16 = write_cfg(&tiny_bf16_json());
        assert_eq!(model_kind(d_bf16.path()).unwrap(), ModelKind::MuseGlimmer);
        let cfg = load_config(d_bf16.path()).unwrap();
        assert_eq!(cfg.weight_format, MuseGlimmerWeightFormat::Bf16);
        assert_eq!((cfg.vocab_size, cfg.hidden_size, cfg.intermediate_size, cfg.num_hidden_layers), (64, 32, 64, 4));
        assert_eq!(cfg.eos_token_ids, vec![1, 2]);
        assert!(cfg.is_sliding(0) && !cfg.is_nope(0));
        assert!(!cfg.is_sliding(3) && cfg.is_nope(3));
        assert!(cfg.vision.is_some());

        let d_nvfp4 = write_cfg(&tiny_nvfp4_json());
        let cfg4 = load_config(d_nvfp4.path()).unwrap();
        assert_eq!(cfg4.weight_format, MuseGlimmerWeightFormat::ModelOptNvfp4);
    }

    #[test]
    fn rejects_unsupported_config_options() {
        let mut bad = tiny_bf16_json();
        bad["text_config"]["tie_word_embeddings"] = json!(true);
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Unsupported(_))));

        let mut bad = tiny_bf16_json();
        bad["text_config"]["attention_bias"] = json!(true);
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Unsupported(_))));

        let mut bad = tiny_bf16_json();
        bad["text_config"]["hidden_activation"] = json!("gelu");
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Unsupported(_))));

        let mut bad = tiny_bf16_json();
        bad["text_config"]["rope_parameters"]["rope_type"] = json!("yarn");
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Unsupported(_))));

        let mut bad = tiny_bf16_json();
        bad["text_config"]["layer_types"][0] = json!("linear_attention");
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Unsupported(_))));

        let mut bad = tiny_nvfp4_json();
        bad["quantization_config"]["kv_cache_quant_algo"] = json!("NVFP4");
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Unsupported(_))));

        let mut bad = tiny_nvfp4_json();
        bad["quantization_config"]["quantized_layers"]["lm_head"]["group_size"] = json!(32);
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Unsupported(_))));

        let mut bad = tiny_bf16_json();
        bad["text_config"]["post_norm_eps"] = json!(0.0);
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Format(_))));

        let mut bad = tiny_bf16_json();
        bad["text_config"]["layer_rope_theta"][0] = json!(-1.0);
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Format(_))));

        let mut bad = tiny_bf16_json();
        bad["out_hidden_size"] = json!(999);
        assert!(matches!(load_config(write_cfg(&bad).path()), Err(ModelError::Format(_))));
    }

    #[test]
    fn validates_tiny_nvfp4_and_vision_weights() {
        let dir = write_cfg(&tiny_nvfp4_json());
        let cfg = load_config(dir.path()).unwrap();
        let v = cfg.vision.as_ref().unwrap();

        type TensorSpec = (String, &'static str, Vec<usize>, Vec<u8>);
        fn push_zeros(out: &mut Vec<TensorSpec>, name: String, dt: &'static str, shape: Vec<usize>, elem_bytes: usize) {
            let n: usize = shape.iter().product::<usize>().max(1);
            out.push((name, dt, shape, vec![0u8; n * elem_bytes]));
        }
        fn push_nvfp4(
            out: &mut Vec<TensorSpec>,
            prefix: String,
            rows: usize,
            cols: usize,
            scalar_0d: bool,
            input_scale: bool,
        ) {
            push_zeros(out, format!("{prefix}.weight"), "U8", vec![rows, cols / 2], 1);
            push_zeros(out, format!("{prefix}.weight_scale"), "F8_E4M3", vec![rows, cols / 16], 1);
            let s_shape = if scalar_0d { vec![] } else { vec![1] };
            push_zeros(out, format!("{prefix}.weight_scale_2"), "F32", s_shape.clone(), 4);
            if input_scale {
                push_zeros(out, format!("{prefix}.input_scale"), "F32", s_shape, 4);
            }
        }

        let mut tensors: Vec<TensorSpec> = Vec::new();
        push_nvfp4(
            &mut tensors,
            "model.language_model.embed_tokens".into(),
            cfg.vocab_size,
            cfg.hidden_size,
            false,
            false,
        );
        push_nvfp4(&mut tensors, "lm_head".into(), cfg.vocab_size, cfg.hidden_size, false, false);
        push_zeros(&mut tensors, "model.language_model.norm.weight".into(), "BF16", vec![cfg.hidden_size], 2);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.language_model.layers.{i}");
            for ln in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                push_zeros(&mut tensors, format!("{p}.{ln}.weight"), "BF16", vec![cfg.hidden_size], 2);
            }
            push_nvfp4(&mut tensors, format!("{p}.self_attn.q_proj"), cfg.q_dim(), cfg.hidden_size, false, false);
            push_nvfp4(&mut tensors, format!("{p}.self_attn.k_proj"), cfg.kv_dim(), cfg.hidden_size, false, false);
            push_nvfp4(&mut tensors, format!("{p}.self_attn.v_proj"), cfg.kv_dim(), cfg.hidden_size, false, false);
            push_nvfp4(&mut tensors, format!("{p}.self_attn.gate_proj"), cfg.q_dim(), cfg.hidden_size, false, false);
            push_nvfp4(&mut tensors, format!("{p}.self_attn.o_proj"), cfg.hidden_size, cfg.q_dim(), false, false);
            push_nvfp4(&mut tensors, format!("{p}.mlp.gate_proj"), cfg.intermediate_size, cfg.hidden_size, true, true);
            push_nvfp4(&mut tensors, format!("{p}.mlp.up_proj"), cfg.intermediate_size, cfg.hidden_size, true, true);
            push_nvfp4(&mut tensors, format!("{p}.mlp.down_proj"), cfg.hidden_size, cfg.intermediate_size, true, true);
        }

        // Vision tensors
        push_zeros(
            &mut tensors,
            "model.vision_tower.patch_embedder.patch_embedding.weight".into(),
            "BF16",
            vec![v.hidden_size, v.patch_input_dim()],
            2,
        );
        push_zeros(
            &mut tensors,
            "model.vision_tower.patch_embedder.position_embedding_table.weight".into(),
            "BF16",
            vec![v.max_position_embeddings, v.hidden_size],
            2,
        );
        for ln in ["ln_pre", "ln_post"] {
            push_zeros(&mut tensors, format!("model.vision_tower.{ln}.weight"), "BF16", vec![v.hidden_size], 2);
            push_zeros(&mut tensors, format!("model.vision_tower.{ln}.bias"), "BF16", vec![v.hidden_size], 2);
        }
        for i in 0..v.num_hidden_layers {
            let p = format!("model.vision_tower.layers.{i}");
            for ln in ["norm1", "norm2"] {
                push_zeros(&mut tensors, format!("{p}.{ln}.weight"), "BF16", vec![v.hidden_size], 2);
                push_zeros(&mut tensors, format!("{p}.{ln}.bias"), "BF16", vec![v.hidden_size], 2);
            }
            for attn in ["q_proj", "k_proj", "v_proj", "proj"] {
                push_zeros(&mut tensors, format!("{p}.attn.{attn}.bias"), "BF16", vec![v.hidden_size], 2);
                push_zeros(
                    &mut tensors,
                    format!("{p}.attn.{attn}.weight"),
                    "F8_E4M3",
                    vec![v.hidden_size, v.hidden_size],
                    1,
                );
                push_zeros(
                    &mut tensors,
                    format!("{p}.attn.{attn}.weight_scale_inv"),
                    "U8",
                    vec![v.hidden_size, v.hidden_size / 32],
                    1,
                );
            }
            push_zeros(&mut tensors, format!("{p}.mlp.fc1.bias"), "BF16", vec![v.intermediate_size], 2);
            push_nvfp4(&mut tensors, format!("{p}.mlp.fc1"), v.intermediate_size, v.hidden_size, false, false);
            push_zeros(&mut tensors, format!("{p}.mlp.fc2.bias"), "BF16", vec![v.hidden_size], 2);
            push_zeros(
                &mut tensors,
                format!("{p}.mlp.fc2.weight"),
                "F8_E4M3",
                vec![v.hidden_size, v.intermediate_size],
                1,
            );
            push_zeros(
                &mut tensors,
                format!("{p}.mlp.fc2.weight_scale_inv"),
                "U8",
                vec![v.hidden_size, v.intermediate_size / 32],
                1,
            );
        }
        push_zeros(
            &mut tensors,
            "model.vision_adapter.fc1.weight".into(),
            "BF16",
            vec![v.projector_hidden_size, v.out_hidden_size],
            2,
        );
        push_zeros(
            &mut tensors,
            "model.vision_adapter.fc2.weight".into(),
            "BF16",
            vec![v.projector_hidden_size, v.projector_hidden_size],
            2,
        );
        push_zeros(
            &mut tensors,
            "model.vision_projection.weight".into(),
            "BF16",
            vec![cfg.hidden_size, v.projector_hidden_size],
            2,
        );

        write_safetensors_file(&dir.path().join("model.safetensors"), &tensors);
        let weights = Weights::open_dir(dir.path()).unwrap();
        validate_weights(&weights, &cfg).unwrap();
        validate_vision_weights(&weights, &cfg).unwrap();

        // Dropping a required MLP input_scale must fail validation.
        let mut missing_scale = tensors;
        missing_scale.retain(|(n, ..)| n != "model.language_model.layers.0.mlp.gate_proj.input_scale");
        write_safetensors_file(&dir.path().join("model.safetensors"), &missing_scale);
        let weights_bad = Weights::open_dir(dir.path()).unwrap();
        assert!(validate_weights(&weights_bad, &cfg).is_err());
    }
}

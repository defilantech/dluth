//! DFlash-2 parallel block-diffusion drafter for Muse-Glimmer-1.5.
//!
//! Loads and strictly validates a `DFlash2DraftModel` checkpoint (both ModelOpt `W4A16_NVFP4`
//! as shipped in `Muse-Glimmer-1.5-30B-NVFP4-assistant` and plain BF16 for tiny fixtures),
//! and provides the plain `f32` CPU oracle (`CpuMuseGlimmerDFlash`) that the CUDA drafter is
//! verified against.
//!
//! Key Muse-Glimmer-1.5 conventions:
//! - Linear projections (`fc`, `q/k/v/o_proj`, `gate/up/down_proj`) may be `W4A16_NVFP4`
//!   (block-16 E2M1 + E4M3 scales + F32 `weight_scale_2`) or BF16.
//! - Norms, dynamic convolutions, and `candidate_selector` codebooks stay BF16.
//! - Shares the target model's raw (un-normed) `embed_tokens` and raw `lm_head` (applying
//!   the drafter's own `output_multiplier` / `final_logit_softcapping`, defaulting to 1.0 / none).
//! - Supports `is_causal: false` (non-causal within the draft block, causal to committed
//!   sliding-window context) as well as `is_causal: true`.

use crate::error::ModelError;
use crate::muse_glimmer::config::{MuseGlimmerConfig, MuseGlimmerWeightFormat};
use crate::weights::Weights;
use dluth_core::{bf16_to_f32, DType};
use dluth_kernels::{blockfloat, cpu, dflash2 as k};
use serde_json::Value;
use std::path::Path;

/// Maximum `block_size - 1` draft proposals supported per sweep.
pub const MUSE_GLIMMER_MAX_DRAFT: usize = 15;

/// Extra KV ring slots kept beyond `sliding_window` so multi-turn prefix truncation can rewind
/// past rejected or divergent assistant turns without discarding the full prompt cache.
pub const MUSE_GLIMMER_DFLASH_RING_SLACK: usize = 1024;

/// Linear weight storage format for a Muse-Glimmer DFlash-2 drafter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuseGlimmerDFlashWeightFormat {
    Bf16,
    W4A16Nvfp4,
}

/// Validated configuration of a `DFlash2DraftModel` paired with Muse-Glimmer-1.5.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerDFlashConfig {
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_hidden_layers: usize,
    pub intermediate_size: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub is_causal: bool,
    pub block_size: usize,
    /// 0-based target decoder layer indices whose outputs (`hidden_states[id + 1]`) are tapped.
    pub target_layer_ids: Vec<usize>,
    pub mask_token_id: u32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub output_multiplier: f32,
    pub final_logit_softcapping: Option<f32>,
    pub weight_format: MuseGlimmerDFlashWeightFormat,
}

impl MuseGlimmerDFlashConfig {
    pub fn num_conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    pub fn max_proposals(&self) -> usize {
        self.block_size - 1
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }
}

/// Loads and strictly validates a Muse-Glimmer `DFlash2DraftModel` `config.json`.
pub fn load_dflash2_config(dir: &Path, target: &MuseGlimmerConfig) -> Result<MuseGlimmerDFlashConfig, ModelError> {
    let path = dir.join("config.json");
    let raw = std::fs::read_to_string(&path).map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
    let v: Value = serde_json::from_str(&raw).map_err(|e| ModelError::Format(format!("{}: {e}", path.display())))?;

    let archs = v
        .get("architectures")
        .and_then(Value::as_array)
        .ok_or_else(|| ModelError::Unsupported("dflash2 config has no architectures list".into()))?;
    if !archs.iter().any(|a| a.as_str() == Some("DFlash2DraftModel")) {
        return Err(ModelError::Unsupported(format!("expected DFlash2DraftModel architecture, got {archs:?}")));
    }

    let usize_field = |obj: &Value, key: &str| -> Result<usize, ModelError> {
        obj.get(key)
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .ok_or_else(|| ModelError::Format(format!("dflash2 config missing integer `{key}`")))
    };
    let f32_field = |obj: &Value, key: &str| -> Result<f32, ModelError> {
        obj.get(key)
            .and_then(Value::as_f64)
            .map(|n| n as f32)
            .filter(|x| x.is_finite())
            .ok_or_else(|| ModelError::Format(format!("dflash2 config missing finite number `{key}`")))
    };
    let check_bool = |obj: &Value, key: &str, want: bool| -> Result<(), ModelError> {
        if let Some(got) = obj.get(key).and_then(Value::as_bool) {
            if got != want {
                return Err(ModelError::Unsupported(format!("dflash2 `{key}` is {got}, only {want} is supported")));
            }
        }
        Ok(())
    };

    check_bool(&v, "tie_word_embeddings", false)?;
    check_bool(&v, "use_gemma_norm", false)?;
    check_bool(&v, "attention_bias", false)?;
    check_bool(&v, "has_embed_tokens", false)?;
    check_bool(&v, "attention_sink_bias", false)?;
    check_bool(&v, "rope_is_neox_style", true)?;
    check_bool(&v, "is_neox_style", true)?;

    if let Some(act) = v.get("hidden_act").and_then(Value::as_str) {
        if act != "silu" {
            return Err(ModelError::Unsupported(format!("dflash2 hidden_act `{act}` is not supported (need silu)")));
        }
    }
    if let Some(prf) = v.get("partial_rotary_factor").and_then(Value::as_f64) {
        if (prf - 1.0).abs() > 1e-6 {
            return Err(ModelError::Unsupported(format!(
                "dflash2 partial_rotary_factor {prf} is not supported (need 1.0)"
            )));
        }
    }

    let mut rope_theta = v.get("rope_theta").and_then(Value::as_f64).map(|x| x as f32);
    for rope_key in ["rope_scaling", "rope_parameters"] {
        if let Some(rs) = v.get(rope_key).and_then(Value::as_object) {
            if let Some(rt) = rs.get("rope_type").and_then(Value::as_str) {
                if rt != "default" {
                    return Err(ModelError::Unsupported(format!("dflash2 {rope_key}.rope_type `{rt}` is unsupported")));
                }
            }
            if rs.get("use_fope").and_then(Value::as_bool) == Some(true) {
                return Err(ModelError::Unsupported(format!("dflash2 {rope_key}.use_fope is unsupported")));
            }
            if let Some(prf) = rs.get("partial_rotary_factor").and_then(Value::as_f64) {
                if (prf - 1.0).abs() > 1e-6 {
                    return Err(ModelError::Unsupported(format!(
                        "dflash2 {rope_key}.partial_rotary_factor {prf} is unsupported"
                    )));
                }
            }
            if let Some(t) = rs.get("rope_theta").and_then(Value::as_f64) {
                rope_theta = Some(t as f32);
            }
        }
    }
    let rope_theta = rope_theta
        .filter(|x| x.is_finite() && *x > 0.0)
        .ok_or_else(|| ModelError::Format("dflash2 config missing positive `rope_theta`".into()))?;

    let hidden_size = usize_field(&v, "hidden_size")?;
    let vocab_size = usize_field(&v, "vocab_size")?;
    if let Some(dv) = v.get("draft_vocab_size").and_then(Value::as_u64) {
        if dv as usize != vocab_size {
            return Err(ModelError::Unsupported(format!(
                "dflash2 draft_vocab_size {dv} differs from vocab_size {vocab_size}"
            )));
        }
    }
    if hidden_size != target.hidden_size || vocab_size != target.vocab_size {
        return Err(ModelError::Unsupported(format!(
            "dflash2 shape (hidden={hidden_size}, vocab={vocab_size}) does not match target (hidden={}, vocab={})",
            target.hidden_size, target.vocab_size
        )));
    }
    if let Some(nt) = v.get("num_target_layers").and_then(Value::as_u64) {
        if nt as usize != target.num_hidden_layers {
            return Err(ModelError::Unsupported(format!(
                "dflash2 num_target_layers {nt} does not match target's {} layers",
                target.num_hidden_layers
            )));
        }
    }

    let num_hidden_layers = usize_field(&v, "num_hidden_layers")?;
    let intermediate_size = usize_field(&v, "intermediate_size")?;
    let num_attention_heads = usize_field(&v, "num_attention_heads")?;
    let num_key_value_heads = usize_field(&v, "num_key_value_heads")?;
    let head_dim = usize_field(&v, "head_dim")?;
    let rms_norm_eps = f32_field(&v, "rms_norm_eps")?;
    if num_hidden_layers == 0
        || intermediate_size == 0
        || num_attention_heads == 0
        || num_key_value_heads == 0
        || !num_attention_heads.is_multiple_of(num_key_value_heads)
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || rms_norm_eps < 0.0
    {
        return Err(ModelError::Format("dflash2 config has invalid layer or attention dimensions".into()));
    }

    if let Some(types) = v.get("layer_types").and_then(Value::as_array) {
        if types.len() != num_hidden_layers {
            return Err(ModelError::Format(format!(
                "dflash2 layer_types has {} entries for {num_hidden_layers} layers",
                types.len()
            )));
        }
        for (i, lt) in types.iter().enumerate() {
            if lt.as_str() != Some("sliding_attention") {
                return Err(ModelError::Unsupported(format!(
                    "dflash2 layer {i} type {lt:?} is unsupported (need sliding_attention)"
                )));
            }
        }
    }
    check_bool(&v, "use_sliding_window", true)?;
    let sliding_window = usize_field(&v, "sliding_window")?;
    if sliding_window == 0 {
        return Err(ModelError::Format("dflash2 sliding_window must be positive".into()));
    }

    let dc =
        v.get("dflash_config").ok_or_else(|| ModelError::Format("dflash2 config missing `dflash_config`".into()))?;
    if let Some(mode) = dc.get("attention_mode").and_then(Value::as_str) {
        if mode != "gqa" {
            return Err(ModelError::Unsupported(format!("dflash2 attention_mode `{mode}` is unsupported (need gqa)")));
        }
    }
    check_bool(dc, "attention_sink_bias", false)?;
    for null_field in ["projector_type", "attention_value_scale"] {
        if let Some(val) = dc.get(null_field) {
            if !val.is_null() {
                return Err(ModelError::Unsupported(format!("dflash2 dflash_config.{null_field} is unsupported")));
            }
        }
    }
    if let Some(scale) = dc.get("input_embedding_scale").and_then(Value::as_f64) {
        if (scale - 1.0).abs() > 1e-6 {
            return Err(ModelError::Unsupported(format!(
                "dflash2 input_embedding_scale {scale} is unsupported (need 1.0)"
            )));
        }
    }

    let output_multiplier = match dc.get("output_multiplier") {
        None | Some(Value::Null) => 1.0,
        Some(val) => val
            .as_f64()
            .map(|x| x as f32)
            .filter(|x| x.is_finite() && *x > 0.0)
            .ok_or_else(|| ModelError::Format("dflash2 output_multiplier must be positive finite".into()))?,
    };
    let final_logit_softcapping = match dc.get("final_logit_softcapping") {
        None | Some(Value::Null) => None,
        Some(val) => Some(
            val.as_f64()
                .map(|x| x as f32)
                .filter(|x| x.is_finite() && *x > 0.0)
                .ok_or_else(|| ModelError::Format("dflash2 final_logit_softcapping must be positive finite".into()))?,
        ),
    };

    // Explicit `is_causal` on top-level or `dflash_config.causal` overrides the sliding-window default.
    let is_causal = v
        .get("is_causal")
        .and_then(Value::as_bool)
        .or_else(|| dc.get("causal").and_then(Value::as_bool))
        .unwrap_or(true);

    let block_size = usize_field(dc, "block_size")?;
    if block_size < 2 || block_size - 1 > MUSE_GLIMMER_MAX_DRAFT {
        return Err(ModelError::Unsupported(format!(
            "dflash2 block_size {block_size} is outside supported range 2..={}",
            MUSE_GLIMMER_MAX_DRAFT + 1
        )));
    }
    if let Some(top_bs) = v.get("block_size").and_then(Value::as_u64) {
        if top_bs as usize != block_size {
            return Err(ModelError::Format(format!(
                "dflash2 top-level block_size {top_bs} disagrees with dflash_config.block_size {block_size}"
            )));
        }
    }

    let raw_taps = dc
        .get("target_layer_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| ModelError::Format("dflash2 dflash_config missing `target_layer_ids`".into()))?;
    if raw_taps.is_empty() {
        return Err(ModelError::Format("dflash2 target_layer_ids is empty".into()));
    }
    let mut target_layer_ids = Vec::with_capacity(raw_taps.len());
    for entry in raw_taps {
        let id = entry
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| ModelError::Format("dflash2 target_layer_ids must be non-negative integers".into()))?;
        if id >= target.num_hidden_layers {
            return Err(ModelError::Unsupported(format!(
                "dflash2 target_layer_id {id} is outside target's {} layers",
                target.num_hidden_layers
            )));
        }
        target_layer_ids.push(id);
    }

    let mask_token_id_u = usize_field(dc, "mask_token_id")?;
    if mask_token_id_u >= vocab_size {
        return Err(ModelError::Format(format!(
            "dflash2 mask_token_id {mask_token_id_u} is outside vocab_size {vocab_size}"
        )));
    }
    let conv_kernel_size = usize_field(dc, "conv_kernel_size")?;
    let conv_group_size = usize_field(dc, "conv_group_size")?;
    if conv_kernel_size == 0 || conv_kernel_size > block_size {
        return Err(ModelError::Format(format!(
            "dflash2 conv_kernel_size {conv_kernel_size} outside 1..={block_size}"
        )));
    }
    if conv_group_size == 0 || !hidden_size.is_multiple_of(conv_group_size) {
        return Err(ModelError::Format(format!(
            "dflash2 conv_group_size {conv_group_size} does not divide hidden_size {hidden_size}"
        )));
    }
    let selector_rank = usize_field(dc, "selector_rank")?;
    let selector_top_k = usize_field(dc, "selector_top_k")?;
    if selector_rank == 0 || selector_top_k == 0 || selector_top_k > vocab_size {
        return Err(ModelError::Format(format!(
            "dflash2 selector_rank={selector_rank}, selector_top_k={selector_top_k} invalid for vocab {vocab_size}"
        )));
    }

    let weight_format = match v.get("quantization_config") {
        None | Some(Value::Null) => MuseGlimmerDFlashWeightFormat::Bf16,
        Some(qc) => {
            let method = qc.get("quant_method").and_then(Value::as_str).unwrap_or("");
            let algo = qc.get("quant_algo").and_then(Value::as_str).unwrap_or("");
            let gs = qc.get("group_size").and_then(Value::as_u64).unwrap_or(0);
            if method != "modelopt" || algo != "W4A16_NVFP4" || gs != 16 {
                return Err(ModelError::Unsupported(format!(
                    "dflash2 quantization_config (method={method:?}, algo={algo:?}, group_size={gs}) is unsupported"
                )));
            }
            if let Some(kvq) = qc.get("kv_cache_quant_algo") {
                if !kvq.is_null() {
                    return Err(ModelError::Unsupported(format!("dflash2 kv_cache_quant_algo {kvq} is unsupported")));
                }
            }
            MuseGlimmerDFlashWeightFormat::W4A16Nvfp4
        }
    };

    Ok(MuseGlimmerDFlashConfig {
        hidden_size,
        vocab_size,
        num_hidden_layers,
        intermediate_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        sliding_window,
        rope_theta,
        rms_norm_eps,
        is_causal,
        block_size,
        target_layer_ids,
        mask_token_id: mask_token_id_u as u32,
        conv_kernel_size,
        conv_group_size,
        selector_rank,
        selector_top_k,
        output_multiplier,
        final_logit_softcapping,
        weight_format,
    })
}

/// Validates every required tensor in a Muse-Glimmer DFlash-2 checkpoint by name, dtype, and shape.
pub fn validate_dflash2_weights(weights: &Weights, cfg: &MuseGlimmerDFlashConfig) -> Result<(), ModelError> {
    let expect_bf16 = |name: &str, shape: &[usize]| -> Result<(), ModelError> {
        let info = weights.info(name)?;
        if info.dtype != DType::BF16 {
            return Err(ModelError::Unsupported(format!("dflash2 tensor `{name}` is {:?}, expected BF16", info.dtype)));
        }
        if info.shape != shape {
            return Err(ModelError::Format(format!(
                "dflash2 tensor `{name}` has shape {:?}, expected {shape:?}",
                info.shape
            )));
        }
        Ok(())
    };

    let expect_linear = |prefix: &str, rows: usize, cols: usize| -> Result<(), ModelError> {
        match cfg.weight_format {
            MuseGlimmerDFlashWeightFormat::Bf16 => expect_bf16(&format!("{prefix}.weight"), &[rows, cols]),
            MuseGlimmerDFlashWeightFormat::W4A16Nvfp4 => {
                if !cols.is_multiple_of(16) {
                    return Err(ModelError::Format(format!(
                        "NVFP4 dflash2 linear `{prefix}` cols {cols} must be a multiple of 16"
                    )));
                }
                let w_name = format!("{prefix}.weight");
                let w_info = weights.info(&w_name)?;
                if w_info.dtype != DType::U8 || w_info.shape != [rows, cols / 2] {
                    return Err(ModelError::Format(format!(
                        "dflash2 tensor `{w_name}` is {:?} {:?}, expected U8 [{rows}, {}]",
                        w_info.dtype,
                        w_info.shape,
                        cols / 2
                    )));
                }
                let s_name = format!("{prefix}.weight_scale");
                let s_info = weights.info(&s_name)?;
                if s_info.dtype != DType::F8E4M3 || s_info.shape != [rows, cols / 16] {
                    return Err(ModelError::Format(format!(
                        "dflash2 tensor `{s_name}` is {:?} {:?}, expected F8E4M3 [{rows}, {}]",
                        s_info.dtype,
                        s_info.shape,
                        cols / 16
                    )));
                }
                let s2_name = format!("{prefix}.weight_scale_2");
                let s2_info = weights.info(&s2_name)?;
                if s2_info.dtype != DType::F32 || !(s2_info.shape.is_empty() || s2_info.shape == [1]) {
                    return Err(ModelError::Format(format!(
                        "dflash2 tensor `{s2_name}` is {:?} {:?}, expected F32 scalar",
                        s2_info.dtype, s2_info.shape
                    )));
                }
                Ok(())
            }
        }
    };

    let h = cfg.hidden_size;
    let q_w = cfg.q_dim();
    let kv_w = cfg.kv_dim();
    let conv_out = 2 * cfg.conv_kernel_size * cfg.num_conv_groups();

    expect_linear("fc", h, cfg.target_layer_ids.len() * h)?;
    expect_bf16("hidden_norm.weight", &[h])?;
    expect_bf16("norm.weight", &[h])?;
    expect_bf16("candidate_selector.hidden_projection.weight", &[cfg.selector_rank, h])?;
    expect_bf16("candidate_selector.predecessor_codebook", &[cfg.vocab_size, cfg.selector_rank])?;
    expect_bf16("candidate_selector.successor_codebook", &[cfg.vocab_size, cfg.selector_rank])?;

    for i in 0..cfg.num_hidden_layers {
        let p = format!("layers.{i}");
        expect_bf16(&format!("{p}.input_layernorm.weight"), &[h])?;
        expect_bf16(&format!("{p}.post_attention_layernorm.weight"), &[h])?;
        expect_linear(&format!("{p}.self_attn.q_proj"), q_w, h)?;
        expect_linear(&format!("{p}.self_attn.k_proj"), kv_w, h)?;
        expect_linear(&format!("{p}.self_attn.v_proj"), kv_w, h)?;
        expect_linear(&format!("{p}.self_attn.o_proj"), h, q_w)?;
        expect_bf16(&format!("{p}.self_attn.q_norm.weight"), &[cfg.head_dim])?;
        expect_bf16(&format!("{p}.self_attn.k_norm.weight"), &[cfg.head_dim])?;
        expect_bf16(&format!("{p}.attention_conv.base_kernel"), &[2, cfg.conv_kernel_size, h])?;
        expect_bf16(&format!("{p}.attention_conv.kernel_projection.weight"), &[conv_out, h])?;
        expect_linear(&format!("{p}.mlp.gate_proj"), cfg.intermediate_size, h)?;
        expect_linear(&format!("{p}.mlp.up_proj"), cfg.intermediate_size, h)?;
        expect_linear(&format!("{p}.mlp.down_proj"), h, cfg.intermediate_size)?;
        expect_bf16(&format!("{p}.mlp_conv.base_kernel"), &[2, cfg.conv_kernel_size, h])?;
        expect_bf16(&format!("{p}.mlp_conv.kernel_projection.weight"), &[conv_out, h])?;
    }
    Ok(())
}

fn bf16_to_vec(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect()
}

fn read_f32_scalar(w: &Weights, name: &str) -> Result<f32, ModelError> {
    let bytes = w.bytes(name)?;
    if bytes.len() != 4 {
        return Err(ModelError::Format(format!("{name}: expected 4 bytes, got {}", bytes.len())));
    }
    Ok(f32::from_le_bytes(bytes.try_into().unwrap()))
}

#[derive(Clone, Copy)]
enum DraftLinear<'w> {
    Bf16(&'w [u8]),
    Nvfp4 { codes: &'w [u8], scales: &'w [u8], scale2: f32 },
}

impl<'w> DraftLinear<'w> {
    fn load(w: &'w Weights, prefix: &str, fmt: MuseGlimmerDFlashWeightFormat) -> Result<Self, ModelError> {
        Ok(match fmt {
            MuseGlimmerDFlashWeightFormat::Bf16 => Self::Bf16(w.bytes(&format!("{prefix}.weight"))?),
            MuseGlimmerDFlashWeightFormat::W4A16Nvfp4 => Self::Nvfp4 {
                codes: w.bytes(&format!("{prefix}.weight"))?,
                scales: w.bytes(&format!("{prefix}.weight_scale"))?,
                scale2: read_f32_scalar(w, &format!("{prefix}.weight_scale_2"))?,
            },
        })
    }

    fn load_target(w: &'w Weights, prefix: &str, fmt: MuseGlimmerWeightFormat) -> Result<Self, ModelError> {
        let dfmt = match fmt {
            MuseGlimmerWeightFormat::Bf16 => MuseGlimmerDFlashWeightFormat::Bf16,
            MuseGlimmerWeightFormat::ModelOptNvfp4 => MuseGlimmerDFlashWeightFormat::W4A16Nvfp4,
        };
        Self::load(w, prefix, dfmt)
    }

    fn matvec(&self, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        match *self {
            Self::Bf16(bytes) => cpu::matvec_bf16(bytes, rows, cols, x, out),
            Self::Nvfp4 { codes, scales, scale2 } => {
                blockfloat::matvec_nvfp4(codes, scales, scale2, rows, cols, x, out)
            }
        }
    }

    fn decode_row(&self, row: usize, cols: usize, out: &mut [f32]) {
        match *self {
            Self::Bf16(bytes) => {
                let row_bytes = &bytes[row * cols * 2..(row + 1) * cols * 2];
                for (o, chunk) in out.iter_mut().zip(row_bytes.as_chunks::<2>().0) {
                    *o = bf16_to_f32(u16::from_le_bytes(*chunk));
                }
            }
            Self::Nvfp4 { codes, scales, scale2 } => {
                let row_codes = &codes[row * (cols / 2)..(row + 1) * (cols / 2)];
                let row_scales = &scales[row * (cols / 16)..(row + 1) * (cols / 16)];
                blockfloat::decode_nvfp4_row(
                    blockfloat::Nvfp4Row { codes: row_codes, scales: row_scales, factor: scale2 },
                    out,
                );
            }
        }
    }
}

struct CpuConvWeights<'w> {
    base_pre: Vec<f32>,
    base_post: Vec<f32>,
    kernel_proj: &'w [u8],
}

struct CpuDraftLayer<'w> {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_proj: DraftLinear<'w>,
    k_proj: DraftLinear<'w>,
    v_proj: DraftLinear<'w>,
    o_proj: DraftLinear<'w>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    attn_conv: CpuConvWeights<'w>,
    gate_proj: DraftLinear<'w>,
    up_proj: DraftLinear<'w>,
    down_proj: DraftLinear<'w>,
    mlp_conv: CpuConvWeights<'w>,
}

/// Plain `f32` CPU reference implementation of Muse-Glimmer-1.5's `DFlash2DraftModel`.
///
/// Shares the target model's raw `embed_tokens` and `lm_head` weights without copying them.
pub struct CpuMuseGlimmerDFlash<'w> {
    cfg: MuseGlimmerDFlashConfig,
    target_embed: DraftLinear<'w>,
    target_unembed: DraftLinear<'w>,
    fc: DraftLinear<'w>,
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<CpuDraftLayer<'w>>,
    hidden_proj: &'w [u8],
    pred_codebook: &'w [u8],
    succ_codebook: &'w [u8],
    k_ring: Vec<Vec<f32>>,
    v_ring: Vec<Vec<f32>>,
    ring_cap: usize,
    written: usize,
    /// Lowest position whose KV ring entry has been populated without a subsequent skip.
    valid_from: usize,
}

impl<'w> CpuMuseGlimmerDFlash<'w> {
    pub fn new(
        cfg: MuseGlimmerDFlashConfig,
        draft_weights: &'w Weights,
        target_cfg: &MuseGlimmerConfig,
        target_weights: &'w Weights,
    ) -> Result<Self, ModelError> {
        validate_dflash2_weights(draft_weights, &cfg)?;
        let fmt = cfg.weight_format;
        let target_embed =
            DraftLinear::load_target(target_weights, "model.language_model.embed_tokens", target_cfg.weight_format)?;
        let target_unembed = DraftLinear::load_target(target_weights, "lm_head", target_cfg.weight_format)?;

        let side_len = cfg.conv_kernel_size * cfg.hidden_size;
        let load_conv = |prefix: &str| -> Result<CpuConvWeights<'w>, ModelError> {
            let base = bf16_to_vec(draft_weights.bytes(&format!("{prefix}.base_kernel"))?);
            let base_pre = base[..side_len].to_vec();
            let base_post = base[side_len..2 * side_len].to_vec();
            let kernel_proj = draft_weights.bytes(&format!("{prefix}.kernel_projection.weight"))?;
            Ok(CpuConvWeights { base_pre, base_post, kernel_proj })
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            layers.push(CpuDraftLayer {
                input_norm: bf16_to_vec(draft_weights.bytes(&format!("{p}.input_layernorm.weight"))?),
                post_norm: bf16_to_vec(draft_weights.bytes(&format!("{p}.post_attention_layernorm.weight"))?),
                q_proj: DraftLinear::load(draft_weights, &format!("{p}.self_attn.q_proj"), fmt)?,
                k_proj: DraftLinear::load(draft_weights, &format!("{p}.self_attn.k_proj"), fmt)?,
                v_proj: DraftLinear::load(draft_weights, &format!("{p}.self_attn.v_proj"), fmt)?,
                o_proj: DraftLinear::load(draft_weights, &format!("{p}.self_attn.o_proj"), fmt)?,
                q_norm: bf16_to_vec(draft_weights.bytes(&format!("{p}.self_attn.q_norm.weight"))?),
                k_norm: bf16_to_vec(draft_weights.bytes(&format!("{p}.self_attn.k_norm.weight"))?),
                attn_conv: load_conv(&format!("{p}.attention_conv"))?,
                gate_proj: DraftLinear::load(draft_weights, &format!("{p}.mlp.gate_proj"), fmt)?,
                up_proj: DraftLinear::load(draft_weights, &format!("{p}.mlp.up_proj"), fmt)?,
                down_proj: DraftLinear::load(draft_weights, &format!("{p}.mlp.down_proj"), fmt)?,
                mlp_conv: load_conv(&format!("{p}.mlp_conv"))?,
            });
        }

        let kv_width = cfg.kv_dim();
        let ring_cap = cfg.sliding_window + MUSE_GLIMMER_DFLASH_RING_SLACK;
        let ring_len = ring_cap * kv_width;
        let k_ring = (0..cfg.num_hidden_layers).map(|_| vec![0.0f32; ring_len]).collect();
        let v_ring = (0..cfg.num_hidden_layers).map(|_| vec![0.0f32; ring_len]).collect();

        Ok(Self {
            fc: DraftLinear::load(draft_weights, "fc", fmt)?,
            hidden_norm: bf16_to_vec(draft_weights.bytes("hidden_norm.weight")?),
            norm: bf16_to_vec(draft_weights.bytes("norm.weight")?),
            layers,
            hidden_proj: draft_weights.bytes("candidate_selector.hidden_projection.weight")?,
            pred_codebook: draft_weights.bytes("candidate_selector.predecessor_codebook")?,
            succ_codebook: draft_weights.bytes("candidate_selector.successor_codebook")?,
            cfg,
            target_embed,
            target_unembed,
            k_ring,
            v_ring,
            ring_cap,
            written: 0,
            valid_from: 0,
        })
    }

    pub fn config(&self) -> &MuseGlimmerDFlashConfig {
        &self.cfg
    }

    pub fn written(&self) -> usize {
        self.written
    }

    pub fn can_truncate_to(&self, pos: usize) -> bool {
        pos <= self.written
            && self.valid_from <= pos.saturating_sub(self.cfg.sliding_window)
            && self.written <= pos.saturating_sub(self.cfg.sliding_window) + self.ring_cap
    }

    pub fn truncate(&mut self, pos: usize) -> Result<(), ModelError> {
        if !self.can_truncate_to(pos) {
            return Err(ModelError::Capacity(format!(
                "cannot truncate dflash2 context ring from {} to {pos}",
                self.written
            )));
        }
        self.written = pos;
        Ok(())
    }

    pub fn reset(&mut self) {
        for r in &mut self.k_ring {
            r.fill(0.0);
        }
        for r in &mut self.v_ring {
            r.fill(0.0);
        }
        self.written = 0;
        self.valid_from = 0;
    }

    /// Advances the drafter cursor over `count` early prefill tokens known to fall outside the
    /// sliding window by the time generation begins, without running `fc` or draft KV projections.
    pub fn skip_ingest(&mut self, pos: usize, count: usize) {
        if count == 0 {
            return;
        }
        self.written = pos + count;
        self.valid_from = self.written;
    }

    pub fn ingest_context(&mut self, tapped: &[f32], pos: usize, count: usize) -> Result<(), ModelError> {
        if count == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let in_width = self.cfg.target_layer_ids.len() * h;
        if tapped.len() < count * in_width {
            return Err(ModelError::Format(format!(
                "dflash2 tapped buffer has {} floats, need {} for {count} tokens",
                tapped.len(),
                count * in_width
            )));
        }
        let kv_w = self.cfg.kv_dim();
        let kv_heads = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let ring_cap = self.ring_cap;
        let mut proj = vec![0.0f32; h];
        let mut ctx = vec![0.0f32; h];
        let mut kt = vec![0.0f32; kv_w];
        let mut vt = vec![0.0f32; kv_w];

        let skip = count.saturating_sub(ring_cap);
        for t in skip..count {
            let p = pos + t;
            let slot = p % ring_cap;
            self.fc.matvec(h, in_width, &tapped[t * in_width..(t + 1) * in_width], &mut proj);
            cpu::rmsnorm(&proj, &self.hidden_norm, self.cfg.rms_norm_eps, &mut ctx);
            for (li, layer) in self.layers.iter().enumerate() {
                layer.k_proj.matvec(kv_w, h, &ctx, &mut kt);
                layer.v_proj.matvec(kv_w, h, &ctx, &mut vt);
                for head in 0..kv_heads {
                    let s = &mut kt[head * hd..(head + 1) * hd];
                    let tmp = s.to_vec();
                    cpu::rmsnorm(&tmp, &layer.k_norm, self.cfg.rms_norm_eps, s);
                }
                cpu::rope_inplace(&mut kt, kv_heads, hd, p, self.cfg.rope_theta);
                self.k_ring[li][slot * kv_w..(slot + 1) * kv_w].copy_from_slice(&kt);
                self.v_ring[li][slot * kv_w..(slot + 1) * kv_w].copy_from_slice(&vt);
            }
        }
        if skip > 0 {
            self.valid_from = self.valid_from.max(pos + skip);
        }
        self.written = pos + count;
        Ok(())
    }

    fn conv_prepare(&self, conv: &CpuConvWeights<'_>, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let bs = self.cfg.block_size;
        let h = self.cfg.hidden_size;
        let ksz = self.cfg.conv_kernel_size;
        let gsz = self.cfg.conv_group_size;
        let ng = self.cfg.num_conv_groups();
        let side_elems = ksz * ng;
        let mut pre_delta = vec![0.0f32; bs * side_elems];
        let mut post_delta = vec![0.0f32; bs * side_elems];
        let mut row_proj = vec![0.0f32; 2 * side_elems];
        for t in 0..bs {
            cpu::matvec_bf16(conv.kernel_proj, 2 * side_elems, h, &x[t * h..(t + 1) * h], &mut row_proj);
            pre_delta[t * side_elems..(t + 1) * side_elems].copy_from_slice(&row_proj[..side_elems]);
            post_delta[t * side_elems..(t + 1) * side_elems].copy_from_slice(&row_proj[side_elems..]);
        }
        let mut out = vec![0.0f32; bs * h];
        k::grouped_causal_conv(x, &pre_delta, &conv.base_pre, bs, h, ksz, gsz, &mut out);
        (out, post_delta)
    }

    fn conv_finish(&self, conv: &CpuConvWeights<'_>, x: &[f32], post_delta: &[f32]) -> Vec<f32> {
        let bs = self.cfg.block_size;
        let h = self.cfg.hidden_size;
        let mut out = vec![0.0f32; bs * h];
        k::grouped_causal_conv(
            x,
            post_delta,
            &conv.base_post,
            bs,
            h,
            self.cfg.conv_kernel_size,
            self.cfg.conv_group_size,
            &mut out,
        );
        out
    }

    /// Runs the full draft-layer forward pass for `[anchor, mask, ..., mask]` at `pos..pos + block_size`
    /// and returns final post-norm hidden states `[block_size, hidden_size]`.
    pub fn forward_block_hidden(&self, anchor: u32, pos: usize) -> Result<Vec<f32>, ModelError> {
        if pos != self.written {
            return Err(ModelError::Capacity(format!(
                "dflash2 draft at pos {pos}, expected context written {}",
                self.written
            )));
        }
        if self.valid_from > pos.saturating_sub(self.cfg.sliding_window) {
            return Err(ModelError::Capacity(format!(
                "dflash2 context ring missing positions before {} (need from {})",
                self.valid_from,
                pos.saturating_sub(self.cfg.sliding_window)
            )));
        }
        let bs = self.cfg.block_size;
        let h = self.cfg.hidden_size;
        let q_w = self.cfg.q_dim();
        let kv_w = self.cfg.kv_dim();
        let hd = self.cfg.head_dim;
        let heads = self.cfg.num_attention_heads;
        let kv_heads = self.cfg.num_key_value_heads;
        let group = heads / kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let win = self.cfg.sliding_window;

        let mut hidden = vec![0.0f32; bs * h];
        for t in 0..bs {
            let tok = if t == 0 { anchor } else { self.cfg.mask_token_id } as usize;
            self.target_embed.decode_row(tok, h, &mut hidden[t * h..(t + 1) * h]);
        }

        let mut normed = vec![0.0f32; bs * h];
        let mut q = vec![0.0f32; bs * q_w];
        let mut k_draft = vec![0.0f32; bs * kv_w];
        let mut v_draft = vec![0.0f32; bs * kv_w];
        let mut attn_raw = vec![0.0f32; bs * q_w];
        let mut attn_proj = vec![0.0f32; bs * h];
        let mut gate = vec![0.0f32; self.cfg.intermediate_size];
        let mut up = vec![0.0f32; self.cfg.intermediate_size];
        let mut act = vec![0.0f32; self.cfg.intermediate_size];
        let mut mlp_out = vec![0.0f32; bs * h];

        for (li, layer) in self.layers.iter().enumerate() {
            for t in 0..bs {
                cpu::rmsnorm(
                    &hidden[t * h..(t + 1) * h],
                    &layer.input_norm,
                    self.cfg.rms_norm_eps,
                    &mut normed[t * h..(t + 1) * h],
                );
            }
            let (pre_attn, post_attn_delta) = self.conv_prepare(&layer.attn_conv, &normed);

            for t in 0..bs {
                let x = &pre_attn[t * h..(t + 1) * h];
                let qt = &mut q[t * q_w..(t + 1) * q_w];
                let kt = &mut k_draft[t * kv_w..(t + 1) * kv_w];
                let vt = &mut v_draft[t * kv_w..(t + 1) * kv_w];
                layer.q_proj.matvec(q_w, h, x, qt);
                layer.k_proj.matvec(kv_w, h, x, kt);
                layer.v_proj.matvec(kv_w, h, x, vt);
                for head in 0..heads {
                    let s = &mut qt[head * hd..(head + 1) * hd];
                    let tmp = s.to_vec();
                    cpu::rmsnorm(&tmp, &layer.q_norm, self.cfg.rms_norm_eps, s);
                }
                for head in 0..kv_heads {
                    let s = &mut kt[head * hd..(head + 1) * hd];
                    let tmp = s.to_vec();
                    cpu::rmsnorm(&tmp, &layer.k_norm, self.cfg.rms_norm_eps, s);
                }
                cpu::rope_inplace(qt, heads, hd, pos + t, self.cfg.rope_theta);
                cpu::rope_inplace(kt, kv_heads, hd, pos + t, self.cfg.rope_theta);
            }

            let k_ctx = &self.k_ring[li];
            let v_ctx = &self.v_ring[li];
            let ring_cap = self.ring_cap;
            for t in 0..bs {
                let q_pos = pos + t;
                let min_pos = (q_pos + 1).saturating_sub(win);
                let ctx_start = min_pos.min(pos);
                let ctx_len = pos - ctx_start;
                let draft_len = if self.cfg.is_causal { t + 1 } else { bs };
                let total_len = ctx_len + draft_len;
                let mut scores = vec![0.0f32; total_len];
                for head in 0..heads {
                    let kvh = head / group;
                    let qv = &q[t * q_w + head * hd..t * q_w + (head + 1) * hd];
                    for (idx, p) in (ctx_start..pos).enumerate() {
                        let slot = p % ring_cap;
                        let kv = &k_ctx[slot * kv_w + kvh * hd..slot * kv_w + (kvh + 1) * hd];
                        scores[idx] = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    for j in 0..draft_len {
                        let kv = &k_draft[j * kv_w + kvh * hd..j * kv_w + (kvh + 1) * hd];
                        scores[ctx_len + j] = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    cpu::softmax_inplace(&mut scores);
                    let out_h = &mut attn_raw[t * q_w + head * hd..t * q_w + (head + 1) * hd];
                    out_h.fill(0.0);
                    for (idx, p) in (ctx_start..pos).enumerate() {
                        let slot = p % ring_cap;
                        let vv = &v_ctx[slot * kv_w + kvh * hd..slot * kv_w + (kvh + 1) * hd];
                        let w = scores[idx];
                        for (o, &v) in out_h.iter_mut().zip(vv) {
                            *o += w * v;
                        }
                    }
                    for j in 0..draft_len {
                        let vv = &v_draft[j * kv_w + kvh * hd..j * kv_w + (kvh + 1) * hd];
                        let w = scores[ctx_len + j];
                        for (o, &v) in out_h.iter_mut().zip(vv) {
                            *o += w * v;
                        }
                    }
                }
                layer.o_proj.matvec(h, q_w, &attn_raw[t * q_w..(t + 1) * q_w], &mut attn_proj[t * h..(t + 1) * h]);
            }

            let post_attn = self.conv_finish(&layer.attn_conv, &attn_proj, &post_attn_delta);
            for (dst, &add) in hidden.iter_mut().zip(&post_attn) {
                *dst += add;
            }

            for t in 0..bs {
                cpu::rmsnorm(
                    &hidden[t * h..(t + 1) * h],
                    &layer.post_norm,
                    self.cfg.rms_norm_eps,
                    &mut normed[t * h..(t + 1) * h],
                );
            }
            let (pre_mlp, post_mlp_delta) = self.conv_prepare(&layer.mlp_conv, &normed);
            for t in 0..bs {
                let x = &pre_mlp[t * h..(t + 1) * h];
                layer.gate_proj.matvec(self.cfg.intermediate_size, h, x, &mut gate);
                layer.up_proj.matvec(self.cfg.intermediate_size, h, x, &mut up);
                cpu::silu_mul(&gate, &up, &mut act);
                layer.down_proj.matvec(h, self.cfg.intermediate_size, &act, &mut mlp_out[t * h..(t + 1) * h]);
            }
            let post_mlp = self.conv_finish(&layer.mlp_conv, &mlp_out, &post_mlp_delta);
            for (dst, &add) in hidden.iter_mut().zip(&post_mlp) {
                *dst += add;
            }
        }

        let mut final_hidden = vec![0.0f32; bs * h];
        for t in 0..bs {
            cpu::rmsnorm(
                &hidden[t * h..(t + 1) * h],
                &self.norm,
                self.cfg.rms_norm_eps,
                &mut final_hidden[t * h..(t + 1) * h],
            );
        }
        Ok(final_hidden)
    }

    /// Proposes `k.min(block_size - 1)` draft tokens following `anchor` at `pos`.
    pub fn draft(&self, anchor: u32, pos: usize, k: usize) -> Result<Vec<u32>, ModelError> {
        let want = k.min(self.cfg.max_proposals());
        if want == 0 {
            return Ok(Vec::new());
        }
        let final_hidden = self.forward_block_hidden(anchor, pos)?;
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let top_k = self.cfg.selector_top_k;
        let rank = self.cfg.selector_rank;

        let mut cand_ids = Vec::with_capacity(want * top_k);
        let mut unary_logits = Vec::with_capacity(want * top_k);
        let mut h_proj = vec![0.0f32; want * rank];
        let mut logits = vec![0.0f32; vocab];

        for slot in 0..want {
            let row = &final_hidden[(slot + 1) * h..(slot + 2) * h];
            self.target_unembed.matvec(vocab, h, row, &mut logits);
            if let Some(cap) = self.cfg.final_logit_softcapping {
                cpu::scale_softcap_inplace(&mut logits, self.cfg.output_multiplier, cap);
            } else if (self.cfg.output_multiplier - 1.0).abs() > 1e-6 {
                for v in &mut logits {
                    *v *= self.cfg.output_multiplier;
                }
            }
            let (ids, vals) = k::topk_candidates(&logits, top_k);
            cand_ids.extend_from_slice(&ids);
            unary_logits.extend_from_slice(&vals);
            cpu::matvec_bf16(self.hidden_proj, rank, h, row, &mut h_proj[slot * rank..(slot + 1) * rank]);
        }

        Ok(k::candidate_selector_greedy_path(
            anchor,
            &cand_ids,
            &unary_logits,
            &h_proj,
            self.pred_codebook,
            self.succ_codebook,
            want,
            top_k,
            rank,
            vocab,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse_glimmer::load_config;
    use crate::testutil::{safetensors_bytes, TempDir};
    use dluth_core::f32_to_bf16;

    fn tiny_target_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-muse-glimmer")
    }

    fn bf16_bytes(vals: &[f32]) -> Vec<u8> {
        vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect()
    }

    fn build_tiny_draft_dir(nvfp4: bool, is_causal: bool) -> TempDir {
        let target_cfg = load_config(&tiny_target_dir()).unwrap();
        let h = target_cfg.hidden_size; // 64
        let inter = target_cfg.intermediate_size; // 128
        let heads = 4usize;
        let kv_heads = 2usize;
        let hd = 16usize;
        let q_w = heads * hd;
        let kv_w = kv_heads * hd;
        let block_size = 4usize;
        let ksz = 2usize;
        let gsz = 16usize;
        let conv_out = 2 * ksz * (h / gsz);
        let rank = 8usize;
        let top_k = 4usize;
        let taps = [1usize, 3usize];

        let dir = TempDir::new();
        let quant = if nvfp4 {
            serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16,
                "kv_cache_quant_algo": null,
                "exclude_modules": ["candidate_selector*", "*attention_conv*", "*mlp_conv*"]
            })
        } else {
            Value::Null
        };
        let cfg_json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "model_type": "qwen3",
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "rms_norm_eps": 1e-5,
            "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
            "vocab_size": target_cfg.vocab_size,
            "hidden_act": "silu",
            "attention_bias": false,
            "tie_word_embeddings": false,
            "is_causal": is_causal,
            "num_target_layers": target_cfg.num_hidden_layers,
            "sliding_window": 4,
            "use_sliding_window": true,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "dflash_config": {
                "block_size": block_size,
                "mask_token_id": 0,
                "target_layer_ids": taps,
                "conv_kernel_size": ksz,
                "conv_group_size": gsz,
                "selector_rank": rank,
                "selector_top_k": top_k
            },
            "quantization_config": quant
        });
        std::fs::write(dir.path().join("config.json"), cfg_json.to_string()).unwrap();

        struct St {
            header: serde_json::Map<String, Value>,
            data: Vec<u8>,
            nvfp4: bool,
        }
        impl St {
            fn add(&mut self, name: &str, dtype: &str, shape: &[usize], bytes: &[u8]) {
                let start = self.data.len();
                self.data.extend_from_slice(bytes);
                let end = self.data.len();
                self.header.insert(
                    name.to_string(),
                    serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
                );
            }
            fn add_bf16(&mut self, name: &str, shape: &[usize], val: f32) {
                let n: usize = shape.iter().product();
                let raw = bf16_bytes(&vec![val; n]);
                self.add(name, "BF16", shape, &raw);
            }
            fn add_linear(&mut self, prefix: &str, rows: usize, cols: usize, seed: u8) {
                if self.nvfp4 {
                    let codes: Vec<u8> =
                        (0..rows * (cols / 2)).map(|i| ((i as u8).wrapping_add(seed)) & 0x77).collect();
                    let scales = vec![0x38u8; rows * (cols / 16)]; // E4M3 1.0
                    let scale2 = 0.05f32.to_le_bytes();
                    self.add(&format!("{prefix}.weight"), "U8", &[rows, cols / 2], &codes);
                    self.add(&format!("{prefix}.weight_scale"), "F8_E4M3", &[rows, cols / 16], &scales);
                    self.add(&format!("{prefix}.weight_scale_2"), "F32", &[], &scale2);
                } else {
                    let vals: Vec<f32> =
                        (0..rows * cols).map(|i| (((i + seed as usize) % 7) as f32 - 3.0) * 0.02).collect();
                    self.add(&format!("{prefix}.weight"), "BF16", &[rows, cols], &bf16_bytes(&vals));
                }
            }
        }
        let mut st_b = St { header: serde_json::Map::new(), data: Vec::new(), nvfp4 };

        st_b.add_linear("fc", h, taps.len() * h, 1);
        st_b.add_bf16("hidden_norm.weight", &[h], 1.0);
        st_b.add_bf16("norm.weight", &[h], 1.0);
        st_b.add_bf16("candidate_selector.hidden_projection.weight", &[rank, h], 0.02);
        st_b.add_bf16("candidate_selector.predecessor_codebook", &[target_cfg.vocab_size, rank], 0.01);
        st_b.add_bf16("candidate_selector.successor_codebook", &[target_cfg.vocab_size, rank], 0.01);

        for i in 0..2 {
            let p = format!("layers.{i}");
            st_b.add_bf16(&format!("{p}.input_layernorm.weight"), &[h], 1.0);
            st_b.add_bf16(&format!("{p}.post_attention_layernorm.weight"), &[h], 1.0);
            st_b.add_linear(&format!("{p}.self_attn.q_proj"), q_w, h, 2 + i as u8);
            st_b.add_linear(&format!("{p}.self_attn.k_proj"), kv_w, h, 3 + i as u8);
            st_b.add_linear(&format!("{p}.self_attn.v_proj"), kv_w, h, 4 + i as u8);
            st_b.add_linear(&format!("{p}.self_attn.o_proj"), h, q_w, 5 + i as u8);
            st_b.add_bf16(&format!("{p}.self_attn.q_norm.weight"), &[hd], 1.0);
            st_b.add_bf16(&format!("{p}.self_attn.k_norm.weight"), &[hd], 1.0);
            st_b.add_bf16(&format!("{p}.attention_conv.base_kernel"), &[2, ksz, h], 0.5);
            st_b.add_bf16(&format!("{p}.attention_conv.kernel_projection.weight"), &[conv_out, h], 0.01);
            st_b.add_linear(&format!("{p}.mlp.gate_proj"), inter, h, 6 + i as u8);
            st_b.add_linear(&format!("{p}.mlp.up_proj"), inter, h, 7 + i as u8);
            st_b.add_linear(&format!("{p}.mlp.down_proj"), h, inter, 8 + i as u8);
            st_b.add_bf16(&format!("{p}.mlp_conv.base_kernel"), &[2, ksz, h], 0.5);
            st_b.add_bf16(&format!("{p}.mlp_conv.kernel_projection.weight"), &[conv_out, h], 0.01);
        }

        let st = safetensors_bytes(&Value::Object(st_b.header).to_string(), &st_b.data);
        std::fs::write(dir.path().join("model.safetensors"), st).unwrap();
        dir
    }

    #[test]
    fn loads_nvfp4_and_bf16_dflash2_and_non_causal_changes_output() {
        let target_dir = tiny_target_dir();
        let target_cfg = load_config(&target_dir).unwrap();
        let target_w = Weights::open_dir(&target_dir).unwrap();

        let dir_nv_nc = build_tiny_draft_dir(true, false);
        let cfg_nv_nc = load_dflash2_config(dir_nv_nc.path(), &target_cfg).unwrap();
        assert_eq!(cfg_nv_nc.weight_format, MuseGlimmerDFlashWeightFormat::W4A16Nvfp4);
        assert!(!cfg_nv_nc.is_causal);
        let w_nv_nc = Weights::open_dir(dir_nv_nc.path()).unwrap();
        let mut drafter_nc = CpuMuseGlimmerDFlash::new(cfg_nv_nc, &w_nv_nc, &target_cfg, &target_w).unwrap();

        let dir_nv_c = build_tiny_draft_dir(true, true);
        let cfg_nv_c = load_dflash2_config(dir_nv_c.path(), &target_cfg).unwrap();
        assert!(cfg_nv_c.is_causal);
        let w_nv_c = Weights::open_dir(dir_nv_c.path()).unwrap();
        let mut drafter_c = CpuMuseGlimmerDFlash::new(cfg_nv_c, &w_nv_c, &target_cfg, &target_w).unwrap();

        let tapped = vec![0.1f32; 2 * 2 * target_cfg.hidden_size];
        drafter_nc.ingest_context(&tapped, 0, 2).unwrap();
        drafter_c.ingest_context(&tapped, 0, 2).unwrap();

        let h_nc = drafter_nc.forward_block_hidden(5, 2).unwrap();
        let h_c = drafter_c.forward_block_hidden(5, 2).unwrap();
        let max_diff = h_nc.iter().zip(&h_c).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff > 1e-4, "is_causal=false must differ from is_causal=true, got diff {max_diff}");

        let guesses = drafter_nc.draft(5, 2, 3).unwrap();
        assert_eq!(guesses.len(), 3);
        assert!(guesses.iter().all(|&t| (t as usize) < target_cfg.vocab_size));

        // BF16 drafter also loads and drafts cleanly.
        let dir_bf = build_tiny_draft_dir(false, false);
        let cfg_bf = load_dflash2_config(dir_bf.path(), &target_cfg).unwrap();
        assert_eq!(cfg_bf.weight_format, MuseGlimmerDFlashWeightFormat::Bf16);
        let w_bf = Weights::open_dir(dir_bf.path()).unwrap();
        let mut drafter_bf = CpuMuseGlimmerDFlash::new(cfg_bf, &w_bf, &target_cfg, &target_w).unwrap();
        drafter_bf.ingest_context(&tapped, 0, 2).unwrap();
        assert_eq!(drafter_bf.draft(5, 2, 3).unwrap().len(), 3);
    }

    #[test]
    fn cpu_speculative_verify_matches_plain_greedy_token_for_token() {
        use crate::muse_glimmer::{CpuMuseGlimmerOps, MuseGlimmer};

        let target_dir = tiny_target_dir();
        let target_cfg = load_config(&target_dir).unwrap();
        let target_w = Weights::open_dir(&target_dir).unwrap();
        let draft_dir = build_tiny_draft_dir(true, false);
        let draft_cfg = load_dflash2_config(draft_dir.path(), &target_cfg).unwrap();
        let draft_w = Weights::open_dir(draft_dir.path()).unwrap();

        let prompt = [1u32, 2, 3, 4, 5, 6];
        let mut plain = MuseGlimmer::from_ops(CpuMuseGlimmerOps::new(target_cfg.clone(), &target_w, 32).unwrap());
        let expected = plain.generate_greedy(&prompt, 8, &[]).unwrap();

        let drafter = CpuMuseGlimmerDFlash::new(draft_cfg, &draft_w, &target_cfg, &target_w).unwrap();
        let mut ops = CpuMuseGlimmerOps::new(target_cfg, &target_w, 32).unwrap();
        ops.attach_drafter(drafter).unwrap();
        let mut spec = MuseGlimmer::from_ops(ops);

        let first_logits = spec.step_batch(&prompt).unwrap();
        let mut next = first_logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        let mut got = vec![next];
        while got.len() < 8 {
            let rem = 8 - got.len();
            let k = rem.min(spec.max_draft());
            let start_pos = spec.cached();
            let guesses = spec.draft_step(next, k).unwrap();
            let mut batch = Vec::with_capacity(1 + guesses.len());
            batch.push(next);
            batch.extend_from_slice(&guesses);
            let verified = spec.verify_batch_argmax(&batch).unwrap();
            let mut accepted = 0usize;
            while accepted < guesses.len() && verified[accepted] == guesses[accepted] {
                accepted += 1;
            }
            let committed = (1 + accepted).min(rem);
            spec.commit_verified(start_pos, committed).unwrap();
            for &g in &guesses[..accepted.min(rem)] {
                got.push(g);
            }
            if got.len() < 8 {
                let bonus = verified[accepted];
                got.push(bonus);
                next = bonus;
            }
        }
        assert_eq!(got, expected);
    }

    #[test]
    fn skip_drafter_ingest_matches_full_ingest_and_guards_truncation() {
        use crate::muse_glimmer::{CpuMuseGlimmerOps, MuseGlimmer};

        let target_dir = tiny_target_dir();
        let target_cfg = load_config(&target_dir).unwrap();
        let target_w = Weights::open_dir(&target_dir).unwrap();
        let draft_dir = build_tiny_draft_dir(true, false);
        let draft_cfg = load_dflash2_config(draft_dir.path(), &target_cfg).unwrap();
        let draft_w = Weights::open_dir(draft_dir.path()).unwrap();
        let win = draft_cfg.sliding_window; // 4

        let prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        assert!(prompt.len() > win + 2);

        let make_model = || {
            let drafter = CpuMuseGlimmerDFlash::new(draft_cfg.clone(), &draft_w, &target_cfg, &target_w).unwrap();
            let mut ops = CpuMuseGlimmerOps::new(target_cfg.clone(), &target_w, 32).unwrap();
            ops.attach_drafter(drafter).unwrap();
            MuseGlimmer::from_ops(ops)
        };

        let mut full = make_model();
        let full_logits = full.step_batch(&prompt).unwrap();
        let anchor = full_logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        let full_guesses = full.draft_step(anchor, 3).unwrap();

        let mut skipped = make_model();
        let skip_n = prompt.len() - win;
        skipped.set_skip_drafter_ingest(true);
        skipped.prefill_no_logits(&prompt[..skip_n]).unwrap();
        skipped.set_skip_drafter_ingest(false);
        // Mid-skip position has unpopulated ring slots, so neither truncation nor drafting may proceed.
        assert!(!skipped.can_truncate_to(skip_n));
        assert!(skipped.draft_step(anchor, 3).is_err());

        let skip_logits = skipped.step_batch(&prompt[skip_n..]).unwrap();
        assert_eq!(skip_logits, full_logits);
        assert!(skipped.can_truncate_to(prompt.len()));
        let skip_guesses = skipped.draft_step(anchor, 3).unwrap();
        assert_eq!(skip_guesses, full_guesses);
    }

    #[test]
    fn drafter_ring_slack_allows_truncate_rewind_and_matches_oracle() {
        use crate::muse_glimmer::{CpuMuseGlimmerOps, MuseGlimmer};

        let target_dir = tiny_target_dir();
        let target_cfg = load_config(&target_dir).unwrap();
        let target_w = Weights::open_dir(&target_dir).unwrap();
        let draft_dir = build_tiny_draft_dir(true, false);
        let draft_cfg = load_dflash2_config(draft_dir.path(), &target_cfg).unwrap();
        let draft_w = Weights::open_dir(draft_dir.path()).unwrap();
        let win = draft_cfg.sliding_window; // 4

        let prompt = [1u32, 2, 3, 4, 5, 6];
        assert!(prompt.len() > win);

        let make_model = || {
            let drafter = CpuMuseGlimmerDFlash::new(draft_cfg.clone(), &draft_w, &target_cfg, &target_w).unwrap();
            let mut ops = CpuMuseGlimmerOps::new(target_cfg.clone(), &target_w, 64).unwrap();
            ops.attach_drafter(drafter).unwrap();
            MuseGlimmer::from_ops(ops)
        };

        let mut oracle = make_model();
        let oracle_logits = oracle.step_batch(&prompt).unwrap();
        let anchor = oracle_logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        let expected_guesses = oracle.draft_step(anchor, 3).unwrap();

        let mut rewound = make_model();
        let _ = rewound.step_batch(&prompt).unwrap();
        // Advance past `prompt.len()` (which is already > sliding_window): without ring slack,
        // `written > prompt.len()` would overwrite slots inside `[prompt.len() - win, prompt.len())`.
        for tok in [anchor, 7u32, 8, 9] {
            let _ = rewound.step(tok).unwrap();
        }
        assert!(rewound.can_truncate_to(prompt.len()));
        rewound.truncate(prompt.len()).unwrap();
        let rewound_guesses = rewound.draft_step(anchor, 3).unwrap();
        assert_eq!(rewound_guesses, expected_guesses);
    }
}

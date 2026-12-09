//! DFlash2 parallel block-diffusion drafter for Qwen4.
//!
//! Loads and validates a `DFlash2DraftModel` checkpoint (config + BF16 safetensors), defines
//! the backend-agnostic `Qwen4DFlash` trait, and provides the plain `f32` CPU oracle
//! (`CpuDFlash2Drafter`) that every CUDA DFlash2 kernel is verified against.

use crate::error::ModelError;
use crate::inkling::sample::PresencePenalty;
use crate::qwen4::config::Qwen4Config;
use crate::qwen4::model::MAX_DRAFT;
use crate::weights::Weights;
use dluth_core::{bf16_to_f32, DType};
use dluth_kernels::{cpu, dflash2 as k};
use serde_json::Value;
use std::path::Path;

/// Validated configuration of a `DFlash2DraftModel` checkpoint.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Config {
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
    pub block_size: usize,
    /// 0-based target layer indices whose outputs feed `fc` (HF-style, e.g. `[19, 23, 27, 31, 35]`).
    pub target_layer_ids: Vec<usize>,
    /// 0-based target layer indices whose `attn_mixer` output (`x`) is tapped (`id + 1`).
    pub tap_layers: Vec<usize>,
    pub mask_token_id: u32,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
}

impl DFlash2Config {
    /// Number of dynamic convolution channel groups (`hidden_size / conv_group_size`).
    pub fn num_conv_groups(&self) -> usize {
        self.hidden_size / self.conv_group_size
    }

    /// Number of draft tokens proposed per block (`block_size - 1`, since slot 0 is the anchor).
    pub fn max_proposals(&self) -> usize {
        self.block_size - 1
    }
}

/// Backend-agnostic DFlash2 drafter interface consumed by `Qwen4`.
///
/// `T` is the backend's representation of concatenated tapped target hidden states
/// (`[count, tap_layers.len() * hidden_size]`): `Vec<f32>` on CPU, a device buffer on CUDA.
pub trait Qwen4DFlash<T> {
    /// 0-based target layer indices whose attention-stage input (`x = hc_mix(attn_mixer, streams)`)
    /// must be captured during prefill, decode, and verify sweeps.
    fn tap_layers(&self) -> &[usize];

    /// Sliding window width (in tokens) of the draft context KV cache.
    fn sliding_window(&self) -> usize;

    /// Maximum draft proposals per sweep (`block_size - 1`).
    fn max_proposals(&self) -> usize;

    /// Ingests `count` committed target context feature rows for positions `pos..pos + count`
    /// into the draft sliding-window KV cache.
    fn ingest_context(&mut self, tapped: &T, pos: usize, count: usize) -> Result<(), ModelError>;

    /// Proposes up to `k` (`1..=max_proposals()`) tokens following `anchor` at absolute position
    /// `pos` (using context `0..pos` already ingested).
    fn draft(&mut self, anchor: u32, pos: usize, k: usize) -> Result<Vec<u32>, ModelError>;

    /// Like `draft`, subtracting `presence.penalty` from the unary logits of tokens already
    /// marked in `presence.seen_bits` so draft proposals stay aligned with a penalized target
    /// sampler. Backends that do not override this fall back to unpenalized `draft`.
    fn draft_with_penalty(
        &mut self,
        anchor: u32,
        pos: usize,
        k: usize,
        _presence: Option<PresencePenalty<'_>>,
    ) -> Result<Vec<u32>, ModelError> {
        self.draft(anchor, pos, k)
    }

    /// Resets the draft context cache to position 0.
    fn reset(&mut self) -> Result<(), ModelError>;

    /// Saves the sliding-window context cache at a turn boundary for multi-turn reuse.
    fn snapshot(&mut self) -> Result<Vec<u8>, ModelError>;

    /// Restores a previously saved sliding-window context cache.
    fn restore(&mut self, data: &[u8]) -> Result<(), ModelError>;
}

/// Loads and strictly validates a `DFlash2DraftModel` `config.json` against a target `Qwen4Config`.
///
/// Refuses every configuration field or combination that the forward pass does not implement.
pub fn load_dflash2_config(dir: &Path, target: &Qwen4Config) -> Result<DFlash2Config, ModelError> {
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
    check_bool(&v, "is_causal", true)?;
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
        }
    }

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
    let num_hidden_layers = usize_field(&v, "num_hidden_layers")?;
    let intermediate_size = usize_field(&v, "intermediate_size")?;
    let num_attention_heads = usize_field(&v, "num_attention_heads")?;
    let num_key_value_heads = usize_field(&v, "num_key_value_heads")?;
    let head_dim = usize_field(&v, "head_dim")?;
    let rope_theta = f32_field(&v, "rope_theta")?;
    let rms_norm_eps = f32_field(&v, "rms_norm_eps")?;

    if num_hidden_layers == 0
        || intermediate_size == 0
        || num_attention_heads == 0
        || num_key_value_heads == 0
        || !num_attention_heads.is_multiple_of(num_key_value_heads)
        || head_dim == 0
        || !head_dim.is_multiple_of(2)
        || rope_theta <= 0.0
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
    if let Some(om) = dc.get("output_multiplier").and_then(Value::as_f64) {
        if (om - 1.0).abs() > 1e-6 {
            return Err(ModelError::Unsupported(format!("dflash2 output_multiplier {om} is unsupported (need 1.0)")));
        }
    }
    for null_field in ["final_logit_softcapping", "projector_type", "attention_value_scale"] {
        if let Some(val) = dc.get(null_field) {
            if !val.is_null() {
                return Err(ModelError::Unsupported(format!("dflash2 dflash_config.{null_field} is unsupported")));
            }
        }
    }
    check_bool(dc, "attention_sink_bias", false)?;

    let block_size = usize_field(dc, "block_size")?;
    if block_size < 2 || block_size - 1 > MAX_DRAFT {
        return Err(ModelError::Unsupported(format!(
            "dflash2 block_size {block_size} is outside supported range 2..={}",
            MAX_DRAFT + 1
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
    let mut tap_layers = Vec::with_capacity(raw_taps.len());
    for entry in raw_taps {
        let id = entry
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| ModelError::Format("dflash2 target_layer_ids must be non-negative integers".into()))?;
        let tap = id.checked_add(1).ok_or_else(|| ModelError::Format("target_layer_id overflow".into()))?;
        if tap >= target.num_hidden_layers {
            return Err(ModelError::Unsupported(format!(
                "dflash2 target_layer_id {id} requires tapping layer {tap}, outside target's {} layers",
                target.num_hidden_layers
            )));
        }
        target_layer_ids.push(id);
        tap_layers.push(tap);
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

    Ok(DFlash2Config {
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
        block_size,
        target_layer_ids,
        tap_layers,
        mask_token_id: mask_token_id_u as u32,
        conv_kernel_size,
        conv_group_size,
        selector_rank,
        selector_top_k,
    })
}

/// Validates every required BF16 tensor in `weights` by exact name, dtype, and shape.
pub fn validate_dflash2_weights(weights: &Weights, cfg: &DFlash2Config) -> Result<(), ModelError> {
    let expect = |name: &str, shape: &[usize]| -> Result<(), ModelError> {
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

    let h = cfg.hidden_size;
    let q_w = cfg.num_attention_heads * cfg.head_dim;
    let kv_w = cfg.num_key_value_heads * cfg.head_dim;
    let conv_out = 2 * cfg.conv_kernel_size * cfg.num_conv_groups();

    expect("fc.weight", &[h, cfg.target_layer_ids.len() * h])?;
    expect("hidden_norm.weight", &[h])?;
    expect("norm.weight", &[h])?;
    expect("candidate_selector.hidden_projection.weight", &[cfg.selector_rank, h])?;
    expect("candidate_selector.predecessor_codebook", &[cfg.vocab_size, cfg.selector_rank])?;
    expect("candidate_selector.successor_codebook", &[cfg.vocab_size, cfg.selector_rank])?;

    for i in 0..cfg.num_hidden_layers {
        let p = format!("layers.{i}");
        expect(&format!("{p}.input_layernorm.weight"), &[h])?;
        expect(&format!("{p}.post_attention_layernorm.weight"), &[h])?;
        expect(&format!("{p}.self_attn.q_proj.weight"), &[q_w, h])?;
        expect(&format!("{p}.self_attn.k_proj.weight"), &[kv_w, h])?;
        expect(&format!("{p}.self_attn.v_proj.weight"), &[kv_w, h])?;
        expect(&format!("{p}.self_attn.o_proj.weight"), &[h, q_w])?;
        expect(&format!("{p}.self_attn.q_norm.weight"), &[cfg.head_dim])?;
        expect(&format!("{p}.self_attn.k_norm.weight"), &[cfg.head_dim])?;
        expect(&format!("{p}.attention_conv.base_kernel"), &[2, cfg.conv_kernel_size, h])?;
        expect(&format!("{p}.attention_conv.kernel_projection.weight"), &[conv_out, h])?;
        expect(&format!("{p}.mlp.gate_proj.weight"), &[cfg.intermediate_size, h])?;
        expect(&format!("{p}.mlp.up_proj.weight"), &[cfg.intermediate_size, h])?;
        expect(&format!("{p}.mlp.down_proj.weight"), &[h, cfg.intermediate_size])?;
        expect(&format!("{p}.mlp_conv.base_kernel"), &[2, cfg.conv_kernel_size, h])?;
        expect(&format!("{p}.mlp_conv.kernel_projection.weight"), &[conv_out, h])?;
    }
    Ok(())
}

fn bf16_to_vec(bytes: &[u8]) -> Vec<f32> {
    bytes.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect()
}

struct CpuConvWeights<'w> {
    base_pre: Vec<f32>,
    base_post: Vec<f32>,
    kernel_proj: &'w [u8],
}

struct CpuLayerWeights<'w> {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    q_proj: &'w [u8],
    k_proj: &'w [u8],
    v_proj: &'w [u8],
    o_proj: &'w [u8],
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    attn_conv: CpuConvWeights<'w>,
    gate_proj: &'w [u8],
    up_proj: &'w [u8],
    down_proj: &'w [u8],
    mlp_conv: CpuConvWeights<'w>,
}

/// Plain `f32` CPU reference implementation of `DFlash2DraftModel`.
///
/// Shares the target model's BF16 `embed_tokens` and `lm_head` slices without copying them.
pub struct CpuDFlash2Drafter<'w> {
    cfg: DFlash2Config,
    target_embed: &'w [u8],
    target_unembed: &'w [u8],
    fc: &'w [u8],
    hidden_norm: Vec<f32>,
    norm: Vec<f32>,
    layers: Vec<CpuLayerWeights<'w>>,
    hidden_proj: &'w [u8],
    pred_codebook: &'w [u8],
    succ_codebook: &'w [u8],
    /// Per-layer sliding-window KV ring: `[sliding_window, kv_width]` each for K and V.
    k_ring: Vec<Vec<f32>>,
    v_ring: Vec<Vec<f32>>,
    written: usize,
}

impl<'w> CpuDFlash2Drafter<'w> {
    /// Opens a validated `DFlash2` draft checkpoint using `target_embed` and `target_unembed`
    /// (both row-major BF16 `[vocab_size, hidden_size]`).
    pub fn new(
        cfg: DFlash2Config,
        draft_weights: &'w Weights,
        target_embed: &'w [u8],
        target_unembed: &'w [u8],
    ) -> Result<Self, ModelError> {
        validate_dflash2_weights(draft_weights, &cfg)?;
        let expected_vocab_bytes = cfg.vocab_size * cfg.hidden_size * 2;
        if target_embed.len() != expected_vocab_bytes || target_unembed.len() != expected_vocab_bytes {
            return Err(ModelError::Format("dflash2 target embed/unembed byte length mismatch".into()));
        }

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
            layers.push(CpuLayerWeights {
                input_norm: bf16_to_vec(draft_weights.bytes(&format!("{p}.input_layernorm.weight"))?),
                post_norm: bf16_to_vec(draft_weights.bytes(&format!("{p}.post_attention_layernorm.weight"))?),
                q_proj: draft_weights.bytes(&format!("{p}.self_attn.q_proj.weight"))?,
                k_proj: draft_weights.bytes(&format!("{p}.self_attn.k_proj.weight"))?,
                v_proj: draft_weights.bytes(&format!("{p}.self_attn.v_proj.weight"))?,
                o_proj: draft_weights.bytes(&format!("{p}.self_attn.o_proj.weight"))?,
                q_norm: bf16_to_vec(draft_weights.bytes(&format!("{p}.self_attn.q_norm.weight"))?),
                k_norm: bf16_to_vec(draft_weights.bytes(&format!("{p}.self_attn.k_norm.weight"))?),
                attn_conv: load_conv(&format!("{p}.attention_conv"))?,
                gate_proj: draft_weights.bytes(&format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: draft_weights.bytes(&format!("{p}.mlp.up_proj.weight"))?,
                down_proj: draft_weights.bytes(&format!("{p}.mlp.down_proj.weight"))?,
                mlp_conv: load_conv(&format!("{p}.mlp_conv"))?,
            });
        }

        let kv_width = cfg.num_key_value_heads * cfg.head_dim;
        let ring_len = cfg.sliding_window * kv_width;
        let k_ring = (0..cfg.num_hidden_layers).map(|_| vec![0.0f32; ring_len]).collect();
        let v_ring = (0..cfg.num_hidden_layers).map(|_| vec![0.0f32; ring_len]).collect();

        Ok(Self {
            fc: draft_weights.bytes("fc.weight")?,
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
            written: 0,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    /// Runs `conv.prepare` on `x` (`[block, hidden]`), returning `(convolved_pre, post_delta)`.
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

    /// Runs the full 5-layer DFlash2 forward pass for one draft block `[anchor, mask, ..., mask]`
    /// at `pos..pos + block_size` and returns the final post-norm hidden states `[block_size, hidden]`.
    pub fn forward_block_hidden(&self, anchor: u32, pos: usize) -> Result<Vec<f32>, ModelError> {
        if pos != self.written {
            return Err(ModelError::Capacity(format!(
                "dflash2 draft at pos {pos}, expected context written {}",
                self.written
            )));
        }
        let bs = self.cfg.block_size;
        let h = self.cfg.hidden_size;
        let q_w = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let hd = self.cfg.head_dim;
        let heads = self.cfg.num_attention_heads;
        let kv_heads = self.cfg.num_key_value_heads;
        let group = heads / kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();
        let win = self.cfg.sliding_window;

        let mut hidden = vec![0.0f32; bs * h];
        for t in 0..bs {
            let tok = if t == 0 { anchor } else { self.cfg.mask_token_id } as usize;
            let row = &self.target_embed[tok * h * 2..(tok + 1) * h * 2];
            for (o, c) in hidden[t * h..(t + 1) * h].iter_mut().zip(row.as_chunks::<2>().0) {
                *o = bf16_to_f32(u16::from_le_bytes(*c));
            }
        }

        let mut normed = vec![0.0f32; bs * h];
        let mut q = vec![0.0f32; bs * q_w];
        let mut k_draft = vec![0.0f32; bs * kv_w];
        let mut v_draft = vec![0.0f32; bs * kv_w];
        let mut attn_raw = vec![0.0f32; bs * q_w];
        let mut attn_proj = vec![0.0f32; bs * h];
        let mut gate = vec![0.0f32; self.cfg.intermediate_size];
        let mut up = vec![0.0f32; self.cfg.intermediate_size];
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
                cpu::matvec_bf16(layer.q_proj, q_w, h, x, qt);
                cpu::matvec_bf16(layer.k_proj, kv_w, h, x, kt);
                cpu::matvec_bf16(layer.v_proj, kv_w, h, x, vt);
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

            // Causal sliding-window attention over [K_ctx(0..pos), K_draft(0..=t)].
            let k_ctx = &self.k_ring[li];
            let v_ctx = &self.v_ring[li];
            for t in 0..bs {
                let q_pos = pos + t;
                let min_pos = (q_pos + 1).saturating_sub(win);
                let ctx_start = min_pos.min(pos);
                let ctx_len = pos - ctx_start;
                let total_len = ctx_len + (t + 1);
                let mut scores = vec![0.0f32; total_len];
                for head in 0..heads {
                    let kvh = head / group;
                    let qv = &q[t * q_w + head * hd..t * q_w + (head + 1) * hd];
                    for (idx, p) in (ctx_start..pos).enumerate() {
                        let slot = p % win;
                        let kv = &k_ctx[slot * kv_w + kvh * hd..slot * kv_w + (kvh + 1) * hd];
                        scores[idx] = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    for j in 0..=t {
                        let kv = &k_draft[j * kv_w + kvh * hd..j * kv_w + (kvh + 1) * hd];
                        scores[ctx_len + j] = qv.iter().zip(kv).map(|(a, b)| a * b).sum::<f32>() * scale;
                    }
                    cpu::softmax_inplace(&mut scores);
                    let out_h = &mut attn_raw[t * q_w + head * hd..t * q_w + (head + 1) * hd];
                    out_h.fill(0.0);
                    for (idx, p) in (ctx_start..pos).enumerate() {
                        let slot = p % win;
                        let vv = &v_ctx[slot * kv_w + kvh * hd..slot * kv_w + (kvh + 1) * hd];
                        let w = scores[idx];
                        for (o, &v) in out_h.iter_mut().zip(vv) {
                            *o += w * v;
                        }
                    }
                    for j in 0..=t {
                        let vv = &v_draft[j * kv_w + kvh * hd..j * kv_w + (kvh + 1) * hd];
                        let w = scores[ctx_len + j];
                        for (o, &v) in out_h.iter_mut().zip(vv) {
                            *o += w * v;
                        }
                    }
                }
                cpu::matvec_bf16(
                    layer.o_proj,
                    h,
                    q_w,
                    &attn_raw[t * q_w..(t + 1) * q_w],
                    &mut attn_proj[t * h..(t + 1) * h],
                );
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
                cpu::matvec_bf16(layer.gate_proj, self.cfg.intermediate_size, h, x, &mut gate);
                cpu::matvec_bf16(layer.up_proj, self.cfg.intermediate_size, h, x, &mut up);
                let mut act = vec![0.0f32; self.cfg.intermediate_size];
                cpu::silu_mul(&gate, &up, &mut act);
                cpu::matvec_bf16(
                    layer.down_proj,
                    h,
                    self.cfg.intermediate_size,
                    &act,
                    &mut mlp_out[t * h..(t + 1) * h],
                );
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
}

impl Qwen4DFlash<Vec<f32>> for CpuDFlash2Drafter<'_> {
    fn tap_layers(&self) -> &[usize] {
        &self.cfg.tap_layers
    }

    fn sliding_window(&self) -> usize {
        self.cfg.sliding_window
    }

    fn max_proposals(&self) -> usize {
        self.cfg.max_proposals()
    }

    fn ingest_context(&mut self, tapped: &Vec<f32>, pos: usize, count: usize) -> Result<(), ModelError> {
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
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let kv_heads = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let mut proj = vec![0.0f32; h];
        let mut ctx = vec![0.0f32; h];
        let mut kt = vec![0.0f32; kv_w];
        let mut vt = vec![0.0f32; kv_w];

        // Only the last `sliding_window` tokens of a large prefill chunk survive in the ring.
        let skip = count.saturating_sub(win);
        for t in skip..count {
            let p = pos + t;
            let slot = p % win;
            cpu::matvec_bf16(self.fc, h, in_width, &tapped[t * in_width..(t + 1) * in_width], &mut proj);
            cpu::rmsnorm(&proj, &self.hidden_norm, self.cfg.rms_norm_eps, &mut ctx);
            for (li, layer) in self.layers.iter().enumerate() {
                cpu::matvec_bf16(layer.k_proj, kv_w, h, &ctx, &mut kt);
                cpu::matvec_bf16(layer.v_proj, kv_w, h, &ctx, &mut vt);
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
        self.written = pos + count;
        Ok(())
    }

    fn draft(&mut self, anchor: u32, pos: usize, k: usize) -> Result<Vec<u32>, ModelError> {
        self.draft_with_penalty(anchor, pos, k, None)
    }

    fn draft_with_penalty(
        &mut self,
        anchor: u32,
        pos: usize,
        k: usize,
        presence: Option<PresencePenalty<'_>>,
    ) -> Result<Vec<u32>, ModelError> {
        let want = k.min(self.cfg.max_proposals());
        if want == 0 {
            return Ok(Vec::new());
        }
        let final_hidden = self.forward_block_hidden(anchor, pos)?;
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let top_k = self.cfg.selector_top_k;
        let rank = self.cfg.selector_rank;

        // Slot 0 is the anchor; slots `1..=want` predict the next `want` tokens.
        let mut cand_ids = Vec::with_capacity(want * top_k);
        let mut unary_logits = Vec::with_capacity(want * top_k);
        let mut h_proj = vec![0.0f32; want * rank];
        let mut logits = vec![0.0f32; vocab];
        let penalty = presence.filter(|p| p.penalty != 0.0 && !p.seen_bits.is_empty());
        for slot in 0..want {
            let row = &final_hidden[(slot + 1) * h..(slot + 2) * h];
            cpu::matvec_bf16(self.target_unembed, vocab, h, row, &mut logits);
            if let Some(p) = penalty {
                for (id, v) in logits.iter_mut().enumerate() {
                    if p.is_seen(id) {
                        *v -= p.penalty;
                    }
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

    fn reset(&mut self) -> Result<(), ModelError> {
        for r in &mut self.k_ring {
            r.fill(0.0);
        }
        for r in &mut self.v_ring {
            r.fill(0.0);
        }
        self.written = 0;
        Ok(())
    }

    fn snapshot(&mut self) -> Result<Vec<u8>, ModelError> {
        let mut out = Vec::new();
        out.extend_from_slice(&(self.written as u64).to_le_bytes());
        for r in self.k_ring.iter().chain(self.v_ring.iter()) {
            for &v in r {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Ok(out)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), ModelError> {
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let ring_floats = self.cfg.sliding_window * kv_w;
        let expected = 8 + 2 * self.cfg.num_hidden_layers * ring_floats * 4;
        if data.len() != expected {
            return Err(ModelError::Capacity(format!(
                "dflash2 snapshot has {} bytes, expected {expected}",
                data.len()
            )));
        }
        self.written = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        let mut off = 8;
        for r in self.k_ring.iter_mut().chain(self.v_ring.iter_mut()) {
            for v in r.iter_mut() {
                *v = f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                off += 4;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::load_config;
    use crate::testutil::{safetensors_bytes, TempDir};
    use dluth_core::f32_to_bf16;

    fn write_bf16_safetensors(path: &Path, entries: &[(&str, &[usize], &[u8])]) {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, shape, bytes) in entries {
            let start = data.len();
            data.extend_from_slice(bytes);
            let end = data.len();
            header.insert(
                name.to_string(),
                serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, end] }),
            );
        }
        let json = serde_json::Value::Object(header).to_string();
        std::fs::write(path, safetensors_bytes(&json, &data)).unwrap();
    }

    fn tiny_target_cfg() -> Qwen4Config {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
        load_config(&fixture).unwrap()
    }

    fn bf16_bytes(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut out = Vec::with_capacity(len * 2);
        for _ in 0..len {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let v = ((s & 0xffff) as f32 / 65536.0 - 0.5) * 0.2;
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn write_tiny_dflash2(dir: &Path, target: &Qwen4Config) -> DFlash2Config {
        let cfg_json = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": target.hidden_size,
            "vocab_size": target.vocab_size,
            "draft_vocab_size": target.vocab_size,
            "num_hidden_layers": 2,
            "intermediate_size": 48,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-6,
            "use_gemma_norm": false,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "attention_bias": false,
            "is_causal": true,
            "layer_types": ["sliding_attention", "sliding_attention"],
            "sliding_window": 16,
            "use_sliding_window": true,
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "rope_is_neox_style": true,
            "tie_word_embeddings": false,
            "has_embed_tokens": false,
            "attention_sink_bias": false,
            "block_size": 4,
            "dflash_config": {
                "block_size": 4,
                "target_layer_ids": [0, 2],
                "mask_token_id": target.vocab_size - 1,
                "attention_mode": "gqa",
                "conv_kernel_size": 2,
                "conv_group_size": 8,
                "selector_rank": 16,
                "selector_top_k": 4,
                "output_multiplier": 1.0,
                "final_logit_softcapping": null,
                "projector_type": null,
                "attention_sink_bias": false,
                "attention_value_scale": null
            }
        });
        std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
        let cfg = load_dflash2_config(dir, target).unwrap();
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let conv_out = 2 * cfg.conv_kernel_size * cfg.num_conv_groups();
        let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
            (
                "fc.weight".into(),
                vec![h, cfg.target_layer_ids.len() * h],
                bf16_bytes(h * cfg.target_layer_ids.len() * h, 1),
            ),
            ("hidden_norm.weight".into(), vec![h], bf16_bytes(h, 2)),
            ("norm.weight".into(), vec![h], bf16_bytes(h, 3)),
            (
                "candidate_selector.hidden_projection.weight".into(),
                vec![cfg.selector_rank, h],
                bf16_bytes(cfg.selector_rank * h, 4),
            ),
            (
                "candidate_selector.predecessor_codebook".into(),
                vec![cfg.vocab_size, cfg.selector_rank],
                bf16_bytes(cfg.vocab_size * cfg.selector_rank, 5),
            ),
            (
                "candidate_selector.successor_codebook".into(),
                vec![cfg.vocab_size, cfg.selector_rank],
                bf16_bytes(cfg.vocab_size * cfg.selector_rank, 6),
            ),
        ];
        let mut seed = 10u64;
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let mut add = |name: String, shape: Vec<usize>| {
                let n: usize = shape.iter().product();
                seed += 1;
                owned.push((name, shape, bf16_bytes(n, seed)));
            };
            add(format!("{p}.input_layernorm.weight"), vec![h]);
            add(format!("{p}.post_attention_layernorm.weight"), vec![h]);
            add(format!("{p}.self_attn.q_proj.weight"), vec![q_w, h]);
            add(format!("{p}.self_attn.k_proj.weight"), vec![kv_w, h]);
            add(format!("{p}.self_attn.v_proj.weight"), vec![kv_w, h]);
            add(format!("{p}.self_attn.o_proj.weight"), vec![h, q_w]);
            add(format!("{p}.self_attn.q_norm.weight"), vec![cfg.head_dim]);
            add(format!("{p}.self_attn.k_norm.weight"), vec![cfg.head_dim]);
            add(format!("{p}.attention_conv.base_kernel"), vec![2, cfg.conv_kernel_size, h]);
            add(format!("{p}.attention_conv.kernel_projection.weight"), vec![conv_out, h]);
            add(format!("{p}.mlp.gate_proj.weight"), vec![cfg.intermediate_size, h]);
            add(format!("{p}.mlp.up_proj.weight"), vec![cfg.intermediate_size, h]);
            add(format!("{p}.mlp.down_proj.weight"), vec![h, cfg.intermediate_size]);
            add(format!("{p}.mlp_conv.base_kernel"), vec![2, cfg.conv_kernel_size, h]);
            add(format!("{p}.mlp_conv.kernel_projection.weight"), vec![conv_out, h]);
        }
        let entries: Vec<(&str, &[usize], &[u8])> =
            owned.iter().map(|(n, s, b)| (n.as_str(), s.as_slice(), b.as_slice())).collect();
        write_bf16_safetensors(&dir.join("model.safetensors"), &entries);
        cfg
    }

    #[test]
    fn config_rejects_unsupported_fields_and_maps_tap_layers_with_plus_one() {
        let target = tiny_target_cfg();
        let dir = TempDir::new();
        let cfg = write_tiny_dflash2(dir.path(), &target);
        assert_eq!(cfg.target_layer_ids, vec![0, 2]);
        assert_eq!(cfg.tap_layers, vec![1, 3]);
        assert_eq!(cfg.max_proposals(), 3);

        // Mutating an unsupported field (use_gemma_norm = true) must be refused.
        let mut json: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("config.json")).unwrap()).unwrap();
        json["use_gemma_norm"] = Value::Bool(true);
        std::fs::write(dir.path().join("config.json"), json.to_string()).unwrap();
        assert!(matches!(load_dflash2_config(dir.path(), &target), Err(ModelError::Unsupported(_))));

        // Out-of-range target_layer_id (layer_id + 1 >= num_hidden_layers) must be refused.
        json["use_gemma_norm"] = Value::Bool(false);
        json["dflash_config"]["target_layer_ids"] = serde_json::json!([target.num_hidden_layers - 1]);
        std::fs::write(dir.path().join("config.json"), json.to_string()).unwrap();
        assert!(matches!(load_dflash2_config(dir.path(), &target), Err(ModelError::Unsupported(_))));
    }

    #[test]
    fn cpu_dflash2_drafter_runs_ingests_snapshots_and_proposes_valid_tokens() {
        let target = tiny_target_cfg();
        let dir = TempDir::new();
        let cfg = write_tiny_dflash2(dir.path(), &target);
        let weights = Weights::open_dir(dir.path()).unwrap();
        let embed = bf16_bytes(cfg.vocab_size * cfg.hidden_size, 100);
        let unembed = bf16_bytes(cfg.vocab_size * cfg.hidden_size, 200);
        let mut drafter = CpuDFlash2Drafter::new(cfg.clone(), &weights, &embed, &unembed).unwrap();

        let tapped: Vec<f32> =
            (0..5 * cfg.target_layer_ids.len() * cfg.hidden_size).map(|i| (i % 17) as f32 * 0.05).collect();
        drafter.ingest_context(&tapped, 0, 5).unwrap();
        let snap = drafter.snapshot().unwrap();
        let proposals1 = drafter.draft(7, 5, 3).unwrap();
        assert_eq!(proposals1.len(), 3);
        assert!(proposals1.iter().all(|&t| (t as usize) < cfg.vocab_size));

        // Corrupt state by advancing further, restore snapshot, and confirm identical proposals.
        let more: Vec<f32> = vec![0.3f32; 2 * cfg.target_layer_ids.len() * cfg.hidden_size];
        drafter.ingest_context(&more, 5, 2).unwrap();
        drafter.restore(&snap).unwrap();
        let proposals2 = drafter.draft(7, 5, 3).unwrap();
        assert_eq!(proposals1, proposals2);

        // Zero penalty matches unpenalized draft; heavily penalizing the top proposed token moves
        // slot 0 away from that token.
        let mut seen = vec![0u64; cfg.vocab_size.div_ceil(64)];
        let first = proposals1[0] as usize;
        seen[first >> 6] |= 1u64 << (first & 63);
        let zero = PresencePenalty { penalty: 0.0, seen_bits: &seen, reset_on: None };
        assert_eq!(drafter.draft_with_penalty(7, 5, 3, Some(zero)).unwrap(), proposals1);
        let strong = PresencePenalty { penalty: 50.0, seen_bits: &seen, reset_on: None };
        let penalized = drafter.draft_with_penalty(7, 5, 3, Some(strong)).unwrap();
        assert_ne!(penalized[0], proposals1[0], "heavy presence_penalty must steer draft slot 0 away from seen token");
    }

    #[test]
    fn cpu_qwen4_with_dflash2_matches_greedy_and_snapshots_losslessly() {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
        let target_cfg = load_config(&fixture).unwrap();
        let target_weights = Weights::open_dir(&fixture).unwrap();
        let draft_dir = TempDir::new();
        let draft_cfg = write_tiny_dflash2(draft_dir.path(), &target_cfg);
        let draft_weights = Weights::open_dir(draft_dir.path()).unwrap();
        let embed = target_weights.bytes("model.language_model.embed_tokens.weight").unwrap();
        let unembed = target_weights.bytes("lm_head.weight").unwrap();

        let prompt = vec![1u32, 4, 7, 2];
        let greedy = |scores: &[f32]| -> u32 {
            scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
        };

        let mut plain = crate::qwen4::Qwen4Cpu::new(target_cfg.clone(), &target_weights, 64).unwrap();
        plain.feed(&prompt, 0).unwrap();
        let mut plain_text = prompt.clone();
        plain.continue_drafted(&mut plain_text, 10, u32::MAX, 0, &mut |s| greedy(s), &mut |_| true).unwrap();

        let drafter = CpuDFlash2Drafter::new(draft_cfg, &draft_weights, embed, unembed).unwrap();
        let mut drafted = crate::qwen4::Qwen4Cpu::new(target_cfg, &target_weights, 64).unwrap();
        drafted.set_dflash(Some(Box::new(drafter))).unwrap();
        assert!(drafted.has_dflash());
        drafted.feed(&prompt[..2], 0).unwrap();
        let snap = drafted.snapshot().unwrap();
        drafted.feed(&prompt[2..], 2).unwrap();
        let mut drafted_text = prompt.clone();
        let stats =
            drafted.continue_drafted(&mut drafted_text, 10, u32::MAX, 3, &mut |s| greedy(s), &mut |_| true).unwrap();
        assert_eq!(drafted_text, plain_text, "DFlash2 speculative decoding must match greedy token for token");
        assert!(stats.drafted > 0, "DFlash2 must propose draft tokens");

        // Restore the mid-prompt snapshot, feed the remaining turn tokens, and confirm identical generation.
        drafted.restore(&snap).unwrap();
        drafted.feed(&prompt[2..], 2).unwrap();
        let mut restored_text = prompt.clone();
        drafted.continue_drafted(&mut restored_text, 10, u32::MAX, 3, &mut |s| greedy(s), &mut |_| true).unwrap();
        assert_eq!(restored_text, plain_text, "restored DFlash2 snapshot must reproduce identical output");
    }
}

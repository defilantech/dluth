//! Configuration and strict weight validation for Mistral 5 Nano / NemoChonk (`params.json`).
//!
//! NemoChonk (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) is a 72-sublayer hybrid decoder:
//! - Gated DeltaProduct (GDP) linear attention (`M`) with depthwise short convolutions,
//!   Householder rank-3 state transitions, softplus decay, and Mamba2 output gating;
//! - DeepSeek Sparse Attention (DSA) MQA (`*`, 16Q / 1KV, NoPE, top-k 2048 indexer);
//! - Dense squared-ReLU FFNs (`-`, tanh-clamped) and Shortcut MoE (`E`, 512 routed experts,
//!   top-10 normalized sigmoid + score bias, latent bottleneck 768 + shared expert);
//! - 3-stream Wide Residual connections across sublayers and a final readout;
//! - Optional 1-layer MoE MTP draft stack (`mtp_layers.0.*`, depth 3) and 30-layer ViT
//!   (`vision_encoder.*` + `patch_merger.*` + `vision_language_adapter.*`).
//!
//! Because `shortcut_moe_pos1` is enabled, each `E` sublayer immediately following an `M` or
//! `*` attention sublayer shares the checkpoint prefix `layers.{i}.*` with that preceding
//! attention sublayer, leaving `layers.{i + 1}.*` with no tensors on disk.
//!
//! The loader refuses any field value the engine does not implement.

use crate::error::ModelError;
use crate::weights::Weights;
use dluth_core::DType::{self, BF16, F32, U8};
use serde::Deserialize;
use serde_json::Value;
use std::path::Path;

/// Stored weight format of a NemoChonk checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkWeightFormat {
    /// Unquantized BF16 checkpoint (no `quantization` or `PackMxfp4RoutedExperts`; e.g. tiny fixtures).
    Bf16,
    /// Released mixed-precision checkpoint: BF16 dense/attention/shared linears accompanied by
    /// `1x32` UE8M0 `F32` `qscale_weight` tensors, and packed `1x32` UE8M0 MXFP4 (`U8` packed
    /// E2M1 + `U8` UE8M0 `weight_scale`) routed experts.
    Fp8Mxfp4,
}

/// Checkpoint block layout derived from `hybrid_layer_pattern`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NemoChonkBlockKind {
    /// Standalone Gated DeltaProduct linear attention (`M` not followed by `E`).
    GdpOnly,
    /// Standalone DeepSeek Sparse Attention MQA (`*` not followed by `E`).
    DsaOnly,
    /// Standalone dense squared-ReLU FFN (`-`).
    DenseFfn,
    /// Paired GDP linear attention + Shortcut MoE stored together under `layers.{layer_idx}.*`.
    GdpMoe,
    /// Paired DSA sparse MQA + Shortcut MoE stored together under `layers.{layer_idx}.*`.
    DsaMoe,
}

/// One checkpoint layer group under `layers.{layer_idx}.*`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkBlock {
    /// Index in `hybrid_layer_pattern` and the `layers.{layer_idx}.*` tensor prefix.
    pub layer_idx: usize,
    pub kind: NemoChonkBlockKind,
}

impl NemoChonkBlock {
    pub fn has_gdp(self) -> bool {
        matches!(self.kind, NemoChonkBlockKind::GdpOnly | NemoChonkBlockKind::GdpMoe)
    }

    pub fn has_dsa(self) -> bool {
        matches!(self.kind, NemoChonkBlockKind::DsaOnly | NemoChonkBlockKind::DsaMoe)
    }

    pub fn has_dense_ffn(self) -> bool {
        matches!(self.kind, NemoChonkBlockKind::DenseFfn)
    }

    pub fn has_moe(self) -> bool {
        matches!(self.kind, NemoChonkBlockKind::GdpMoe | NemoChonkBlockKind::DsaMoe)
    }
}

/// Gated DeltaProduct (GDP) linear attention parameters (`gdp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkGdpConfig {
    pub n_qk_heads: usize,
    pub n_v_heads: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub conv_kernel_size: usize,
    pub num_householder: usize,
}

impl NemoChonkGdpConfig {
    pub fn q_dim(&self) -> usize {
        self.n_qk_heads * self.qk_head_dim
    }

    pub fn k_dim(&self) -> usize {
        self.q_dim() * self.num_householder
    }

    pub fn o_dim(&self) -> usize {
        self.n_v_heads * self.v_head_dim
    }

    pub fn v_dim(&self) -> usize {
        self.o_dim() * self.num_householder
    }

    pub fn beta_dim(&self) -> usize {
        self.n_v_heads * self.num_householder
    }
}

/// DeepSeek Sparse Attention (DSA) indexer parameters (`dsa` and `mtp.dsa`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NemoChonkDsaConfig {
    pub topk: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub norm_eps: f32,
    pub fp8_indexer: bool,
    pub fp8_kv_cache: bool,
}

impl NemoChonkDsaConfig {
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
}

/// Shortcut MoE parameters (`moe`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NemoChonkMoeConfig {
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub expert_hidden_dim: usize,
    pub num_shared_experts: usize,
    pub expert_latent_dim: usize,
}

/// Wide Residual parameters (`residual.wide_residual`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NemoChonkWideResidualConfig {
    pub num_residuals: usize,
    pub write_init_scale: f32,
    pub retention_init: f32,
    pub retention_max_forget: f32,
}

/// Block quantization parameters (`quantization`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NemoChonkQuantConfig {
    pub block_size_out: usize,
    pub block_size_in: usize,
    pub quantize_attn_projections: bool,
    pub quantize_indexer_q_projection: bool,
}

/// Multi-token prediction head parameters (`mtp`), when present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NemoChonkMtpConfig {
    pub n_layers: usize,
    pub depth: usize,
    pub dsa: NemoChonkDsaConfig,
}

/// Vision encoder parameters (`vision_encoder`), when present.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NemoChonkVisionConfig {
    pub image_token_id: u32,
    pub image_break_token_id: u32,
    pub image_end_token_id: u32,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub spatial_merge_size: usize,
    pub hidden_size: usize,
    pub num_channels: usize,
    pub image_size: usize,
    pub max_image_size: usize,
    pub patch_size: usize,
    pub rope_theta: f32,
}

impl NemoChonkVisionConfig {
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_attention_heads
    }

    pub fn merged_dim(&self) -> usize {
        self.hidden_size * self.spatial_merge_size * self.spatial_merge_size
    }
}

/// Validated configuration of a NemoChonk checkpoint (`params.json`).
#[derive(Clone, Debug, PartialEq)]
pub struct NemoChonkConfig {
    pub weight_format: NemoChonkWeightFormat,
    pub dim: usize,
    pub n_layers: usize,
    pub head_dim: usize,
    pub hidden_dim: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub squared_relu_tanh_clamp_scale: f32,
    pub hybrid_layer_pattern: String,
    pub blocks: Vec<NemoChonkBlock>,
    pub gdp: NemoChonkGdpConfig,
    pub dsa: NemoChonkDsaConfig,
    pub moe: NemoChonkMoeConfig,
    pub wide_residual: NemoChonkWideResidualConfig,
    pub quant: Option<NemoChonkQuantConfig>,
    pub mtp: Option<NemoChonkMtpConfig>,
    pub vision: Option<NemoChonkVisionConfig>,
}

impl NemoChonkConfig {
    pub fn attn_q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    pub fn attn_kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    pub fn dsa_layer_indices(&self) -> Vec<usize> {
        self.blocks.iter().filter(|b| b.has_dsa()).map(|b| b.layer_idx).collect()
    }

    pub fn gdp_layer_indices(&self) -> Vec<usize> {
        self.blocks.iter().filter(|b| b.has_gdp()).map(|b| b.layer_idx).collect()
    }

    pub fn moe_layer_indices(&self) -> Vec<usize> {
        self.blocks.iter().filter(|b| b.has_moe()).map(|b| b.layer_idx).collect()
    }

    pub fn dense_ffn_layer_indices(&self) -> Vec<usize> {
        self.blocks.iter().filter(|b| b.has_dense_ffn()).map(|b| b.layer_idx).collect()
    }
}

#[derive(Deserialize)]
struct RawDsaConfig {
    topk: usize,
    n_heads: usize,
    head_dim: usize,
    rope_head_dim: usize,
    match_nope: bool,
    ssmax_scaling: bool,
    norm_eps: f32,
    #[serde(default)]
    sharing: Option<String>,
    fp8_indexer: bool,
    fp8_kv_cache: bool,
}

#[derive(Deserialize)]
struct RawMoeConfig {
    expert_parallel: usize,
    expert_model_parallel: usize,
    route_every_n: usize,
    first_k_dense_replace: usize,
    num_experts: usize,
    num_experts_per_tok: usize,
    num_expert_groups: usize,
    num_expert_groups_per_tok: usize,
    routed_scale: f32,
    expert_hidden_dim: usize,
    num_shared_experts: usize,
    expert_latent_dim: usize,
    expert_latent_rms_norm: bool,
    shortcut_moe_pos1: bool,
    #[serde(default)]
    experts_fake_quant: Option<String>,
    renorm_strategy: String,
    use_load_balancing_bias: bool,
    router_bias_space: String,
}

#[derive(Deserialize)]
struct RawGdpDecay {
    activation: String,
    #[serde(default)]
    lower_bound: Option<f32>,
}

#[derive(Deserialize)]
struct RawGdpConfig {
    n_qk_heads: usize,
    n_v_heads: usize,
    qk_head_dim: usize,
    v_head_dim: usize,
    conv_kernel_size: usize,
    output_gate: String,
    decay: RawGdpDecay,
    num_householder: usize,
}

#[derive(Deserialize)]
struct RawWideRetention {
    init: f32,
    max_forget: f32,
}

#[derive(Deserialize)]
struct RawWideResidual {
    num_residuals: usize,
    wide_embedding: bool,
    write_init_scale: f32,
    retention: RawWideRetention,
}

#[derive(Deserialize)]
struct RawResidualConfig {
    #[serde(default)]
    residual_discount: Option<Value>,
    wide_residual: RawWideResidual,
}

#[derive(Deserialize)]
struct RawQuantConfig {
    qscheme_act: String,
    qformat_weight: String,
    qdynamic_act: bool,
    qscheme_weight: String,
    use_ue8m0_for_qscales: bool,
    block_size_out: usize,
    block_size_in: usize,
    quantize_kv_a: bool,
    qformat_act: String,
    quantize_attn_projections: bool,
    quantize_indexer_q_projection: bool,
}

#[derive(Deserialize)]
struct RawConverted {
    #[serde(rename = "PackMxfp4RoutedExperts", default)]
    pack_mxfp4_routed_experts: bool,
}

#[derive(Deserialize)]
struct RawMtpConfig {
    n_layers: usize,
    depth: usize,
    #[serde(default)]
    ragged_attention: Option<Value>,
    target_activation_layers: String,
    norm_strategy: String,
    #[serde(default)]
    dspark: Option<Value>,
    is_moe: bool,
    nope: String,
    shortcut_moe: bool,
    dsa: RawDsaConfig,
}

#[derive(Deserialize)]
struct RawVisionConfig {
    image_token_id: u32,
    image_break_token_id: u32,
    image_end_token_id: u32,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    mm_projector_id: String,
    spatial_merge_size: usize,
    hidden_size: usize,
    num_channels: usize,
    image_size: usize,
    max_image_size: usize,
    patch_size: usize,
    rope_theta: f32,
    add_pre_mm_projector_layer_norm: bool,
    adapter_bias: bool,
    projector_gelu_tanh_approximate: bool,
}

#[derive(Deserialize)]
struct RawParams {
    dim: usize,
    n_layers: usize,
    head_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    rope_theta: f32,
    norm_eps: f32,
    vocab_size: usize,
    tied_embeddings: bool,
    max_position_embeddings: usize,
    #[serde(default)]
    ragged_attention: Option<Value>,
    nope: String,
    #[serde(default)]
    softmax_tanh_gating: Option<Value>,
    #[serde(default)]
    llama_4_scaling: Option<Value>,
    #[serde(default)]
    q_lora_rank: Option<usize>,
    #[serde(default)]
    qk_rope_head_dim: Option<usize>,
    #[serde(default)]
    qk_nope_head_dim: Option<usize>,
    #[serde(default)]
    kv_lora_rank: Option<usize>,
    #[serde(default)]
    v_head_dim: Option<usize>,
    #[serde(default)]
    ssmax_scaling: bool,
    #[serde(default)]
    lerope: bool,
    dsa: RawDsaConfig,
    #[serde(default)]
    yarn: Option<Value>,
    #[serde(default)]
    kv_sharing: Option<Value>,
    moe: RawMoeConfig,
    #[serde(default)]
    vision_encoder: Option<RawVisionConfig>,
    #[serde(default)]
    mtp: Option<RawMtpConfig>,
    hybrid_layer_pattern: String,
    layer_naming_convention: String,
    ffn_type: String,
    squared_relu_tanh_clamp_scale: f32,
    unemb_logits_in_fp32: bool,
    gdp: RawGdpConfig,
    residual: RawResidualConfig,
    #[serde(default)]
    quantization: Option<RawQuantConfig>,
    #[serde(default)]
    converted: Option<RawConverted>,
}

fn unsupported(msg: impl Into<String>) -> ModelError {
    ModelError::Unsupported(format!("params.json: {}", msg.into()))
}

fn check_pos(name: &str, v: usize) -> Result<(), ModelError> {
    if v == 0 {
        return Err(unsupported(format!("{name} must be > 0")));
    }
    Ok(())
}

fn check_pos_f32(name: &str, v: f32) -> Result<(), ModelError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(unsupported(format!("{name} must be finite and > 0, got {v}")));
    }
    Ok(())
}

fn check_absent<T: std::fmt::Debug>(name: &str, v: &Option<T>) -> Result<(), ModelError> {
    if let Some(val) = v {
        return Err(unsupported(format!("{name} is not supported (got {val:?})")));
    }
    Ok(())
}

fn parse_hybrid_pattern(pattern: &str, n_layers: usize) -> Result<Vec<NemoChonkBlock>, ModelError> {
    let bytes = pattern.as_bytes();
    if bytes.len() != n_layers {
        return Err(unsupported(format!(
            "hybrid_layer_pattern length is {}, expected n_layers={n_layers}",
            bytes.len()
        )));
    }
    let mut blocks = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'M' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'E' {
                    blocks.push(NemoChonkBlock { layer_idx: i, kind: NemoChonkBlockKind::GdpMoe });
                    i += 2;
                } else {
                    blocks.push(NemoChonkBlock { layer_idx: i, kind: NemoChonkBlockKind::GdpOnly });
                    i += 1;
                }
            }
            b'*' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'E' {
                    blocks.push(NemoChonkBlock { layer_idx: i, kind: NemoChonkBlockKind::DsaMoe });
                    i += 2;
                } else {
                    blocks.push(NemoChonkBlock { layer_idx: i, kind: NemoChonkBlockKind::DsaOnly });
                    i += 1;
                }
            }
            b'-' => {
                blocks.push(NemoChonkBlock { layer_idx: i, kind: NemoChonkBlockKind::DenseFfn });
                i += 1;
            }
            b'E' => {
                return Err(unsupported(format!(
                    "hybrid_layer_pattern has unpaired 'E' at index {i}; shortcut MoE must follow 'M' or '*'"
                )));
            }
            other => {
                return Err(unsupported(format!(
                    "hybrid_layer_pattern has unsupported layer marker {:?} at index {i}",
                    other as char
                )));
            }
        }
    }
    Ok(blocks)
}

fn validate_dsa(raw: &RawDsaConfig, scope: &str, pattern: Option<&str>) -> Result<NemoChonkDsaConfig, ModelError> {
    check_pos(&format!("{scope}.topk"), raw.topk)?;
    check_pos(&format!("{scope}.n_heads"), raw.n_heads)?;
    check_pos(&format!("{scope}.head_dim"), raw.head_dim)?;
    check_pos_f32(&format!("{scope}.norm_eps"), raw.norm_eps)?;
    if raw.rope_head_dim != 0 {
        return Err(unsupported(format!("{scope}.rope_head_dim is {}, only 0 (NoPE) is supported", raw.rope_head_dim)));
    }
    if !raw.match_nope {
        return Err(unsupported(format!("{scope}.match_nope must be true")));
    }
    if raw.ssmax_scaling {
        return Err(unsupported(format!("{scope}.ssmax_scaling is not supported")));
    }
    match (pattern, &raw.sharing) {
        (Some(pat), Some(sharing)) => {
            let entries: Vec<&str> = sharing.split(',').collect();
            if entries.len() != pat.len() {
                return Err(unsupported(format!(
                    "{scope}.sharing has {} entries, expected {}",
                    entries.len(),
                    pat.len()
                )));
            }
            for (i, (entry, ch)) in entries.iter().zip(pat.bytes()).enumerate() {
                let expected = if ch == b'*' { "full" } else { "off" };
                if *entry != expected {
                    return Err(unsupported(format!(
                        "{scope}.sharing[{i}] is {entry:?}, expected {expected:?} for pattern marker {:?}",
                        ch as char
                    )));
                }
            }
        }
        (Some(_), None) => {
            return Err(unsupported(format!("{scope}.sharing is required on the main model")));
        }
        (None, Some(s)) => {
            return Err(unsupported(format!("{scope}.sharing must be null, got {s:?}")));
        }
        (None, None) => {}
    }
    Ok(NemoChonkDsaConfig {
        topk: raw.topk,
        n_heads: raw.n_heads,
        head_dim: raw.head_dim,
        norm_eps: raw.norm_eps,
        fp8_indexer: raw.fp8_indexer,
        fp8_kv_cache: raw.fp8_kv_cache,
    })
}

/// Loads and strictly validates `params.json` from `dir`.
pub fn load_config(dir: &Path) -> Result<NemoChonkConfig, ModelError> {
    let path = dir.join("params.json");
    let bytes = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    let raw: RawParams = serde_json::from_slice(&bytes).map_err(|e| ModelError::Format(format!("params.json: {e}")))?;

    check_pos("dim", raw.dim)?;
    check_pos("n_layers", raw.n_layers)?;
    check_pos("head_dim", raw.head_dim)?;
    check_pos("hidden_dim", raw.hidden_dim)?;
    check_pos("n_heads", raw.n_heads)?;
    check_pos("n_kv_heads", raw.n_kv_heads)?;
    if !raw.n_heads.is_multiple_of(raw.n_kv_heads) {
        return Err(unsupported(format!("n_heads={} is not a multiple of n_kv_heads={}", raw.n_heads, raw.n_kv_heads)));
    }
    check_pos_f32("rope_theta", raw.rope_theta)?;
    check_pos_f32("norm_eps", raw.norm_eps)?;
    check_pos("vocab_size", raw.vocab_size)?;
    check_pos("max_position_embeddings", raw.max_position_embeddings)?;
    if raw.tied_embeddings {
        return Err(unsupported("tied_embeddings=true is not supported"));
    }
    check_absent("ragged_attention", &raw.ragged_attention)?;
    if raw.nope != "nope" {
        return Err(unsupported(format!("nope is {:?}, only \"nope\" is supported", raw.nope)));
    }
    check_absent("softmax_tanh_gating", &raw.softmax_tanh_gating)?;
    check_absent("llama_4_scaling", &raw.llama_4_scaling)?;
    check_absent("q_lora_rank", &raw.q_lora_rank)?;
    check_absent("qk_rope_head_dim", &raw.qk_rope_head_dim)?;
    check_absent("qk_nope_head_dim", &raw.qk_nope_head_dim)?;
    check_absent("kv_lora_rank", &raw.kv_lora_rank)?;
    check_absent("v_head_dim", &raw.v_head_dim)?;
    if raw.ssmax_scaling {
        return Err(unsupported("ssmax_scaling=true is not supported"));
    }
    if raw.lerope {
        return Err(unsupported("lerope=true is not supported"));
    }
    check_absent("yarn", &raw.yarn)?;
    check_absent("kv_sharing", &raw.kv_sharing)?;

    if raw.layer_naming_convention != "megatron" {
        return Err(unsupported(format!(
            "layer_naming_convention is {:?}, only \"megatron\" is supported",
            raw.layer_naming_convention
        )));
    }
    if raw.ffn_type != "squared_relu" {
        return Err(unsupported(format!("ffn_type is {:?}, only \"squared_relu\" is supported", raw.ffn_type)));
    }
    check_pos_f32("squared_relu_tanh_clamp_scale", raw.squared_relu_tanh_clamp_scale)?;
    if !raw.unemb_logits_in_fp32 {
        return Err(unsupported("unemb_logits_in_fp32 must be true"));
    }

    let blocks = parse_hybrid_pattern(&raw.hybrid_layer_pattern, raw.n_layers)?;
    let dsa = validate_dsa(&raw.dsa, "dsa", Some(&raw.hybrid_layer_pattern))?;

    // GDP
    check_pos("gdp.n_qk_heads", raw.gdp.n_qk_heads)?;
    check_pos("gdp.n_v_heads", raw.gdp.n_v_heads)?;
    check_pos("gdp.qk_head_dim", raw.gdp.qk_head_dim)?;
    check_pos("gdp.v_head_dim", raw.gdp.v_head_dim)?;
    check_pos("gdp.conv_kernel_size", raw.gdp.conv_kernel_size)?;
    check_pos("gdp.num_householder", raw.gdp.num_householder)?;
    if raw.gdp.output_gate != "mamba2" {
        return Err(unsupported(format!("gdp.output_gate is {:?}, only \"mamba2\" is supported", raw.gdp.output_gate)));
    }
    if raw.gdp.decay.activation != "softplus" {
        return Err(unsupported(format!(
            "gdp.decay.activation is {:?}, only \"softplus\" is supported",
            raw.gdp.decay.activation
        )));
    }
    check_absent("gdp.decay.lower_bound", &raw.gdp.decay.lower_bound)?;
    let gdp = NemoChonkGdpConfig {
        n_qk_heads: raw.gdp.n_qk_heads,
        n_v_heads: raw.gdp.n_v_heads,
        qk_head_dim: raw.gdp.qk_head_dim,
        v_head_dim: raw.gdp.v_head_dim,
        conv_kernel_size: raw.gdp.conv_kernel_size,
        num_householder: raw.gdp.num_householder,
    };

    // MoE
    if raw.moe.expert_parallel != 1 || raw.moe.expert_model_parallel != 1 {
        return Err(unsupported(format!(
            "moe expert_parallel={} / expert_model_parallel={}; only 1 is supported",
            raw.moe.expert_parallel, raw.moe.expert_model_parallel
        )));
    }
    if raw.moe.route_every_n != 1 {
        return Err(unsupported(format!("moe.route_every_n is {}, only 1 is supported", raw.moe.route_every_n)));
    }
    if raw.moe.first_k_dense_replace != 0 {
        return Err(unsupported(format!(
            "moe.first_k_dense_replace is {}, only 0 is supported",
            raw.moe.first_k_dense_replace
        )));
    }
    check_pos("moe.num_experts", raw.moe.num_experts)?;
    if raw.moe.num_experts_per_tok == 0 || raw.moe.num_experts_per_tok > raw.moe.num_experts {
        return Err(unsupported(format!(
            "moe.num_experts_per_tok={} must be in 1..={}",
            raw.moe.num_experts_per_tok, raw.moe.num_experts
        )));
    }
    if raw.moe.num_expert_groups != 1 || raw.moe.num_expert_groups_per_tok != 1 {
        return Err(unsupported(format!(
            "moe grouped routing ({}/{}) is not supported",
            raw.moe.num_expert_groups, raw.moe.num_expert_groups_per_tok
        )));
    }
    check_pos_f32("moe.routed_scale", raw.moe.routed_scale)?;
    check_pos("moe.expert_hidden_dim", raw.moe.expert_hidden_dim)?;
    if raw.moe.num_shared_experts != 1 {
        return Err(unsupported(format!(
            "moe.num_shared_experts is {}, only 1 is supported",
            raw.moe.num_shared_experts
        )));
    }
    check_pos("moe.expert_latent_dim", raw.moe.expert_latent_dim)?;
    if !raw.moe.expert_latent_rms_norm {
        return Err(unsupported("moe.expert_latent_rms_norm must be true"));
    }
    if !raw.moe.shortcut_moe_pos1 {
        return Err(unsupported("moe.shortcut_moe_pos1 must be true"));
    }
    if raw.moe.renorm_strategy != "NORMALIZED_SIGMOID" {
        return Err(unsupported(format!(
            "moe.renorm_strategy is {:?}, only \"NORMALIZED_SIGMOID\" is supported",
            raw.moe.renorm_strategy
        )));
    }
    if !raw.moe.use_load_balancing_bias {
        return Err(unsupported("moe.use_load_balancing_bias must be true"));
    }
    if raw.moe.router_bias_space != "score" {
        return Err(unsupported(format!(
            "moe.router_bias_space is {:?}, only \"score\" is supported",
            raw.moe.router_bias_space
        )));
    }
    let moe = NemoChonkMoeConfig {
        num_experts: raw.moe.num_experts,
        num_experts_per_tok: raw.moe.num_experts_per_tok,
        routed_scale: raw.moe.routed_scale,
        expert_hidden_dim: raw.moe.expert_hidden_dim,
        num_shared_experts: raw.moe.num_shared_experts,
        expert_latent_dim: raw.moe.expert_latent_dim,
    };

    // Wide residual
    check_absent("residual.residual_discount", &raw.residual.residual_discount)?;
    let wr = &raw.residual.wide_residual;
    check_pos("residual.wide_residual.num_residuals", wr.num_residuals)?;
    if wr.wide_embedding {
        return Err(unsupported("residual.wide_residual.wide_embedding=true is not supported"));
    }
    check_pos_f32("residual.wide_residual.write_init_scale", wr.write_init_scale)?;
    if !wr.retention.init.is_finite() || wr.retention.init <= 0.0 || wr.retention.init >= 1.0 {
        return Err(unsupported(format!(
            "residual.wide_residual.retention.init must be in (0, 1), got {}",
            wr.retention.init
        )));
    }
    if !wr.retention.max_forget.is_finite() || wr.retention.max_forget <= 0.0 || wr.retention.max_forget > 1.0 {
        return Err(unsupported(format!(
            "residual.wide_residual.retention.max_forget must be in (0, 1], got {}",
            wr.retention.max_forget
        )));
    }
    let wide_residual = NemoChonkWideResidualConfig {
        num_residuals: wr.num_residuals,
        write_init_scale: wr.write_init_scale,
        retention_init: wr.retention.init,
        retention_max_forget: wr.retention.max_forget,
    };

    // Quantization & packed MXFP4 experts
    let packed_mxfp4 = raw.converted.as_ref().is_some_and(|c| c.pack_mxfp4_routed_experts);
    let (weight_format, quant) = match raw.quantization {
        None => {
            if raw.moe.experts_fake_quant.is_some() || packed_mxfp4 {
                return Err(unsupported(
                    "quantization is absent but moe.experts_fake_quant or converted.PackMxfp4RoutedExperts is set",
                ));
            }
            (NemoChonkWeightFormat::Bf16, None)
        }
        Some(q) => {
            if q.qscheme_act != "BLOCK" || q.qformat_act != "fp8_e4m3" || !q.qdynamic_act {
                return Err(unsupported(format!(
                    "quantization activation ({}/{}/dynamic={}) is not supported; expected BLOCK/fp8_e4m3/dynamic=true",
                    q.qscheme_act, q.qformat_act, q.qdynamic_act
                )));
            }
            if q.qscheme_weight != "BLOCK" || q.qformat_weight != "fp8_e4m3" || !q.use_ue8m0_for_qscales {
                return Err(unsupported(format!(
                    "quantization weight ({}/{}/ue8m0={}) is not supported; expected BLOCK/fp8_e4m3/ue8m0=true",
                    q.qscheme_weight, q.qformat_weight, q.use_ue8m0_for_qscales
                )));
            }
            if q.block_size_out != 1 || q.block_size_in != 32 {
                return Err(unsupported(format!(
                    "quantization block size ({}, {}) is not supported; expected (1, 32)",
                    q.block_size_out, q.block_size_in
                )));
            }
            if q.quantize_kv_a {
                return Err(unsupported("quantization.quantize_kv_a=true is not supported"));
            }
            if !q.quantize_attn_projections {
                return Err(unsupported("quantization.quantize_attn_projections must be true"));
            }
            if !q.quantize_indexer_q_projection {
                return Err(unsupported("quantization.quantize_indexer_q_projection must be true"));
            }
            if raw.moe.experts_fake_quant.as_deref() != Some("mxfp4") {
                return Err(unsupported(format!(
                    "moe.experts_fake_quant is {:?}, expected \"mxfp4\" with quantization",
                    raw.moe.experts_fake_quant
                )));
            }
            if !packed_mxfp4 {
                return Err(unsupported("converted.PackMxfp4RoutedExperts must be true for quantized checkpoints"));
            }
            let bs = q.block_size_in;
            for (name, val) in [
                ("dim", raw.dim),
                ("hidden_dim", raw.hidden_dim),
                ("n_heads*head_dim", raw.n_heads * raw.head_dim),
                ("moe.expert_hidden_dim", moe.expert_hidden_dim),
                ("moe.expert_latent_dim", moe.expert_latent_dim),
            ] {
                if !val.is_multiple_of(bs) {
                    return Err(unsupported(format!("{name}={val} must be a multiple of block_size_in={bs}")));
                }
            }
            (
                NemoChonkWeightFormat::Fp8Mxfp4,
                Some(NemoChonkQuantConfig {
                    block_size_out: q.block_size_out,
                    block_size_in: q.block_size_in,
                    quantize_attn_projections: q.quantize_attn_projections,
                    quantize_indexer_q_projection: q.quantize_indexer_q_projection,
                }),
            )
        }
    };

    // Optional MTP
    let mtp = match raw.mtp {
        None => None,
        Some(m) => {
            check_pos("mtp.n_layers", m.n_layers)?;
            check_pos("mtp.depth", m.depth)?;
            check_absent("mtp.ragged_attention", &m.ragged_attention)?;
            if m.target_activation_layers != "-1" {
                return Err(unsupported(format!(
                    "mtp.target_activation_layers is {:?}, only \"-1\" is supported",
                    m.target_activation_layers
                )));
            }
            if m.norm_strategy != "megatron" {
                return Err(unsupported(format!(
                    "mtp.norm_strategy is {:?}, only \"megatron\" is supported",
                    m.norm_strategy
                )));
            }
            check_absent("mtp.dspark", &m.dspark)?;
            if !m.is_moe {
                return Err(unsupported("mtp.is_moe must be true"));
            }
            if m.nope != "nope" {
                return Err(unsupported(format!("mtp.nope is {:?}, only \"nope\" is supported", m.nope)));
            }
            if !m.shortcut_moe {
                return Err(unsupported("mtp.shortcut_moe must be true"));
            }
            let mtp_dsa = validate_dsa(&m.dsa, "mtp.dsa", None)?;
            Some(NemoChonkMtpConfig { n_layers: m.n_layers, depth: m.depth, dsa: mtp_dsa })
        }
    };

    // Optional vision encoder
    let vision = match raw.vision_encoder {
        None => None,
        Some(v) => {
            check_pos("vision_encoder.intermediate_size", v.intermediate_size)?;
            check_pos("vision_encoder.num_hidden_layers", v.num_hidden_layers)?;
            check_pos("vision_encoder.num_attention_heads", v.num_attention_heads)?;
            check_pos("vision_encoder.spatial_merge_size", v.spatial_merge_size)?;
            check_pos("vision_encoder.hidden_size", v.hidden_size)?;
            check_pos("vision_encoder.num_channels", v.num_channels)?;
            check_pos("vision_encoder.image_size", v.image_size)?;
            check_pos("vision_encoder.max_image_size", v.max_image_size)?;
            check_pos("vision_encoder.patch_size", v.patch_size)?;
            check_pos_f32("vision_encoder.rope_theta", v.rope_theta)?;
            if !v.hidden_size.is_multiple_of(v.num_attention_heads) {
                return Err(unsupported(format!(
                    "vision_encoder.hidden_size={} is not divisible by num_attention_heads={}",
                    v.hidden_size, v.num_attention_heads
                )));
            }
            let tile = v.patch_size * v.spatial_merge_size;
            if !v.image_size.is_multiple_of(tile) || !v.max_image_size.is_multiple_of(tile) {
                return Err(unsupported(format!(
                    "vision_encoder image_size={} / max_image_size={} must be multiples of patch_size*spatial_merge_size={tile}",
                    v.image_size, v.max_image_size
                )));
            }
            if v.max_image_size < v.image_size {
                return Err(unsupported(format!(
                    "vision_encoder.max_image_size={} < image_size={}",
                    v.max_image_size, v.image_size
                )));
            }
            if v.mm_projector_id != "patch_merge" {
                return Err(unsupported(format!(
                    "vision_encoder.mm_projector_id is {:?}, only \"patch_merge\" is supported",
                    v.mm_projector_id
                )));
            }
            if !v.add_pre_mm_projector_layer_norm {
                return Err(unsupported("vision_encoder.add_pre_mm_projector_layer_norm must be true"));
            }
            if v.adapter_bias {
                return Err(unsupported("vision_encoder.adapter_bias=true is not supported"));
            }
            if !v.projector_gelu_tanh_approximate {
                return Err(unsupported("vision_encoder.projector_gelu_tanh_approximate must be true"));
            }
            Some(NemoChonkVisionConfig {
                image_token_id: v.image_token_id,
                image_break_token_id: v.image_break_token_id,
                image_end_token_id: v.image_end_token_id,
                intermediate_size: v.intermediate_size,
                num_hidden_layers: v.num_hidden_layers,
                num_attention_heads: v.num_attention_heads,
                spatial_merge_size: v.spatial_merge_size,
                hidden_size: v.hidden_size,
                num_channels: v.num_channels,
                image_size: v.image_size,
                max_image_size: v.max_image_size,
                patch_size: v.patch_size,
                rope_theta: v.rope_theta,
            })
        }
    };

    Ok(NemoChonkConfig {
        weight_format,
        dim: raw.dim,
        n_layers: raw.n_layers,
        head_dim: raw.head_dim,
        hidden_dim: raw.hidden_dim,
        n_heads: raw.n_heads,
        n_kv_heads: raw.n_kv_heads,
        rope_theta: raw.rope_theta,
        norm_eps: raw.norm_eps,
        vocab_size: raw.vocab_size,
        max_position_embeddings: raw.max_position_embeddings,
        squared_relu_tanh_clamp_scale: raw.squared_relu_tanh_clamp_scale,
        hybrid_layer_pattern: raw.hybrid_layer_pattern,
        blocks,
        gdp,
        dsa,
        moe,
        wide_residual,
        quant,
        mtp,
        vision,
    })
}

fn check_tensor(weights: &Weights, name: &str, dtype: DType, expected: &[usize]) -> Result<(), ModelError> {
    let info = weights.info(name)?;
    if info.dtype != dtype {
        return Err(ModelError::Format(format!("{name}: dtype is {:?}, expected {:?}", info.dtype, dtype)));
    }
    if info.shape != expected {
        return Err(ModelError::Format(format!("{name}: shape is {:?}, expected {expected:?}", info.shape)));
    }
    Ok(())
}

fn check_qlinear(
    weights: &Weights,
    prefix: &str,
    out_dim: usize,
    in_dim: usize,
    cfg: &NemoChonkConfig,
) -> Result<(), ModelError> {
    check_tensor(weights, &format!("{prefix}.weight"), BF16, &[out_dim, in_dim])?;
    if let Some(q) = cfg.quant {
        check_tensor(weights, &format!("{prefix}.qscale_weight"), F32, &[out_dim, in_dim / q.block_size_in])?;
    }
    Ok(())
}

fn check_wide_connection(weights: &Weights, prefix: &str, num_residuals: usize) -> Result<(), ModelError> {
    check_tensor(weights, &format!("{prefix}.reader.read_logit"), BF16, &[num_residuals])?;
    check_tensor(weights, &format!("{prefix}.writer.write_logit"), BF16, &[num_residuals])?;
    check_tensor(weights, &format!("{prefix}.writer.discount.retention_logit"), BF16, &[num_residuals])?;
    Ok(())
}

fn check_gdp_layer(weights: &Weights, prefix: &str, cfg: &NemoChonkConfig) -> Result<(), ModelError> {
    let d = cfg.dim;
    let g = &cfg.gdp;
    check_tensor(weights, &format!("{prefix}.attention_norm.weight"), BF16, &[d])?;
    check_wide_connection(weights, &format!("{prefix}.attention_connection"), cfg.wide_residual.num_residuals)?;
    check_tensor(weights, &format!("{prefix}.attention.wq.weight"), BF16, &[g.q_dim(), d])?;
    check_tensor(weights, &format!("{prefix}.attention.wk.weight"), BF16, &[g.k_dim(), d])?;
    check_tensor(weights, &format!("{prefix}.attention.wv.weight"), BF16, &[g.v_dim(), d])?;
    check_tensor(weights, &format!("{prefix}.attention.wo.weight"), BF16, &[d, g.o_dim()])?;
    check_tensor(weights, &format!("{prefix}.attention.wo_gate.weight"), BF16, &[g.o_dim(), d])?;
    check_tensor(weights, &format!("{prefix}.attention.o_norm.weight"), BF16, &[g.o_dim()])?;
    check_tensor(weights, &format!("{prefix}.attention.q_conv1d.weight"), BF16, &[g.q_dim(), g.conv_kernel_size])?;
    check_tensor(weights, &format!("{prefix}.attention.k_conv1d.weight"), BF16, &[g.k_dim(), g.conv_kernel_size])?;
    check_tensor(weights, &format!("{prefix}.attention.v_conv1d.weight"), BF16, &[g.v_dim(), g.conv_kernel_size])?;
    check_tensor(weights, &format!("{prefix}.attention.w_beta.weight"), BF16, &[g.beta_dim(), d])?;
    check_tensor(weights, &format!("{prefix}.attention.w_decay.weight"), BF16, &[g.n_v_heads, d])?;
    check_tensor(weights, &format!("{prefix}.attention.decay.A_log"), BF16, &[g.n_v_heads])?;
    check_tensor(weights, &format!("{prefix}.attention.decay.dt_bias"), BF16, &[g.n_v_heads])?;
    Ok(())
}

fn check_dsa_layer(
    weights: &Weights,
    prefix: &str,
    cfg: &NemoChonkConfig,
    dsa: &NemoChonkDsaConfig,
    has_wide_conn: bool,
) -> Result<(), ModelError> {
    let d = cfg.dim;
    check_tensor(weights, &format!("{prefix}.attention_norm.weight"), BF16, &[d])?;
    if has_wide_conn {
        check_wide_connection(weights, &format!("{prefix}.attention_connection"), cfg.wide_residual.num_residuals)?;
    }
    check_qlinear(weights, &format!("{prefix}.attention.wq"), cfg.attn_q_dim(), d, cfg)?;
    check_qlinear(weights, &format!("{prefix}.attention.wk"), cfg.attn_kv_dim(), d, cfg)?;
    check_qlinear(weights, &format!("{prefix}.attention.wv"), cfg.attn_kv_dim(), d, cfg)?;
    check_qlinear(weights, &format!("{prefix}.attention.wo"), d, cfg.attn_q_dim(), cfg)?;
    check_tensor(weights, &format!("{prefix}.attention.indexer.q_input_norm.weight"), BF16, &[d])?;
    check_tensor(weights, &format!("{prefix}.attention.indexer.q_input_norm.bias"), BF16, &[d])?;
    check_tensor(weights, &format!("{prefix}.attention.indexer.k_norm.weight"), BF16, &[dsa.head_dim])?;
    check_tensor(weights, &format!("{prefix}.attention.indexer.k_norm.bias"), BF16, &[dsa.head_dim])?;
    check_qlinear(weights, &format!("{prefix}.attention.indexer.wq_b"), dsa.q_dim(), d, cfg)?;
    check_tensor(weights, &format!("{prefix}.attention.indexer.wk.weight"), BF16, &[dsa.head_dim, d])?;
    check_tensor(weights, &format!("{prefix}.attention.indexer.weights_proj.weight"), BF16, &[dsa.n_heads, d])?;
    Ok(())
}

fn check_dense_ffn_layer(weights: &Weights, prefix: &str, cfg: &NemoChonkConfig) -> Result<(), ModelError> {
    let d = cfg.dim;
    check_tensor(weights, &format!("{prefix}.ffn_norm.weight"), BF16, &[d])?;
    check_wide_connection(weights, &format!("{prefix}.ffn_connection"), cfg.wide_residual.num_residuals)?;
    check_qlinear(weights, &format!("{prefix}.ffn.ffn.w1"), cfg.hidden_dim, d, cfg)?;
    check_qlinear(weights, &format!("{prefix}.ffn.ffn.w2"), d, cfg.hidden_dim, cfg)?;
    Ok(())
}

fn check_moe_layer(
    weights: &Weights,
    prefix: &str,
    cfg: &NemoChonkConfig,
    has_wide_conn: bool,
) -> Result<(), ModelError> {
    let d = cfg.dim;
    let m = &cfg.moe;
    check_tensor(weights, &format!("{prefix}.ffn_norm.weight"), BF16, &[d])?;
    if has_wide_conn {
        check_wide_connection(weights, &format!("{prefix}.ffn_connection"), cfg.wide_residual.num_residuals)?;
        check_tensor(
            weights,
            &format!("{prefix}.shortcut_moe_reader.read_logit"),
            BF16,
            &[cfg.wide_residual.num_residuals],
        )?;
    }
    check_tensor(weights, &format!("{prefix}.shortcut_moe_pre_norm.weight"), BF16, &[d])?;
    check_tensor(weights, &format!("{prefix}.gate.weight"), BF16, &[m.num_experts, d])?;
    check_tensor(weights, &format!("{prefix}.router_biases"), F32, &[m.num_experts])?;
    check_tensor(weights, &format!("{prefix}.routed_expert_down_proj.weight"), BF16, &[m.expert_latent_dim, d])?;
    check_tensor(weights, &format!("{prefix}.routed_expert_norm.weight"), BF16, &[m.expert_latent_dim])?;
    check_tensor(weights, &format!("{prefix}.routed_expert_up_proj.weight"), BF16, &[d, m.expert_latent_dim])?;
    check_qlinear(weights, &format!("{prefix}.shared_experts.w1"), m.expert_hidden_dim, d, cfg)?;
    check_qlinear(weights, &format!("{prefix}.shared_experts.w2"), d, m.expert_hidden_dim, cfg)?;

    for e in 0..m.num_experts {
        let ep = format!("{prefix}.experts.{e}");
        match cfg.weight_format {
            NemoChonkWeightFormat::Fp8Mxfp4 => {
                let bs = cfg.quant.expect("quant present for Fp8Mxfp4").block_size_in;
                check_tensor(weights, &format!("{ep}.w1.weight"), U8, &[m.expert_hidden_dim, m.expert_latent_dim / 2])?;
                check_tensor(
                    weights,
                    &format!("{ep}.w1.weight_scale"),
                    U8,
                    &[m.expert_hidden_dim, m.expert_latent_dim / bs],
                )?;
                check_tensor(weights, &format!("{ep}.w2.weight"), U8, &[m.expert_latent_dim, m.expert_hidden_dim / 2])?;
                check_tensor(
                    weights,
                    &format!("{ep}.w2.weight_scale"),
                    U8,
                    &[m.expert_latent_dim, m.expert_hidden_dim / bs],
                )?;
            }
            NemoChonkWeightFormat::Bf16 => {
                check_tensor(weights, &format!("{ep}.w1.weight"), BF16, &[m.expert_hidden_dim, m.expert_latent_dim])?;
                check_tensor(weights, &format!("{ep}.w2.weight"), BF16, &[m.expert_latent_dim, m.expert_hidden_dim])?;
            }
        }
    }
    Ok(())
}

/// Validates every required text-backbone tensor in `weights` against `cfg` by name, dtype, and shape.
pub fn validate_weights(weights: &Weights, cfg: &NemoChonkConfig) -> Result<(), ModelError> {
    check_tensor(weights, "tok_embeddings.weight", BF16, &[cfg.vocab_size, cfg.dim])?;
    check_tensor(weights, "norm.weight", BF16, &[cfg.dim])?;
    check_tensor(weights, "output.weight", BF16, &[cfg.vocab_size, cfg.dim])?;
    check_tensor(weights, "wide_residual_readout.read_logit", BF16, &[cfg.wide_residual.num_residuals])?;

    for block in &cfg.blocks {
        let prefix = format!("layers.{}", block.layer_idx);
        match block.kind {
            NemoChonkBlockKind::GdpOnly => check_gdp_layer(weights, &prefix, cfg)?,
            NemoChonkBlockKind::DsaOnly => check_dsa_layer(weights, &prefix, cfg, &cfg.dsa, true)?,
            NemoChonkBlockKind::DenseFfn => check_dense_ffn_layer(weights, &prefix, cfg)?,
            NemoChonkBlockKind::GdpMoe => {
                check_gdp_layer(weights, &prefix, cfg)?;
                check_moe_layer(weights, &prefix, cfg, true)?;
            }
            NemoChonkBlockKind::DsaMoe => {
                check_dsa_layer(weights, &prefix, cfg, &cfg.dsa, true)?;
                check_moe_layer(weights, &prefix, cfg, true)?;
            }
        }
    }
    Ok(())
}

/// Validates every required MTP draft-head tensor in `weights` against `cfg.mtp`.
pub fn validate_mtp_weights(weights: &Weights, cfg: &NemoChonkConfig) -> Result<(), ModelError> {
    let Some(mtp) = cfg.mtp else {
        return Err(unsupported("mtp is not configured on this checkpoint"));
    };
    check_tensor(weights, "mtp_norm_e.weight", BF16, &[cfg.dim])?;
    check_tensor(weights, "mtp_norm_h.weight", BF16, &[cfg.dim])?;
    check_tensor(weights, "mtp_norm.weight", BF16, &[cfg.dim])?;
    check_qlinear(weights, "mtp_linear", cfg.dim, 2 * cfg.dim, cfg)?;

    for l in 0..mtp.n_layers {
        let prefix = format!("mtp_layers.{l}");
        check_dsa_layer(weights, &prefix, cfg, &mtp.dsa, false)?;
        check_moe_layer(weights, &prefix, cfg, false)?;
    }
    Ok(())
}

/// Validates every required vision encoder, patch merger, and adapter tensor in `weights` against `cfg.vision`.
pub fn validate_vision_weights(weights: &Weights, cfg: &NemoChonkConfig) -> Result<(), ModelError> {
    let Some(v) = cfg.vision else {
        return Err(unsupported("vision_encoder is not configured on this checkpoint"));
    };
    check_tensor(
        weights,
        "vision_encoder.patch_conv.weight",
        BF16,
        &[v.hidden_size, v.num_channels, v.patch_size, v.patch_size],
    )?;
    check_tensor(weights, "vision_encoder.ln_pre.weight", BF16, &[v.hidden_size])?;
    check_tensor(weights, "pre_mm_projector_norm.weight", BF16, &[v.hidden_size])?;
    check_tensor(weights, "patch_merger.merging_layer.weight", BF16, &[v.hidden_size, v.merged_dim()])?;
    check_tensor(weights, "vision_language_adapter.w_in.weight", BF16, &[cfg.dim, v.hidden_size])?;
    check_tensor(weights, "vision_language_adapter.w_out.weight", BF16, &[cfg.dim, cfg.dim])?;

    for l in 0..v.num_hidden_layers {
        let p = format!("vision_encoder.transformer.layers.{l}");
        check_tensor(weights, &format!("{p}.attention_norm.weight"), BF16, &[v.hidden_size])?;
        check_tensor(weights, &format!("{p}.attention.wq.weight"), BF16, &[v.hidden_size, v.hidden_size])?;
        check_tensor(weights, &format!("{p}.attention.wk.weight"), BF16, &[v.hidden_size, v.hidden_size])?;
        check_tensor(weights, &format!("{p}.attention.wv.weight"), BF16, &[v.hidden_size, v.hidden_size])?;
        check_tensor(weights, &format!("{p}.attention.wo.weight"), BF16, &[v.hidden_size, v.hidden_size])?;
        check_tensor(weights, &format!("{p}.ffn_norm.weight"), BF16, &[v.hidden_size])?;
        check_tensor(weights, &format!("{p}.feed_forward.w1.weight"), BF16, &[v.intermediate_size, v.hidden_size])?;
        check_tensor(weights, &format!("{p}.feed_forward.w2.weight"), BF16, &[v.hidden_size, v.intermediate_size])?;
        check_tensor(weights, &format!("{p}.feed_forward.w3.weight"), BF16, &[v.intermediate_size, v.hidden_size])?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inkling::{model_kind, ModelKind};
    use crate::testutil::TempDir;
    use serde_json::{json, Value};

    fn tiny_params(quantized: bool) -> Value {
        let mut p: Value = serde_json::from_str(
            r#"{
            "dim": 64,
            "n_layers": 7,
            "head_dim": 32,
            "hidden_dim": 128,
            "n_heads": 2,
            "n_kv_heads": 1,
            "rope_theta": 10000.0,
            "norm_eps": 1e-5,
            "vocab_size": 256,
            "tied_embeddings": false,
            "max_position_embeddings": 1024,
            "ragged_attention": null,
            "nope": "nope",
            "softmax_tanh_gating": null,
            "llama_4_scaling": null,
            "q_lora_rank": null,
            "qk_rope_head_dim": null,
            "qk_nope_head_dim": null,
            "kv_lora_rank": null,
            "v_head_dim": null,
            "ssmax_scaling": false,
            "lerope": false,
            "dsa": {
                "topk": 16,
                "n_heads": 2,
                "head_dim": 16,
                "rope_head_dim": 0,
                "match_nope": true,
                "ssmax_scaling": false,
                "norm_eps": 1e-6,
                "sharing": "off,off,off,full,off,off,off",
                "fp8_indexer": true,
                "fp8_kv_cache": true
            },
            "yarn": null,
            "kv_sharing": null,
            "moe": {
                "expert_parallel": 1,
                "expert_model_parallel": 1,
                "route_every_n": 1,
                "first_k_dense_replace": 0,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "num_expert_groups": 1,
                "num_expert_groups_per_tok": 1,
                "routed_scale": 3.16,
                "expert_hidden_dim": 64,
                "num_shared_experts": 1,
                "expert_latent_dim": 32,
                "expert_latent_rms_norm": true,
                "shortcut_moe_pos1": true,
                "experts_fake_quant": null,
                "renorm_strategy": "NORMALIZED_SIGMOID",
                "use_load_balancing_bias": true,
                "router_bias_space": "score"
            },
            "vision_encoder": {
                "image_token_id": 10,
                "image_break_token_id": 12,
                "image_end_token_id": 13,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "mm_projector_id": "patch_merge",
                "spatial_merge_size": 2,
                "hidden_size": 32,
                "num_channels": 3,
                "image_size": 56,
                "max_image_size": 56,
                "patch_size": 14,
                "rope_theta": 10000.0,
                "add_pre_mm_projector_layer_norm": true,
                "adapter_bias": false,
                "projector_gelu_tanh_approximate": true
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "ragged_attention": null,
                "target_activation_layers": "-1",
                "norm_strategy": "megatron",
                "dspark": null,
                "is_moe": true,
                "nope": "nope",
                "shortcut_moe": true,
                "dsa": {
                    "topk": 16,
                    "n_heads": 2,
                    "head_dim": 16,
                    "rope_head_dim": 0,
                    "match_nope": true,
                    "ssmax_scaling": false,
                    "norm_eps": 1e-6,
                    "sharing": null,
                    "fp8_indexer": true,
                    "fp8_kv_cache": false
                }
            },
            "hybrid_layer_pattern": "M-M*EME",
            "layer_naming_convention": "megatron",
            "ffn_type": "squared_relu",
            "squared_relu_tanh_clamp_scale": 16.0,
            "unemb_logits_in_fp32": true,
            "gdp": {
                "n_qk_heads": 2,
                "n_v_heads": 2,
                "qk_head_dim": 16,
                "v_head_dim": 16,
                "conv_kernel_size": 4,
                "output_gate": "mamba2",
                "decay": { "activation": "softplus", "lower_bound": null },
                "num_householder": 3
            },
            "residual": {
                "residual_discount": null,
                "wide_residual": {
                    "num_residuals": 3,
                    "wide_embedding": false,
                    "write_init_scale": 0.01,
                    "retention": { "init": 0.999, "max_forget": 0.1 }
                }
            }
        }"#,
        )
        .unwrap();
        if quantized {
            p["moe"]["experts_fake_quant"] = json!("mxfp4");
            p["quantization"] = json!({
                "qscheme_act": "BLOCK",
                "qformat_weight": "fp8_e4m3",
                "qdynamic_act": true,
                "qscheme_weight": "BLOCK",
                "use_ue8m0_for_qscales": true,
                "block_size_out": 1,
                "block_size_in": 32,
                "quantize_kv_a": false,
                "qformat_act": "fp8_e4m3",
                "quantize_attn_projections": true,
                "quantize_indexer_q_projection": true
            });
            p["converted"] = json!({ "PackMxfp4RoutedExperts": true });
        }
        p
    }

    fn write_params(v: &Value) -> TempDir {
        let d = TempDir::new();
        std::fs::write(d.path().join("params.json"), serde_json::to_vec(v).unwrap()).unwrap();
        d
    }

    fn write_safetensors(dir: &Path, tensors: &[(&str, &str, Vec<usize>)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape) in tensors {
            let elem_bytes = match *dtype {
                "BF16" => 2,
                "F32" => 4,
                "U8" => 1,
                other => panic!("unexpected dtype {other}"),
            };
            let nbytes = shape.iter().product::<usize>() * elem_bytes;
            header.insert(
                (*name).to_string(),
                json!({ "dtype": dtype, "shape": shape, "data_offsets": [offset, offset + nbytes] }),
            );
            offset += nbytes;
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + offset);
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.resize(file.len() + offset, 0);
        std::fs::write(dir.join("consolidated.safetensors"), file).unwrap();
    }

    fn build_expected_tensors(cfg: &NemoChonkConfig) -> Vec<(String, &'static str, Vec<usize>)> {
        let mut out = Vec::new();
        let mut push = |name: String, dt: &'static str, shape: Vec<usize>| out.push((name, dt, shape));
        let push_qlinear = |out: &mut Vec<(String, &'static str, Vec<usize>)>, p: &str, o: usize, i: usize| {
            out.push((format!("{p}.weight"), "BF16", vec![o, i]));
            if let Some(q) = cfg.quant {
                out.push((format!("{p}.qscale_weight"), "F32", vec![o, i / q.block_size_in]));
            }
        };
        let push_wide = |out: &mut Vec<(String, &'static str, Vec<usize>)>, p: &str| {
            let nr = cfg.wide_residual.num_residuals;
            out.push((format!("{p}.reader.read_logit"), "BF16", vec![nr]));
            out.push((format!("{p}.writer.write_logit"), "BF16", vec![nr]));
            out.push((format!("{p}.writer.discount.retention_logit"), "BF16", vec![nr]));
        };
        let push_gdp = |out: &mut Vec<(String, &'static str, Vec<usize>)>, p: &str| {
            let d = cfg.dim;
            let g = &cfg.gdp;
            out.push((format!("{p}.attention_norm.weight"), "BF16", vec![d]));
            push_wide(out, &format!("{p}.attention_connection"));
            out.push((format!("{p}.attention.wq.weight"), "BF16", vec![g.q_dim(), d]));
            out.push((format!("{p}.attention.wk.weight"), "BF16", vec![g.k_dim(), d]));
            out.push((format!("{p}.attention.wv.weight"), "BF16", vec![g.v_dim(), d]));
            out.push((format!("{p}.attention.wo.weight"), "BF16", vec![d, g.o_dim()]));
            out.push((format!("{p}.attention.wo_gate.weight"), "BF16", vec![g.o_dim(), d]));
            out.push((format!("{p}.attention.o_norm.weight"), "BF16", vec![g.o_dim()]));
            out.push((format!("{p}.attention.q_conv1d.weight"), "BF16", vec![g.q_dim(), g.conv_kernel_size]));
            out.push((format!("{p}.attention.k_conv1d.weight"), "BF16", vec![g.k_dim(), g.conv_kernel_size]));
            out.push((format!("{p}.attention.v_conv1d.weight"), "BF16", vec![g.v_dim(), g.conv_kernel_size]));
            out.push((format!("{p}.attention.w_beta.weight"), "BF16", vec![g.beta_dim(), d]));
            out.push((format!("{p}.attention.w_decay.weight"), "BF16", vec![g.n_v_heads, d]));
            out.push((format!("{p}.attention.decay.A_log"), "BF16", vec![g.n_v_heads]));
            out.push((format!("{p}.attention.decay.dt_bias"), "BF16", vec![g.n_v_heads]));
        };
        let push_dsa =
            |out: &mut Vec<(String, &'static str, Vec<usize>)>, p: &str, dsa: &NemoChonkDsaConfig, wide: bool| {
                let d = cfg.dim;
                out.push((format!("{p}.attention_norm.weight"), "BF16", vec![d]));
                if wide {
                    push_wide(out, &format!("{p}.attention_connection"));
                }
                push_qlinear(out, &format!("{p}.attention.wq"), cfg.attn_q_dim(), d);
                push_qlinear(out, &format!("{p}.attention.wk"), cfg.attn_kv_dim(), d);
                push_qlinear(out, &format!("{p}.attention.wv"), cfg.attn_kv_dim(), d);
                push_qlinear(out, &format!("{p}.attention.wo"), d, cfg.attn_q_dim());
                out.push((format!("{p}.attention.indexer.q_input_norm.weight"), "BF16", vec![d]));
                out.push((format!("{p}.attention.indexer.q_input_norm.bias"), "BF16", vec![d]));
                out.push((format!("{p}.attention.indexer.k_norm.weight"), "BF16", vec![dsa.head_dim]));
                out.push((format!("{p}.attention.indexer.k_norm.bias"), "BF16", vec![dsa.head_dim]));
                push_qlinear(out, &format!("{p}.attention.indexer.wq_b"), dsa.q_dim(), d);
                out.push((format!("{p}.attention.indexer.wk.weight"), "BF16", vec![dsa.head_dim, d]));
                out.push((format!("{p}.attention.indexer.weights_proj.weight"), "BF16", vec![dsa.n_heads, d]));
            };
        let push_moe = |out: &mut Vec<(String, &'static str, Vec<usize>)>, p: &str, wide: bool| {
            let d = cfg.dim;
            let m = &cfg.moe;
            out.push((format!("{p}.ffn_norm.weight"), "BF16", vec![d]));
            if wide {
                push_wide(out, &format!("{p}.ffn_connection"));
                out.push((
                    format!("{p}.shortcut_moe_reader.read_logit"),
                    "BF16",
                    vec![cfg.wide_residual.num_residuals],
                ));
            }
            out.push((format!("{p}.shortcut_moe_pre_norm.weight"), "BF16", vec![d]));
            out.push((format!("{p}.gate.weight"), "BF16", vec![m.num_experts, d]));
            out.push((format!("{p}.router_biases"), "F32", vec![m.num_experts]));
            out.push((format!("{p}.routed_expert_down_proj.weight"), "BF16", vec![m.expert_latent_dim, d]));
            out.push((format!("{p}.routed_expert_norm.weight"), "BF16", vec![m.expert_latent_dim]));
            out.push((format!("{p}.routed_expert_up_proj.weight"), "BF16", vec![d, m.expert_latent_dim]));
            push_qlinear(out, &format!("{p}.shared_experts.w1"), m.expert_hidden_dim, d);
            push_qlinear(out, &format!("{p}.shared_experts.w2"), d, m.expert_hidden_dim);
            for e in 0..m.num_experts {
                let ep = format!("{p}.experts.{e}");
                if let Some(q) = cfg.quant {
                    out.push((format!("{ep}.w1.weight"), "U8", vec![m.expert_hidden_dim, m.expert_latent_dim / 2]));
                    out.push((
                        format!("{ep}.w1.weight_scale"),
                        "U8",
                        vec![m.expert_hidden_dim, m.expert_latent_dim / q.block_size_in],
                    ));
                    out.push((format!("{ep}.w2.weight"), "U8", vec![m.expert_latent_dim, m.expert_hidden_dim / 2]));
                    out.push((
                        format!("{ep}.w2.weight_scale"),
                        "U8",
                        vec![m.expert_latent_dim, m.expert_hidden_dim / q.block_size_in],
                    ));
                } else {
                    out.push((format!("{ep}.w1.weight"), "BF16", vec![m.expert_hidden_dim, m.expert_latent_dim]));
                    out.push((format!("{ep}.w2.weight"), "BF16", vec![m.expert_latent_dim, m.expert_hidden_dim]));
                }
            }
        };

        push("tok_embeddings.weight".into(), "BF16", vec![cfg.vocab_size, cfg.dim]);
        push("norm.weight".into(), "BF16", vec![cfg.dim]);
        push("output.weight".into(), "BF16", vec![cfg.vocab_size, cfg.dim]);
        push("wide_residual_readout.read_logit".into(), "BF16", vec![cfg.wide_residual.num_residuals]);

        for b in &cfg.blocks {
            let p = format!("layers.{}", b.layer_idx);
            match b.kind {
                NemoChonkBlockKind::GdpOnly => push_gdp(&mut out, &p),
                NemoChonkBlockKind::DsaOnly => push_dsa(&mut out, &p, &cfg.dsa, true),
                NemoChonkBlockKind::DenseFfn => {
                    out.push((format!("{p}.ffn_norm.weight"), "BF16", vec![cfg.dim]));
                    push_wide(&mut out, &format!("{p}.ffn_connection"));
                    push_qlinear(&mut out, &format!("{p}.ffn.ffn.w1"), cfg.hidden_dim, cfg.dim);
                    push_qlinear(&mut out, &format!("{p}.ffn.ffn.w2"), cfg.dim, cfg.hidden_dim);
                }
                NemoChonkBlockKind::GdpMoe => {
                    push_gdp(&mut out, &p);
                    push_moe(&mut out, &p, true);
                }
                NemoChonkBlockKind::DsaMoe => {
                    push_dsa(&mut out, &p, &cfg.dsa, true);
                    push_moe(&mut out, &p, true);
                }
            }
        }
        if let Some(mtp) = cfg.mtp {
            out.push(("mtp_norm_e.weight".into(), "BF16", vec![cfg.dim]));
            out.push(("mtp_norm_h.weight".into(), "BF16", vec![cfg.dim]));
            out.push(("mtp_norm.weight".into(), "BF16", vec![cfg.dim]));
            push_qlinear(&mut out, "mtp_linear", cfg.dim, 2 * cfg.dim);
            for l in 0..mtp.n_layers {
                let p = format!("mtp_layers.{l}");
                push_dsa(&mut out, &p, &mtp.dsa, false);
                push_moe(&mut out, &p, false);
            }
        }
        if let Some(v) = cfg.vision {
            out.push((
                "vision_encoder.patch_conv.weight".into(),
                "BF16",
                vec![v.hidden_size, v.num_channels, v.patch_size, v.patch_size],
            ));
            out.push(("vision_encoder.ln_pre.weight".into(), "BF16", vec![v.hidden_size]));
            out.push(("pre_mm_projector_norm.weight".into(), "BF16", vec![v.hidden_size]));
            out.push(("patch_merger.merging_layer.weight".into(), "BF16", vec![v.hidden_size, v.merged_dim()]));
            out.push(("vision_language_adapter.w_in.weight".into(), "BF16", vec![cfg.dim, v.hidden_size]));
            out.push(("vision_language_adapter.w_out.weight".into(), "BF16", vec![cfg.dim, cfg.dim]));
            for l in 0..v.num_hidden_layers {
                let p = format!("vision_encoder.transformer.layers.{l}");
                out.push((format!("{p}.attention_norm.weight"), "BF16", vec![v.hidden_size]));
                out.push((format!("{p}.attention.wq.weight"), "BF16", vec![v.hidden_size, v.hidden_size]));
                out.push((format!("{p}.attention.wk.weight"), "BF16", vec![v.hidden_size, v.hidden_size]));
                out.push((format!("{p}.attention.wv.weight"), "BF16", vec![v.hidden_size, v.hidden_size]));
                out.push((format!("{p}.attention.wo.weight"), "BF16", vec![v.hidden_size, v.hidden_size]));
                out.push((format!("{p}.ffn_norm.weight"), "BF16", vec![v.hidden_size]));
                out.push((format!("{p}.feed_forward.w1.weight"), "BF16", vec![v.intermediate_size, v.hidden_size]));
                out.push((format!("{p}.feed_forward.w2.weight"), "BF16", vec![v.hidden_size, v.intermediate_size]));
                out.push((format!("{p}.feed_forward.w3.weight"), "BF16", vec![v.intermediate_size, v.hidden_size]));
            }
        }
        out
    }

    #[test]
    fn loads_bf16_and_quantized_configs_and_detects_model_kind() {
        for quantized in [false, true] {
            let d = write_params(&tiny_params(quantized));
            assert_eq!(model_kind(d.path()).unwrap(), ModelKind::NemoChonk);
            let cfg = load_config(d.path()).unwrap();
            assert_eq!(
                cfg.weight_format,
                if quantized { NemoChonkWeightFormat::Fp8Mxfp4 } else { NemoChonkWeightFormat::Bf16 }
            );
            assert_eq!(
                cfg.blocks,
                vec![
                    NemoChonkBlock { layer_idx: 0, kind: NemoChonkBlockKind::GdpOnly },
                    NemoChonkBlock { layer_idx: 1, kind: NemoChonkBlockKind::DenseFfn },
                    NemoChonkBlock { layer_idx: 2, kind: NemoChonkBlockKind::GdpOnly },
                    NemoChonkBlock { layer_idx: 3, kind: NemoChonkBlockKind::DsaMoe },
                    NemoChonkBlock { layer_idx: 5, kind: NemoChonkBlockKind::GdpMoe },
                ]
            );
            assert_eq!(cfg.dsa_layer_indices(), vec![3]);
            assert_eq!(cfg.moe_layer_indices(), vec![3, 5]);
            assert_eq!(cfg.dense_ffn_layer_indices(), vec![1]);

            let specs = build_expected_tensors(&cfg);
            let borrowed: Vec<(&str, &str, Vec<usize>)> =
                specs.iter().map(|(n, dt, s)| (n.as_str(), *dt, s.clone())).collect();
            write_safetensors(d.path(), &borrowed);
            let w = Weights::open_dir(d.path()).unwrap();
            validate_weights(&w, &cfg).unwrap();
            validate_mtp_weights(&w, &cfg).unwrap();
            validate_vision_weights(&w, &cfg).unwrap();
        }
    }

    #[test]
    fn rejects_unsupported_params_fields() {
        type ParamMutator = (&'static str, Box<dyn Fn(&mut Value)>);
        let mut cases: Vec<ParamMutator> = vec![
            ("tied_embeddings", Box::new(|p| p["tied_embeddings"] = json!(true))),
            ("nope", Box::new(|p| p["nope"] = json!("rope"))),
            ("ffn_type", Box::new(|p| p["ffn_type"] = json!("swiglu"))),
            ("layer_naming_convention", Box::new(|p| p["layer_naming_convention"] = json!("hf"))),
            ("hybrid_layer_pattern_unpaired_E", Box::new(|p| p["hybrid_layer_pattern"] = json!("E-M*EME"))),
            ("hybrid_layer_pattern_unknown", Box::new(|p| p["hybrid_layer_pattern"] = json!("X-M*EME"))),
            ("dsa_sharing_mismatch", Box::new(|p| p["dsa"]["sharing"] = json!("full,off,off,full,off,off,off"))),
            ("dsa_rope_head_dim", Box::new(|p| p["dsa"]["rope_head_dim"] = json!(64))),
            ("gdp_output_gate", Box::new(|p| p["gdp"]["output_gate"] = json!("silu"))),
            ("gdp_decay", Box::new(|p| p["gdp"]["decay"]["activation"] = json!("exp"))),
            ("moe_renorm", Box::new(|p| p["moe"]["renorm_strategy"] = json!("SOFTMAX"))),
            ("moe_shortcut", Box::new(|p| p["moe"]["shortcut_moe_pos1"] = json!(false))),
            ("wide_embedding", Box::new(|p| p["residual"]["wide_residual"]["wide_embedding"] = json!(true))),
            ("quant_block_size", Box::new(|p| p["quantization"]["block_size_in"] = json!(64))),
            ("quant_unpacked", Box::new(|p| p["converted"]["PackMxfp4RoutedExperts"] = json!(false))),
            ("mtp_dspark", Box::new(|p| p["mtp"]["dspark"] = json!({"block": 4}))),
            ("vision_projector", Box::new(|p| p["vision_encoder"]["mm_projector_id"] = json!("linear"))),
        ];
        for (label, mutate) in cases.drain(..) {
            let mut p = tiny_params(true);
            mutate(&mut p);
            let d = write_params(&p);
            let err = load_config(d.path()).err().unwrap_or_else(|| panic!("{label} should be rejected"));
            assert!(matches!(err, ModelError::Unsupported(_)), "{label}: expected Unsupported, got {err}");
        }
    }

    #[test]
    fn rejects_wrong_tensor_shape_and_dtype() {
        let d = write_params(&tiny_params(true));
        let cfg = load_config(d.path()).unwrap();

        // Wrong expert packed width
        let mut specs = build_expected_tensors(&cfg);
        let idx = specs.iter().position(|(n, _, _)| n == "layers.3.experts.0.w1.weight").unwrap();
        specs[idx].2 = vec![64, 32]; // unpacked width instead of 16
        let borrowed: Vec<(&str, &str, Vec<usize>)> =
            specs.iter().map(|(n, dt, s)| (n.as_str(), *dt, s.clone())).collect();
        write_safetensors(d.path(), &borrowed);
        let w = Weights::open_dir(d.path()).unwrap();
        let err = validate_weights(&w, &cfg).unwrap_err();
        assert!(matches!(err, ModelError::Format(ref m) if m.contains("layers.3.experts.0.w1.weight")), "{err}");

        // Wrong router_biases dtype (BF16 instead of F32)
        let mut specs = build_expected_tensors(&cfg);
        let idx = specs.iter().position(|(n, _, _)| n == "layers.5.router_biases").unwrap();
        specs[idx].1 = "BF16";
        let borrowed: Vec<(&str, &str, Vec<usize>)> =
            specs.iter().map(|(n, dt, s)| (n.as_str(), *dt, s.clone())).collect();
        write_safetensors(d.path(), &borrowed);
        let w = Weights::open_dir(d.path()).unwrap();
        let err = validate_weights(&w, &cfg).unwrap_err();
        assert!(matches!(err, ModelError::Format(ref m) if m.contains("router_biases")), "{err}");
    }
}

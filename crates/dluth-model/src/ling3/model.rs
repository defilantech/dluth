//! CPU reference forward pass and backend trait for Ling-3.3-flash (`bailing_moe_v3_vl` / `bailing_hybrid`).
//!
//! Executes the exact hybrid KDA + CSA + Dense/MoE forward pass using the reference operations in
//! `dluth_kernels::ling3`. Supports BF16, `128x128` block-wise FP8 E4M3, and optional on-load
//! NVFP4 (`4.5 bpw`) or MXFP4 (`4.25 bpw`) routed expert quantization.

use crate::error::ModelError;
use crate::ling3::config::{load_config, validate_weights, Ling3Config, Ling3LayerKind, Ling3WeightFormat};
use crate::ling3::dspark::{Ling3DsparkCpu, Ling3DsparkSnapshot};
use crate::ling3::vision::{ling3_mrope_cos_sin, Ling3RopePos};
use crate::weights::Weights;
use dluth_core::{bf16_to_f32, f32_to_bf16, DType};
use dluth_kernels::blockfloat::{dot_mxfp4_row, dot_nvfp4_row, Mxfp4Row, Nvfp4Row};
use dluth_kernels::ling3::{
    apply_rope_interleave_inplace, csa_indexer_pool_block, csa_indexer_select_tokens, csa_mla_attention,
    dequant_fp8_block2d_row, kda_conv1d_silu_step, kda_recurrent_step, matvec_fp8_block2d_f32, moe_group_limited_topk,
    quantize_f32_to_mxfp4, quantize_f32_to_nvfp4, rms_norm, rope_cos_sin, swiglu_clamped,
};
use std::path::Path;

/// Routed MoE expert quantization mode on load.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Ling3ExpertQuant {
    /// Keep the checkpoint's stored format (BF16, FP8, or pre-quantized NVFP4).
    #[default]
    Native,
    /// Quantize routed experts to NVFP4 (`4.5 bpw`, `block=16` E4M3 scales + F32 factor) on load.
    Nvfp4,
    /// Quantize routed experts to MXFP4 (`4.25 bpw`, `block=32` UE8M0 scales) on load.
    Mxfp4,
}

/// Stored linear projection matrix on CPU.
#[derive(Clone)]
enum CpuLinear {
    F32 { w: Vec<f32>, rows: usize, cols: usize },
    Fp8Block2d { w: Vec<u8>, scales: Vec<f32>, rows: usize, cols: usize, block_rows: usize, block_cols: usize },
    Nvfp4 { codes: Vec<u8>, scales: Vec<u8>, factor: f32, rows: usize, cols: usize },
    Mxfp4 { codes: Vec<u8>, scales: Vec<u8>, rows: usize, cols: usize },
}

impl CpuLinear {
    fn matvec(&self, x: &[f32], out: &mut [f32]) {
        match self {
            CpuLinear::F32 { w, rows, cols } => {
                debug_assert_eq!(x.len(), *cols);
                debug_assert_eq!(out.len(), *rows);
                for (r, out_r) in out.iter_mut().enumerate().take(*rows) {
                    let row = &w[r * cols..(r + 1) * cols];
                    let mut acc = 0.0f32;
                    for (&wi, &xi) in row.iter().zip(x) {
                        acc += wi * xi;
                    }
                    *out_r = acc;
                }
            }
            CpuLinear::Fp8Block2d { w, scales, rows, cols, block_rows, block_cols } => {
                matvec_fp8_block2d_f32(w, scales, x, *rows, *cols, *block_rows, *block_cols, out);
            }
            CpuLinear::Nvfp4 { codes, scales, factor, rows, cols } => {
                let c_stride = cols / 2;
                let s_stride = cols / 16;
                for (r, out_r) in out.iter_mut().enumerate().take(*rows) {
                    *out_r = dot_nvfp4_row(
                        Nvfp4Row {
                            codes: &codes[r * c_stride..(r + 1) * c_stride],
                            scales: &scales[r * s_stride..(r + 1) * s_stride],
                            factor: *factor,
                        },
                        x,
                    );
                }
            }
            CpuLinear::Mxfp4 { codes, scales, rows, cols } => {
                let c_stride = cols / 2;
                let s_stride = cols / 32;
                for (r, out_r) in out.iter_mut().enumerate().take(*rows) {
                    *out_r = dot_mxfp4_row(
                        Mxfp4Row {
                            codes: &codes[r * c_stride..(r + 1) * c_stride],
                            scales: &scales[r * s_stride..(r + 1) * s_stride],
                        },
                        x,
                    );
                }
            }
        }
    }
}

fn load_bf16_as_f32(weights: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let info = weights.info(name)?;
    if info.dtype != DType::BF16 {
        return Err(ModelError::Format(format!("{name}: expected BF16, got {:?}", info.dtype)));
    }
    let raw = weights.bytes(name)?;
    Ok(raw.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect())
}

fn load_f32(weights: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let info = weights.info(name)?;
    if info.dtype != DType::F32 {
        return Err(ModelError::Format(format!("{name}: expected F32, got {:?}", info.dtype)));
    }
    let raw = weights.bytes(name)?;
    Ok(raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

fn load_linear(
    weights: &Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
    cfg: &Ling3Config,
) -> Result<CpuLinear, ModelError> {
    match cfg.weight_format {
        Ling3WeightFormat::Bf16 => {
            let w = load_bf16_as_f32(weights, &format!("{prefix}.weight"))?;
            Ok(CpuLinear::F32 { w, rows, cols })
        }
        Ling3WeightFormat::Fp8Block128 | Ling3WeightFormat::Fp8Block128Nvfp4Experts => {
            let w = weights.bytes(&format!("{prefix}.weight"))?.to_vec();
            let scales = load_f32(weights, &format!("{prefix}.weight_scale_inv"))?;
            Ok(CpuLinear::Fp8Block2d {
                w,
                scales,
                rows,
                cols,
                block_rows: cfg.fp8_block_rows,
                block_cols: cfg.fp8_block_cols,
            })
        }
    }
}

fn load_routed_expert_linear(
    weights: &Weights,
    prefix: &str,
    rows: usize,
    cols: usize,
    cfg: &Ling3Config,
    expert_quant: Ling3ExpertQuant,
) -> Result<CpuLinear, ModelError> {
    if cfg.weight_format == Ling3WeightFormat::Fp8Block128Nvfp4Experts {
        let codes = weights.bytes(&format!("{prefix}.weight"))?.to_vec();
        let scales = weights.bytes(&format!("{prefix}.weight_scale"))?.to_vec();
        let s2 = load_f32(weights, &format!("{prefix}.weight_scale_2"))?;
        let factor = s2.first().copied().unwrap_or(1.0);
        return Ok(CpuLinear::Nvfp4 { codes, scales, factor, rows, cols });
    }

    let native = load_linear(weights, prefix, rows, cols, cfg)?;
    match expert_quant {
        Ling3ExpertQuant::Native => Ok(native),
        Ling3ExpertQuant::Nvfp4 | Ling3ExpertQuant::Mxfp4 => {
            let mut full_f32 = vec![0.0f32; rows * cols];
            match &native {
                CpuLinear::F32 { w, .. } => full_f32.copy_from_slice(w),
                CpuLinear::Fp8Block2d { w, scales, block_rows, block_cols, .. } => {
                    let sc_cols = cols.div_ceil(*block_cols);
                    for r in 0..rows {
                        let s_row = &scales[(r / block_rows) * sc_cols..((r / block_rows) + 1) * sc_cols];
                        dequant_fp8_block2d_row(
                            &w[r * cols..(r + 1) * cols],
                            s_row,
                            cols,
                            *block_cols,
                            &mut full_f32[r * cols..(r + 1) * cols],
                        );
                    }
                }
                _ => unreachable!(),
            }
            match expert_quant {
                Ling3ExpertQuant::Nvfp4 => {
                    let (codes, scales, factor) = quantize_f32_to_nvfp4(&full_f32, rows, cols);
                    Ok(CpuLinear::Nvfp4 { codes, scales, factor, rows, cols })
                }
                Ling3ExpertQuant::Mxfp4 => {
                    let (codes, scales) = quantize_f32_to_mxfp4(&full_f32, rows, cols);
                    Ok(CpuLinear::Mxfp4 { codes, scales, rows, cols })
                }
                Ling3ExpertQuant::Native => unreachable!(),
            }
        }
    }
}

struct KdaWeights {
    q_proj: CpuLinear,
    k_proj: CpuLinear,
    v_proj: CpuLinear,
    f_proj: CpuLinear,
    g_proj: CpuLinear,
    o_proj: CpuLinear,
    b_proj: Vec<f32>,
    q_conv1d: Vec<f32>,
    k_conv1d: Vec<f32>,
    v_conv1d: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    o_norm: Vec<f32>,
}

struct CsaWeights {
    q_a_proj: CpuLinear,
    q_a_norm: Vec<f32>,
    q_b_proj: CpuLinear,
    kv_a_proj: CpuLinear,
    kv_a_norm: Vec<f32>,
    w_kc: Vec<f32>,
    w_vc: Vec<f32>,
    g_proj: Vec<f32>,
    dense: CpuLinear,
    idx_wq_b: Vec<f32>,
    idx_wk: Vec<f32>,
    idx_wk_gate: Vec<f32>,
    idx_wk_gate_ape: Vec<f32>,
    idx_k_norm_w: Vec<f32>,
    idx_k_norm_b: Vec<f32>,
    idx_weights_proj: Vec<f32>,
}

enum AttnWeights {
    Kda(KdaWeights),
    Csa(CsaWeights),
}

struct SwiGluWeights {
    gate_proj: CpuLinear,
    up_proj: CpuLinear,
    down_proj: CpuLinear,
}

enum MlpWeights {
    Dense(SwiGluWeights),
    Moe { router_w: Vec<f32>, router_bias: Vec<f32>, shared: SwiGluWeights, experts: Vec<SwiGluWeights> },
}

struct LayerWeights {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    attn: AttnWeights,
    mlp: MlpWeights,
    expert_swiglu_limit: f32,
    share_expert_swiglu_limit: f32,
}

/// Snapshot of a single KDA layer's conv + recurrent state.
#[derive(Clone)]
pub struct KdaLayerState {
    pub q_conv: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub recurrent: Vec<f32>,
}

/// Snapshot of a single CSA layer's MLA KV cache and weighted-pooling indexer state.
#[derive(Clone)]
pub struct CsaLayerState {
    /// Stored `[pos, kv_lora_rank + qk_rope_head_dim]` MLA keys `[latent, k_rot]`.
    pub kv_cache: Vec<f32>,
    /// Raw unfinished-block indexer features (`<= ratio` entries): `(cos, sin, wk, wk_gate)`.
    pub raw_cos: Vec<f32>,
    pub raw_sin: Vec<f32>,
    pub raw_wk: Vec<f32>,
    pub raw_wk_gate: Vec<f32>,
    pub raw_count: usize,
    /// Completed pooled + LayerNorm'd + rotated indexer keys `[n_blocks, index_head_dim]`.
    pub pooled_keys: Vec<f32>,
}

/// Point-in-time snapshot of all Ling-3.3-flash recurrent, KV, and indexer state.
#[derive(Clone)]
pub struct Ling3Snapshot {
    /// Coordinator-assigned snapshot identifier (used by multi-rank workers to restore local state).
    pub id: u64,
    pub pos: usize,
    /// Next 1D text RoPE position (`pos` for plain text; `max_mrope_coord + 1` after visual spans).
    pub rope_pos: u32,
    pub kda: Vec<KdaLayerState>,
    pub csa: Vec<CsaLayerState>,
    pub dspark: Option<Ling3DsparkSnapshot>,
}

impl Ling3Snapshot {
    /// Approximate host memory occupied by this snapshot, in bytes.
    pub fn byte_size(&self) -> usize {
        let kda_b: usize =
            self.kda.iter().map(|s| (s.q_conv.len() + s.k_conv.len() + s.v_conv.len() + s.recurrent.len()) * 4).sum();
        let csa_b: usize = self
            .csa
            .iter()
            .map(|s| {
                (s.kv_cache.len()
                    + s.raw_cos.len()
                    + s.raw_sin.len()
                    + s.raw_wk.len()
                    + s.raw_wk_gate.len()
                    + s.pooled_keys.len())
                    * 4
            })
            .sum();
        let ds_b: usize = self.dspark.as_ref().map_or(0, |d| d.kv_caches.iter().map(|v| v.len() * 4).sum());
        kda_b + csa_b + ds_b
    }
}

fn argmax_f32(logits: &[f32]) -> u32 {
    let mut best_i = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i as u32;
        }
    }
    best_i
}

/// Backend-agnostic interface shared by CPU (`Ling3Cpu`) and CUDA (`Ling3Cuda`).
pub trait Ling3Ops {
    fn config(&self) -> &Ling3Config;
    fn pos(&self) -> usize;
    /// Next 1D text RoPE position (`pos as u32` for text-only conversations).
    fn rope_pos(&self) -> u32 {
        self.pos() as u32
    }
    fn max_seq(&self) -> usize;
    fn reset(&mut self);
    fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError>;
    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError>;
    /// Prefills a non-final prompt chunk without computing or returning `lm_head` logits.
    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        let _ = self.prefill(tokens)?;
        Ok(())
    }
    /// Prefills a multimodal prompt chunk where each `image_token_id` / `video_token_id` token in
    /// `tokens` takes its input hidden state sequentially from `visual_embeds` (`[n_visual, hidden]`),
    /// applying per-token 3D interleaved mRoPE `rope_positions` (`[tokens.len()]`). Returns logits
    /// for the final token when `compute_logits` is true, or an empty vector otherwise.
    fn prefill_multimodal(
        &mut self,
        _tokens: &[u32],
        _visual_embeds: &[f32],
        _rope_positions: &[Ling3RopePos],
        _compute_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::Unsupported("multimodal prefill not supported by this backend".into()))
    }
    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError>;
    /// Estimates the host byte footprint of `snapshot()` at the current `pos()` without allocating.
    fn estimate_snapshot_bytes(&self) -> usize {
        let cfg = self.config();
        let pos = self.pos();
        let n_kda = cfg.layer_kinds.iter().filter(|&&k| k == Ling3LayerKind::Kda).count();
        let n_csa = cfg.layer_kinds.iter().filter(|&&k| k == Ling3LayerKind::Csa).count();
        let kda_bytes = n_kda
            * cfg.num_attention_heads
            * (cfg.head_dim * cfg.head_dim + 3 * cfg.head_dim * (cfg.short_conv_kernel_size - 1))
            * 4;
        let kv_stride = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let complete = pos / cfg.index_compress_ratio;
        let csa_bytes = n_csa
            * (pos * kv_stride
                + complete * cfg.index_head_dim
                + cfg.index_compress_ratio * (2 * cfg.index_head_dim + cfg.qk_rope_head_dim))
            * 4;
        kda_bytes + csa_bytes
    }
    fn snapshot(&self) -> Result<Ling3Snapshot, ModelError>;
    fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), ModelError>;
    /// Releases a previously saved snapshot on worker ranks (no-op for single-rank backends).
    fn evict_snapshot(&mut self, _id: u64) -> Result<(), ModelError> {
        Ok(())
    }
    /// Fast path for greedy decoding (`T == 0`): returns the winning token ID directly.
    fn step_greedy(&mut self, token: u32) -> Result<u32, ModelError> {
        Ok(argmax_f32(&self.step(token)?))
    }
    /// Fast path for greedy prefill (`T == 0`): returns the winning token ID for the last token.
    fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32, ModelError> {
        Ok(argmax_f32(&self.prefill(tokens)?))
    }
    /// Fast path for greedy speculative verification (`T == 0`).
    fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        Ok(self.verify_tokens(tokens)?.iter().map(|r| argmax_f32(r)).collect())
    }
    /// Optional fast path for filtered sampling (`T > 0`, no presence penalty): returns `(id, logit)`
    /// candidates within `delta` of the row maximum, or `Ok(None)` to fall back to full `step`.
    fn step_near(&mut self, _token: u32, _delta: f32) -> Result<Option<Vec<(u32, f32)>>, ModelError> {
        Ok(None)
    }
    /// Optional fast path for filtered speculative verification (`T > 0`, no presence penalty).
    #[allow(clippy::type_complexity)]
    fn verify_tokens_near(&mut self, _tokens: &[u32], _delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        Ok(None)
    }
    /// Maximum draft tokens per round produced by an attached DSpark drafter (`0` if none).
    fn dspark_block_size(&self) -> usize {
        0
    }
    /// Generates up to `max_drafts` speculative tokens and per-token acceptance confidences from
    /// an attached DSpark drafter starting at `last_token`.
    fn dspark_draft(&mut self, _last_token: u32, _max_drafts: usize) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        Ok((Vec::new(), Vec::new()))
    }
    /// Returns `true` if the backend caches intermediate states during `verify_tokens*` so
    /// [`commit_verified`](Self::commit_verified) commits any accepted prefix in O(1) without re-prefill.
    fn supports_commit_verified(&self) -> bool {
        false
    }
    /// Maximum number of tokens in a `verify_tokens*` sequence supported by O(1) `commit_verified`.
    fn verify_cap(&self) -> usize {
        usize::MAX
    }
    /// Commits the first `keep` (`1..=verified_len`) tokens from the immediately preceding
    /// `verify_tokens*` call without recomputing target layers.
    fn commit_verified(&mut self, _keep: usize) -> Result<(), ModelError> {
        Err(ModelError::Format("commit_verified not supported by this backend".into()))
    }
}

/// Pure-Rust CPU reference implementation of Ling-3.3-flash.
pub struct Ling3Cpu {
    cfg: Ling3Config,
    max_seq: usize,
    pos: usize,
    rope_pos: u32,
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    layers: Vec<LayerWeights>,
    kda_idx_of_layer: Vec<Option<usize>>,
    csa_idx_of_layer: Vec<Option<usize>>,
    kda_states: Vec<KdaLayerState>,
    csa_states: Vec<CsaLayerState>,
    dspark: Option<Ling3DsparkCpu>,
    embed_bf16: Vec<u8>,
    lm_head_bf16: Vec<u8>,
    pending_verify_snaps: Vec<Ling3Snapshot>,
    pending_verify_ctx: Vec<(usize, Vec<f32>)>,
}

fn matvec_f32_slice(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    for (r, out_r) in out.iter_mut().enumerate().take(rows) {
        let row = &w[r * cols..(r + 1) * cols];
        let mut acc = 0.0f32;
        for (&wi, &xi) in row.iter().zip(x) {
            acc += wi * xi;
        }
        *out_r = acc;
    }
}

fn eval_swiglu(w: &SwiGluWeights, x: &[f32], inter: usize, limit: f32, out: &mut [f32]) {
    let mut gate = vec![0.0f32; inter];
    let mut up = vec![0.0f32; inter];
    let mut act = vec![0.0f32; inter];
    w.gate_proj.matvec(x, &mut gate);
    w.up_proj.matvec(x, &mut up);
    swiglu_clamped(&gate, &up, limit, &mut act);
    w.down_proj.matvec(&act, out);
}

impl Ling3Cpu {
    /// Opens, validates, and loads a Ling-3.3-flash checkpoint from `dir`.
    pub fn load(dir: &Path, max_seq: usize, expert_quant: Ling3ExpertQuant) -> Result<Self, ModelError> {
        let cfg = load_config(dir)?;
        let weights = Weights::open_dir(dir)?;
        Self::new(cfg, &weights, max_seq, expert_quant)
    }

    /// Builds `Ling3Cpu` from an already-loaded config and `Weights`.
    pub fn new(
        cfg: Ling3Config,
        weights: &Weights,
        max_seq: usize,
        expert_quant: Ling3ExpertQuant,
    ) -> Result<Self, ModelError> {
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Format(format!(
                "max_seq ({max_seq}) must be in 1..={}",
                cfg.max_position_embeddings
            )));
        }
        validate_weights(weights, &cfg)?;

        let h = cfg.hidden_size;
        let embed = load_bf16_as_f32(weights, "model.word_embeddings.weight")?;
        let final_norm = load_bf16_as_f32(weights, "model.norm.weight")?;
        let lm_head = load_bf16_as_f32(weights, "lm_head.weight")?;

        let kda_dim = cfg.kda_proj_dim();
        let q_b_out = cfg.num_attention_heads * cfg.qk_head_dim();
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let csa_v_out = cfg.num_attention_heads * cfg.v_head_dim;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kda_idx_of_layer = vec![None; cfg.num_hidden_layers];
        let mut csa_idx_of_layer = vec![None; cfg.num_hidden_layers];
        let mut kda_count = 0usize;
        let mut csa_count = 0usize;

        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            let lp = format!("model.layers.{l}");
            let input_norm = load_bf16_as_f32(weights, &format!("{lp}.input_layernorm.weight"))?;
            let post_attn_norm = load_bf16_as_f32(weights, &format!("{lp}.post_attention_layernorm.weight"))?;
            let ap = format!("{lp}.attention");

            let attn = match kind {
                Ling3LayerKind::Kda => {
                    kda_idx_of_layer[l] = Some(kda_count);
                    kda_count += 1;
                    AttnWeights::Kda(KdaWeights {
                        q_proj: load_linear(weights, &format!("{ap}.q_proj"), kda_dim, h, &cfg)?,
                        k_proj: load_linear(weights, &format!("{ap}.k_proj"), kda_dim, h, &cfg)?,
                        v_proj: load_linear(weights, &format!("{ap}.v_proj"), kda_dim, h, &cfg)?,
                        f_proj: load_linear(weights, &format!("{ap}.f_proj"), kda_dim, h, &cfg)?,
                        g_proj: load_linear(weights, &format!("{ap}.g_proj"), kda_dim, h, &cfg)?,
                        o_proj: load_linear(weights, &format!("{ap}.o_proj"), h, kda_dim, &cfg)?,
                        b_proj: load_bf16_as_f32(weights, &format!("{ap}.b_proj.weight"))?,
                        q_conv1d: load_bf16_as_f32(weights, &format!("{ap}.q_conv1d.weight"))?,
                        k_conv1d: load_bf16_as_f32(weights, &format!("{ap}.k_conv1d.weight"))?,
                        v_conv1d: load_bf16_as_f32(weights, &format!("{ap}.v_conv1d.weight"))?,
                        a_log: load_f32(weights, &format!("{ap}.A_log"))?,
                        dt_bias: load_f32(weights, &format!("{ap}.dt_bias"))?,
                        o_norm: load_bf16_as_f32(weights, &format!("{ap}.o_norm.weight"))?,
                    })
                }
                Ling3LayerKind::Csa => {
                    csa_idx_of_layer[l] = Some(csa_count);
                    csa_count += 1;
                    let ip = format!("{ap}.indexer");
                    AttnWeights::Csa(CsaWeights {
                        q_a_proj: load_linear(weights, &format!("{ap}.q_a_proj"), cfg.q_lora_rank, h, &cfg)?,
                        q_a_norm: load_bf16_as_f32(weights, &format!("{ap}.q_a_layernorm.weight"))?,
                        q_b_proj: load_linear(weights, &format!("{ap}.q_b_proj"), q_b_out, cfg.q_lora_rank, &cfg)?,
                        kv_a_proj: load_linear(weights, &format!("{ap}.kv_a_proj_with_mqa"), kv_a_out, h, &cfg)?,
                        kv_a_norm: load_bf16_as_f32(weights, &format!("{ap}.kv_a_layernorm.weight"))?,
                        w_kc: load_bf16_as_f32(weights, &format!("{ap}.w_kc"))?,
                        w_vc: load_bf16_as_f32(weights, &format!("{ap}.w_vc"))?,
                        g_proj: load_bf16_as_f32(weights, &format!("{ap}.g_proj.weight"))?,
                        dense: load_linear(weights, &format!("{ap}.dense"), h, csa_v_out, &cfg)?,
                        idx_wq_b: load_bf16_as_f32(weights, &format!("{ip}.wq_b.weight"))?,
                        idx_wk: load_bf16_as_f32(weights, &format!("{ip}.wk.weight"))?,
                        idx_wk_gate: load_bf16_as_f32(weights, &format!("{ip}.wk_gate.weight"))?,
                        idx_wk_gate_ape: load_bf16_as_f32(weights, &format!("{ip}.wk_gate_ape"))?,
                        idx_k_norm_w: load_bf16_as_f32(weights, &format!("{ip}.k_norm.weight"))?,
                        idx_k_norm_b: load_bf16_as_f32(weights, &format!("{ip}.k_norm.bias"))?,
                        idx_weights_proj: load_bf16_as_f32(weights, &format!("{ip}.weights_proj.weight"))?,
                    })
                }
            };

            let mp = format!("{lp}.mlp");
            let mlp = if !cfg.is_moe_layer(l) {
                let inter = cfg.intermediate_size;
                MlpWeights::Dense(SwiGluWeights {
                    gate_proj: load_linear(weights, &format!("{mp}.gate_proj"), inter, h, &cfg)?,
                    up_proj: load_linear(weights, &format!("{mp}.up_proj"), inter, h, &cfg)?,
                    down_proj: load_linear(weights, &format!("{mp}.down_proj"), h, inter, &cfg)?,
                })
            } else {
                let router_w = load_bf16_as_f32(weights, &format!("{mp}.gate.weight"))?;
                let router_bias = load_f32(weights, &format!("{mp}.gate.expert_bias"))?;
                let si = cfg.moe_shared_expert_intermediate_size;
                let shared = SwiGluWeights {
                    gate_proj: load_linear(weights, &format!("{mp}.shared_experts.gate_proj"), si, h, &cfg)?,
                    up_proj: load_linear(weights, &format!("{mp}.shared_experts.up_proj"), si, h, &cfg)?,
                    down_proj: load_linear(weights, &format!("{mp}.shared_experts.down_proj"), h, si, &cfg)?,
                };
                let ei = cfg.moe_intermediate_size;
                let mut experts = Vec::with_capacity(cfg.num_experts);
                for e in 0..cfg.num_experts {
                    let ep = format!("{mp}.experts.{e}");
                    experts.push(SwiGluWeights {
                        gate_proj: load_routed_expert_linear(
                            weights,
                            &format!("{ep}.gate_proj"),
                            ei,
                            h,
                            &cfg,
                            expert_quant,
                        )?,
                        up_proj: load_routed_expert_linear(
                            weights,
                            &format!("{ep}.up_proj"),
                            ei,
                            h,
                            &cfg,
                            expert_quant,
                        )?,
                        down_proj: load_routed_expert_linear(
                            weights,
                            &format!("{ep}.down_proj"),
                            h,
                            ei,
                            &cfg,
                            expert_quant,
                        )?,
                    });
                }
                MlpWeights::Moe { router_w, router_bias, shared, experts }
            };

            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                attn,
                mlp,
                expert_swiglu_limit: cfg.expert_swiglu_limits[l],
                share_expert_swiglu_limit: cfg.share_expert_swiglu_limits[l],
            });
        }

        let kda_states = Self::fresh_kda_states(&cfg, kda_count);
        let csa_states = Self::fresh_csa_states(&cfg, csa_count);

        Ok(Self {
            cfg,
            max_seq,
            pos: 0,
            rope_pos: 0,
            embed,
            final_norm,
            lm_head,
            layers,
            kda_idx_of_layer,
            csa_idx_of_layer,
            kda_states,
            csa_states,
            dspark: None,
            embed_bf16: Vec::new(),
            lm_head_bf16: Vec::new(),
            pending_verify_snaps: Vec::new(),
            pending_verify_ctx: Vec::new(),
        })
    }

    /// Attaches an official `Ling-3.3-flash-dspark` drafter directory to this CPU model.
    pub fn attach_dspark(&mut self, dspark_dir: &Path) -> Result<(), ModelError> {
        let ds = Ling3DsparkCpu::load(dspark_dir, &self.cfg)?;
        self.embed_bf16 = self.embed.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        self.lm_head_bf16 = self.lm_head.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect();
        self.dspark = Some(ds);
        Ok(())
    }

    fn fresh_kda_states(cfg: &Ling3Config, count: usize) -> Vec<KdaLayerState> {
        let proj_dim = cfg.kda_proj_dim();
        let conv_hist = proj_dim * (cfg.short_conv_kernel_size - 1);
        let rec_len = cfg.num_attention_heads * cfg.head_dim * cfg.head_dim;
        (0..count)
            .map(|_| KdaLayerState {
                q_conv: vec![0.0; conv_hist],
                k_conv: vec![0.0; conv_hist],
                v_conv: vec![0.0; conv_hist],
                recurrent: vec![0.0; rec_len],
            })
            .collect()
    }

    fn fresh_csa_states(cfg: &Ling3Config, count: usize) -> Vec<CsaLayerState> {
        let half_rope = cfg.qk_rope_head_dim / 2;
        let ratio = cfg.index_compress_ratio;
        let idim = cfg.index_head_dim;
        (0..count)
            .map(|_| CsaLayerState {
                kv_cache: Vec::new(),
                raw_cos: vec![0.0; ratio * half_rope],
                raw_sin: vec![0.0; ratio * half_rope],
                raw_wk: vec![0.0; ratio * idim],
                raw_wk_gate: vec![0.0; ratio * idim],
                raw_count: 0,
                pooled_keys: Vec::new(),
            })
            .collect()
    }

    fn forward_token(
        &mut self,
        token: u32,
        need_logits: bool,
        inject_dspark: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        let tok = token as usize;
        if tok >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("token id {tok} >= vocab_size {}", self.cfg.vocab_size)));
        }
        let h = self.cfg.hidden_size;
        let hidden = self.embed[tok * h..(tok + 1) * h].to_vec();
        let rp = self.rope_pos;
        self.rope_pos = rp.saturating_add(1);
        self.forward_one(hidden, [rp, rp, rp], need_logits, inject_dspark)
    }

    fn forward_one(
        &mut self,
        mut hidden: Vec<f32>,
        rope_pos: Ling3RopePos,
        need_logits: bool,
        inject_dspark: bool,
    ) -> Result<(Vec<f32>, Vec<f32>), ModelError> {
        if self.pos >= self.max_seq {
            return Err(ModelError::Format(format!("sequence length {} reached max_seq {}", self.pos, self.max_seq)));
        }

        let pos = self.pos;
        let h = self.cfg.hidden_size;
        let mut normed = vec![0.0f32; h];
        let mut attn_out = vec![0.0f32; h];
        let mut mlp_out = vec![0.0f32; h];
        let target_ids: Vec<usize> =
            self.dspark.as_ref().map(|d| d.config().target_layer_ids.clone()).unwrap_or_default();
        let mut captured_ctx = vec![0.0f32; target_ids.len() * h];

        let (cos, sin) = if rope_pos[0] == rope_pos[1] && rope_pos[1] == rope_pos[2] {
            rope_cos_sin(rope_pos[0] as usize, self.cfg.qk_rope_head_dim, self.cfg.rope_theta)
        } else {
            ling3_mrope_cos_sin(rope_pos, self.cfg.qk_rope_head_dim, self.cfg.mrope_section, self.cfg.rope_theta)
        };
        let half_rope = cos.len();

        for l in 0..self.cfg.num_hidden_layers {
            let layer = &self.layers[l];
            rms_norm(&hidden, &layer.input_norm, self.cfg.rms_norm_eps, &mut normed);

            match &layer.attn {
                AttnWeights::Kda(kw) => {
                    let kda_dim = self.cfg.kda_proj_dim();
                    let nh = self.cfg.num_attention_heads;
                    let hd = self.cfg.head_dim;
                    let ksz = self.cfg.short_conv_kernel_size;
                    let mut q_raw = vec![0.0f32; kda_dim];
                    let mut k_raw = vec![0.0f32; kda_dim];
                    let mut v_raw = vec![0.0f32; kda_dim];
                    let mut f_raw = vec![0.0f32; kda_dim];
                    let mut g_raw = vec![0.0f32; kda_dim];
                    let mut b_raw = vec![0.0f32; nh];
                    kw.q_proj.matvec(&normed, &mut q_raw);
                    kw.k_proj.matvec(&normed, &mut k_raw);
                    kw.v_proj.matvec(&normed, &mut v_raw);
                    kw.f_proj.matvec(&normed, &mut f_raw);
                    kw.g_proj.matvec(&normed, &mut g_raw);
                    matvec_f32_slice(&kw.b_proj, &normed, nh, h, &mut b_raw);
                    for b in &mut b_raw {
                        *b = 1.0 / (1.0 + (-*b).exp());
                    }

                    let st = &mut self.kda_states[self.kda_idx_of_layer[l].unwrap()];
                    let mut q_c = vec![0.0f32; kda_dim];
                    let mut k_c = vec![0.0f32; kda_dim];
                    let mut v_c = vec![0.0f32; kda_dim];
                    kda_conv1d_silu_step(&q_raw, &kw.q_conv1d, &mut st.q_conv, kda_dim, ksz, &mut q_c);
                    kda_conv1d_silu_step(&k_raw, &kw.k_conv1d, &mut st.k_conv, kda_dim, ksz, &mut k_c);
                    kda_conv1d_silu_step(&v_raw, &kw.v_conv1d, &mut st.v_conv, kda_dim, ksz, &mut v_c);

                    let mut kda_y = vec![0.0f32; kda_dim];
                    kda_recurrent_step(
                        &q_c,
                        &k_c,
                        &v_c,
                        &f_raw,
                        &b_raw,
                        &g_raw,
                        &kw.a_log,
                        &kw.dt_bias,
                        &kw.o_norm,
                        &mut st.recurrent,
                        nh,
                        hd,
                        self.cfg.kda_lower_bound,
                        self.cfg.rms_norm_eps,
                        &mut kda_y,
                    );
                    kw.o_proj.matvec(&kda_y, &mut attn_out);
                }
                AttnWeights::Csa(cw) => {
                    let nh = self.cfg.num_attention_heads;
                    let qlora_dim = self.cfg.q_lora_rank;
                    let kvlora = self.cfg.kv_lora_rank;
                    let nope = self.cfg.qk_nope_head_dim;
                    let rope = self.cfg.qk_rope_head_dim;
                    let qk_hd = nope + rope;
                    let vd = self.cfg.v_head_dim;

                    let mut q_a = vec![0.0f32; qlora_dim];
                    let mut q_lora = vec![0.0f32; qlora_dim];
                    cw.q_a_proj.matvec(&normed, &mut q_a);
                    rms_norm(&q_a, &cw.q_a_norm, self.cfg.rms_norm_eps, &mut q_lora);

                    let mut q_b = vec![0.0f32; nh * qk_hd];
                    cw.q_b_proj.matvec(&q_lora, &mut q_b);
                    let mut q_pass = vec![0.0f32; nh * nope];
                    let mut q_rot = vec![0.0f32; nh * rope];
                    for head in 0..nh {
                        q_pass[head * nope..(head + 1) * nope].copy_from_slice(&q_b[head * qk_hd..head * qk_hd + nope]);
                        let qr = &mut q_rot[head * rope..(head + 1) * rope];
                        qr.copy_from_slice(&q_b[head * qk_hd + nope..(head + 1) * qk_hd]);
                        apply_rope_interleave_inplace(qr, &cos, &sin);
                    }

                    let mut kv_a = vec![0.0f32; kvlora + rope];
                    cw.kv_a_proj.matvec(&normed, &mut kv_a);
                    let mut latent = vec![0.0f32; kvlora];
                    rms_norm(&kv_a[..kvlora], &cw.kv_a_norm, self.cfg.rms_norm_eps, &mut latent);
                    let mut k_rot = kv_a[kvlora..kvlora + rope].to_vec();
                    apply_rope_interleave_inplace(&mut k_rot, &cos, &sin);

                    let st = &mut self.csa_states[self.csa_idx_of_layer[l].unwrap()];
                    st.kv_cache.extend_from_slice(&latent);
                    st.kv_cache.extend_from_slice(&k_rot);

                    // Update CSA indexer raw features and pool completed `ratio`-token blocks.
                    let ratio = self.cfg.index_compress_ratio;
                    let idim = self.cfg.index_head_dim;
                    let inh = self.cfg.index_n_heads;
                    let slot = st.raw_count;
                    st.raw_cos[slot * half_rope..(slot + 1) * half_rope].copy_from_slice(&cos);
                    st.raw_sin[slot * half_rope..(slot + 1) * half_rope].copy_from_slice(&sin);
                    matvec_f32_slice(&cw.idx_wk, &normed, idim, h, &mut st.raw_wk[slot * idim..(slot + 1) * idim]);
                    matvec_f32_slice(
                        &cw.idx_wk_gate,
                        &normed,
                        idim,
                        h,
                        &mut st.raw_wk_gate[slot * idim..(slot + 1) * idim],
                    );
                    st.raw_count += 1;
                    if st.raw_count == ratio {
                        let mut pooled = vec![0.0f32; idim];
                        csa_indexer_pool_block(
                            &st.raw_wk,
                            &st.raw_wk_gate,
                            &cw.idx_wk_gate_ape,
                            &cw.idx_k_norm_w,
                            &cw.idx_k_norm_b,
                            &st.raw_cos[..half_rope],
                            &st.raw_sin[..half_rope],
                            ratio,
                            idim,
                            self.cfg.index_k_norm_eps,
                            &mut pooled,
                        );
                        st.pooled_keys.extend_from_slice(&pooled);
                        st.raw_count = 0;
                    }

                    let budget = self.cfg.index_block_budget();
                    let selected = if pos + 1 < (budget + 1) * ratio {
                        (0..=pos).collect::<Vec<_>>()
                    } else {
                        let mut iq = vec![0.0f32; inh * idim];
                        matvec_f32_slice(&cw.idx_wq_b, &q_lora, inh * idim, qlora_dim, &mut iq);
                        for ih in 0..inh {
                            apply_rope_interleave_inplace(&mut iq[ih * idim..(ih + 1) * idim], &cos, &sin);
                        }
                        let mut iw = vec![0.0f32; inh];
                        matvec_f32_slice(&cw.idx_weights_proj, &normed, inh, h, &mut iw);
                        csa_indexer_select_tokens(&iq, &iw, &st.pooled_keys, inh, idim, ratio, budget, pos)
                    };

                    let mut g_head = vec![0.0f32; nh];
                    matvec_f32_slice(&cw.g_proj, &normed, nh, h, &mut g_head);
                    let mut csa_y = vec![0.0f32; nh * vd];
                    csa_mla_attention(
                        &q_pass,
                        &q_rot,
                        &cw.w_kc,
                        &cw.w_vc,
                        &st.kv_cache,
                        &g_head,
                        &selected,
                        nh,
                        nope,
                        rope,
                        kvlora,
                        vd,
                        &mut csa_y,
                    );
                    cw.dense.matvec(&csa_y, &mut attn_out);
                }
            }

            for i in 0..h {
                hidden[i] += attn_out[i];
            }

            rms_norm(&hidden, &layer.post_attn_norm, self.cfg.rms_norm_eps, &mut normed);
            match &layer.mlp {
                MlpWeights::Dense(w) => {
                    eval_swiglu(w, &normed, self.cfg.intermediate_size, 0.0, &mut mlp_out);
                }
                MlpWeights::Moe { router_w, router_bias, shared, experts } => {
                    eval_swiglu(
                        shared,
                        &normed,
                        self.cfg.moe_shared_expert_intermediate_size,
                        layer.share_expert_swiglu_limit,
                        &mut mlp_out,
                    );
                    let mut r_logits = vec![0.0f32; self.cfg.num_experts];
                    matvec_f32_slice(router_w, &normed, self.cfg.num_experts, h, &mut r_logits);
                    let chosen = moe_group_limited_topk(
                        &r_logits,
                        router_bias,
                        self.cfg.n_group,
                        self.cfg.topk_group,
                        self.cfg.num_experts_per_tok,
                        self.cfg.routed_scaling_factor,
                    );
                    let mut exp_out = vec![0.0f32; h];
                    for (eid, wt) in chosen {
                        eval_swiglu(
                            &experts[eid],
                            &normed,
                            self.cfg.moe_intermediate_size,
                            layer.expert_swiglu_limit,
                            &mut exp_out,
                        );
                        for i in 0..h {
                            mlp_out[i] += wt * exp_out[i];
                        }
                    }
                }
            }
            for i in 0..h {
                hidden[i] += mlp_out[i];
            }
            for (slot, &tid) in target_ids.iter().enumerate() {
                if l == tid {
                    captured_ctx[slot * h..(slot + 1) * h].copy_from_slice(&hidden);
                }
            }
        }

        self.pos += 1;
        if inject_dspark {
            if let Some(ds) = &mut self.dspark {
                ds.inject_target_kv(std::slice::from_ref(&captured_ctx), pos)?;
            }
        }
        if !need_logits {
            return Ok((Vec::new(), captured_ctx));
        }
        rms_norm(&hidden, &self.final_norm, self.cfg.rms_norm_eps, &mut normed);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        matvec_f32_slice(&self.lm_head, &normed, self.cfg.vocab_size, h, &mut logits);
        Ok((logits, captured_ctx))
    }

    /// Greedy generation helper for `dluth generate`.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Format("generate requires a non-empty prompt".into()));
        }
        let mut logits = self.prefill(prompt)?;
        let mut generated = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            let next = argmax(&logits);
            generated.push(next);
            on_token(next);
            if next == eos {
                break;
            }
            if generated.len() < max_new {
                logits = self.step(next)?;
            }
        }
        Ok(generated)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

impl Ling3Ops for Ling3Cpu {
    fn config(&self) -> &Ling3Config {
        &self.cfg
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn rope_pos(&self) -> u32 {
        self.rope_pos
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.rope_pos = 0;
        self.kda_states = Self::fresh_kda_states(&self.cfg, self.kda_states.len());
        self.csa_states = Self::fresh_csa_states(&self.cfg, self.csa_states.len());
        if let Some(ds) = &mut self.dspark {
            ds.reset();
        }
        self.pending_verify_snaps.clear();
        self.pending_verify_ctx.clear();
    }

    fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        self.pending_verify_snaps.clear();
        self.pending_verify_ctx.clear();
        Ok(self.forward_token(token, true, true)?.0)
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill requires at least one token".into()));
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(ModelError::Format(format!(
                "prefill of {} tokens at pos {} exceeds max_seq {}",
                tokens.len(),
                self.pos,
                self.max_seq
            )));
        }
        self.pending_verify_snaps.clear();
        self.pending_verify_ctx.clear();
        let last = tokens.len() - 1;
        for &tok in &tokens[..last] {
            let _ = self.forward_token(tok, false, true)?;
        }
        Ok(self.forward_token(tokens[last], true, true)?.0)
    }

    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(ModelError::Format(format!(
                "prefill of {} tokens at pos {} exceeds max_seq {}",
                tokens.len(),
                self.pos,
                self.max_seq
            )));
        }
        self.pending_verify_snaps.clear();
        self.pending_verify_ctx.clear();
        for &tok in tokens {
            let _ = self.forward_token(tok, false, true)?;
        }
        Ok(())
    }

    fn prefill_multimodal(
        &mut self,
        tokens: &[u32],
        visual_embeds: &[f32],
        rope_positions: &[Ling3RopePos],
        compute_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return if compute_logits {
                Err(ModelError::Format("prefill_multimodal with compute_logits requires at least one token".into()))
            } else {
                Ok(Vec::new())
            };
        }
        if rope_positions.len() != tokens.len() {
            return Err(ModelError::Format(format!(
                "rope_positions len {} != tokens len {}",
                rope_positions.len(),
                tokens.len()
            )));
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(ModelError::Format(format!(
                "prefill_multimodal of {} tokens at pos {} exceeds max_seq {}",
                tokens.len(),
                self.pos,
                self.max_seq
            )));
        }
        let h = self.cfg.hidden_size;
        if !visual_embeds.len().is_multiple_of(h) {
            return Err(ModelError::Format(format!(
                "visual_embeds length {} not divisible by hidden_size {h}",
                visual_embeds.len()
            )));
        }
        let n_vis = visual_embeds.len() / h;
        let img_id = self.cfg.image_token_id;
        let vid_id = self.cfg.video_token_id;
        let expected_vis = tokens.iter().filter(|&&t| Some(t) == img_id || Some(t) == vid_id).count();
        if expected_vis != n_vis {
            return Err(ModelError::Format(format!(
                "visual placeholder count {expected_vis} != visual_embeds rows {n_vis}"
            )));
        }
        self.pending_verify_snaps.clear();
        self.pending_verify_ctx.clear();

        let last = tokens.len() - 1;
        let mut vis_cursor = 0usize;
        let mut max_rope = self.rope_pos.saturating_sub(1);
        let mut has_any_rope = self.rope_pos > 0;
        let mut final_logits = Vec::new();
        for (i, (&tok, &rp)) in tokens.iter().zip(rope_positions).enumerate() {
            let hidden = if Some(tok) == img_id || Some(tok) == vid_id {
                let row = visual_embeds[vis_cursor * h..(vis_cursor + 1) * h].to_vec();
                vis_cursor += 1;
                row
            } else {
                let tid = tok as usize;
                if tid >= self.cfg.vocab_size {
                    return Err(ModelError::Format(format!("token id {tid} >= vocab_size {}", self.cfg.vocab_size)));
                }
                self.embed[tid * h..(tid + 1) * h].to_vec()
            };
            let m = rp[0].max(rp[1]).max(rp[2]);
            if !has_any_rope || m > max_rope {
                max_rope = m;
                has_any_rope = true;
            }
            let want_logits = compute_logits && i == last;
            let (logits, _) = self.forward_one(hidden, rp, want_logits, true)?;
            if want_logits {
                final_logits = logits;
            }
        }
        if has_any_rope {
            self.rope_pos = max_rope.saturating_add(1);
        }
        Ok(final_logits)
    }

    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if self.pos + tokens.len() > self.max_seq {
            return Err(ModelError::Format(format!(
                "verify_tokens of {} tokens at pos {} exceeds max_seq {}",
                tokens.len(),
                self.pos,
                self.max_seq
            )));
        }
        self.pending_verify_snaps.clear();
        self.pending_verify_ctx.clear();
        let has_ds = self.dspark.is_some();
        let mut all = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let p = self.pos;
            let (logits, ctx) = self.forward_token(tok, true, false)?;
            all.push(logits);
            self.pending_verify_snaps.push(Ling3Snapshot {
                id: 0,
                pos: self.pos,
                rope_pos: self.rope_pos,
                kda: self.kda_states.clone(),
                csa: self.csa_states.clone(),
                dspark: None,
            });
            if has_ds {
                self.pending_verify_ctx.push((p, ctx));
            }
        }
        Ok(all)
    }

    fn snapshot(&self) -> Result<Ling3Snapshot, ModelError> {
        Ok(Ling3Snapshot {
            id: 0,
            pos: self.pos,
            rope_pos: self.rope_pos,
            kda: self.kda_states.clone(),
            csa: self.csa_states.clone(),
            dspark: self.dspark.as_ref().map(Ling3DsparkCpu::snapshot),
        })
    }

    fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), ModelError> {
        if snap.kda.len() != self.kda_states.len() || snap.csa.len() != self.csa_states.len() {
            return Err(ModelError::Format("Ling3Snapshot layer count mismatch".into()));
        }
        self.pos = snap.pos;
        self.rope_pos = snap.rope_pos;
        self.kda_states = snap.kda.clone();
        self.csa_states = snap.csa.clone();
        if let (Some(ds), Some(ds_snap)) = (&mut self.dspark, &snap.dspark) {
            ds.restore(ds_snap);
        }
        self.pending_verify_snaps.clear();
        self.pending_verify_ctx.clear();
        Ok(())
    }

    fn dspark_block_size(&self) -> usize {
        self.dspark.as_ref().map_or(0, |d| d.config().block_size)
    }

    fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        let Some(ds) = &self.dspark else {
            return Ok((Vec::new(), Vec::new()));
        };
        ds.draft_block(last_token, self.pos, &self.embed_bf16, &self.lm_head_bf16, max_drafts)
    }

    fn supports_commit_verified(&self) -> bool {
        true
    }

    fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        if keep == 0 || keep > self.pending_verify_snaps.len() {
            return Err(ModelError::Format(format!(
                "commit_verified keep={keep} out of range 1..={}",
                self.pending_verify_snaps.len()
            )));
        }
        let target_snap = &self.pending_verify_snaps[keep - 1];
        self.pos = target_snap.pos;
        self.rope_pos = target_snap.rope_pos;
        self.kda_states = target_snap.kda.clone();
        self.csa_states = target_snap.csa.clone();
        if let Some(ds) = &mut self.dspark {
            for (p, ctx) in self.pending_verify_ctx.iter().take(keep) {
                ds.inject_target_kv(std::slice::from_ref(ctx), *p)?;
            }
        }
        self.pending_verify_snaps.clear();
        self.pending_verify_ctx.clear();
        Ok(())
    }
}

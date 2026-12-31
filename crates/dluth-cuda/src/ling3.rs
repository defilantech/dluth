//! CUDA (Blackwell `sm_121a`) backend for Ling-3.3-flash (`bailing_moe_v3_vl` / `bailing_hybrid`).
//!
//! Supports both single-GPU and multi-node `EP=N` / `TP=N` execution over [`Comm`] (e.g. RoCE v2
//! [`crate::rdma::RdmaComm`] on 3x GB10):
//! - Routed MoE experts are sharded by expert index (`EP=N`, e.g. `171/171/170` per rank for 512
//!   experts on 3x GB10) and optionally quantized on-load on the GPU from 2D FP8 to NVFP4
//!   (`4.5 bpw`, `block=16` E4M3 + F32 factor) or MXFP4 (`4.25 bpw`, `block=32` UE8M0).
//! - Non-expert weights stay in native FP8/BF16 with `TP=N` sharding across attention heads
//!   (head-pair aligned to `fp8_block_rows`, e.g. `22/22/20` on 3x GB10), dense/shared MLP
//!   intermediates (block aligned), and `lm_head` vocabulary rows.
//! - 63 KDA layers run with register-resident recurrent state updates (`l3_kda_recurrent_d128_batch`),
//!   and 9 CSA layers run absorbed MLA + 4x softmax-weighted pooling sparse indexing on device.

use crate::device::{CudaDevice, MappedBuffer};
use crate::module::{Kernel, Module};
use dluth_core::{Backend, Buffer};
use dluth_kernels::ling3::rope_cos_sin;
use dluth_model::comm::{Comm, SingleRankComm};
use dluth_model::ling3::config::{load_config, validate_weights, Ling3Config, Ling3LayerKind, Ling3WeightFormat};
use dluth_model::ling3::model::{CsaLayerState, KdaLayerState, Ling3ExpertQuant, Ling3Ops, Ling3Snapshot};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;

fn cuda_err(e: impl std::fmt::Display) -> ModelError {
    ModelError::Device(e.to_string())
}

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding bytes and any bit pattern is valid as `u8`; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn f32_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    // SAFETY: `f32` has no padding bytes and `s` is exclusively borrowed; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn u32_as_bytes(s: &[u32]) -> &[u8] {
    // SAFETY: `u32` has no padding bytes; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn u32_as_bytes_mut(s: &mut [u32]) -> &mut [u8] {
    // SAFETY: `u32` has no padding bytes and `s` is exclusively borrowed; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

/// RAII device buffer wrapper that frees its `Buffer` on drop.
struct DevBuf<'d> {
    dev: &'d CudaDevice,
    buf: Buffer,
}

impl<'d> DevBuf<'d> {
    fn alloc(dev: &'d CudaDevice, bytes: usize) -> Result<Self, ModelError> {
        let buf = dev.alloc(bytes.max(16)).map_err(cuda_err)?;
        Ok(Self { dev, buf })
    }

    fn alloc_zeroed(dev: &'d CudaDevice, bytes: usize) -> Result<Self, ModelError> {
        let n = bytes.max(16);
        let db = Self::alloc(dev, n)?;
        let zeros = vec![0u8; n];
        dev.upload(&db.buf, &zeros).map_err(cuda_err)?;
        Ok(db)
    }

    fn upload(dev: &'d CudaDevice, bytes: &[u8]) -> Result<Self, ModelError> {
        let db = Self::alloc(dev, bytes.len())?;
        if !bytes.is_empty() {
            dev.upload(&db.buf, bytes).map_err(cuda_err)?;
        }
        Ok(db)
    }

    fn ptr(&self) -> u64 {
        self.buf.handle
    }
}

impl Drop for DevBuf<'_> {
    fn drop(&mut self) {
        let _ = self.dev.free(self.buf);
    }
}

/// RAII host-pinned zero-copy device-mapped buffer (`CU_MEMHOSTALLOC_DEVICEMAP`).
struct DevMapped<'d> {
    dev: &'d CudaDevice,
    buf: Option<MappedBuffer>,
}

impl<'d> DevMapped<'d> {
    fn alloc(dev: &'d CudaDevice, bytes: usize) -> Result<Self, ModelError> {
        let mb = dev.alloc_mapped(bytes.max(16)).map_err(cuda_err)?;
        Ok(Self { dev, buf: Some(mb) })
    }

    fn ptr(&self) -> u64 {
        self.buf.as_ref().expect("live DevMapped").device_buffer().handle
    }

    fn as_f32_mut(&mut self, len: usize) -> &mut [f32] {
        self.buf.as_mut().expect("live DevMapped").as_f32_mut(len)
    }

    fn as_u32_mut(&mut self, len: usize) -> &mut [u32] {
        let f = self.as_f32_mut(len);
        // SAFETY: `f32` and `u32` have identical size (4) and alignment (4); `f` is uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(f.as_mut_ptr() as *mut u32, len) }
    }

    fn zero_bytes(&mut self, bytes: usize) {
        let n = bytes.div_ceil(4);
        self.as_f32_mut(n).fill(0.0);
    }
}

impl Drop for DevMapped<'_> {
    fn drop(&mut self) {
        if let Some(mb) = self.buf.take() {
            let _ = self.dev.free_mapped(mb);
        }
    }
}

/// Balanced uneven partition of `total` units across `world_size` ranks: `(start, count)`.
fn balanced_partition(total: usize, rank: usize, world_size: usize) -> (usize, usize) {
    let base = total / world_size;
    let rem = total % world_size;
    let start = rank * base + rank.min(rem);
    let count = base + usize::from(rank < rem);
    (start, count)
}

fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Head shard `(head_start, head_count)` aligned so `head_count * qk_head_dim` and `head_count * head_dim`
/// are exact multiples of `fp8_block_rows` / `fp8_block_cols`.
///
/// For Ling-3.3-flash (`64` heads, `qk_head_dim=192`, `block=128`), `unit=2`, yielding `(22, 22, 20)`
/// across `3` ranks.
pub fn head_partition(cfg: &Ling3Config, rank: usize, world_size: usize) -> (usize, usize) {
    let br = cfg.fp8_block_rows.max(1);
    let unit_qk = br / gcd(cfg.qk_head_dim(), br);
    let unit_kda = br / gcd(cfg.head_dim, br);
    let unit_v = br / gcd(cfg.v_head_dim, br);
    let mut unit = unit_qk;
    unit = unit * unit_kda / gcd(unit, unit_kda);
    unit = unit * unit_v / gcd(unit, unit_v);
    let groups = cfg.num_attention_heads / unit;
    let (g0, gc) = balanced_partition(groups, rank, world_size);
    (g0 * unit, gc * unit)
}

/// Estimates per-rank worst-case device bytes for `Ling3Cuda` at `(world_size, max_seq, expert_quant)`.
pub fn estimate_device_bytes(
    cfg: &Ling3Config,
    max_seq: usize,
    world_size: usize,
    expert_quant: Ling3ExpertQuant,
) -> usize {
    let w = world_size.max(1);
    let h = cfg.hidden_size;
    let (_, local_nh) = head_partition(cfg, 0, w);
    let (_, local_exp) = balanced_partition(cfg.num_experts, 0, w);
    let (_, local_vocab) = balanced_partition(cfg.vocab_size, 0, w);
    let n_kda = cfg.layer_kinds.iter().filter(|&&k| k == Ling3LayerKind::Kda).count();
    let n_csa = cfg.layer_kinds.iter().filter(|&&k| k == Ling3LayerKind::Csa).count();
    let n_dense = cfg.first_k_dense_replace;
    let n_moe = cfg.num_hidden_layers - n_dense;

    let dense_bpe = if cfg.weight_format == Ling3WeightFormat::Bf16 { 2 } else { 1 };
    let kda_attn = n_kda * (6 * local_nh * cfg.head_dim * h * dense_bpe + local_nh * h * 2);
    let csa_attn = n_csa
        * ((cfg.q_lora_rank * h
            + local_nh * cfg.qk_head_dim() * cfg.q_lora_rank
            + (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * h
            + h * local_nh * cfg.v_head_dim)
            * dense_bpe
            + (local_nh * cfg.qk_nope_head_dim * cfg.kv_lora_rank
                + local_nh * cfg.kv_lora_rank * cfg.v_head_dim
                + local_nh * h)
                * 2);
    let dense_mlp = n_dense * 3 * (cfg.intermediate_size / w) * h * dense_bpe;
    let shared_mlp = n_moe * 3 * (cfg.moe_shared_expert_intermediate_size / w) * h * dense_bpe;

    let ei = cfg.moe_intermediate_size;
    let exp_mat_bytes = |rows: usize, cols: usize| match (cfg.weight_format, expert_quant) {
        (Ling3WeightFormat::Fp8Block128Nvfp4Experts, _) | (_, Ling3ExpertQuant::Nvfp4) => {
            rows * (cols / 2) + rows * (cols / 16) + 4
        }
        (_, Ling3ExpertQuant::Mxfp4) => rows * (cols / 2) + rows * (cols / 32),
        (Ling3WeightFormat::Fp8Block128, Ling3ExpertQuant::Native) => {
            rows * cols + rows.div_ceil(cfg.fp8_block_rows) * cols.div_ceil(cfg.fp8_block_cols) * 4
        }
        (Ling3WeightFormat::Bf16, Ling3ExpertQuant::Native) => rows * cols * 2,
    };
    let routed = n_moe * local_exp * (2 * exp_mat_bytes(ei, h) + exp_mat_bytes(h, ei));
    let embed_head = (cfg.vocab_size + local_vocab) * h * 2;
    let kda_state = n_kda * local_nh * cfg.head_dim * cfg.head_dim * 4;
    let csa_kv = n_csa
        * (max_seq * (cfg.kv_lora_rank + cfg.qk_rope_head_dim) * 4
            + (max_seq / cfg.index_compress_ratio + 1) * cfg.index_head_dim * 4);
    kda_attn + csa_attn + dense_mlp + shared_mlp + routed + embed_head + kda_state + csa_kv
}

enum DevLinear<'d> {
    Fp8Block2d { w: DevBuf<'d>, scales: DevBuf<'d>, rows: usize, cols: usize, block_rows: usize, block_cols: usize },
    Bf16 { w: DevBuf<'d>, rows: usize, cols: usize },
}

impl<'d> DevLinear<'d> {
    fn load(
        dev: &'d CudaDevice,
        w: &Weights,
        prefix: &str,
        rows: usize,
        cols: usize,
        cfg: &Ling3Config,
    ) -> Result<Self, ModelError> {
        match cfg.weight_format {
            Ling3WeightFormat::Bf16 => {
                Ok(DevLinear::Bf16 { w: DevBuf::upload(dev, w.bytes(&format!("{prefix}.weight"))?)?, rows, cols })
            }
            Ling3WeightFormat::Fp8Block128 | Ling3WeightFormat::Fp8Block128Nvfp4Experts => Ok(DevLinear::Fp8Block2d {
                w: DevBuf::upload(dev, w.bytes(&format!("{prefix}.weight"))?)?,
                scales: DevBuf::upload(dev, w.bytes(&format!("{prefix}.weight_scale_inv"))?)?,
                rows,
                cols,
                block_rows: cfg.fp8_block_rows,
                block_cols: cfg.fp8_block_cols,
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_row_slice(
        dev: &'d CudaDevice,
        w: &Weights,
        prefix: &str,
        rows_total: usize,
        cols: usize,
        row_start: usize,
        row_count: usize,
        cfg: &Ling3Config,
    ) -> Result<Option<Self>, ModelError> {
        if row_count == 0 {
            return Ok(None);
        }
        if row_start == 0 && row_count == rows_total {
            return Self::load(dev, w, prefix, rows_total, cols, cfg).map(Some);
        }
        match cfg.weight_format {
            Ling3WeightFormat::Bf16 => {
                let raw = w.bytes(&format!("{prefix}.weight"))?;
                Ok(Some(DevLinear::Bf16 {
                    w: DevBuf::upload(dev, &raw[row_start * cols * 2..(row_start + row_count) * cols * 2])?,
                    rows: row_count,
                    cols,
                }))
            }
            Ling3WeightFormat::Fp8Block128 | Ling3WeightFormat::Fp8Block128Nvfp4Experts => {
                let br = cfg.fp8_block_rows;
                let bc = cfg.fp8_block_cols;
                debug_assert!(row_start.is_multiple_of(br) && row_count.is_multiple_of(br));
                let raw = w.bytes(&format!("{prefix}.weight"))?;
                let sc_raw = w.bytes(&format!("{prefix}.weight_scale_inv"))?;
                let sc_cols = cols.div_ceil(bc);
                let sr0 = row_start / br;
                let sr1 = (row_start + row_count) / br;
                Ok(Some(DevLinear::Fp8Block2d {
                    w: DevBuf::upload(dev, &raw[row_start * cols..(row_start + row_count) * cols])?,
                    scales: DevBuf::upload(dev, &sc_raw[sr0 * sc_cols * 4..sr1 * sc_cols * 4])?,
                    rows: row_count,
                    cols,
                    block_rows: br,
                    block_cols: bc,
                }))
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn load_col_slice(
        dev: &'d CudaDevice,
        w: &Weights,
        prefix: &str,
        rows: usize,
        cols_total: usize,
        col_start: usize,
        col_count: usize,
        cfg: &Ling3Config,
    ) -> Result<Option<Self>, ModelError> {
        if col_count == 0 {
            return Ok(None);
        }
        if col_start == 0 && col_count == cols_total {
            return Self::load(dev, w, prefix, rows, cols_total, cfg).map(Some);
        }
        match cfg.weight_format {
            Ling3WeightFormat::Bf16 => {
                let raw = w.bytes(&format!("{prefix}.weight"))?;
                let mut out = Vec::with_capacity(rows * col_count * 2);
                for r in 0..rows {
                    let off = (r * cols_total + col_start) * 2;
                    out.extend_from_slice(&raw[off..off + col_count * 2]);
                }
                Ok(Some(DevLinear::Bf16 { w: DevBuf::upload(dev, &out)?, rows, cols: col_count }))
            }
            Ling3WeightFormat::Fp8Block128 | Ling3WeightFormat::Fp8Block128Nvfp4Experts => {
                let br = cfg.fp8_block_rows;
                let bc = cfg.fp8_block_cols;
                debug_assert!(col_start.is_multiple_of(bc) && col_count.is_multiple_of(bc));
                let raw = w.bytes(&format!("{prefix}.weight"))?;
                let sc_raw = w.bytes(&format!("{prefix}.weight_scale_inv"))?;
                let mut w_out = Vec::with_capacity(rows * col_count);
                for r in 0..rows {
                    let off = r * cols_total + col_start;
                    w_out.extend_from_slice(&raw[off..off + col_count]);
                }
                let sc_rows = rows.div_ceil(br);
                let sc_cols_total = cols_total.div_ceil(bc);
                let sc0 = col_start / bc;
                let scc = col_count / bc;
                let mut s_out = Vec::with_capacity(sc_rows * scc * 4);
                for sr in 0..sc_rows {
                    let off = (sr * sc_cols_total + sc0) * 4;
                    s_out.extend_from_slice(&sc_raw[off..off + scc * 4]);
                }
                Ok(Some(DevLinear::Fp8Block2d {
                    w: DevBuf::upload(dev, &w_out)?,
                    scales: DevBuf::upload(dev, &s_out)?,
                    rows,
                    cols: col_count,
                    block_rows: br,
                    block_cols: bc,
                }))
            }
        }
    }
}

/// Contiguous slab of this rank's `local_exp_count` routed experts for one MoE layer.
enum DevRoutedExperts<'d> {
    Nvfp4 {
        gate_codes: DevBuf<'d>,
        gate_scales: DevBuf<'d>,
        gate_factors: DevBuf<'d>,
        up_codes: DevBuf<'d>,
        up_scales: DevBuf<'d>,
        up_factors: DevBuf<'d>,
        down_codes: DevBuf<'d>,
        down_scales: DevBuf<'d>,
        down_factors: DevBuf<'d>,
    },
    Mxfp4 {
        gate_codes: DevBuf<'d>,
        gate_scales: DevBuf<'d>,
        up_codes: DevBuf<'d>,
        up_scales: DevBuf<'d>,
        down_codes: DevBuf<'d>,
        down_scales: DevBuf<'d>,
    },
    Fp8Block2d {
        gate_w: DevBuf<'d>,
        gate_s: DevBuf<'d>,
        up_w: DevBuf<'d>,
        up_s: DevBuf<'d>,
        down_w: DevBuf<'d>,
        down_s: DevBuf<'d>,
        block_rows: usize,
        block_cols: usize,
    },
    Bf16 {
        gate_w: DevBuf<'d>,
        up_w: DevBuf<'d>,
        down_w: DevBuf<'d>,
    },
}

struct DevKdaLayer<'d> {
    q_proj: Option<DevLinear<'d>>,
    k_proj: Option<DevLinear<'d>>,
    v_proj: Option<DevLinear<'d>>,
    f_proj: Option<DevLinear<'d>>,
    g_proj: Option<DevLinear<'d>>,
    o_proj: Option<DevLinear<'d>>,
    b_proj: Option<DevBuf<'d>>,
    q_conv1d: Option<DevBuf<'d>>,
    k_conv1d: Option<DevBuf<'d>>,
    v_conv1d: Option<DevBuf<'d>>,
    a_log: Option<DevBuf<'d>>,
    dt_bias: Option<DevBuf<'d>>,
    o_norm: DevBuf<'d>,
}

struct DevCsaLayer<'d> {
    q_a_proj: DevLinear<'d>,
    q_a_norm: DevBuf<'d>,
    q_b_proj: Option<DevLinear<'d>>,
    kv_a_proj: DevLinear<'d>,
    kv_a_norm: DevBuf<'d>,
    w_kc: Option<DevBuf<'d>>,
    w_vc: Option<DevBuf<'d>>,
    g_proj: Option<DevBuf<'d>>,
    dense: Option<DevLinear<'d>>,
    idx_wq_b: DevBuf<'d>,
    idx_wk: DevBuf<'d>,
    idx_wk_gate: DevBuf<'d>,
    idx_wk_gate_ape: DevBuf<'d>,
    idx_k_norm_w: DevBuf<'d>,
    idx_k_norm_b: DevBuf<'d>,
    idx_weights_proj: DevBuf<'d>,
}

enum DevAttn<'d> {
    Kda(DevKdaLayer<'d>),
    Csa(DevCsaLayer<'d>),
}

struct DevSwiGluShard<'d> {
    local_inter: usize,
    gate_proj: Option<DevLinear<'d>>,
    up_proj: Option<DevLinear<'d>>,
    down_proj: Option<DevLinear<'d>>,
}

enum DevMlp<'d> {
    Dense(Box<DevSwiGluShard<'d>>),
    Moe {
        router_w: DevBuf<'d>,
        router_bias: DevBuf<'d>,
        shared: Box<DevSwiGluShard<'d>>,
        experts: Option<Box<DevRoutedExperts<'d>>>,
    },
}

struct DevLayer<'d> {
    input_norm: DevBuf<'d>,
    post_attn_norm: DevBuf<'d>,
    attn: DevAttn<'d>,
    mlp: DevMlp<'d>,
    expert_swiglu_limit: f32,
    share_expert_swiglu_limit: f32,
}

struct DevKdaState<'d> {
    q_conv: DevBuf<'d>,
    k_conv: DevBuf<'d>,
    v_conv: DevBuf<'d>,
    recurrent: DevBuf<'d>,
}

struct DevCsaState<'d> {
    kv_cache: DevBuf<'d>,
    raw_wk: DevBuf<'d>,
    raw_wk_gate: DevBuf<'d>,
    raw_pos0: DevBuf<'d>,
    raw_count: DevBuf<'d>,
    pooled_keys: DevBuf<'d>,
}

struct Ling3Kernels<'m> {
    embed_lookup: Kernel<'m>,
    rmsnorm: Kernel<'m>,
    add_residual: Kernel<'m>,
    bf16_matvec: Kernel<'m>,
    bf16_gate_up_swiglu: Kernel<'m>,
    fp8_b2d_matvec: Kernel<'m>,
    fp8_b2d_gate_up_swiglu: Kernel<'m>,
    kda_conv1d_silu: Kernel<'m>,
    kda_recurrent_d128: Kernel<'m>,
    kda_recurrent_generic: Kernel<'m>,
    csa_kv_norm_rope_cache: Kernel<'m>,
    csa_q_absorb_rope: Kernel<'m>,
    csa_indexer_pool: Kernel<'m>,
    csa_iq_rope: Kernel<'m>,
    csa_indexer_score_blocks: Kernel<'m>,
    csa_indexer_select_topk: Kernel<'m>,
    csa_mla_attn_gate: Kernel<'m>,
    moe_router_topk: Kernel<'m>,
    moe_nvfp4_gate_up_swiglu: Kernel<'m>,
    moe_nvfp4_down_accum: Kernel<'m>,
    moe_mxfp4_gate_up_swiglu: Kernel<'m>,
    moe_mxfp4_down_accum: Kernel<'m>,
    moe_fp8_gate_up_swiglu: Kernel<'m>,
    moe_fp8_down_accum: Kernel<'m>,
    moe_bf16_gate_up_swiglu: Kernel<'m>,
    moe_bf16_down_accum: Kernel<'m>,
    quant_fp8_nvfp4_factor: Kernel<'m>,
    quant_fp8_to_nvfp4: Kernel<'m>,
    quant_fp8_to_mxfp4: Kernel<'m>,
    act_quant_fp8_g128: Kernel<'m>,
    fp8_b128_tc_gemm: Kernel<'m>,
    argmax_f32: Kernel<'m>,
    filter_near_logits: Kernel<'m>,
}

impl<'m> Ling3Kernels<'m> {
    fn load(m: &'m Module<'_>) -> Result<Self, ModelError> {
        let k = |name: &str| m.kernel(name).map_err(cuda_err);
        Ok(Self {
            embed_lookup: k("l3_embed_lookup_batch")?,
            rmsnorm: k("l3_rmsnorm_batch")?,
            add_residual: k("l3_add_residual")?,
            bf16_matvec: k("l3_bf16_matvec_batch")?,
            bf16_gate_up_swiglu: k("l3_bf16_gate_up_swiglu_batch")?,
            fp8_b2d_matvec: k("l3_fp8_b2d_matvec_batch")?,
            fp8_b2d_gate_up_swiglu: k("l3_fp8_b2d_gate_up_swiglu_batch")?,
            kda_conv1d_silu: k("l3_kda_conv1d_silu_batch")?,
            kda_recurrent_d128: k("l3_kda_recurrent_d128_batch")?,
            kda_recurrent_generic: k("l3_kda_recurrent_generic_batch")?,
            csa_kv_norm_rope_cache: k("l3_csa_kv_norm_rope_cache_batch")?,
            csa_q_absorb_rope: k("l3_csa_q_absorb_rope_batch")?,
            csa_indexer_pool: k("l3_csa_indexer_pool_batch")?,
            csa_iq_rope: k("l3_csa_iq_rope_batch")?,
            csa_indexer_score_blocks: k("l3_csa_indexer_score_blocks_batch")?,
            csa_indexer_select_topk: k("l3_csa_indexer_select_topk_batch")?,
            csa_mla_attn_gate: k("l3_csa_mla_attn_gate_batch")?,
            moe_router_topk: k("l3_moe_router_topk_batch")?,
            moe_nvfp4_gate_up_swiglu: k("l3_moe_nvfp4_gate_up_swiglu_batch")?,
            moe_nvfp4_down_accum: k("l3_moe_nvfp4_down_accum_batch")?,
            moe_mxfp4_gate_up_swiglu: k("l3_moe_mxfp4_gate_up_swiglu_batch")?,
            moe_mxfp4_down_accum: k("l3_moe_mxfp4_down_accum_batch")?,
            moe_fp8_gate_up_swiglu: k("l3_moe_fp8_b2d_gate_up_swiglu_batch")?,
            moe_fp8_down_accum: k("l3_moe_fp8_b2d_down_accum_batch")?,
            moe_bf16_gate_up_swiglu: k("l3_moe_bf16_gate_up_swiglu_batch")?,
            moe_bf16_down_accum: k("l3_moe_bf16_down_accum_batch")?,
            quant_fp8_nvfp4_factor: k("l3_quant_fp8_nvfp4_factor")?,
            quant_fp8_to_nvfp4: k("l3_quant_fp8_to_nvfp4")?,
            quant_fp8_to_mxfp4: k("l3_quant_fp8_to_mxfp4")?,
            act_quant_fp8_g128: k("l3_act_quant_fp8_g128")?,
            fp8_b128_tc_gemm: k("l3_fp8_b128_tc_gemm")?,
            argmax_f32: k("l3_argmax_f32_batch")?,
            filter_near_logits: k("l3_filter_near_logits_batch")?,
        })
    }
}

/// Reusable GPU workspace sized for up to `max_batch` tokens per prefill chunk.
struct Scratch<'d> {
    max_batch: usize,
    max_blocks: usize,
    max_selected: usize,
    tok_ids: DevBuf<'d>,
    hidden: DevBuf<'d>,
    normed: DevBuf<'d>,
    attn_out: DevMapped<'d>,
    mlp_out: DevMapped<'d>,
    fp8_act_q: DevBuf<'d>,
    fp8_act_s: DevBuf<'d>,
    // KDA buffers
    kda_q: DevBuf<'d>,
    kda_k: DevBuf<'d>,
    kda_v: DevBuf<'d>,
    kda_f: DevBuf<'d>,
    kda_g: DevBuf<'d>,
    kda_b: DevBuf<'d>,
    kda_qc: DevBuf<'d>,
    kda_kc: DevBuf<'d>,
    kda_vc: DevBuf<'d>,
    kda_y: DevBuf<'d>,
    // CSA buffers
    csa_qa: DevBuf<'d>,
    csa_qlora: DevBuf<'d>,
    csa_qb: DevBuf<'d>,
    csa_q_abs_rot: DevBuf<'d>,
    csa_kva: DevBuf<'d>,
    csa_g_head: DevBuf<'d>,
    csa_y: DevBuf<'d>,
    csa_wk: DevBuf<'d>,
    csa_wk_gate: DevBuf<'d>,
    csa_iq: DevBuf<'d>,
    csa_iw: DevBuf<'d>,
    csa_blk_scores: DevBuf<'d>,
    csa_sel_toks: DevBuf<'d>,
    csa_sel_counts: DevBuf<'d>,
    // MLP / MoE / lm_head buffers
    mlp_act: DevBuf<'d>,
    router_logits: DevBuf<'d>,
    expert_ids: DevBuf<'d>,
    expert_weights: DevBuf<'d>,
    moe_act: DevBuf<'d>,
    logits_local: DevBuf<'d>,
    lm_max_vals: DevMapped<'d>,
    lm_max_ids: DevMapped<'d>,
    lm_thresholds: DevMapped<'d>,
    lm_near_ids: DevMapped<'d>,
    lm_near_vals: DevMapped<'d>,
    lm_near_counts: DevMapped<'d>,
}

const PREFILL_CHUNK: usize = 64;
const L3_NEAR_CAP: usize = 512;

/// Blackwell `sm_121a` CUDA backend for Ling-3.3-flash.
pub struct Ling3Cuda<'d, 'm> {
    dev: &'d CudaDevice,
    k: Ling3Kernels<'m>,
    cfg: Ling3Config,
    comm: Arc<dyn Comm>,
    rank: usize,
    world_size: usize,
    local_head_count: usize,
    local_exp_start: usize,
    local_exp_count: usize,
    local_vocab_start: usize,
    local_vocab_count: usize,
    max_seq: usize,
    pos: usize,
    embed: DevBuf<'d>,
    final_norm: DevBuf<'d>,
    lm_head: DevBuf<'d>,
    layers: Vec<DevLayer<'d>>,
    kda_idx_of_layer: Vec<Option<usize>>,
    csa_idx_of_layer: Vec<Option<usize>>,
    kda_states: Vec<DevKdaState<'d>>,
    csa_states: Vec<DevCsaState<'d>>,
    scratch: Scratch<'d>,
}

#[allow(clippy::too_many_arguments)]
fn gpu_quantize_fp8_expert_slab<'d>(
    dev: &'d CudaDevice,
    k: &Ling3Kernels<'_>,
    w: &Weights,
    layer_idx: usize,
    local_exp_start: usize,
    local_exp_count: usize,
    cfg: &Ling3Config,
    quant: Ling3ExpertQuant,
) -> Result<DevRoutedExperts<'d>, ModelError> {
    let h = cfg.hidden_size;
    let ei = cfg.moe_intermediate_size;
    let br = cfg.fp8_block_rows;
    let bc = cfg.fp8_block_cols;
    let mp = format!("model.layers.{layer_idx}.mlp");

    // Reusable staging buffers sized for the larger of `[ei, h]` and `[h, ei]`.
    let max_elems = ei * h;
    let max_scales = ei.div_ceil(br) * h.div_ceil(bc).max(h.div_ceil(br) * ei.div_ceil(bc));
    let stage_w = DevBuf::alloc(dev, max_elems)?;
    let stage_s = DevBuf::alloc(dev, max_scales * 4)?;

    let quant_one = |prefix: &str,
                     rows: usize,
                     cols: usize,
                     dst_codes: &DevBuf<'d>,
                     dst_scales: &DevBuf<'d>,
                     dst_factor: Option<&DevBuf<'d>>,
                     le: usize|
     -> Result<(), ModelError> {
        let w_bytes = w.bytes(&format!("{prefix}.weight"))?;
        let s_bytes = w.bytes(&format!("{prefix}.weight_scale_inv"))?;
        dev.upload(&stage_w.buf, w_bytes).map_err(cuda_err)?;
        dev.upload(&stage_s.buf, s_bytes).map_err(cuda_err)?;

        let mut wp = stage_w.ptr();
        let mut sp = stage_s.ptr();
        let mut rows_u = rows as u32;
        let mut cols_u = cols as u32;
        let mut br_u = br as u32;
        let mut bc_u = bc as u32;

        match quant {
            Ling3ExpertQuant::Nvfp4 => {
                let factor_buf = dst_factor.expect("NVFP4 requires factor buffer");
                let mut fptr = factor_buf.ptr() + (le * 4) as u64;
                let mut args_f: [*mut c_void; 7] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut fptr as *mut _ as *mut c_void,
                    &mut rows_u as *mut _ as *mut c_void,
                    &mut cols_u as *mut _ as *mut c_void,
                    &mut br_u as *mut _ as *mut c_void,
                    &mut bc_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `stage_w`, `stage_s`, and `factor_buf[le]` are valid device allocations matching `rows x cols`.
                unsafe { k.quant_fp8_nvfp4_factor.launch((1, 1, 1), (256, 1, 1), &mut args_f) }.map_err(cuda_err)?;

                let mut cptr = dst_codes.ptr() + (le * rows * (cols / 2)) as u64;
                let mut sptr = dst_scales.ptr() + (le * rows * (cols / 16)) as u64;
                let total_blks = (rows * (cols / 16)) as u32;
                let grid_x = total_blks.div_ceil(256);
                let mut args_q: [*mut c_void; 9] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut fptr as *mut _ as *mut c_void,
                    &mut cptr as *mut _ as *mut c_void,
                    &mut sptr as *mut _ as *mut c_void,
                    &mut rows_u as *mut _ as *mut c_void,
                    &mut cols_u as *mut _ as *mut c_void,
                    &mut br_u as *mut _ as *mut c_void,
                    &mut bc_u as *mut _ as *mut c_void,
                ];
                // SAFETY: destination slices `dst_codes` and `dst_scales` are allocated for `local_exp_count` experts.
                unsafe { k.quant_fp8_to_nvfp4.launch((grid_x, 1, 1), (256, 1, 1), &mut args_q) }.map_err(cuda_err)?;
            }
            Ling3ExpertQuant::Mxfp4 => {
                let mut cptr = dst_codes.ptr() + (le * rows * (cols / 2)) as u64;
                let mut sptr = dst_scales.ptr() + (le * rows * (cols / 32)) as u64;
                let total_blks = (rows * (cols / 32)) as u32;
                let grid_x = total_blks.div_ceil(256);
                let mut args_q: [*mut c_void; 8] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut cptr as *mut _ as *mut c_void,
                    &mut sptr as *mut _ as *mut c_void,
                    &mut rows_u as *mut _ as *mut c_void,
                    &mut cols_u as *mut _ as *mut c_void,
                    &mut br_u as *mut _ as *mut c_void,
                    &mut bc_u as *mut _ as *mut c_void,
                ];
                // SAFETY: destination slices `dst_codes` and `dst_scales` are allocated for `local_exp_count` experts.
                unsafe { k.quant_fp8_to_mxfp4.launch((grid_x, 1, 1), (256, 1, 1), &mut args_q) }.map_err(cuda_err)?;
            }
            Ling3ExpertQuant::Native => unreachable!(),
        }
        Ok(())
    };

    match quant {
        Ling3ExpertQuant::Nvfp4 => {
            let gate_codes = DevBuf::alloc(dev, local_exp_count * ei * (h / 2))?;
            let gate_scales = DevBuf::alloc(dev, local_exp_count * ei * (h / 16))?;
            let gate_factors = DevBuf::alloc(dev, local_exp_count * 4)?;
            let up_codes = DevBuf::alloc(dev, local_exp_count * ei * (h / 2))?;
            let up_scales = DevBuf::alloc(dev, local_exp_count * ei * (h / 16))?;
            let up_factors = DevBuf::alloc(dev, local_exp_count * 4)?;
            let down_codes = DevBuf::alloc(dev, local_exp_count * h * (ei / 2))?;
            let down_scales = DevBuf::alloc(dev, local_exp_count * h * (ei / 16))?;
            let down_factors = DevBuf::alloc(dev, local_exp_count * 4)?;

            for le in 0..local_exp_count {
                let e = local_exp_start + le;
                let ep = format!("{mp}.experts.{e}");
                quant_one(&format!("{ep}.gate_proj"), ei, h, &gate_codes, &gate_scales, Some(&gate_factors), le)?;
                quant_one(&format!("{ep}.up_proj"), ei, h, &up_codes, &up_scales, Some(&up_factors), le)?;
                quant_one(&format!("{ep}.down_proj"), h, ei, &down_codes, &down_scales, Some(&down_factors), le)?;
            }
            dev.synchronize().map_err(cuda_err)?;
            Ok(DevRoutedExperts::Nvfp4 {
                gate_codes,
                gate_scales,
                gate_factors,
                up_codes,
                up_scales,
                up_factors,
                down_codes,
                down_scales,
                down_factors,
            })
        }
        Ling3ExpertQuant::Mxfp4 => {
            let gate_codes = DevBuf::alloc(dev, local_exp_count * ei * (h / 2))?;
            let gate_scales = DevBuf::alloc(dev, local_exp_count * ei * (h / 32))?;
            let up_codes = DevBuf::alloc(dev, local_exp_count * ei * (h / 2))?;
            let up_scales = DevBuf::alloc(dev, local_exp_count * ei * (h / 32))?;
            let down_codes = DevBuf::alloc(dev, local_exp_count * h * (ei / 2))?;
            let down_scales = DevBuf::alloc(dev, local_exp_count * h * (ei / 32))?;

            for le in 0..local_exp_count {
                let e = local_exp_start + le;
                let ep = format!("{mp}.experts.{e}");
                quant_one(&format!("{ep}.gate_proj"), ei, h, &gate_codes, &gate_scales, None, le)?;
                quant_one(&format!("{ep}.up_proj"), ei, h, &up_codes, &up_scales, None, le)?;
                quant_one(&format!("{ep}.down_proj"), h, ei, &down_codes, &down_scales, None, le)?;
            }
            dev.synchronize().map_err(cuda_err)?;
            Ok(DevRoutedExperts::Mxfp4 { gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales })
        }
        Ling3ExpertQuant::Native => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
fn load_routed_experts<'d>(
    dev: &'d CudaDevice,
    k: &Ling3Kernels<'_>,
    w: &Weights,
    layer_idx: usize,
    local_exp_start: usize,
    local_exp_count: usize,
    cfg: &Ling3Config,
    expert_quant: Ling3ExpertQuant,
) -> Result<Option<DevRoutedExperts<'d>>, ModelError> {
    if local_exp_count == 0 {
        return Ok(None);
    }
    let h = cfg.hidden_size;
    let ei = cfg.moe_intermediate_size;
    let mp = format!("model.layers.{layer_idx}.mlp");

    if cfg.weight_format == Ling3WeightFormat::Fp8Block128Nvfp4Experts {
        let mut gc = Vec::with_capacity(local_exp_count * ei * (h / 2));
        let mut gs = Vec::with_capacity(local_exp_count * ei * (h / 16));
        let mut gf = Vec::with_capacity(local_exp_count);
        let mut uc = Vec::with_capacity(local_exp_count * ei * (h / 2));
        let mut us = Vec::with_capacity(local_exp_count * ei * (h / 16));
        let mut uf = Vec::with_capacity(local_exp_count);
        let mut dc = Vec::with_capacity(local_exp_count * h * (ei / 2));
        let mut ds = Vec::with_capacity(local_exp_count * h * (ei / 16));
        let mut df = Vec::with_capacity(local_exp_count);
        for le in 0..local_exp_count {
            let ep = format!("{mp}.experts.{}", local_exp_start + le);
            gc.extend_from_slice(w.bytes(&format!("{ep}.gate_proj.weight"))?);
            gs.extend_from_slice(w.bytes(&format!("{ep}.gate_proj.weight_scale"))?);
            gf.push(f32::from_le_bytes(w.bytes(&format!("{ep}.gate_proj.weight_scale_2"))?[..4].try_into().unwrap()));
            uc.extend_from_slice(w.bytes(&format!("{ep}.up_proj.weight"))?);
            us.extend_from_slice(w.bytes(&format!("{ep}.up_proj.weight_scale"))?);
            uf.push(f32::from_le_bytes(w.bytes(&format!("{ep}.up_proj.weight_scale_2"))?[..4].try_into().unwrap()));
            dc.extend_from_slice(w.bytes(&format!("{ep}.down_proj.weight"))?);
            ds.extend_from_slice(w.bytes(&format!("{ep}.down_proj.weight_scale"))?);
            df.push(f32::from_le_bytes(w.bytes(&format!("{ep}.down_proj.weight_scale_2"))?[..4].try_into().unwrap()));
        }
        return Ok(Some(DevRoutedExperts::Nvfp4 {
            gate_codes: DevBuf::upload(dev, &gc)?,
            gate_scales: DevBuf::upload(dev, &gs)?,
            gate_factors: DevBuf::upload(dev, f32_as_bytes(&gf))?,
            up_codes: DevBuf::upload(dev, &uc)?,
            up_scales: DevBuf::upload(dev, &us)?,
            up_factors: DevBuf::upload(dev, f32_as_bytes(&uf))?,
            down_codes: DevBuf::upload(dev, &dc)?,
            down_scales: DevBuf::upload(dev, &ds)?,
            down_factors: DevBuf::upload(dev, f32_as_bytes(&df))?,
        }));
    }

    match (cfg.weight_format, expert_quant) {
        (Ling3WeightFormat::Fp8Block128, Ling3ExpertQuant::Nvfp4 | Ling3ExpertQuant::Mxfp4) => {
            gpu_quantize_fp8_expert_slab(dev, k, w, layer_idx, local_exp_start, local_exp_count, cfg, expert_quant)
                .map(Some)
        }
        (Ling3WeightFormat::Fp8Block128, Ling3ExpertQuant::Native) => {
            let br = cfg.fp8_block_rows;
            let bc = cfg.fp8_block_cols;
            let mut gw = Vec::with_capacity(local_exp_count * ei * h);
            let mut gs = Vec::with_capacity(local_exp_count * ei.div_ceil(br) * h.div_ceil(bc) * 4);
            let mut uw = Vec::with_capacity(local_exp_count * ei * h);
            let mut us = Vec::with_capacity(local_exp_count * ei.div_ceil(br) * h.div_ceil(bc) * 4);
            let mut dw = Vec::with_capacity(local_exp_count * h * ei);
            let mut ds = Vec::with_capacity(local_exp_count * h.div_ceil(br) * ei.div_ceil(bc) * 4);
            for le in 0..local_exp_count {
                let ep = format!("{mp}.experts.{}", local_exp_start + le);
                gw.extend_from_slice(w.bytes(&format!("{ep}.gate_proj.weight"))?);
                gs.extend_from_slice(w.bytes(&format!("{ep}.gate_proj.weight_scale_inv"))?);
                uw.extend_from_slice(w.bytes(&format!("{ep}.up_proj.weight"))?);
                us.extend_from_slice(w.bytes(&format!("{ep}.up_proj.weight_scale_inv"))?);
                dw.extend_from_slice(w.bytes(&format!("{ep}.down_proj.weight"))?);
                ds.extend_from_slice(w.bytes(&format!("{ep}.down_proj.weight_scale_inv"))?);
            }
            Ok(Some(DevRoutedExperts::Fp8Block2d {
                gate_w: DevBuf::upload(dev, &gw)?,
                gate_s: DevBuf::upload(dev, &gs)?,
                up_w: DevBuf::upload(dev, &uw)?,
                up_s: DevBuf::upload(dev, &us)?,
                down_w: DevBuf::upload(dev, &dw)?,
                down_s: DevBuf::upload(dev, &ds)?,
                block_rows: br,
                block_cols: bc,
            }))
        }
        (Ling3WeightFormat::Bf16, Ling3ExpertQuant::Native) => {
            let mut gw = Vec::with_capacity(local_exp_count * ei * h * 2);
            let mut uw = Vec::with_capacity(local_exp_count * ei * h * 2);
            let mut dw = Vec::with_capacity(local_exp_count * h * ei * 2);
            for le in 0..local_exp_count {
                let ep = format!("{mp}.experts.{}", local_exp_start + le);
                gw.extend_from_slice(w.bytes(&format!("{ep}.gate_proj.weight"))?);
                uw.extend_from_slice(w.bytes(&format!("{ep}.up_proj.weight"))?);
                dw.extend_from_slice(w.bytes(&format!("{ep}.down_proj.weight"))?);
            }
            Ok(Some(DevRoutedExperts::Bf16 {
                gate_w: DevBuf::upload(dev, &gw)?,
                up_w: DevBuf::upload(dev, &uw)?,
                down_w: DevBuf::upload(dev, &dw)?,
            }))
        }
        (Ling3WeightFormat::Bf16, Ling3ExpertQuant::Nvfp4 | Ling3ExpertQuant::Mxfp4) => {
            // Quantize BF16 experts on CPU using the exact oracle helpers (only used for synthetic BF16 tests).
            let load_bf16 = |name: &str| -> Result<Vec<f32>, ModelError> {
                let raw = w.bytes(name)?;
                Ok(raw.as_chunks::<2>().0.iter().map(|&c| dluth_core::bf16_to_f32(u16::from_le_bytes(c))).collect())
            };
            match expert_quant {
                Ling3ExpertQuant::Nvfp4 => {
                    let (mut gc, mut gs, mut gf) = (Vec::new(), Vec::new(), Vec::new());
                    let (mut uc, mut us, mut uf) = (Vec::new(), Vec::new(), Vec::new());
                    let (mut dc, mut ds, mut df) = (Vec::new(), Vec::new(), Vec::new());
                    for le in 0..local_exp_count {
                        let ep = format!("{mp}.experts.{}", local_exp_start + le);
                        let (c, s, f) = dluth_kernels::ling3::quantize_f32_to_nvfp4(
                            &load_bf16(&format!("{ep}.gate_proj.weight"))?,
                            ei,
                            h,
                        );
                        gc.extend_from_slice(&c);
                        gs.extend_from_slice(&s);
                        gf.push(f);
                        let (c, s, f) = dluth_kernels::ling3::quantize_f32_to_nvfp4(
                            &load_bf16(&format!("{ep}.up_proj.weight"))?,
                            ei,
                            h,
                        );
                        uc.extend_from_slice(&c);
                        us.extend_from_slice(&s);
                        uf.push(f);
                        let (c, s, f) = dluth_kernels::ling3::quantize_f32_to_nvfp4(
                            &load_bf16(&format!("{ep}.down_proj.weight"))?,
                            h,
                            ei,
                        );
                        dc.extend_from_slice(&c);
                        ds.extend_from_slice(&s);
                        df.push(f);
                    }
                    Ok(Some(DevRoutedExperts::Nvfp4 {
                        gate_codes: DevBuf::upload(dev, &gc)?,
                        gate_scales: DevBuf::upload(dev, &gs)?,
                        gate_factors: DevBuf::upload(dev, f32_as_bytes(&gf))?,
                        up_codes: DevBuf::upload(dev, &uc)?,
                        up_scales: DevBuf::upload(dev, &us)?,
                        up_factors: DevBuf::upload(dev, f32_as_bytes(&uf))?,
                        down_codes: DevBuf::upload(dev, &dc)?,
                        down_scales: DevBuf::upload(dev, &ds)?,
                        down_factors: DevBuf::upload(dev, f32_as_bytes(&df))?,
                    }))
                }
                Ling3ExpertQuant::Mxfp4 => {
                    let (mut gc, mut gs) = (Vec::new(), Vec::new());
                    let (mut uc, mut us) = (Vec::new(), Vec::new());
                    let (mut dc, mut ds) = (Vec::new(), Vec::new());
                    for le in 0..local_exp_count {
                        let ep = format!("{mp}.experts.{}", local_exp_start + le);
                        let (c, s) = dluth_kernels::ling3::quantize_f32_to_mxfp4(
                            &load_bf16(&format!("{ep}.gate_proj.weight"))?,
                            ei,
                            h,
                        );
                        gc.extend_from_slice(&c);
                        gs.extend_from_slice(&s);
                        let (c, s) = dluth_kernels::ling3::quantize_f32_to_mxfp4(
                            &load_bf16(&format!("{ep}.up_proj.weight"))?,
                            ei,
                            h,
                        );
                        uc.extend_from_slice(&c);
                        us.extend_from_slice(&s);
                        let (c, s) = dluth_kernels::ling3::quantize_f32_to_mxfp4(
                            &load_bf16(&format!("{ep}.down_proj.weight"))?,
                            h,
                            ei,
                        );
                        dc.extend_from_slice(&c);
                        ds.extend_from_slice(&s);
                    }
                    Ok(Some(DevRoutedExperts::Mxfp4 {
                        gate_codes: DevBuf::upload(dev, &gc)?,
                        gate_scales: DevBuf::upload(dev, &gs)?,
                        up_codes: DevBuf::upload(dev, &uc)?,
                        up_scales: DevBuf::upload(dev, &us)?,
                        down_codes: DevBuf::upload(dev, &dc)?,
                        down_scales: DevBuf::upload(dev, &ds)?,
                    }))
                }
                Ling3ExpertQuant::Native => unreachable!(),
            }
        }
        (Ling3WeightFormat::Fp8Block128Nvfp4Experts, _) => unreachable!(),
    }
}

impl<'d, 'm> Ling3Cuda<'d, 'm> {
    /// Loads a single-GPU `Ling3Cuda` from directory `dir`.
    pub fn load(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        dir: &Path,
        max_seq: usize,
        expert_quant: Ling3ExpertQuant,
    ) -> Result<Self, ModelError> {
        let cfg = load_config(dir)?;
        let weights = Weights::open_dir(dir)?;
        Self::new_with_comm(dev, module, cfg, &weights, max_seq, expert_quant, Arc::new(SingleRankComm))
    }

    /// Builds `Ling3Cuda` on a single rank (`world_size = 1`).
    pub fn new(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        cfg: Ling3Config,
        weights: &Weights,
        max_seq: usize,
        expert_quant: Ling3ExpertQuant,
    ) -> Result<Self, ModelError> {
        Self::new_with_comm(dev, module, cfg, weights, max_seq, expert_quant, Arc::new(SingleRankComm))
    }

    /// Builds `Ling3Cuda` sharded across `comm.world_size()` ranks (`EP=N` + `TP=N`).
    pub fn new_with_comm(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        cfg: Ling3Config,
        weights: &Weights,
        max_seq: usize,
        expert_quant: Ling3ExpertQuant,
        comm: Arc<dyn Comm>,
    ) -> Result<Self, ModelError> {
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Format(format!(
                "max_seq ({max_seq}) must be in 1..={}",
                cfg.max_position_embeddings
            )));
        }
        validate_weights(weights, &cfg)?;

        let k = Ling3Kernels::load(module)?;
        let rank = comm.rank();
        let world_size = comm.world_size();
        let (local_head_start, local_head_count) = head_partition(&cfg, rank, world_size);
        let (local_exp_start, local_exp_count) = balanced_partition(cfg.num_experts, rank, world_size);
        let (local_vocab_start, local_vocab_count) = balanced_partition(cfg.vocab_size, rank, world_size);

        let h = cfg.hidden_size;
        let embed = DevBuf::upload(dev, weights.bytes("model.word_embeddings.weight")?)?;
        let final_norm = DevBuf::upload(dev, weights.bytes("model.norm.weight")?)?;
        let lm_head_raw = weights.bytes("lm_head.weight")?;
        let lm_head = DevBuf::upload(
            dev,
            &lm_head_raw[local_vocab_start * h * 2..(local_vocab_start + local_vocab_count) * h * 2],
        )?;

        let hd = cfg.head_dim;
        let kda_total = cfg.kda_proj_dim();
        let kda_start = local_head_start * hd;
        let kda_count = local_head_count * hd;
        let qk_hd = cfg.qk_head_dim();
        let csa_qb_total = cfg.num_attention_heads * qk_hd;
        let csa_qb_start = local_head_start * qk_hd;
        let csa_qb_count = local_head_count * qk_hd;
        let csa_v_total = cfg.num_attention_heads * cfg.v_head_dim;
        let csa_v_start = local_head_start * cfg.v_head_dim;
        let csa_v_count = local_head_count * cfg.v_head_dim;
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;

        let load_swiglu_shard = |prefix: &str, inter_total: usize| -> Result<DevSwiGluShard<'d>, ModelError> {
            let blk = cfg.fp8_block_rows.max(cfg.fp8_block_cols).max(16);
            let blocks = inter_total / blk;
            let (b0, bc) = balanced_partition(blocks, rank, world_size);
            let i0 = b0 * blk;
            let ic = bc * blk;
            Ok(DevSwiGluShard {
                local_inter: ic,
                gate_proj: DevLinear::load_row_slice(
                    dev,
                    weights,
                    &format!("{prefix}.gate_proj"),
                    inter_total,
                    h,
                    i0,
                    ic,
                    &cfg,
                )?,
                up_proj: DevLinear::load_row_slice(
                    dev,
                    weights,
                    &format!("{prefix}.up_proj"),
                    inter_total,
                    h,
                    i0,
                    ic,
                    &cfg,
                )?,
                down_proj: DevLinear::load_col_slice(
                    dev,
                    weights,
                    &format!("{prefix}.down_proj"),
                    h,
                    inter_total,
                    i0,
                    ic,
                    &cfg,
                )?,
            })
        };

        let verbose = cfg.num_hidden_layers >= 32;
        let load_started = std::time::Instant::now();
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kda_idx_of_layer = vec![None; cfg.num_hidden_layers];
        let mut csa_idx_of_layer = vec![None; cfg.num_hidden_layers];
        let mut kda_count_layers = 0usize;
        let mut csa_count_layers = 0usize;

        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if verbose && (l % 8 == 0 || l + 1 == cfg.num_hidden_layers) {
                eprintln!(
                    "[ling3 rank {rank}/{world_size}] loading layer {}/{}{} ({:.1}s)",
                    l + 1,
                    cfg.num_hidden_layers,
                    if cfg.is_moe_layer(l) { " [MoE]" } else { " [Dense]" },
                    load_started.elapsed().as_secs_f64()
                );
            }
            let lp = format!("model.layers.{l}");
            let input_norm = DevBuf::upload(dev, weights.bytes(&format!("{lp}.input_layernorm.weight"))?)?;
            let post_attn_norm = DevBuf::upload(dev, weights.bytes(&format!("{lp}.post_attention_layernorm.weight"))?)?;
            let ap = format!("{lp}.attention");

            let attn = match kind {
                Ling3LayerKind::Kda => {
                    kda_idx_of_layer[l] = Some(kda_count_layers);
                    kda_count_layers += 1;
                    let b_raw = weights.bytes(&format!("{ap}.b_proj.weight"))?;
                    let qc_raw = weights.bytes(&format!("{ap}.q_conv1d.weight"))?;
                    let kc_raw = weights.bytes(&format!("{ap}.k_conv1d.weight"))?;
                    let vc_raw = weights.bytes(&format!("{ap}.v_conv1d.weight"))?;
                    let al_raw = weights.bytes(&format!("{ap}.A_log"))?;
                    let dt_raw = weights.bytes(&format!("{ap}.dt_bias"))?;
                    let ksz = cfg.short_conv_kernel_size;
                    let (b_proj, q_conv1d, k_conv1d, v_conv1d, a_log, dt_bias) = if local_head_count > 0 {
                        (
                            Some(DevBuf::upload(
                                dev,
                                &b_raw[local_head_start * h * 2..(local_head_start + local_head_count) * h * 2],
                            )?),
                            Some(DevBuf::upload(dev, &qc_raw[kda_start * ksz * 2..(kda_start + kda_count) * ksz * 2])?),
                            Some(DevBuf::upload(dev, &kc_raw[kda_start * ksz * 2..(kda_start + kda_count) * ksz * 2])?),
                            Some(DevBuf::upload(dev, &vc_raw[kda_start * ksz * 2..(kda_start + kda_count) * ksz * 2])?),
                            Some(DevBuf::upload(
                                dev,
                                &al_raw[local_head_start * 4..(local_head_start + local_head_count) * 4],
                            )?),
                            Some(DevBuf::upload(dev, &dt_raw[kda_start * 4..(kda_start + kda_count) * 4])?),
                        )
                    } else {
                        (None, None, None, None, None, None)
                    };
                    DevAttn::Kda(DevKdaLayer {
                        q_proj: DevLinear::load_row_slice(
                            dev,
                            weights,
                            &format!("{ap}.q_proj"),
                            kda_total,
                            h,
                            kda_start,
                            kda_count,
                            &cfg,
                        )?,
                        k_proj: DevLinear::load_row_slice(
                            dev,
                            weights,
                            &format!("{ap}.k_proj"),
                            kda_total,
                            h,
                            kda_start,
                            kda_count,
                            &cfg,
                        )?,
                        v_proj: DevLinear::load_row_slice(
                            dev,
                            weights,
                            &format!("{ap}.v_proj"),
                            kda_total,
                            h,
                            kda_start,
                            kda_count,
                            &cfg,
                        )?,
                        f_proj: DevLinear::load_row_slice(
                            dev,
                            weights,
                            &format!("{ap}.f_proj"),
                            kda_total,
                            h,
                            kda_start,
                            kda_count,
                            &cfg,
                        )?,
                        g_proj: DevLinear::load_row_slice(
                            dev,
                            weights,
                            &format!("{ap}.g_proj"),
                            kda_total,
                            h,
                            kda_start,
                            kda_count,
                            &cfg,
                        )?,
                        o_proj: DevLinear::load_col_slice(
                            dev,
                            weights,
                            &format!("{ap}.o_proj"),
                            h,
                            kda_total,
                            kda_start,
                            kda_count,
                            &cfg,
                        )?,
                        b_proj,
                        q_conv1d,
                        k_conv1d,
                        v_conv1d,
                        a_log,
                        dt_bias,
                        o_norm: DevBuf::upload(dev, weights.bytes(&format!("{ap}.o_norm.weight"))?)?,
                    })
                }
                Ling3LayerKind::Csa => {
                    csa_idx_of_layer[l] = Some(csa_count_layers);
                    csa_count_layers += 1;
                    let ip = format!("{ap}.indexer");
                    let wkc_raw = weights.bytes(&format!("{ap}.w_kc"))?;
                    let wvc_raw = weights.bytes(&format!("{ap}.w_vc"))?;
                    let gp_raw = weights.bytes(&format!("{ap}.g_proj.weight"))?;
                    let wkc_per_head = cfg.qk_nope_head_dim * cfg.kv_lora_rank * 2;
                    let wvc_per_head = cfg.kv_lora_rank * cfg.v_head_dim * 2;
                    let (w_kc, w_vc, g_proj) = if local_head_count > 0 {
                        (
                            Some(DevBuf::upload(
                                dev,
                                &wkc_raw[local_head_start * wkc_per_head
                                    ..(local_head_start + local_head_count) * wkc_per_head],
                            )?),
                            Some(DevBuf::upload(
                                dev,
                                &wvc_raw[local_head_start * wvc_per_head
                                    ..(local_head_start + local_head_count) * wvc_per_head],
                            )?),
                            Some(DevBuf::upload(
                                dev,
                                &gp_raw[local_head_start * h * 2..(local_head_start + local_head_count) * h * 2],
                            )?),
                        )
                    } else {
                        (None, None, None)
                    };
                    DevAttn::Csa(DevCsaLayer {
                        q_a_proj: DevLinear::load(dev, weights, &format!("{ap}.q_a_proj"), cfg.q_lora_rank, h, &cfg)?,
                        q_a_norm: DevBuf::upload(dev, weights.bytes(&format!("{ap}.q_a_layernorm.weight"))?)?,
                        q_b_proj: DevLinear::load_row_slice(
                            dev,
                            weights,
                            &format!("{ap}.q_b_proj"),
                            csa_qb_total,
                            cfg.q_lora_rank,
                            csa_qb_start,
                            csa_qb_count,
                            &cfg,
                        )?,
                        kv_a_proj: DevLinear::load(
                            dev,
                            weights,
                            &format!("{ap}.kv_a_proj_with_mqa"),
                            kv_a_out,
                            h,
                            &cfg,
                        )?,
                        kv_a_norm: DevBuf::upload(dev, weights.bytes(&format!("{ap}.kv_a_layernorm.weight"))?)?,
                        w_kc,
                        w_vc,
                        g_proj,
                        dense: DevLinear::load_col_slice(
                            dev,
                            weights,
                            &format!("{ap}.dense"),
                            h,
                            csa_v_total,
                            csa_v_start,
                            csa_v_count,
                            &cfg,
                        )?,
                        idx_wq_b: DevBuf::upload(dev, weights.bytes(&format!("{ip}.wq_b.weight"))?)?,
                        idx_wk: DevBuf::upload(dev, weights.bytes(&format!("{ip}.wk.weight"))?)?,
                        idx_wk_gate: DevBuf::upload(dev, weights.bytes(&format!("{ip}.wk_gate.weight"))?)?,
                        idx_wk_gate_ape: DevBuf::upload(dev, weights.bytes(&format!("{ip}.wk_gate_ape"))?)?,
                        idx_k_norm_w: DevBuf::upload(dev, weights.bytes(&format!("{ip}.k_norm.weight"))?)?,
                        idx_k_norm_b: DevBuf::upload(dev, weights.bytes(&format!("{ip}.k_norm.bias"))?)?,
                        idx_weights_proj: DevBuf::upload(dev, weights.bytes(&format!("{ip}.weights_proj.weight"))?)?,
                    })
                }
            };

            let mp = format!("{lp}.mlp");
            let mlp = if !cfg.is_moe_layer(l) {
                DevMlp::Dense(Box::new(load_swiglu_shard(&mp, cfg.intermediate_size)?))
            } else {
                let router_w = DevBuf::upload(dev, weights.bytes(&format!("{mp}.gate.weight"))?)?;
                let router_bias = DevBuf::upload(dev, weights.bytes(&format!("{mp}.gate.expert_bias"))?)?;
                let shared =
                    load_swiglu_shard(&format!("{mp}.shared_experts"), cfg.moe_shared_expert_intermediate_size)?;
                let experts =
                    load_routed_experts(dev, &k, weights, l, local_exp_start, local_exp_count, &cfg, expert_quant)?;
                DevMlp::Moe { router_w, router_bias, shared: Box::new(shared), experts: experts.map(Box::new) }
            };

            layers.push(DevLayer {
                input_norm,
                post_attn_norm,
                attn,
                mlp,
                expert_swiglu_limit: cfg.expert_swiglu_limits[l],
                share_expert_swiglu_limit: cfg.share_expert_swiglu_limits[l],
            });
        }

        let conv_hist = kda_count.max(1) * (cfg.short_conv_kernel_size - 1);
        let rec_elems = local_head_count.max(1) * hd * hd;
        let mut kda_states = Vec::with_capacity(kda_count_layers);
        for _ in 0..kda_count_layers {
            kda_states.push(DevKdaState {
                q_conv: DevBuf::alloc_zeroed(dev, conv_hist * 4)?,
                k_conv: DevBuf::alloc_zeroed(dev, conv_hist * 4)?,
                v_conv: DevBuf::alloc_zeroed(dev, conv_hist * 4)?,
                recurrent: DevBuf::alloc_zeroed(dev, rec_elems * 4)?,
            });
        }

        let max_blocks = (max_seq / cfg.index_compress_ratio) + 1;
        let max_selected = (cfg.index_block_budget() + 1) * cfg.index_compress_ratio;
        let mut csa_states = Vec::with_capacity(csa_count_layers);
        for _ in 0..csa_count_layers {
            csa_states.push(DevCsaState {
                kv_cache: DevBuf::alloc_zeroed(dev, max_seq * kv_a_out * 4)?,
                raw_wk: DevBuf::alloc_zeroed(dev, cfg.index_compress_ratio * cfg.index_head_dim * 4)?,
                raw_wk_gate: DevBuf::alloc_zeroed(dev, cfg.index_compress_ratio * cfg.index_head_dim * 4)?,
                raw_pos0: DevBuf::alloc_zeroed(dev, 4)?,
                raw_count: DevBuf::alloc_zeroed(dev, 4)?,
                pooled_keys: DevBuf::alloc_zeroed(dev, max_blocks * cfg.index_head_dim * 4)?,
            });
        }

        let mb = PREFILL_CHUNK.min(max_seq);
        let max_inter = cfg.intermediate_size.max(cfg.moe_shared_expert_intermediate_size);
        let max_tc_cols = h.max(kda_count).max(csa_v_count).max(max_inter).max(cfg.q_lora_rank);
        let scratch = Scratch {
            max_batch: mb,
            max_blocks,
            max_selected,
            tok_ids: DevBuf::alloc(dev, mb * 4)?,
            hidden: DevBuf::alloc(dev, mb * h * 4)?,
            normed: DevBuf::alloc(dev, mb * h * 4)?,
            attn_out: DevMapped::alloc(dev, mb * h * 4)?,
            mlp_out: DevMapped::alloc(dev, mb * h * 4)?,
            fp8_act_q: DevBuf::alloc(dev, mb * max_tc_cols)?,
            fp8_act_s: DevBuf::alloc(dev, mb * max_tc_cols.div_ceil(128) * 4)?,
            kda_q: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_k: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_v: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_f: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_g: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_b: DevBuf::alloc(dev, mb * local_head_count.max(1) * 4)?,
            kda_qc: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_kc: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_vc: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_y: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            csa_qa: DevBuf::alloc(dev, mb * cfg.q_lora_rank * 4)?,
            csa_qlora: DevBuf::alloc(dev, mb * cfg.q_lora_rank * 4)?,
            csa_qb: DevBuf::alloc(dev, mb * csa_qb_count.max(1) * 4)?,
            csa_q_abs_rot: DevBuf::alloc(dev, mb * local_head_count.max(1) * kv_a_out * 4)?,
            csa_kva: DevBuf::alloc(dev, mb * kv_a_out * 4)?,
            csa_g_head: DevBuf::alloc(dev, mb * local_head_count.max(1) * 4)?,
            csa_y: DevBuf::alloc(dev, mb * csa_v_count.max(1) * 4)?,
            csa_wk: DevBuf::alloc(dev, mb * cfg.index_head_dim * 4)?,
            csa_wk_gate: DevBuf::alloc(dev, mb * cfg.index_head_dim * 4)?,
            csa_iq: DevBuf::alloc(dev, mb * cfg.index_n_heads * cfg.index_head_dim * 4)?,
            csa_iw: DevBuf::alloc(dev, mb * cfg.index_n_heads * 4)?,
            csa_blk_scores: DevBuf::alloc(dev, mb * max_blocks * 4)?,
            csa_sel_toks: DevBuf::alloc(dev, mb * max_selected * 4)?,
            csa_sel_counts: DevBuf::alloc(dev, mb * 4)?,
            mlp_act: DevBuf::alloc(dev, mb * max_inter * 4)?,
            router_logits: DevBuf::alloc(dev, mb * cfg.num_experts * 4)?,
            expert_ids: DevBuf::alloc(dev, mb * cfg.num_experts_per_tok * 4)?,
            expert_weights: DevBuf::alloc(dev, mb * cfg.num_experts_per_tok * 4)?,
            moe_act: DevBuf::alloc(dev, mb * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 4)?,
            logits_local: DevBuf::alloc(dev, mb * local_vocab_count.max(1) * 4)?,
            lm_max_vals: DevMapped::alloc(dev, mb * 4)?,
            lm_max_ids: DevMapped::alloc(dev, mb * 4)?,
            lm_thresholds: DevMapped::alloc(dev, mb * 4)?,
            lm_near_ids: DevMapped::alloc(dev, mb * L3_NEAR_CAP * 4)?,
            lm_near_vals: DevMapped::alloc(dev, mb * L3_NEAR_CAP * 4)?,
            lm_near_counts: DevMapped::alloc(dev, mb * 4)?,
        };

        if world_size > 1 {
            comm.barrier()?;
        }
        Ok(Self {
            dev,
            k,
            cfg,
            comm,
            rank,
            world_size,
            local_head_count,
            local_exp_start,
            local_exp_count,
            local_vocab_start,
            local_vocab_count,
            max_seq,
            pos: 0,
            embed,
            final_norm,
            lm_head,
            layers,
            kda_idx_of_layer,
            csa_idx_of_layer,
            kda_states,
            csa_states,
            scratch,
        })
    }

    fn launch_linear_ptr(&self, lin: &DevLinear<'d>, x_ptr: u64, out_ptr: u64, batch: usize) -> Result<(), ModelError> {
        let b = batch as u32;
        match lin {
            DevLinear::Bf16 { w, rows, cols } => {
                let mut wp = w.ptr();
                let mut xp = x_ptr;
                let mut op = out_ptr;
                let mut r_u = *rows as u32;
                let mut c_u = *cols as u32;
                let mut args: [*mut c_void; 5] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut c_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `w`, `x_ptr`, `out_ptr` are valid device allocations matching `rows`, `cols`, and `batch`.
                unsafe { self.k.bf16_matvec.launch((r_u.div_ceil(4), b, 1), (128, 1, 1), &mut args) }.map_err(cuda_err)
            }
            DevLinear::Fp8Block2d { w, scales, rows, cols, block_rows, block_cols } => {
                // Use Blackwell `sm_121a` `m16n8k32` FP8 Tensor Core GEMM for prefill batches on 128x128 blocks.
                if batch >= 4
                    && *block_rows == 128
                    && *block_cols == 128
                    && rows.is_multiple_of(32)
                    && cols.is_multiple_of(128)
                {
                    let mut xp = x_ptr;
                    let mut xqp = self.scratch.fp8_act_q.ptr();
                    let mut xsp = self.scratch.fp8_act_s.ptr();
                    let mut c_u = *cols as u32;
                    let mut q_args: [*mut c_void; 4] = [
                        &mut xp as *mut _ as *mut c_void,
                        &mut xqp as *mut _ as *mut c_void,
                        &mut xsp as *mut _ as *mut c_void,
                        &mut c_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `fp8_act_q` and `fp8_act_s` cover `[batch, max_tc_cols]`.
                    unsafe { self.k.act_quant_fp8_g128.launch((c_u / 128, b, 1), (32, 1, 1), &mut q_args) }
                        .map_err(cuda_err)?;

                    let mut wp = w.ptr();
                    let mut wsp = scales.ptr();
                    let mut op = out_ptr;
                    let mut r_u = *rows as u32;
                    let mut b_u = b;
                    let mut tc_args: [*mut c_void; 8] = [
                        &mut wp as *mut _ as *mut c_void,
                        &mut wsp as *mut _ as *mut c_void,
                        &mut xqp as *mut _ as *mut c_void,
                        &mut xsp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut c_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `rows % 32 == 0`, `cols % 128 == 0`, and all pointers match dimensions.
                    return unsafe {
                        self.k.fp8_b128_tc_gemm.launch((r_u / 32, b.div_ceil(16), 1), (64, 1, 1), &mut tc_args)
                    }
                    .map_err(cuda_err);
                }

                let mut wp = w.ptr();
                let mut sp = scales.ptr();
                let mut xp = x_ptr;
                let mut op = out_ptr;
                let mut r_u = *rows as u32;
                let mut c_u = *cols as u32;
                let mut br_u = *block_rows as u32;
                let mut bc_u = *block_cols as u32;
                let mut args: [*mut c_void; 8] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut c_u as *mut _ as *mut c_void,
                    &mut br_u as *mut _ as *mut c_void,
                    &mut bc_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `w`, `scales`, `x_ptr`, `out_ptr` match `[rows, cols]` and `batch`.
                unsafe { self.k.fp8_b2d_matvec.launch((r_u.div_ceil(4), b, 1), (128, 1, 1), &mut args) }
                    .map_err(cuda_err)
            }
        }
    }

    fn launch_linear(
        &self,
        lin: &DevLinear<'d>,
        x: &DevBuf<'d>,
        out: &DevBuf<'d>,
        batch: usize,
    ) -> Result<(), ModelError> {
        self.launch_linear_ptr(lin, x.ptr(), out.ptr(), batch)
    }

    fn launch_bf16_matvec(
        &self,
        w: &DevBuf<'d>,
        x: &DevBuf<'d>,
        out: &DevBuf<'d>,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut wp = w.ptr();
        let mut xp = x.ptr();
        let mut op = out.ptr();
        let mut r_u = rows as u32;
        let mut c_u = cols as u32;
        let mut args: [*mut c_void; 5] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `w`, `x`, `out` match `[rows, cols]` and `batch`.
        unsafe { self.k.bf16_matvec.launch((r_u.div_ceil(4), batch as u32, 1), (128, 1, 1), &mut args) }
            .map_err(cuda_err)
    }

    fn launch_rmsnorm_ptr(
        &self,
        x_ptr: u64,
        w: &DevBuf<'d>,
        out_ptr: u64,
        dim: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut xp = x_ptr;
        let mut wp = w.ptr();
        let mut op = out_ptr;
        let mut d_u = dim as u32;
        let mut eps = self.cfg.rms_norm_eps;
        let mut args: [*mut c_void; 5] = [
            &mut xp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut d_u as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: `x_ptr`, `w`, `out_ptr` are sized for `[batch, dim]`.
        unsafe { self.k.rmsnorm.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_rmsnorm(
        &self,
        x: &DevBuf<'d>,
        w: &DevBuf<'d>,
        out: &DevBuf<'d>,
        dim: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        self.launch_rmsnorm_ptr(x.ptr(), w, out.ptr(), dim, batch)
    }

    fn launch_add_residual_ptr(&self, dst_ptr: u64, src_ptr: u64, elems: usize) -> Result<(), ModelError> {
        let mut dp = dst_ptr;
        let mut sp = src_ptr;
        let mut n_u = elems as u32;
        let mut args: [*mut c_void; 3] =
            [&mut dp as *mut _ as *mut c_void, &mut sp as *mut _ as *mut c_void, &mut n_u as *mut _ as *mut c_void];
        // SAFETY: `dst_ptr` and `src_ptr` hold at least `elems` f32 values.
        unsafe { self.k.add_residual.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_swiglu_shard_mapped(
        &mut self,
        layer_idx: usize,
        is_shared: bool,
        batch: usize,
        limit: f32,
    ) -> Result<(), ModelError> {
        let h = self.cfg.hidden_size;
        let local_inter = match &self.layers[layer_idx].mlp {
            DevMlp::Dense(s) => s.local_inter,
            DevMlp::Moe { shared, .. } => {
                debug_assert!(is_shared);
                shared.local_inter
            }
        };
        if local_inter == 0 {
            self.dev.synchronize().map_err(cuda_err)?;
            self.scratch.mlp_out.zero_bytes(batch * h * 4);
            return Ok(());
        }
        let shard = match &self.layers[layer_idx].mlp {
            DevMlp::Dense(s) => s.as_ref(),
            DevMlp::Moe { shared, .. } => shared.as_ref(),
        };
        let g = shard.gate_proj.as_ref().unwrap();
        let u = shard.up_proj.as_ref().unwrap();
        let d = shard.down_proj.as_ref().unwrap();
        let b = batch as u32;
        let x = &self.scratch.normed;
        match (g, u) {
            (
                DevLinear::Fp8Block2d { w: gw, scales: gs, rows, cols, block_rows, block_cols },
                DevLinear::Fp8Block2d { w: uw, scales: us, .. },
            ) => {
                let mut gwp = gw.ptr();
                let mut gsp = gs.ptr();
                let mut uwp = uw.ptr();
                let mut usp = us.ptr();
                let mut xp = x.ptr();
                let mut op = self.scratch.mlp_act.ptr();
                let mut r_u = *rows as u32;
                let mut c_u = *cols as u32;
                let mut br_u = *block_rows as u32;
                let mut bc_u = *block_cols as u32;
                let mut lim = limit;
                let mut args: [*mut c_void; 11] = [
                    &mut gwp as *mut _ as *mut c_void,
                    &mut gsp as *mut _ as *mut c_void,
                    &mut uwp as *mut _ as *mut c_void,
                    &mut usp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut c_u as *mut _ as *mut c_void,
                    &mut br_u as *mut _ as *mut c_void,
                    &mut bc_u as *mut _ as *mut c_void,
                    &mut lim as *mut _ as *mut c_void,
                ];
                // SAFETY: all device buffers match `[rows, cols]` and `batch`.
                unsafe { self.k.fp8_b2d_gate_up_swiglu.launch((r_u.div_ceil(4), b, 1), (128, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            (DevLinear::Bf16 { w: gw, rows, cols }, DevLinear::Bf16 { w: uw, .. }) => {
                let mut gwp = gw.ptr();
                let mut uwp = uw.ptr();
                let mut xp = x.ptr();
                let mut op = self.scratch.mlp_act.ptr();
                let mut r_u = *rows as u32;
                let mut c_u = *cols as u32;
                let mut lim = limit;
                let mut args: [*mut c_void; 7] = [
                    &mut gwp as *mut _ as *mut c_void,
                    &mut uwp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut c_u as *mut _ as *mut c_void,
                    &mut lim as *mut _ as *mut c_void,
                ];
                // SAFETY: all device buffers match `[rows, cols]` and `batch`.
                unsafe { self.k.bf16_gate_up_swiglu.launch((r_u.div_ceil(4), b, 1), (128, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            _ => unreachable!(),
        }
        self.launch_linear_ptr(d, self.scratch.mlp_act.ptr(), self.scratch.mlp_out.ptr(), batch)
    }

    /// Zero-copy F32 AllReduce on GB10 mapped memory + fused residual add onto `scratch.hidden`.
    fn allreduce_and_add_residual(&mut self, is_attn: bool, batch: usize) -> Result<(), ModelError> {
        let elems = batch * self.cfg.hidden_size;
        let src_ptr = if is_attn { self.scratch.attn_out.ptr() } else { self.scratch.mlp_out.ptr() };
        if self.world_size > 1 {
            self.dev.synchronize().map_err(cuda_err)?;
            let slice =
                if is_attn { self.scratch.attn_out.as_f32_mut(elems) } else { self.scratch.mlp_out.as_f32_mut(elems) };
            self.comm.allreduce_sum_f32(slice)?;
        }
        self.launch_add_residual_ptr(self.scratch.hidden.ptr(), src_ptr, elems)
    }

    /// Runs embedding + all transformer layers for `tokens` (`1..=max_batch`), leaving final hidden
    /// states in `self.scratch.hidden[0..batch, hidden_size]` and advancing `self.pos += batch`.
    fn forward_chunk_body(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        let batch = tokens.len();
        debug_assert!(batch > 0 && batch <= self.scratch.max_batch);
        for &t in tokens {
            if (t as usize) >= self.cfg.vocab_size {
                return Err(ModelError::Format(format!("token id {t} >= vocab_size {}", self.cfg.vocab_size)));
            }
        }
        if self.pos + batch > self.max_seq {
            return Err(ModelError::Format(format!(
                "sequence length {} + {batch} exceeds max_seq {}",
                self.pos, self.max_seq
            )));
        }

        let h = self.cfg.hidden_size;
        let b_u = batch as u32;
        let pos_u = self.pos as u32;

        self.dev.upload(&self.scratch.tok_ids.buf, u32_as_bytes(tokens)).map_err(cuda_err)?;
        {
            let mut ep = self.embed.ptr();
            let mut tp = self.scratch.tok_ids.ptr();
            let mut op = self.scratch.hidden.ptr();
            let mut h_u = h as u32;
            let mut args: [*mut c_void; 4] = [
                &mut ep as *mut _ as *mut c_void,
                &mut tp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
            ];
            // SAFETY: `embed`, `tok_ids`, `hidden` cover `batch` validated token IDs.
            unsafe { self.k.embed_lookup.launch((h_u.div_ceil(256), b_u, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }

        let n_layers = self.cfg.num_hidden_layers;
        for l in 0..n_layers {
            self.launch_rmsnorm(&self.scratch.hidden, &self.layers[l].input_norm, &self.scratch.normed, h, batch)?;

            match &self.layers[l].attn {
                DevAttn::Kda(kw) => {
                    if self.local_head_count == 0 {
                        self.dev.synchronize().map_err(cuda_err)?;
                        self.scratch.attn_out.zero_bytes(batch * h * 4);
                    } else {
                        let lnh = self.local_head_count;
                        let hd = self.cfg.head_dim;
                        let kda_c = lnh * hd;
                        let ksz = self.cfg.short_conv_kernel_size as u32;

                        self.launch_linear(
                            kw.q_proj.as_ref().unwrap(),
                            &self.scratch.normed,
                            &self.scratch.kda_q,
                            batch,
                        )?;
                        self.launch_linear(
                            kw.k_proj.as_ref().unwrap(),
                            &self.scratch.normed,
                            &self.scratch.kda_k,
                            batch,
                        )?;
                        self.launch_linear(
                            kw.v_proj.as_ref().unwrap(),
                            &self.scratch.normed,
                            &self.scratch.kda_v,
                            batch,
                        )?;
                        self.launch_linear(
                            kw.f_proj.as_ref().unwrap(),
                            &self.scratch.normed,
                            &self.scratch.kda_f,
                            batch,
                        )?;
                        self.launch_linear(
                            kw.g_proj.as_ref().unwrap(),
                            &self.scratch.normed,
                            &self.scratch.kda_g,
                            batch,
                        )?;
                        self.launch_bf16_matvec(
                            kw.b_proj.as_ref().unwrap(),
                            &self.scratch.normed,
                            &self.scratch.kda_b,
                            lnh,
                            h,
                            batch,
                        )?;

                        let st = &self.kda_states[self.kda_idx_of_layer[l].unwrap()];
                        let run_conv = |inp: &DevBuf<'d>,
                                        wt: &DevBuf<'d>,
                                        cst: &DevBuf<'d>,
                                        out: &DevBuf<'d>|
                         -> Result<(), ModelError> {
                            let mut xp = inp.ptr();
                            let mut wp = wt.ptr();
                            let mut sp = cst.ptr();
                            let mut op = out.ptr();
                            let mut b_arg = b_u;
                            let mut c_arg = kda_c as u32;
                            let mut k_arg = ksz;
                            let mut args: [*mut c_void; 7] = [
                                &mut xp as *mut _ as *mut c_void,
                                &mut wp as *mut _ as *mut c_void,
                                &mut sp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut c_arg as *mut _ as *mut c_void,
                                &mut k_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: buffers sized for `[batch, kda_c]` and `[kda_c, ksz - 1]`.
                            unsafe {
                                self.k.kda_conv1d_silu.launch((c_arg.div_ceil(256), 1, 1), (256, 1, 1), &mut args)
                            }
                            .map_err(cuda_err)
                        };
                        run_conv(&self.scratch.kda_q, kw.q_conv1d.as_ref().unwrap(), &st.q_conv, &self.scratch.kda_qc)?;
                        run_conv(&self.scratch.kda_k, kw.k_conv1d.as_ref().unwrap(), &st.k_conv, &self.scratch.kda_kc)?;
                        run_conv(&self.scratch.kda_v, kw.v_conv1d.as_ref().unwrap(), &st.v_conv, &self.scratch.kda_vc)?;

                        let mut qp = self.scratch.kda_qc.ptr();
                        let mut kp = self.scratch.kda_kc.ptr();
                        let mut vp = self.scratch.kda_vc.ptr();
                        let mut fp = self.scratch.kda_f.ptr();
                        let mut bp = self.scratch.kda_b.ptr();
                        let mut gp = self.scratch.kda_g.ptr();
                        let mut alp = kw.a_log.as_ref().unwrap().ptr();
                        let mut dtp = kw.dt_bias.as_ref().unwrap().ptr();
                        let mut onp = kw.o_norm.ptr();
                        let mut stp = st.recurrent.ptr();
                        let mut op = self.scratch.kda_y.ptr();
                        let mut b_arg = b_u;
                        let mut nh_arg = lnh as u32;
                        let mut lb = self.cfg.kda_lower_bound;
                        let mut eps = self.cfg.rms_norm_eps;

                        if hd == 128 {
                            let mut args: [*mut c_void; 15] = [
                                &mut qp as *mut _ as *mut c_void,
                                &mut kp as *mut _ as *mut c_void,
                                &mut vp as *mut _ as *mut c_void,
                                &mut fp as *mut _ as *mut c_void,
                                &mut bp as *mut _ as *mut c_void,
                                &mut gp as *mut _ as *mut c_void,
                                &mut alp as *mut _ as *mut c_void,
                                &mut dtp as *mut _ as *mut c_void,
                                &mut onp as *mut _ as *mut c_void,
                                &mut stp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut nh_arg as *mut _ as *mut c_void,
                                &mut lb as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ];
                            // SAFETY: buffers sized for `lnh` heads of `head_dim == 128` across `batch` tokens.
                            unsafe { self.k.kda_recurrent_d128.launch((nh_arg, 1, 1), (256, 1, 1), &mut args) }
                                .map_err(cuda_err)?;
                        } else {
                            let mut hd_arg = hd as u32;
                            let mut args: [*mut c_void; 16] = [
                                &mut qp as *mut _ as *mut c_void,
                                &mut kp as *mut _ as *mut c_void,
                                &mut vp as *mut _ as *mut c_void,
                                &mut fp as *mut _ as *mut c_void,
                                &mut bp as *mut _ as *mut c_void,
                                &mut gp as *mut _ as *mut c_void,
                                &mut alp as *mut _ as *mut c_void,
                                &mut dtp as *mut _ as *mut c_void,
                                &mut onp as *mut _ as *mut c_void,
                                &mut stp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut nh_arg as *mut _ as *mut c_void,
                                &mut hd_arg as *mut _ as *mut c_void,
                                &mut lb as *mut _ as *mut c_void,
                                &mut eps as *mut _ as *mut c_void,
                            ];
                            // SAFETY: buffers sized for `lnh` heads of `head_dim <= 64` across `batch` tokens.
                            unsafe { self.k.kda_recurrent_generic.launch((nh_arg, 1, 1), (hd_arg, 1, 1), &mut args) }
                                .map_err(cuda_err)?;
                        }

                        self.launch_linear_ptr(
                            kw.o_proj.as_ref().unwrap(),
                            self.scratch.kda_y.ptr(),
                            self.scratch.attn_out.ptr(),
                            batch,
                        )?;
                    }
                }
                DevAttn::Csa(cw) => {
                    let kvlora = self.cfg.kv_lora_rank;
                    let rope = self.cfg.qk_rope_head_dim;
                    let nope = self.cfg.qk_nope_head_dim;
                    let vd = self.cfg.v_head_dim;
                    let idim = self.cfg.index_head_dim;
                    let inh = self.cfg.index_n_heads;
                    let ratio = self.cfg.index_compress_ratio;
                    let budget = self.cfg.index_block_budget();
                    let st = &self.csa_states[self.csa_idx_of_layer[l].unwrap()];

                    // 1. Replicated KV cache + indexer pooling (must stay in sync on every rank).
                    self.launch_linear(&cw.kv_a_proj, &self.scratch.normed, &self.scratch.csa_kva, batch)?;
                    {
                        let mut kvap = self.scratch.csa_kva.ptr();
                        let mut kvn = cw.kv_a_norm.ptr();
                        let mut kvcp = st.kv_cache.ptr();
                        let mut p_arg = pos_u;
                        let mut kvl_u = kvlora as u32;
                        let mut rope_u = rope as u32;
                        let mut eps = self.cfg.rms_norm_eps;
                        let mut theta = self.cfg.rope_theta;
                        let mut args: [*mut c_void; 8] = [
                            &mut kvap as *mut _ as *mut c_void,
                            &mut kvn as *mut _ as *mut c_void,
                            &mut kvcp as *mut _ as *mut c_void,
                            &mut p_arg as *mut _ as *mut c_void,
                            &mut kvl_u as *mut _ as *mut c_void,
                            &mut rope_u as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                            &mut theta as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `kv_cache` holds `max_seq` entries and `pos + batch <= max_seq`.
                        unsafe { self.k.csa_kv_norm_rope_cache.launch((b_u, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }

                    self.launch_bf16_matvec(&cw.idx_wk, &self.scratch.normed, &self.scratch.csa_wk, idim, h, batch)?;
                    self.launch_bf16_matvec(
                        &cw.idx_wk_gate,
                        &self.scratch.normed,
                        &self.scratch.csa_wk_gate,
                        idim,
                        h,
                        batch,
                    )?;
                    {
                        let mut wkp = self.scratch.csa_wk.ptr();
                        let mut wkgp = self.scratch.csa_wk_gate.ptr();
                        let mut ape = cw.idx_wk_gate_ape.ptr();
                        let mut knw = cw.idx_k_norm_w.ptr();
                        let mut knb = cw.idx_k_norm_b.ptr();
                        let mut rwk = st.raw_wk.ptr();
                        let mut rwkg = st.raw_wk_gate.ptr();
                        let mut rp0 = st.raw_pos0.ptr();
                        let mut rcnt = st.raw_count.ptr();
                        let mut pk = st.pooled_keys.ptr();
                        let mut p_arg = pos_u;
                        let mut b_arg = b_u;
                        let mut r_u = ratio as u32;
                        let mut id_u = idim as u32;
                        let mut rot_u = rope as u32;
                        let mut eps = self.cfg.index_k_norm_eps;
                        let mut theta = self.cfg.rope_theta;
                        let mut args: [*mut c_void; 17] = [
                            &mut wkp as *mut _ as *mut c_void,
                            &mut wkgp as *mut _ as *mut c_void,
                            &mut ape as *mut _ as *mut c_void,
                            &mut knw as *mut _ as *mut c_void,
                            &mut knb as *mut _ as *mut c_void,
                            &mut rwk as *mut _ as *mut c_void,
                            &mut rwkg as *mut _ as *mut c_void,
                            &mut rp0 as *mut _ as *mut c_void,
                            &mut rcnt as *mut _ as *mut c_void,
                            &mut pk as *mut _ as *mut c_void,
                            &mut p_arg as *mut _ as *mut c_void,
                            &mut b_arg as *mut _ as *mut c_void,
                            &mut r_u as *mut _ as *mut c_void,
                            &mut id_u as *mut _ as *mut c_void,
                            &mut rot_u as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                            &mut theta as *mut _ as *mut c_void,
                        ];
                        // SAFETY: indexer buffers sized for `ratio`, `idim <= 128`, and `max_blocks`.
                        unsafe { self.k.csa_indexer_pool.launch((1, 1, 1), (128, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }

                    if self.local_head_count == 0 {
                        self.dev.synchronize().map_err(cuda_err)?;
                        self.scratch.attn_out.zero_bytes(batch * h * 4);
                    } else {
                        let lnh = self.local_head_count;
                        self.launch_linear(&cw.q_a_proj, &self.scratch.normed, &self.scratch.csa_qa, batch)?;
                        self.launch_rmsnorm(
                            &self.scratch.csa_qa,
                            &cw.q_a_norm,
                            &self.scratch.csa_qlora,
                            self.cfg.q_lora_rank,
                            batch,
                        )?;
                        self.launch_linear(
                            cw.q_b_proj.as_ref().unwrap(),
                            &self.scratch.csa_qlora,
                            &self.scratch.csa_qb,
                            batch,
                        )?;
                        {
                            let mut qbp = self.scratch.csa_qb.ptr();
                            let mut wkcp = cw.w_kc.as_ref().unwrap().ptr();
                            let mut qarp = self.scratch.csa_q_abs_rot.ptr();
                            let mut p_arg = pos_u;
                            let mut nh_u = lnh as u32;
                            let mut nope_u = nope as u32;
                            let mut rope_u = rope as u32;
                            let mut kvl_u = kvlora as u32;
                            let mut theta = self.cfg.rope_theta;
                            let mut args: [*mut c_void; 9] = [
                                &mut qbp as *mut _ as *mut c_void,
                                &mut wkcp as *mut _ as *mut c_void,
                                &mut qarp as *mut _ as *mut c_void,
                                &mut p_arg as *mut _ as *mut c_void,
                                &mut nh_u as *mut _ as *mut c_void,
                                &mut nope_u as *mut _ as *mut c_void,
                                &mut rope_u as *mut _ as *mut c_void,
                                &mut kvl_u as *mut _ as *mut c_void,
                                &mut theta as *mut _ as *mut c_void,
                            ];
                            // SAFETY: buffers match `[batch, lnh, qk_hd]` and `[lnh, nope, kvlora]`.
                            unsafe { self.k.csa_q_absorb_rope.launch((nh_u, b_u, 1), (256, 1, 1), &mut args) }
                                .map_err(cuda_err)?;
                        }

                        // Sparse selection whenever the final token in this chunk reaches `(budget + 1) * ratio`.
                        let max_total_in_chunk = self.pos + batch;
                        let use_sparse: u32 = u32::from(max_total_in_chunk >= (budget + 1) * ratio);
                        if use_sparse != 0 {
                            self.launch_bf16_matvec(
                                &cw.idx_wq_b,
                                &self.scratch.csa_qlora,
                                &self.scratch.csa_iq,
                                inh * idim,
                                self.cfg.q_lora_rank,
                                batch,
                            )?;
                            {
                                let mut iqp = self.scratch.csa_iq.ptr();
                                let mut p_arg = pos_u;
                                let mut inh_u = inh as u32;
                                let mut id_u = idim as u32;
                                let mut rot_u = rope as u32;
                                let mut theta = self.cfg.rope_theta;
                                let mut args: [*mut c_void; 6] = [
                                    &mut iqp as *mut _ as *mut c_void,
                                    &mut p_arg as *mut _ as *mut c_void,
                                    &mut inh_u as *mut _ as *mut c_void,
                                    &mut id_u as *mut _ as *mut c_void,
                                    &mut rot_u as *mut _ as *mut c_void,
                                    &mut theta as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `csa_iq` holds `[batch, inh, idim]`.
                                unsafe { self.k.csa_iq_rope.launch((inh_u, b_u, 1), (64, 1, 1), &mut args) }
                                    .map_err(cuda_err)?;
                            }
                            self.launch_bf16_matvec(
                                &cw.idx_weights_proj,
                                &self.scratch.normed,
                                &self.scratch.csa_iw,
                                inh,
                                h,
                                batch,
                            )?;
                            let active_blocks = (max_total_in_chunk / ratio).max(1) as u32;
                            {
                                let mut iqp = self.scratch.csa_iq.ptr();
                                let mut iwp = self.scratch.csa_iw.ptr();
                                let mut pkp = st.pooled_keys.ptr();
                                let mut bsp = self.scratch.csa_blk_scores.ptr();
                                let mut p_arg = pos_u;
                                let mut r_u = ratio as u32;
                                let mut mb_u = self.scratch.max_blocks as u32;
                                let mut inh_u = inh as u32;
                                let mut id_u = idim as u32;
                                let mut args: [*mut c_void; 9] = [
                                    &mut iqp as *mut _ as *mut c_void,
                                    &mut iwp as *mut _ as *mut c_void,
                                    &mut pkp as *mut _ as *mut c_void,
                                    &mut bsp as *mut _ as *mut c_void,
                                    &mut p_arg as *mut _ as *mut c_void,
                                    &mut r_u as *mut _ as *mut c_void,
                                    &mut mb_u as *mut _ as *mut c_void,
                                    &mut inh_u as *mut _ as *mut c_void,
                                    &mut id_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `csa_blk_scores` holds `[batch, max_blocks]`.
                                unsafe {
                                    self.k.csa_indexer_score_blocks.launch(
                                        (active_blocks.div_ceil(4), b_u, 1),
                                        (128, 1, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }
                            {
                                let mut bsp = self.scratch.csa_blk_scores.ptr();
                                let mut stp = self.scratch.csa_sel_toks.ptr();
                                let mut scp = self.scratch.csa_sel_counts.ptr();
                                let mut p_arg = pos_u;
                                let mut r_u = ratio as u32;
                                let mut bud_u = budget as u32;
                                let mut mb_u = self.scratch.max_blocks as u32;
                                let mut ms_u = self.scratch.max_selected as u32;
                                let mut args: [*mut c_void; 8] = [
                                    &mut bsp as *mut _ as *mut c_void,
                                    &mut stp as *mut _ as *mut c_void,
                                    &mut scp as *mut _ as *mut c_void,
                                    &mut p_arg as *mut _ as *mut c_void,
                                    &mut r_u as *mut _ as *mut c_void,
                                    &mut bud_u as *mut _ as *mut c_void,
                                    &mut mb_u as *mut _ as *mut c_void,
                                    &mut ms_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `csa_sel_toks` holds `[batch, max_selected]` and `csa_sel_counts` holds `[batch]`.
                                unsafe { self.k.csa_indexer_select_topk.launch((b_u, 1, 1), (256, 1, 1), &mut args) }
                                    .map_err(cuda_err)?;
                            }
                        }

                        self.launch_bf16_matvec(
                            cw.g_proj.as_ref().unwrap(),
                            &self.scratch.normed,
                            &self.scratch.csa_g_head,
                            lnh,
                            h,
                            batch,
                        )?;
                        {
                            let mut qarp = self.scratch.csa_q_abs_rot.ptr();
                            let mut kvcp = st.kv_cache.ptr();
                            let mut wvcp = cw.w_vc.as_ref().unwrap().ptr();
                            let mut ghp = self.scratch.csa_g_head.ptr();
                            let mut stp = self.scratch.csa_sel_toks.ptr();
                            let mut scp = self.scratch.csa_sel_counts.ptr();
                            let mut op = self.scratch.csa_y.ptr();
                            let mut p_arg = pos_u;
                            let mut nh_u = lnh as u32;
                            let mut kvl_u = kvlora as u32;
                            let mut rope_u = rope as u32;
                            let mut vd_u = vd as u32;
                            let mut ms_u = self.scratch.max_selected as u32;
                            let mut us_u = use_sparse;
                            let mut scale = (self.cfg.qk_head_dim() as f32).powf(-0.5);
                            let mut args: [*mut c_void; 15] = [
                                &mut qarp as *mut _ as *mut c_void,
                                &mut kvcp as *mut _ as *mut c_void,
                                &mut wvcp as *mut _ as *mut c_void,
                                &mut ghp as *mut _ as *mut c_void,
                                &mut stp as *mut _ as *mut c_void,
                                &mut scp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut p_arg as *mut _ as *mut c_void,
                                &mut nh_u as *mut _ as *mut c_void,
                                &mut kvl_u as *mut _ as *mut c_void,
                                &mut rope_u as *mut _ as *mut c_void,
                                &mut vd_u as *mut _ as *mut c_void,
                                &mut ms_u as *mut _ as *mut c_void,
                                &mut us_u as *mut _ as *mut c_void,
                                &mut scale as *mut _ as *mut c_void,
                            ];
                            // SAFETY: all CSA buffers sized for `lnh`, `batch`, and `max_seq`.
                            unsafe { self.k.csa_mla_attn_gate.launch((nh_u, b_u, 1), (128, 1, 1), &mut args) }
                                .map_err(cuda_err)?;
                        }
                        self.launch_linear_ptr(
                            cw.dense.as_ref().unwrap(),
                            self.scratch.csa_y.ptr(),
                            self.scratch.attn_out.ptr(),
                            batch,
                        )?;
                    }
                }
            }

            // Zero-copy TP AllReduce for attention output + fused residual add.
            self.allreduce_and_add_residual(true, batch)?;

            // Post-attention RMSNorm + Dense or MoE MLP.
            self.launch_rmsnorm(&self.scratch.hidden, &self.layers[l].post_attn_norm, &self.scratch.normed, h, batch)?;

            let exp_limit = self.layers[l].expert_swiglu_limit;
            let sh_limit = self.layers[l].share_expert_swiglu_limit;
            let is_dense_mlp = matches!(self.layers[l].mlp, DevMlp::Dense(_));
            if is_dense_mlp {
                self.launch_swiglu_shard_mapped(l, false, batch, 0.0)?;
            } else {
                self.launch_swiglu_shard_mapped(l, true, batch, sh_limit)?;
            }
            if let DevMlp::Moe { router_w, router_bias, experts, .. } = &self.layers[l].mlp {
                self.launch_bf16_matvec(
                    router_w,
                    &self.scratch.normed,
                    &self.scratch.router_logits,
                    self.cfg.num_experts,
                    h,
                    batch,
                )?;
                {
                    let mut rlp = self.scratch.router_logits.ptr();
                    let mut rbp = router_bias.ptr();
                    let mut idp = self.scratch.expert_ids.ptr();
                    let mut wtp = self.scratch.expert_weights.ptr();
                    let mut ne_u = self.cfg.num_experts as u32;
                    let mut ng_u = self.cfg.n_group as u32;
                    let mut tkg_u = self.cfg.topk_group as u32;
                    let mut tk_u = self.cfg.num_experts_per_tok as u32;
                    let mut rsf = self.cfg.routed_scaling_factor;
                    let mut args: [*mut c_void; 9] = [
                        &mut rlp as *mut _ as *mut c_void,
                        &mut rbp as *mut _ as *mut c_void,
                        &mut idp as *mut _ as *mut c_void,
                        &mut wtp as *mut _ as *mut c_void,
                        &mut ne_u as *mut _ as *mut c_void,
                        &mut ng_u as *mut _ as *mut c_void,
                        &mut tkg_u as *mut _ as *mut c_void,
                        &mut tk_u as *mut _ as *mut c_void,
                        &mut rsf as *mut _ as *mut c_void,
                    ];
                    // SAFETY: router buffers match `[batch, num_experts]` and `[batch, top_k]`.
                    unsafe { self.k.moe_router_topk.launch((b_u, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
                }

                if let Some(exps) = experts.as_deref() {
                    let ei_u = self.cfg.moe_intermediate_size as u32;
                    let h_u = h as u32;
                    let tk_u = self.cfg.num_experts_per_tok as u32;
                    let ls_u = self.local_exp_start as u32;
                    let lc_u = self.local_exp_count as u32;
                    let mut xp = self.scratch.normed.ptr();
                    let mut idp = self.scratch.expert_ids.ptr();
                    let mut wtp = self.scratch.expert_weights.ptr();
                    let mut actp = self.scratch.moe_act.ptr();
                    let mut outp = self.scratch.mlp_out.ptr();
                    let mut ei_arg = ei_u;
                    let mut h_arg = h_u;
                    let mut tk_arg = tk_u;
                    let mut ls_arg = ls_u;
                    let mut lc_arg = lc_u;
                    let mut lim_arg = exp_limit;

                    match exps {
                        DevRoutedExperts::Nvfp4 {
                            gate_codes,
                            gate_scales,
                            gate_factors,
                            up_codes,
                            up_scales,
                            up_factors,
                            down_codes,
                            down_scales,
                            down_factors,
                        } => {
                            let mut gcp = gate_codes.ptr();
                            let mut gsp = gate_scales.ptr();
                            let mut gfp = gate_factors.ptr();
                            let mut ucp = up_codes.ptr();
                            let mut usp = up_scales.ptr();
                            let mut ufp = up_factors.ptr();
                            let mut args1: [*mut c_void; 15] = [
                                &mut gcp as *mut _ as *mut c_void,
                                &mut gsp as *mut _ as *mut c_void,
                                &mut gfp as *mut _ as *mut c_void,
                                &mut ucp as *mut _ as *mut c_void,
                                &mut usp as *mut _ as *mut c_void,
                                &mut ufp as *mut _ as *mut c_void,
                                &mut xp as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                                &mut lim_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: NVFP4 slabs hold `local_exp_count` experts; kernel checks `[ls, ls+lc)`.
                            unsafe {
                                self.k.moe_nvfp4_gate_up_swiglu.launch(
                                    (ei_u.div_ceil(4), tk_u, b_u),
                                    (128, 1, 1),
                                    &mut args1,
                                )
                            }
                            .map_err(cuda_err)?;

                            let mut dcp = down_codes.ptr();
                            let mut dsp = down_scales.ptr();
                            let mut dfp = down_factors.ptr();
                            let mut args2: [*mut c_void; 12] = [
                                &mut dcp as *mut _ as *mut c_void,
                                &mut dsp as *mut _ as *mut c_void,
                                &mut dfp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut wtp as *mut _ as *mut c_void,
                                &mut outp as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: NVFP4 down slab holds `local_exp_count` experts; kernel checks bounds.
                            unsafe {
                                self.k.moe_nvfp4_down_accum.launch((h_u.div_ceil(4), b_u, 1), (128, 1, 1), &mut args2)
                            }
                            .map_err(cuda_err)?;
                        }
                        DevRoutedExperts::Mxfp4 {
                            gate_codes,
                            gate_scales,
                            up_codes,
                            up_scales,
                            down_codes,
                            down_scales,
                        } => {
                            let mut gcp = gate_codes.ptr();
                            let mut gsp = gate_scales.ptr();
                            let mut ucp = up_codes.ptr();
                            let mut usp = up_scales.ptr();
                            let mut args1: [*mut c_void; 13] = [
                                &mut gcp as *mut _ as *mut c_void,
                                &mut gsp as *mut _ as *mut c_void,
                                &mut ucp as *mut _ as *mut c_void,
                                &mut usp as *mut _ as *mut c_void,
                                &mut xp as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                                &mut lim_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: MXFP4 slabs hold `local_exp_count` experts; kernel checks bounds.
                            unsafe {
                                self.k.moe_mxfp4_gate_up_swiglu.launch(
                                    (ei_u.div_ceil(4), tk_u, b_u),
                                    (128, 1, 1),
                                    &mut args1,
                                )
                            }
                            .map_err(cuda_err)?;

                            let mut dcp = down_codes.ptr();
                            let mut dsp = down_scales.ptr();
                            let mut args2: [*mut c_void; 11] = [
                                &mut dcp as *mut _ as *mut c_void,
                                &mut dsp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut wtp as *mut _ as *mut c_void,
                                &mut outp as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: MXFP4 down slab holds `local_exp_count` experts.
                            unsafe {
                                self.k.moe_mxfp4_down_accum.launch((h_u.div_ceil(4), b_u, 1), (128, 1, 1), &mut args2)
                            }
                            .map_err(cuda_err)?;
                        }
                        DevRoutedExperts::Fp8Block2d {
                            gate_w,
                            gate_s,
                            up_w,
                            up_s,
                            down_w,
                            down_s,
                            block_rows,
                            block_cols,
                        } => {
                            let mut gwp = gate_w.ptr();
                            let mut gsp = gate_s.ptr();
                            let mut uwp = up_w.ptr();
                            let mut usp = up_s.ptr();
                            let mut br_arg = *block_rows as u32;
                            let mut bc_arg = *block_cols as u32;
                            let mut args1: [*mut c_void; 15] = [
                                &mut gwp as *mut _ as *mut c_void,
                                &mut gsp as *mut _ as *mut c_void,
                                &mut uwp as *mut _ as *mut c_void,
                                &mut usp as *mut _ as *mut c_void,
                                &mut xp as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut br_arg as *mut _ as *mut c_void,
                                &mut bc_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                                &mut lim_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: FP8 slabs hold `local_exp_count` experts.
                            unsafe {
                                self.k.moe_fp8_gate_up_swiglu.launch(
                                    (ei_u.div_ceil(4), tk_u, b_u),
                                    (128, 1, 1),
                                    &mut args1,
                                )
                            }
                            .map_err(cuda_err)?;

                            let mut dwp = down_w.ptr();
                            let mut dsp = down_s.ptr();
                            let mut args2: [*mut c_void; 13] = [
                                &mut dwp as *mut _ as *mut c_void,
                                &mut dsp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut wtp as *mut _ as *mut c_void,
                                &mut outp as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut br_arg as *mut _ as *mut c_void,
                                &mut bc_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: FP8 down slab holds `local_exp_count` experts.
                            unsafe {
                                self.k.moe_fp8_down_accum.launch((h_u.div_ceil(4), b_u, 1), (128, 1, 1), &mut args2)
                            }
                            .map_err(cuda_err)?;
                        }
                        DevRoutedExperts::Bf16 { gate_w, up_w, down_w } => {
                            let mut gwp = gate_w.ptr();
                            let mut uwp = up_w.ptr();
                            let mut args1: [*mut c_void; 11] = [
                                &mut gwp as *mut _ as *mut c_void,
                                &mut uwp as *mut _ as *mut c_void,
                                &mut xp as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                                &mut lim_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: BF16 slabs hold `local_exp_count` experts.
                            unsafe {
                                self.k.moe_bf16_gate_up_swiglu.launch(
                                    (ei_u.div_ceil(4), tk_u, b_u),
                                    (128, 1, 1),
                                    &mut args1,
                                )
                            }
                            .map_err(cuda_err)?;

                            let mut dwp = down_w.ptr();
                            let mut args2: [*mut c_void; 10] = [
                                &mut dwp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut wtp as *mut _ as *mut c_void,
                                &mut outp as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: BF16 down slab holds `local_exp_count` experts.
                            unsafe {
                                self.k.moe_bf16_down_accum.launch((h_u.div_ceil(4), b_u, 1), (128, 1, 1), &mut args2)
                            }
                            .map_err(cuda_err)?;
                        }
                    }
                }
            }

            // Combined zero-copy TP+EP AllReduce for MLP output + fused residual add.
            self.allreduce_and_add_residual(false, batch)?;
        }

        self.pos += batch;
        Ok(())
    }

    /// Runs `final_norm` + sharded `lm_head` on either the last row (`last_only == true`, 1 row)
    /// or all `batch` rows, leaving `[lm_rows, local_vocab_count]` in `self.scratch.logits_local`.
    fn launch_lm_head_rows(&mut self, last_only: bool, batch: usize) -> Result<usize, ModelError> {
        let h = self.cfg.hidden_size;
        let (hidden_ptr, lm_rows) = if last_only {
            (self.scratch.hidden.ptr() + ((batch - 1) * h * 4) as u64, 1)
        } else {
            (self.scratch.hidden.ptr(), batch)
        };
        self.launch_rmsnorm_ptr(hidden_ptr, &self.final_norm, self.scratch.normed.ptr(), h, lm_rows)?;
        self.launch_bf16_matvec(
            &self.lm_head,
            &self.scratch.normed,
            &self.scratch.logits_local,
            self.local_vocab_count,
            h,
            lm_rows,
        )?;
        Ok(lm_rows)
    }

    /// Downloads and allreduces full `[lm_rows, vocab_size]` logits from `self.scratch.logits_local`.
    fn download_full_logits_rows(&mut self, lm_rows: usize) -> Result<Vec<Vec<f32>>, ModelError> {
        self.dev.synchronize().map_err(cuda_err)?;
        let mut local_all = vec![0.0f32; lm_rows * self.local_vocab_count];
        self.dev.download(&self.scratch.logits_local.buf, f32_as_bytes_mut(&mut local_all)).map_err(cuda_err)?;

        let mut results = Vec::with_capacity(lm_rows);
        for t in 0..lm_rows {
            let local_row = &local_all[t * self.local_vocab_count..(t + 1) * self.local_vocab_count];
            if self.world_size <= 1 {
                results.push(local_row.to_vec());
            } else {
                let mut full = vec![0.0f32; self.cfg.vocab_size];
                full[self.local_vocab_start..self.local_vocab_start + self.local_vocab_count]
                    .copy_from_slice(local_row);
                self.comm.allreduce_sum_f32(&mut full)?;
                results.push(full);
            }
        }
        Ok(results)
    }

    /// Distributed GPU argmax over `self.scratch.logits_local[0..lm_rows]`.
    /// Ships only `2 * world_size * lm_rows` floats across ranks instead of `vocab_size * lm_rows`.
    fn compute_greedy_rows(&mut self, last_only: bool, batch: usize) -> Result<Vec<u32>, ModelError> {
        let lm_rows = self.launch_lm_head_rows(last_only, batch)?;
        let mut lp = self.scratch.logits_local.ptr();
        let mut vp = self.scratch.lm_max_vals.ptr();
        let mut ip = self.scratch.lm_max_ids.ptr();
        let mut vl_u = self.local_vocab_count as u32;
        let mut vs_u = self.local_vocab_start as u32;
        let mut args: [*mut c_void; 5] = [
            &mut lp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut vl_u as *mut _ as *mut c_void,
            &mut vs_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `logits_local`, `lm_max_vals`, and `lm_max_ids` cover `lm_rows` rows.
        unsafe { self.k.argmax_f32.launch((lm_rows as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
        self.dev.synchronize().map_err(cuda_err)?;

        let local_vals = self.scratch.lm_max_vals.as_f32_mut(lm_rows).to_vec();
        let local_ids = self.scratch.lm_max_ids.as_u32_mut(lm_rows).to_vec();
        if self.world_size <= 1 {
            return Ok(local_ids);
        }

        // Pack each rank's `(val, id)` into its own non-overlapping slot and sum-reduce.
        // `vocab_size <= 2^24` so every `u32` token ID is represented exactly as `f32`.
        debug_assert!(self.cfg.vocab_size < (1 << 24));
        let mut packed = vec![0.0f32; self.world_size * lm_rows * 2];
        for t in 0..lm_rows {
            let slot = (self.rank * lm_rows + t) * 2;
            packed[slot] = local_vals[t];
            packed[slot + 1] = local_ids[t] as f32;
        }
        self.comm.allreduce_sum_f32(&mut packed)?;

        let mut winners = Vec::with_capacity(lm_rows);
        for t in 0..lm_rows {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_id = 0u32;
            for r in 0..self.world_size {
                let slot = (r * lm_rows + t) * 2;
                let v = packed[slot];
                let id = packed[slot + 1] as u32;
                if v > best_v || (v == best_v && id < best_id) {
                    best_v = v;
                    best_id = id;
                }
            }
            winners.push(best_id);
        }
        Ok(winners)
    }

    /// Distributed GPU near-max logit filter over `self.scratch.logits_local[0..lm_rows]`.
    /// Returns exact `(token_id, logit)` pairs within `delta` of each row's global maximum,
    /// falling back internally to full logits if any rank exceeds `L3_NEAR_CAP` candidates.
    #[allow(clippy::type_complexity)]
    fn compute_near_rows(
        &mut self,
        last_only: bool,
        batch: usize,
        delta: f32,
    ) -> Result<Vec<Vec<(u32, f32)>>, ModelError> {
        let lm_rows = self.launch_lm_head_rows(last_only, batch)?;
        let mut lp = self.scratch.logits_local.ptr();
        let mut vp = self.scratch.lm_max_vals.ptr();
        let mut ip = self.scratch.lm_max_ids.ptr();
        let mut vl_u = self.local_vocab_count as u32;
        let mut vs_u = self.local_vocab_start as u32;
        let mut max_args: [*mut c_void; 5] = [
            &mut lp as *mut _ as *mut c_void,
            &mut vp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut vl_u as *mut _ as *mut c_void,
            &mut vs_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `logits_local`, `lm_max_vals`, `lm_max_ids` cover `lm_rows` rows.
        unsafe { self.k.argmax_f32.launch((lm_rows as u32, 1, 1), (256, 1, 1), &mut max_args) }.map_err(cuda_err)?;
        self.dev.synchronize().map_err(cuda_err)?;

        let mut global_max = self.scratch.lm_max_vals.as_f32_mut(lm_rows).to_vec();
        if self.world_size > 1 {
            let mut packed_max = vec![0.0f32; self.world_size * lm_rows];
            for t in 0..lm_rows {
                packed_max[self.rank * lm_rows + t] = global_max[t];
            }
            self.comm.allreduce_sum_f32(&mut packed_max)?;
            for t in 0..lm_rows {
                let mut m = f32::NEG_INFINITY;
                for r in 0..self.world_size {
                    let v = packed_max[r * lm_rows + t];
                    if v > m {
                        m = v;
                    }
                }
                global_max[t] = m;
            }
        }

        // Write `global_max[t] - delta - 1e-3` into mapped `lm_thresholds` and filter on GPU.
        {
            let thrs = self.scratch.lm_thresholds.as_f32_mut(lm_rows);
            for t in 0..lm_rows {
                thrs[t] = global_max[t] - delta - 1e-3;
            }
        }
        let mut tp = self.scratch.lm_thresholds.ptr();
        let mut nip = self.scratch.lm_near_ids.ptr();
        let mut nvp = self.scratch.lm_near_vals.ptr();
        let mut ncp = self.scratch.lm_near_counts.ptr();
        let mut cap_u = L3_NEAR_CAP as u32;
        let mut f_args: [*mut c_void; 8] = [
            &mut lp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut nip as *mut _ as *mut c_void,
            &mut nvp as *mut _ as *mut c_void,
            &mut ncp as *mut _ as *mut c_void,
            &mut vl_u as *mut _ as *mut c_void,
            &mut vs_u as *mut _ as *mut c_void,
            &mut cap_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `lm_near_ids`, `lm_near_vals` hold `[lm_rows, L3_NEAR_CAP]` and `lm_near_counts` holds `lm_rows`.
        unsafe { self.k.filter_near_logits.launch((lm_rows as u32, 1, 1), (256, 1, 1), &mut f_args) }
            .map_err(cuda_err)?;
        self.dev.synchronize().map_err(cuda_err)?;

        let local_counts = self.scratch.lm_near_counts.as_u32_mut(lm_rows).to_vec();
        let local_overflow = local_counts.iter().any(|&c| (c as usize) > L3_NEAR_CAP);

        if self.world_size <= 1 {
            if local_overflow {
                let full = self.download_full_logits_rows(lm_rows)?;
                return Ok(full
                    .into_iter()
                    .enumerate()
                    .map(|(t, row)| {
                        let thr = global_max[t] - delta - 1e-3;
                        row.into_iter().enumerate().filter(|&(_, v)| v >= thr).map(|(i, v)| (i as u32, v)).collect()
                    })
                    .collect());
            }
            let ids = self.scratch.lm_near_ids.as_u32_mut(lm_rows * L3_NEAR_CAP);
            let vals = self.scratch.lm_near_vals.as_f32_mut(lm_rows * L3_NEAR_CAP);
            let mut out = Vec::with_capacity(lm_rows);
            for (t, &lc) in local_counts.iter().enumerate().take(lm_rows) {
                let c = lc as usize;
                let base = t * L3_NEAR_CAP;
                let mut row = Vec::with_capacity(c);
                for k in 0..c {
                    row.push((ids[base + k], vals[base + k]));
                }
                out.push(row);
            }
            return Ok(out);
        }

        // Gather per-rank counts and overflow flag with one tiny collective.
        let mut meta = vec![0.0f32; self.world_size * (lm_rows + 1)];
        meta[self.rank * (lm_rows + 1)] = if local_overflow { 1.0 } else { 0.0 };
        for (t, &lc) in local_counts.iter().enumerate().take(lm_rows) {
            meta[self.rank * (lm_rows + 1) + 1 + t] = lc as f32;
        }
        self.comm.allreduce_sum_f32(&mut meta)?;
        let any_overflow = (0..self.world_size).any(|r| meta[r * (lm_rows + 1)] > 0.5);
        if any_overflow {
            let full = self.download_full_logits_rows(lm_rows)?;
            return Ok(full
                .into_iter()
                .enumerate()
                .map(|(t, row)| {
                    let thr = global_max[t] - delta - 1e-3;
                    row.into_iter().enumerate().filter(|&(_, v)| v >= thr).map(|(i, v)| (i as u32, v)).collect()
                })
                .collect());
        }

        // Compute deterministic per-rank offsets into one flat `[total_pairs * 2]` collective buffer.
        let mut counts = vec![vec![0usize; lm_rows]; self.world_size];
        let mut total_pairs = 0usize;
        for (r, rank_counts) in counts.iter_mut().enumerate().take(self.world_size) {
            for (t, slot) in rank_counts.iter_mut().enumerate().take(lm_rows) {
                let c = meta[r * (lm_rows + 1) + 1 + t] as usize;
                *slot = c;
                total_pairs += c;
            }
        }
        if total_pairs == 0 {
            return Ok(vec![Vec::new(); lm_rows]);
        }
        let mut flat = vec![0.0f32; total_pairs * 2];
        let mut my_off = 0usize;
        for rank_counts in counts.iter().take(self.rank) {
            my_off += rank_counts.iter().take(lm_rows).sum::<usize>();
        }
        {
            let ids = self.scratch.lm_near_ids.as_u32_mut(lm_rows * L3_NEAR_CAP);
            let vals = self.scratch.lm_near_vals.as_f32_mut(lm_rows * L3_NEAR_CAP);
            let mut cursor = my_off;
            for (t, &c) in counts[self.rank].iter().enumerate().take(lm_rows) {
                let base = t * L3_NEAR_CAP;
                for k in 0..c {
                    flat[cursor * 2] = ids[base + k] as f32;
                    flat[cursor * 2 + 1] = vals[base + k];
                    cursor += 1;
                }
            }
        }
        self.comm.allreduce_sum_f32(&mut flat)?;

        let mut out = vec![Vec::new(); lm_rows];
        let mut cursor = 0usize;
        for rank_counts in counts.iter().take(self.world_size) {
            for (t, &c) in rank_counts.iter().enumerate().take(lm_rows) {
                out[t].reserve(c);
                for _ in 0..c {
                    out[t].push((flat[cursor * 2] as u32, flat[cursor * 2 + 1]));
                    cursor += 1;
                }
            }
        }
        Ok(out)
    }

    fn forward_chunk(
        &mut self,
        tokens: &[u32],
        need_logits_last: bool,
        need_all_logits: bool,
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        self.forward_chunk_body(tokens)?;
        if !need_logits_last && !need_all_logits {
            return Ok(Vec::new());
        }
        let lm_rows = self.launch_lm_head_rows(!need_all_logits, tokens.len())?;
        self.download_full_logits_rows(lm_rows)
    }

    /// Returns this rank's shard summary `(rank, world_size, local_heads, local_experts, local_vocab)`.
    pub fn shard_info(&self) -> (usize, usize, usize, usize, usize) {
        (self.rank, self.world_size, self.local_head_count, self.local_exp_count, self.local_vocab_count)
    }

    /// Greedy generation using distributed GPU argmax (no full-vocab collective or download).
    /// Returns `(generated_tokens, prefill_secs, decode_secs)`.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<(Vec<u32>, f64, f64), ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Format("generate requires a non-empty prompt".into()));
        }
        let t0 = std::time::Instant::now();
        let mut next = self.prefill_greedy(prompt)?;
        let prefill_secs = t0.elapsed().as_secs_f64();
        let t1 = std::time::Instant::now();
        let mut generated = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            generated.push(next);
            if self.rank == 0 {
                on_token(next);
            }
            if next == eos {
                break;
            }
            if generated.len() < max_new {
                next = self.step_greedy(next)?;
            }
        }
        let decode_secs = t1.elapsed().as_secs_f64();
        Ok((generated, prefill_secs, decode_secs))
    }

    /// Streams a checkpoint layer-by-layer from `model_dir`, quantizes this rank's routed experts
    /// on the GPU (`Nvfp4` / `Mxfp4` / `Native`), and writes a compact pre-sharded binary file
    /// `out_file` (~103 GiB per rank for 560B Ling-3.3-flash at `world_size = 3`).
    ///
    /// Peak GPU and host memory stays under ~4 GiB because each layer is freed immediately after
    /// writing to disk.
    pub fn save_shard(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        model_dir: &Path,
        out_file: &Path,
        rank: usize,
        world_size: usize,
        expert_quant: Ling3ExpertQuant,
    ) -> Result<u64, ModelError> {
        if rank >= world_size || world_size == 0 {
            return Err(ModelError::Format(format!("invalid rank {rank} for world_size {world_size}")));
        }
        let cfg = load_config(model_dir)?;
        let cfg_bytes = std::fs::read(model_dir.join("config.json"))
            .map_err(|e| ModelError::Format(format!("read config.json: {e}")))?;
        let weights = Weights::open_dir(model_dir)?;
        validate_weights(&weights, &cfg)?;
        let k = Ling3Kernels::load(module)?;

        let (local_head_start, local_head_count) = head_partition(&cfg, rank, world_size);
        let (local_exp_start, local_exp_count) = balanced_partition(cfg.num_experts, rank, world_size);
        let (local_vocab_start, local_vocab_count) = balanced_partition(cfg.vocab_size, rank, world_size);

        if let Some(parent) = out_file.parent() {
            std::fs::create_dir_all(parent).map_err(|e| ModelError::Format(format!("mkdir: {e}")))?;
        }
        let f =
            File::create(out_file).map_err(|e| ModelError::Format(format!("create {}: {e}", out_file.display())))?;
        let mut sw =
            ShardWriter { dev, w: BufWriter::with_capacity(16 * 1024 * 1024, f), dl_buf: Vec::new(), total_bytes: 0 };
        sw.write_raw(SHARD_MAGIC)?;
        sw.write_raw(&1u32.to_le_bytes())?;
        sw.write_raw(&(rank as u32).to_le_bytes())?;
        sw.write_raw(&(world_size as u32).to_le_bytes())?;
        sw.write_raw(&[quant_to_u8(expert_quant)])?;
        sw.write_raw(&(cfg_bytes.len() as u32).to_le_bytes())?;
        sw.write_raw(&cfg_bytes)?;

        let h = cfg.hidden_size;
        sw.write_blob(weights.bytes("model.word_embeddings.weight")?)?;
        sw.write_blob(weights.bytes("model.norm.weight")?)?;
        let lm_raw = weights.bytes("lm_head.weight")?;
        sw.write_blob(&lm_raw[local_vocab_start * h * 2..(local_vocab_start + local_vocab_count) * h * 2])?;

        let hd = cfg.head_dim;
        let kda_total = cfg.kda_proj_dim();
        let kda_start = local_head_start * hd;
        let kda_count = local_head_count * hd;
        let qk_hd = cfg.qk_head_dim();
        let csa_qb_total = cfg.num_attention_heads * qk_hd;
        let csa_qb_start = local_head_start * qk_hd;
        let csa_qb_count = local_head_count * qk_hd;
        let csa_v_total = cfg.num_attention_heads * cfg.v_head_dim;
        let csa_v_start = local_head_start * cfg.v_head_dim;
        let csa_v_count = local_head_count * cfg.v_head_dim;
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let blk = cfg.fp8_block_rows.max(cfg.fp8_block_cols).max(16);

        let started = std::time::Instant::now();
        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if cfg.num_hidden_layers >= 32 && (l % 4 == 0 || l + 1 == cfg.num_hidden_layers) {
                eprintln!(
                    "[shard-ling3 rank {rank}/{world_size}] layer {}/{} ({:.2} GiB written, {:.1}s)",
                    l + 1,
                    cfg.num_hidden_layers,
                    sw.total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                    started.elapsed().as_secs_f64()
                );
            }
            let lp = format!("model.layers.{l}");
            sw.write_blob(weights.bytes(&format!("{lp}.input_layernorm.weight"))?)?;
            sw.write_blob(weights.bytes(&format!("{lp}.post_attention_layernorm.weight"))?)?;

            let ap = format!("{lp}.attention");
            match kind {
                Ling3LayerKind::Kda => {
                    sw.write_blob(weights.bytes(&format!("{ap}.o_norm.weight"))?)?;
                    if local_head_count > 0 {
                        let ksz = cfg.short_conv_kernel_size;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.b_proj.weight"))?
                                [local_head_start * h * 2..(local_head_start + local_head_count) * h * 2],
                        )?;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.q_conv1d.weight"))?
                                [kda_start * ksz * 2..(kda_start + kda_count) * ksz * 2],
                        )?;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.k_conv1d.weight"))?
                                [kda_start * ksz * 2..(kda_start + kda_count) * ksz * 2],
                        )?;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.v_conv1d.weight"))?
                                [kda_start * ksz * 2..(kda_start + kda_count) * ksz * 2],
                        )?;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.A_log"))?
                                [local_head_start * 4..(local_head_start + local_head_count) * 4],
                        )?;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.dt_bias"))?[kda_start * 4..(kda_start + kda_count) * 4],
                        )?;
                        for name in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
                            let lin = DevLinear::load_row_slice(
                                dev,
                                &weights,
                                &format!("{ap}.{name}"),
                                kda_total,
                                h,
                                kda_start,
                                kda_count,
                                &cfg,
                            )?
                            .unwrap();
                            sw.write_linear(&lin)?;
                        }
                        let olin = DevLinear::load_col_slice(
                            dev,
                            &weights,
                            &format!("{ap}.o_proj"),
                            h,
                            kda_total,
                            kda_start,
                            kda_count,
                            &cfg,
                        )?
                        .unwrap();
                        sw.write_linear(&olin)?;
                    }
                }
                Ling3LayerKind::Csa => {
                    let ip = format!("{ap}.indexer");
                    sw.write_linear(&DevLinear::load(
                        dev,
                        &weights,
                        &format!("{ap}.q_a_proj"),
                        cfg.q_lora_rank,
                        h,
                        &cfg,
                    )?)?;
                    sw.write_blob(weights.bytes(&format!("{ap}.q_a_layernorm.weight"))?)?;
                    sw.write_linear(&DevLinear::load(
                        dev,
                        &weights,
                        &format!("{ap}.kv_a_proj_with_mqa"),
                        kv_a_out,
                        h,
                        &cfg,
                    )?)?;
                    sw.write_blob(weights.bytes(&format!("{ap}.kv_a_layernorm.weight"))?)?;
                    sw.write_blob(weights.bytes(&format!("{ip}.wq_b.weight"))?)?;
                    sw.write_blob(weights.bytes(&format!("{ip}.wk.weight"))?)?;
                    sw.write_blob(weights.bytes(&format!("{ip}.wk_gate.weight"))?)?;
                    sw.write_blob(weights.bytes(&format!("{ip}.wk_gate_ape"))?)?;
                    sw.write_blob(weights.bytes(&format!("{ip}.k_norm.weight"))?)?;
                    sw.write_blob(weights.bytes(&format!("{ip}.k_norm.bias"))?)?;
                    sw.write_blob(weights.bytes(&format!("{ip}.weights_proj.weight"))?)?;
                    if local_head_count > 0 {
                        let qbl = DevLinear::load_row_slice(
                            dev,
                            &weights,
                            &format!("{ap}.q_b_proj"),
                            csa_qb_total,
                            cfg.q_lora_rank,
                            csa_qb_start,
                            csa_qb_count,
                            &cfg,
                        )?
                        .unwrap();
                        sw.write_linear(&qbl)?;
                        let wkc_ph = cfg.qk_nope_head_dim * cfg.kv_lora_rank * 2;
                        let wvc_ph = cfg.kv_lora_rank * cfg.v_head_dim * 2;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.w_kc"))?
                                [local_head_start * wkc_ph..(local_head_start + local_head_count) * wkc_ph],
                        )?;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.w_vc"))?
                                [local_head_start * wvc_ph..(local_head_start + local_head_count) * wvc_ph],
                        )?;
                        sw.write_blob(
                            &weights.bytes(&format!("{ap}.g_proj.weight"))?
                                [local_head_start * h * 2..(local_head_start + local_head_count) * h * 2],
                        )?;
                        let dl = DevLinear::load_col_slice(
                            dev,
                            &weights,
                            &format!("{ap}.dense"),
                            h,
                            csa_v_total,
                            csa_v_start,
                            csa_v_count,
                            &cfg,
                        )?
                        .unwrap();
                        sw.write_linear(&dl)?;
                    }
                }
            }

            let mp = format!("{lp}.mlp");
            let write_swiglu = |sw: &mut ShardWriter<'d>, prefix: &str, inter_total: usize| -> Result<(), ModelError> {
                let (b0, bc) = balanced_partition(inter_total / blk, rank, world_size);
                let (i0, ic) = (b0 * blk, bc * blk);
                if ic > 0 {
                    sw.write_linear(
                        &DevLinear::load_row_slice(
                            dev,
                            &weights,
                            &format!("{prefix}.gate_proj"),
                            inter_total,
                            h,
                            i0,
                            ic,
                            &cfg,
                        )?
                        .unwrap(),
                    )?;
                    sw.write_linear(
                        &DevLinear::load_row_slice(
                            dev,
                            &weights,
                            &format!("{prefix}.up_proj"),
                            inter_total,
                            h,
                            i0,
                            ic,
                            &cfg,
                        )?
                        .unwrap(),
                    )?;
                    sw.write_linear(
                        &DevLinear::load_col_slice(
                            dev,
                            &weights,
                            &format!("{prefix}.down_proj"),
                            h,
                            inter_total,
                            i0,
                            ic,
                            &cfg,
                        )?
                        .unwrap(),
                    )?;
                }
                Ok(())
            };

            if !cfg.is_moe_layer(l) {
                write_swiglu(&mut sw, &mp, cfg.intermediate_size)?;
            } else {
                sw.write_blob(weights.bytes(&format!("{mp}.gate.weight"))?)?;
                sw.write_blob(weights.bytes(&format!("{mp}.gate.expert_bias"))?)?;
                write_swiglu(&mut sw, &format!("{mp}.shared_experts"), cfg.moe_shared_expert_intermediate_size)?;
                if let Some(exps) =
                    load_routed_experts(dev, &k, &weights, l, local_exp_start, local_exp_count, &cfg, expert_quant)?
                {
                    match &exps {
                        DevRoutedExperts::Nvfp4 {
                            gate_codes,
                            gate_scales,
                            gate_factors,
                            up_codes,
                            up_scales,
                            up_factors,
                            down_codes,
                            down_scales,
                            down_factors,
                        } => {
                            for b in [
                                gate_codes,
                                gate_scales,
                                gate_factors,
                                up_codes,
                                up_scales,
                                up_factors,
                                down_codes,
                                down_scales,
                                down_factors,
                            ] {
                                sw.write_devbuf(b)?;
                            }
                        }
                        DevRoutedExperts::Mxfp4 {
                            gate_codes,
                            gate_scales,
                            up_codes,
                            up_scales,
                            down_codes,
                            down_scales,
                        } => {
                            for b in [gate_codes, gate_scales, up_codes, up_scales, down_codes, down_scales] {
                                sw.write_devbuf(b)?;
                            }
                        }
                        DevRoutedExperts::Fp8Block2d { gate_w, gate_s, up_w, up_s, down_w, down_s, .. } => {
                            for b in [gate_w, gate_s, up_w, up_s, down_w, down_s] {
                                sw.write_devbuf(b)?;
                            }
                        }
                        DevRoutedExperts::Bf16 { gate_w, up_w, down_w } => {
                            for b in [gate_w, up_w, down_w] {
                                sw.write_devbuf(b)?;
                            }
                        }
                    }
                }
            }
        }
        sw.flush()?;
        Ok(sw.total_bytes)
    }

    /// Loads a pre-sharded binary file created by [`Self::save_shard`] sequentially into GPU memory.
    pub fn load_shard(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        shard_file: &Path,
        max_seq: usize,
        comm: Arc<dyn Comm>,
    ) -> Result<Self, ModelError> {
        let f = File::open(shard_file)
            .map_err(|e| ModelError::Format(format!("open shard {}: {e}", shard_file.display())))?;
        let mut sr = ShardReader { dev, r: BufReader::with_capacity(16 * 1024 * 1024, f), tmp: Vec::new() };

        let mut magic = [0u8; 8];
        sr.read_exact(&mut magic)?;
        if &magic != SHARD_MAGIC {
            return Err(ModelError::Format(format!("invalid Ling-3.3 shard magic in {}", shard_file.display())));
        }
        let version = sr.read_u32()?;
        if version != 1 {
            return Err(ModelError::Format(format!("unsupported shard version {version}")));
        }
        let file_rank = sr.read_u32()? as usize;
        let file_world = sr.read_u32()? as usize;
        if file_rank != comm.rank() || file_world != comm.world_size() {
            return Err(ModelError::Format(format!(
                "shard file is for rank {file_rank}/{file_world}, but process is rank {}/{}",
                comm.rank(),
                comm.world_size()
            )));
        }
        let mut q_byte = [0u8; 1];
        sr.read_exact(&mut q_byte)?;
        let expert_quant = u8_to_quant(q_byte[0])?;
        let cfg_len = sr.read_u32()? as usize;
        let mut cfg_bytes = vec![0u8; cfg_len];
        sr.read_exact(&mut cfg_bytes)?;
        let cfg = dluth_model::ling3::config::parse_config_bytes(&cfg_bytes)?;
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Format(format!(
                "max_seq ({max_seq}) must be in 1..={}",
                cfg.max_position_embeddings
            )));
        }

        let k = Ling3Kernels::load(module)?;
        let rank = comm.rank();
        let world_size = comm.world_size();
        let (_, local_head_count) = head_partition(&cfg, rank, world_size);
        let (local_exp_start, local_exp_count) = balanced_partition(cfg.num_experts, rank, world_size);
        let (local_vocab_start, local_vocab_count) = balanced_partition(cfg.vocab_size, rank, world_size);

        let embed = sr.read_devbuf()?;
        let final_norm = sr.read_devbuf()?;
        let lm_head = sr.read_devbuf()?;

        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let kda_count = local_head_count * hd;
        let csa_qb_count = local_head_count * cfg.qk_head_dim();
        let csa_v_count = local_head_count * cfg.v_head_dim;
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let blk = cfg.fp8_block_rows.max(cfg.fp8_block_cols).max(16);

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut kda_idx_of_layer = vec![None; cfg.num_hidden_layers];
        let mut csa_idx_of_layer = vec![None; cfg.num_hidden_layers];
        let mut kda_count_layers = 0usize;
        let mut csa_count_layers = 0usize;
        let started = std::time::Instant::now();

        for (l, &kind) in cfg.layer_kinds.iter().enumerate() {
            if cfg.num_hidden_layers >= 32 && (l % 8 == 0 || l + 1 == cfg.num_hidden_layers) {
                eprintln!(
                    "[ling3 shard rank {rank}/{world_size}] loaded layer {}/{} ({:.1}s)",
                    l + 1,
                    cfg.num_hidden_layers,
                    started.elapsed().as_secs_f64()
                );
            }
            let input_norm = sr.read_devbuf()?;
            let post_attn_norm = sr.read_devbuf()?;
            let attn = match kind {
                Ling3LayerKind::Kda => {
                    kda_idx_of_layer[l] = Some(kda_count_layers);
                    kda_count_layers += 1;
                    let o_norm = sr.read_devbuf()?;
                    if local_head_count > 0 {
                        let b_proj = Some(sr.read_devbuf()?);
                        let q_conv1d = Some(sr.read_devbuf()?);
                        let k_conv1d = Some(sr.read_devbuf()?);
                        let v_conv1d = Some(sr.read_devbuf()?);
                        let a_log = Some(sr.read_devbuf()?);
                        let dt_bias = Some(sr.read_devbuf()?);
                        let q_proj = Some(sr.read_linear(&cfg, kda_count, h)?);
                        let k_proj = Some(sr.read_linear(&cfg, kda_count, h)?);
                        let v_proj = Some(sr.read_linear(&cfg, kda_count, h)?);
                        let f_proj = Some(sr.read_linear(&cfg, kda_count, h)?);
                        let g_proj = Some(sr.read_linear(&cfg, kda_count, h)?);
                        let o_proj = Some(sr.read_linear(&cfg, h, kda_count)?);
                        DevAttn::Kda(DevKdaLayer {
                            q_proj,
                            k_proj,
                            v_proj,
                            f_proj,
                            g_proj,
                            o_proj,
                            b_proj,
                            q_conv1d,
                            k_conv1d,
                            v_conv1d,
                            a_log,
                            dt_bias,
                            o_norm,
                        })
                    } else {
                        DevAttn::Kda(DevKdaLayer {
                            q_proj: None,
                            k_proj: None,
                            v_proj: None,
                            f_proj: None,
                            g_proj: None,
                            o_proj: None,
                            b_proj: None,
                            q_conv1d: None,
                            k_conv1d: None,
                            v_conv1d: None,
                            a_log: None,
                            dt_bias: None,
                            o_norm,
                        })
                    }
                }
                Ling3LayerKind::Csa => {
                    csa_idx_of_layer[l] = Some(csa_count_layers);
                    csa_count_layers += 1;
                    let q_a_proj = sr.read_linear(&cfg, cfg.q_lora_rank, h)?;
                    let q_a_norm = sr.read_devbuf()?;
                    let kv_a_proj = sr.read_linear(&cfg, kv_a_out, h)?;
                    let kv_a_norm = sr.read_devbuf()?;
                    let idx_wq_b = sr.read_devbuf()?;
                    let idx_wk = sr.read_devbuf()?;
                    let idx_wk_gate = sr.read_devbuf()?;
                    let idx_wk_gate_ape = sr.read_devbuf()?;
                    let idx_k_norm_w = sr.read_devbuf()?;
                    let idx_k_norm_b = sr.read_devbuf()?;
                    let idx_weights_proj = sr.read_devbuf()?;
                    let (q_b_proj, w_kc, w_vc, g_proj, dense) = if local_head_count > 0 {
                        (
                            Some(sr.read_linear(&cfg, csa_qb_count, cfg.q_lora_rank)?),
                            Some(sr.read_devbuf()?),
                            Some(sr.read_devbuf()?),
                            Some(sr.read_devbuf()?),
                            Some(sr.read_linear(&cfg, h, csa_v_count)?),
                        )
                    } else {
                        (None, None, None, None, None)
                    };
                    DevAttn::Csa(DevCsaLayer {
                        q_a_proj,
                        q_a_norm,
                        q_b_proj,
                        kv_a_proj,
                        kv_a_norm,
                        w_kc,
                        w_vc,
                        g_proj,
                        dense,
                        idx_wq_b,
                        idx_wk,
                        idx_wk_gate,
                        idx_wk_gate_ape,
                        idx_k_norm_w,
                        idx_k_norm_b,
                        idx_weights_proj,
                    })
                }
            };

            let read_swiglu =
                |sr: &mut ShardReader<'d>, inter_total: usize| -> Result<DevSwiGluShard<'d>, ModelError> {
                    let (_, bc) = balanced_partition(inter_total / blk, rank, world_size);
                    let ic = bc * blk;
                    if ic > 0 {
                        Ok(DevSwiGluShard {
                            local_inter: ic,
                            gate_proj: Some(sr.read_linear(&cfg, ic, h)?),
                            up_proj: Some(sr.read_linear(&cfg, ic, h)?),
                            down_proj: Some(sr.read_linear(&cfg, h, ic)?),
                        })
                    } else {
                        Ok(DevSwiGluShard { local_inter: 0, gate_proj: None, up_proj: None, down_proj: None })
                    }
                };

            let mlp = if !cfg.is_moe_layer(l) {
                DevMlp::Dense(Box::new(read_swiglu(&mut sr, cfg.intermediate_size)?))
            } else {
                let router_w = sr.read_devbuf()?;
                let router_bias = sr.read_devbuf()?;
                let shared = Box::new(read_swiglu(&mut sr, cfg.moe_shared_expert_intermediate_size)?);
                let experts = if local_exp_count == 0 {
                    None
                } else {
                    Some(Box::new(match (cfg.weight_format, expert_quant) {
                        (Ling3WeightFormat::Fp8Block128Nvfp4Experts, _) | (_, Ling3ExpertQuant::Nvfp4) => {
                            DevRoutedExperts::Nvfp4 {
                                gate_codes: sr.read_devbuf()?,
                                gate_scales: sr.read_devbuf()?,
                                gate_factors: sr.read_devbuf()?,
                                up_codes: sr.read_devbuf()?,
                                up_scales: sr.read_devbuf()?,
                                up_factors: sr.read_devbuf()?,
                                down_codes: sr.read_devbuf()?,
                                down_scales: sr.read_devbuf()?,
                                down_factors: sr.read_devbuf()?,
                            }
                        }
                        (_, Ling3ExpertQuant::Mxfp4) => DevRoutedExperts::Mxfp4 {
                            gate_codes: sr.read_devbuf()?,
                            gate_scales: sr.read_devbuf()?,
                            up_codes: sr.read_devbuf()?,
                            up_scales: sr.read_devbuf()?,
                            down_codes: sr.read_devbuf()?,
                            down_scales: sr.read_devbuf()?,
                        },
                        (Ling3WeightFormat::Fp8Block128, Ling3ExpertQuant::Native) => DevRoutedExperts::Fp8Block2d {
                            gate_w: sr.read_devbuf()?,
                            gate_s: sr.read_devbuf()?,
                            up_w: sr.read_devbuf()?,
                            up_s: sr.read_devbuf()?,
                            down_w: sr.read_devbuf()?,
                            down_s: sr.read_devbuf()?,
                            block_rows: cfg.fp8_block_rows,
                            block_cols: cfg.fp8_block_cols,
                        },
                        (Ling3WeightFormat::Bf16, Ling3ExpertQuant::Native) => DevRoutedExperts::Bf16 {
                            gate_w: sr.read_devbuf()?,
                            up_w: sr.read_devbuf()?,
                            down_w: sr.read_devbuf()?,
                        },
                    }))
                };
                DevMlp::Moe { router_w, router_bias, shared, experts }
            };

            layers.push(DevLayer {
                input_norm,
                post_attn_norm,
                attn,
                mlp,
                expert_swiglu_limit: cfg.expert_swiglu_limits[l],
                share_expert_swiglu_limit: cfg.share_expert_swiglu_limits[l],
            });
        }

        let conv_hist = kda_count.max(1) * (cfg.short_conv_kernel_size - 1);
        let rec_elems = local_head_count.max(1) * hd * hd;
        let mut kda_states = Vec::with_capacity(kda_count_layers);
        for _ in 0..kda_count_layers {
            kda_states.push(DevKdaState {
                q_conv: DevBuf::alloc_zeroed(dev, conv_hist * 4)?,
                k_conv: DevBuf::alloc_zeroed(dev, conv_hist * 4)?,
                v_conv: DevBuf::alloc_zeroed(dev, conv_hist * 4)?,
                recurrent: DevBuf::alloc_zeroed(dev, rec_elems * 4)?,
            });
        }
        let max_blocks = (max_seq / cfg.index_compress_ratio) + 1;
        let max_selected = (cfg.index_block_budget() + 1) * cfg.index_compress_ratio;
        let mut csa_states = Vec::with_capacity(csa_count_layers);
        for _ in 0..csa_count_layers {
            csa_states.push(DevCsaState {
                kv_cache: DevBuf::alloc_zeroed(dev, max_seq * kv_a_out * 4)?,
                raw_wk: DevBuf::alloc_zeroed(dev, cfg.index_compress_ratio * cfg.index_head_dim * 4)?,
                raw_wk_gate: DevBuf::alloc_zeroed(dev, cfg.index_compress_ratio * cfg.index_head_dim * 4)?,
                raw_pos0: DevBuf::alloc_zeroed(dev, 4)?,
                raw_count: DevBuf::alloc_zeroed(dev, 4)?,
                pooled_keys: DevBuf::alloc_zeroed(dev, max_blocks * cfg.index_head_dim * 4)?,
            });
        }

        let mb = PREFILL_CHUNK.min(max_seq);
        let max_inter = cfg.intermediate_size.max(cfg.moe_shared_expert_intermediate_size);
        let max_tc_cols = h.max(kda_count).max(csa_v_count).max(max_inter).max(cfg.q_lora_rank);
        let scratch = Scratch {
            max_batch: mb,
            max_blocks,
            max_selected,
            tok_ids: DevBuf::alloc(dev, mb * 4)?,
            hidden: DevBuf::alloc(dev, mb * h * 4)?,
            normed: DevBuf::alloc(dev, mb * h * 4)?,
            attn_out: DevMapped::alloc(dev, mb * h * 4)?,
            mlp_out: DevMapped::alloc(dev, mb * h * 4)?,
            fp8_act_q: DevBuf::alloc(dev, mb * max_tc_cols)?,
            fp8_act_s: DevBuf::alloc(dev, mb * max_tc_cols.div_ceil(128) * 4)?,
            kda_q: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_k: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_v: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_f: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_g: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_b: DevBuf::alloc(dev, mb * local_head_count.max(1) * 4)?,
            kda_qc: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_kc: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_vc: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            kda_y: DevBuf::alloc(dev, mb * kda_count.max(1) * 4)?,
            csa_qa: DevBuf::alloc(dev, mb * cfg.q_lora_rank * 4)?,
            csa_qlora: DevBuf::alloc(dev, mb * cfg.q_lora_rank * 4)?,
            csa_qb: DevBuf::alloc(dev, mb * csa_qb_count.max(1) * 4)?,
            csa_q_abs_rot: DevBuf::alloc(dev, mb * local_head_count.max(1) * kv_a_out * 4)?,
            csa_kva: DevBuf::alloc(dev, mb * kv_a_out * 4)?,
            csa_g_head: DevBuf::alloc(dev, mb * local_head_count.max(1) * 4)?,
            csa_y: DevBuf::alloc(dev, mb * csa_v_count.max(1) * 4)?,
            csa_wk: DevBuf::alloc(dev, mb * cfg.index_head_dim * 4)?,
            csa_wk_gate: DevBuf::alloc(dev, mb * cfg.index_head_dim * 4)?,
            csa_iq: DevBuf::alloc(dev, mb * cfg.index_n_heads * cfg.index_head_dim * 4)?,
            csa_iw: DevBuf::alloc(dev, mb * cfg.index_n_heads * 4)?,
            csa_blk_scores: DevBuf::alloc(dev, mb * max_blocks * 4)?,
            csa_sel_toks: DevBuf::alloc(dev, mb * max_selected * 4)?,
            csa_sel_counts: DevBuf::alloc(dev, mb * 4)?,
            mlp_act: DevBuf::alloc(dev, mb * max_inter * 4)?,
            router_logits: DevBuf::alloc(dev, mb * cfg.num_experts * 4)?,
            expert_ids: DevBuf::alloc(dev, mb * cfg.num_experts_per_tok * 4)?,
            expert_weights: DevBuf::alloc(dev, mb * cfg.num_experts_per_tok * 4)?,
            moe_act: DevBuf::alloc(dev, mb * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 4)?,
            logits_local: DevBuf::alloc(dev, mb * local_vocab_count.max(1) * 4)?,
            lm_max_vals: DevMapped::alloc(dev, mb * 4)?,
            lm_max_ids: DevMapped::alloc(dev, mb * 4)?,
            lm_thresholds: DevMapped::alloc(dev, mb * 4)?,
            lm_near_ids: DevMapped::alloc(dev, mb * L3_NEAR_CAP * 4)?,
            lm_near_vals: DevMapped::alloc(dev, mb * L3_NEAR_CAP * 4)?,
            lm_near_counts: DevMapped::alloc(dev, mb * 4)?,
        };

        if world_size > 1 {
            comm.barrier()?;
        }
        Ok(Self {
            dev,
            k,
            cfg,
            comm,
            rank,
            world_size,
            local_head_count,
            local_exp_start,
            local_exp_count,
            local_vocab_start,
            local_vocab_count,
            max_seq,
            pos: 0,
            embed,
            final_norm,
            lm_head,
            layers,
            kda_idx_of_layer,
            csa_idx_of_layer,
            kda_states,
            csa_states,
            scratch,
        })
    }
}

const SHARD_MAGIC: &[u8; 8] = b"DLUTH3S1";

struct ShardWriter<'d> {
    dev: &'d CudaDevice,
    w: BufWriter<File>,
    dl_buf: Vec<u8>,
    total_bytes: u64,
}

impl<'d> ShardWriter<'d> {
    fn io_err(e: std::io::Error) -> ModelError {
        ModelError::Format(format!("write shard: {e}"))
    }

    fn write_raw(&mut self, bytes: &[u8]) -> Result<(), ModelError> {
        self.w.write_all(bytes).map_err(Self::io_err)?;
        self.total_bytes += bytes.len() as u64;
        Ok(())
    }

    fn write_blob(&mut self, bytes: &[u8]) -> Result<(), ModelError> {
        self.write_raw(&(bytes.len() as u64).to_le_bytes())?;
        self.write_raw(bytes)
    }

    fn write_devbuf(&mut self, db: &DevBuf<'d>) -> Result<(), ModelError> {
        let n = db.buf.bytes;
        self.dl_buf.resize(n, 0);
        self.dev.download(&db.buf, &mut self.dl_buf).map_err(cuda_err)?;
        let len_bytes = (n as u64).to_le_bytes();
        self.w.write_all(&len_bytes).map_err(Self::io_err)?;
        self.w.write_all(&self.dl_buf).map_err(Self::io_err)?;
        self.total_bytes += 8 + n as u64;
        Ok(())
    }

    fn write_linear(&mut self, lin: &DevLinear<'d>) -> Result<(), ModelError> {
        match lin {
            DevLinear::Bf16 { w: bw, .. } => self.write_devbuf(bw),
            DevLinear::Fp8Block2d { w: bw, scales, .. } => {
                self.write_devbuf(bw)?;
                self.write_devbuf(scales)
            }
        }
    }

    fn flush(&mut self) -> Result<(), ModelError> {
        self.w.flush().map_err(Self::io_err)
    }
}

struct ShardReader<'d> {
    dev: &'d CudaDevice,
    r: BufReader<File>,
    tmp: Vec<u8>,
}

impl<'d> ShardReader<'d> {
    fn io_err(e: std::io::Error) -> ModelError {
        ModelError::Format(format!("read shard: {e}"))
    }

    fn read_exact(&mut self, dst: &mut [u8]) -> Result<(), ModelError> {
        self.r.read_exact(dst).map_err(Self::io_err)
    }

    fn read_u32(&mut self) -> Result<u32, ModelError> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, ModelError> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_devbuf(&mut self) -> Result<DevBuf<'d>, ModelError> {
        let n = self.read_u64()? as usize;
        self.tmp.resize(n, 0);
        self.r.read_exact(&mut self.tmp).map_err(Self::io_err)?;
        DevBuf::upload(self.dev, &self.tmp)
    }

    fn read_linear(&mut self, cfg: &Ling3Config, rows: usize, cols: usize) -> Result<DevLinear<'d>, ModelError> {
        match cfg.weight_format {
            Ling3WeightFormat::Bf16 => Ok(DevLinear::Bf16 { w: self.read_devbuf()?, rows, cols }),
            Ling3WeightFormat::Fp8Block128 | Ling3WeightFormat::Fp8Block128Nvfp4Experts => {
                let w = self.read_devbuf()?;
                let scales = self.read_devbuf()?;
                Ok(DevLinear::Fp8Block2d {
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
}

fn quant_to_u8(q: Ling3ExpertQuant) -> u8 {
    match q {
        Ling3ExpertQuant::Native => 0,
        Ling3ExpertQuant::Nvfp4 => 1,
        Ling3ExpertQuant::Mxfp4 => 2,
    }
}

fn u8_to_quant(v: u8) -> Result<Ling3ExpertQuant, ModelError> {
    match v {
        0 => Ok(Ling3ExpertQuant::Native),
        1 => Ok(Ling3ExpertQuant::Nvfp4),
        2 => Ok(Ling3ExpertQuant::Mxfp4),
        other => Err(ModelError::Format(format!("unknown Ling-3.3 shard quant tag {other}"))),
    }
}

impl Ling3Ops for Ling3Cuda<'_, '_> {
    fn config(&self) -> &Ling3Config {
        &self.cfg
    }

    fn pos(&self) -> usize {
        self.pos
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn reset(&mut self) {
        self.pos = 0;
        let conv_hist = self.local_head_count.max(1) * self.cfg.head_dim * (self.cfg.short_conv_kernel_size - 1);
        let rec_elems = self.local_head_count.max(1) * self.cfg.head_dim * self.cfg.head_dim;
        let z_conv = vec![0u8; conv_hist * 4];
        let z_rec = vec![0u8; rec_elems * 4];
        for st in &self.kda_states {
            let _ = self.dev.upload(&st.q_conv.buf, &z_conv);
            let _ = self.dev.upload(&st.k_conv.buf, &z_conv);
            let _ = self.dev.upload(&st.v_conv.buf, &z_conv);
            let _ = self.dev.upload(&st.recurrent.buf, &z_rec);
        }
        let z_u32 = [0u8; 4];
        for st in &self.csa_states {
            let _ = self.dev.upload(&st.raw_pos0.buf, &z_u32);
            let _ = self.dev.upload(&st.raw_count.buf, &z_u32);
        }
        let _ = self.dev.synchronize();
    }

    fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        let mut out = self.forward_chunk(&[token], true, false)?;
        Ok(out.pop().unwrap())
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill requires at least one token".into()));
        }
        let mut offset = 0usize;
        let mut last = Vec::new();
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            let is_last = end == tokens.len();
            let mut out = self.forward_chunk(&tokens[offset..end], is_last, false)?;
            if is_last {
                last = out.pop().unwrap();
            }
            offset = end;
        }
        Ok(last)
    }

    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut all = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            all.extend(self.forward_chunk(&tokens[offset..end], false, true)?);
            offset = end;
        }
        Ok(all)
    }

    fn step_greedy(&mut self, token: u32) -> Result<u32, ModelError> {
        self.forward_chunk_body(&[token])?;
        Ok(self.compute_greedy_rows(true, 1)?.pop().unwrap())
    }

    fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill requires at least one token".into()));
        }
        let mut offset = 0usize;
        let mut last = 0u32;
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            let is_last = end == tokens.len();
            self.forward_chunk_body(&tokens[offset..end])?;
            if is_last {
                last = self.compute_greedy_rows(true, end - offset)?.pop().unwrap();
            }
            offset = end;
        }
        Ok(last)
    }

    fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut all = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            self.forward_chunk_body(&tokens[offset..end])?;
            all.extend(self.compute_greedy_rows(false, end - offset)?);
            offset = end;
        }
        Ok(all)
    }

    fn step_near(&mut self, token: u32, delta: f32) -> Result<Option<Vec<(u32, f32)>>, ModelError> {
        self.forward_chunk_body(&[token])?;
        Ok(Some(self.compute_near_rows(true, 1, delta)?.pop().unwrap()))
    }

    fn verify_tokens_near(&mut self, tokens: &[u32], delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        if tokens.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let mut all = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            self.forward_chunk_body(&tokens[offset..end])?;
            all.extend(self.compute_near_rows(false, end - offset, delta)?);
            offset = end;
        }
        Ok(Some(all))
    }

    fn snapshot(&self) -> Result<Ling3Snapshot, ModelError> {
        self.dev.synchronize().map_err(cuda_err)?;
        let conv_hist = self.local_head_count.max(1) * self.cfg.head_dim * (self.cfg.short_conv_kernel_size - 1);
        let rec_elems = self.local_head_count.max(1) * self.cfg.head_dim * self.cfg.head_dim;
        let mut kda = Vec::with_capacity(self.kda_states.len());
        for st in &self.kda_states {
            let mut q_conv = vec![0.0f32; conv_hist];
            let mut k_conv = vec![0.0f32; conv_hist];
            let mut v_conv = vec![0.0f32; conv_hist];
            let mut recurrent = vec![0.0f32; rec_elems];
            self.dev.download(&st.q_conv.buf, f32_as_bytes_mut(&mut q_conv)).map_err(cuda_err)?;
            self.dev.download(&st.k_conv.buf, f32_as_bytes_mut(&mut k_conv)).map_err(cuda_err)?;
            self.dev.download(&st.v_conv.buf, f32_as_bytes_mut(&mut v_conv)).map_err(cuda_err)?;
            self.dev.download(&st.recurrent.buf, f32_as_bytes_mut(&mut recurrent)).map_err(cuda_err)?;
            kda.push(KdaLayerState { q_conv, k_conv, v_conv, recurrent });
        }

        let kv_stride = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;
        let ratio = self.cfg.index_compress_ratio;
        let idim = self.cfg.index_head_dim;
        let half_rope = self.cfg.qk_rope_head_dim / 2;
        let complete = self.pos / ratio;
        let mut csa = Vec::with_capacity(self.csa_states.len());
        for st in &self.csa_states {
            let mut kv_cache = vec![0.0f32; self.pos * kv_stride];
            if !kv_cache.is_empty() {
                self.dev.download(&st.kv_cache.buf, f32_as_bytes_mut(&mut kv_cache)).map_err(cuda_err)?;
            }
            let mut raw_wk = vec![0.0f32; ratio * idim];
            let mut raw_wk_gate = vec![0.0f32; ratio * idim];
            let mut raw_count_u = [0u32; 1];
            let mut raw_pos0_u = [0u32; 1];
            self.dev.download(&st.raw_wk.buf, f32_as_bytes_mut(&mut raw_wk)).map_err(cuda_err)?;
            self.dev.download(&st.raw_wk_gate.buf, f32_as_bytes_mut(&mut raw_wk_gate)).map_err(cuda_err)?;
            self.dev.download(&st.raw_count.buf, u32_as_bytes_mut(&mut raw_count_u)).map_err(cuda_err)?;
            self.dev.download(&st.raw_pos0.buf, u32_as_bytes_mut(&mut raw_pos0_u)).map_err(cuda_err)?;
            let mut pooled_keys = vec![0.0f32; complete * idim];
            if !pooled_keys.is_empty() {
                self.dev.download(&st.pooled_keys.buf, f32_as_bytes_mut(&mut pooled_keys)).map_err(cuda_err)?;
            }
            let raw_count = raw_count_u[0] as usize;
            let mut raw_cos = vec![0.0f32; ratio * half_rope];
            let mut raw_sin = vec![0.0f32; ratio * half_rope];
            for r in 0..raw_count {
                let (c, s) = rope_cos_sin(raw_pos0_u[0] as usize + r, self.cfg.qk_rope_head_dim, self.cfg.rope_theta);
                raw_cos[r * half_rope..(r + 1) * half_rope].copy_from_slice(&c);
                raw_sin[r * half_rope..(r + 1) * half_rope].copy_from_slice(&s);
            }
            csa.push(CsaLayerState { kv_cache, raw_cos, raw_sin, raw_wk, raw_wk_gate, raw_count, pooled_keys });
        }
        Ok(Ling3Snapshot { id: 0, pos: self.pos, kda, csa })
    }

    fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), ModelError> {
        if snap.kda.len() != self.kda_states.len() || snap.csa.len() != self.csa_states.len() {
            return Err(ModelError::Format("Ling3Snapshot layer count mismatch".into()));
        }
        self.pos = snap.pos;
        for (dst, src) in self.kda_states.iter().zip(&snap.kda) {
            self.dev.upload(&dst.q_conv.buf, f32_as_bytes(&src.q_conv)).map_err(cuda_err)?;
            self.dev.upload(&dst.k_conv.buf, f32_as_bytes(&src.k_conv)).map_err(cuda_err)?;
            self.dev.upload(&dst.v_conv.buf, f32_as_bytes(&src.v_conv)).map_err(cuda_err)?;
            self.dev.upload(&dst.recurrent.buf, f32_as_bytes(&src.recurrent)).map_err(cuda_err)?;
        }
        for (dst, src) in self.csa_states.iter().zip(&snap.csa) {
            if !src.kv_cache.is_empty() {
                self.dev.upload(&dst.kv_cache.buf, f32_as_bytes(&src.kv_cache)).map_err(cuda_err)?;
            }
            self.dev.upload(&dst.raw_wk.buf, f32_as_bytes(&src.raw_wk)).map_err(cuda_err)?;
            self.dev.upload(&dst.raw_wk_gate.buf, f32_as_bytes(&src.raw_wk_gate)).map_err(cuda_err)?;
            let raw_count_u = [src.raw_count as u32];
            let raw_pos0_u = [snap.pos.saturating_sub(src.raw_count) as u32];
            self.dev.upload(&dst.raw_count.buf, u32_as_bytes(&raw_count_u)).map_err(cuda_err)?;
            self.dev.upload(&dst.raw_pos0.buf, u32_as_bytes(&raw_pos0_u)).map_err(cuda_err)?;
            if !src.pooled_keys.is_empty() {
                self.dev.upload(&dst.pooled_keys.buf, f32_as_bytes(&src.pooled_keys)).map_err(cuda_err)?;
            }
        }
        self.dev.synchronize().map_err(cuda_err)?;
        Ok(())
    }
}

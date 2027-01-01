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

use crate::device::{CudaDevice, CudaGraphExec, MappedBuffer};
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, e4m3_to_f32, f32_to_bf16, f32_to_e4m3, Backend, Buffer};
use dluth_kernels::ling3::rope_cos_sin;
use dluth_model::comm::{Comm, SingleRankComm};
use dluth_model::ling3::config::{load_config, validate_weights, Ling3Config, Ling3LayerKind, Ling3WeightFormat};
use dluth_model::ling3::dspark::{load_dspark_config, validate_dspark_weights, Ling3DsparkConfig, Ling3DsparkSnapshot};
use dluth_model::ling3::model::{CsaLayerState, KdaLayerState, Ling3ExpertQuant, Ling3Ops, Ling3Snapshot};
use dluth_model::ling3::vision::Ling3RopePos;
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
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

    fn host_ptr(&self) -> *const u8 {
        self.buf.as_ref().expect("live DevMapped").host_ptr()
    }

    fn byte_len(&self) -> usize {
        self.buf.as_ref().expect("live DevMapped").bytes()
    }

    fn as_f32_mut(&mut self, len: usize) -> &mut [f32] {
        self.buf.as_mut().expect("live DevMapped").as_f32_mut(len)
    }

    fn as_u32_mut(&mut self, len: usize) -> &mut [u32] {
        let f = self.as_f32_mut(len);
        // SAFETY: `f32` and `u32` have identical size (4) and alignment (4); `f` is uniquely borrowed.
        unsafe { std::slice::from_raw_parts_mut(f.as_mut_ptr() as *mut u32, len) }
    }

    fn as_u16_mut(&mut self, len: usize) -> &mut [u16] {
        let words = len.div_ceil(2);
        let f = self.as_f32_mut(words);
        // SAFETY: `f32` (4-byte aligned) is strictly more aligned than `u16` (2-byte aligned) and covers >= `len` u16s.
        unsafe { std::slice::from_raw_parts_mut(f.as_mut_ptr() as *mut u16, len) }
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

/// Global expert IDs assigned to `rank`: contiguous `[start..start+count)` for v1 shards, or
/// group-balanced interleaved (`e % world_size == rank`) so every `n_group=8` routing group is
/// split evenly across all ranks.
fn expert_ids_for_rank(total_experts: usize, rank: usize, world_size: usize, interleaved: bool) -> Vec<usize> {
    if interleaved && world_size > 1 {
        (rank..total_experts).step_by(world_size).collect()
    } else {
        let (s, c) = balanced_partition(total_experts, rank, world_size);
        (s..s + c).collect()
    }
}

/// Encodes `local_exp_start` for `l3_expert_to_local` in `ling3.cu`:
/// bit 31 == 0 -> contiguous `local_exp_start`; bit 31 == 1 -> interleaved `(rank, world_size)`.
fn encode_local_exp_start(local_exp_start: usize, rank: usize, world_size: usize, interleaved: bool) -> u32 {
    if interleaved && world_size > 1 {
        0x8000_0000u32 | (((rank as u32) & 0x7fff) << 16) | ((world_size as u32) & 0xffff)
    } else {
        local_exp_start as u32
    }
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

/// Precision of the 9-layer CSA KV cache and pooled indexer keys on the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ling3KvQuant {
    /// Exact FP32 (`21.38 KiB/tok` across 9 CSA layers). Default for unit tests.
    Fp32,
    /// Lossless BF16 (`10.69 KiB/tok` across 9 CSA layers; 512K fits in `5.34 GiB`).
    Bf16,
    /// E4M3 FP8 latent + BF16 RoPE + E4M3 pooled indexer keys (`6.08 KiB/tok`; 1M fits in `6.08 GiB`).
    Fp8,
}

impl Ling3KvQuant {
    pub fn mode_u32(self) -> u32 {
        match self {
            Ling3KvQuant::Fp32 => 0,
            Ling3KvQuant::Bf16 => 1,
            Ling3KvQuant::Fp8 => 2,
        }
    }

    /// Packed byte stride of one CSA KV row (`kv_lora_rank` latent + `qk_rope_head_dim` RoPE).
    pub fn kv_row_bytes(self, kv_lora_rank: usize, qk_rope_head_dim: usize) -> usize {
        match self {
            Ling3KvQuant::Fp32 => (kv_lora_rank + qk_rope_head_dim) * 4,
            Ling3KvQuant::Bf16 => (kv_lora_rank + qk_rope_head_dim) * 2,
            Ling3KvQuant::Fp8 => (kv_lora_rank + qk_rope_head_dim * 2 + 4).div_ceil(16) * 16,
        }
    }

    /// Packed byte stride of one CSA pooled indexer key row (`index_head_dim`).
    pub fn pk_row_bytes(self, index_head_dim: usize) -> usize {
        match self {
            Ling3KvQuant::Fp32 => index_head_dim * 4,
            Ling3KvQuant::Bf16 => index_head_dim * 2,
            Ling3KvQuant::Fp8 => (index_head_dim + 4).div_ceil(16) * 16,
        }
    }
}

/// Estimates per-rank worst-case device bytes for `Ling3Cuda` at `(world_size, max_seq, expert_quant)`
/// with FP32 CSA KV cache.
pub fn estimate_device_bytes(
    cfg: &Ling3Config,
    max_seq: usize,
    world_size: usize,
    expert_quant: Ling3ExpertQuant,
) -> usize {
    estimate_device_bytes_with_kv(cfg, max_seq, world_size, expert_quant, Ling3KvQuant::Fp32)
}

/// Estimates per-rank worst-case device bytes for `Ling3Cuda` at `(world_size, max_seq, expert_quant, kv_quant)`.
pub fn estimate_device_bytes_with_kv(
    cfg: &Ling3Config,
    max_seq: usize,
    world_size: usize,
    expert_quant: Ling3ExpertQuant,
    kv_quant: Ling3KvQuant,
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
    let embed_head = 2 * local_vocab * h * 2;
    let kda_state = n_kda * local_nh * cfg.head_dim * cfg.head_dim * 4;
    let csa_kv = n_csa
        * (max_seq * kv_quant.kv_row_bytes(cfg.kv_lora_rank, cfg.qk_rope_head_dim)
            + (max_seq / cfg.index_compress_ratio + 1) * kv_quant.pk_row_bytes(cfg.index_head_dim));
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
    raw_rope0: DevBuf<'d>,
    raw_count: DevBuf<'d>,
    pooled_keys: DevBuf<'d>,
}

struct Ling3Kernels<'m> {
    embed_lookup: Kernel<'m>,
    scatter_visual_embeds: Kernel<'m>,
    rmsnorm: Kernel<'m>,
    add_residual: Kernel<'m>,
    bf16_matvec: Kernel<'m>,
    bf16_gate_up_swiglu: Kernel<'m>,
    fp8_b2d_matvec: Kernel<'m>,
    fp8_b2d_gate_up_swiglu: Kernel<'m>,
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
    quant_bf16_nvfp4_factor: Kernel<'m>,
    quant_bf16_to_nvfp4: Kernel<'m>,
    act_quant_fp8_g128: Kernel<'m>,
    fp8_b128_tc_gemm: Kernel<'m>,
    argmax_f32: Kernel<'m>,
    filter_near_logits: Kernel<'m>,
    bf16_gemm_tile8: Kernel<'m>,
    swiglu_clamp_inplace: Kernel<'m>,
    add_residual_rmsnorm: Kernel<'m>,
    kda_conv1d_silu_qkv: Kernel<'m>,
    dspark_copy_target_hidden: Kernel<'m>,
    dspark_kv_norm_rope_swa: Kernel<'m>,
    dspark_mla_attn_gate: Kernel<'m>,
    dspark_markov_bias_add: Kernel<'m>,
    copy_f32: Kernel<'m>,
    copy_u32: Kernel<'m>,
    f32_to_bf16_buf: Kernel<'m>,
    add_residual_bf16: Kernel<'m>,
    add_residual_bf16_rmsnorm: Kernel<'m>,
    fp8_b2d_gemm_tile8: Kernel<'m>,
    fp8_b2d_qkvfg_tile8: Kernel<'m>,
    moe_build_tiles: Kernel<'m>,
    moe_nvfp4_grouped_gate_up_swiglu: Kernel<'m>,
    moe_nvfp4_grouped_down_slots: Kernel<'m>,
    moe_reduce_slots_accum: Kernel<'m>,
    zero_f32: Kernel<'m>,
    csa_mla_attn_gate_d512: Kernel<'m>,
    dspark_mla_attn_gate_d512: Kernel<'m>,
    fp8_b128_tc_gemm_64x64: Kernel<'m>,
    fp8_b128_tc_gemm_128x64: Kernel<'m>,
    fp8_b128_tc_gemm_128x64_bf16: Kernel<'m>,
    bf16_tc_gemm_64x64: Kernel<'m>,
    fp8_b2d_gate_up_swiglu_tile8: Kernel<'m>,
    kda_recurrent_d128: Kernel<'m>,
    kda_prep_d128: Kernel<'m>,
    kda_recurrent_d128_split4: Kernel<'m>,
    kda_post_d128: Kernel<'m>,
    nvfp4_quantize_acts_3p: Kernel<'m>,
    moe_build_jobs64: Kernel<'m>,
    moe_nvfp4_tc_gate_up_swiglu: Kernel<'m>,
    moe_nvfp4_tc_down_accum: Kernel<'m>,
    moe_nvfp4_tc_gate_up_swiglu_k256: Kernel<'m>,
    moe_nvfp4_tc_down_accum_k256: Kernel<'m>,
    csa_q_absorb_rope_tc_d512: Kernel<'m>,
    csa_mla_ctx_tc_d512: Kernel<'m>,
    csa_wvc_absorb_tc_d512: Kernel<'m>,
    bf16_to_f32_buf: Kernel<'m>,
    csa_indexer_score_blocks_tc: Kernel<'m>,
    csa_mla_attn_gate_d512_splitk_s1: Kernel<'m>,
    dspark_mla_attn_gate_d512_splitk_s1: Kernel<'m>,
    mla_splitk_reduce_wvc_d512: Kernel<'m>,
    kda_conv1d_prep_d128: Kernel<'m>,
    kda_conv1d_save_state: Kernel<'m>,
    add_residual_bf16_rmsnorm_quant_e4m3: Kernel<'m>,
    csa_indexer_score_blocks_tc_batch: Kernel<'m>,
    kda_recurrent_d128_replay: Kernel<'m>,
    dspark_fill_mask_rows: Kernel<'m>,
}

impl<'m> Ling3Kernels<'m> {
    fn load(m: &'m Module<'_>) -> Result<Self, ModelError> {
        let k = |name: &str| m.kernel(name).map_err(cuda_err);
        let fp8_b128_tc_gemm_128x64 = k("l3_fp8_b128_tc_gemm_128x64")?;
        fp8_b128_tc_gemm_128x64.set_max_dynamic_shared_bytes(L3_FP8_TC_128X64_SMEM).map_err(cuda_err)?;
        fp8_b128_tc_gemm_128x64.set_preferred_smem_carveout_max().map_err(cuda_err)?;
        let fp8_b128_tc_gemm_128x64_bf16 = k("l3_fp8_b128_tc_gemm_128x64_bf16")?;
        fp8_b128_tc_gemm_128x64_bf16.set_max_dynamic_shared_bytes(L3_FP8_TC_128X64_SMEM).map_err(cuda_err)?;
        fp8_b128_tc_gemm_128x64_bf16.set_preferred_smem_carveout_max().map_err(cuda_err)?;
        let csa_mla_ctx_tc_d512 = k("l3_csa_mla_ctx_tc_d512")?;
        csa_mla_ctx_tc_d512.set_max_dynamic_shared_bytes(L3_CSA_MLA_TC_SMEM).map_err(cuda_err)?;
        csa_mla_ctx_tc_d512.set_preferred_smem_carveout_max().map_err(cuda_err)?;
        Ok(Self {
            embed_lookup: k("l3_embed_lookup_batch")?,
            scatter_visual_embeds: k("l3_scatter_visual_embeds_batch")?,
            rmsnorm: k("l3_rmsnorm_batch")?,
            add_residual: k("l3_add_residual")?,
            bf16_matvec: k("l3_bf16_matvec_batch")?,
            bf16_gate_up_swiglu: k("l3_bf16_gate_up_swiglu_batch")?,
            fp8_b2d_matvec: k("l3_fp8_b2d_matvec_batch")?,
            fp8_b2d_gate_up_swiglu: k("l3_fp8_b2d_gate_up_swiglu_batch")?,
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
            quant_bf16_nvfp4_factor: k("l3_quant_bf16_nvfp4_factor")?,
            quant_bf16_to_nvfp4: k("l3_quant_bf16_to_nvfp4")?,
            act_quant_fp8_g128: k("l3_act_quant_fp8_g128")?,
            fp8_b128_tc_gemm: k("l3_fp8_b128_tc_gemm")?,
            argmax_f32: k("l3_argmax_f32_batch")?,
            filter_near_logits: k("l3_filter_near_logits_batch")?,
            bf16_gemm_tile8: k("l3_bf16_gemm_tile8")?,
            swiglu_clamp_inplace: k("l3_swiglu_clamp_inplace")?,
            add_residual_rmsnorm: k("l3_add_residual_rmsnorm_batch")?,
            kda_conv1d_silu_qkv: k("l3_kda_conv1d_silu_qkv_batch")?,
            dspark_copy_target_hidden: k("l3_dspark_copy_target_hidden")?,
            dspark_kv_norm_rope_swa: k("l3_dspark_kv_norm_rope_swa_batch")?,
            dspark_mla_attn_gate: k("l3_dspark_mla_attn_gate_batch")?,
            dspark_markov_bias_add: k("l3_dspark_markov_bias_add")?,
            copy_f32: k("l3_copy_f32")?,
            copy_u32: k("l3_copy_u32")?,
            f32_to_bf16_buf: k("l3_f32_to_bf16_buf")?,
            add_residual_bf16: k("l3_add_residual_bf16")?,
            add_residual_bf16_rmsnorm: k("l3_add_residual_bf16_rmsnorm_batch")?,
            fp8_b2d_gemm_tile8: k("l3_fp8_b2d_gemm_tile8")?,
            fp8_b2d_qkvfg_tile8: k("l3_fp8_b2d_qkvfg_tile8")?,
            moe_build_tiles: k("l3_moe_build_tiles")?,
            moe_nvfp4_grouped_gate_up_swiglu: k("l3_moe_nvfp4_grouped_gate_up_swiglu")?,
            moe_nvfp4_grouped_down_slots: k("l3_moe_nvfp4_grouped_down_slots")?,
            moe_reduce_slots_accum: k("l3_moe_reduce_slots_accum")?,
            zero_f32: k("l3_zero_f32")?,
            csa_mla_attn_gate_d512: k("l3_csa_mla_attn_gate_d512")?,
            dspark_mla_attn_gate_d512: k("l3_dspark_mla_attn_gate_d512")?,
            fp8_b128_tc_gemm_64x64: k("l3_fp8_b128_tc_gemm_64x64")?,
            fp8_b128_tc_gemm_128x64,
            fp8_b128_tc_gemm_128x64_bf16,
            bf16_tc_gemm_64x64: k("l3_bf16_tc_gemm_64x64")?,
            fp8_b2d_gate_up_swiglu_tile8: k("l3_fp8_b2d_gate_up_swiglu_tile8")?,
            kda_recurrent_d128: k("l3_kda_recurrent_d128_batch")?,
            kda_prep_d128: k("l3_kda_prep_d128")?,
            kda_recurrent_d128_split4: k("l3_kda_recurrent_d128_split4")?,
            kda_post_d128: k("l3_kda_post_d128")?,
            nvfp4_quantize_acts_3p: k("l3_nvfp4_quantize_acts_3p")?,
            moe_build_jobs64: k("l3_moe_build_jobs64")?,
            moe_nvfp4_tc_gate_up_swiglu: k("l3_moe_nvfp4_tc_gate_up_swiglu")?,
            moe_nvfp4_tc_down_accum: k("l3_moe_nvfp4_tc_down_accum")?,
            moe_nvfp4_tc_gate_up_swiglu_k256: k("l3_moe_nvfp4_tc_gate_up_swiglu_k256")?,
            moe_nvfp4_tc_down_accum_k256: k("l3_moe_nvfp4_tc_down_accum_k256")?,
            csa_q_absorb_rope_tc_d512: k("l3_csa_q_absorb_rope_tc_d512")?,
            csa_mla_ctx_tc_d512,
            csa_wvc_absorb_tc_d512: k("l3_csa_wvc_absorb_tc_d512")?,
            bf16_to_f32_buf: k("l3_bf16_to_f32_buf")?,
            csa_indexer_score_blocks_tc: k("l3_csa_indexer_score_blocks_tc")?,
            csa_mla_attn_gate_d512_splitk_s1: k("l3_csa_mla_attn_gate_d512_splitk_s1")?,
            dspark_mla_attn_gate_d512_splitk_s1: k("l3_dspark_mla_attn_gate_d512_splitk_s1")?,
            mla_splitk_reduce_wvc_d512: k("l3_mla_splitk_reduce_wvc_d512")?,
            kda_conv1d_prep_d128: k("l3_kda_conv1d_prep_d128")?,
            kda_conv1d_save_state: k("l3_kda_conv1d_save_state")?,
            add_residual_bf16_rmsnorm_quant_e4m3: k("l3_add_residual_bf16_rmsnorm_quant_e4m3_batch")?,
            csa_indexer_score_blocks_tc_batch: k("l3_csa_indexer_score_blocks_tc_batch")?,
            kda_recurrent_d128_replay: k("l3_kda_recurrent_d128_replay")?,
            dspark_fill_mask_rows: k("l3_dspark_fill_mask_rows")?,
        })
    }
}

/// Non-owning 256-byte-aligned sub-slice inside [`Scratch::work_arena`].
#[derive(Clone, Copy)]
struct DevSlice {
    ptr: u64,
}

impl DevSlice {
    fn ptr(&self) -> u64 {
        self.ptr
    }
}

trait DevPtr {
    fn dev_ptr(&self) -> u64;
}

impl DevPtr for DevBuf<'_> {
    fn dev_ptr(&self) -> u64 {
        self.ptr()
    }
}

impl DevPtr for DevMapped<'_> {
    fn dev_ptr(&self) -> u64 {
        self.ptr()
    }
}

impl DevPtr for DevSlice {
    fn dev_ptr(&self) -> u64 {
        self.ptr()
    }
}

struct ArenaBump {
    base: u64,
    off: usize,
}

impl ArenaBump {
    fn new(base: u64) -> Self {
        Self { base, off: 0 }
    }

    fn alloc(&mut self, bytes: usize) -> DevSlice {
        let align = 256usize;
        let aligned = (self.off + align - 1) & !(align - 1);
        let ptr = self.base + aligned as u64;
        self.off = aligned + bytes.max(16);
        DevSlice { ptr }
    }

    fn total_bytes(sizes: &[usize]) -> usize {
        let mut b = Self::new(0);
        for &s in sizes {
            b.alloc(s);
        }
        b.off.max(256)
    }
}

/// Reusable GPU workspace sized for up to `max_batch` tokens per prefill chunk.
/// Mutually exclusive KDA, CSA, and MLP/MoE scratch regions alias inside `work_arena`.
struct Scratch<'d> {
    max_batch: usize,
    max_blocks: usize,
    max_selected: usize,
    tok_ids: DevBuf<'d>,
    rope_pos_3d: DevBuf<'d>,
    vis_idx: DevBuf<'d>,
    hidden: DevBuf<'d>,
    normed: DevBuf<'d>,
    /// L2-cached GPU device output buffers (keeping MoE `atomicAdd` and GEMM epilogues off mapped host memory).
    attn_out: DevBuf<'d>,
    mlp_out: DevBuf<'d>,
    /// Pinned host-mapped buffers registered as Direct MRs for zero-copy RDMA collectives.
    ar_bf16: DevMapped<'d>,
    ar_f32: DevMapped<'d>,
    fp8_act_q: DevBuf<'d>,
    fp8_act_s: DevBuf<'d>,
    /// Shared backing allocation for disjoint KDA, CSA, and MLP/MoE scratch regions.
    _work_arena: DevBuf<'d>,
    arena_bytes: usize,
    csa_pre_bytes: usize,
    // KDA buffers (aliased inside `_work_arena`)
    kda_q: DevSlice,
    kda_k: DevSlice,
    kda_v: DevSlice,
    kda_f: DevSlice,
    kda_g: DevSlice,
    kda_b: DevSlice,
    kda_qc: DevSlice,
    kda_kc: DevSlice,
    kda_vc: DevSlice,
    kda_y: DevSlice,
    // CSA buffers (aliased inside `_work_arena`)
    csa_qa: DevSlice,
    csa_qlora: DevSlice,
    csa_qb: DevSlice,
    /// BF16 gated MLA context `[batch, local_nh, kvlora]` aliased onto the dead `csa_qa..csa_iq`
    /// prefix inside `_work_arena` (0 extra VRAM bytes on 560B).
    csa_ctx_bf16: DevSlice,
    csa_q_abs_rot: DevSlice,
    csa_kva: DevSlice,
    csa_g_head: DevSlice,
    csa_y: DevSlice,
    csa_wk: DevSlice,
    csa_wk_gate: DevSlice,
    csa_iq: DevSlice,
    csa_iw: DevSlice,
    csa_blk_scores: DevSlice,
    csa_sel_toks: DevSlice,
    csa_sel_counts: DevSlice,
    // MLP / MoE buffers (aliased inside `_work_arena`)
    mlp_act: DevSlice,
    mlp_up: DevSlice,
    router_logits: DevSlice,
    expert_ids: DevSlice,
    expert_weights: DevSlice,
    moe_act: DevSlice,
    moe_down_slots: DevSlice,
    moe_tile_meta: DevSlice,
    moe_tile_toks: DevSlice,
    moe_tile_slots: DevSlice,
    moe_num_tiles: DevSlice,
    // Blackwell NVFP4 Tensor Core MoE (`m16n8k64`) scratch (aliased inside `_work_arena`)
    nvfp4_x_codes: DevSlice,
    nvfp4_x_scales: DevSlice,
    nvfp4_x_gscales: DevSlice,
    nvfp4_act_codes: DevSlice,
    nvfp4_act_scales: DevSlice,
    nvfp4_act_gscales: DevSlice,
    moe_jobs64: DevSlice,
    moe_lslot_tok: DevSlice,
    moe_lslot_wt: DevSlice,
    moe_num_jobs: DevSlice,
    moe_local_hits: DevSlice,
    logits_local: DevBuf<'d>,
    lm_max_vals: DevMapped<'d>,
    lm_max_ids: DevMapped<'d>,
    lm_thresholds: DevMapped<'d>,
    lm_near_ids: DevMapped<'d>,
    lm_near_vals: DevMapped<'d>,
    lm_near_counts: DevMapped<'d>,
}

const PREFILL_CHUNK: usize = 4096;
const CSA_SCORE_TILE: usize = 64;
const L3_FP8_TC_128X64_SMEM: u32 = 49_664;
const L3_CSA_MLA_TC_SMEM: u32 = 81_664;
const L3_NVFP4_JOB_WORDS: usize = 2 + 2 * 64;
const L3_NEAR_CAP: usize = 512;
const L3_GRAPH_MAX_BATCH: usize = 16;
const L3_VERIFY_CAP: usize = L3_GRAPH_MAX_BATCH;
const L3_AR_F32_CAP: usize = 32;

impl<'d> Scratch<'d> {
    #[allow(clippy::too_many_arguments)]
    fn alloc(
        dev: &'d CudaDevice,
        cfg: &Ling3Config,
        layers: &[DevLayer<'d>],
        max_seq: usize,
        local_head_count: usize,
        local_exp_count: usize,
        local_vocab_count: usize,
    ) -> Result<Self, ModelError> {
        let h = cfg.hidden_size;
        let hd = cfg.head_dim;
        let kda_count = local_head_count * hd;
        let csa_qb_count = local_head_count * cfg.qk_head_dim();
        let csa_v_count = local_head_count * cfg.v_head_dim;
        let kv_a_out = cfg.kv_lora_rank + cfg.qk_rope_head_dim;
        let max_blocks = (max_seq / cfg.index_compress_ratio) + 1;
        let max_selected = (cfg.index_block_budget() + 1) * cfg.index_compress_ratio;
        let mb = PREFILL_CHUNK.min(max_seq);
        let max_inter = cfg.intermediate_size.max(cfg.moe_shared_expert_intermediate_size);
        let max_local_inter = layers
            .iter()
            .map(|l| match &l.mlp {
                DevMlp::Dense(s) => s.local_inter,
                DevMlp::Moe { shared, .. } => shared.local_inter,
            })
            .max()
            .unwrap_or(16)
            .max(16);
        let max_tc_cols = h.max(kda_count).max(csa_v_count).max(max_inter).max(cfg.q_lora_rank);
        let tk = cfg.num_experts_per_tok;
        let ei = cfg.moe_intermediate_size;
        let tc_moe_ok = ei.is_multiple_of(64) && h.is_multiple_of(64) && h <= 4096 && ei <= 4096;
        // `run_mlp_segment` uses `moe_nvfp4_grouped_down_slots` for `2 <= batch < 32` when TC MoE
        // is enabled, so `moe_down_slots` must cover up to 31 tokens (rounded to 32).
        let grouped_down_cap = if tc_moe_ok { 32usize.min(mb) } else { mb };
        let max_slots = (mb * tk).max(64);
        let max_jobs64 = max_slots.min(local_exp_count.max(1) + max_slots / 64).max(1);
        let score_tile = CSA_SCORE_TILE.min(mb);

        let kda_sizes = [
            mb * kda_count.max(1) * 4,
            mb * kda_count.max(1) * 4,
            mb * kda_count.max(1) * 4,
            mb * kda_count.max(1) * 4,
            mb * kda_count.max(1) * 4,
            mb * local_head_count.max(1) * 4,
            mb * kda_count.max(1) * 4,
            mb * kda_count.max(1) * 4,
            mb * kda_count.max(1) * 4,
            mb * kda_count.max(1) * 4,
        ];
        // `csa_qa`, `csa_qlora`, `csa_qb`, and `csa_iq` are completely dead before MLA runs, so
        // `csa_ctx_bf16` safely aliases their prefix at offset 0 of the CSA arena.
        let csa_pre_sizes = [
            mb * cfg.q_lora_rank * 4,
            mb * cfg.q_lora_rank * 4,
            mb * csa_qb_count.max(1) * 4,
            mb * cfg.index_n_heads * cfg.index_head_dim * 4,
        ];
        let csa_ctx_bytes = mb * local_head_count.max(1) * cfg.kv_lora_rank * 2;
        let csa_pre_bytes = ArenaBump::total_bytes(&csa_pre_sizes).max(csa_ctx_bytes);
        let csa_live_sizes = [
            mb * local_head_count.max(1) * kv_a_out * 4,
            mb * kv_a_out * 4,
            mb * local_head_count.max(1) * 4,
            mb * csa_v_count.max(1) * 4,
            mb * cfg.index_head_dim * 4,
            mb * cfg.index_head_dim * 4,
            mb * cfg.index_n_heads * 4,
            score_tile * max_blocks * 4,
            mb * max_selected * 4,
            mb * 4,
        ];
        let csa_total_bytes = {
            let mut b = ArenaBump::new(0);
            b.alloc(csa_pre_bytes);
            for &s in &csa_live_sizes {
                b.alloc(s);
            }
            b.off.max(256)
        };
        let mlp_sizes = [
            mb * max_local_inter * 4,
            mb * max_local_inter * 4,
            mb * cfg.num_experts * 4,
            mb * tk * 4,
            mb * tk * 4,
            mb * tk * ei * 4,
            grouped_down_cap.max(1) * tk * h * 4,
            max_slots * 2 * 4,
            max_slots * 8 * 4,
            max_slots * 8 * 4,
            4,
            if tc_moe_ok { 3 * mb * (h / 2) } else { 64 },
            if tc_moe_ok { 3 * mb * (h / 16) } else { 64 },
            if tc_moe_ok { mb * 2 * 4 } else { 64 },
            if tc_moe_ok { 3 * mb * tk * (ei / 2) } else { 64 },
            if tc_moe_ok { 3 * mb * tk * (ei / 16) } else { 64 },
            if tc_moe_ok { mb * tk * 2 * 4 } else { 64 },
            if tc_moe_ok { max_jobs64 * L3_NVFP4_JOB_WORDS * 4 } else { 64 },
            if tc_moe_ok { max_slots * 4 } else { 64 },
            if tc_moe_ok { max_slots * 4 } else { 64 },
            4,
            4,
        ];
        let arena_bytes =
            ArenaBump::total_bytes(&kda_sizes).max(csa_total_bytes).max(ArenaBump::total_bytes(&mlp_sizes));
        let work_arena = DevBuf::alloc(dev, arena_bytes)?;
        let base = work_arena.ptr();

        let mut ka = ArenaBump::new(base);
        let kda_q = ka.alloc(kda_sizes[0]);
        let kda_k = ka.alloc(kda_sizes[1]);
        let kda_v = ka.alloc(kda_sizes[2]);
        let kda_f = ka.alloc(kda_sizes[3]);
        let kda_g = ka.alloc(kda_sizes[4]);
        let kda_b = ka.alloc(kda_sizes[5]);
        let kda_qc = ka.alloc(kda_sizes[6]);
        let kda_kc = ka.alloc(kda_sizes[7]);
        let kda_vc = ka.alloc(kda_sizes[8]);
        let kda_y = ka.alloc(kda_sizes[9]);

        let mut ca_pre = ArenaBump::new(base);
        let csa_qa = ca_pre.alloc(csa_pre_sizes[0]);
        let csa_qlora = ca_pre.alloc(csa_pre_sizes[1]);
        let csa_qb = ca_pre.alloc(csa_pre_sizes[2]);
        let csa_iq = ca_pre.alloc(csa_pre_sizes[3]);
        let csa_ctx_bf16 = DevSlice { ptr: base };

        let mut ca = ArenaBump::new(base);
        let _ = ca.alloc(csa_pre_bytes);
        let csa_q_abs_rot = ca.alloc(csa_live_sizes[0]);
        let csa_kva = ca.alloc(csa_live_sizes[1]);
        let csa_g_head = ca.alloc(csa_live_sizes[2]);
        let csa_y = ca.alloc(csa_live_sizes[3]);
        let csa_wk = ca.alloc(csa_live_sizes[4]);
        let csa_wk_gate = ca.alloc(csa_live_sizes[5]);
        let csa_iw = ca.alloc(csa_live_sizes[6]);
        let csa_blk_scores = ca.alloc(csa_live_sizes[7]);
        let csa_sel_toks = ca.alloc(csa_live_sizes[8]);
        let csa_sel_counts = ca.alloc(csa_live_sizes[9]);

        let mut ma = ArenaBump::new(base);
        let mlp_act = ma.alloc(mlp_sizes[0]);
        let mlp_up = ma.alloc(mlp_sizes[1]);
        let router_logits = ma.alloc(mlp_sizes[2]);
        let expert_ids = ma.alloc(mlp_sizes[3]);
        let expert_weights = ma.alloc(mlp_sizes[4]);
        let moe_act = ma.alloc(mlp_sizes[5]);
        let moe_down_slots = ma.alloc(mlp_sizes[6]);
        let moe_tile_meta = ma.alloc(mlp_sizes[7]);
        let moe_tile_toks = ma.alloc(mlp_sizes[8]);
        let moe_tile_slots = ma.alloc(mlp_sizes[9]);
        let moe_num_tiles = ma.alloc(mlp_sizes[10]);
        let nvfp4_x_codes = ma.alloc(mlp_sizes[11]);
        let nvfp4_x_scales = ma.alloc(mlp_sizes[12]);
        let nvfp4_x_gscales = ma.alloc(mlp_sizes[13]);
        let nvfp4_act_codes = ma.alloc(mlp_sizes[14]);
        let nvfp4_act_scales = ma.alloc(mlp_sizes[15]);
        let nvfp4_act_gscales = ma.alloc(mlp_sizes[16]);
        let moe_jobs64 = ma.alloc(mlp_sizes[17]);
        let moe_lslot_tok = ma.alloc(mlp_sizes[18]);
        let moe_lslot_wt = ma.alloc(mlp_sizes[19]);
        let moe_num_jobs = ma.alloc(mlp_sizes[20]);
        let moe_local_hits = ma.alloc(mlp_sizes[21]);

        Ok(Self {
            max_batch: mb,
            max_blocks,
            max_selected,
            tok_ids: DevBuf::alloc(dev, mb * 4)?,
            rope_pos_3d: DevBuf::alloc(dev, mb * 3 * 4)?,
            vis_idx: DevBuf::alloc(dev, mb * 4)?,
            hidden: DevBuf::alloc(dev, mb * h * 4)?,
            normed: DevBuf::alloc(dev, mb * h * 4)?,
            attn_out: DevBuf::alloc(dev, mb * h * 4)?,
            mlp_out: DevBuf::alloc(dev, mb * h * 4)?,
            ar_bf16: DevMapped::alloc(dev, mb * h * 2)?,
            ar_f32: DevMapped::alloc(dev, L3_AR_F32_CAP.min(mb) * h * 4)?,
            fp8_act_q: DevBuf::alloc(dev, mb * max_tc_cols)?,
            fp8_act_s: DevBuf::alloc(dev, mb * max_tc_cols.div_ceil(128) * 4)?,
            _work_arena: work_arena,
            arena_bytes,
            csa_pre_bytes,
            kda_q,
            kda_k,
            kda_v,
            kda_f,
            kda_g,
            kda_b,
            kda_qc,
            kda_kc,
            kda_vc,
            kda_y,
            csa_qa,
            csa_qlora,
            csa_qb,
            csa_ctx_bf16,
            csa_q_abs_rot,
            csa_kva,
            csa_g_head,
            csa_y,
            csa_wk,
            csa_wk_gate,
            csa_iq,
            csa_iw,
            csa_blk_scores,
            csa_sel_toks,
            csa_sel_counts,
            mlp_act,
            mlp_up,
            router_logits,
            expert_ids,
            expert_weights,
            moe_act,
            moe_down_slots,
            moe_tile_meta,
            moe_tile_toks,
            moe_tile_slots,
            moe_num_tiles,
            nvfp4_x_codes,
            nvfp4_x_scales,
            nvfp4_x_gscales,
            nvfp4_act_codes,
            nvfp4_act_scales,
            nvfp4_act_gscales,
            moe_jobs64,
            moe_lslot_tok,
            moe_lslot_wt,
            moe_num_jobs,
            moe_local_hits,
            logits_local: DevBuf::alloc(dev, L3_GRAPH_MAX_BATCH.max(1) * local_vocab_count.max(1) * 4)?,
            lm_max_vals: DevMapped::alloc(dev, L3_GRAPH_MAX_BATCH.max(1) * 4)?,
            lm_max_ids: DevMapped::alloc(dev, L3_GRAPH_MAX_BATCH.max(1) * 4)?,
            lm_thresholds: DevMapped::alloc(dev, L3_GRAPH_MAX_BATCH.max(1) * 4)?,
            lm_near_ids: DevMapped::alloc(dev, L3_GRAPH_MAX_BATCH.max(1) * L3_NEAR_CAP * 4)?,
            lm_near_vals: DevMapped::alloc(dev, L3_GRAPH_MAX_BATCH.max(1) * L3_NEAR_CAP * 4)?,
            lm_near_counts: DevMapped::alloc(dev, L3_GRAPH_MAX_BATCH.max(1) * 4)?,
        })
    }
}

/// GPU-side pre-verify checkpoints + tiny verify inputs (`batch = 2..=16`) so `commit_verified(keep)`
/// needs zero work when all drafts accept and replays only `keep` lightweight KDA/CSA steps on partial
/// rollback, eliminating 545 MB/sweep of per-token KDA `state_snaps` writes and ~440 MiB VRAM/node.
struct VerifyCheckpoints<'d> {
    /// Per KDA layer: 1-slot pre-verify `[local_nh * hd * hd]` F32 recurrent state.
    kda_pre_rec: Vec<DevBuf<'d>>,
    /// Per KDA layer: 1-slot pre-verify `[3, local_nh * hd * (ksz - 1)]` F32 conv state (Q, K, V).
    kda_pre_conv: Vec<DevBuf<'d>>,
    /// Per KDA layer: saved verify inputs (`[L3_VERIFY_CAP, local_nh * hd]` / `[L3_VERIFY_CAP, local_nh]`).
    kda_verify_q: Vec<DevBuf<'d>>,
    kda_verify_k: Vec<DevBuf<'d>>,
    kda_verify_v: Vec<DevBuf<'d>>,
    kda_verify_f: Vec<DevBuf<'d>>,
    kda_verify_b: Vec<DevBuf<'d>>,
    /// Per CSA layer: GPU-resident pre-verify indexer tail (`raw_pos0`, `raw_rope0`, `raw_count`, `raw_wk`, `raw_wk_gate`).
    csa_pre_pos0: Vec<DevBuf<'d>>,
    csa_pre_rope0: Vec<DevBuf<'d>>,
    csa_pre_count: Vec<DevBuf<'d>>,
    csa_pre_wk: Vec<DevBuf<'d>>,
    csa_pre_wk_gate: Vec<DevBuf<'d>>,
    /// Per CSA layer: GPU-resident `csa_wk` / `csa_wk_gate` for the pending verify tokens (`[L3_VERIFY_CAP, idim]`).
    csa_verify_wk: Vec<DevBuf<'d>>,
    csa_verify_wk_gate: Vec<DevBuf<'d>>,
    /// Captured CUDA Graph bundling all pre-verify KDA/CSA state copies into one launch.
    pre_graph: Option<CudaGraphExec>,
    pending_start_pos: usize,
    pending_start_rope_pos: u32,
    pending_len: usize,
}

/// One BF16 MLA+MoE layer of the official `Ling-3.3-flash-dspark` drafter, sharded TP+EP across ranks.
struct DevDsparkLayer<'d> {
    input_norm: DevBuf<'d>,
    post_attn_norm: DevBuf<'d>,
    q_a_proj: DevBuf<'d>,
    q_a_norm: DevBuf<'d>,
    q_b_proj: Option<DevBuf<'d>>,
    kv_a_proj: DevBuf<'d>,
    kv_a_norm: DevBuf<'d>,
    w_kc: Option<DevBuf<'d>>,
    w_vc: Option<DevBuf<'d>>,
    g_proj: Option<DevBuf<'d>>,
    dense: Option<DevBuf<'d>>,
    router_w: DevBuf<'d>,
    router_bias: DevBuf<'d>,
    shared_inter: usize,
    shared_gate: Option<DevBuf<'d>>,
    shared_up: Option<DevBuf<'d>>,
    shared_down: Option<DevBuf<'d>>,
    routed: Option<DevRoutedExperts<'d>>,
    /// SWA ring buffer `[swa_window_size, kv_lora_rank + qk_rope_head_dim]` F32.
    swa_kv_cache: DevBuf<'d>,
}

/// Sharded CUDA state for the official `Ling-3.3-flash-dspark` speculative drafter (~4.35 GiB/rank on 3x GB10).
struct DevDspark<'d> {
    cfg: Ling3DsparkConfig,
    pos: usize,
    local_nh: usize,
    local_exp_start: usize,
    local_exp_count: usize,
    expert_interleaved: bool,
    target_proj: DevBuf<'d>,
    target_norm: DevBuf<'d>,
    final_norm: DevBuf<'d>,
    markov_w1: DevBuf<'d>,
    markov_w1_host: Vec<u16>,
    markov_w2_local: DevBuf<'d>,
    confidence_proj: Vec<f32>,
    confidence_bias: f32,
    layers: Vec<DevDsparkLayer<'d>>,
    // Reusable scratch for target KV injection (`ctx_cap <= swa_window_size`) and draft block (`block_size`).
    ctx_cap: usize,
    target_ctx_skip: usize,
    target_ctx: DevBuf<'d>,
    ctx_proj: DevBuf<'d>,
    ctx_normed: DevBuf<'d>,
    ctx_kva: DevBuf<'d>,
    tok_ids: DevBuf<'d>,
    hidden: DevBuf<'d>,
    normed: DevBuf<'d>,
    attn_out: DevBuf<'d>,
    mlp_out: DevBuf<'d>,
    draft_kv: DevBuf<'d>,
    qa: DevBuf<'d>,
    qlora: DevBuf<'d>,
    qb: DevBuf<'d>,
    q_abs_rot: DevBuf<'d>,
    g_head: DevBuf<'d>,
    attn_y: DevBuf<'d>,
    shared_act: DevBuf<'d>,
    shared_up: DevBuf<'d>,
    router_logits: DevBuf<'d>,
    expert_ids: DevBuf<'d>,
    expert_weights: DevBuf<'d>,
    moe_act: DevBuf<'d>,
    base_logits_local: DevBuf<'d>,
    /// Pre-reduced embedding vector `[h]` F32 for constant `mask_token_id`.
    mask_embed: DevBuf<'d>,
    attn_proj_graphs: Vec<Option<CudaGraphExec>>,
    mlp_graphs: Vec<Option<CudaGraphExec>>,
}

/// Per-batch captured CUDA Graphs for position-independent segments (KDA attention, KDA verify
/// attention with checkpoint writes, Dense/MoE MLP, and `batch == 1` greedy `lm_head` + `argmax`).
/// Sits strictly between host AllReduce syncs.
struct SegmentGraphSet {
    kda_attn: Vec<Option<CudaGraphExec>>,
    kda_attn_verify: Vec<Option<CudaGraphExec>>,
    mlp: Vec<Option<CudaGraphExec>>,
    lm_head_greedy: Option<CudaGraphExec>,
}

impl SegmentGraphSet {
    fn new(n_kda: usize, n_layers: usize) -> Self {
        Self {
            kda_attn: (0..n_kda).map(|_| None).collect(),
            kda_attn_verify: (0..n_kda).map(|_| None).collect(),
            mlp: (0..n_layers).map(|_| None).collect(),
            lm_head_greedy: None,
        }
    }

    fn destroy(self, dev: &CudaDevice) {
        for g in self.kda_attn.into_iter().flatten() {
            let _ = dev.destroy_graph(g);
        }
        for g in self.kda_attn_verify.into_iter().flatten() {
            let _ = dev.destroy_graph(g);
        }
        for g in self.mlp.into_iter().flatten() {
            let _ = dev.destroy_graph(g);
        }
        if let Some(g) = self.lm_head_greedy {
            let _ = dev.destroy_graph(g);
        }
    }
}

#[derive(Default, Debug, Clone, Copy)]
struct Ling3Profile {
    ckpt_pre_ms: f64,
    kda_ms: f64,
    csa_ms: f64,
    mlp_ms: f64,
    allreduce_ms: f64,
    dspark_inject_ms: f64,
}

impl Ling3Profile {
    fn reset(&mut self) {
        *self = Self::default();
    }
}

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
    expert_interleaved: bool,
    local_vocab_start: usize,
    local_vocab_count: usize,
    kv_quant: Ling3KvQuant,
    max_seq: usize,
    pos: usize,
    rope_pos: u32,
    embed: DevBuf<'d>,
    final_norm: DevBuf<'d>,
    lm_head: DevBuf<'d>,
    layers: Vec<DevLayer<'d>>,
    kda_idx_of_layer: Vec<Option<usize>>,
    csa_idx_of_layer: Vec<Option<usize>>,
    kda_states: Vec<DevKdaState<'d>>,
    csa_states: Vec<DevCsaState<'d>>,
    scratch: Scratch<'d>,
    no_cuda_graphs: bool,
    bf16_ar_min_batch: usize,
    profile: bool,
    prof: Ling3Profile,
    segment_graphs: HashMap<usize, SegmentGraphSet>,
    verify_ckpts: Option<VerifyCheckpoints<'d>>,
    dspark: Option<DevDspark<'d>>,
}

impl Drop for Ling3Cuda<'_, '_> {
    fn drop(&mut self) {
        self.comm.unregister_direct_buf(self.scratch.ar_bf16.host_ptr());
        self.comm.unregister_direct_buf(self.scratch.ar_f32.host_ptr());
        if let Some(vc) = self.verify_ckpts.as_mut() {
            if let Some(g) = vc.pre_graph.take() {
                let _ = self.dev.destroy_graph(g);
            }
        }
        if let Some(ds) = self.dspark.as_mut() {
            for g in ds.attn_proj_graphs.drain(..).flatten() {
                let _ = self.dev.destroy_graph(g);
            }
            for g in ds.mlp_graphs.drain(..).flatten() {
                let _ = self.dev.destroy_graph(g);
            }
        }
        for (_, set) in self.segment_graphs.drain() {
            set.destroy(self.dev);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn gpu_quantize_fp8_expert_slab<'d>(
    dev: &'d CudaDevice,
    k: &Ling3Kernels<'_>,
    w: &Weights,
    layer_idx: usize,
    expert_ids: &[usize],
    cfg: &Ling3Config,
    quant: Ling3ExpertQuant,
) -> Result<DevRoutedExperts<'d>, ModelError> {
    let local_exp_count = expert_ids.len();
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

            for (le, &e) in expert_ids.iter().enumerate() {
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

            for (le, &e) in expert_ids.iter().enumerate() {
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
    expert_ids: &[usize],
    cfg: &Ling3Config,
    expert_quant: Ling3ExpertQuant,
) -> Result<Option<DevRoutedExperts<'d>>, ModelError> {
    let local_exp_count = expert_ids.len();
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
        for &e in expert_ids {
            let ep = format!("{mp}.experts.{e}");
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
            gpu_quantize_fp8_expert_slab(dev, k, w, layer_idx, expert_ids, cfg, expert_quant).map(Some)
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
            for &e in expert_ids {
                let ep = format!("{mp}.experts.{e}");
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
            for &e in expert_ids {
                let ep = format!("{mp}.experts.{e}");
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
                    for &e in expert_ids {
                        let ep = format!("{mp}.experts.{e}");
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
                    for &e in expert_ids {
                        let ep = format!("{mp}.experts.{e}");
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

    /// Builds `Ling3Cuda` sharded across `comm.world_size()` ranks (`EP=N` + `TP=N`) with FP32 CSA KV.
    pub fn new_with_comm(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        cfg: Ling3Config,
        weights: &Weights,
        max_seq: usize,
        expert_quant: Ling3ExpertQuant,
        comm: Arc<dyn Comm>,
    ) -> Result<Self, ModelError> {
        Self::new_with_comm_kv(dev, module, cfg, weights, max_seq, expert_quant, Ling3KvQuant::Fp32, comm)
    }

    /// Builds `Ling3Cuda` sharded across `comm.world_size()` ranks (`EP=N` + `TP=N`) with explicit
    /// CSA KV precision (`Fp32`, `Bf16`, or `Fp8`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_comm_kv(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        cfg: Ling3Config,
        weights: &Weights,
        max_seq: usize,
        expert_quant: Ling3ExpertQuant,
        kv_quant: Ling3KvQuant,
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
        let expert_interleaved = world_size > 1;
        let local_exp_ids = expert_ids_for_rank(cfg.num_experts, rank, world_size, expert_interleaved);
        let (local_exp_start, local_exp_count) = if expert_interleaved {
            (0, local_exp_ids.len())
        } else {
            balanced_partition(cfg.num_experts, rank, world_size)
        };
        let (local_vocab_start, local_vocab_count) = balanced_partition(cfg.vocab_size, rank, world_size);

        let h = cfg.hidden_size;
        let embed_raw = weights.bytes("model.word_embeddings.weight")?;
        let embed = DevBuf::upload(
            dev,
            &embed_raw[local_vocab_start * h * 2..(local_vocab_start + local_vocab_count) * h * 2],
        )?;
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
                let experts = load_routed_experts(dev, &k, weights, l, &local_exp_ids, &cfg, expert_quant)?;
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
        let kv_row_bytes = kv_quant.kv_row_bytes(cfg.kv_lora_rank, cfg.qk_rope_head_dim);
        let pk_row_bytes = kv_quant.pk_row_bytes(cfg.index_head_dim);
        let mut csa_states = Vec::with_capacity(csa_count_layers);
        for _ in 0..csa_count_layers {
            csa_states.push(DevCsaState {
                kv_cache: DevBuf::alloc_zeroed(dev, max_seq * kv_row_bytes)?,
                raw_wk: DevBuf::alloc_zeroed(dev, cfg.index_compress_ratio * cfg.index_head_dim * 4)?,
                raw_wk_gate: DevBuf::alloc_zeroed(dev, cfg.index_compress_ratio * cfg.index_head_dim * 4)?,
                raw_pos0: DevBuf::alloc_zeroed(dev, 4)?,
                raw_rope0: DevBuf::alloc_zeroed(dev, 12)?,
                raw_count: DevBuf::alloc_zeroed(dev, 4)?,
                pooled_keys: DevBuf::alloc_zeroed(dev, max_blocks * pk_row_bytes)?,
            });
        }

        let scratch =
            Scratch::alloc(dev, &cfg, &layers, max_seq, local_head_count, local_exp_count, local_vocab_count)?;
        if world_size > 1 {
            // SAFETY: `scratch.ar_bf16` and `scratch.ar_f32` live inside `Ling3Cuda` and are
            // explicitly unregistered in `Drop::drop` before `scratch` drops.
            unsafe {
                comm.register_direct_buf(scratch.ar_bf16.host_ptr(), scratch.ar_bf16.byte_len());
                comm.register_direct_buf(scratch.ar_f32.host_ptr(), scratch.ar_f32.byte_len());
            }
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
            expert_interleaved,
            local_vocab_start,
            local_vocab_count,
            kv_quant,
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
            scratch,
            no_cuda_graphs: std::env::var_os("DLUTH_NO_CUDA_GRAPHS").is_some(),
            bf16_ar_min_batch: std::env::var("DLUTH_LING3_BF16_AR_MIN").ok().and_then(|s| s.parse().ok()).unwrap_or(32),
            profile: std::env::var_os("DLUTH_LING3_PROFILE").is_some(),
            prof: Ling3Profile::default(),
            segment_graphs: HashMap::new(),
            verify_ckpts: None,
            dspark: None,
        })
    }

    fn launch_linear_ptr_ext(
        &self,
        lin: &DevLinear<'d>,
        x_ptr: u64,
        out_ptr: u64,
        batch: usize,
        reuse_act_quant: bool,
    ) -> Result<(), ModelError> {
        let b = batch as u32;
        match lin {
            DevLinear::Bf16 { w, rows, cols } => {
                self.launch_bf16_matvec_ptr(w.ptr(), x_ptr, out_ptr, *rows, *cols, batch)
            }
            DevLinear::Fp8Block2d { w, scales, rows, cols, block_rows, block_cols } => {
                // For bandwidth-bound speculative verification (`2 <= batch <= 16`), use full-BW
                // warp-tiled FP8 GEMM (`l3_fp8_b2d_gemm_tile8`): bit-exact FP32, zero activation quant.
                if (2..=16).contains(&batch) && cols.is_multiple_of(16) && block_cols.is_multiple_of(16) {
                    let mut wp = w.ptr();
                    let mut sp = scales.ptr();
                    let mut xp = x_ptr;
                    let mut op = out_ptr;
                    let mut r_u = *rows as u32;
                    let mut c_u = *cols as u32;
                    let mut br_u = *block_rows as u32;
                    let mut bc_u = *block_cols as u32;
                    let mut b_u = b;
                    let mut args: [*mut c_void; 9] = [
                        &mut wp as *mut _ as *mut c_void,
                        &mut sp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut c_u as *mut _ as *mut c_void,
                        &mut br_u as *mut _ as *mut c_void,
                        &mut bc_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `w`, `scales`, `x_ptr`, `out_ptr` match `[rows, cols]` (`cols % 16 == 0`) and `batch`.
                    return unsafe {
                        self.k.fp8_b2d_gemm_tile8.launch((r_u.div_ceil(8), b.div_ceil(8), 1), (128, 1, 1), &mut args)
                    }
                    .map_err(cuda_err);
                }

                // Use Blackwell `sm_121a` `m16n8k32` FP8 Tensor Core GEMM for larger prefill batches (`batch >= 9`).
                if batch >= 9
                    && *block_rows == 128
                    && *block_cols == 128
                    && rows.is_multiple_of(32)
                    && cols.is_multiple_of(128)
                {
                    let mut xqp = self.scratch.fp8_act_q.ptr();
                    let mut xsp = self.scratch.fp8_act_s.ptr();
                    let mut c_u = *cols as u32;
                    if !reuse_act_quant {
                        let mut xp = x_ptr;
                        let mut q_args: [*mut c_void; 4] = [
                            &mut xp as *mut _ as *mut c_void,
                            &mut xqp as *mut _ as *mut c_void,
                            &mut xsp as *mut _ as *mut c_void,
                            &mut c_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `fp8_act_q` and `fp8_act_s` cover `[batch, max_tc_cols]`.
                        unsafe { self.k.act_quant_fp8_g128.launch((c_u / 128, b, 1), (32, 1, 1), &mut q_args) }
                            .map_err(cuda_err)?;
                    }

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
                    if batch >= 32 && rows.is_multiple_of(128) {
                        return unsafe {
                            self.k.fp8_b128_tc_gemm_128x64.launch_with_smem(
                                (r_u / 128, b.div_ceil(64), 1),
                                (256, 1, 1),
                                L3_FP8_TC_128X64_SMEM,
                                &mut tc_args,
                            )
                        }
                        .map_err(cuda_err);
                    }
                    if batch >= 32 && rows.is_multiple_of(64) {
                        return unsafe {
                            self.k.fp8_b128_tc_gemm_64x64.launch(
                                (r_u / 64, b.div_ceil(64), 1),
                                (128, 1, 1),
                                &mut tc_args,
                            )
                        }
                        .map_err(cuda_err);
                    }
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

    fn launch_linear_ptr(&self, lin: &DevLinear<'d>, x_ptr: u64, out_ptr: u64, batch: usize) -> Result<(), ModelError> {
        self.launch_linear_ptr_ext(lin, x_ptr, out_ptr, batch, false)
    }

    fn launch_linear(
        &self,
        lin: &DevLinear<'d>,
        x: &impl DevPtr,
        out: &impl DevPtr,
        batch: usize,
    ) -> Result<(), ModelError> {
        self.launch_linear_ptr_ext(lin, x.dev_ptr(), out.dev_ptr(), batch, false)
    }

    fn launch_linear_cached(
        &self,
        lin: &DevLinear<'d>,
        x: &impl DevPtr,
        out: &impl DevPtr,
        batch: usize,
    ) -> Result<(), ModelError> {
        self.launch_linear_ptr_ext(lin, x.dev_ptr(), out.dev_ptr(), batch, true)
    }

    /// Launches `lin(x)` directly into BF16 `out_bf16_ptr` when `lin` is a 128x128 FP8 TC GEMM
    /// eligible for `l3_fp8_b128_tc_gemm_128x64_bf16`, skipping the intermediate F32 write and
    /// `l3_f32_to_bf16_buf` pass before BF16 AllReduce. Returns `true` when `out_bf16_ptr` was written.
    fn launch_linear_ptr_to_bf16_if_tc(
        &self,
        lin: &DevLinear<'d>,
        x_ptr: u64,
        out_f32_ptr: u64,
        out_bf16_ptr: u64,
        batch: usize,
    ) -> Result<bool, ModelError> {
        if self.world_size > 1 && batch >= self.bf16_ar_min_batch && batch >= 32 {
            if let DevLinear::Fp8Block2d { w, scales, rows, cols, block_rows: 128, block_cols: 128 } = lin {
                if rows.is_multiple_of(128) && cols.is_multiple_of(128) {
                    let b = batch as u32;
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
                    let mut op = out_bf16_ptr;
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
                    // SAFETY: `rows % 128 == 0`, `cols % 128 == 0`, and `out_bf16_ptr` covers `[batch, rows]` BF16.
                    unsafe {
                        self.k.fp8_b128_tc_gemm_128x64_bf16.launch_with_smem(
                            (r_u / 128, b.div_ceil(64), 1),
                            (256, 1, 1),
                            L3_FP8_TC_128X64_SMEM,
                            &mut tc_args,
                        )
                    }
                    .map_err(cuda_err)?;
                    return Ok(true);
                }
            }
        }
        self.launch_linear_ptr(lin, x_ptr, out_f32_ptr, batch)?;
        Ok(false)
    }

    fn launch_bf16_matvec_ptr(
        &self,
        w_ptr: u64,
        x_ptr: u64,
        out_ptr: u64,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut wp = w_ptr;
        let mut xp = x_ptr;
        let mut op = out_ptr;
        let mut r_u = rows as u32;
        let mut c_u = cols as u32;
        if batch >= 16 && rows.is_multiple_of(64) && cols.is_multiple_of(32) {
            let mut b_u = batch as u32;
            let mut args: [*mut c_void; 6] = [
                &mut wp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut r_u as *mut _ as *mut c_void,
                &mut c_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
            ];
            // SAFETY: `rows % 64 == 0`, `cols % 32 == 0`, and all pointers match `[rows, cols]` and `batch`.
            return unsafe {
                self.k.bf16_tc_gemm_64x64.launch((r_u / 64, b_u.div_ceil(64), 1), (128, 1, 1), &mut args)
            }
            .map_err(cuda_err);
        }
        if batch >= 2 && cols.is_multiple_of(8) {
            let mut b_u = batch as u32;
            let mut args: [*mut c_void; 6] = [
                &mut wp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut r_u as *mut _ as *mut c_void,
                &mut c_u as *mut _ as *mut c_void,
                &mut b_u as *mut _ as *mut c_void,
            ];
            // SAFETY: `w_ptr`, `x_ptr`, `out_ptr` match `[rows, cols]` (`cols % 8 == 0`) and `batch`.
            return unsafe {
                self.k.bf16_gemm_tile8.launch((r_u.div_ceil(8), b_u.div_ceil(8), 1), (128, 1, 1), &mut args)
            }
            .map_err(cuda_err);
        }
        let mut args: [*mut c_void; 5] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut r_u as *mut _ as *mut c_void,
            &mut c_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `w_ptr`, `x_ptr`, `out_ptr` match `[rows, cols]` and `batch`.
        unsafe { self.k.bf16_matvec.launch((r_u.div_ceil(4), batch as u32, 1), (128, 1, 1), &mut args) }
            .map_err(cuda_err)
    }

    fn launch_bf16_matvec(
        &self,
        w: &DevBuf<'d>,
        x: &impl DevPtr,
        out: &impl DevPtr,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        self.launch_bf16_matvec_ptr(w.ptr(), x.dev_ptr(), out.dev_ptr(), rows, cols, batch)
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
        x: &impl DevPtr,
        w: &DevBuf<'d>,
        out: &impl DevPtr,
        dim: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        self.launch_rmsnorm_ptr(x.dev_ptr(), w, out.dev_ptr(), dim, batch)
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
        reuse_x_e4m3: bool,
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
            self.launch_zero_f32(self.scratch.mlp_out.ptr(), batch * h)?;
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
                // For `2 <= batch <= 8`, fuse `gate + up + clamped SwiGLU` in one single-pass kernel.
                if (2..=8).contains(&batch) && cols.is_multiple_of(16) && block_cols.is_multiple_of(16) {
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
                    let mut b_arg = b;
                    let mut lim = limit;
                    let mut args: [*mut c_void; 12] = [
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
                        &mut b_arg as *mut _ as *mut c_void,
                        &mut lim as *mut _ as *mut c_void,
                    ];
                    // SAFETY: all device buffers match `[rows, cols]` (`cols % 16 == 0`) and `batch`.
                    unsafe {
                        self.k.fp8_b2d_gate_up_swiglu_tile8.launch(
                            (r_u.div_ceil(4), b.div_ceil(8), 1),
                            (128, 1, 1),
                            &mut args,
                        )
                    }
                    .map_err(cuda_err)?;
                } else if batch >= 9
                    && *block_rows == 128
                    && *block_cols == 128
                    && rows.is_multiple_of(32)
                    && cols.is_multiple_of(128)
                {
                    self.launch_linear_ptr_ext(g, x.ptr(), self.scratch.mlp_act.ptr(), batch, reuse_x_e4m3)?;
                    self.launch_linear_ptr_ext(u, x.ptr(), self.scratch.mlp_up.ptr(), batch, true)?;
                    let mut gp = self.scratch.mlp_act.ptr();
                    let mut up = self.scratch.mlp_up.ptr();
                    let mut n_u = (batch * *rows) as u32;
                    let mut lim = limit;
                    let mut s_args: [*mut c_void; 4] = [
                        &mut gp as *mut _ as *mut c_void,
                        &mut up as *mut _ as *mut c_void,
                        &mut n_u as *mut _ as *mut c_void,
                        &mut lim as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `mlp_act` and `mlp_up` both hold at least `batch * rows` floats.
                    unsafe { self.k.swiglu_clamp_inplace.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut s_args) }
                        .map_err(cuda_err)?;
                } else {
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

    /// Zero-copy AllReduce on GB10 mapped memory (BF16 half-bandwidth for `batch >= bf16_ar_min_batch`,
    /// F32 otherwise) + fused residual add onto `scratch.hidden`, optionally fused with the following
    /// RMSNorm (`next_norm`) into `scratch.normed` (and per-128 E4M3 quantization into `fp8_act_q/s`).
    /// Returns `true` when `fp8_act_q/s` was populated for `scratch.normed` so the next FP8 TC linear
    /// can skip `l3_act_quant_fp8_g128`.
    fn allreduce_and_add_residual_norm(
        &mut self,
        is_attn: bool,
        next_norm_ptr: Option<u64>,
        batch: usize,
        ar_bf16_ready: bool,
        ar_f32_ready: bool,
    ) -> Result<bool, ModelError> {
        let h = self.cfg.hidden_size;
        let elems = batch * h;
        let src_ptr = if is_attn { self.scratch.attn_out.ptr() } else { self.scratch.mlp_out.ptr() };
        let use_bf16 = self.world_size > 1 && batch >= self.bf16_ar_min_batch;
        if use_bf16 {
            if !ar_bf16_ready {
                let mut sp = src_ptr;
                let mut bp = self.scratch.ar_bf16.ptr();
                let mut n_u = elems as u32;
                let mut cargs: [*mut c_void; 3] = [
                    &mut sp as *mut _ as *mut c_void,
                    &mut bp as *mut _ as *mut c_void,
                    &mut n_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `src_ptr` holds `elems` F32 values and `ar_bf16` holds `elems` BF16 values.
                unsafe { self.k.f32_to_bf16_buf.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut cargs) }
                    .map_err(cuda_err)?;
            }
            self.dev.synchronize().map_err(cuda_err)?;
            self.comm.allreduce_sum_bf16(self.scratch.ar_bf16.as_u16_mut(elems))?;
            if let Some(mut wp) = next_norm_ptr {
                let mut hp = self.scratch.hidden.ptr();
                let mut bsrc = self.scratch.ar_bf16.ptr();
                let mut np = self.scratch.normed.ptr();
                let mut d_u = h as u32;
                let mut eps = self.cfg.rms_norm_eps;
                if batch >= 9 && h.is_multiple_of(128) {
                    let mut xqp = self.scratch.fp8_act_q.ptr();
                    let mut xsp = self.scratch.fp8_act_s.ptr();
                    let mut args: [*mut c_void; 8] = [
                        &mut hp as *mut _ as *mut c_void,
                        &mut bsrc as *mut _ as *mut c_void,
                        &mut wp as *mut _ as *mut c_void,
                        &mut np as *mut _ as *mut c_void,
                        &mut xqp as *mut _ as *mut c_void,
                        &mut xsp as *mut _ as *mut c_void,
                        &mut d_u as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `h % 128 == 0`; `hidden`, `ar_bf16`, `normed`, `fp8_act_q`, `fp8_act_s` cover `[batch, h]`.
                    unsafe {
                        self.k.add_residual_bf16_rmsnorm_quant_e4m3.launch((batch as u32, 1, 1), (256, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)?;
                    return Ok(true);
                }
                let mut args: [*mut c_void; 6] = [
                    &mut hp as *mut _ as *mut c_void,
                    &mut bsrc as *mut _ as *mut c_void,
                    &mut wp as *mut _ as *mut c_void,
                    &mut np as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void,
                    &mut eps as *mut _ as *mut c_void,
                ];
                // SAFETY: `hidden`, `ar_bf16`, `normed` cover `[batch, h]` and `next_norm_ptr` covers `h` BF16 weights.
                unsafe { self.k.add_residual_bf16_rmsnorm.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
                return Ok(false);
            }
            let mut hp = self.scratch.hidden.ptr();
            let mut bsrc = self.scratch.ar_bf16.ptr();
            let mut n_arg = elems as u32;
            let mut args: [*mut c_void; 3] = [
                &mut hp as *mut _ as *mut c_void,
                &mut bsrc as *mut _ as *mut c_void,
                &mut n_arg as *mut _ as *mut c_void,
            ];
            // SAFETY: `hidden` and `ar_bf16` cover `elems` values.
            unsafe { self.k.add_residual_bf16.launch((n_arg.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
            return Ok(false);
        }
        let ar_ptr = if self.world_size > 1 {
            if batch <= L3_AR_F32_CAP.min(self.scratch.max_batch) {
                if !ar_f32_ready {
                    self.launch_copy_f32(src_ptr, self.scratch.ar_f32.ptr(), elems)?;
                }
                self.dev.synchronize().map_err(cuda_err)?;
                self.comm.allreduce_sum_f32(self.scratch.ar_f32.as_f32_mut(elems))?;
                self.scratch.ar_f32.ptr()
            } else {
                let mut host = vec![0.0f32; elems];
                self.dev.synchronize().map_err(cuda_err)?;
                let buf = if is_attn { &self.scratch.attn_out.buf } else { &self.scratch.mlp_out.buf };
                self.dev.download(buf, f32_as_bytes_mut(&mut host)).map_err(cuda_err)?;
                self.comm.allreduce_sum_f32(&mut host)?;
                self.dev.upload(buf, f32_as_bytes(&host)).map_err(cuda_err)?;
                src_ptr
            }
        } else {
            src_ptr
        };
        if let Some(mut wp) = next_norm_ptr {
            let mut hp = self.scratch.hidden.ptr();
            let mut sp = ar_ptr;
            let mut np = self.scratch.normed.ptr();
            let mut d_u = h as u32;
            let mut eps = self.cfg.rms_norm_eps;
            let mut args: [*mut c_void; 6] = [
                &mut hp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut wp as *mut _ as *mut c_void,
                &mut np as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            // SAFETY: `hidden`, `ar_ptr`, `normed` cover `[batch, h]` and `next_norm_ptr` covers `h` BF16 weights.
            unsafe { self.k.add_residual_rmsnorm.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
            return Ok(false);
        }
        self.launch_add_residual_ptr(self.scratch.hidden.ptr(), ar_ptr, elems)?;
        Ok(false)
    }

    fn launch_zero_f32(&self, dst_ptr: u64, elems: usize) -> Result<(), ModelError> {
        let mut dp = dst_ptr;
        let mut n_u = elems as u32;
        let mut args: [*mut c_void; 2] = [&mut dp as *mut _ as *mut c_void, &mut n_u as *mut _ as *mut c_void];
        // SAFETY: `dst_ptr` points to a device buffer of at least `elems` floats.
        unsafe { self.k.zero_f32.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn use_graphs_for(&self, batch: usize) -> bool {
        !self.no_cuda_graphs && batch > 0 && batch <= L3_GRAPH_MAX_BATCH && !self.dev.timing()
    }

    /// Launches KDA attention kernels for layer `l` (`self.local_head_count > 0`, graph-safe).
    /// When `record_verify` is true, saves tiny `(q, k, v, f, b)` verify inputs into `verify_ckpts`
    /// so `commit_verified` can replay `keep` steps without writing 545 MB/sweep of `state_snaps`.
    /// Returns `(ar_bf16_ready, ar_f32_ready)`.
    fn launch_kda_attn_raw(
        &self,
        l: usize,
        batch: usize,
        record_verify: bool,
        normed_fp8_ready: bool,
        allow_direct_bf16: bool,
    ) -> Result<(bool, bool), ModelError> {
        let DevAttn::Kda(kw) = &self.layers[l].attn else {
            unreachable!();
        };
        let h = self.cfg.hidden_size;
        let lnh = self.local_head_count;
        let hd = self.cfg.head_dim;
        let kda_c = lnh * hd;
        let ksz = self.cfg.short_conv_kernel_size as u32;
        let b_u = batch as u32;

        // Fused 5-way FP8 projection for KDA `(q, k, v, f, g)` during speculative verification
        // (`2 <= batch <= 16`): reads `normed` once across all 5 matrices and cuts 252 launches/round.
        let fused_qkvfg = (2..=16).contains(&batch)
            && matches!(
                (
                    kw.q_proj.as_ref().unwrap(),
                    kw.k_proj.as_ref().unwrap(),
                    kw.v_proj.as_ref().unwrap(),
                    kw.f_proj.as_ref().unwrap(),
                    kw.g_proj.as_ref().unwrap(),
                ),
                (
                    DevLinear::Fp8Block2d { rows: rq, cols: cq, block_rows: brq, block_cols: bcq, .. },
                    DevLinear::Fp8Block2d { rows: rk, cols: ck, block_rows: brk, block_cols: bck, .. },
                    DevLinear::Fp8Block2d { rows: rv, cols: cv, block_rows: brv, block_cols: bcv, .. },
                    DevLinear::Fp8Block2d { rows: rf, cols: cf, block_rows: brf, block_cols: bcf, .. },
                    DevLinear::Fp8Block2d { rows: rg, cols: cg, block_rows: brg, block_cols: bcg, .. },
                ) if *rq == kda_c
                    && *rk == kda_c
                    && *rv == kda_c
                    && *rf == kda_c
                    && *rg == kda_c
                    && *cq == h
                    && *ck == h
                    && *cv == h
                    && *cf == h
                    && *cg == h
                    && h.is_multiple_of(16)
                    && bcq.is_multiple_of(16)
                    && brq == brk
                    && brq == brv
                    && brq == brf
                    && brq == brg
                    && bcq == bck
                    && bcq == bcv
                    && bcq == bcf
                    && bcq == bcg
            );
        if fused_qkvfg {
            let (
                DevLinear::Fp8Block2d { w: wq, scales: sq, block_rows, block_cols, .. },
                DevLinear::Fp8Block2d { w: wk, scales: sk, .. },
                DevLinear::Fp8Block2d { w: wv, scales: sv, .. },
                DevLinear::Fp8Block2d { w: wf, scales: sf, .. },
                DevLinear::Fp8Block2d { w: wg, scales: sg, .. },
            ) = (
                kw.q_proj.as_ref().unwrap(),
                kw.k_proj.as_ref().unwrap(),
                kw.v_proj.as_ref().unwrap(),
                kw.f_proj.as_ref().unwrap(),
                kw.g_proj.as_ref().unwrap(),
            )
            else {
                unreachable!();
            };
            let (mut w0, mut s0) = (wq.ptr(), sq.ptr());
            let (mut w1, mut s1) = (wk.ptr(), sk.ptr());
            let (mut w2, mut s2) = (wv.ptr(), sv.ptr());
            let (mut w3, mut s3) = (wf.ptr(), sf.ptr());
            let (mut w4, mut s4) = (wg.ptr(), sg.ptr());
            let mut xp = self.scratch.normed.ptr();
            let mut o0 = self.scratch.kda_q.ptr();
            let mut o1 = self.scratch.kda_k.ptr();
            let mut o2 = self.scratch.kda_v.ptr();
            let mut o3 = self.scratch.kda_f.ptr();
            let mut o4 = self.scratch.kda_g.ptr();
            let mut r_u = kda_c as u32;
            let mut c_u = h as u32;
            let mut br_u = *block_rows as u32;
            let mut bc_u = *block_cols as u32;
            let mut b_arg = b_u;
            let mut args: [*mut c_void; 21] = [
                &mut w0 as *mut _ as *mut c_void,
                &mut s0 as *mut _ as *mut c_void,
                &mut w1 as *mut _ as *mut c_void,
                &mut s1 as *mut _ as *mut c_void,
                &mut w2 as *mut _ as *mut c_void,
                &mut s2 as *mut _ as *mut c_void,
                &mut w3 as *mut _ as *mut c_void,
                &mut s3 as *mut _ as *mut c_void,
                &mut w4 as *mut _ as *mut c_void,
                &mut s4 as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut o0 as *mut _ as *mut c_void,
                &mut o1 as *mut _ as *mut c_void,
                &mut o2 as *mut _ as *mut c_void,
                &mut o3 as *mut _ as *mut c_void,
                &mut o4 as *mut _ as *mut c_void,
                &mut r_u as *mut _ as *mut c_void,
                &mut c_u as *mut _ as *mut c_void,
                &mut br_u as *mut _ as *mut c_void,
                &mut bc_u as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
            ];
            // SAFETY: all 5 FP8 matrices match `[kda_c, h]` (`h % 16 == 0`, `block_cols % 16 == 0`) and `batch`.
            unsafe {
                self.k.fp8_b2d_qkvfg_tile8.launch((r_u.div_ceil(4), b_arg.div_ceil(8), 1), (128, 1, 1), &mut args)
            }
            .map_err(cuda_err)?;
        } else {
            self.launch_linear_ptr_ext(
                kw.q_proj.as_ref().unwrap(),
                self.scratch.normed.ptr(),
                self.scratch.kda_q.ptr(),
                batch,
                normed_fp8_ready,
            )?;
            self.launch_linear_cached(kw.k_proj.as_ref().unwrap(), &self.scratch.normed, &self.scratch.kda_k, batch)?;
            self.launch_linear_cached(kw.v_proj.as_ref().unwrap(), &self.scratch.normed, &self.scratch.kda_v, batch)?;
            self.launch_linear_cached(kw.f_proj.as_ref().unwrap(), &self.scratch.normed, &self.scratch.kda_f, batch)?;
            self.launch_linear_cached(kw.g_proj.as_ref().unwrap(), &self.scratch.normed, &self.scratch.kda_g, batch)?;
        }
        self.launch_bf16_matvec(kw.b_proj.as_ref().unwrap(), &self.scratch.normed, &self.scratch.kda_b, lnh, h, batch)?;

        let kda_idx = self.kda_idx_of_layer[l].unwrap();
        if record_verify {
            let vc = self.verify_ckpts.as_ref().expect("verify_ckpts allocated");
            let c_elems = batch * kda_c;
            self.launch_copy_f32(self.scratch.kda_q.ptr(), vc.kda_verify_q[kda_idx].ptr(), c_elems)?;
            self.launch_copy_f32(self.scratch.kda_k.ptr(), vc.kda_verify_k[kda_idx].ptr(), c_elems)?;
            self.launch_copy_f32(self.scratch.kda_v.ptr(), vc.kda_verify_v[kda_idx].ptr(), c_elems)?;
            self.launch_copy_f32(self.scratch.kda_f.ptr(), vc.kda_verify_f[kda_idx].ptr(), c_elems)?;
            self.launch_copy_f32(self.scratch.kda_b.ptr(), vc.kda_verify_b[kda_idx].ptr(), batch * lnh)?;
        }

        let st = &self.kda_states[kda_idx];
        let mut conv_snap_ptr: u64 = 0;
        let mut rec_snap_ptr: u64 = 0;
        let fused_conv_prep = hd == 128 && batch >= 32 && ksz == 4;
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

        if fused_conv_prep {
            let mut qip = self.scratch.kda_q.ptr();
            let mut kip = self.scratch.kda_k.ptr();
            let mut vip = self.scratch.kda_v.ptr();
            let mut qwp = kw.q_conv1d.as_ref().unwrap().ptr();
            let mut kwp = kw.k_conv1d.as_ref().unwrap().ptr();
            let mut vwp = kw.v_conv1d.as_ref().unwrap().ptr();
            let mut qsp = st.q_conv.ptr();
            let mut ksp = st.k_conv.ptr();
            let mut vsp = st.v_conv.ptr();
            let mut cp_args: [*mut c_void; 18] = [
                &mut qip as *mut _ as *mut c_void,
                &mut kip as *mut _ as *mut c_void,
                &mut vip as *mut _ as *mut c_void,
                &mut qwp as *mut _ as *mut c_void,
                &mut kwp as *mut _ as *mut c_void,
                &mut vwp as *mut _ as *mut c_void,
                &mut qsp as *mut _ as *mut c_void,
                &mut ksp as *mut _ as *mut c_void,
                &mut vsp as *mut _ as *mut c_void,
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut fp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut alp as *mut _ as *mut c_void,
                &mut dtp as *mut _ as *mut c_void,
                &mut nh_arg as *mut _ as *mut c_void,
                &mut lb as *mut _ as *mut c_void,
            ];
            // SAFETY: `hd == 128`, `ksz == 4`, `conv_snap_ptr == 0`; all Q/K/V/F/B buffers cover `[batch, lnh, 128]` / `[batch, lnh]`.
            unsafe { self.k.kda_conv1d_prep_d128.launch((nh_arg, b_arg, 1), (128, 1, 1), &mut cp_args) }
                .map_err(cuda_err)?;

            let mut c_arg = kda_c as u32;
            let mut ss_args: [*mut c_void; 8] = [
                &mut qip as *mut _ as *mut c_void,
                &mut kip as *mut _ as *mut c_void,
                &mut vip as *mut _ as *mut c_void,
                &mut qsp as *mut _ as *mut c_void,
                &mut ksp as *mut _ as *mut c_void,
                &mut vsp as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
            ];
            // SAFETY: saves tail `hist == 3` entries of `q_in/k_in/v_in` into `q_state/k_state/v_state`.
            unsafe { self.k.kda_conv1d_save_state.launch((c_arg.div_ceil(256), 3, 1), (256, 1, 1), &mut ss_args) }
                .map_err(cuda_err)?;
        } else {
            let mut qip = self.scratch.kda_q.ptr();
            let mut kip = self.scratch.kda_k.ptr();
            let mut vip = self.scratch.kda_v.ptr();
            let mut qwp = kw.q_conv1d.as_ref().unwrap().ptr();
            let mut kwp = kw.k_conv1d.as_ref().unwrap().ptr();
            let mut vwp = kw.v_conv1d.as_ref().unwrap().ptr();
            let mut qsp = st.q_conv.ptr();
            let mut ksp = st.k_conv.ptr();
            let mut vsp = st.v_conv.ptr();
            let mut qop = self.scratch.kda_qc.ptr();
            let mut kop = self.scratch.kda_kc.ptr();
            let mut vop = self.scratch.kda_vc.ptr();
            let mut c_arg = kda_c as u32;
            let mut k_arg = ksz;
            let mut args: [*mut c_void; 16] = [
                &mut qip as *mut _ as *mut c_void,
                &mut kip as *mut _ as *mut c_void,
                &mut vip as *mut _ as *mut c_void,
                &mut qwp as *mut _ as *mut c_void,
                &mut kwp as *mut _ as *mut c_void,
                &mut vwp as *mut _ as *mut c_void,
                &mut qsp as *mut _ as *mut c_void,
                &mut ksp as *mut _ as *mut c_void,
                &mut vsp as *mut _ as *mut c_void,
                &mut qop as *mut _ as *mut c_void,
                &mut kop as *mut _ as *mut c_void,
                &mut vop as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
                &mut c_arg as *mut _ as *mut c_void,
                &mut k_arg as *mut _ as *mut c_void,
                &mut conv_snap_ptr as *mut _ as *mut c_void,
            ];
            // SAFETY: Q, K, V buffers are sized for `[batch, kda_c]` and states for `[kda_c, ksz - 1]`.
            unsafe { self.k.kda_conv1d_silu_qkv.launch((c_arg.div_ceil(256), 3, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }

        if hd == 128 && batch >= 32 {
            if !fused_conv_prep {
                let mut p_args: [*mut c_void; 8] = [
                    &mut qp as *mut _ as *mut c_void,
                    &mut kp as *mut _ as *mut c_void,
                    &mut fp as *mut _ as *mut c_void,
                    &mut bp as *mut _ as *mut c_void,
                    &mut alp as *mut _ as *mut c_void,
                    &mut dtp as *mut _ as *mut c_void,
                    &mut nh_arg as *mut _ as *mut c_void,
                    &mut lb as *mut _ as *mut c_void,
                ];
                // SAFETY: `kda_qc`, `kda_kc`, `kda_f`, `kda_b` cover `[batch, lnh, 128]` / `[batch, lnh]`.
                unsafe { self.k.kda_prep_d128.launch((nh_arg, b_arg, 1), (128, 1, 1), &mut p_args) }
                    .map_err(cuda_err)?;
            }

            let mut r_args: [*mut c_void; 10] = [
                &mut qp as *mut _ as *mut c_void,
                &mut kp as *mut _ as *mut c_void,
                &mut vp as *mut _ as *mut c_void,
                &mut fp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut stp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut b_arg as *mut _ as *mut c_void,
                &mut nh_arg as *mut _ as *mut c_void,
                &mut rec_snap_ptr as *mut _ as *mut c_void,
            ];
            // SAFETY: 4 column-split CTAs per head cover `[lnh, 128, 128]` state and `[batch, lnh, 128]` output.
            unsafe { self.k.kda_recurrent_d128_split4.launch((nh_arg, 4, 1), (128, 1, 1), &mut r_args) }
                .map_err(cuda_err)?;

            let mut o_args: [*mut c_void; 5] = [
                &mut op as *mut _ as *mut c_void,
                &mut gp as *mut _ as *mut c_void,
                &mut onp as *mut _ as *mut c_void,
                &mut nh_arg as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
            ];
            // SAFETY: `kda_y`, `kda_g` cover `[batch, lnh, 128]` and `o_norm` covers `128` BF16 weights.
            unsafe { self.k.kda_post_d128.launch((nh_arg, b_arg, 1), (128, 1, 1), &mut o_args) }.map_err(cuda_err)?;
        } else if hd == 128 {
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
                &mut lb as *mut _ as *mut c_void,
                &mut eps as *mut _ as *mut c_void,
                &mut rec_snap_ptr as *mut _ as *mut c_void,
            ];
            // SAFETY: single-kernel register-resident KDA (`Block = 512`, 4 quarters x 128 cols) avoids extra passes on decode.
            unsafe { self.k.kda_recurrent_d128.launch((nh_arg, 1, 1), (512, 1, 1), &mut args) }.map_err(cuda_err)?;
        } else {
            let mut hd_arg = hd as u32;
            let mut args: [*mut c_void; 17] = [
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
                &mut rec_snap_ptr as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `lnh` heads of `head_dim <= 64` across `batch` tokens.
            unsafe { self.k.kda_recurrent_generic.launch((nh_arg, 1, 1), (hd_arg, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }

        if allow_direct_bf16 {
            let bf16_ready = self.launch_linear_ptr_to_bf16_if_tc(
                kw.o_proj.as_ref().unwrap(),
                self.scratch.kda_y.ptr(),
                self.scratch.attn_out.ptr(),
                self.scratch.ar_bf16.ptr(),
                batch,
            )?;
            return Ok((bf16_ready, false));
        }
        self.launch_linear_ptr(
            kw.o_proj.as_ref().unwrap(),
            self.scratch.kda_y.ptr(),
            self.scratch.attn_out.ptr(),
            batch,
        )?;
        let fold_ar_f32 =
            self.world_size > 1 && batch < self.bf16_ar_min_batch && batch <= L3_AR_F32_CAP.min(self.scratch.max_batch);
        if fold_ar_f32 {
            self.launch_copy_f32(self.scratch.attn_out.ptr(), self.scratch.ar_f32.ptr(), batch * h)?;
        }
        Ok((false, fold_ar_f32))
    }

    /// Launches Dense or MoE MLP kernels for layer `l`. Graph-safe whenever `local_inter > 0`.
    /// Returns `true` when `mlp_out` was already copied into `scratch.ar_f32` inside the segment.
    fn launch_mlp_raw(&mut self, l: usize, batch: usize, normed_fp8_ready: bool) -> Result<bool, ModelError> {
        let h = self.cfg.hidden_size;
        let b_u = batch as u32;
        let exp_limit = self.layers[l].expert_swiglu_limit;
        let sh_limit = self.layers[l].share_expert_swiglu_limit;
        let is_dense_mlp = matches!(self.layers[l].mlp, DevMlp::Dense(_));
        if is_dense_mlp {
            self.launch_swiglu_shard_mapped(l, false, batch, 0.0, normed_fp8_ready)?;
        } else {
            self.launch_swiglu_shard_mapped(l, true, batch, sh_limit, normed_fp8_ready)?;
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
                let ls_u =
                    encode_local_exp_start(self.local_exp_start, self.rank, self.world_size, self.expert_interleaved);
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
                        let mut dcp = down_codes.ptr();
                        let mut dsp = down_scales.ptr();
                        let mut dfp = down_factors.ptr();

                        let tc_moe_ok = self.cfg.moe_intermediate_size.is_multiple_of(64)
                            && h.is_multiple_of(64)
                            && h <= 4096
                            && self.cfg.moe_intermediate_size <= 4096;
                        if batch >= 32 && self.local_exp_count <= 512 && tc_moe_ok {
                            // Blackwell `sm_121a` `m16n8k64` NVFP4 Tensor Core MoE (`batch >= 32`).
                            let total_slots = batch * self.cfg.num_experts_per_tok;
                            let max_jobs = total_slots.min(self.local_exp_count + total_slots / 64).max(1) as u32;
                            let mut jb_p = self.scratch.moe_jobs64.ptr();
                            let mut lt_p = self.scratch.moe_lslot_tok.ptr();
                            let mut lw_p = self.scratch.moe_lslot_wt.ptr();
                            let mut nj_p = self.scratch.moe_num_jobs.ptr();
                            let mut lh_p = self.scratch.moe_local_hits.ptr();
                            let mut b_arg = b_u;
                            let mut bj_args: [*mut c_void; 11] = [
                                &mut idp as *mut _ as *mut c_void,
                                &mut wtp as *mut _ as *mut c_void,
                                &mut jb_p as *mut _ as *mut c_void,
                                &mut lt_p as *mut _ as *mut c_void,
                                &mut lw_p as *mut _ as *mut c_void,
                                &mut nj_p as *mut _ as *mut c_void,
                                &mut lh_p as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: job scratch buffers cover `max_jobs` and `total_slots`.
                            unsafe { self.k.moe_build_jobs64.launch((1, 1, 1), (256, 1, 1), &mut bj_args) }
                                .map_err(cuda_err)?;

                            let mut xcp = self.scratch.nvfp4_x_codes.ptr();
                            let mut xsp = self.scratch.nvfp4_x_scales.ptr();
                            let mut xgp = self.scratch.nvfp4_x_gscales.ptr();
                            let mut null_u32: u64 = 0;
                            let mut qx_args: [*mut c_void; 7] = [
                                &mut xp as *mut _ as *mut c_void,
                                &mut xcp as *mut _ as *mut c_void,
                                &mut xsp as *mut _ as *mut c_void,
                                &mut xgp as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut null_u32 as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                            ];
                            let qx_blk = ((h / 16).clamp(32, 256).next_multiple_of(32)) as u32;
                            // SAFETY: `nvfp4_x_*` buffers cover `[3, batch, h]`.
                            unsafe { self.k.nvfp4_quantize_acts_3p.launch((b_u, 1, 1), (qx_blk, 1, 1), &mut qx_args) }
                                .map_err(cuda_err)?;

                            let mut tc1_args: [*mut c_void; 16] = [
                                &mut gcp as *mut _ as *mut c_void,
                                &mut gsp as *mut _ as *mut c_void,
                                &mut gfp as *mut _ as *mut c_void,
                                &mut ucp as *mut _ as *mut c_void,
                                &mut usp as *mut _ as *mut c_void,
                                &mut ufp as *mut _ as *mut c_void,
                                &mut xcp as *mut _ as *mut c_void,
                                &mut xsp as *mut _ as *mut c_void,
                                &mut xgp as *mut _ as *mut c_void,
                                &mut jb_p as *mut _ as *mut c_void,
                                &mut nj_p as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut lim_arg as *mut _ as *mut c_void,
                            ];
                            if h.is_multiple_of(256) && self.cfg.moe_intermediate_size.is_multiple_of(32) {
                                let strips32 = (self.cfg.moe_intermediate_size / 32) as u32;
                                // SAFETY: `inter % 32 == 0`, `h % 256 == 0`, kernel bounds-checks `job < d_num_jobs[0]`.
                                unsafe {
                                    self.k.moe_nvfp4_tc_gate_up_swiglu_k256.launch(
                                        (max_jobs * strips32, 1, 1),
                                        (128, 1, 1),
                                        &mut tc1_args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            } else {
                                let strips_ei = (self.cfg.moe_intermediate_size / 64) as u32;
                                // SAFETY: `ei % 64 == 0`, `h % 64 == 0`, and kernel bounds-checks `job < d_num_jobs[0]`.
                                unsafe {
                                    self.k.moe_nvfp4_tc_gate_up_swiglu.launch(
                                        (max_jobs * strips_ei, 1, 1),
                                        (256, 1, 1),
                                        &mut tc1_args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }

                            let mut acp = self.scratch.nvfp4_act_codes.ptr();
                            let mut asp = self.scratch.nvfp4_act_scales.ptr();
                            let mut agp = self.scratch.nvfp4_act_gscales.ptr();
                            let mut ts_u = total_slots as u32;
                            let mut qa_args: [*mut c_void; 7] = [
                                &mut actp as *mut _ as *mut c_void,
                                &mut acp as *mut _ as *mut c_void,
                                &mut asp as *mut _ as *mut c_void,
                                &mut agp as *mut _ as *mut c_void,
                                &mut ts_u as *mut _ as *mut c_void,
                                &mut lh_p as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                            ];
                            let qa_blk =
                                ((self.cfg.moe_intermediate_size / 16).clamp(32, 256).next_multiple_of(32)) as u32;
                            // SAFETY: `nvfp4_act_*` cover `[3, total_slots, ei]`; kernel skips `v >= d_local_hits[0]`.
                            unsafe { self.k.nvfp4_quantize_acts_3p.launch((ts_u, 1, 1), (qa_blk, 1, 1), &mut qa_args) }
                                .map_err(cuda_err)?;

                            let mut tc2_args: [*mut c_void; 14] = [
                                &mut dcp as *mut _ as *mut c_void,
                                &mut dsp as *mut _ as *mut c_void,
                                &mut dfp as *mut _ as *mut c_void,
                                &mut acp as *mut _ as *mut c_void,
                                &mut asp as *mut _ as *mut c_void,
                                &mut agp as *mut _ as *mut c_void,
                                &mut jb_p as *mut _ as *mut c_void,
                                &mut lt_p as *mut _ as *mut c_void,
                                &mut lw_p as *mut _ as *mut c_void,
                                &mut nj_p as *mut _ as *mut c_void,
                                &mut outp as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut ts_u as *mut _ as *mut c_void,
                            ];
                            let strips_h = (h / 64) as u32;
                            if self.cfg.moe_intermediate_size.is_multiple_of(256) {
                                // SAFETY: `h % 64 == 0`, `ei % 256 == 0`, kernel bounds-checks `job < d_num_jobs[0]`.
                                unsafe {
                                    self.k.moe_nvfp4_tc_down_accum_k256.launch(
                                        (max_jobs * strips_h, 1, 1),
                                        (128, 1, 1),
                                        &mut tc2_args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            } else {
                                // SAFETY: `h % 64 == 0`, `ei % 64 == 0`, and kernel bounds-checks `job < d_num_jobs[0]`.
                                unsafe {
                                    self.k.moe_nvfp4_tc_down_accum.launch(
                                        (max_jobs * strips_h, 1, 1),
                                        (128, 1, 1),
                                        &mut tc2_args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }
                        } else if batch >= 2 && self.local_exp_count <= 512 {
                            let mut tmp = self.scratch.moe_tile_meta.ptr();
                            let mut ttp = self.scratch.moe_tile_toks.ptr();
                            let mut tsp = self.scratch.moe_tile_slots.ptr();
                            let mut ntp = self.scratch.moe_num_tiles.ptr();
                            let mut b_arg = b_u;
                            let mut b_args: [*mut c_void; 9] = [
                                &mut idp as *mut _ as *mut c_void,
                                &mut tmp as *mut _ as *mut c_void,
                                &mut ttp as *mut _ as *mut c_void,
                                &mut tsp as *mut _ as *mut c_void,
                                &mut ntp as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: tile scratch buffers cover `batch * top_k` slots and `local_exp_count <= 512`.
                            unsafe { self.k.moe_build_tiles.launch((1, 1, 1), (256, 1, 1), &mut b_args) }
                                .map_err(cuda_err)?;

                            let total_slots = batch * self.cfg.num_experts_per_tok;
                            let max_tiles = total_slots.min(self.local_exp_count + total_slots / 8).max(1) as u32;
                            let mut g_args1: [*mut c_void; 16] = [
                                &mut gcp as *mut _ as *mut c_void,
                                &mut gsp as *mut _ as *mut c_void,
                                &mut gfp as *mut _ as *mut c_void,
                                &mut ucp as *mut _ as *mut c_void,
                                &mut usp as *mut _ as *mut c_void,
                                &mut ufp as *mut _ as *mut c_void,
                                &mut xp as *mut _ as *mut c_void,
                                &mut tmp as *mut _ as *mut c_void,
                                &mut ttp as *mut _ as *mut c_void,
                                &mut tsp as *mut _ as *mut c_void,
                                &mut ntp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut lim_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `max_tiles` upper-bounds `num_tiles` and kernel checks `tile_id < num_tiles`.
                            unsafe {
                                self.k.moe_nvfp4_grouped_gate_up_swiglu.launch(
                                    (ei_u.div_ceil(8), max_tiles, 1),
                                    (128, 1, 1),
                                    &mut g_args1,
                                )
                            }
                            .map_err(cuda_err)?;

                            let mut ds_out = self.scratch.moe_down_slots.ptr();
                            let mut g_args2: [*mut c_void; 13] = [
                                &mut dcp as *mut _ as *mut c_void,
                                &mut dsp as *mut _ as *mut c_void,
                                &mut dfp as *mut _ as *mut c_void,
                                &mut actp as *mut _ as *mut c_void,
                                &mut wtp as *mut _ as *mut c_void,
                                &mut tmp as *mut _ as *mut c_void,
                                &mut ttp as *mut _ as *mut c_void,
                                &mut tsp as *mut _ as *mut c_void,
                                &mut ntp as *mut _ as *mut c_void,
                                &mut ds_out as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut ei_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `max_tiles` upper-bounds `num_tiles`; `moe_down_slots` covers `[batch * top_k, h]`.
                            unsafe {
                                self.k.moe_nvfp4_grouped_down_slots.launch(
                                    (h_u.div_ceil(8), max_tiles, 1),
                                    (128, 1, 1),
                                    &mut g_args2,
                                )
                            }
                            .map_err(cuda_err)?;

                            let mut r_args: [*mut c_void; 7] = [
                                &mut ds_out as *mut _ as *mut c_void,
                                &mut idp as *mut _ as *mut c_void,
                                &mut outp as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut tk_arg as *mut _ as *mut c_void,
                                &mut ls_arg as *mut _ as *mut c_void,
                                &mut lc_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `moe_down_slots` and `mlp_out` cover `[batch, top_k, h]` and `[batch, h]`.
                            unsafe {
                                self.k.moe_reduce_slots_accum.launch(
                                    (h_u.div_ceil(256), b_u, 1),
                                    (256, 1, 1),
                                    &mut r_args,
                                )
                            }
                            .map_err(cuda_err)?;
                        } else {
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
                            self.k.moe_fp8_gate_up_swiglu.launch((ei_u.div_ceil(4), tk_u, b_u), (128, 1, 1), &mut args1)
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
                        unsafe { self.k.moe_fp8_down_accum.launch((h_u.div_ceil(4), b_u, 1), (128, 1, 1), &mut args2) }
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
        let fold_ar_f32 =
            self.world_size > 1 && batch < self.bf16_ar_min_batch && batch <= L3_AR_F32_CAP.min(self.scratch.max_batch);
        if fold_ar_f32 {
            self.launch_copy_f32(self.scratch.mlp_out.ptr(), self.scratch.ar_f32.ptr(), batch * h)?;
        }
        Ok(fold_ar_f32)
    }

    fn run_kda_attn_segment(
        &mut self,
        l: usize,
        batch: usize,
        record_verify: bool,
        normed_fp8_ready: bool,
    ) -> Result<(bool, bool), ModelError> {
        if self.local_head_count == 0 {
            self.launch_zero_f32(self.scratch.attn_out.ptr(), batch * self.cfg.hidden_size)?;
            return Ok((false, false));
        }
        let kda_idx = self.kda_idx_of_layer[l].unwrap();
        if !self.use_graphs_for(batch) {
            return self.launch_kda_attn_raw(l, batch, record_verify, normed_fp8_ready, true);
        }
        let fold_ar_f32 =
            self.world_size > 1 && batch < self.bf16_ar_min_batch && batch <= L3_AR_F32_CAP.min(self.scratch.max_batch);
        let cached = self.segment_graphs.get(&batch).and_then(|s| {
            if record_verify {
                s.kda_attn_verify[kda_idx].as_ref()
            } else {
                s.kda_attn[kda_idx].as_ref()
            }
        });
        if let Some(exec) = cached {
            self.dev.launch_graph(exec).map_err(cuda_err)?;
            return Ok((false, fold_ar_f32));
        }
        self.dev.begin_capture().map_err(cuda_err)?;
        let res = self.launch_kda_attn_raw(l, batch, record_verify, false, false);
        let Ok((_, ar_f32)) = res else {
            self.dev.abort_capture();
            return Err(res.unwrap_err());
        };
        let exec = self.dev.end_capture().map_err(cuda_err)?;
        self.dev.launch_graph(&exec).map_err(cuda_err)?;
        let n_kda = self.kda_states.len();
        let n_layers = self.layers.len();
        let set = self.segment_graphs.entry(batch).or_insert_with(|| SegmentGraphSet::new(n_kda, n_layers));
        if record_verify {
            set.kda_attn_verify[kda_idx] = Some(exec);
        } else {
            set.kda_attn[kda_idx] = Some(exec);
        }
        Ok((false, ar_f32))
    }

    fn run_mlp_segment(&mut self, l: usize, batch: usize, normed_fp8_ready: bool) -> Result<bool, ModelError> {
        let local_inter = match &self.layers[l].mlp {
            DevMlp::Dense(s) => s.local_inter,
            DevMlp::Moe { shared, .. } => shared.local_inter,
        };
        if !self.use_graphs_for(batch) || local_inter == 0 {
            return self.launch_mlp_raw(l, batch, normed_fp8_ready);
        }
        let fold_ar_f32 =
            self.world_size > 1 && batch < self.bf16_ar_min_batch && batch <= L3_AR_F32_CAP.min(self.scratch.max_batch);
        if let Some(exec) = self.segment_graphs.get(&batch).and_then(|s| s.mlp[l].as_ref()) {
            self.dev.launch_graph(exec).map_err(cuda_err)?;
            return Ok(fold_ar_f32);
        }
        self.dev.begin_capture().map_err(cuda_err)?;
        let res = self.launch_mlp_raw(l, batch, false);
        let Ok(ar_f32) = res else {
            self.dev.abort_capture();
            return Err(res.unwrap_err());
        };
        let exec = self.dev.end_capture().map_err(cuda_err)?;
        self.dev.launch_graph(&exec).map_err(cuda_err)?;
        let n_kda = self.kda_states.len();
        let n_layers = self.layers.len();
        self.segment_graphs.entry(batch).or_insert_with(|| SegmentGraphSet::new(n_kda, n_layers)).mlp[l] = Some(exec);
        Ok(ar_f32)
    }

    fn ensure_verify_ckpts(&mut self) -> Result<(), ModelError> {
        if self.verify_ckpts.is_some() {
            return Ok(());
        }
        let n_kda = self.kda_states.len();
        let n_csa = self.csa_states.len();
        let lnh = self.local_head_count.max(1);
        let kda_c = lnh * self.cfg.head_dim;
        let rec_bytes = lnh * self.cfg.head_dim * self.cfg.head_dim * 4;
        let conv_bytes = 3 * kda_c * (self.cfg.short_conv_kernel_size - 1) * 4;
        let kda_c_verify_bytes = L3_VERIFY_CAP * kda_c * 4;
        let kda_b_verify_bytes = L3_VERIFY_CAP * lnh * 4;
        let mut kda_pre_rec = Vec::with_capacity(n_kda);
        let mut kda_pre_conv = Vec::with_capacity(n_kda);
        let mut kda_verify_q = Vec::with_capacity(n_kda);
        let mut kda_verify_k = Vec::with_capacity(n_kda);
        let mut kda_verify_v = Vec::with_capacity(n_kda);
        let mut kda_verify_f = Vec::with_capacity(n_kda);
        let mut kda_verify_b = Vec::with_capacity(n_kda);
        for _ in 0..n_kda {
            kda_pre_rec.push(DevBuf::alloc(self.dev, rec_bytes)?);
            kda_pre_conv.push(DevBuf::alloc(self.dev, conv_bytes)?);
            kda_verify_q.push(DevBuf::alloc(self.dev, kda_c_verify_bytes)?);
            kda_verify_k.push(DevBuf::alloc(self.dev, kda_c_verify_bytes)?);
            kda_verify_v.push(DevBuf::alloc(self.dev, kda_c_verify_bytes)?);
            kda_verify_f.push(DevBuf::alloc(self.dev, kda_c_verify_bytes)?);
            kda_verify_b.push(DevBuf::alloc(self.dev, kda_b_verify_bytes)?);
        }
        let ratio = self.cfg.index_compress_ratio;
        let idim = self.cfg.index_head_dim;
        let mut csa_pre_pos0 = Vec::with_capacity(n_csa);
        let mut csa_pre_rope0 = Vec::with_capacity(n_csa);
        let mut csa_pre_count = Vec::with_capacity(n_csa);
        let mut csa_pre_wk = Vec::with_capacity(n_csa);
        let mut csa_pre_wk_gate = Vec::with_capacity(n_csa);
        let mut csa_verify_wk = Vec::with_capacity(n_csa);
        let mut csa_verify_wk_gate = Vec::with_capacity(n_csa);
        for _ in 0..n_csa {
            csa_pre_pos0.push(DevBuf::alloc(self.dev, 4)?);
            csa_pre_rope0.push(DevBuf::alloc(self.dev, 12)?);
            csa_pre_count.push(DevBuf::alloc(self.dev, 4)?);
            csa_pre_wk.push(DevBuf::alloc(self.dev, ratio * idim * 4)?);
            csa_pre_wk_gate.push(DevBuf::alloc(self.dev, ratio * idim * 4)?);
            csa_verify_wk.push(DevBuf::alloc(self.dev, L3_VERIFY_CAP * idim * 4)?);
            csa_verify_wk_gate.push(DevBuf::alloc(self.dev, L3_VERIFY_CAP * idim * 4)?);
        }
        self.verify_ckpts = Some(VerifyCheckpoints {
            kda_pre_rec,
            kda_pre_conv,
            kda_verify_q,
            kda_verify_k,
            kda_verify_v,
            kda_verify_f,
            kda_verify_b,
            csa_pre_pos0,
            csa_pre_rope0,
            csa_pre_count,
            csa_pre_wk,
            csa_pre_wk_gate,
            csa_verify_wk,
            csa_verify_wk_gate,
            pre_graph: None,
            pending_start_pos: 0,
            pending_start_rope_pos: 0,
            pending_len: 0,
        });
        Ok(())
    }

    fn launch_copy_f32(&self, mut src_ptr: u64, mut dst_ptr: u64, elems: usize) -> Result<(), ModelError> {
        let mut n_u = elems as u32;
        let mut args: [*mut c_void; 3] = [
            &mut src_ptr as *mut _ as *mut c_void,
            &mut dst_ptr as *mut _ as *mut c_void,
            &mut n_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `src_ptr` and `dst_ptr` cover at least `elems` floats.
        unsafe { self.k.copy_f32.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_copy_u32(&self, mut src_ptr: u64, mut dst_ptr: u64, elems: usize) -> Result<(), ModelError> {
        let mut n_u = elems as u32;
        let mut args: [*mut c_void; 3] = [
            &mut src_ptr as *mut _ as *mut c_void,
            &mut dst_ptr as *mut _ as *mut c_void,
            &mut n_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `src_ptr` and `dst_ptr` cover at least `elems` u32 words.
        unsafe { self.k.copy_u32.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    /// Runs embedding + all transformer layers for `tokens` (`1..=max_batch`), leaving final hidden
    /// states in `self.scratch.hidden[0..batch, hidden_size]` and advancing `self.pos += batch`.
    /// When `record_verify` is true (`batch <= L3_VERIFY_CAP`), captures per-token KDA/CSA state
    /// checkpoints on GPU so [`commit_verified`](Ling3Ops::commit_verified) rolls back in O(1).
    fn forward_chunk_body(
        &mut self,
        tokens: &[u32],
        record_verify: bool,
        inject_dspark: bool,
    ) -> Result<(), ModelError> {
        self.forward_chunk_body_ext(tokens, None, record_verify, inject_dspark)
    }

    fn forward_chunk_body_ext(
        &mut self,
        tokens: &[u32],
        multimodal: Option<(&[f32], &[Ling3RopePos])>,
        record_verify: bool,
        inject_dspark: bool,
    ) -> Result<(), ModelError> {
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

        let record_any = record_verify && batch <= L3_VERIFY_CAP && multimodal.is_none();
        let t_ckpt0 = if self.profile { Some(std::time::Instant::now()) } else { None };
        if record_any {
            self.ensure_verify_ckpts()?;
            {
                let vc = self.verify_ckpts.as_mut().expect("allocated above");
                vc.pending_start_pos = self.pos;
                vc.pending_start_rope_pos = self.rope_pos;
                vc.pending_len = batch;
            }
            let can_graph_pre = !self.no_cuda_graphs && !self.dev.timing();
            let ran_pre_graph = if can_graph_pre {
                if let Some(exec) = self.verify_ckpts.as_ref().and_then(|vc| vc.pre_graph.as_ref()) {
                    self.dev.launch_graph(exec).map_err(cuda_err)?;
                    true
                } else {
                    self.dev.begin_capture().map_err(cuda_err)?;
                    false
                }
            } else {
                false
            };
            if !ran_pre_graph {
                let pre_res: Result<(), ModelError> = (|| {
                    let ratio = self.cfg.index_compress_ratio;
                    let idim = self.cfg.index_head_dim;
                    let tail_elems = ratio * idim;
                    let vc_ref = self.verify_ckpts.as_ref().expect("allocated above");
                    if self.local_head_count > 0 {
                        let rec_elems = self.local_head_count * self.cfg.head_dim * self.cfg.head_dim;
                        let conv_elems =
                            self.local_head_count * self.cfg.head_dim * (self.cfg.short_conv_kernel_size - 1);
                        for (k_idx, st) in self.kda_states.iter().enumerate() {
                            self.launch_copy_f32(st.recurrent.ptr(), vc_ref.kda_pre_rec[k_idx].ptr(), rec_elems)?;
                            for (which, src_conv) in [&st.q_conv, &st.k_conv, &st.v_conv].into_iter().enumerate() {
                                let dst = vc_ref.kda_pre_conv[k_idx].ptr() + (which * conv_elems * 4) as u64;
                                self.launch_copy_f32(src_conv.ptr(), dst, conv_elems)?;
                            }
                        }
                    }
                    for (c_idx, st) in self.csa_states.iter().enumerate() {
                        self.launch_copy_u32(st.raw_pos0.ptr(), vc_ref.csa_pre_pos0[c_idx].ptr(), 1)?;
                        self.launch_copy_u32(st.raw_rope0.ptr(), vc_ref.csa_pre_rope0[c_idx].ptr(), 3)?;
                        self.launch_copy_u32(st.raw_count.ptr(), vc_ref.csa_pre_count[c_idx].ptr(), 1)?;
                        self.launch_copy_f32(st.raw_wk.ptr(), vc_ref.csa_pre_wk[c_idx].ptr(), tail_elems)?;
                        self.launch_copy_f32(st.raw_wk_gate.ptr(), vc_ref.csa_pre_wk_gate[c_idx].ptr(), tail_elems)?;
                    }
                    Ok(())
                })();
                if can_graph_pre {
                    if let Err(e) = pre_res {
                        self.dev.abort_capture();
                        return Err(e);
                    }
                    let exec = self.dev.end_capture().map_err(cuda_err)?;
                    self.dev.launch_graph(&exec).map_err(cuda_err)?;
                    self.verify_ckpts.as_mut().expect("allocated above").pre_graph = Some(exec);
                } else {
                    pre_res?;
                }
            }
        } else if let Some(vc) = &mut self.verify_ckpts {
            vc.pending_len = 0;
        }
        if let Some(t) = t_ckpt0 {
            self.prof.ckpt_pre_ms += t.elapsed().as_secs_f64() * 1e3;
        }

        let start_pos = self.pos;
        let start_rope_pos = self.rope_pos;
        let h = self.cfg.hidden_size;
        let b_u = batch as u32;
        let pos_u = self.pos as u32;
        let mrope_hw_len = (self.cfg.mrope_section[1] + self.cfg.mrope_section[2]) as u32;

        self.dev.upload(&self.scratch.tok_ids.buf, u32_as_bytes(tokens)).map_err(cuda_err)?;
        {
            let mut ep = self.embed.ptr();
            let mut tp = self.scratch.tok_ids.ptr();
            let mut op = if self.world_size > 1 { self.scratch.attn_out.ptr() } else { self.scratch.hidden.ptr() };
            let mut h_u = h as u32;
            let mut vs_u = self.local_vocab_start as u32;
            let mut vc_u = self.local_vocab_count as u32;
            let mut args: [*mut c_void; 6] = [
                &mut ep as *mut _ as *mut c_void,
                &mut tp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut vs_u as *mut _ as *mut c_void,
                &mut vc_u as *mut _ as *mut c_void,
            ];
            // SAFETY: `embed` holds `[local_vocab_count, h]`, `tok_ids` holds `batch` validated IDs.
            unsafe { self.k.embed_lookup.launch((h_u.div_ceil(256), b_u, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }
        if self.world_size > 1 {
            // Vocab-sharded embeddings are BF16 and non-zero on strictly one rank per token, so
            // summing over `ar_bf16` is bit-exact while halving collective bytes and using Direct-MR.
            let elems = batch * h;
            let mut sp = self.scratch.attn_out.ptr();
            let mut bp = self.scratch.ar_bf16.ptr();
            let mut n_u = elems as u32;
            let mut cargs: [*mut c_void; 3] =
                [&mut sp as *mut _ as *mut c_void, &mut bp as *mut _ as *mut c_void, &mut n_u as *mut _ as *mut c_void];
            // SAFETY: `attn_out` holds `elems` F32 values and `ar_bf16` holds `elems` BF16 values.
            unsafe { self.k.f32_to_bf16_buf.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut cargs) }
                .map_err(cuda_err)?;
            self.dev.synchronize().map_err(cuda_err)?;
            self.comm.allreduce_sum_bf16(self.scratch.ar_bf16.as_u16_mut(elems))?;
            let mut hp = self.scratch.hidden.ptr();
            let mut uargs: [*mut c_void; 3] =
                [&mut bp as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void, &mut n_u as *mut _ as *mut c_void];
            // SAFETY: `ar_bf16` holds `elems` BF16 values and `hidden` holds `elems` F32 values.
            unsafe { self.k.bf16_to_f32_buf.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut uargs) }
                .map_err(cuda_err)?;
        }

        let mut rope_pos_3d_ptr: u64 = 0;
        let mut next_rope_pos = start_rope_pos.saturating_add(b_u);
        let _vis_buf_guard: Option<DevBuf<'d>> = if let Some((visual_embeds, rope_positions)) = multimodal {
            if rope_positions.len() != batch {
                return Err(ModelError::Format(format!(
                    "rope_positions len {} != batch {batch}",
                    rope_positions.len()
                )));
            }
            let mut flat_rope = Vec::with_capacity(batch * 3);
            let mut max_rp = start_rope_pos.saturating_sub(1);
            let mut has_rp = start_rope_pos > 0;
            for &[rt, rh, rw] in rope_positions {
                flat_rope.push(rt);
                flat_rope.push(rh);
                flat_rope.push(rw);
                let m = rt.max(rh).max(rw);
                if !has_rp || m > max_rp {
                    max_rp = m;
                    has_rp = true;
                }
            }
            if has_rp {
                next_rope_pos = max_rp.saturating_add(1);
            }
            self.dev.upload(&self.scratch.rope_pos_3d.buf, u32_as_bytes(&flat_rope)).map_err(cuda_err)?;
            rope_pos_3d_ptr = self.scratch.rope_pos_3d.ptr();

            if !visual_embeds.is_empty() {
                let img_id = self.cfg.image_token_id;
                let vid_id = self.cfg.video_token_id;
                let mut vis_idx = Vec::with_capacity(batch);
                let mut vcur = 0u32;
                for &tok in tokens {
                    if Some(tok) == img_id || Some(tok) == vid_id {
                        vis_idx.push(vcur);
                        vcur += 1;
                    } else {
                        vis_idx.push(u32::MAX);
                    }
                }
                if (vcur as usize) * h != visual_embeds.len() {
                    return Err(ModelError::Format(format!(
                        "visual placeholder count {vcur} * hidden {h} != visual_embeds len {}",
                        visual_embeds.len()
                    )));
                }
                let vis_dev = DevBuf::upload(self.dev, f32_as_bytes(visual_embeds))?;
                self.dev.upload(&self.scratch.vis_idx.buf, u32_as_bytes(&vis_idx)).map_err(cuda_err)?;
                let mut hp = self.scratch.hidden.ptr();
                let mut vp = vis_dev.ptr();
                let mut vip = self.scratch.vis_idx.ptr();
                let mut h_u = h as u32;
                let mut s_args: [*mut c_void; 4] = [
                    &mut hp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut vip as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `hidden` covers `[batch, h]`, `vis_dev` covers `[vcur, h]`, `vis_idx` covers `batch`.
                unsafe { self.k.scatter_visual_embeds.launch((h_u.div_ceil(256), b_u, 1), (256, 1, 1), &mut s_args) }
                    .map_err(cuda_err)?;
                Some(vis_dev)
            } else {
                None
            }
        } else {
            None
        };

        let n_layers = self.cfg.num_hidden_layers;
        if n_layers > 0 {
            self.launch_rmsnorm(&self.scratch.hidden, &self.layers[0].input_norm, &self.scratch.normed, h, batch)?;
        }
        let mut normed_fp8_ready = false;
        for l in 0..n_layers {
            let t_attn = if self.profile {
                self.dev.synchronize().map_err(cuda_err)?;
                Some(std::time::Instant::now())
            } else {
                None
            };
            let is_kda = matches!(self.layers[l].attn, DevAttn::Kda(_));
            let mut attn_ar_bf16_ready = false;
            let mut attn_ar_f32_ready = false;
            if is_kda {
                (attn_ar_bf16_ready, attn_ar_f32_ready) =
                    self.run_kda_attn_segment(l, batch, record_any, normed_fp8_ready)?;
            } else if let DevAttn::Csa(cw) = &self.layers[l].attn {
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
                let kv_mode = self.kv_quant.mode_u32();
                self.launch_linear_ptr_ext(
                    &cw.kv_a_proj,
                    self.scratch.normed.ptr(),
                    self.scratch.csa_kva.ptr(),
                    batch,
                    normed_fp8_ready,
                )?;
                {
                    let mut kvap = self.scratch.csa_kva.ptr();
                    let mut kvn = cw.kv_a_norm.ptr();
                    let mut kvcp = st.kv_cache.ptr();
                    let mut p_arg = pos_u;
                    let mut rp_base = start_rope_pos;
                    let mut rp3_ptr = rope_pos_3d_ptr;
                    let mut hw_arg = mrope_hw_len;
                    let mut kvl_u = kvlora as u32;
                    let mut rope_u = rope as u32;
                    let mut eps = self.cfg.rms_norm_eps;
                    let mut theta = self.cfg.rope_theta;
                    let mut km_u = kv_mode;
                    let mut args: [*mut c_void; 12] = [
                        &mut kvap as *mut _ as *mut c_void,
                        &mut kvn as *mut _ as *mut c_void,
                        &mut kvcp as *mut _ as *mut c_void,
                        &mut p_arg as *mut _ as *mut c_void,
                        &mut rp_base as *mut _ as *mut c_void,
                        &mut rp3_ptr as *mut _ as *mut c_void,
                        &mut hw_arg as *mut _ as *mut c_void,
                        &mut kvl_u as *mut _ as *mut c_void,
                        &mut rope_u as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut theta as *mut _ as *mut c_void,
                        &mut km_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `kv_cache` holds `max_seq` packed rows matching `kv_mode` and `pos + batch <= max_seq`.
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
                if record_any {
                    let c_idx = self.csa_idx_of_layer[l].unwrap();
                    let vc_ref = self.verify_ckpts.as_ref().expect("allocated");
                    self.launch_copy_f32(self.scratch.csa_wk.ptr(), vc_ref.csa_verify_wk[c_idx].ptr(), batch * idim)?;
                    self.launch_copy_f32(
                        self.scratch.csa_wk_gate.ptr(),
                        vc_ref.csa_verify_wk_gate[c_idx].ptr(),
                        batch * idim,
                    )?;
                }
                {
                    let mut wkp = self.scratch.csa_wk.ptr();
                    let mut wkgp = self.scratch.csa_wk_gate.ptr();
                    let mut ape = cw.idx_wk_gate_ape.ptr();
                    let mut knw = cw.idx_k_norm_w.ptr();
                    let mut knb = cw.idx_k_norm_b.ptr();
                    let mut rwk = st.raw_wk.ptr();
                    let mut rwkg = st.raw_wk_gate.ptr();
                    let mut rp0 = st.raw_pos0.ptr();
                    let mut rr0 = st.raw_rope0.ptr();
                    let mut rcnt = st.raw_count.ptr();
                    let mut pk = st.pooled_keys.ptr();
                    let mut p_arg = pos_u;
                    let mut rp_base = start_rope_pos;
                    let mut rp3_ptr = rope_pos_3d_ptr;
                    let mut hw_arg = mrope_hw_len;
                    let mut b_arg = b_u;
                    let mut r_u = ratio as u32;
                    let mut id_u = idim as u32;
                    let mut rot_u = rope as u32;
                    let mut eps = self.cfg.index_k_norm_eps;
                    let mut theta = self.cfg.rope_theta;
                    let mut km_u = kv_mode;
                    let mut args: [*mut c_void; 22] = [
                        &mut wkp as *mut _ as *mut c_void,
                        &mut wkgp as *mut _ as *mut c_void,
                        &mut ape as *mut _ as *mut c_void,
                        &mut knw as *mut _ as *mut c_void,
                        &mut knb as *mut _ as *mut c_void,
                        &mut rwk as *mut _ as *mut c_void,
                        &mut rwkg as *mut _ as *mut c_void,
                        &mut rp0 as *mut _ as *mut c_void,
                        &mut rr0 as *mut _ as *mut c_void,
                        &mut rcnt as *mut _ as *mut c_void,
                        &mut pk as *mut _ as *mut c_void,
                        &mut p_arg as *mut _ as *mut c_void,
                        &mut rp_base as *mut _ as *mut c_void,
                        &mut rp3_ptr as *mut _ as *mut c_void,
                        &mut hw_arg as *mut _ as *mut c_void,
                        &mut b_arg as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut id_u as *mut _ as *mut c_void,
                        &mut rot_u as *mut _ as *mut c_void,
                        &mut eps as *mut _ as *mut c_void,
                        &mut theta as *mut _ as *mut c_void,
                        &mut km_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: indexer buffers sized for `ratio`, `idim <= 128`, `max_blocks`, and `kv_mode`.
                    unsafe { self.k.csa_indexer_pool.launch((1, 1, 1), (128, 1, 1), &mut args) }.map_err(cuda_err)?;
                }

                if self.local_head_count == 0 {
                    self.launch_zero_f32(self.scratch.attn_out.ptr(), batch * h)?;
                } else {
                    let lnh = self.local_head_count;
                    self.launch_linear_ptr_ext(
                        &cw.q_a_proj,
                        self.scratch.normed.ptr(),
                        self.scratch.csa_qa.ptr(),
                        batch,
                        normed_fp8_ready,
                    )?;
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
                        let mut rp_base = start_rope_pos;
                        let mut rp3_ptr = rope_pos_3d_ptr;
                        let mut hw_arg = mrope_hw_len;
                        let mut nh_u = lnh as u32;
                        let mut nope_u = nope as u32;
                        let mut rope_u = rope as u32;
                        let mut kvl_u = kvlora as u32;
                        let mut theta = self.cfg.rope_theta;
                        if batch >= 16 && kvlora == 512 && nope == 128 && rope == 64 {
                            let mut b_arg = b_u;
                            let mut args: [*mut c_void; 9] = [
                                &mut qbp as *mut _ as *mut c_void,
                                &mut wkcp as *mut _ as *mut c_void,
                                &mut qarp as *mut _ as *mut c_void,
                                &mut rp_base as *mut _ as *mut c_void,
                                &mut rp3_ptr as *mut _ as *mut c_void,
                                &mut hw_arg as *mut _ as *mut c_void,
                                &mut nh_u as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut theta as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `kvlora=512, nope=128, rope=64` checked above; buffers cover `lnh` and `batch`.
                            unsafe {
                                self.k.csa_q_absorb_rope_tc_d512.launch(
                                    (nh_u, 8, b_u.div_ceil(64)),
                                    (128, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(cuda_err)?;
                        } else {
                            let mut args: [*mut c_void; 11] = [
                                &mut qbp as *mut _ as *mut c_void,
                                &mut wkcp as *mut _ as *mut c_void,
                                &mut qarp as *mut _ as *mut c_void,
                                &mut rp_base as *mut _ as *mut c_void,
                                &mut rp3_ptr as *mut _ as *mut c_void,
                                &mut hw_arg as *mut _ as *mut c_void,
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
                            let mut rp_base = start_rope_pos;
                            let mut rp3_ptr = rope_pos_3d_ptr;
                            let mut hw_arg = mrope_hw_len;
                            let mut inh_u = inh as u32;
                            let mut id_u = idim as u32;
                            let mut rot_u = rope as u32;
                            let mut theta = self.cfg.rope_theta;
                            let mut args: [*mut c_void; 8] = [
                                &mut iqp as *mut _ as *mut c_void,
                                &mut rp_base as *mut _ as *mut c_void,
                                &mut rp3_ptr as *mut _ as *mut c_void,
                                &mut hw_arg as *mut _ as *mut c_void,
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
                        for q0 in (0..batch).step_by(CSA_SCORE_TILE) {
                            let qb = (batch - q0).min(CSA_SCORE_TILE);
                            let qb_u = qb as u32;
                            let q_pos = pos_u + q0 as u32;
                            let active_blocks = ((self.pos + q0 + qb) / ratio).max(1) as u32;
                            {
                                let mut iqp = self.scratch.csa_iq.ptr() + (q0 * inh * idim * 4) as u64;
                                let mut iwp = self.scratch.csa_iw.ptr() + (q0 * inh * 4) as u64;
                                let mut pkp = st.pooled_keys.ptr();
                                let mut bsp = self.scratch.csa_blk_scores.ptr();
                                let mut p_arg = q_pos;
                                let mut r_u = ratio as u32;
                                let mut mb_u = self.scratch.max_blocks as u32;
                                let mut inh_u = inh as u32;
                                let mut id_u = idim as u32;
                                let mut km_u = kv_mode;
                                if inh == 32 && idim == 128 {
                                    let mut act_u = active_blocks;
                                    if (2..=16).contains(&qb) && active_blocks >= 256 {
                                        let mut qb_arg = qb_u;
                                        let mut args: [*mut c_void; 10] = [
                                            &mut iqp as *mut _ as *mut c_void,
                                            &mut iwp as *mut _ as *mut c_void,
                                            &mut pkp as *mut _ as *mut c_void,
                                            &mut bsp as *mut _ as *mut c_void,
                                            &mut p_arg as *mut _ as *mut c_void,
                                            &mut r_u as *mut _ as *mut c_void,
                                            &mut mb_u as *mut _ as *mut c_void,
                                            &mut act_u as *mut _ as *mut c_void,
                                            &mut qb_arg as *mut _ as *mut c_void,
                                            &mut km_u as *mut _ as *mut c_void,
                                        ];
                                        // SAFETY: `inh == 32, idim == 128, 2 <= qb <= 16`; `csa_blk_scores` holds `[CSA_SCORE_TILE.min(mb), max_blocks]`.
                                        unsafe {
                                            self.k.csa_indexer_score_blocks_tc_batch.launch(
                                                (active_blocks.div_ceil(256), 1, 1),
                                                (128, 1, 1),
                                                &mut args,
                                            )
                                        }
                                        .map_err(cuda_err)?;
                                    } else {
                                        let mut args: [*mut c_void; 9] = [
                                            &mut iqp as *mut _ as *mut c_void,
                                            &mut iwp as *mut _ as *mut c_void,
                                            &mut pkp as *mut _ as *mut c_void,
                                            &mut bsp as *mut _ as *mut c_void,
                                            &mut p_arg as *mut _ as *mut c_void,
                                            &mut r_u as *mut _ as *mut c_void,
                                            &mut mb_u as *mut _ as *mut c_void,
                                            &mut act_u as *mut _ as *mut c_void,
                                            &mut km_u as *mut _ as *mut c_void,
                                        ];
                                        // SAFETY: `inh == 32, idim == 128`; `csa_blk_scores` holds `[CSA_SCORE_TILE.min(mb), max_blocks]`.
                                        unsafe {
                                            self.k.csa_indexer_score_blocks_tc.launch(
                                                (active_blocks.div_ceil(256), qb_u, 1),
                                                (128, 1, 1),
                                                &mut args,
                                            )
                                        }
                                        .map_err(cuda_err)?;
                                    }
                                } else {
                                    let mut args: [*mut c_void; 10] = [
                                        &mut iqp as *mut _ as *mut c_void,
                                        &mut iwp as *mut _ as *mut c_void,
                                        &mut pkp as *mut _ as *mut c_void,
                                        &mut bsp as *mut _ as *mut c_void,
                                        &mut p_arg as *mut _ as *mut c_void,
                                        &mut r_u as *mut _ as *mut c_void,
                                        &mut mb_u as *mut _ as *mut c_void,
                                        &mut inh_u as *mut _ as *mut c_void,
                                        &mut id_u as *mut _ as *mut c_void,
                                        &mut km_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `csa_blk_scores` holds `[CSA_SCORE_TILE.min(mb), max_blocks]`.
                                    unsafe {
                                        self.k.csa_indexer_score_blocks.launch(
                                            (active_blocks.div_ceil(4), qb_u, 1),
                                            (128, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                            }
                            {
                                let mut bsp = self.scratch.csa_blk_scores.ptr();
                                let mut stp =
                                    self.scratch.csa_sel_toks.ptr() + (q0 * self.scratch.max_selected * 4) as u64;
                                let mut scp = self.scratch.csa_sel_counts.ptr() + (q0 * 4) as u64;
                                let mut p_arg = q_pos;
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
                                unsafe { self.k.csa_indexer_select_topk.launch((qb_u, 1, 1), (256, 1, 1), &mut args) }
                                    .map_err(cuda_err)?;
                            }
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
                        let mut km_u = kv_mode;
                        if batch >= 16 && kvlora == 512 && rope == 64 && vd == 128 {
                            let mut ctxp = self.scratch.csa_ctx_bf16.ptr();
                            let mut mla_args: [*mut c_void; 12] = [
                                &mut qarp as *mut _ as *mut c_void,
                                &mut kvcp as *mut _ as *mut c_void,
                                &mut ghp as *mut _ as *mut c_void,
                                &mut stp as *mut _ as *mut c_void,
                                &mut scp as *mut _ as *mut c_void,
                                &mut ctxp as *mut _ as *mut c_void,
                                &mut p_arg as *mut _ as *mut c_void,
                                &mut nh_u as *mut _ as *mut c_void,
                                &mut ms_u as *mut _ as *mut c_void,
                                &mut us_u as *mut _ as *mut c_void,
                                &mut scale as *mut _ as *mut c_void,
                                &mut km_u as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `kvlora=512, rope=64, vd=128`; `csa_ctx_bf16` aliases dead pre-MLA prefix.
                            unsafe {
                                self.k.csa_mla_ctx_tc_d512.launch_with_smem(
                                    (nh_u.div_ceil(32), b_u, 1),
                                    (256, 1, 1),
                                    L3_CSA_MLA_TC_SMEM,
                                    &mut mla_args,
                                )
                            }
                            .map_err(cuda_err)?;

                            let mut b_arg = b_u;
                            let mut wvc_args: [*mut c_void; 5] = [
                                &mut ctxp as *mut _ as *mut c_void,
                                &mut wvcp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut nh_u as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `csa_ctx_bf16`, `w_vc`, and `csa_y` cover `lnh`, `batch`, `512`, `128`.
                            unsafe {
                                self.k.csa_wvc_absorb_tc_d512.launch(
                                    (nh_u, 2, b_u.div_ceil(64)),
                                    (128, 1, 1),
                                    &mut wvc_args,
                                )
                            }
                            .map_err(cuda_err)?;
                        } else if kvlora == 512 && rope == 64 && vd == 128 {
                            let n_splits: usize = if batch <= 2 { 16 } else { 8 };
                            let max_sel_est =
                                if use_sparse != 0 { self.scratch.max_selected } else { self.pos + batch };
                            let part_ctx_bytes = (batch * lnh * n_splits * 512 * 4).next_multiple_of(256);
                            let part_ml_bytes = batch * lnh * n_splits * 2 * 4;
                            if max_sel_est >= 256 && part_ctx_bytes + part_ml_bytes <= self.scratch.csa_pre_bytes {
                                let mut pctx = self.scratch.csa_ctx_bf16.ptr();
                                let mut pml = pctx + part_ctx_bytes as u64;
                                let mut nsp_u = n_splits as u32;
                                let mut s1_args: [*mut c_void; 13] = [
                                    &mut qarp as *mut _ as *mut c_void,
                                    &mut kvcp as *mut _ as *mut c_void,
                                    &mut stp as *mut _ as *mut c_void,
                                    &mut scp as *mut _ as *mut c_void,
                                    &mut pctx as *mut _ as *mut c_void,
                                    &mut pml as *mut _ as *mut c_void,
                                    &mut p_arg as *mut _ as *mut c_void,
                                    &mut nh_u as *mut _ as *mut c_void,
                                    &mut ms_u as *mut _ as *mut c_void,
                                    &mut us_u as *mut _ as *mut c_void,
                                    &mut nsp_u as *mut _ as *mut c_void,
                                    &mut scale as *mut _ as *mut c_void,
                                    &mut km_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `part_ctx + part_ml` fits inside dead `csa_pre_bytes` prefix; `kvlora=512, rope=64, vd=128`.
                                unsafe {
                                    self.k.csa_mla_attn_gate_d512_splitk_s1.launch(
                                        (nh_u.div_ceil(8), b_u, nsp_u),
                                        (256, 1, 1),
                                        &mut s1_args,
                                    )
                                }
                                .map_err(cuda_err)?;

                                let mut s2_args: [*mut c_void; 7] = [
                                    &mut pctx as *mut _ as *mut c_void,
                                    &mut pml as *mut _ as *mut c_void,
                                    &mut wvcp as *mut _ as *mut c_void,
                                    &mut ghp as *mut _ as *mut c_void,
                                    &mut op as *mut _ as *mut c_void,
                                    &mut nh_u as *mut _ as *mut c_void,
                                    &mut nsp_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: reduces `n_splits <= 16` partials and absorbs `w_vc[lnh, 512, 128]` into `csa_y`.
                                unsafe {
                                    self.k.mla_splitk_reduce_wvc_d512.launch((nh_u, b_u, 1), (128, 1, 1), &mut s2_args)
                                }
                                .map_err(cuda_err)?;
                            } else {
                                let mut args: [*mut c_void; 13] = [
                                    &mut qarp as *mut _ as *mut c_void,
                                    &mut kvcp as *mut _ as *mut c_void,
                                    &mut wvcp as *mut _ as *mut c_void,
                                    &mut ghp as *mut _ as *mut c_void,
                                    &mut stp as *mut _ as *mut c_void,
                                    &mut scp as *mut _ as *mut c_void,
                                    &mut op as *mut _ as *mut c_void,
                                    &mut p_arg as *mut _ as *mut c_void,
                                    &mut nh_u as *mut _ as *mut c_void,
                                    &mut ms_u as *mut _ as *mut c_void,
                                    &mut us_u as *mut _ as *mut c_void,
                                    &mut scale as *mut _ as *mut c_void,
                                    &mut km_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: 8-head shared-KV MLA requires `kvlora=512, rope=64, vd=128` (checked above).
                                unsafe {
                                    self.k.csa_mla_attn_gate_d512.launch(
                                        (nh_u.div_ceil(8), b_u, 1),
                                        (256, 1, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }
                        } else {
                            let mut args: [*mut c_void; 16] = [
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
                                &mut km_u as *mut _ as *mut c_void,
                            ];
                            // SAFETY: all CSA buffers sized for `lnh`, `batch`, `max_seq`, and `kv_mode`.
                            unsafe { self.k.csa_mla_attn_gate.launch((nh_u, b_u, 1), (128, 1, 1), &mut args) }
                                .map_err(cuda_err)?;
                        }
                    }
                    attn_ar_bf16_ready = self.launch_linear_ptr_to_bf16_if_tc(
                        cw.dense.as_ref().unwrap(),
                        self.scratch.csa_y.ptr(),
                        self.scratch.attn_out.ptr(),
                        self.scratch.ar_bf16.ptr(),
                        batch,
                    )?;
                }
            }

            if let Some(t) = t_attn {
                self.dev.synchronize().map_err(cuda_err)?;
                let ms = t.elapsed().as_secs_f64() * 1e3;
                if is_kda {
                    self.prof.kda_ms += ms;
                } else {
                    self.prof.csa_ms += ms;
                }
            }
            // Zero-copy TP AllReduce for attention output + fused residual add + post-attention RMSNorm.
            let t_ar1 = if self.profile { Some(std::time::Instant::now()) } else { None };
            let post_norm_ptr = self.layers[l].post_attn_norm.ptr();
            let mlp_fp8_ready = self.allreduce_and_add_residual_norm(
                true,
                Some(post_norm_ptr),
                batch,
                attn_ar_bf16_ready,
                attn_ar_f32_ready,
            )?;
            if let Some(t) = t_ar1 {
                self.dev.synchronize().map_err(cuda_err)?;
                self.prof.allreduce_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            let t_mlp = if self.profile { Some(std::time::Instant::now()) } else { None };
            let mlp_ar_f32_ready = self.run_mlp_segment(l, batch, mlp_fp8_ready)?;
            if let Some(t) = t_mlp {
                self.dev.synchronize().map_err(cuda_err)?;
                self.prof.mlp_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // Combined zero-copy TP+EP AllReduce for MLP output + fused residual add (+ next layer input RMSNorm).
            let t_ar2 = if self.profile { Some(std::time::Instant::now()) } else { None };
            let next_in_norm = if l + 1 < n_layers { Some(self.layers[l + 1].input_norm.ptr()) } else { None };
            normed_fp8_ready =
                self.allreduce_and_add_residual_norm(false, next_in_norm, batch, false, mlp_ar_f32_ready)?;
            if let Some(t) = t_ar2 {
                self.dev.synchronize().map_err(cuda_err)?;
                self.prof.allreduce_ms += t.elapsed().as_secs_f64() * 1e3;
            }

            // Capture residual-added target hidden states for DSpark KV injection if needed.
            if inject_dspark || record_any {
                if let Some(ds) = self.dspark.as_mut() {
                    let cap_skip = batch.saturating_sub(ds.ctx_cap);
                    let cap_batch = batch - cap_skip;
                    ds.target_ctx_skip = cap_skip;
                    let n_slots = ds.cfg.target_layer_ids.len() as u32;
                    for (slot, &tid) in ds.cfg.target_layer_ids.iter().enumerate() {
                        if l == tid {
                            let mut hp = self.scratch.hidden.ptr() + (cap_skip * h * 4) as u64;
                            let mut dp = ds.target_ctx.ptr();
                            let mut b_arg = cap_batch as u32;
                            let mut h_arg = h as u32;
                            let mut ns_arg = n_slots;
                            let mut s_arg = slot as u32;
                            let mut args: [*mut c_void; 6] = [
                                &mut hp as *mut _ as *mut c_void,
                                &mut dp as *mut _ as *mut c_void,
                                &mut b_arg as *mut _ as *mut c_void,
                                &mut h_arg as *mut _ as *mut c_void,
                                &mut ns_arg as *mut _ as *mut c_void,
                                &mut s_arg as *mut _ as *mut c_void,
                            ];
                            let total = (cap_batch * h) as u32;
                            // SAFETY: `hidden[cap_skip..]` covers `[cap_batch, h]` and `target_ctx` covers `[ctx_cap, n_slots * h]`.
                            unsafe {
                                self.k.dspark_copy_target_hidden.launch(
                                    (total.div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(cuda_err)?;
                        }
                    }
                }
            }
        }

        self.pos += batch;
        self.rope_pos = next_rope_pos;
        if _vis_buf_guard.is_some() {
            // Ensure scatter kernel has finished reading `vis_dev` before dropping it.
            self.dev.synchronize().map_err(cuda_err)?;
        }
        if inject_dspark && self.dspark.is_some() {
            let t_inj = if self.profile {
                self.dev.synchronize().map_err(cuda_err)?;
                Some(std::time::Instant::now())
            } else {
                None
            };
            self.dspark_inject_from_ctx(start_pos, batch)?;
            if let Some(t) = t_inj {
                self.dev.synchronize().map_err(cuda_err)?;
                self.prof.dspark_inject_ms += t.elapsed().as_secs_f64() * 1e3;
            }
        } else if !record_any {
            if let Some(ds) = &mut self.dspark {
                ds.pos = self.pos;
            }
        }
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
        let can_graph = (!last_only || batch == 1) && self.use_graphs_for(if last_only { 1 } else { batch });
        let lm_rows = if last_only { 1 } else { batch };
        if can_graph {
            if let Some(exec) = self.segment_graphs.get(&lm_rows).and_then(|s| s.lm_head_greedy.as_ref()) {
                self.dev.launch_graph(exec).map_err(cuda_err)?;
            } else {
                self.dev.begin_capture().map_err(cuda_err)?;
                let cap_res = (|| -> Result<(), ModelError> {
                    let _ = self.launch_lm_head_rows(last_only, batch)?;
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
                    unsafe { self.k.argmax_f32.launch((lm_rows as u32, 1, 1), (256, 1, 1), &mut args) }
                        .map_err(cuda_err)
                })();
                if let Err(e) = cap_res {
                    self.dev.abort_capture();
                    return Err(e);
                }
                let exec = self.dev.end_capture().map_err(cuda_err)?;
                self.dev.launch_graph(&exec).map_err(cuda_err)?;
                let n_kda = self.kda_states.len();
                let n_layers = self.layers.len();
                self.segment_graphs
                    .entry(lm_rows)
                    .or_insert_with(|| SegmentGraphSet::new(n_kda, n_layers))
                    .lm_head_greedy = Some(exec);
            }
        } else {
            let _ = self.launch_lm_head_rows(last_only, batch)?;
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
        }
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
        self.forward_chunk_body(tokens, need_all_logits, !need_all_logits)?;
        if !need_logits_last && !need_all_logits {
            return Ok(Vec::new());
        }
        let lm_rows = self.launch_lm_head_rows(!need_all_logits, tokens.len())?;
        self.download_full_logits_rows(lm_rows)
    }

    /// Attaches an official `Ling-3.3-flash-dspark` drafter directory to this `Ling3Cuda` rank,
    /// sharded `TP=world_size` (heads, shared expert, `markov_w2`) and `EP=world_size` (routed experts).
    /// Routed experts stay in BF16 (`Native`); call [`attach_dspark_with_quant`](Self::attach_dspark_with_quant)
    /// with `Ling3ExpertQuant::Nvfp4` to quantize DSpark's 128 routed experts on-load (~3x smaller and faster).
    pub fn attach_dspark(&mut self, dspark_dir: &Path) -> Result<(), ModelError> {
        self.attach_dspark_with_quant(dspark_dir, Ling3ExpertQuant::Native)
    }

    /// Attaches an official `Ling-3.3-flash-dspark` drafter directory with optional on-load GPU
    /// quantization (`Nvfp4` or `Native` BF16) of its routed MoE experts.
    pub fn attach_dspark_with_quant(
        &mut self,
        dspark_dir: &Path,
        expert_quant: Ling3ExpertQuant,
    ) -> Result<(), ModelError> {
        let ds_cfg = load_dspark_config(dspark_dir, &self.cfg)?;
        let w = Weights::open_dir(dspark_dir)?;
        validate_dspark_weights(&ds_cfg, &w)?;

        let h = ds_cfg.hidden_size;
        let nh = ds_cfg.num_attention_heads;
        let ql = ds_cfg.q_lora_rank;
        let kvl = ds_cfg.kv_lora_rank;
        let nope = ds_cfg.qk_nope_head_dim;
        let qkd = ds_cfg.qk_head_dim();
        let vd = ds_cfg.v_head_dim;
        let kv_dim = ds_cfg.kv_cache_dim();
        let ei = ds_cfg.moe_intermediate_size;
        let shi = ds_cfg.moe_shared_expert_intermediate_size;
        let mr = ds_cfg.markov_rank;

        let (head_start, local_nh) = head_partition(&self.cfg, self.rank, self.world_size);
        let expert_interleaved = self.world_size > 1;
        let local_exp_ids = expert_ids_for_rank(ds_cfg.num_experts, self.rank, self.world_size, expert_interleaved);
        let (local_exp_start, local_exp_count) = if expert_interleaved {
            (0, local_exp_ids.len())
        } else {
            balanced_partition(ds_cfg.num_experts, self.rank, self.world_size)
        };
        let (sh_start, local_sh) = balanced_partition(shi, self.rank, self.world_size);

        let dev = self.dev;
        let target_proj = DevBuf::upload(dev, w.bytes("dspark.target_proj.weight")?)?;
        let target_norm = DevBuf::upload(dev, w.bytes("dspark.target_norm.weight")?)?;
        let final_norm = DevBuf::upload(dev, w.bytes("dspark.final_layernorm.weight")?)?;

        let mw1_raw = w.bytes("dspark.markov_head.markov_w1.weight")?;
        let markov_w1 = DevBuf::upload(dev, mw1_raw)?;
        let markov_w1_host: Vec<u16> = mw1_raw.as_chunks::<2>().0.iter().map(|&c| u16::from_le_bytes(c)).collect();

        let mw2_raw = w.bytes("dspark.markov_head.markov_w2.weight")?;
        let v_row_bytes = mr * 2;
        let markov_w2_local = DevBuf::upload(
            dev,
            &mw2_raw
                [self.local_vocab_start * v_row_bytes..(self.local_vocab_start + self.local_vocab_count) * v_row_bytes],
        )?;

        let conf_proj_raw = w.bytes("dspark.confidence_head.proj.weight")?;
        let confidence_proj: Vec<f32> =
            conf_proj_raw.as_chunks::<2>().0.iter().map(|&c| dluth_core::bf16_to_f32(u16::from_le_bytes(c))).collect();
        let conf_bias_raw = w.bytes("dspark.confidence_head.proj.bias")?;
        let confidence_bias = dluth_core::bf16_to_f32(u16::from_le_bytes([conf_bias_raw[0], conf_bias_raw[1]]));

        let mut layers = Vec::with_capacity(ds_cfg.num_hidden_layers);
        for l in 0..ds_cfg.num_hidden_layers {
            let p = format!("dspark.layers.{l}");
            let ap = format!("{p}.attention");
            let mp = format!("{p}.mlp");

            let input_norm = DevBuf::upload(dev, w.bytes(&format!("{p}.input_layernorm.weight"))?)?;
            let post_attn_norm = DevBuf::upload(dev, w.bytes(&format!("{p}.post_attention_layernorm.weight"))?)?;
            let q_a_proj = DevBuf::upload(dev, w.bytes(&format!("{ap}.q_a_proj.weight"))?)?;
            let q_a_norm = DevBuf::upload(dev, w.bytes(&format!("{ap}.q_a_layernorm.weight"))?)?;
            let kv_a_proj = DevBuf::upload(dev, w.bytes(&format!("{ap}.kv_a_proj_with_mqa.weight"))?)?;
            let kv_a_norm = DevBuf::upload(dev, w.bytes(&format!("{ap}.kv_a_layernorm.weight"))?)?;

            let (q_b_proj, w_kc, w_vc, g_proj, dense) = if local_nh > 0 {
                let qb_raw = w.bytes(&format!("{ap}.q_b_proj.weight"))?;
                let qb_row_b = ql * 2;
                let qb = DevBuf::upload(
                    dev,
                    &qb_raw[head_start * qkd * qb_row_b..(head_start + local_nh) * qkd * qb_row_b],
                )?;

                // Extract local heads' absorbed `w_kc [local_nh, nope, kvl]` and `w_vc [local_nh, kvl, vd]` BF16.
                let kvb_raw = w.bytes(&format!("{ap}.kv_b_proj.weight"))?;
                let mut wkc_bytes = vec![0u8; local_nh * nope * kvl * 2];
                let mut wvc_bytes = vec![0u8; local_nh * kvl * vd * 2];
                for hi in 0..local_nh {
                    let g_hi = head_start + hi;
                    let row_base = g_hi * (nope + vd);
                    let src_kc = &kvb_raw[row_base * kvl * 2..(row_base + nope) * kvl * 2];
                    wkc_bytes[hi * nope * kvl * 2..(hi + 1) * nope * kvl * 2].copy_from_slice(src_kc);
                    for v in 0..vd {
                        let src_row = &kvb_raw[(row_base + nope + v) * kvl * 2..(row_base + nope + v + 1) * kvl * 2];
                        for c in 0..kvl {
                            let dst_off = ((hi * kvl + c) * vd + v) * 2;
                            wvc_bytes[dst_off..dst_off + 2].copy_from_slice(&src_row[c * 2..c * 2 + 2]);
                        }
                    }
                }
                let wkc = DevBuf::upload(dev, &wkc_bytes)?;
                let wvc = DevBuf::upload(dev, &wvc_bytes)?;

                let gp_raw = w.bytes(&format!("{ap}.g_proj.weight"))?;
                let gp = DevBuf::upload(dev, &gp_raw[head_start * h * 2..(head_start + local_nh) * h * 2])?;

                // Column-slice `dense [h, nh * vd]` -> `[h, local_nh * vd]`.
                let d_raw = w.bytes(&format!("{ap}.dense.weight"))?;
                let total_cols = nh * vd;
                let local_cols = local_nh * vd;
                let col_start = head_start * vd;
                let mut d_sliced = Vec::with_capacity(h * local_cols * 2);
                for r in 0..h {
                    let row = &d_raw[r * total_cols * 2..(r + 1) * total_cols * 2];
                    d_sliced.extend_from_slice(&row[col_start * 2..(col_start + local_cols) * 2]);
                }
                let dn = DevBuf::upload(dev, &d_sliced)?;
                (Some(qb), Some(wkc), Some(wvc), Some(gp), Some(dn))
            } else {
                (None, None, None, None, None)
            };

            let router_w = DevBuf::upload(dev, w.bytes(&format!("{mp}.gate.weight"))?)?;
            let router_bias = DevBuf::upload(dev, w.bytes(&format!("{mp}.gate.expert_bias"))?)?;

            let (shared_gate, shared_up, shared_down) = if local_sh > 0 {
                let sg_raw = w.bytes(&format!("{mp}.shared_experts.gate_proj.weight"))?;
                let su_raw = w.bytes(&format!("{mp}.shared_experts.up_proj.weight"))?;
                let sd_raw = w.bytes(&format!("{mp}.shared_experts.down_proj.weight"))?;
                let sg = DevBuf::upload(dev, &sg_raw[sh_start * h * 2..(sh_start + local_sh) * h * 2])?;
                let su = DevBuf::upload(dev, &su_raw[sh_start * h * 2..(sh_start + local_sh) * h * 2])?;
                let mut sd_sliced = Vec::with_capacity(h * local_sh * 2);
                for r in 0..h {
                    let row = &sd_raw[r * shi * 2..(r + 1) * shi * 2];
                    sd_sliced.extend_from_slice(&row[sh_start * 2..(sh_start + local_sh) * 2]);
                }
                let sd = DevBuf::upload(dev, &sd_sliced)?;
                (Some(sg), Some(su), Some(sd))
            } else {
                (None, None, None)
            };

            let routed = if local_exp_count > 0 {
                if expert_quant == Ling3ExpertQuant::Nvfp4 && h.is_multiple_of(16) && ei.is_multiple_of(16) {
                    // Stream one BF16 expert (~10 MiB) at a time through the GPU NVFP4 quantizer
                    // so unified memory never spikes with multi-GiB host staging vectors.
                    let stage_w = DevBuf::alloc(dev, ei * h * 2)?;
                    let g_codes = DevBuf::alloc(dev, local_exp_count * ei * (h / 2))?;
                    let g_scales = DevBuf::alloc(dev, local_exp_count * ei * (h / 16))?;
                    let g_factors = DevBuf::alloc(dev, local_exp_count * 4)?;
                    let u_codes = DevBuf::alloc(dev, local_exp_count * ei * (h / 2))?;
                    let u_scales = DevBuf::alloc(dev, local_exp_count * ei * (h / 16))?;
                    let u_factors = DevBuf::alloc(dev, local_exp_count * 4)?;
                    let d_codes = DevBuf::alloc(dev, local_exp_count * h * (ei / 2))?;
                    let d_scales = DevBuf::alloc(dev, local_exp_count * h * (ei / 16))?;
                    let d_factors = DevBuf::alloc(dev, local_exp_count * 4)?;

                    let quant_one = |name: &str,
                                     rows: usize,
                                     cols: usize,
                                     dst_c: &DevBuf<'d>,
                                     dst_s: &DevBuf<'d>,
                                     dst_f: &DevBuf<'d>,
                                     le: usize|
                     -> Result<(), ModelError> {
                        dev.upload(&stage_w.buf, w.bytes(name)?).map_err(cuda_err)?;
                        let mut wp = stage_w.ptr();
                        let mut fptr = dst_f.ptr() + (le * 4) as u64;
                        let mut r_u = rows as u32;
                        let mut c_u = cols as u32;
                        let mut args_f: [*mut c_void; 4] = [
                            &mut wp as *mut _ as *mut c_void,
                            &mut fptr as *mut _ as *mut c_void,
                            &mut r_u as *mut _ as *mut c_void,
                            &mut c_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `stage_w` holds `rows * cols` BF16 elements and `fptr` points to slot `le`.
                        unsafe { self.k.quant_bf16_nvfp4_factor.launch((1, 1, 1), (256, 1, 1), &mut args_f) }
                            .map_err(cuda_err)?;

                        let mut cptr = dst_c.ptr() + (le * rows * (cols / 2)) as u64;
                        let mut sptr = dst_s.ptr() + (le * rows * (cols / 16)) as u64;
                        let nblocks = (rows * (cols / 16)) as u32;
                        let mut args_q: [*mut c_void; 6] = [
                            &mut wp as *mut _ as *mut c_void,
                            &mut fptr as *mut _ as *mut c_void,
                            &mut cptr as *mut _ as *mut c_void,
                            &mut sptr as *mut _ as *mut c_void,
                            &mut r_u as *mut _ as *mut c_void,
                            &mut c_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `cptr` and `sptr` cover expert `le`'s NVFP4 codes and E4M3 scales.
                        unsafe {
                            self.k.quant_bf16_to_nvfp4.launch((nblocks.div_ceil(256), 1, 1), (256, 1, 1), &mut args_q)
                        }
                        .map_err(cuda_err)
                    };

                    for (le, &e) in local_exp_ids.iter().enumerate() {
                        let ep = format!("{mp}.experts.{e}");
                        quant_one(&format!("{ep}.gate_proj.weight"), ei, h, &g_codes, &g_scales, &g_factors, le)?;
                        quant_one(&format!("{ep}.up_proj.weight"), ei, h, &u_codes, &u_scales, &u_factors, le)?;
                        quant_one(&format!("{ep}.down_proj.weight"), h, ei, &d_codes, &d_scales, &d_factors, le)?;
                    }
                    dev.synchronize().map_err(cuda_err)?;
                    Some(DevRoutedExperts::Nvfp4 {
                        gate_codes: g_codes,
                        gate_scales: g_scales,
                        gate_factors: g_factors,
                        up_codes: u_codes,
                        up_scales: u_scales,
                        up_factors: u_factors,
                        down_codes: d_codes,
                        down_scales: d_scales,
                        down_factors: d_factors,
                    })
                } else {
                    let mut g_all = Vec::with_capacity(local_exp_count * ei * h * 2);
                    let mut u_all = Vec::with_capacity(local_exp_count * ei * h * 2);
                    let mut d_all = Vec::with_capacity(local_exp_count * h * ei * 2);
                    for &e in &local_exp_ids {
                        let ep = format!("{mp}.experts.{e}");
                        g_all.extend_from_slice(w.bytes(&format!("{ep}.gate_proj.weight"))?);
                        u_all.extend_from_slice(w.bytes(&format!("{ep}.up_proj.weight"))?);
                        d_all.extend_from_slice(w.bytes(&format!("{ep}.down_proj.weight"))?);
                    }
                    Some(DevRoutedExperts::Bf16 {
                        gate_w: DevBuf::upload(dev, &g_all)?,
                        up_w: DevBuf::upload(dev, &u_all)?,
                        down_w: DevBuf::upload(dev, &d_all)?,
                    })
                }
            } else {
                None
            };

            let swa_kv_cache = DevBuf::alloc_zeroed(dev, ds_cfg.swa_window_size * kv_dim * 4)?;
            layers.push(DevDsparkLayer {
                input_norm,
                post_attn_norm,
                q_a_proj,
                q_a_norm,
                q_b_proj,
                kv_a_proj,
                kv_a_norm,
                w_kc,
                w_vc,
                g_proj,
                dense,
                router_w,
                router_bias,
                shared_inter: local_sh,
                shared_gate,
                shared_up,
                shared_down,
                routed,
                swa_kv_cache,
            });
        }
        // Unmap the 12.86 GB safetensors file immediately before allocating GPU scratch buffers.
        drop(w);

        // Precompute the constant `mask_token_id` embedding once so every draft call only embeds
        // and AllReduces the single `last_token` row (`4096` floats instead of `block * 4096`).
        let mask_embed = DevBuf::alloc(dev, h * 4)?;
        {
            let mask_tok = [ds_cfg.mask_token_id];
            dev.upload(&self.scratch.tok_ids.buf, u32_as_bytes(&mask_tok)).map_err(cuda_err)?;
            let mut ep = self.embed.ptr();
            let mut tp = self.scratch.tok_ids.ptr();
            let mut op = if self.world_size > 1 { self.scratch.ar_f32.ptr() } else { mask_embed.ptr() };
            let mut h_u = h as u32;
            let mut vs_u = self.local_vocab_start as u32;
            let mut vc_u = self.local_vocab_count as u32;
            let mut args: [*mut c_void; 6] = [
                &mut ep as *mut _ as *mut c_void,
                &mut tp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut vs_u as *mut _ as *mut c_void,
                &mut vc_u as *mut _ as *mut c_void,
            ];
            // SAFETY: `embed` holds `[local_vocab_count, h]`, `tok_ids` holds 1 valid token ID.
            unsafe { self.k.embed_lookup.launch((h_u.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
            if self.world_size > 1 {
                dev.synchronize().map_err(cuda_err)?;
                self.comm.allreduce_sum_f32(self.scratch.ar_f32.as_f32_mut(h))?;
                self.launch_copy_f32(self.scratch.ar_f32.ptr(), mask_embed.ptr(), h)?;
            }
            dev.synchronize().map_err(cuda_err)?;
        }

        let mb = self.scratch.max_batch;
        let ctx_cap = mb.min(ds_cfg.swa_window_size.max(L3_GRAPH_MAX_BATCH).max(1));
        let blk = ds_cfg.block_size;
        let n_tids = ds_cfg.target_layer_ids.len();
        let n_ds_layers = layers.len();
        self.dspark = Some(DevDspark {
            cfg: ds_cfg,
            pos: 0,
            local_nh,
            local_exp_start,
            local_exp_count,
            expert_interleaved,
            target_proj,
            target_norm,
            final_norm,
            markov_w1,
            markov_w1_host,
            markov_w2_local,
            confidence_proj,
            confidence_bias,
            layers,
            ctx_cap,
            target_ctx_skip: 0,
            target_ctx: DevBuf::alloc(dev, ctx_cap * n_tids * h * 4)?,
            ctx_proj: DevBuf::alloc(dev, ctx_cap * h * 4)?,
            ctx_normed: DevBuf::alloc(dev, ctx_cap * h * 4)?,
            ctx_kva: DevBuf::alloc(dev, ctx_cap * kv_dim * 4)?,
            tok_ids: DevBuf::alloc(dev, blk * 4)?,
            mask_embed,
            hidden: DevBuf::alloc(dev, blk * h * 4)?,
            normed: DevBuf::alloc(dev, blk * h * 4)?,
            attn_out: DevBuf::alloc(dev, blk * h * 4)?,
            mlp_out: DevBuf::alloc(dev, blk * h * 4)?,
            draft_kv: DevBuf::alloc(dev, blk * kv_dim * 4)?,
            qa: DevBuf::alloc(dev, blk * ql * 4)?,
            qlora: DevBuf::alloc(dev, blk * ql * 4)?,
            qb: DevBuf::alloc(dev, blk * local_nh.max(1) * qkd * 4)?,
            q_abs_rot: DevBuf::alloc(dev, blk * local_nh.max(1) * kv_dim * 4)?,
            g_head: DevBuf::alloc(dev, blk * local_nh.max(1) * 4)?,
            attn_y: DevBuf::alloc(dev, blk * local_nh.max(1) * vd * 4)?,
            shared_act: DevBuf::alloc(dev, blk * local_sh.max(1) * 4)?,
            shared_up: DevBuf::alloc(dev, blk * local_sh.max(1) * 4)?,
            router_logits: DevBuf::alloc(dev, blk * 512 * 4)?,
            expert_ids: DevBuf::alloc(dev, blk * 16 * 4)?,
            expert_weights: DevBuf::alloc(dev, blk * 16 * 4)?,
            moe_act: DevBuf::alloc(dev, blk * 16 * ei * 4)?,
            base_logits_local: DevBuf::alloc(dev, blk * self.local_vocab_count.max(1) * 4)?,
            attn_proj_graphs: (0..n_ds_layers).map(|_| None).collect(),
            mlp_graphs: (0..n_ds_layers).map(|_| None).collect(),
        });
        // Pre-allocate O(1) GPU verify checkpoints now so the first DSpark verify round never
        // pays lazy `cuMemAlloc` latency.
        self.ensure_verify_ckpts()?;
        if self.world_size > 1 {
            self.comm.barrier()?;
        }
        Ok(())
    }

    fn dspark_inject_from_ctx(&mut self, start_pos: usize, count: usize) -> Result<(), ModelError> {
        if count == 0 {
            return Ok(());
        }
        let Some(ds) = self.dspark.as_mut() else {
            return Ok(());
        };
        let h = ds.cfg.hidden_size;
        let in_dim = ds.cfg.target_layer_ids.len() * h;
        let kvl = ds.cfg.kv_lora_rank;
        let rope = ds.cfg.qk_rope_head_dim;
        let kv_dim = kvl + rope;
        let swa_win_usize = ds.cfg.swa_window_size;
        let swa_win = swa_win_usize as u32;
        let eps = ds.cfg.rms_norm_eps;
        let theta = ds.cfg.rope_theta;

        // Only the last `min(count, swa_window_size)` tokens survive in the SWA ring buffer.
        // Slicing to that tail guarantees every block maps to a unique `pos % swa_window_size`
        // slot, preventing parallel write-after-write races when `count > swa_window_size`.
        let skip = count.saturating_sub(swa_win_usize);
        let inject_count = count - skip;
        let inject_start = start_pos + skip;
        debug_assert!(skip >= ds.target_ctx_skip);
        let rel_skip = skip.saturating_sub(ds.target_ctx_skip);
        let target_src_ptr = ds.target_ctx.ptr() + (rel_skip * in_dim * 4) as u64;

        // 1. Project concatenated target hidden states `[inject_count, n_slots * h]` -> `[inject_count, h]` + RMSNorm.
        {
            let mut wp = ds.target_proj.ptr();
            let mut xp = target_src_ptr;
            let mut op = ds.ctx_proj.ptr();
            let mut r_u = h as u32;
            let mut c_u = in_dim as u32;
            if inject_count >= 16 && h.is_multiple_of(64) && in_dim.is_multiple_of(32) {
                let mut b_u = inject_count as u32;
                let mut args: [*mut c_void; 6] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut c_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `target_proj`, `target_src_ptr`, `ctx_proj` match `[h, in_dim]` and `inject_count`.
                unsafe { self.k.bf16_tc_gemm_64x64.launch((r_u / 64, b_u.div_ceil(64), 1), (128, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            } else if inject_count >= 2 && in_dim.is_multiple_of(8) {
                let mut b_u = inject_count as u32;
                let mut args: [*mut c_void; 6] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut c_u as *mut _ as *mut c_void,
                    &mut b_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `target_proj`, `target_src_ptr`, `ctx_proj` match `[h, in_dim]` and `inject_count`.
                unsafe { self.k.bf16_gemm_tile8.launch((r_u.div_ceil(8), b_u.div_ceil(8), 1), (128, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            } else {
                let mut args: [*mut c_void; 5] = [
                    &mut wp as *mut _ as *mut c_void,
                    &mut xp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut c_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `target_proj`, `target_src_ptr`, `ctx_proj` match `[h, in_dim]` and `inject_count`.
                unsafe { self.k.bf16_matvec.launch((r_u.div_ceil(4), inject_count as u32, 1), (128, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
        }
        {
            let mut xp = ds.ctx_proj.ptr();
            let mut wp = ds.target_norm.ptr();
            let mut op = ds.ctx_normed.ptr();
            let mut d_u = h as u32;
            let mut eps_a = eps;
            let mut args: [*mut c_void; 5] = [
                &mut xp as *mut _ as *mut c_void,
                &mut wp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut d_u as *mut _ as *mut c_void,
                &mut eps_a as *mut _ as *mut c_void,
            ];
            // SAFETY: `ctx_proj`, `target_norm`, `ctx_normed` cover `[inject_count, h]`.
            unsafe { self.k.rmsnorm.launch((inject_count as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
        }

        // 2. For each draft layer, compute `kv_a_proj_with_mqa` + norm + interleaved RoPE into SWA ring buffer.
        for layer in &ds.layers {
            {
                let mut wp = layer.kv_a_proj.ptr();
                let mut xp = ds.ctx_normed.ptr();
                let mut op = ds.ctx_kva.ptr();
                let mut r_u = kv_dim as u32;
                let mut c_u = h as u32;
                if inject_count >= 16 && kv_dim.is_multiple_of(64) && h.is_multiple_of(32) {
                    let mut b_u = inject_count as u32;
                    let mut args: [*mut c_void; 6] = [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut c_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `kv_a_proj`, `ctx_normed`, `ctx_kva` match `[kv_dim, h]` and `inject_count`.
                    unsafe {
                        self.k.bf16_tc_gemm_64x64.launch((r_u / 64, b_u.div_ceil(64), 1), (128, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)?;
                } else if inject_count >= 2 && h.is_multiple_of(8) {
                    let mut b_u = inject_count as u32;
                    let mut args: [*mut c_void; 6] = [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut c_u as *mut _ as *mut c_void,
                        &mut b_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `kv_a_proj`, `ctx_normed`, `ctx_kva` match `[kv_dim, h]` and `inject_count`.
                    unsafe {
                        self.k.bf16_gemm_tile8.launch((r_u.div_ceil(8), b_u.div_ceil(8), 1), (128, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)?;
                } else {
                    let mut args: [*mut c_void; 5] = [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut c_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `kv_a_proj`, `ctx_normed`, `ctx_kva` match `[kv_dim, h]` and `inject_count`.
                    unsafe {
                        self.k.bf16_matvec.launch((r_u.div_ceil(4), inject_count as u32, 1), (128, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)?;
                }
            }
            {
                let mut kvap = ds.ctx_kva.ptr();
                let mut nwp = layer.kv_a_norm.ptr();
                let mut dstp = layer.swa_kv_cache.ptr();
                let mut sp_u = inject_start as u32;
                let mut kvl_u = kvl as u32;
                let mut rope_u = rope as u32;
                let mut swa_u = swa_win;
                let mut eps_a = eps;
                let mut th_a = theta;
                let mut args: [*mut c_void; 9] = [
                    &mut kvap as *mut _ as *mut c_void,
                    &mut nwp as *mut _ as *mut c_void,
                    &mut dstp as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut kvl_u as *mut _ as *mut c_void,
                    &mut rope_u as *mut _ as *mut c_void,
                    &mut swa_u as *mut _ as *mut c_void,
                    &mut eps_a as *mut _ as *mut c_void,
                    &mut th_a as *mut _ as *mut c_void,
                ];
                // SAFETY: `ctx_kva` covers `[inject_count, kv_dim]` and `swa_kv_cache` covers `[swa_window_size, kv_dim]`.
                unsafe { self.k.dspark_kv_norm_rope_swa.launch((inject_count as u32, 1, 1), (256, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
        }
        ds.pos = start_pos + count;
        Ok(())
    }

    fn dspark_draft_gpu(&mut self, last_token: u32, max_drafts: usize) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        let Some(ds_ref) = self.dspark.as_ref() else {
            return Ok((Vec::new(), Vec::new()));
        };
        let block = ds_ref.cfg.block_size;
        let keep = max_drafts.min(block);
        if keep == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let start_pos = self.pos;
        let h = ds_ref.cfg.hidden_size;
        let ql = ds_ref.cfg.q_lora_rank;
        let kvl = ds_ref.cfg.kv_lora_rank;
        let nope = ds_ref.cfg.qk_nope_head_dim;
        let rope = ds_ref.cfg.qk_rope_head_dim;
        let qkd = ds_ref.cfg.qk_head_dim();
        let vd = ds_ref.cfg.v_head_dim;
        let kv_dim = kvl + rope;
        let ei = ds_ref.cfg.moe_intermediate_size;
        let mr = ds_ref.cfg.markov_rank;
        let eps = ds_ref.cfg.rms_norm_eps;
        let theta = ds_ref.cfg.rope_theta;
        let swa_win = ds_ref.cfg.swa_window_size as u32;
        let n_layers = ds_ref.layers.len();
        let local_nh = ds_ref.local_nh;
        let local_exp_start = ds_ref.local_exp_start;
        let local_exp_count = ds_ref.local_exp_count;
        let expert_interleaved = ds_ref.expert_interleaved;
        let ctx_pos = ds_ref.pos as u32;
        let b_u = block as u32;

        // 1. Embed only `[last_token]` (16 KiB AllReduce) into row 0 and broadcast the cached
        // `mask_embed` into rows `1..block` of `ds.hidden[block, h]`.
        let elems = block * h;
        let use_ar_f32 = self.world_size > 1 && block <= L3_AR_F32_CAP.min(self.scratch.max_batch);
        let one_tok = [last_token];
        {
            let ds = self.dspark.as_ref().unwrap();
            self.dev.upload(&ds.tok_ids.buf, u32_as_bytes(&one_tok)).map_err(cuda_err)?;
            let mut ep = self.embed.ptr();
            let mut tp = ds.tok_ids.ptr();
            let mut op = if self.world_size > 1 { self.scratch.ar_f32.ptr() } else { ds.hidden.ptr() };
            let mut h_u = h as u32;
            let mut vs_u = self.local_vocab_start as u32;
            let mut vc_u = self.local_vocab_count as u32;
            let mut args: [*mut c_void; 6] = [
                &mut ep as *mut _ as *mut c_void,
                &mut tp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut vs_u as *mut _ as *mut c_void,
                &mut vc_u as *mut _ as *mut c_void,
            ];
            // SAFETY: `embed` holds `[local_vocab_count, h]`, `tok_ids` holds 1 validated token.
            unsafe { self.k.embed_lookup.launch((h_u.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }
        if self.world_size > 1 {
            self.dev.synchronize().map_err(cuda_err)?;
            self.comm.allreduce_sum_f32(self.scratch.ar_f32.as_f32_mut(h))?;
            let ds = self.dspark.as_ref().unwrap();
            self.launch_copy_f32(self.scratch.ar_f32.ptr(), ds.hidden.ptr(), h)?;
        }
        if block > 1 {
            let ds = self.dspark.as_ref().unwrap();
            let mut mp = ds.mask_embed.ptr();
            let mut hp = ds.hidden.ptr();
            let mut h_u = h as u32;
            let mut args: [*mut c_void; 3] =
                [&mut mp as *mut _ as *mut c_void, &mut hp as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void];
            // SAFETY: `mask_embed` holds `[h]` and `hidden` holds `[block, h]`.
            unsafe {
                self.k.dspark_fill_mask_rows.launch((h_u.div_ceil(256), (block - 1) as u32, 1), (256, 1, 1), &mut args)
            }
            .map_err(cuda_err)?;
        }
        {
            let ds = self.dspark.as_ref().unwrap();
            self.launch_rmsnorm(&ds.hidden, &ds.layers[0].input_norm, &ds.normed, h, block)?;
        }

        // 2. Run all 3 bidirectional SWA-2048 MLA + MoE layers.
        for l in 0..n_layers {
            if local_nh > 0 {
                // Graph-capture the 5 position-independent attention projections
                // (`kv_a_proj`, `q_a_proj`, `q_a_norm`, `q_b_proj`, `g_proj`).
                let can_graph_proj = !self.no_cuda_graphs && !self.dev.timing();
                let mut ran_proj = false;
                if can_graph_proj {
                    if let Some(exec) = self.dspark.as_ref().unwrap().attn_proj_graphs[l].as_ref() {
                        self.dev.launch_graph(exec).map_err(cuda_err)?;
                        ran_proj = true;
                    } else {
                        self.dev.begin_capture().map_err(cuda_err)?;
                    }
                }
                if !ran_proj {
                    let proj_res: Result<(), ModelError> = (|| {
                        let ds = self.dspark.as_ref().unwrap();
                        let layer = &ds.layers[l];
                        self.launch_bf16_matvec(&layer.kv_a_proj, &ds.normed, &ds.ctx_kva, kv_dim, h, block)?;
                        self.launch_bf16_matvec(&layer.q_a_proj, &ds.normed, &ds.qa, ql, h, block)?;
                        self.launch_rmsnorm(&ds.qa, &layer.q_a_norm, &ds.qlora, ql, block)?;
                        self.launch_bf16_matvec(
                            layer.q_b_proj.as_ref().unwrap(),
                            &ds.qlora,
                            &ds.qb,
                            local_nh * qkd,
                            ql,
                            block,
                        )?;
                        self.launch_bf16_matvec(
                            layer.g_proj.as_ref().unwrap(),
                            &ds.normed,
                            &ds.g_head,
                            local_nh,
                            h,
                            block,
                        )?;
                        Ok(())
                    })();
                    if can_graph_proj {
                        if let Err(e) = proj_res {
                            self.dev.abort_capture();
                            return Err(e);
                        }
                        let exec = self.dev.end_capture().map_err(cuda_err)?;
                        self.dev.launch_graph(&exec).map_err(cuda_err)?;
                        self.dspark.as_mut().unwrap().attn_proj_graphs[l] = Some(exec);
                    } else {
                        proj_res?;
                    }
                }
            } else {
                let ds = self.dspark.as_ref().unwrap();
                let layer = &ds.layers[l];
                self.launch_bf16_matvec(&layer.kv_a_proj, &ds.normed, &ds.ctx_kva, kv_dim, h, block)?;
            }

            {
                let ds = self.dspark.as_ref().unwrap();
                let layer = &ds.layers[l];
                let mut kvap = ds.ctx_kva.ptr();
                let mut nwp = layer.kv_a_norm.ptr();
                let mut dstp = ds.draft_kv.ptr();
                let mut sp_u = start_pos as u32;
                let mut kvl_u = kvl as u32;
                let mut rope_u = rope as u32;
                let mut flat_u = 0u32;
                let mut eps_a = eps;
                let mut th_a = theta;
                let mut args: [*mut c_void; 9] = [
                    &mut kvap as *mut _ as *mut c_void,
                    &mut nwp as *mut _ as *mut c_void,
                    &mut dstp as *mut _ as *mut c_void,
                    &mut sp_u as *mut _ as *mut c_void,
                    &mut kvl_u as *mut _ as *mut c_void,
                    &mut rope_u as *mut _ as *mut c_void,
                    &mut flat_u as *mut _ as *mut c_void,
                    &mut eps_a as *mut _ as *mut c_void,
                    &mut th_a as *mut _ as *mut c_void,
                ];
                // SAFETY: `ctx_kva` and `draft_kv` hold `[block, kv_dim]`.
                unsafe { self.k.dspark_kv_norm_rope_swa.launch((b_u, 1, 1), (256, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }

            if local_nh == 0 {
                let ds = self.dspark.as_ref().unwrap();
                self.launch_zero_f32(ds.attn_out.ptr(), elems)?;
            } else {
                let ds = self.dspark.as_ref().unwrap();
                let layer = &ds.layers[l];
                {
                    let mut qbp = ds.qb.ptr();
                    let mut wkcp = layer.w_kc.as_ref().unwrap().ptr();
                    let mut qarp = ds.q_abs_rot.ptr();
                    let mut rp_base = start_pos as u32;
                    let mut rp3_null: u64 = 0;
                    let mut hw_arg = 0u32;
                    let mut nh_u = local_nh as u32;
                    let mut nope_u = nope as u32;
                    let mut rope_u = rope as u32;
                    let mut kvl_u = kvl as u32;
                    let mut th_a = theta;
                    let mut args: [*mut c_void; 11] = [
                        &mut qbp as *mut _ as *mut c_void,
                        &mut wkcp as *mut _ as *mut c_void,
                        &mut qarp as *mut _ as *mut c_void,
                        &mut rp_base as *mut _ as *mut c_void,
                        &mut rp3_null as *mut _ as *mut c_void,
                        &mut hw_arg as *mut _ as *mut c_void,
                        &mut nh_u as *mut _ as *mut c_void,
                        &mut nope_u as *mut _ as *mut c_void,
                        &mut rope_u as *mut _ as *mut c_void,
                        &mut kvl_u as *mut _ as *mut c_void,
                        &mut th_a as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `qb`, `w_kc`, `q_abs_rot` cover `local_nh` heads and `block` tokens.
                    unsafe { self.k.csa_q_absorb_rope.launch((nh_u, b_u, 1), (256, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                }
                {
                    let mut qarp = ds.q_abs_rot.ptr();
                    let mut swap = layer.swa_kv_cache.ptr();
                    let mut dkvp = ds.draft_kv.ptr();
                    let mut wvcp = layer.w_vc.as_ref().unwrap().ptr();
                    let mut ghp = ds.g_head.ptr();
                    let mut op = ds.attn_y.ptr();
                    let mut cp_u = ctx_pos;
                    let mut sw_u = swa_win;
                    let mut bl_u = b_u;
                    let mut nh_u = local_nh as u32;
                    let mut kvl_u = kvl as u32;
                    let mut rope_u = rope as u32;
                    let mut vd_u = vd as u32;
                    let mut scale = (qkd as f32).powf(-0.5);
                    if kvl == 512 && rope == 64 && vd == 128 {
                        let n_splits: usize = 8;
                        let part_ctx_bytes = (block * local_nh * n_splits * 512 * 4).next_multiple_of(256);
                        let part_ml_bytes = block * local_nh * n_splits * 2 * 4;
                        let total_kv = (ctx_pos as usize).min(swa_win as usize) + block;
                        if total_kv >= 256 && part_ctx_bytes + part_ml_bytes <= self.scratch.arena_bytes {
                            let mut pctx = self.scratch._work_arena.ptr();
                            let mut pml = pctx + part_ctx_bytes as u64;
                            let mut nsp_u = n_splits as u32;
                            let mut s1_args: [*mut c_void; 11] = [
                                &mut qarp as *mut _ as *mut c_void,
                                &mut swap as *mut _ as *mut c_void,
                                &mut dkvp as *mut _ as *mut c_void,
                                &mut pctx as *mut _ as *mut c_void,
                                &mut pml as *mut _ as *mut c_void,
                                &mut cp_u as *mut _ as *mut c_void,
                                &mut sw_u as *mut _ as *mut c_void,
                                &mut bl_u as *mut _ as *mut c_void,
                                &mut nh_u as *mut _ as *mut c_void,
                                &mut nsp_u as *mut _ as *mut c_void,
                                &mut scale as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `_work_arena` is idle during DSpark drafting and covers `part_ctx + part_ml`.
                            unsafe {
                                self.k.dspark_mla_attn_gate_d512_splitk_s1.launch(
                                    (nh_u.div_ceil(8), b_u, nsp_u),
                                    (256, 1, 1),
                                    &mut s1_args,
                                )
                            }
                            .map_err(cuda_err)?;

                            let mut s2_args: [*mut c_void; 7] = [
                                &mut pctx as *mut _ as *mut c_void,
                                &mut pml as *mut _ as *mut c_void,
                                &mut wvcp as *mut _ as *mut c_void,
                                &mut ghp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut nh_u as *mut _ as *mut c_void,
                                &mut nsp_u as *mut _ as *mut c_void,
                            ];
                            // SAFETY: merges `n_splits = 8` partials and absorbs `w_vc[local_nh, 512, 128]` into `attn_y`.
                            unsafe {
                                self.k.mla_splitk_reduce_wvc_d512.launch((nh_u, b_u, 1), (128, 1, 1), &mut s2_args)
                            }
                            .map_err(cuda_err)?;
                        } else {
                            let mut args: [*mut c_void; 11] = [
                                &mut qarp as *mut _ as *mut c_void,
                                &mut swap as *mut _ as *mut c_void,
                                &mut dkvp as *mut _ as *mut c_void,
                                &mut wvcp as *mut _ as *mut c_void,
                                &mut ghp as *mut _ as *mut c_void,
                                &mut op as *mut _ as *mut c_void,
                                &mut cp_u as *mut _ as *mut c_void,
                                &mut sw_u as *mut _ as *mut c_void,
                                &mut bl_u as *mut _ as *mut c_void,
                                &mut nh_u as *mut _ as *mut c_void,
                                &mut scale as *mut _ as *mut c_void,
                            ];
                            // SAFETY: 8-head shared-KV DSpark MLA requires `kvl=512, rope=64, vd=128` (checked above).
                            unsafe {
                                self.k.dspark_mla_attn_gate_d512.launch(
                                    (nh_u.div_ceil(8), b_u, 1),
                                    (256, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(cuda_err)?;
                        }
                    } else {
                        let mut args: [*mut c_void; 14] = [
                            &mut qarp as *mut _ as *mut c_void,
                            &mut swap as *mut _ as *mut c_void,
                            &mut dkvp as *mut _ as *mut c_void,
                            &mut wvcp as *mut _ as *mut c_void,
                            &mut ghp as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut cp_u as *mut _ as *mut c_void,
                            &mut sw_u as *mut _ as *mut c_void,
                            &mut bl_u as *mut _ as *mut c_void,
                            &mut nh_u as *mut _ as *mut c_void,
                            &mut kvl_u as *mut _ as *mut c_void,
                            &mut rope_u as *mut _ as *mut c_void,
                            &mut vd_u as *mut _ as *mut c_void,
                            &mut scale as *mut _ as *mut c_void,
                        ];
                        // SAFETY: all DSpark MLA buffers sized for `local_nh`, `block`, and `swa_window_size`.
                        unsafe { self.k.dspark_mla_attn_gate.launch((nh_u, b_u, 1), (128, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                }
                // `dense [h, local_nh * vd]` -> `ds.attn_out [block, h]`.
                {
                    let mut wp = layer.dense.as_ref().unwrap().ptr();
                    let mut xp = ds.attn_y.ptr();
                    let mut op = ds.attn_out.ptr();
                    let mut r_u = h as u32;
                    let mut c_u = (local_nh * vd) as u32;
                    let mut b_arg = b_u;
                    let mut args: [*mut c_void; 6] = [
                        &mut wp as *mut _ as *mut c_void,
                        &mut xp as *mut _ as *mut c_void,
                        &mut op as *mut _ as *mut c_void,
                        &mut r_u as *mut _ as *mut c_void,
                        &mut c_u as *mut _ as *mut c_void,
                        &mut b_arg as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `local_nh * vd` is a multiple of 8.
                    unsafe {
                        self.k.bf16_gemm_tile8.launch((r_u.div_ceil(8), b_u.div_ceil(8), 1), (128, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)?;
                }
            }

            // AllReduce attention output via Direct-MR `scratch.ar_f32` when `block <= L3_AR_F32_CAP`.
            let attn_ar_ptr = if self.world_size > 1 {
                if use_ar_f32 {
                    let attn_ptr = self.dspark.as_ref().unwrap().attn_out.ptr();
                    self.launch_copy_f32(attn_ptr, self.scratch.ar_f32.ptr(), elems)?;
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.comm.allreduce_sum_f32(self.scratch.ar_f32.as_f32_mut(elems))?;
                    self.scratch.ar_f32.ptr()
                } else {
                    let mut host = vec![0.0f32; elems];
                    self.dev.synchronize().map_err(cuda_err)?;
                    let ds = self.dspark.as_ref().unwrap();
                    self.dev.download(&ds.attn_out.buf, f32_as_bytes_mut(&mut host)).map_err(cuda_err)?;
                    self.comm.allreduce_sum_f32(&mut host)?;
                    self.dev.upload(&ds.attn_out.buf, f32_as_bytes(&host)).map_err(cuda_err)?;
                    ds.attn_out.ptr()
                }
            } else {
                self.dspark.as_ref().unwrap().attn_out.ptr()
            };

            // Graph-capture the position-independent DSpark MLP segment (`add_residual_rmsnorm` ->
            // shared expert -> router -> routed MoE -> copy to `ar_f32`) when `shared_inter > 0`.
            let shared_inter = self.dspark.as_ref().unwrap().layers[l].shared_inter;
            let can_graph_mlp =
                !self.no_cuda_graphs && !self.dev.timing() && shared_inter > 0 && (self.world_size == 1 || use_ar_f32);
            let mut ran_graph = false;
            if can_graph_mlp {
                if let Some(exec) = self.dspark.as_ref().unwrap().mlp_graphs[l].as_ref() {
                    self.dev.launch_graph(exec).map_err(cuda_err)?;
                    ran_graph = true;
                } else {
                    self.dev.begin_capture().map_err(cuda_err)?;
                }
            }
            if !ran_graph {
                let mlp_res: Result<(), ModelError> = (|| {
                    let ds = self.dspark.as_ref().unwrap();
                    let layer = &ds.layers[l];
                    {
                        let mut hp = ds.hidden.ptr();
                        let mut sp = attn_ar_ptr;
                        let mut wp = layer.post_attn_norm.ptr();
                        let mut np = ds.normed.ptr();
                        let mut d_u = h as u32;
                        let mut eps_a = eps;
                        let mut args: [*mut c_void; 6] = [
                            &mut hp as *mut _ as *mut c_void,
                            &mut sp as *mut _ as *mut c_void,
                            &mut wp as *mut _ as *mut c_void,
                            &mut np as *mut _ as *mut c_void,
                            &mut d_u as *mut _ as *mut c_void,
                            &mut eps_a as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `hidden`, `attn_ar_ptr`, `normed` cover `[block, h]`.
                        unsafe { self.k.add_residual_rmsnorm.launch((b_u, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }

                    // Shared expert (`mlp_out`) + 128-expert top-4 routed MoE (accumulated into `mlp_out`).
                    if shared_inter == 0 {
                        self.launch_zero_f32(ds.mlp_out.ptr(), elems)?;
                    } else {
                        self.launch_bf16_matvec(
                            layer.shared_gate.as_ref().unwrap(),
                            &ds.normed,
                            &ds.shared_act,
                            shared_inter,
                            h,
                            block,
                        )?;
                        self.launch_bf16_matvec(
                            layer.shared_up.as_ref().unwrap(),
                            &ds.normed,
                            &ds.shared_up,
                            shared_inter,
                            h,
                            block,
                        )?;
                        {
                            let mut gp = ds.shared_act.ptr();
                            let mut up = ds.shared_up.ptr();
                            let mut n_u = (block * shared_inter) as u32;
                            let mut lim = 0.0f32;
                            let mut sargs: [*mut c_void; 4] = [
                                &mut gp as *mut _ as *mut c_void,
                                &mut up as *mut _ as *mut c_void,
                                &mut n_u as *mut _ as *mut c_void,
                                &mut lim as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `shared_act` and `shared_up` cover `block * shared_inter` floats.
                            unsafe {
                                self.k.swiglu_clamp_inplace.launch((n_u.div_ceil(256), 1, 1), (256, 1, 1), &mut sargs)
                            }
                            .map_err(cuda_err)?;
                        }
                        {
                            let mut dwp = layer.shared_down.as_ref().unwrap().ptr();
                            let mut xp = ds.shared_act.ptr();
                            let mut dop = ds.mlp_out.ptr();
                            let mut hr_u = h as u32;
                            let mut sc_u = shared_inter as u32;
                            if block >= 2 && shared_inter.is_multiple_of(8) {
                                let mut b_arg = b_u;
                                let mut dargs: [*mut c_void; 6] = [
                                    &mut dwp as *mut _ as *mut c_void,
                                    &mut xp as *mut _ as *mut c_void,
                                    &mut dop as *mut _ as *mut c_void,
                                    &mut hr_u as *mut _ as *mut c_void,
                                    &mut sc_u as *mut _ as *mut c_void,
                                    &mut b_arg as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `shared_down` matches `[h, shared_inter]` (`shared_inter % 8 == 0`) and `block`.
                                unsafe {
                                    self.k.bf16_gemm_tile8.launch(
                                        (hr_u.div_ceil(8), b_u.div_ceil(8), 1),
                                        (128, 1, 1),
                                        &mut dargs,
                                    )
                                }
                                .map_err(cuda_err)?;
                            } else {
                                let mut dargs: [*mut c_void; 5] = [
                                    &mut dwp as *mut _ as *mut c_void,
                                    &mut xp as *mut _ as *mut c_void,
                                    &mut dop as *mut _ as *mut c_void,
                                    &mut hr_u as *mut _ as *mut c_void,
                                    &mut sc_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: shared_down matches `[h, shared_inter]` and `block`.
                                unsafe {
                                    self.k.bf16_matvec.launch((hr_u.div_ceil(4), b_u, 1), (128, 1, 1), &mut dargs)
                                }
                                .map_err(cuda_err)?;
                            }
                        }
                    }

                    // Routed MoE (`num_experts = 128, top_k = 4`).
                    self.launch_bf16_matvec(
                        &layer.router_w,
                        &ds.normed,
                        &ds.router_logits,
                        ds.cfg.num_experts,
                        h,
                        block,
                    )?;
                    {
                        let mut rlp = ds.router_logits.ptr();
                        let mut rbp = layer.router_bias.ptr();
                        let mut idp = ds.expert_ids.ptr();
                        let mut wtp = ds.expert_weights.ptr();
                        let mut ne_u = ds.cfg.num_experts as u32;
                        let mut ng_u = ds.cfg.n_group as u32;
                        let mut tkg_u = ds.cfg.topk_group as u32;
                        let mut tk_u = ds.cfg.num_experts_per_tok as u32;
                        let mut rsf = ds.cfg.routed_scaling_factor;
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
                        // SAFETY: router buffers sized for `[block, num_experts]` and `[block, top_k]`.
                        unsafe { self.k.moe_router_topk.launch((b_u, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                    if let Some(routed) = layer.routed.as_ref() {
                        let mut xp = ds.normed.ptr();
                        let mut idp = ds.expert_ids.ptr();
                        let mut wtp = ds.expert_weights.ptr();
                        let mut actp = ds.moe_act.ptr();
                        let mut outp = ds.mlp_out.ptr();
                        let mut ei_u = ei as u32;
                        let mut h_u = h as u32;
                        let mut tk_u = ds.cfg.num_experts_per_tok as u32;
                        let mut ls_u =
                            encode_local_exp_start(local_exp_start, self.rank, self.world_size, expert_interleaved);
                        let mut lc_u = local_exp_count as u32;
                        let mut lim = 0.0f32;
                        match routed {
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
                                let mut dcp = down_codes.ptr();
                                let mut dsp = down_scales.ptr();
                                let mut dfp = down_factors.ptr();
                                if block >= 2
                                    && local_exp_count <= 512
                                    && block <= 16
                                    && ds.cfg.num_experts_per_tok <= self.cfg.num_experts_per_tok
                                {
                                    let mut tmp = self.scratch.moe_tile_meta.ptr();
                                    let mut ttp = self.scratch.moe_tile_toks.ptr();
                                    let mut tsp = self.scratch.moe_tile_slots.ptr();
                                    let mut ntp = self.scratch.moe_num_tiles.ptr();
                                    let mut b_arg = b_u;
                                    let mut b_args: [*mut c_void; 9] = [
                                        &mut idp as *mut _ as *mut c_void,
                                        &mut tmp as *mut _ as *mut c_void,
                                        &mut ttp as *mut _ as *mut c_void,
                                        &mut tsp as *mut _ as *mut c_void,
                                        &mut ntp as *mut _ as *mut c_void,
                                        &mut b_arg as *mut _ as *mut c_void,
                                        &mut tk_u as *mut _ as *mut c_void,
                                        &mut ls_u as *mut _ as *mut c_void,
                                        &mut lc_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: target `moe_tile_*` scratch holds at least 64 slots (`block * tk <= 48`).
                                    unsafe { self.k.moe_build_tiles.launch((1, 1, 1), (256, 1, 1), &mut b_args) }
                                        .map_err(cuda_err)?;

                                    let total_slots = block * ds.cfg.num_experts_per_tok;
                                    let max_tiles = total_slots.min(local_exp_count + total_slots / 8).max(1) as u32;
                                    let mut g_args1: [*mut c_void; 16] = [
                                        &mut gcp as *mut _ as *mut c_void,
                                        &mut gsp as *mut _ as *mut c_void,
                                        &mut gfp as *mut _ as *mut c_void,
                                        &mut ucp as *mut _ as *mut c_void,
                                        &mut usp as *mut _ as *mut c_void,
                                        &mut ufp as *mut _ as *mut c_void,
                                        &mut xp as *mut _ as *mut c_void,
                                        &mut tmp as *mut _ as *mut c_void,
                                        &mut ttp as *mut _ as *mut c_void,
                                        &mut tsp as *mut _ as *mut c_void,
                                        &mut ntp as *mut _ as *mut c_void,
                                        &mut actp as *mut _ as *mut c_void,
                                        &mut ei_u as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut tk_u as *mut _ as *mut c_void,
                                        &mut lim as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: grouped NVFP4 reads each DSpark expert ONCE per block tile.
                                    unsafe {
                                        self.k.moe_nvfp4_grouped_gate_up_swiglu.launch(
                                            (ei_u.div_ceil(8), max_tiles, 1),
                                            (128, 1, 1),
                                            &mut g_args1,
                                        )
                                    }
                                    .map_err(cuda_err)?;

                                    let mut ds_out = self.scratch.moe_down_slots.ptr();
                                    let mut g_args2: [*mut c_void; 13] = [
                                        &mut dcp as *mut _ as *mut c_void,
                                        &mut dsp as *mut _ as *mut c_void,
                                        &mut dfp as *mut _ as *mut c_void,
                                        &mut actp as *mut _ as *mut c_void,
                                        &mut wtp as *mut _ as *mut c_void,
                                        &mut tmp as *mut _ as *mut c_void,
                                        &mut ttp as *mut _ as *mut c_void,
                                        &mut tsp as *mut _ as *mut c_void,
                                        &mut ntp as *mut _ as *mut c_void,
                                        &mut ds_out as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut ei_u as *mut _ as *mut c_void,
                                        &mut tk_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `moe_down_slots` covers `[min(16, max_batch) * top_k, h]`.
                                    unsafe {
                                        self.k.moe_nvfp4_grouped_down_slots.launch(
                                            (h_u.div_ceil(8), max_tiles, 1),
                                            (128, 1, 1),
                                            &mut g_args2,
                                        )
                                    }
                                    .map_err(cuda_err)?;

                                    let mut r_args: [*mut c_void; 7] = [
                                        &mut ds_out as *mut _ as *mut c_void,
                                        &mut idp as *mut _ as *mut c_void,
                                        &mut outp as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut tk_u as *mut _ as *mut c_void,
                                        &mut ls_u as *mut _ as *mut c_void,
                                        &mut lc_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: deterministic reduction into `ds.mlp_out[block, h]`.
                                    unsafe {
                                        self.k.moe_reduce_slots_accum.launch(
                                            (h_u.div_ceil(256), b_u, 1),
                                            (256, 1, 1),
                                            &mut r_args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                } else {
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
                                        &mut ei_u as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut tk_u as *mut _ as *mut c_void,
                                        &mut ls_u as *mut _ as *mut c_void,
                                        &mut lc_u as *mut _ as *mut c_void,
                                        &mut lim as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: NVFP4 routed slabs hold `local_exp_count` experts.
                                    unsafe {
                                        self.k.moe_nvfp4_gate_up_swiglu.launch(
                                            (ei_u.div_ceil(4), tk_u, b_u),
                                            (128, 1, 1),
                                            &mut args1,
                                        )
                                    }
                                    .map_err(cuda_err)?;

                                    let mut args2: [*mut c_void; 12] = [
                                        &mut dcp as *mut _ as *mut c_void,
                                        &mut dsp as *mut _ as *mut c_void,
                                        &mut dfp as *mut _ as *mut c_void,
                                        &mut actp as *mut _ as *mut c_void,
                                        &mut idp as *mut _ as *mut c_void,
                                        &mut wtp as *mut _ as *mut c_void,
                                        &mut outp as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut ei_u as *mut _ as *mut c_void,
                                        &mut tk_u as *mut _ as *mut c_void,
                                        &mut ls_u as *mut _ as *mut c_void,
                                        &mut lc_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: NVFP4 routed down slab holds `local_exp_count` experts.
                                    unsafe {
                                        self.k.moe_nvfp4_down_accum.launch(
                                            (h_u.div_ceil(4), b_u, 1),
                                            (128, 1, 1),
                                            &mut args2,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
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
                                    &mut ei_u as *mut _ as *mut c_void,
                                    &mut h_u as *mut _ as *mut c_void,
                                    &mut tk_u as *mut _ as *mut c_void,
                                    &mut ls_u as *mut _ as *mut c_void,
                                    &mut lc_u as *mut _ as *mut c_void,
                                    &mut lim as *mut _ as *mut c_void,
                                ];
                                // SAFETY: BF16 routed slabs hold `local_exp_count` experts.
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
                                    &mut h_u as *mut _ as *mut c_void,
                                    &mut ei_u as *mut _ as *mut c_void,
                                    &mut tk_u as *mut _ as *mut c_void,
                                    &mut ls_u as *mut _ as *mut c_void,
                                    &mut lc_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: BF16 routed down slab holds `local_exp_count` experts.
                                unsafe {
                                    self.k.moe_bf16_down_accum.launch(
                                        (h_u.div_ceil(4), b_u, 1),
                                        (128, 1, 1),
                                        &mut args2,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }
                            _ => unreachable!("DSpark routed experts are BF16 or NVFP4"),
                        }
                    }
                    if use_ar_f32 {
                        self.launch_copy_f32(ds.mlp_out.ptr(), self.scratch.ar_f32.ptr(), elems)?;
                    }
                    Ok(())
                })();
                if can_graph_mlp {
                    if let Err(e) = mlp_res {
                        self.dev.abort_capture();
                        return Err(e);
                    }
                    let exec = self.dev.end_capture().map_err(cuda_err)?;
                    self.dev.launch_graph(&exec).map_err(cuda_err)?;
                    self.dspark.as_mut().unwrap().mlp_graphs[l] = Some(exec);
                } else {
                    mlp_res?;
                }
            }

            // AllReduce MLP output + fused residual add + next layer input_norm (or final_norm).
            let mlp_ar_ptr = if self.world_size > 1 {
                if use_ar_f32 {
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.comm.allreduce_sum_f32(self.scratch.ar_f32.as_f32_mut(elems))?;
                    self.scratch.ar_f32.ptr()
                } else {
                    let mut host = vec![0.0f32; elems];
                    self.dev.synchronize().map_err(cuda_err)?;
                    let ds = self.dspark.as_ref().unwrap();
                    self.dev.download(&ds.mlp_out.buf, f32_as_bytes_mut(&mut host)).map_err(cuda_err)?;
                    self.comm.allreduce_sum_f32(&mut host)?;
                    self.dev.upload(&ds.mlp_out.buf, f32_as_bytes(&host)).map_err(cuda_err)?;
                    ds.mlp_out.ptr()
                }
            } else {
                self.dspark.as_ref().unwrap().mlp_out.ptr()
            };
            {
                let ds = self.dspark.as_ref().unwrap();
                let mut next_norm_ptr =
                    if l + 1 < n_layers { ds.layers[l + 1].input_norm.ptr() } else { ds.final_norm.ptr() };
                let mut hp = ds.hidden.ptr();
                let mut sp = mlp_ar_ptr;
                let mut np = ds.normed.ptr();
                let mut d_u = h as u32;
                let mut eps_a = eps;
                let mut args: [*mut c_void; 6] = [
                    &mut hp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut next_norm_ptr as *mut _ as *mut c_void,
                    &mut np as *mut _ as *mut c_void,
                    &mut d_u as *mut _ as *mut c_void,
                    &mut eps_a as *mut _ as *mut c_void,
                ];
                // SAFETY: `hidden`, `mlp_out`, `normed` cover `[block, h]`.
                unsafe { self.k.add_residual_rmsnorm.launch((b_u, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
            }
        }

        // 3. Project `keep` normalized draft hidden states through shared target `lm_head` in ONE tiled GEMM.
        let (feat_host, pre_norm, with_markov) = {
            let ds = self.dspark.as_ref().unwrap();
            self.launch_bf16_matvec(&self.lm_head, &ds.normed, &ds.base_logits_local, self.local_vocab_count, h, keep)?;
            let mut feat_h = vec![0.0f32; keep * h];
            let src_feat = if ds.cfg.confidence_head_pre_norm { &ds.normed } else { &ds.hidden };
            self.dev.synchronize().map_err(cuda_err)?;
            self.dev.download(&src_feat.buf, f32_as_bytes_mut(&mut feat_h)).map_err(cuda_err)?;
            (feat_h, ds.cfg.confidence_head_pre_norm, ds.cfg.confidence_head_with_markov)
        };
        let _ = pre_norm;

        // 4. Sequential Vanilla Markov head + distributed GPU argmax + confidence head.
        let mut drafts = Vec::with_capacity(keep);
        let mut confs = Vec::with_capacity(keep);
        let mut prev_tok = last_token;
        let vl_u = self.local_vocab_count as u32;
        let vs_u = self.local_vocab_start as u32;

        for b in 0..keep {
            {
                let ds = self.dspark.as_ref().unwrap();
                let mut blp = ds.base_logits_local.ptr() + (b * self.local_vocab_count * 4) as u64;
                let mut w1p = ds.markov_w1.ptr();
                let mut w2p = ds.markov_w2_local.ptr();
                let mut outp = self.scratch.logits_local.ptr();
                let mut pt_u = prev_tok;
                let mut vl_arg = vl_u;
                let mut mr_arg = mr as u32;
                let mut args: [*mut c_void; 7] = [
                    &mut blp as *mut _ as *mut c_void,
                    &mut w1p as *mut _ as *mut c_void,
                    &mut w2p as *mut _ as *mut c_void,
                    &mut outp as *mut _ as *mut c_void,
                    &mut pt_u as *mut _ as *mut c_void,
                    &mut vl_arg as *mut _ as *mut c_void,
                    &mut mr_arg as *mut _ as *mut c_void,
                ];
                // SAFETY: `base_logits_local`, `markov_w1`, `markov_w2_local`, `logits_local` cover `local_vocab_count`.
                unsafe { self.k.dspark_markov_bias_add.launch((vl_arg.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            {
                let mut lp = self.scratch.logits_local.ptr();
                let mut vp = self.scratch.lm_max_vals.ptr();
                let mut ip = self.scratch.lm_max_ids.ptr();
                let mut vl_arg = vl_u;
                let mut vs_arg = vs_u;
                let mut args: [*mut c_void; 5] = [
                    &mut lp as *mut _ as *mut c_void,
                    &mut vp as *mut _ as *mut c_void,
                    &mut ip as *mut _ as *mut c_void,
                    &mut vl_arg as *mut _ as *mut c_void,
                    &mut vs_arg as *mut _ as *mut c_void,
                ];
                // SAFETY: `logits_local` holds `local_vocab_count` floats.
                unsafe { self.k.argmax_f32.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
            }
            self.dev.synchronize().map_err(cuda_err)?;

            let local_v = self.scratch.lm_max_vals.as_f32_mut(1)[0];
            let local_id = self.scratch.lm_max_ids.as_u32_mut(1)[0];
            let next_tok = if self.world_size <= 1 {
                local_id
            } else {
                let mut packed = vec![0.0f32; self.world_size * 2];
                packed[self.rank * 2] = local_v;
                packed[self.rank * 2 + 1] = local_id as f32;
                self.comm.allreduce_sum_f32(&mut packed)?;
                let mut best_v = f32::NEG_INFINITY;
                let mut best_id = 0u32;
                for r in 0..self.world_size {
                    let v = packed[r * 2];
                    let id = packed[r * 2 + 1] as u32;
                    if v > best_v || (v == best_v && id < best_id) {
                        best_v = v;
                        best_id = id;
                    }
                }
                best_id
            };

            let ds = self.dspark.as_ref().unwrap();
            let fh = &feat_host[b * h..(b + 1) * h];
            let mut conf_raw = ds.confidence_bias;
            for (&a, &w) in fh.iter().zip(ds.confidence_proj.iter()) {
                conf_raw += a * w;
            }
            if with_markov {
                let me_slice = &ds.markov_w1_host[prev_tok as usize * mr..(prev_tok as usize + 1) * mr];
                for (&bits, &w) in me_slice.iter().zip(ds.confidence_proj[h..].iter()) {
                    conf_raw += dluth_core::bf16_to_f32(bits) * w;
                }
            }
            let conf = 1.0f32 / (1.0f32 + (-conf_raw).exp());
            drafts.push(next_tok);
            confs.push(conf);
            prev_tok = next_tok;
        }
        Ok((drafts, confs))
    }

    fn commit_verified_gpu(&mut self, keep: usize) -> Result<(), ModelError> {
        let Some(vc) = self.verify_ckpts.as_mut() else {
            return Err(ModelError::Format("commit_verified called without pending verify_tokens".into()));
        };
        let pending_len = vc.pending_len;
        let start_pos = vc.pending_start_pos;
        let start_rope_pos = vc.pending_start_rope_pos;
        if keep == 0 || keep > pending_len {
            return Err(ModelError::Format(format!("commit_verified keep={keep} out of range 1..={pending_len}")));
        }
        vc.pending_len = 0;

        if keep < pending_len {
            let lnh = self.local_head_count;
            let hd = self.cfg.head_dim;
            let ksz = self.cfg.short_conv_kernel_size;
            let hist = ksz - 1;
            let kda_c = lnh * hd;
            let conv_elems = kda_c * hist;
            let rec_elems = lnh * hd * hd;

            // O(1) KDA rollback across all `batch <= L3_VERIFY_CAP` (2..=16): restore each layer's
            // pre-verify conv + recurrent state and replay only `keep` lightweight conv + delta-rule
            // steps from saved `kda_verify_{q,k,v,f,b}` without re-running any projections or MoE.
            if lnh > 0 {
                let n_layers = self.layers.len();
                let mut keep_u = keep as u32;
                let mut c_arg = kda_c as u32;
                let mut k_arg = ksz as u32;
                let mut nh_arg = lnh as u32;
                let mut lb = self.cfg.kda_lower_bound;
                let mut zero_snap: u64 = 0;
                for l in 0..n_layers {
                    let Some(k_idx) = self.kda_idx_of_layer[l] else {
                        continue;
                    };
                    let DevAttn::Kda(kw) = &self.layers[l].attn else {
                        unreachable!();
                    };
                    let st = &self.kda_states[k_idx];
                    let vc_ref = self.verify_ckpts.as_ref().unwrap();
                    for (which, dst_conv) in [&st.q_conv, &st.k_conv, &st.v_conv].into_iter().enumerate() {
                        let conv_src = vc_ref.kda_pre_conv[k_idx].ptr() + (which * conv_elems * 4) as u64;
                        self.launch_copy_f32(conv_src, dst_conv.ptr(), conv_elems)?;
                    }

                    let mut qip = vc_ref.kda_verify_q[k_idx].ptr();
                    let mut kip = vc_ref.kda_verify_k[k_idx].ptr();
                    let mut vip = vc_ref.kda_verify_v[k_idx].ptr();
                    let mut qwp = kw.q_conv1d.as_ref().unwrap().ptr();
                    let mut kwp = kw.k_conv1d.as_ref().unwrap().ptr();
                    let mut vwp = kw.v_conv1d.as_ref().unwrap().ptr();
                    let mut qsp = st.q_conv.ptr();
                    let mut ksp = st.k_conv.ptr();
                    let mut vsp = st.v_conv.ptr();
                    let mut qop = self.scratch.kda_qc.ptr();
                    let mut kop = self.scratch.kda_kc.ptr();
                    let mut vop = self.scratch.kda_vc.ptr();
                    let mut conv_args: [*mut c_void; 16] = [
                        &mut qip as *mut _ as *mut c_void,
                        &mut kip as *mut _ as *mut c_void,
                        &mut vip as *mut _ as *mut c_void,
                        &mut qwp as *mut _ as *mut c_void,
                        &mut kwp as *mut _ as *mut c_void,
                        &mut vwp as *mut _ as *mut c_void,
                        &mut qsp as *mut _ as *mut c_void,
                        &mut ksp as *mut _ as *mut c_void,
                        &mut vsp as *mut _ as *mut c_void,
                        &mut qop as *mut _ as *mut c_void,
                        &mut kop as *mut _ as *mut c_void,
                        &mut vop as *mut _ as *mut c_void,
                        &mut keep_u as *mut _ as *mut c_void,
                        &mut c_arg as *mut _ as *mut c_void,
                        &mut k_arg as *mut _ as *mut c_void,
                        &mut zero_snap as *mut _ as *mut c_void,
                    ];
                    // SAFETY: replays `keep <= L3_VERIFY_CAP` conv steps from saved pre-verify state.
                    unsafe {
                        self.k.kda_conv1d_silu_qkv.launch((c_arg.div_ceil(256), 3, 1), (256, 1, 1), &mut conv_args)
                    }
                    .map_err(cuda_err)?;

                    let mut fp = vc_ref.kda_verify_f[k_idx].ptr();
                    let mut bp = vc_ref.kda_verify_b[k_idx].ptr();
                    let mut alp = kw.a_log.as_ref().unwrap().ptr();
                    let mut dtp = kw.dt_bias.as_ref().unwrap().ptr();
                    let mut pre_st = vc_ref.kda_pre_rec[k_idx].ptr();
                    let mut out_st = st.recurrent.ptr();
                    if hd == 128 {
                        let mut rep_args: [*mut c_void; 11] = [
                            &mut kop as *mut _ as *mut c_void,
                            &mut vop as *mut _ as *mut c_void,
                            &mut fp as *mut _ as *mut c_void,
                            &mut bp as *mut _ as *mut c_void,
                            &mut alp as *mut _ as *mut c_void,
                            &mut dtp as *mut _ as *mut c_void,
                            &mut pre_st as *mut _ as *mut c_void,
                            &mut out_st as *mut _ as *mut c_void,
                            &mut keep_u as *mut _ as *mut c_void,
                            &mut nh_arg as *mut _ as *mut c_void,
                            &mut lb as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `hd == 128`; replays `keep` delta-rule steps from `pre_st` into `out_st`.
                        unsafe { self.k.kda_recurrent_d128_replay.launch((nh_arg, 1, 1), (512, 1, 1), &mut rep_args) }
                            .map_err(cuda_err)?;
                    } else {
                        self.launch_copy_f32(pre_st, out_st, rec_elems)?;
                        let mut gp = self.scratch.kda_g.ptr();
                        let mut onp = kw.o_norm.ptr();
                        let mut op = self.scratch.kda_y.ptr();
                        let mut hd_arg = hd as u32;
                        let mut eps = self.cfg.rms_norm_eps;
                        let mut g_args: [*mut c_void; 17] = [
                            &mut qop as *mut _ as *mut c_void,
                            &mut kop as *mut _ as *mut c_void,
                            &mut vop as *mut _ as *mut c_void,
                            &mut fp as *mut _ as *mut c_void,
                            &mut bp as *mut _ as *mut c_void,
                            &mut gp as *mut _ as *mut c_void,
                            &mut alp as *mut _ as *mut c_void,
                            &mut dtp as *mut _ as *mut c_void,
                            &mut onp as *mut _ as *mut c_void,
                            &mut out_st as *mut _ as *mut c_void,
                            &mut op as *mut _ as *mut c_void,
                            &mut keep_u as *mut _ as *mut c_void,
                            &mut nh_arg as *mut _ as *mut c_void,
                            &mut hd_arg as *mut _ as *mut c_void,
                            &mut lb as *mut _ as *mut c_void,
                            &mut eps as *mut _ as *mut c_void,
                            &mut zero_snap as *mut _ as *mut c_void,
                        ];
                        // SAFETY: replays `keep` generic KDA steps from restored `out_st` (`kda_y` output discarded).
                        unsafe { self.k.kda_recurrent_generic.launch((nh_arg, 1, 1), (hd_arg, 1, 1), &mut g_args) }
                            .map_err(cuda_err)?;
                    }
                }
            }

            // Restore each CSA layer's 4-token indexer tail and replay `keep` indexer steps (~5 us).
            let ratio = self.cfg.index_compress_ratio as u32;
            let idim = self.cfg.index_head_dim;
            let rope = self.cfg.qk_rope_head_dim as u32;
            let eps = self.cfg.index_k_norm_eps;
            let theta = self.cfg.rope_theta;
            let n_layers = self.layers.len();
            for l in 0..n_layers {
                let Some(c_idx) = self.csa_idx_of_layer[l] else {
                    continue;
                };
                let DevAttn::Csa(cw) = &self.layers[l].attn else {
                    unreachable!();
                };
                let st = &self.csa_states[c_idx];
                let vc_ref = self.verify_ckpts.as_ref().unwrap();
                let tail_elems = self.cfg.index_compress_ratio * idim;
                self.launch_copy_u32(vc_ref.csa_pre_pos0[c_idx].ptr(), st.raw_pos0.ptr(), 1)?;
                self.launch_copy_u32(vc_ref.csa_pre_rope0[c_idx].ptr(), st.raw_rope0.ptr(), 3)?;
                self.launch_copy_u32(vc_ref.csa_pre_count[c_idx].ptr(), st.raw_count.ptr(), 1)?;
                self.launch_copy_f32(vc_ref.csa_pre_wk[c_idx].ptr(), st.raw_wk.ptr(), tail_elems)?;
                self.launch_copy_f32(vc_ref.csa_pre_wk_gate[c_idx].ptr(), st.raw_wk_gate.ptr(), tail_elems)?;

                let mut wkp = vc_ref.csa_verify_wk[c_idx].ptr();
                let mut wkgp = vc_ref.csa_verify_wk_gate[c_idx].ptr();
                let mut ape = cw.idx_wk_gate_ape.ptr();
                let mut knw = cw.idx_k_norm_w.ptr();
                let mut knb = cw.idx_k_norm_b.ptr();
                let mut rwk = st.raw_wk.ptr();
                let mut rwkg = st.raw_wk_gate.ptr();
                let mut rp0_p = st.raw_pos0.ptr();
                let mut rr0_p = st.raw_rope0.ptr();
                let mut rcnt_p = st.raw_count.ptr();
                let mut pk = st.pooled_keys.ptr();
                let mut p_arg = start_pos as u32;
                let mut rp_base = start_rope_pos;
                let mut rp3_null: u64 = 0;
                let mut hw_arg = (self.cfg.mrope_section[1] + self.cfg.mrope_section[2]) as u32;
                let mut b_arg = keep as u32;
                let mut r_u = ratio;
                let mut id_u = idim as u32;
                let mut rot_u = rope;
                let mut eps_a = eps;
                let mut th_a = theta;
                let mut km_u = self.kv_quant.mode_u32();
                let mut args: [*mut c_void; 22] = [
                    &mut wkp as *mut _ as *mut c_void,
                    &mut wkgp as *mut _ as *mut c_void,
                    &mut ape as *mut _ as *mut c_void,
                    &mut knw as *mut _ as *mut c_void,
                    &mut knb as *mut _ as *mut c_void,
                    &mut rwk as *mut _ as *mut c_void,
                    &mut rwkg as *mut _ as *mut c_void,
                    &mut rp0_p as *mut _ as *mut c_void,
                    &mut rr0_p as *mut _ as *mut c_void,
                    &mut rcnt_p as *mut _ as *mut c_void,
                    &mut pk as *mut _ as *mut c_void,
                    &mut p_arg as *mut _ as *mut c_void,
                    &mut rp_base as *mut _ as *mut c_void,
                    &mut rp3_null as *mut _ as *mut c_void,
                    &mut hw_arg as *mut _ as *mut c_void,
                    &mut b_arg as *mut _ as *mut c_void,
                    &mut r_u as *mut _ as *mut c_void,
                    &mut id_u as *mut _ as *mut c_void,
                    &mut rot_u as *mut _ as *mut c_void,
                    &mut eps_a as *mut _ as *mut c_void,
                    &mut th_a as *mut _ as *mut c_void,
                    &mut km_u as *mut _ as *mut c_void,
                ];
                // SAFETY: all CSA indexer buffers are sized for `keep` tokens and `kv_mode`.
                unsafe { self.k.csa_indexer_pool.launch((1, 1, 1), (128, 1, 1), &mut args) }.map_err(cuda_err)?;
            }
            self.pos = start_pos + keep;
            self.rope_pos = start_rope_pos.saturating_add(keep as u32);
        }

        if self.dspark.is_some() {
            self.dspark_inject_from_ctx(start_pos, keep)?;
        }
        Ok(())
    }

    /// Returns this rank's shard summary `(rank, world_size, local_heads, local_experts, local_vocab)`.
    pub fn shard_info(&self) -> (usize, usize, usize, usize, usize) {
        (self.rank, self.world_size, self.local_head_count, self.local_exp_count, self.local_vocab_count)
    }

    /// Greedy generation using distributed GPU argmax (and DSpark speculative verification when
    /// attached via [`attach_dspark`](Self::attach_dspark)).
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
        self.prof.reset();
        let t0 = std::time::Instant::now();
        let mut next = self.prefill_greedy(prompt)?;
        let prefill_secs = t0.elapsed().as_secs_f64();
        if self.profile && self.rank == 0 {
            let p = self.prof;
            eprintln!(
                "profile[prefill {} tok]: total={:.1}ms kda={:.1}ms csa={:.1}ms mlp={:.1}ms allreduce={:.1}ms dspark_inj={:.1}ms",
                prompt.len(),
                prefill_secs * 1e3,
                p.kda_ms,
                p.csa_ms,
                p.mlp_ms,
                p.allreduce_ms,
                p.dspark_inject_ms
            );
        }
        self.prof.reset();
        let t1 = std::time::Instant::now();
        let mut generated = Vec::with_capacity(max_new);
        let dspark_blk = self.dspark_block_size();
        let mut rounds = 0usize;
        let mut accepted_total = 0usize;
        let mut drafted_total = 0usize;
        let mut draft_ms = 0.0f64;
        let mut verify_ms = 0.0f64;
        let mut commit_ms = 0.0f64;

        while generated.len() < max_new {
            generated.push(next);
            if self.rank == 0 {
                on_token(next);
            }
            if next == eos || generated.len() >= max_new {
                break;
            }
            let room = self.max_seq.saturating_sub(self.pos + 1);
            let want = dspark_blk.min(max_new - generated.len()).min(room);
            if want > 0 {
                let td = std::time::Instant::now();
                let (drafts, _confs) = self.dspark_draft(next, want)?;
                draft_ms += td.elapsed().as_secs_f64() * 1e3;
                if !drafts.is_empty() {
                    let mut seq = Vec::with_capacity(1 + drafts.len());
                    seq.push(next);
                    seq.extend_from_slice(&drafts);
                    let tv = std::time::Instant::now();
                    let picks = self.verify_tokens_greedy(&seq)?;
                    verify_ms += tv.elapsed().as_secs_f64() * 1e3;
                    rounds += 1;
                    drafted_total += drafts.len();

                    let mut accepted = 0usize;
                    let mut bonus = None;
                    for (i, &d) in drafts.iter().enumerate() {
                        if picks[i] == d {
                            accepted += 1;
                        } else {
                            bonus = Some(picks[i]);
                            break;
                        }
                    }
                    if bonus.is_none() {
                        bonus = Some(picks[drafts.len()]);
                    }
                    accepted_total += accepted;
                    let tc = std::time::Instant::now();
                    self.commit_verified(1 + accepted)?;
                    commit_ms += tc.elapsed().as_secs_f64() * 1e3;

                    let mut hit_eos = false;
                    for &d in &drafts[..accepted] {
                        if generated.len() >= max_new {
                            break;
                        }
                        generated.push(d);
                        if self.rank == 0 {
                            on_token(d);
                        }
                        if d == eos {
                            hit_eos = true;
                            break;
                        }
                    }
                    if hit_eos || generated.len() >= max_new {
                        break;
                    }
                    next = bonus.unwrap();
                    continue;
                }
            }
            next = self.step_greedy(next)?;
        }
        let decode_secs = t1.elapsed().as_secs_f64();
        if self.rank == 0 && rounds > 0 {
            eprintln!(
                "dspark: {rounds} verify rounds, accepted {accepted_total}/{drafted_total} drafts (mean {:.2} tok/round)",
                (accepted_total + rounds) as f64 / rounds as f64
            );
            if self.profile {
                let r = rounds as f64;
                let p = self.prof;
                eprintln!(
                    "profile[decode /round]: draft={:.1}ms verify={:.1}ms (ckpt_pre={:.1} kda={:.1} csa={:.1} mlp={:.1} allreduce={:.1}) commit={:.1}ms",
                    draft_ms / r,
                    verify_ms / r,
                    p.ckpt_pre_ms / r,
                    p.kda_ms / r,
                    p.csa_ms / r,
                    p.mlp_ms / r,
                    p.allreduce_ms / r,
                    commit_ms / r,
                );
            }
        }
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
        let expert_interleaved = world_size > 1;
        let local_exp_ids = expert_ids_for_rank(cfg.num_experts, rank, world_size, expert_interleaved);
        let (local_vocab_start, local_vocab_count) = balanced_partition(cfg.vocab_size, rank, world_size);

        if let Some(parent) = out_file.parent() {
            std::fs::create_dir_all(parent).map_err(|e| ModelError::Format(format!("mkdir: {e}")))?;
        }
        let f =
            File::create(out_file).map_err(|e| ModelError::Format(format!("create {}: {e}", out_file.display())))?;
        let mut sw =
            ShardWriter { dev, w: BufWriter::with_capacity(16 * 1024 * 1024, f), dl_buf: Vec::new(), total_bytes: 0 };
        sw.write_raw(SHARD_MAGIC)?;
        // Version 2 stores group-balanced interleaved experts (`e % world_size == rank`); v1 was contiguous.
        let shard_version = if expert_interleaved { 2u32 } else { 1u32 };
        sw.write_raw(&shard_version.to_le_bytes())?;
        sw.write_raw(&(rank as u32).to_le_bytes())?;
        sw.write_raw(&(world_size as u32).to_le_bytes())?;
        sw.write_raw(&[quant_to_u8(expert_quant)])?;
        sw.write_raw(&(cfg_bytes.len() as u32).to_le_bytes())?;
        sw.write_raw(&cfg_bytes)?;

        let h = cfg.hidden_size;
        let embed_raw = weights.bytes("model.word_embeddings.weight")?;
        sw.write_blob(&embed_raw[local_vocab_start * h * 2..(local_vocab_start + local_vocab_count) * h * 2])?;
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
                if let Some(exps) = load_routed_experts(dev, &k, &weights, l, &local_exp_ids, &cfg, expert_quant)? {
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

    /// Loads a pre-sharded binary file created by [`Self::save_shard`] sequentially into GPU memory
    /// with FP32 CSA KV cache.
    pub fn load_shard(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        shard_file: &Path,
        max_seq: usize,
        comm: Arc<dyn Comm>,
    ) -> Result<Self, ModelError> {
        Self::load_shard_with_kv(dev, module, shard_file, max_seq, Ling3KvQuant::Fp32, comm)
    }

    /// Loads a pre-sharded binary file created by [`Self::save_shard`] sequentially into GPU memory
    /// with explicit CSA KV cache precision (`Fp32`, `Bf16`, or `Fp8`).
    /// Accepts both sharded and legacy full-vocab `embed_tokens` blobs transparently.
    pub fn load_shard_with_kv(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        shard_file: &Path,
        max_seq: usize,
        kv_quant: Ling3KvQuant,
        comm: Arc<dyn Comm>,
    ) -> Result<Self, ModelError> {
        let f = File::open(shard_file)
            .map_err(|e| ModelError::Format(format!("open shard {}: {e}", shard_file.display())))?;
        let mut sr = ShardReader {
            dev,
            r: BufReader::with_capacity(16 * 1024 * 1024, f),
            tmp: Vec::new(),
            bytes_read: 0,
            last_evicted: 0,
        };

        let mut magic = [0u8; 8];
        sr.read_exact(&mut magic)?;
        if &magic != SHARD_MAGIC {
            return Err(ModelError::Format(format!("invalid Ling-3.3 shard magic in {}", shard_file.display())));
        }
        let version = sr.read_u32()?;
        if version != 1 && version != 2 {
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
        let expert_interleaved = version == 2 && world_size > 1;
        let (local_exp_start, local_exp_count) = if expert_interleaved {
            (0, expert_ids_for_rank(cfg.num_experts, rank, world_size, true).len())
        } else {
            balanced_partition(cfg.num_experts, rank, world_size)
        };
        let (local_vocab_start, local_vocab_count) = balanced_partition(cfg.vocab_size, rank, world_size);

        let h = cfg.hidden_size;
        let embed =
            sr.read_devbuf_maybe_slice(cfg.vocab_size * h * 2, local_vocab_start * h * 2, local_vocab_count * h * 2)?;
        let final_norm = sr.read_devbuf()?;
        let lm_head = sr.read_devbuf()?;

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
        // Drop shard reader and its host staging buffer before allocating KV cache and scratch.
        drop(sr);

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
        let kv_row_bytes = kv_quant.kv_row_bytes(cfg.kv_lora_rank, cfg.qk_rope_head_dim);
        let pk_row_bytes = kv_quant.pk_row_bytes(cfg.index_head_dim);
        let mut csa_states = Vec::with_capacity(csa_count_layers);
        for _ in 0..csa_count_layers {
            csa_states.push(DevCsaState {
                kv_cache: DevBuf::alloc_zeroed(dev, max_seq * kv_row_bytes)?,
                raw_wk: DevBuf::alloc_zeroed(dev, cfg.index_compress_ratio * cfg.index_head_dim * 4)?,
                raw_wk_gate: DevBuf::alloc_zeroed(dev, cfg.index_compress_ratio * cfg.index_head_dim * 4)?,
                raw_pos0: DevBuf::alloc_zeroed(dev, 4)?,
                raw_rope0: DevBuf::alloc_zeroed(dev, 12)?,
                raw_count: DevBuf::alloc_zeroed(dev, 4)?,
                pooled_keys: DevBuf::alloc_zeroed(dev, max_blocks * pk_row_bytes)?,
            });
        }

        let scratch =
            Scratch::alloc(dev, &cfg, &layers, max_seq, local_head_count, local_exp_count, local_vocab_count)?;
        if world_size > 1 {
            // SAFETY: `scratch.ar_bf16` and `scratch.ar_f32` live inside `Ling3Cuda` and are
            // explicitly unregistered in `Drop::drop` before `scratch` drops.
            unsafe {
                comm.register_direct_buf(scratch.ar_bf16.host_ptr(), scratch.ar_bf16.byte_len());
                comm.register_direct_buf(scratch.ar_f32.host_ptr(), scratch.ar_f32.byte_len());
            }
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
            expert_interleaved,
            local_vocab_start,
            local_vocab_count,
            kv_quant,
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
            scratch,
            no_cuda_graphs: std::env::var_os("DLUTH_NO_CUDA_GRAPHS").is_some(),
            bf16_ar_min_batch: std::env::var("DLUTH_LING3_BF16_AR_MIN").ok().and_then(|s| s.parse().ok()).unwrap_or(32),
            profile: std::env::var_os("DLUTH_LING3_PROFILE").is_some(),
            prof: Ling3Profile::default(),
            segment_graphs: HashMap::new(),
            verify_ckpts: None,
            dspark: None,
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
    bytes_read: u64,
    last_evicted: u64,
}

impl<'d> ShardReader<'d> {
    fn io_err(e: std::io::Error) -> ModelError {
        ModelError::Format(format!("read shard: {e}"))
    }

    fn read_exact(&mut self, dst: &mut [u8]) -> Result<(), ModelError> {
        self.r.read_exact(dst).map_err(Self::io_err)?;
        self.bytes_read += dst.len() as u64;
        self.maybe_evict_page_cache();
        Ok(())
    }

    fn maybe_evict_page_cache(&mut self) {
        // On unified-memory systems (GB10), drop already-uploaded shard pages from the Linux page
        // cache every 512 MiB so a ~103 GiB shard does not double-buffer against GPU allocations.
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            const EVICT_STEP: u64 = 512 * 1024 * 1024;
            if self.bytes_read.saturating_sub(self.last_evicted) >= EVICT_STEP {
                let len = self.bytes_read.saturating_sub(16 * 1024 * 1024) as libc::off_t;
                if len > 0 {
                    // SAFETY: `self.r.get_ref()` owns a valid open file descriptor; `posix_fadvise`
                    // with `POSIX_FADV_DONTNEED` is an advisory hint that cannot corrupt file state.
                    unsafe {
                        libc::posix_fadvise(self.r.get_ref().as_raw_fd(), 0, len, libc::POSIX_FADV_DONTNEED);
                    }
                    self.last_evicted = self.bytes_read;
                }
            }
        }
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
        self.bytes_read += n as u64;
        self.maybe_evict_page_cache();
        DevBuf::upload(self.dev, &self.tmp)
    }

    /// Reads either an already-sharded blob (`n == slice_len`) or slices `[slice_off..slice_off + slice_len]`
    /// from a legacy full-size blob (`n == full_len`) by seeking directly past unowned bytes.
    fn read_devbuf_maybe_slice(
        &mut self,
        full_len: usize,
        slice_off: usize,
        slice_len: usize,
    ) -> Result<DevBuf<'d>, ModelError> {
        let n = self.read_u64()? as usize;
        if n == slice_len {
            self.tmp.resize(n, 0);
            self.r.read_exact(&mut self.tmp).map_err(Self::io_err)?;
            self.bytes_read += n as u64;
            self.maybe_evict_page_cache();
            DevBuf::upload(self.dev, &self.tmp)
        } else if n == full_len {
            if slice_off > 0 {
                self.r.seek(SeekFrom::Current(slice_off as i64)).map_err(Self::io_err)?;
            }
            self.tmp.resize(slice_len, 0);
            self.r.read_exact(&mut self.tmp).map_err(Self::io_err)?;
            let tail = full_len - slice_off - slice_len;
            if tail > 0 {
                self.r.seek(SeekFrom::Current(tail as i64)).map_err(Self::io_err)?;
            }
            self.bytes_read += n as u64;
            self.maybe_evict_page_cache();
            DevBuf::upload(self.dev, &self.tmp)
        } else {
            Err(ModelError::Format(format!(
                "shard blob size {n} matches neither sharded ({slice_len}) nor full ({full_len}) length"
            )))
        }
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

    fn rope_pos(&self) -> u32 {
        self.rope_pos
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.rope_pos = 0;
        if let Some(vc) = &mut self.verify_ckpts {
            vc.pending_len = 0;
        }
        let zero_gpu = |ptr: u64, elems: usize| {
            let mut p = ptr;
            let mut n = elems as u32;
            let mut args: [*mut c_void; 2] = [&mut p as *mut _ as *mut c_void, &mut n as *mut _ as *mut c_void];
            // SAFETY: `ptr` points to a device buffer of at least `elems` 32-bit words.
            let _ = unsafe { self.k.zero_f32.launch((n.div_ceil(256), 1, 1), (256, 1, 1), &mut args) };
        };
        let conv_hist = self.local_head_count.max(1) * self.cfg.head_dim * (self.cfg.short_conv_kernel_size - 1);
        let rec_elems = self.local_head_count.max(1) * self.cfg.head_dim * self.cfg.head_dim;
        for st in &self.kda_states {
            zero_gpu(st.q_conv.ptr(), conv_hist);
            zero_gpu(st.k_conv.ptr(), conv_hist);
            zero_gpu(st.v_conv.ptr(), conv_hist);
            zero_gpu(st.recurrent.ptr(), rec_elems);
        }
        for st in &self.csa_states {
            zero_gpu(st.raw_pos0.ptr(), 1);
            zero_gpu(st.raw_rope0.ptr(), 3);
            zero_gpu(st.raw_count.ptr(), 1);
        }
        if let Some(ds) = &mut self.dspark {
            ds.pos = 0;
            let swa_elems = ds.cfg.swa_window_size * ds.cfg.kv_cache_dim();
            for layer in &ds.layers {
                zero_gpu(layer.swa_kv_cache.ptr(), swa_elems);
            }
        }
    }

    fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        let mut out = self.forward_chunk(&[token], true, false)?;
        Ok(out.pop().unwrap())
    }

    fn prefill(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill requires at least one token".into()));
        }
        let swa_win = self.dspark.as_ref().map_or(0, |d| d.cfg.swa_window_size);
        let mut offset = 0usize;
        let mut last = Vec::new();
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            let is_last = end == tokens.len();
            let inject_dspark = swa_win > 0 && (tokens.len() - end) < swa_win;
            self.forward_chunk_body(&tokens[offset..end], false, inject_dspark)?;
            if is_last {
                let lm_rows = self.launch_lm_head_rows(true, end - offset)?;
                last = self.download_full_logits_rows(lm_rows)?.pop().unwrap();
            }
            offset = end;
        }
        Ok(last)
    }

    fn prefill_chunk(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let swa_win = self.dspark.as_ref().map_or(0, |d| d.cfg.swa_window_size);
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            let inject_dspark = swa_win > 0 && (tokens.len() - end) < swa_win;
            self.forward_chunk_body(&tokens[offset..end], false, inject_dspark)?;
            offset = end;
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
        let h = self.cfg.hidden_size;
        let img_id = self.cfg.image_token_id;
        let vid_id = self.cfg.video_token_id;
        let swa_win = self.dspark.as_ref().map_or(0, |d| d.cfg.swa_window_size);
        let mut offset = 0usize;
        let mut vis_offset = 0usize;
        let mut last_logits = Vec::new();
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            let chunk_toks = &tokens[offset..end];
            let chunk_rope = &rope_positions[offset..end];
            let chunk_vis_count = chunk_toks.iter().filter(|&&t| Some(t) == img_id || Some(t) == vid_id).count();
            let vis_slice_end = (vis_offset + chunk_vis_count) * h;
            if vis_slice_end > visual_embeds.len() {
                return Err(ModelError::Format("visual_embeds shorter than visual placeholders".into()));
            }
            let chunk_vis = &visual_embeds[vis_offset * h..vis_slice_end];
            let inject_dspark = swa_win > 0 && (tokens.len() - end) < swa_win;
            self.forward_chunk_body_ext(chunk_toks, Some((chunk_vis, chunk_rope)), false, inject_dspark)?;
            if compute_logits && end == tokens.len() {
                let lm_rows = self.launch_lm_head_rows(true, chunk_toks.len())?;
                last_logits = self.download_full_logits_rows(lm_rows)?.pop().unwrap();
            }
            vis_offset += chunk_vis_count;
            offset = end;
        }
        if vis_offset * h != visual_embeds.len() {
            return Err(ModelError::Format("visual_embeds longer than visual placeholders".into()));
        }
        Ok(last_logits)
    }

    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        let mut all = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;
        let single_chunk = tokens.len() <= L3_GRAPH_MAX_BATCH;
        let step_cap = self.scratch.max_batch.min(L3_GRAPH_MAX_BATCH);
        while offset < tokens.len() {
            let end = (offset + step_cap).min(tokens.len());
            all.extend(self.forward_chunk(&tokens[offset..end], false, single_chunk)?);
            offset = end;
        }
        Ok(all)
    }

    fn step_greedy(&mut self, token: u32) -> Result<u32, ModelError> {
        self.forward_chunk_body(&[token], false, true)?;
        Ok(self.compute_greedy_rows(true, 1)?.pop().unwrap())
    }

    fn prefill_greedy(&mut self, tokens: &[u32]) -> Result<u32, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill requires at least one token".into()));
        }
        let swa_win = self.dspark.as_ref().map_or(0, |d| d.cfg.swa_window_size);
        let mut offset = 0usize;
        let mut last = 0u32;
        while offset < tokens.len() {
            let end = (offset + self.scratch.max_batch).min(tokens.len());
            let is_last = end == tokens.len();
            let inject_dspark = swa_win > 0 && (tokens.len() - end) < swa_win;
            self.forward_chunk_body(&tokens[offset..end], false, inject_dspark)?;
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
        let single_chunk = tokens.len() <= L3_GRAPH_MAX_BATCH;
        let step_cap = self.scratch.max_batch.min(L3_GRAPH_MAX_BATCH);
        while offset < tokens.len() {
            let end = (offset + step_cap).min(tokens.len());
            self.forward_chunk_body(&tokens[offset..end], single_chunk, false)?;
            all.extend(self.compute_greedy_rows(false, end - offset)?);
            offset = end;
        }
        Ok(all)
    }

    fn step_near(&mut self, token: u32, delta: f32) -> Result<Option<Vec<(u32, f32)>>, ModelError> {
        self.forward_chunk_body(&[token], false, true)?;
        Ok(Some(self.compute_near_rows(true, 1, delta)?.pop().unwrap()))
    }

    fn verify_tokens_near(&mut self, tokens: &[u32], delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        if tokens.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let mut all = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;
        let single_chunk = tokens.len() <= L3_GRAPH_MAX_BATCH;
        let step_cap = self.scratch.max_batch.min(L3_GRAPH_MAX_BATCH);
        while offset < tokens.len() {
            let end = (offset + step_cap).min(tokens.len());
            self.forward_chunk_body(&tokens[offset..end], single_chunk, false)?;
            all.extend(self.compute_near_rows(false, end - offset, delta)?);
            offset = end;
        }
        Ok(Some(all))
    }

    fn dspark_block_size(&self) -> usize {
        self.dspark.as_ref().map_or(0, |d| d.cfg.block_size)
    }

    fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        self.dspark_draft_gpu(last_token, max_drafts)
    }

    fn supports_commit_verified(&self) -> bool {
        true
    }

    fn verify_cap(&self) -> usize {
        L3_GRAPH_MAX_BATCH
    }

    fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        self.commit_verified_gpu(keep)
    }

    fn estimate_snapshot_bytes(&self) -> usize {
        let conv_hist = self.local_head_count.max(1) * self.cfg.head_dim * (self.cfg.short_conv_kernel_size - 1);
        let rec_elems = self.local_head_count.max(1) * self.cfg.head_dim * self.cfg.head_dim;
        let kda_bytes = self.kda_states.len() * (3 * conv_hist + rec_elems) * 4;
        let kv_stride = self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim;
        let ratio = self.cfg.index_compress_ratio;
        let idim = self.cfg.index_head_dim;
        let complete = self.pos / ratio;
        let csa_bytes = self.csa_states.len()
            * (self.pos * kv_stride + complete * idim + ratio * (2 * idim + self.cfg.qk_rope_head_dim))
            * 4;
        let dspark_bytes =
            self.dspark.as_ref().map_or(0, |ds| ds.layers.len() * ds.cfg.swa_window_size * ds.cfg.kv_cache_dim() * 4);
        kda_bytes + csa_bytes + dspark_bytes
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

        let kvlora = self.cfg.kv_lora_rank;
        let rope = self.cfg.qk_rope_head_dim;
        let kv_stride = kvlora + rope;
        let kv_rb = self.kv_quant.kv_row_bytes(kvlora, rope);
        let ratio = self.cfg.index_compress_ratio;
        let idim = self.cfg.index_head_dim;
        let pk_rb = self.kv_quant.pk_row_bytes(idim);
        let half_rope = rope / 2;
        let complete = self.pos / ratio;
        let mut csa = Vec::with_capacity(self.csa_states.len());
        for st in &self.csa_states {
            let mut kv_cache = vec![0.0f32; self.pos * kv_stride];
            if self.pos > 0 {
                match self.kv_quant {
                    Ling3KvQuant::Fp32 => {
                        self.dev.download(&st.kv_cache.buf, f32_as_bytes_mut(&mut kv_cache)).map_err(cuda_err)?;
                    }
                    Ling3KvQuant::Bf16 => {
                        let mut raw = vec![0u8; self.pos * kv_rb];
                        self.dev.download(&st.kv_cache.buf, &mut raw).map_err(cuda_err)?;
                        for (dst, ch) in kv_cache.iter_mut().zip(raw.as_chunks::<2>().0) {
                            *dst = bf16_to_f32(u16::from_le_bytes(*ch));
                        }
                    }
                    Ling3KvQuant::Fp8 => {
                        let mut raw = vec![0u8; self.pos * kv_rb];
                        self.dev.download(&st.kv_cache.buf, &mut raw).map_err(cuda_err)?;
                        for r in 0..self.pos {
                            let row = &raw[r * kv_rb..(r + 1) * kv_rb];
                            let sc_off = kvlora + rope * 2;
                            let sc =
                                f32::from_le_bytes([row[sc_off], row[sc_off + 1], row[sc_off + 2], row[sc_off + 3]]);
                            let dst = &mut kv_cache[r * kv_stride..(r + 1) * kv_stride];
                            for i in 0..kvlora {
                                dst[i] = e4m3_to_f32(row[i]) * sc;
                            }
                            for i in 0..rope {
                                let lo = row[kvlora + i * 2];
                                let hi = row[kvlora + i * 2 + 1];
                                dst[kvlora + i] = bf16_to_f32(u16::from_le_bytes([lo, hi]));
                            }
                        }
                    }
                }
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
            if complete > 0 {
                match self.kv_quant {
                    Ling3KvQuant::Fp32 => {
                        self.dev.download(&st.pooled_keys.buf, f32_as_bytes_mut(&mut pooled_keys)).map_err(cuda_err)?;
                    }
                    Ling3KvQuant::Bf16 => {
                        let mut raw = vec![0u8; complete * pk_rb];
                        self.dev.download(&st.pooled_keys.buf, &mut raw).map_err(cuda_err)?;
                        for (dst, ch) in pooled_keys.iter_mut().zip(raw.as_chunks::<2>().0) {
                            *dst = bf16_to_f32(u16::from_le_bytes(*ch));
                        }
                    }
                    Ling3KvQuant::Fp8 => {
                        let mut raw = vec![0u8; complete * pk_rb];
                        self.dev.download(&st.pooled_keys.buf, &mut raw).map_err(cuda_err)?;
                        for b in 0..complete {
                            let row = &raw[b * pk_rb..(b + 1) * pk_rb];
                            let sc = f32::from_le_bytes([row[idim], row[idim + 1], row[idim + 2], row[idim + 3]]);
                            let dst = &mut pooled_keys[b * idim..(b + 1) * idim];
                            for i in 0..idim {
                                dst[i] = e4m3_to_f32(row[i]) * sc;
                            }
                        }
                    }
                }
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
        let dspark_snap = if let Some(ds) = &self.dspark {
            let swa_elems = ds.cfg.swa_window_size * ds.cfg.kv_cache_dim();
            let mut kv_caches = Vec::with_capacity(ds.layers.len());
            for layer in &ds.layers {
                let mut buf = vec![0.0f32; swa_elems];
                self.dev.download(&layer.swa_kv_cache.buf, f32_as_bytes_mut(&mut buf)).map_err(cuda_err)?;
                kv_caches.push(buf);
            }
            Some(Ling3DsparkSnapshot { pos: ds.pos, kv_caches })
        } else {
            None
        };
        Ok(Ling3Snapshot { id: 0, pos: self.pos, rope_pos: self.rope_pos, kda, csa, dspark: dspark_snap })
    }

    fn restore(&mut self, snap: &Ling3Snapshot) -> Result<(), ModelError> {
        if snap.kda.len() != self.kda_states.len() || snap.csa.len() != self.csa_states.len() {
            return Err(ModelError::Format("Ling3Snapshot layer count mismatch".into()));
        }
        self.pos = snap.pos;
        self.rope_pos = snap.rope_pos;
        if let Some(vc) = &mut self.verify_ckpts {
            vc.pending_len = 0;
        }
        for (dst, src) in self.kda_states.iter().zip(&snap.kda) {
            self.dev.upload(&dst.q_conv.buf, f32_as_bytes(&src.q_conv)).map_err(cuda_err)?;
            self.dev.upload(&dst.k_conv.buf, f32_as_bytes(&src.k_conv)).map_err(cuda_err)?;
            self.dev.upload(&dst.v_conv.buf, f32_as_bytes(&src.v_conv)).map_err(cuda_err)?;
            self.dev.upload(&dst.recurrent.buf, f32_as_bytes(&src.recurrent)).map_err(cuda_err)?;
        }
        let kvlora = self.cfg.kv_lora_rank;
        let rope = self.cfg.qk_rope_head_dim;
        let kv_stride = kvlora + rope;
        let kv_rb = self.kv_quant.kv_row_bytes(kvlora, rope);
        let idim = self.cfg.index_head_dim;
        let pk_rb = self.kv_quant.pk_row_bytes(idim);
        for (dst, src) in self.csa_states.iter().zip(&snap.csa) {
            if !src.kv_cache.is_empty() {
                match self.kv_quant {
                    Ling3KvQuant::Fp32 => {
                        self.dev.upload(&dst.kv_cache.buf, f32_as_bytes(&src.kv_cache)).map_err(cuda_err)?;
                    }
                    Ling3KvQuant::Bf16 => {
                        let mut raw = Vec::with_capacity(src.kv_cache.len() * 2);
                        for &v in &src.kv_cache {
                            raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                        }
                        self.dev.upload(&dst.kv_cache.buf, &raw).map_err(cuda_err)?;
                    }
                    Ling3KvQuant::Fp8 => {
                        let n_rows = src.kv_cache.len() / kv_stride;
                        let mut raw = vec![0u8; n_rows * kv_rb];
                        for r in 0..n_rows {
                            let srow = &src.kv_cache[r * kv_stride..(r + 1) * kv_stride];
                            let drow = &mut raw[r * kv_rb..(r + 1) * kv_rb];
                            let amax = srow[..kvlora].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            let sc = (amax / 448.0).max(1e-12);
                            let inv = 1.0 / sc;
                            for i in 0..kvlora {
                                drow[i] = f32_to_e4m3((srow[i] * inv).clamp(-448.0, 448.0));
                            }
                            for i in 0..rope {
                                let b = f32_to_bf16(srow[kvlora + i]).to_le_bytes();
                                drow[kvlora + i * 2] = b[0];
                                drow[kvlora + i * 2 + 1] = b[1];
                            }
                            let sc_off = kvlora + rope * 2;
                            drow[sc_off..sc_off + 4].copy_from_slice(&sc.to_le_bytes());
                        }
                        self.dev.upload(&dst.kv_cache.buf, &raw).map_err(cuda_err)?;
                    }
                }
            }
            self.dev.upload(&dst.raw_wk.buf, f32_as_bytes(&src.raw_wk)).map_err(cuda_err)?;
            self.dev.upload(&dst.raw_wk_gate.buf, f32_as_bytes(&src.raw_wk_gate)).map_err(cuda_err)?;
            let raw_count_u = [src.raw_count as u32];
            let raw_pos0_u = [snap.pos.saturating_sub(src.raw_count) as u32];
            let r0 = snap.rope_pos.saturating_sub(src.raw_count as u32);
            let raw_rope0_u = [r0, r0, r0];
            self.dev.upload(&dst.raw_count.buf, u32_as_bytes(&raw_count_u)).map_err(cuda_err)?;
            self.dev.upload(&dst.raw_pos0.buf, u32_as_bytes(&raw_pos0_u)).map_err(cuda_err)?;
            self.dev.upload(&dst.raw_rope0.buf, u32_as_bytes(&raw_rope0_u)).map_err(cuda_err)?;
            if !src.pooled_keys.is_empty() {
                match self.kv_quant {
                    Ling3KvQuant::Fp32 => {
                        self.dev.upload(&dst.pooled_keys.buf, f32_as_bytes(&src.pooled_keys)).map_err(cuda_err)?;
                    }
                    Ling3KvQuant::Bf16 => {
                        let mut raw = Vec::with_capacity(src.pooled_keys.len() * 2);
                        for &v in &src.pooled_keys {
                            raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                        }
                        self.dev.upload(&dst.pooled_keys.buf, &raw).map_err(cuda_err)?;
                    }
                    Ling3KvQuant::Fp8 => {
                        let n_blks = src.pooled_keys.len() / idim;
                        let mut raw = vec![0u8; n_blks * pk_rb];
                        for b in 0..n_blks {
                            let srow = &src.pooled_keys[b * idim..(b + 1) * idim];
                            let drow = &mut raw[b * pk_rb..(b + 1) * pk_rb];
                            let amax = srow.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
                            let sc = (amax / 448.0).max(1e-12);
                            let inv = 1.0 / sc;
                            for i in 0..idim {
                                drow[i] = f32_to_e4m3((srow[i] * inv).clamp(-448.0, 448.0));
                            }
                            drow[idim..idim + 4].copy_from_slice(&sc.to_le_bytes());
                        }
                        self.dev.upload(&dst.pooled_keys.buf, &raw).map_err(cuda_err)?;
                    }
                }
            }
        }
        if let (Some(ds), Some(ds_snap)) = (&mut self.dspark, &snap.dspark) {
            ds.pos = ds_snap.pos;
            for (layer, src) in ds.layers.iter().zip(&ds_snap.kv_caches) {
                self.dev.upload(&layer.swa_kv_cache.buf, f32_as_bytes(src)).map_err(cuda_err)?;
            }
        }
        self.dev.synchronize().map_err(cuda_err)?;
        Ok(())
    }
}

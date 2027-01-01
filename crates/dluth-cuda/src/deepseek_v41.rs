//! CUDA (Blackwell `sm_121a`) backend for DeepSeek-V4.1-Flash.
//!
//! Optimized for GB10 unified memory bandwidth and multi-node `EP=N` scaling:
//! - Only this rank's routed expert slice `[r * per_rank .. (r + 1) * per_rank)` is uploaded to GPU,
//! - 188.83 GiB MXFP8 Engram tables stay on NVMe via [`EngramTable`] (~0 GiB RAM),
//! - `wo_a` stays in native 2D FP8 + UE8M0 (saving 4.03 GiB VRAM/Spark vs f32, bit-exact BF16 rounding),
//! - Lagged 4-stream mHC Sinkhorn-Knopp (`ds_hc_mixes`), top-k routing (`ds_router_choose`),
//!   fused device-driven routed MoE (`ds_mxfp4_gate_up_silu_routed` + `ds_mxfp4_down_routed`),
//!   and direct 2-buffer register-resident sparse attention (`ds_sparse_attn_token`) run on GPU
//!   with zero per-layer host round-trips for streams, routing, or KV gathering.

use crate::device::{CudaDevice, CudaGraphExec, MappedBuffer};
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, Backend, Buffer};
use dluth_kernels::{
    deepseek_attn::{self, CompressorState},
    deepseek_engram::EngramLayout,
    deepseek_hc,
};
use dluth_model::comm::{Comm, SingleRankComm};
use dluth_model::deepseek_v41::config::{
    validate_dspark_weights, validate_weights, DeepseekV41Config, DeepseekV41WeightFormat, ScoringFunc,
};
use dluth_model::deepseek_v41::engram::build_compressed_token_map;
use dluth_model::deepseek_v41::engram_io::{EngramOpts, EngramTable};
use dluth_model::deepseek_v41::model::{DeepseekV41Model, DeepseekV41Snapshot};
use dluth_model::inkling::sample::splitmix64_next;
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

fn cuda_err(e: impl std::fmt::Display) -> ModelError {
    ModelError::Device(e.to_string())
}

fn u16_as_bytes(s: &[u16]) -> &[u8] {
    // SAFETY: `u16` has no padding bytes and any bit pattern is valid as `u8`; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn u16_as_bytes_mut(s: &mut [u16]) -> &mut [u8] {
    // SAFETY: `u16` has no padding bytes and `s` is exclusively borrowed; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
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

fn i32_as_bytes(s: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding bytes and any bit pattern is valid as `u8`; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn u64_as_bytes(s: &[u64]) -> &[u8] {
    // SAFETY: `u64` has no padding bytes; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn load_f32_vec(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let info = w.info(name)?;
    let bytes = w.bytes(name)?;
    Ok(match info.dtype {
        dluth_core::DType::F32 => bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        dluth_core::DType::BF16 => {
            bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect()
        }
        other => return Err(ModelError::Format(format!("{name}: unexpected dtype {other:?}"))),
    })
}

fn alloc_upload(dev: &CudaDevice, bytes: &[u8]) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(bytes.len()).map_err(cuda_err)?;
    if let Err(e) = dev.upload(&buf, bytes) {
        let _ = dev.free(buf);
        return Err(cuda_err(e));
    }
    Ok(buf)
}

fn alloc_upload_f32(dev: &CudaDevice, data: &[f32]) -> Result<Buffer, ModelError> {
    alloc_upload(dev, f32_as_bytes(data))
}

fn alloc_zeroed(dev: &CudaDevice, bytes: usize) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(bytes).map_err(cuda_err)?;
    let zeros = vec![0u8; bytes];
    if let Err(e) = dev.upload(&buf, &zeros) {
        let _ = dev.free(buf);
        return Err(cuda_err(e));
    }
    Ok(buf)
}

/// Balanced uneven partition of `total` units across `world_size` ranks (`(start, count)`).
/// Ranks `< total % world_size` receive one extra unit (e.g. `8` o_groups across `3` ranks -> `(3, 3, 2)`).
fn balanced_partition(total: usize, rank: usize, world_size: usize) -> (usize, usize) {
    let base = total / world_size;
    let rem = total % world_size;
    let start = rank * base + rank.min(rem);
    let count = base + usize::from(rank < rem);
    (start, count)
}

/// Estimates total CUDA device bytes required per rank (worst-case rank 0) at `world_size` and `max_seq`.
pub fn estimate_device_bytes(cfg: &DeepseekV41Config, max_seq: usize, world_size: usize) -> usize {
    let w = world_size.max(1);
    let h = cfg.hidden_size;
    let d = cfg.head_dim;
    let inter = cfg.moe_intermediate_size;
    let per_rank = cfg.n_routed_experts / w;
    let n_layers = cfg.num_hidden_layers;
    let (_, max_o_groups) = balanced_partition(cfg.o_groups, 0, w);
    let max_local_heads = max_o_groups * cfg.heads_per_o_group();
    let (_, max_shared_blocks) = balanced_partition(inter / 32, 0, w);
    let max_shared = max_shared_blocks * 32;
    let (_, max_vocab) = balanced_partition(cfg.vocab_size, 0, w);

    let expert_bytes = match cfg.weight_format {
        DeepseekV41WeightFormat::Fp8Mxfp4 => {
            let mat = inter * (h / 2) + inter * (h / 32);
            let down = h * (inter / 2) + h * (inter / 32);
            n_layers * per_rank * (2 * mat + down)
        }
        DeepseekV41WeightFormat::Bf16 => n_layers * per_rank * 3 * inter * h * 2,
    };
    let dense_elem_bytes = match cfg.weight_format {
        DeepseekV41WeightFormat::Fp8Mxfp4 => 1,
        DeepseekV41WeightFormat::Bf16 => 2,
    };
    let attn_per_layer = (cfg.q_lora_rank * h
        + max_local_heads * d * cfg.q_lora_rank
        + d * h
        + h * max_o_groups * cfg.o_lora_rank
        + max_o_groups * cfg.o_lora_rank * cfg.heads_per_o_group() * d)
        * dense_elem_bytes;
    let shared_per_layer = 3 * max_shared * h * dense_elem_bytes;
    let embed_and_head = (cfg.vocab_size + max_vocab) * h * 2;
    let win_kv = n_layers * cfg.sliding_window * d * 4;
    let packed_fp4_kv = d == 512 && cfg.index_head_dim == 128 && cfg.index_n_heads <= 32;
    let ckv_row_bytes = if packed_fp4_kv { 288 } else { d * 2 };
    let ik_row_bytes = if packed_fp4_kv { 80 } else { cfg.index_head_dim * 2 };
    let comp_kv: usize = cfg
        .kv_source_layer_ids
        .iter()
        .map(|&l| {
            let slots = max_seq / cfg.compress_ratios[l].max(1) + 1;
            slots * (ckv_row_bytes + ik_row_bytes)
        })
        .sum();
    let dspark_bytes = if cfg.num_nextn_predict_layers > 0 && cfg.dspark_block_size > 0 {
        let (_, mtp_per_rank) = balanced_partition(cfg.dspark_n_routed_experts, 0, w);
        let mtp_l = cfg.num_nextn_predict_layers;
        let mtp_exp = match cfg.weight_format {
            DeepseekV41WeightFormat::Fp8Mxfp4 => {
                let mat = inter * (h / 2) + inter * (h / 32);
                let down = h * (inter / 2) + h * (inter / 32);
                mtp_l * mtp_per_rank * (2 * mat + down)
            }
            DeepseekV41WeightFormat::Bf16 => mtp_l * mtp_per_rank * 3 * inter * h * 2,
        };
        let main_proj = cfg.dspark_target_layer_ids.len() * h * h * dense_elem_bytes;
        let markov = (cfg.vocab_size + max_vocab) * cfg.dspark_markov_rank * 2;
        let mtp_win_kv = mtp_l * cfg.sliding_window * d * 4;
        mtp_exp + mtp_l * (attn_per_layer + shared_per_layer) + main_proj + markov + mtp_win_kv
    } else {
        0
    };
    expert_bytes + n_layers * (attn_per_layer + shared_per_layer) + embed_and_head + win_kv + comp_kv + dspark_bytes
}

fn scores_scratch_elems(score_stride: usize) -> usize {
    (INDEX_SCORE_LARGE_SUB_BATCH * score_stride)
        .max(INDEX_SCORE_SUB_BATCH * score_stride.min(INDEX_SCORE_LARGE_THRESHOLD + 4))
}

fn block_scores_scratch_elems(block_score_stride: usize, block_size: usize) -> usize {
    let small_stride =
        (INDEX_SCORE_LARGE_THRESHOLD.div_ceil(block_size.max(1)).max(4).next_multiple_of(4)).min(block_score_stride);
    (INDEX_SCORE_LARGE_SUB_BATCH * block_score_stride).max(INDEX_SCORE_SUB_BATCH * small_stride)
}

/// Estimates CUDA scratch + DSpark working-set bytes allocated per rank (worst-case rank 0)
/// at `world_size` and `max_seq`.
pub fn estimate_scratch_bytes(cfg: &DeepseekV41Config, max_seq: usize, world_size: usize) -> usize {
    let w = world_size.max(1);
    let h = cfg.hidden_size;
    let d = cfg.head_dim;
    let hc = cfg.hc_mult;
    let inter = cfg.moe_intermediate_size;
    let mb = MAX_PREFILL_BATCH.min(max_seq).max(1);
    let (_, local_o_groups) = balanced_partition(cfg.o_groups, 0, w);
    let local_heads = local_o_groups * cfg.heads_per_o_group();
    let local_wo_rows = local_o_groups * cfg.o_lora_rank;
    let (_, shared_blocks) = balanced_partition(inter / 32, 0, w);
    let shared_count = shared_blocks * 32;
    let (_, vocab_count) = balanced_partition(cfg.vocab_size, 0, w);
    let use_tp_moe = w > 1
        && cfg.n_routed_experts.is_multiple_of(w)
        && inter.is_multiple_of(32)
        && std::env::var_os("DLUTH_EP_MOE").is_none();
    let routed_local_inter = if use_tp_moe { balanced_partition(inter / 32, 0, w).1 * 32 } else { inter };

    let packed_fp4_kv = d == 512 && cfg.index_head_dim == 128 && cfg.index_n_heads <= 32;
    let ik_row_bytes = if packed_fp4_kv { 80 } else { cfg.index_head_dim * 2 };
    let max_engram_in = if cfg.engram_layer_ids.is_empty() {
        1
    } else {
        cfg.engram_max_ngram_size.saturating_sub(1).max(1) * cfg.engram_n_heads * cfg.engram_head_dim
    };
    let max_main_hidden = cfg.dspark_target_layer_ids.len() * h;
    let max_quant_len = h
        .max(inter)
        .max(cfg.q_lora_rank)
        .max(local_heads * d)
        .max(local_wo_rows)
        .max(max_engram_in)
        .max(max_main_hidden);
    let top_k = cfg.num_experts_per_tok.max(cfg.dspark_num_experts_per_tok);
    let max_gate_experts = cfg.n_routed_experts.max(cfg.dspark_n_routed_experts);
    let max_comp_slots =
        cfg.kv_source_layer_ids.iter().map(|&l| max_seq / cfg.compress_ratios[l].max(1) + 1).max().unwrap_or(1);
    let cand_cap = cfg.candidate_topk_blocks.saturating_mul(cfg.candidate_block_size).min(max_comp_slots).max(1);
    let score_stride = max_comp_slots.max(cand_cap).next_multiple_of(4);
    let block_score_stride = (max_comp_slots / cfg.candidate_block_size.max(1) + 2).max(1).next_multiple_of(4);
    let all_idxs_stride = cfg.sliding_window + cfg.index_topk.max(cfg.dspark_block_size) + 1;
    let can_smem_mxf4 = matches!(cfg.weight_format, DeepseekV41WeightFormat::Fp8Mxfp4)
        && h.is_multiple_of(128)
        && routed_local_inter.is_multiple_of(128);
    let moe_partials_b = if can_smem_mxf4 { mb.min(16) } else { mb };
    let moe_act_elems = if can_smem_mxf4 {
        (mb * shared_count).max(mb.min(16) * top_k * routed_local_inter).max(1)
    } else {
        mb * top_k * routed_local_inter.max(shared_count).max(1)
    };
    let max_t32 = max_gate_experts + (mb * top_k) / 32 + 1;
    let max_t64 = max_gate_experts + (mb * top_k) / 64 + 1;
    let shard_pairs_per_tok = cfg.index_topk.max(cfg.dspark_block_size)
        + if cfg.candidate_source_layer_id.is_some() { cfg.candidate_topk_blocks } else { 0 };

    let mut total = 0usize;
    total += mb * 4; // tokens_u32
    total += 2 * mb * hc * h * 4; // streams + next_streams
    total += 2 * mb * h * 4; // collapsed + normed
    total += mb * max_quant_len * 4; // quant_tmp
    total += mb * max_quant_len; // quant_e4m3
    total += mb * (max_quant_len / 32).max(1) * 4; // quant_scales
    total += 2 * mb * cfg.q_lora_rank * 4; // qr_raw + qr
    total += 2 * mb * (local_heads * d).max(1) * 4; // q + attn_o
    total += 2 * mb * d * 4; // wkv_raw + wkv
    total += MAX_ATTN_PARTIAL_SLOTS * ((local_heads * d).max(1) + 2 * local_heads.max(1)) * 4; // attn_partial_*
    total += mb * local_wo_rows.max(1) * 4; // wo_mid
    total += mb * h * 4; // attn_out
    total += mb * max_gate_experts * 4; // gate_logits
    total += 2 * mb * top_k * 4; // chosen_ids + chosen_weights
    total += 2 * mb * shared_count.max(1) * 4; // moe_g + moe_u
    total += moe_act_elems * 4; // moe_act
    let moe_q = mb * top_k * routed_local_inter.max(shared_count).max(1);
    total += moe_q + (moe_q / 32).max(1); // moe_act_e4m3 + moe_act_scales
    total += mb * h * 4; // moe_out
    total += moe_partials_b * top_k * h * 4; // moe_partials
    total += 4 * MAX_MOE_GROUP_SLOTS * 4 + 4; // moe_grp_*
    total += (3 * max_t32 + 1 + 3 * max_t64 + 1) * 4; // moe_t32_* + moe_t64_*
    total += mb * (3 * hc + hc * hc + (2 + hc) * hc + 1) * 4; // hc_*
    total += mb * cfg.index_n_heads * cfg.index_head_dim * 4; // iq
    total += mb * cfg.index_n_heads * ik_row_bytes; // iq_bf16
    total += mb * cfg.index_n_heads * 4; // iw
    total += mb * cfg.index_head_dim * 4; // ik_tmp
    total += 3 * mb * d * 4; // comp_*_tmp
    total += scores_scratch_elems(score_stride) * 4; // scores
    total += block_scores_scratch_elems(block_score_stride, cfg.candidate_block_size) * 4; // block_scores
    total += INDEX_SCORE_SUB_BATCH * shard_pairs_per_tok.max(1) * 8; // shard_pairs
    total += mb * cand_cap * 4 + mb * 4; // cand_idxs + cand_counts
    total += mb * all_idxs_stride * 4; // all_idxs
    total += mb * max_engram_in * 6; // engram_in_bf16 + engram_in
    total += mb * (hc + 1) * h * 4; // engram_kv
    total += vocab_count.max(1) * 4 + 4; // logits + pos_u32

    if cfg.num_nextn_predict_layers > 0 && cfg.dspark_block_size > 0 {
        let verify_batch = (cfg.dspark_block_size + 1).max(MAX_MAPPED_F32_BATCH).min(mb);
        total += mb * cfg.dspark_target_layer_ids.len() * h * 4; // main_hidden
        total += 2 * mb * h * 4; // main_x_raw + main_x
        total += cfg.dspark_markov_rank * 4; // markov_emb_tmp
        total += mb.max(3) * 8; // argmax_pair
        total += verify_batch.max(1) * (6 * 4 + 4 + 4 + NEAR_LOGITS_CAP * 8 + 4);
        total += (cfg.dspark_block_size + verify_batch) * vocab_count.max(1) * 4; // draft_logits + verify_logits
        total += cfg.num_hidden_layers * verify_batch * d * 4; // verify_win_backup
        for &l in &cfg.kv_source_layer_ids {
            total += 2 * verify_batch * cfg.compress_ratios[l] * d * 4;
        }
    }
    if w > 1 {
        total += MAX_MAPPED_F32_BATCH * h * 4 + mb * h * 2;
    }
    total
}

enum DevLinear {
    Fp8 { values: Buffer, scales: Buffer },
    Bf16(Buffer),
}

impl DevLinear {
    fn load(dev: &CudaDevice, w: &Weights, prefix: &str, fmt: DeepseekV41WeightFormat) -> Result<Self, ModelError> {
        Ok(match fmt {
            DeepseekV41WeightFormat::Fp8Mxfp4 => DevLinear::Fp8 {
                values: alloc_upload(dev, w.bytes(&format!("{prefix}.weight"))?)?,
                scales: alloc_upload(dev, w.bytes(&format!("{prefix}.scale"))?)?,
            },
            DeepseekV41WeightFormat::Bf16 => DevLinear::Bf16(alloc_upload(dev, w.bytes(&format!("{prefix}.weight"))?)?),
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn load_row_slice(
        dev: &CudaDevice,
        w: &Weights,
        prefix: &str,
        fmt: DeepseekV41WeightFormat,
        rows_total: usize,
        cols: usize,
        row_start: usize,
        row_count: usize,
    ) -> Result<Option<Self>, ModelError> {
        if row_count == 0 {
            return Ok(None);
        }
        if row_start == 0 && row_count == rows_total {
            return Self::load(dev, w, prefix, fmt).map(Some);
        }
        Ok(Some(match fmt {
            DeepseekV41WeightFormat::Fp8Mxfp4 => {
                debug_assert!(row_start.is_multiple_of(32) && row_count.is_multiple_of(32));
                let vals = w.bytes(&format!("{prefix}.weight"))?;
                let sc = w.bytes(&format!("{prefix}.scale"))?;
                let cb = cols / 32;
                DevLinear::Fp8 {
                    values: alloc_upload(dev, &vals[row_start * cols..(row_start + row_count) * cols])?,
                    scales: alloc_upload(dev, &sc[(row_start / 32) * cb..((row_start + row_count) / 32) * cb])?,
                }
            }
            DeepseekV41WeightFormat::Bf16 => {
                let vals = w.bytes(&format!("{prefix}.weight"))?;
                DevLinear::Bf16(alloc_upload(dev, &vals[row_start * cols * 2..(row_start + row_count) * cols * 2])?)
            }
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn load_col_slice(
        dev: &CudaDevice,
        w: &Weights,
        prefix: &str,
        fmt: DeepseekV41WeightFormat,
        rows: usize,
        cols_total: usize,
        col_start: usize,
        col_count: usize,
    ) -> Result<Option<Self>, ModelError> {
        if col_count == 0 {
            return Ok(None);
        }
        if col_start == 0 && col_count == cols_total {
            return Self::load(dev, w, prefix, fmt).map(Some);
        }
        Ok(Some(match fmt {
            DeepseekV41WeightFormat::Fp8Mxfp4 => {
                debug_assert!(col_start.is_multiple_of(32) && col_count.is_multiple_of(32));
                let vals = w.bytes(&format!("{prefix}.weight"))?;
                let sc = w.bytes(&format!("{prefix}.scale"))?;
                let mut v_out = Vec::with_capacity(rows * col_count);
                for r in 0..rows {
                    let off = r * cols_total + col_start;
                    v_out.extend_from_slice(&vals[off..off + col_count]);
                }
                let cb_tot = cols_total / 32;
                let cb_start = col_start / 32;
                let cb_cnt = col_count / 32;
                let rb_tot = rows / 32;
                let mut s_out = Vec::with_capacity(rb_tot * cb_cnt);
                for rb in 0..rb_tot {
                    let off = rb * cb_tot + cb_start;
                    s_out.extend_from_slice(&sc[off..off + cb_cnt]);
                }
                DevLinear::Fp8 { values: alloc_upload(dev, &v_out)?, scales: alloc_upload(dev, &s_out)? }
            }
            DeepseekV41WeightFormat::Bf16 => {
                let vals = w.bytes(&format!("{prefix}.weight"))?;
                let mut v_out = Vec::with_capacity(rows * col_count * 2);
                for r in 0..rows {
                    let off = (r * cols_total + col_start) * 2;
                    v_out.extend_from_slice(&vals[off..off + col_count * 2]);
                }
                DevLinear::Bf16(alloc_upload(dev, &v_out)?)
            }
        }))
    }

    fn free(self, dev: &CudaDevice) {
        match self {
            DevLinear::Fp8 { values, scales } => {
                let _ = dev.free(values);
                let _ = dev.free(scales);
            }
            DevLinear::Bf16(b) => {
                let _ = dev.free(b);
            }
        }
    }
}

struct Mxfp4SlabStaging {
    w1c: Vec<u8>,
    w1s: Vec<u8>,
    w2c: Vec<u8>,
    w2s: Vec<u8>,
    w3c: Vec<u8>,
    w3s: Vec<u8>,
}

impl Mxfp4SlabStaging {
    fn new() -> Self {
        Self { w1c: Vec::new(), w1s: Vec::new(), w2c: Vec::new(), w2s: Vec::new(), w3c: Vec::new(), w3s: Vec::new() }
    }
}

enum DevRoutedExperts {
    Mxfp4 {
        w1_codes_slab: Buffer,
        w1_scales_slab: Buffer,
        w2_codes_slab: Buffer,
        w2_scales_slab: Buffer,
        w3_codes_slab: Buffer,
        w3_scales_slab: Buffer,
        w1_codes_ptrs: Buffer,
        w1_scales_ptrs: Buffer,
        w2_codes_ptrs: Buffer,
        w2_scales_ptrs: Buffer,
        w3_codes_ptrs: Buffer,
        w3_scales_ptrs: Buffer,
    },
    Bf16 {
        experts: Vec<(Buffer, Buffer, Buffer)>,
        w1_ptrs: Buffer,
        w2_ptrs: Buffer,
        w3_ptrs: Buffer,
    },
}

struct DevCompressor {
    norm: Buffer,
    wkv: Buffer,
    wgate: Option<Buffer>,
    ratio: usize,
    kv_state: Buffer,
    score_state: Buffer,
}

struct DevIndexer {
    wq_b: DevLinear,
    weights_proj: Buffer,
    wk: Option<Buffer>,
    k_norm: Option<Buffer>,
}

struct DevEngramLayer {
    layer_hash_idx: usize,
    table: Arc<EngramTable>,
    wkv: DevLinear,
    q_weight: Buffer,
    k_weight: Buffer,
}

type EngramPrefetchRx = std::sync::mpsc::Receiver<Result<(usize, usize, Vec<u16>), ModelError>>;

fn slice_cols_into_slice(
    src: &[u8],
    rows: usize,
    total_row_bytes: usize,
    col_byte_off: usize,
    local_row_bytes: usize,
    dst: &mut [u8],
) {
    for r in 0..rows {
        let base = r * total_row_bytes + col_byte_off;
        dst[r * local_row_bytes..(r + 1) * local_row_bytes].copy_from_slice(&src[base..base + local_row_bytes]);
    }
}

#[allow(clippy::too_many_arguments)]
fn load_routed_experts(
    dev: &CudaDevice,
    weights: &Weights,
    prefix: &str,
    fmt: DeepseekV41WeightFormat,
    h: usize,
    inter: usize,
    inter_offset: usize,
    local_inter: usize,
    expert_offset: usize,
    local_experts: usize,
    staging: &mut Mxfp4SlabStaging,
) -> Result<DevRoutedExperts, ModelError> {
    let sliced = inter_offset != 0 || local_inter != inter;
    match fmt {
        DeepseekV41WeightFormat::Fp8Mxfp4 => {
            if local_experts == 0 {
                let z = [0u64];
                return Ok(DevRoutedExperts::Mxfp4 {
                    w1_codes_slab: alloc_zeroed(dev, 1)?,
                    w1_scales_slab: alloc_zeroed(dev, 1)?,
                    w2_codes_slab: alloc_zeroed(dev, 1)?,
                    w2_scales_slab: alloc_zeroed(dev, 1)?,
                    w3_codes_slab: alloc_zeroed(dev, 1)?,
                    w3_scales_slab: alloc_zeroed(dev, 1)?,
                    w1_codes_ptrs: alloc_upload(dev, u64_as_bytes(&z))?,
                    w1_scales_ptrs: alloc_upload(dev, u64_as_bytes(&z))?,
                    w2_codes_ptrs: alloc_upload(dev, u64_as_bytes(&z))?,
                    w2_scales_ptrs: alloc_upload(dev, u64_as_bytes(&z))?,
                    w3_codes_ptrs: alloc_upload(dev, u64_as_bytes(&z))?,
                    w3_scales_ptrs: alloc_upload(dev, u64_as_bytes(&z))?,
                });
            }
            let c_row = h / 2;
            let s_row = h / 32;
            let c_start = inter_offset * c_row;
            let c_end = (inter_offset + local_inter) * c_row;
            let s_start = inter_offset * s_row;
            let s_end = (inter_offset + local_inter) * s_row;
            let w1c_sz = local_inter * c_row;
            let w1s_sz = local_inter * s_row;
            let w2c_sz = h * (local_inter / 2);
            let w2s_sz = h * (local_inter / 32);

            staging.w1c.resize(local_experts * w1c_sz, 0);
            staging.w1s.resize(local_experts * w1s_sz, 0);
            staging.w2c.resize(local_experts * w2c_sz, 0);
            staging.w2s.resize(local_experts * w2s_sz, 0);
            staging.w3c.resize(local_experts * w1c_sz, 0);
            staging.w3s.resize(local_experts * w1s_sz, 0);

            // Stage all `local_experts` in parallel across up to 8 threads to drive NVMe QD=8 and
            // parallelize TP `w2` column slicing across cores, then bulk-upload 6 contiguous slabs.
            let threads = local_experts.min(8);
            let chunk_exp = local_experts.div_ceil(threads);
            let mut w1c_it = staging.w1c.chunks_mut(chunk_exp * w1c_sz);
            let mut w1s_it = staging.w1s.chunks_mut(chunk_exp * w1s_sz);
            let mut w2c_it = staging.w2c.chunks_mut(chunk_exp * w2c_sz);
            let mut w2s_it = staging.w2s.chunks_mut(chunk_exp * w2s_sz);
            let mut w3c_it = staging.w3c.chunks_mut(chunk_exp * w1c_sz);
            let mut w3s_it = staging.w3s.chunks_mut(chunk_exp * w1s_sz);
            std::thread::scope(|s| -> Result<(), ModelError> {
                let mut handles = Vec::with_capacity(threads);
                let mut start_idx = 0usize;
                while let (Some(c1), Some(s1), Some(c2), Some(s2), Some(c3), Some(s3)) =
                    (w1c_it.next(), w1s_it.next(), w2c_it.next(), w2s_it.next(), w3c_it.next(), w3s_it.next())
                {
                    let cnt = c1.len() / w1c_sz;
                    let e0 = expert_offset + start_idx;
                    start_idx += cnt;
                    handles.push(s.spawn(move || -> Result<(), ModelError> {
                        for i in 0..cnt {
                            let e = e0 + i;
                            let ep = format!("{prefix}.ffn.experts.{e}");
                            let w1c_all = weights.bytes(&format!("{ep}.w1.weight"))?;
                            let w1s_all = weights.bytes(&format!("{ep}.w1.scale"))?;
                            let w2c_all = weights.bytes(&format!("{ep}.w2.weight"))?;
                            let w2s_all = weights.bytes(&format!("{ep}.w2.scale"))?;
                            let w3c_all = weights.bytes(&format!("{ep}.w3.weight"))?;
                            let w3s_all = weights.bytes(&format!("{ep}.w3.scale"))?;
                            if sliced {
                                c1[i * w1c_sz..(i + 1) * w1c_sz].copy_from_slice(&w1c_all[c_start..c_end]);
                                s1[i * w1s_sz..(i + 1) * w1s_sz].copy_from_slice(&w1s_all[s_start..s_end]);
                                slice_cols_into_slice(
                                    w2c_all,
                                    h,
                                    inter / 2,
                                    inter_offset / 2,
                                    local_inter / 2,
                                    &mut c2[i * w2c_sz..(i + 1) * w2c_sz],
                                );
                                slice_cols_into_slice(
                                    w2s_all,
                                    h,
                                    inter / 32,
                                    inter_offset / 32,
                                    local_inter / 32,
                                    &mut s2[i * w2s_sz..(i + 1) * w2s_sz],
                                );
                                c3[i * w1c_sz..(i + 1) * w1c_sz].copy_from_slice(&w3c_all[c_start..c_end]);
                                s3[i * w1s_sz..(i + 1) * w1s_sz].copy_from_slice(&w3s_all[s_start..s_end]);
                            } else {
                                c1[i * w1c_sz..(i + 1) * w1c_sz].copy_from_slice(w1c_all);
                                s1[i * w1s_sz..(i + 1) * w1s_sz].copy_from_slice(w1s_all);
                                c2[i * w2c_sz..(i + 1) * w2c_sz].copy_from_slice(w2c_all);
                                s2[i * w2s_sz..(i + 1) * w2s_sz].copy_from_slice(w2s_all);
                                c3[i * w1c_sz..(i + 1) * w1c_sz].copy_from_slice(w3c_all);
                                s3[i * w1s_sz..(i + 1) * w1s_sz].copy_from_slice(w3s_all);
                            }
                        }
                        Ok(())
                    }));
                }
                for handle in handles {
                    handle.join().expect("expert staging worker panicked")?;
                }
                Ok(())
            })?;

            let w1_codes_slab = alloc_upload(dev, &staging.w1c)?;
            let w1_scales_slab = alloc_upload(dev, &staging.w1s)?;
            let w2_codes_slab = alloc_upload(dev, &staging.w2c)?;
            let w2_scales_slab = alloc_upload(dev, &staging.w2s)?;
            let w3_codes_slab = alloc_upload(dev, &staging.w3c)?;
            let w3_scales_slab = alloc_upload(dev, &staging.w3s)?;

            let p1c: Vec<u64> = (0..local_experts).map(|i| w1_codes_slab.handle + (i * w1c_sz) as u64).collect();
            let p1s: Vec<u64> = (0..local_experts).map(|i| w1_scales_slab.handle + (i * w1s_sz) as u64).collect();
            let p2c: Vec<u64> = (0..local_experts).map(|i| w2_codes_slab.handle + (i * w2c_sz) as u64).collect();
            let p2s: Vec<u64> = (0..local_experts).map(|i| w2_scales_slab.handle + (i * w2s_sz) as u64).collect();
            let p3c: Vec<u64> = (0..local_experts).map(|i| w3_codes_slab.handle + (i * w1c_sz) as u64).collect();
            let p3s: Vec<u64> = (0..local_experts).map(|i| w3_scales_slab.handle + (i * w1s_sz) as u64).collect();

            Ok(DevRoutedExperts::Mxfp4 {
                w1_codes_slab,
                w1_scales_slab,
                w2_codes_slab,
                w2_scales_slab,
                w3_codes_slab,
                w3_scales_slab,
                w1_codes_ptrs: alloc_upload(dev, u64_as_bytes(&p1c))?,
                w1_scales_ptrs: alloc_upload(dev, u64_as_bytes(&p1s))?,
                w2_codes_ptrs: alloc_upload(dev, u64_as_bytes(&p2c))?,
                w2_scales_ptrs: alloc_upload(dev, u64_as_bytes(&p2s))?,
                w3_codes_ptrs: alloc_upload(dev, u64_as_bytes(&p3c))?,
                w3_scales_ptrs: alloc_upload(dev, u64_as_bytes(&p3s))?,
            })
        }
        DeepseekV41WeightFormat::Bf16 => {
            let mut experts = Vec::with_capacity(local_experts);
            let mut p1 = Vec::with_capacity(local_experts);
            let mut p2 = Vec::with_capacity(local_experts);
            let mut p3 = Vec::with_capacity(local_experts);
            let r_start = inter_offset * h * 2;
            let r_end = (inter_offset + local_inter) * h * 2;
            let w2_sz = h * local_inter * 2;
            staging.w2c.resize(w2_sz, 0);
            for e in expert_offset..expert_offset + local_experts {
                let ep = format!("{prefix}.ffn.experts.{e}");
                let w1_all = weights.bytes(&format!("{ep}.w1.weight"))?;
                let w2_all = weights.bytes(&format!("{ep}.w2.weight"))?;
                let w3_all = weights.bytes(&format!("{ep}.w3.weight"))?;
                let (w1, w2, w3) = if sliced {
                    slice_cols_into_slice(w2_all, h, inter * 2, inter_offset * 2, local_inter * 2, &mut staging.w2c);
                    (
                        alloc_upload(dev, &w1_all[r_start..r_end])?,
                        alloc_upload(dev, &staging.w2c)?,
                        alloc_upload(dev, &w3_all[r_start..r_end])?,
                    )
                } else {
                    (alloc_upload(dev, w1_all)?, alloc_upload(dev, w2_all)?, alloc_upload(dev, w3_all)?)
                };
                p1.push(w1.handle);
                p2.push(w2.handle);
                p3.push(w3.handle);
                experts.push((w1, w2, w3));
            }
            if p1.is_empty() {
                p1.push(0);
                p2.push(0);
                p3.push(0);
            }
            Ok(DevRoutedExperts::Bf16 {
                experts,
                w1_ptrs: alloc_upload(dev, u64_as_bytes(&p1))?,
                w2_ptrs: alloc_upload(dev, u64_as_bytes(&p2))?,
                w3_ptrs: alloc_upload(dev, u64_as_bytes(&p3))?,
            })
        }
    }
}

struct PendingEngramPrefetch {
    start_pos: usize,
    tokens: Vec<u32>,
    rx: EngramPrefetchRx,
}

type EngramPrefetchReply = std::sync::mpsc::SyncSender<Result<(usize, usize, Vec<u16>), ModelError>>;
type EngramPrefetchRequest = (Vec<(usize, Arc<EngramTable>, usize, Vec<usize>)>, usize, EngramPrefetchReply);

struct EngramPrefetchWorker {
    tx: std::sync::mpsc::Sender<EngramPrefetchRequest>,
}

impl EngramPrefetchWorker {
    fn global() -> &'static Self {
        static WORKER: std::sync::OnceLock<EngramPrefetchWorker> = std::sync::OnceLock::new();
        WORKER.get_or_init(|| {
            let (tx, rx) = std::sync::mpsc::channel::<EngramPrefetchRequest>();
            std::thread::spawn(move || {
                while let Ok((jobs, batch, reply_tx)) = rx.recv() {
                    for (l, table, in_dim, all_ids) in jobs {
                        let mut bf16 = vec![0u16; batch * in_dim];
                        let res = table.gather_rows_bf16(&all_ids, &mut bf16).map(|()| (l, in_dim, bf16));
                        if reply_tx.send(res).is_err() {
                            break;
                        }
                    }
                }
            });
            EngramPrefetchWorker { tx }
        })
    }
}

fn spawn_engram_prefetch(
    layers: &[DevLayer],
    e_dim: usize,
    per_tok_hashes: &[Vec<Vec<usize>>],
) -> Option<EngramPrefetchRx> {
    if per_tok_hashes.is_empty() {
        return None;
    }
    let mut jobs: Vec<(usize, Arc<EngramTable>, usize, Vec<usize>)> = Vec::new();
    for (l, layer) in layers.iter().enumerate() {
        if let Some(eg) = &layer.engram {
            let ids_len = per_tok_hashes[0][eg.layer_hash_idx].len();
            let in_dim = ids_len * e_dim;
            let mut all_ids = Vec::with_capacity(per_tok_hashes.len() * ids_len);
            for hashes in per_tok_hashes {
                all_ids.extend_from_slice(&hashes[eg.layer_hash_idx]);
            }
            jobs.push((l, Arc::clone(&eg.table), in_dim, all_ids));
        }
    }
    if jobs.is_empty() {
        return None;
    }
    let batch = per_tok_hashes.len();
    let (tx, rx) = std::sync::mpsc::sync_channel(jobs.len());
    let _ = EngramPrefetchWorker::global().tx.send((jobs, batch, tx));
    Some(rx)
}

struct DevLayer {
    attn_norm: Buffer,
    ffn_norm: Buffer,
    attn_sink: Option<Buffer>,
    q_norm: Buffer,
    kv_norm: Buffer,
    wq_a: DevLinear,
    wq_b: Option<DevLinear>,
    wkv: DevLinear,
    wo_a: Option<DevLinear>,
    wo_b: Option<DevLinear>,
    compressor: Option<DevCompressor>,
    indexer: Option<DevIndexer>,
    gate_weight: Buffer,
    gate_bias: Buffer,
    gate_bias_vl: Option<Buffer>,
    shared_w1: Option<DevLinear>,
    shared_w2: Option<DevLinear>,
    shared_w3: Option<DevLinear>,
    routed: DevRoutedExperts,
    hc_attn_fn: Buffer,
    hc_attn_base: Buffer,
    hc_attn_scale: [f32; 3],
    hc_ffn_fn: Buffer,
    hc_ffn_base: Buffer,
    hc_ffn_scale: [f32; 3],
    engram: Option<DevEngramLayer>,
}

struct PendingVerifyGpu {
    base_pos: usize,
    batch_len: usize,
}

struct SampledDraftGpu {
    draft_ids: Vec<u32>,
    temperature: f32,
    max_q: Vec<f32>,
    sum_q: Vec<f64>,
    prob_q: Vec<f64>,
}

/// Opt-in per-phase sweep wall-time accumulator (`DLUTH_PROFILE_SWEEP=1` for decode/verify,
/// `DLUTH_PROFILE_PREFILL=1` for batched prefill chunks).
#[derive(Default)]
struct SweepProfile {
    enabled: bool,
    prefill_enabled: bool,
    sweeps: u64,
    dspark_layers_us: u64,
    dspark_head_us: u64,
    verify_engram_us: u64,
    verify_attn_proj_us: u64,
    verify_indexer_us: u64,
    idx_scores_us: u64,
    idx_cands_us: u64,
    idx_topk_us: u64,
    verify_flashmqa_us: u64,
    verify_attn_rdma_us: u64,
    verify_moe_routed_us: u64,
    verify_moe_shared_us: u64,
    verify_moe_rdma_us: u64,
    verify_mtp_seed_us: u64,
    verify_head_sample_us: u64,
}

impl SweepProfile {
    fn reset_prefill_phases(&mut self) {
        self.verify_engram_us = 0;
        self.verify_attn_proj_us = 0;
        self.verify_indexer_us = 0;
        self.idx_scores_us = 0;
        self.idx_cands_us = 0;
        self.idx_topk_us = 0;
        self.verify_flashmqa_us = 0;
        self.verify_attn_rdma_us = 0;
        self.verify_moe_routed_us = 0;
        self.verify_moe_shared_us = 0;
        self.verify_moe_rdma_us = 0;
        self.verify_mtp_seed_us = 0;
    }

    fn report_prefill(&mut self, rank: usize, pos0: usize, batch: usize) {
        if rank == 0 {
            let ms = |us: u64| us as f64 / 1000.0;
            let tot = self.verify_engram_us
                + self.verify_attn_proj_us
                + self.verify_indexer_us
                + self.verify_flashmqa_us
                + self.verify_attn_rdma_us
                + self.verify_moe_routed_us
                + self.verify_moe_shared_us
                + self.verify_moe_rdma_us
                + self.verify_mtp_seed_us;
            let tps = if tot > 0 { (batch as f64) * 1_000_000.0 / (tot as f64) } else { 0.0 };
            eprintln!(
                "prefill profile (pos={}..{}, B={}): engram={:.1}ms attn_proj={:.1}ms indexer={:.1}ms (sc={:.1} cb={:.1} tk={:.1}) flashmqa={:.1}ms attn_rdma={:.1}ms moe_routed={:.1}ms moe_shared={:.1}ms moe_rdma={:.1}ms mtp_seed={:.1}ms | total={:.1}ms ({:.1} tok/s)",
                pos0,
                pos0 + batch,
                batch,
                ms(self.verify_engram_us),
                ms(self.verify_attn_proj_us),
                ms(self.verify_indexer_us),
                ms(self.idx_scores_us),
                ms(self.idx_cands_us),
                ms(self.idx_topk_us),
                ms(self.verify_flashmqa_us),
                ms(self.verify_attn_rdma_us),
                ms(self.verify_moe_routed_us),
                ms(self.verify_moe_shared_us),
                ms(self.verify_moe_rdma_us),
                ms(self.verify_mtp_seed_us),
                ms(tot),
                tps,
            );
        }
        self.reset_prefill_phases();
    }

    fn maybe_report(&mut self, rank: usize) {
        if !self.enabled {
            return;
        }
        self.sweeps += 1;
        if self.sweeps.is_multiple_of(10) {
            if rank == 0 {
                let n = self.sweeps as f64;
                let ms = |us: u64| us as f64 / (1000.0 * n);
                let tot = self.dspark_layers_us
                    + self.dspark_head_us
                    + self.verify_engram_us
                    + self.verify_attn_proj_us
                    + self.verify_indexer_us
                    + self.verify_flashmqa_us
                    + self.verify_attn_rdma_us
                    + self.verify_moe_routed_us
                    + self.verify_moe_shared_us
                    + self.verify_moe_rdma_us
                    + self.verify_mtp_seed_us
                    + self.verify_head_sample_us;
                eprintln!(
                    "sweep profile ({} sweeps, avg ms): dspark_layers={:.2} dspark_head={:.2} | engram={:.2} attn_proj={:.2} indexer={:.2} flashmqa={:.2} attn_rdma={:.2} moe_routed={:.2} moe_shared={:.2} moe_rdma={:.2} mtp_seed={:.2} head_sample={:.2} | total={:.2}",
                    self.sweeps,
                    ms(self.dspark_layers_us),
                    ms(self.dspark_head_us),
                    ms(self.verify_engram_us),
                    ms(self.verify_attn_proj_us),
                    ms(self.verify_indexer_us),
                    ms(self.verify_flashmqa_us),
                    ms(self.verify_attn_rdma_us),
                    ms(self.verify_moe_routed_us),
                    ms(self.verify_moe_shared_us),
                    ms(self.verify_moe_rdma_us),
                    ms(self.verify_mtp_seed_us),
                    ms(self.verify_head_sample_us),
                    ms(tot),
                );
            }
            self.sweeps = 0;
            self.dspark_layers_us = 0;
            self.dspark_head_us = 0;
            self.verify_engram_us = 0;
            self.verify_attn_proj_us = 0;
            self.verify_indexer_us = 0;
            self.verify_flashmqa_us = 0;
            self.verify_attn_rdma_us = 0;
            self.verify_moe_routed_us = 0;
            self.verify_moe_shared_us = 0;
            self.verify_moe_rdma_us = 0;
            self.verify_mtp_seed_us = 0;
            self.verify_head_sample_us = 0;
        }
    }
}

struct DevDspark {
    main_proj: DevLinear,
    main_norm: Buffer,
    layers: Vec<DevLayer>,
    expert_offset: usize,
    local_experts: usize,
    norm: Buffer,
    markov_embed: Buffer,
    markov_head: Option<Buffer>,
    mtp_window_kv: Vec<Buffer>,
    main_hidden: Buffer,
    main_x_raw: Buffer,
    main_x: Buffer,
    markov_emb_tmp: Buffer,
    argmax_pair: Buffer,
    sample_stats: Buffer,
    draft_ids_u32: Buffer,
    draft_logits: Buffer,
    verify_logits: Buffer,
    near_best_v: Buffer,
    near_pairs: Buffer,
    near_counts: Buffer,
    verify_batch_cap: usize,
    verify_win_backup: Vec<Buffer>,
    verify_comp_kv_backup: HashMap<usize, Buffer>,
    verify_comp_score_backup: HashMap<usize, Buffer>,
    pending_verify: Option<PendingVerifyGpu>,
    sampled_drafts: Option<SampledDraftGpu>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LogitsMode {
    None,
    Last,
    All,
}

const MAX_PREFILL_BATCH: usize = 2048;
const MAX_MOE_GROUP_SLOTS: usize = 32768;
const MAX_ATTN_PARTIAL_SLOTS: usize = 256;
const INDEX_SCORE_SUB_BATCH: usize = 96;
const INDEX_SCORE_LARGE_SUB_BATCH: usize = 48;
const INDEX_SCORE_LARGE_THRESHOLD: usize = 48_000;
const SHARD_INDEXER_MIN_COMP: usize = 8192;

struct Kernels<'m> {
    embed_replicate: Kernel<'m>,
    embed_replicate_batch: Kernel<'m>,
    embed_f32_replicate_batch: Kernel<'m>,
    scale_f32: Kernel<'m>,
    act_quant_fp8_ue8m0: Kernel<'m>,
    act_quant_fp8_pack: Kernel<'m>,
    act_quant_fp8_ue8m0_routed: Kernel<'m>,
    act_quant_fp8_pack_routed: Kernel<'m>,
    act_quant_fp4_ue8m0_bf16: Kernel<'m>,
    act_quant_fp4_e4m3_bf16: Kernel<'m>,
    act_quant_fp4_ue8m0_pack_rows: Kernel<'m>,
    act_quant_fp4_e4m3_pack_rows: Kernel<'m>,
    mxfp4_gate_up_silu_routed: Kernel<'m>,
    mxfp4_down_routed: Kernel<'m>,
    moe_group_tokens: Kernel<'m>,
    moe_group_tokens_par: Kernel<'m>,
    mxfp4_gate_up_silu_grouped: Kernel<'m>,
    mxfp4_down_grouped: Kernel<'m>,
    mxfp4_down_grouped_8lane: Kernel<'m>,
    mxfp4_fp8_tc_gate_up_silu_grouped: Kernel<'m>,
    mxfp4_fp8_tc_down_grouped: Kernel<'m>,
    mxfp4_fp8_tc_gate_up_silu_pack_b8: Kernel<'m>,
    mxfp4_fp8_tc_down_b8: Kernel<'m>,
    mxfp4_fp8_tc_gate_up_silu_pack_b16: Kernel<'m>,
    mxfp4_fp8_tc_down_b16: Kernel<'m>,
    moe_sum_partials: Kernel<'m>,
    bf16_gate_up_silu_routed: Kernel<'m>,
    bf16_down_routed: Kernel<'m>,
    fp8_block2d_matvec: Kernel<'m>,
    fp8_tc_gemm_b8: Kernel<'m>,
    fp8_tc_gemm_b16: Kernel<'m>,
    fp8_tc_gemm_b64: Kernel<'m>,
    fp8_tc_gemm_b128: Kernel<'m>,
    fp8_tc_gate_up_silu_b8: Kernel<'m>,
    fp8_tc_gate_up_silu_b16: Kernel<'m>,
    fp8_tc_gate_up_silu_b64: Kernel<'m>,
    fp8_gate_up_silu: Kernel<'m>,
    bf16_matvec: Kernel<'m>,
    bf16_gemm: Kernel<'m>,
    bf16_small_batch: Kernel<'m>,
    bf16_small_batch_b16: Kernel<'m>,
    bf16_tc_gemm_b64: Kernel<'m>,
    rmsnorm: Kernel<'m>,
    silu_mul_clamped_scale: Kernel<'m>,
    hc_mixes_proj: Kernel<'m>,
    router_choose: Kernel<'m>,
    rope_interleaved: Kernel<'m>,
    rope_interleaved_pos_ptr: Kernel<'m>,
    hc_pre: Kernel<'m>,
    hc_post: Kernel<'m>,
    hc_post_bf16: Kernel<'m>,
    fill_window_idxs: Kernel<'m>,
    fill_window_idxs_batch: Kernel<'m>,
    kv_scatter_batch: Kernel<'m>,
    compressor_push_and_pool: Kernel<'m>,
    indexer_scores_bf16_tc: Kernel<'m>,
    indexer_scores_bf16_tc_cands: Kernel<'m>,
    indexer_scores_mxf4_tc: Kernel<'m>,
    indexer_scores_mxf4_tc_cands: Kernel<'m>,
    indexer_scores_bf16_batch: Kernel<'m>,
    indexer_scores_mxf4_tc_shard: Kernel<'m>,
    indexer_scores_bf16_tc_shard: Kernel<'m>,
    indexer_scores_bf16_batch_shard: Kernel<'m>,
    select_candidate_blocks_batch: Kernel<'m>,
    select_topk_compressed_batch: Kernel<'m>,
    select_cand_block_pairs_shard_batch: Kernel<'m>,
    select_topk_pairs_shard_batch: Kernel<'m>,
    scatter_i32_rows: Kernel<'m>,
    sparse_attn_splitk: Kernel<'m>,
    sparse_attn_splitk_fp4: Kernel<'m>,
    sparse_attn_combine: Kernel<'m>,
    sparse_attn_splitk_batch: Kernel<'m>,
    sparse_flash_mqa_tc_d512: Kernel<'m>,
    sparse_flash_mqa_tc_d512_fp4: Kernel<'m>,
    sparse_attn_combine_batch: Kernel<'m>,
    grouped_wo_a_fp8: Kernel<'m>,
    grouped_wo_a_fp8_tc_b8: Kernel<'m>,
    grouped_wo_a_fp8_tc_b16: Kernel<'m>,
    grouped_wo_a_fp8_tc_b64: Kernel<'m>,
    grouped_wo_a_bf16: Kernel<'m>,
    grouped_wo_a_bf16_batch: Kernel<'m>,
    engram_inject: Kernel<'m>,
    mean_streams: Kernel<'m>,
    dspark_fill_idxs: Kernel<'m>,
    bf16_embed_row: Kernel<'m>,
    argmax_f32_top2: Kernel<'m>,
    argmax_f32_batch_low_tie: Kernel<'m>,
    filter_near_logits: Kernel<'m>,
    gumbel_softmax_batch: Kernel<'m>,
    gumbel_residual_sample: Kernel<'m>,
    f32_to_bf16_vec: Kernel<'m>,
    bf16_to_f32_vec: Kernel<'m>,
    zero_f32: Kernel<'m>,
    hc_mixes_proj_batch: Kernel<'m>,
    hc_mixes_sinkhorn_batch: Kernel<'m>,
    compressor_pool_batch: Kernel<'m>,
    compressor_update_state_batch: Kernel<'m>,
    rope_strided_batch: Kernel<'m>,
    moe_build_tiles_32_64: Kernel<'m>,
    mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack: Kernel<'m>,
    mxfp4_fp8_tc_gate_up_silu_smem_64x64_pack: Kernel<'m>,
    mxfp4_fp8_tc_down_smem_64x64_atomic: Kernel<'m>,
    sparse_flash_mqa_tc_d512_24h: Kernel<'m>,
    sparse_flash_mqa_tc_d512_24h_fp4: Kernel<'m>,
}

impl<'m> Kernels<'m> {
    fn load(module: &'m Module<'_>) -> Result<Self, ModelError> {
        let k = |name: &str| module.kernel(name).map_err(cuda_err);
        Ok(Self {
            embed_replicate: k("ds_embed_replicate")?,
            embed_replicate_batch: k("ds_embed_replicate_batch")?,
            embed_f32_replicate_batch: k("ds_embed_f32_replicate_batch")?,
            scale_f32: k("ds_scale_f32")?,
            act_quant_fp8_ue8m0: k("ds_act_quant_fp8_ue8m0")?,
            act_quant_fp8_pack: k("ds_act_quant_fp8_pack")?,
            act_quant_fp8_ue8m0_routed: k("ds_act_quant_fp8_ue8m0_routed")?,
            act_quant_fp8_pack_routed: k("ds_act_quant_fp8_pack_routed")?,
            act_quant_fp4_ue8m0_bf16: k("ds_act_quant_fp4_ue8m0_bf16")?,
            act_quant_fp4_e4m3_bf16: k("ds_act_quant_fp4_e4m3_bf16")?,
            act_quant_fp4_ue8m0_pack_rows: k("ds_act_quant_fp4_ue8m0_pack_rows")?,
            act_quant_fp4_e4m3_pack_rows: k("ds_act_quant_fp4_e4m3_pack_rows")?,
            mxfp4_gate_up_silu_routed: k("ds_mxfp4_gate_up_silu_routed")?,
            mxfp4_down_routed: k("ds_mxfp4_down_routed")?,
            moe_group_tokens: k("ds_moe_group_tokens")?,
            moe_group_tokens_par: k("ds_moe_group_tokens_par")?,
            mxfp4_gate_up_silu_grouped: k("ds_mxfp4_gate_up_silu_grouped")?,
            mxfp4_down_grouped: k("ds_mxfp4_down_grouped")?,
            mxfp4_down_grouped_8lane: k("ds_mxfp4_down_grouped_8lane")?,
            mxfp4_fp8_tc_gate_up_silu_grouped: k("ds_mxfp4_fp8_tc_gate_up_silu_grouped")?,
            mxfp4_fp8_tc_down_grouped: k("ds_mxfp4_fp8_tc_down_grouped")?,
            mxfp4_fp8_tc_gate_up_silu_pack_b8: k("ds_mxfp4_fp8_tc_gate_up_silu_pack_b8")?,
            mxfp4_fp8_tc_down_b8: k("ds_mxfp4_fp8_tc_down_b8")?,
            mxfp4_fp8_tc_gate_up_silu_pack_b16: k("ds_mxfp4_fp8_tc_gate_up_silu_pack_b16")?,
            mxfp4_fp8_tc_down_b16: k("ds_mxfp4_fp8_tc_down_b16")?,
            moe_sum_partials: k("ds_moe_sum_partials")?,
            bf16_gate_up_silu_routed: k("ds_bf16_gate_up_silu_routed")?,
            bf16_down_routed: k("ds_bf16_down_routed")?,
            fp8_block2d_matvec: k("ds_fp8_block2d_matvec")?,
            fp8_tc_gemm_b8: k("ds_fp8_tc_gemm_b8")?,
            fp8_tc_gemm_b16: k("ds_fp8_tc_gemm_b16")?,
            fp8_tc_gemm_b64: k("ds_fp8_tc_gemm_b64")?,
            fp8_tc_gemm_b128: k("ds_fp8_tc_gemm_b128")?,
            fp8_tc_gate_up_silu_b8: k("ds_fp8_tc_gate_up_silu_b8")?,
            fp8_tc_gate_up_silu_b16: k("ds_fp8_tc_gate_up_silu_b16")?,
            fp8_tc_gate_up_silu_b64: k("ds_fp8_tc_gate_up_silu_b64")?,
            fp8_gate_up_silu: k("ds_fp8_gate_up_silu")?,
            bf16_matvec: k("ds_bf16_matvec")?,
            bf16_gemm: k("ds_bf16_gemm")?,
            bf16_small_batch: k("ds_bf16_small_batch")?,
            bf16_small_batch_b16: k("ds_bf16_small_batch_b16")?,
            bf16_tc_gemm_b64: k("ds_bf16_tc_gemm_b64")?,
            rmsnorm: k("ds_rmsnorm")?,
            silu_mul_clamped_scale: k("ds_silu_mul_clamped_scale")?,
            hc_mixes_proj: k("ds_hc_mixes_proj")?,
            router_choose: k("ds_router_choose")?,
            rope_interleaved: k("ds_rope_interleaved")?,
            rope_interleaved_pos_ptr: k("ds_rope_interleaved_pos_ptr")?,
            hc_pre: k("ds_hc_pre")?,
            hc_post: k("ds_hc_post")?,
            hc_post_bf16: k("ds_hc_post_bf16")?,
            fill_window_idxs: k("ds_fill_window_idxs")?,
            fill_window_idxs_batch: k("ds_fill_window_idxs_batch")?,
            kv_scatter_batch: k("ds_kv_scatter_batch")?,
            compressor_push_and_pool: k("ds_compressor_push_and_pool")?,
            indexer_scores_bf16_tc: k("ds_indexer_scores_bf16_tc")?,
            indexer_scores_bf16_tc_cands: k("ds_indexer_scores_bf16_tc_cands")?,
            indexer_scores_mxf4_tc: k("ds_indexer_scores_mxf4_tc")?,
            indexer_scores_mxf4_tc_cands: k("ds_indexer_scores_mxf4_tc_cands")?,
            indexer_scores_bf16_batch: k("ds_indexer_scores_bf16_batch")?,
            indexer_scores_mxf4_tc_shard: k("ds_indexer_scores_mxf4_tc_shard")?,
            indexer_scores_bf16_tc_shard: k("ds_indexer_scores_bf16_tc_shard")?,
            indexer_scores_bf16_batch_shard: k("ds_indexer_scores_bf16_batch_shard")?,
            select_candidate_blocks_batch: k("ds_select_candidate_blocks_batch")?,
            select_topk_compressed_batch: k("ds_select_topk_compressed_batch")?,
            select_cand_block_pairs_shard_batch: k("ds_select_cand_block_pairs_shard_batch")?,
            select_topk_pairs_shard_batch: k("ds_select_topk_pairs_shard_batch")?,
            scatter_i32_rows: k("ds_scatter_i32_rows")?,
            sparse_attn_splitk: k("ds_sparse_attn_splitk")?,
            sparse_attn_splitk_fp4: k("ds_sparse_attn_splitk_fp4")?,
            sparse_attn_combine: k("ds_sparse_attn_combine")?,
            sparse_attn_splitk_batch: k("ds_sparse_attn_splitk_batch")?,
            sparse_flash_mqa_tc_d512: k("ds_sparse_flash_mqa_tc_d512")?,
            sparse_flash_mqa_tc_d512_fp4: k("ds_sparse_flash_mqa_tc_d512_fp4")?,
            sparse_attn_combine_batch: k("ds_sparse_attn_combine_batch")?,
            grouped_wo_a_fp8: k("ds_grouped_wo_a_fp8")?,
            grouped_wo_a_fp8_tc_b8: k("ds_grouped_wo_a_fp8_tc_b8")?,
            grouped_wo_a_fp8_tc_b16: k("ds_grouped_wo_a_fp8_tc_b16")?,
            grouped_wo_a_fp8_tc_b64: k("ds_grouped_wo_a_fp8_tc_b64")?,
            grouped_wo_a_bf16: k("ds_grouped_wo_a_bf16")?,
            grouped_wo_a_bf16_batch: k("ds_grouped_wo_a_bf16_batch")?,
            engram_inject: k("ds_engram_inject")?,
            mean_streams: k("ds_mean_streams")?,
            dspark_fill_idxs: k("ds_dspark_fill_idxs")?,
            bf16_embed_row: k("ds_bf16_embed_row")?,
            argmax_f32_top2: k("ds_argmax_f32_top2")?,
            argmax_f32_batch_low_tie: k("ds_argmax_f32_batch_low_tie")?,
            filter_near_logits: k("ds_filter_near_logits")?,
            gumbel_softmax_batch: k("ds_gumbel_softmax_batch")?,
            gumbel_residual_sample: k("ds_gumbel_residual_sample")?,
            f32_to_bf16_vec: k("ds_f32_to_bf16_vec")?,
            bf16_to_f32_vec: k("ds_bf16_to_f32_vec")?,
            zero_f32: k("ds_zero_f32")?,
            hc_mixes_proj_batch: k("ds_hc_mixes_proj_batch")?,
            hc_mixes_sinkhorn_batch: k("ds_hc_mixes_sinkhorn_batch")?,
            compressor_pool_batch: k("ds_compressor_pool_batch")?,
            compressor_update_state_batch: k("ds_compressor_update_state_batch")?,
            rope_strided_batch: k("ds_rope_strided_batch")?,
            moe_build_tiles_32_64: k("ds_moe_build_tiles_32_64")?,
            mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack: k("ds_mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack")?,
            mxfp4_fp8_tc_gate_up_silu_smem_64x64_pack: k("ds_mxfp4_fp8_tc_gate_up_silu_smem_64x64_pack")?,
            mxfp4_fp8_tc_down_smem_64x64_atomic: k("ds_mxfp4_fp8_tc_down_smem_64x64_atomic")?,
            sparse_flash_mqa_tc_d512_24h: k("ds_sparse_flash_mqa_tc_d512_24h")?,
            sparse_flash_mqa_tc_d512_24h_fp4: k("ds_sparse_flash_mqa_tc_d512_24h_fp4")?,
        })
    }
}

struct Scratch {
    tokens_u32: Buffer,
    streams: Buffer,
    next_streams: Buffer,
    collapsed: Buffer,
    normed: Buffer,
    quant_tmp: Buffer,
    quant_e4m3: Buffer,
    quant_scales: Buffer,
    qr_raw: Buffer,
    qr: Buffer,
    q: Buffer,
    wkv_raw: Buffer,
    wkv: Buffer,
    attn_o: Buffer,
    attn_partial_o: Buffer,
    attn_partial_m: Buffer,
    attn_partial_l: Buffer,
    wo_mid: Buffer,
    attn_out: Buffer,
    gate_logits: Buffer,
    chosen_ids: Buffer,
    chosen_weights: Buffer,
    moe_g: Buffer,
    moe_u: Buffer,
    moe_act: Buffer,
    moe_act_e4m3: Buffer,
    moe_act_scales: Buffer,
    moe_out: Buffer,
    moe_partials: Buffer,
    moe_grp_expert: Buffer,
    moe_grp_start: Buffer,
    moe_grp_count: Buffer,
    moe_grp_slots: Buffer,
    moe_grp_num: Buffer,
    moe_t32_expert: Buffer,
    moe_t32_start: Buffer,
    moe_t32_count: Buffer,
    moe_t32_num: Buffer,
    moe_t64_expert: Buffer,
    moe_t64_start: Buffer,
    moe_t64_count: Buffer,
    moe_t64_num: Buffer,
    hc_pre_a: Buffer,
    hc_pre_b: Buffer,
    hc_post_w: Buffer,
    hc_comb_w: Buffer,
    hc_mixes_raw: Buffer,
    hc_rstd: Buffer,
    iq: Buffer,
    iq_bf16: Buffer,
    iw: Buffer,
    ik_tmp: Buffer,
    comp_kv_tmp: Buffer,
    comp_score_tmp: Buffer,
    comp_lat_tmp: Buffer,
    scores: Buffer,
    block_scores: Buffer,
    shard_pairs: Buffer,
    cand_idxs: Buffer,
    cand_counts: Buffer,
    all_idxs: Buffer,
    engram_in_bf16: Buffer,
    engram_in: Buffer,
    engram_kv: Buffer,
    logits: Buffer,
    pos_u32: Buffer,
}

/// Captured executable CUDA graphs for static per-layer GPU segments at one fixed batch size.
struct LayerBatchGraphs {
    streams_handle: u64,
    attn_pre: Vec<Option<CudaGraphExec>>,
    attn_post: Vec<Option<CudaGraphExec>>,
    moe: Vec<Option<CudaGraphExec>>,
}

impl LayerBatchGraphs {
    fn new(num_layers: usize, streams_handle: u64) -> Self {
        Self {
            streams_handle,
            attn_pre: (0..num_layers).map(|_| None).collect(),
            attn_post: (0..num_layers).map(|_| None).collect(),
            moe: (0..num_layers).map(|_| None).collect(),
        }
    }

    fn destroy(mut self, dev: &CudaDevice) {
        for g in self.attn_pre.drain(..).chain(self.attn_post.drain(..)).chain(self.moe.drain(..)).flatten() {
            let _ = dev.destroy_graph(g);
        }
    }
}

fn run_or_capture_graph<F>(
    dev: &CudaDevice,
    slot: &mut Option<CudaGraphExec>,
    use_graphs: bool,
    f: F,
) -> Result<(), ModelError>
where
    F: FnOnce() -> Result<(), ModelError>,
{
    if use_graphs {
        if let Some(exec) = slot.as_ref() {
            return dev.launch_graph(exec).map_err(cuda_err);
        }
        dev.begin_capture().map_err(cuda_err)?;
        if let Err(e) = f() {
            dev.abort_capture();
            return Err(e);
        }
        let exec = dev.end_capture().map_err(cuda_err)?;
        dev.launch_graph(&exec).map_err(cuda_err)?;
        *slot = Some(exec);
        Ok(())
    } else {
        f()
    }
}

/// Maximum batch size routed through the zero-copy FP32 mapped RDMA buffer (`step`, verify, DSpark draft).
const MAX_MAPPED_F32_BATCH: usize = 16;
/// Per-rank candidate buffer capacity for bit-exact GPU near-best logit filtering (`verify_tokens_near`).
const NEAR_LOGITS_CAP: usize = 2048;

/// Blackwell `sm_121a` CUDA implementation of DeepSeek-V4.1-Flash with disk-backed MXFP8 Engram
/// and optional multi-node `EP=N` sharding via `Comm`.
pub struct DeepseekV41Cuda<'d, 'm> {
    dev: &'d CudaDevice,
    k: Kernels<'m>,
    cfg: DeepseekV41Config,
    max_seq: usize,
    max_prefill_batch: usize,
    comm: Arc<dyn Comm>,
    expert_offset: usize,
    local_experts: usize,
    routed_local_inter: usize,
    local_o_groups: usize,
    local_heads: usize,
    local_wo_rows: usize,
    shared_count: usize,
    vocab_start: usize,
    vocab_count: usize,
    score_stride: usize,
    block_score_stride: usize,
    cand_cap: usize,
    all_idxs_stride: usize,
    use_packed_fp4_kv: bool,
    embed: Buffer,
    identity_pre: Buffer,
    norm: Buffer,
    head: Option<Buffer>,
    freqs_base: Buffer,
    freqs_compress: Buffer,
    layers: Vec<DevLayer>,
    dspark: Option<DevDspark>,
    engram_layout: Option<EngramLayout>,
    token_map: Vec<i64>,
    pad_compressed_id: i64,
    pending_engram_prefetch: Option<PendingEngramPrefetch>,
    // Mutable KV + compressor + Engram state.
    window_kv: Vec<Buffer>,
    compress_kv: HashMap<usize, Buffer>,
    index_k: HashMap<usize, Buffer>,
    history: Vec<i64>,
    pos: usize,
    scratch: Scratch,
    reduce_host: Vec<f32>,
    reduce_mapped_f32: Option<MappedBuffer>,
    reduce_mapped_bf16: Option<MappedBuffer>,
    graphs_enabled: bool,
    shard_indexer_min_comp: usize,
    dspark_stop_ratio_greedy: f32,
    dspark_stop_ratio_sampled: f32,
    verify_graphs: HashMap<usize, LayerBatchGraphs>,
    dspark_graphs: Option<LayerBatchGraphs>,
    profile: SweepProfile,
}

impl<'d, 'm> DeepseekV41Cuda<'d, 'm> {
    /// Opens a single-rank DeepSeek-V4.1 model on `dev`.
    pub fn load(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        dir: &Path,
        cfg: DeepseekV41Config,
        weights: &Weights,
        tokenizer: &Tokenizer,
        max_seq: usize,
    ) -> Result<Self, ModelError> {
        Self::load_with_comm(
            dev,
            module,
            dir,
            cfg,
            weights,
            tokenizer,
            max_seq,
            Arc::new(SingleRankComm),
            EngramOpts::default(),
        )
    }

    /// Opens a DeepSeek-V4.1 model on `dev` sharded across `comm.world_size()` expert-parallel
    /// ranks. Only this rank's routed experts are uploaded to GPU; Engram tables stay on disk
    /// according to `engram_opts`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_comm(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        dir: &Path,
        cfg: DeepseekV41Config,
        weights: &Weights,
        tokenizer: &Tokenizer,
        max_seq: usize,
        comm: Arc<dyn Comm>,
        engram_opts: EngramOpts,
    ) -> Result<Self, ModelError> {
        let world_size = comm.world_size();
        let rank = comm.rank();
        if world_size == 0 || rank >= world_size {
            return Err(ModelError::Format(format!("invalid comm rank {rank} for world_size {world_size}")));
        }
        if !cfg.n_routed_experts.is_multiple_of(world_size) {
            return Err(ModelError::Format(format!(
                "world_size {world_size} does not divide n_routed_experts {}",
                cfg.n_routed_experts
            )));
        }
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Format(format!(
                "max_seq {max_seq} out of range 1..={}",
                cfg.max_position_embeddings
            )));
        }
        validate_weights(weights, &cfg)?;
        let k = Kernels::load(module)?;

        let fmt = cfg.weight_format;
        let h = cfg.hidden_size;
        let d = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let inter = cfg.moe_intermediate_size;
        let hc = cfg.hc_mult;
        let wo_a_rows = cfg.o_groups * cfg.o_lora_rank;
        let heads_per_group = cfg.heads_per_o_group();
        let (o_group_start, local_o_groups) = balanced_partition(cfg.o_groups, rank, world_size);
        let head_start = o_group_start * heads_per_group;
        let local_heads = local_o_groups * heads_per_group;
        let wo_row_start = o_group_start * cfg.o_lora_rank;
        let local_wo_rows = local_o_groups * cfg.o_lora_rank;
        let (sh_blk_start, sh_blk_count) = balanced_partition(inter / 32, rank, world_size);
        let shared_start = sh_blk_start * 32;
        let shared_count = sh_blk_count * 32;
        // Prefer zero-skew TP-sharded routed MoE (`inter` split in multiples of 32 across all
        // experts) whenever every rank gets at least one 32-element block; fall back to EP only
        // for tiny models (`inter / 32 < world_size`). Same VRAM and same single AllReduce/layer.
        let use_tp_moe = world_size > 1 && inter.is_multiple_of(32) && (inter / 32) >= world_size;
        let (routed_inter_offset, routed_local_inter, expert_offset, local_experts) = if use_tp_moe {
            (shared_start, shared_count, 0, cfg.n_routed_experts)
        } else {
            let per_rank = cfg.n_routed_experts / world_size;
            (0, inter, rank * per_rank, per_rank)
        };
        let (vocab_start, vocab_count) = balanced_partition(cfg.vocab_size, rank, world_size);
        let mut slab_staging = Mxfp4SlabStaging::new();

        let (engram_layout, token_map, pad_compressed_id) = if !cfg.engram_layer_ids.is_empty() {
            let (map, _) = build_compressed_token_map(tokenizer, cfg.engram_compressed_vocab_size)?;
            let layout = EngramLayout::build(
                &cfg.engram_layer_ids,
                cfg.engram_max_ngram_size,
                cfg.engram_n_heads,
                cfg.engram_head_dim,
                cfg.engram_vocab_size,
                cfg.engram_compressed_vocab_size,
            );
            let pad_id = map.get(cfg.engram_pad_token_id as usize).copied().unwrap_or(0);
            (Some(layout), map, pad_id)
        } else {
            (None, Vec::new(), 0)
        };

        let freqs_base_vec = deepseek_attn::yarn_inv_freqs(cfg.qk_rope_head_dim, 0, cfg.rope_theta, 1.0, 32.0, 1.0);
        let freqs_comp_vec = match cfg.rope_scaling {
            Some(rs) => deepseek_attn::yarn_inv_freqs(
                cfg.qk_rope_head_dim,
                rs.original_max_position_embeddings,
                cfg.compress_rope_theta,
                rs.factor,
                rs.beta_fast,
                rs.beta_slow,
            ),
            None => deepseek_attn::yarn_inv_freqs(cfg.qk_rope_head_dim, 0, cfg.compress_rope_theta, 1.0, 32.0, 1.0),
        };
        let freqs_base = alloc_upload_f32(dev, &freqs_base_vec)?;
        let freqs_compress = alloc_upload_f32(dev, &freqs_comp_vec)?;

        let embed = alloc_upload(dev, weights.bytes("embed.weight")?)?;
        let identity_pre = alloc_upload_f32(dev, &deepseek_hc::identity_pre_mix(hc))?;
        let norm = alloc_upload_f32(dev, &load_f32_vec(weights, "norm.weight")?)?;
        let head = if vocab_count > 0 {
            let head_bytes = weights.bytes("head.weight")?;
            Some(alloc_upload(dev, &head_bytes[vocab_start * h * 2..(vocab_start + vocab_count) * h * 2])?)
        } else {
            None
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut window_kv = Vec::with_capacity(cfg.num_hidden_layers);
        let mut compress_kv = HashMap::new();
        let mut index_k = HashMap::new();
        let use_packed_fp4_kv = d == 512 && cfg.index_head_dim == 128 && cfg.index_n_heads <= 32;
        let ckv_row_bytes = if use_packed_fp4_kv { 288 } else { d * 2 };
        let ik_row_bytes = if use_packed_fp4_kv { 80 } else { cfg.index_head_dim * 2 };

        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let wo_a = DevLinear::load_row_slice(
                dev,
                weights,
                &format!("{p}.attn.wo_a"),
                fmt,
                wo_a_rows,
                heads_per_group * d,
                wo_row_start,
                local_wo_rows,
            )?;

            let compressor = if cfg.kv_source_layer_ids.contains(&l) {
                let ratio = cfg.compress_ratios[l];
                let comp_slots = max_seq / ratio + 1;
                // Lossless packed NVFP4-E4M3 (`288 B/slot`) and MXFP4-UE8M0 (`80 B/slot`) on `d=512, idim=128`,
                // falling back to lossless BF16 (`2 B/elem`) for tiny test geometries.
                compress_kv.insert(l, alloc_zeroed(dev, comp_slots * ckv_row_bytes)?);
                index_k.insert(l, alloc_zeroed(dev, comp_slots * ik_row_bytes)?);
                let neg_inf = vec![f32::NEG_INFINITY; ratio * d];
                Some(DevCompressor {
                    norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn.compressor.norm.weight"))?)?,
                    wkv: alloc_upload(dev, weights.bytes(&format!("{p}.attn.compressor.wkv.weight"))?)?,
                    wgate: if ratio > 1 {
                        Some(alloc_upload(dev, weights.bytes(&format!("{p}.attn.compressor.wgate.weight"))?)?)
                    } else {
                        None
                    },
                    ratio,
                    kv_state: alloc_zeroed(dev, ratio * d * 4)?,
                    score_state: alloc_upload_f32(dev, &neg_inf)?,
                })
            } else {
                None
            };

            let indexer = if cfg.index_source_layer_ids.contains(&l) {
                let has_wk = cfg.kv_source_layer_ids.contains(&l);
                Some(DevIndexer {
                    wq_b: DevLinear::load(dev, weights, &format!("{p}.attn.indexer.wq_b"), fmt)?,
                    weights_proj: alloc_upload(dev, weights.bytes(&format!("{p}.attn.indexer.weights_proj.weight"))?)?,
                    wk: if has_wk {
                        Some(alloc_upload(dev, weights.bytes(&format!("{p}.attn.indexer.wk.weight"))?)?)
                    } else {
                        None
                    },
                    k_norm: if has_wk {
                        Some(alloc_upload_f32(
                            dev,
                            &load_f32_vec(weights, &format!("{p}.attn.indexer.k_norm.weight"))?,
                        )?)
                    } else {
                        None
                    },
                })
            } else {
                None
            };

            let routed = load_routed_experts(
                dev,
                weights,
                &p,
                fmt,
                h,
                inter,
                routed_inter_offset,
                routed_local_inter,
                expert_offset,
                local_experts,
                &mut slab_staging,
            )?;
            if (l + 1).is_multiple_of(4) {
                weights.advise_dontneed_all();
            }

            let engram = cfg
                .engram_layer_ids
                .iter()
                .position(|&id| id == l)
                .map(|layer_hash_idx| {
                    let ep = format!("{p}.engram");
                    let table = Arc::new(EngramTable::open(dir, l, &cfg, engram_opts)?);
                    Ok::<_, ModelError>(DevEngramLayer {
                        layer_hash_idx,
                        table,
                        wkv: DevLinear::load(dev, weights, &format!("{ep}.wkv"), fmt)?,
                        q_weight: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{ep}.q_weight"))?)?,
                        k_weight: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{ep}.k_weight"))?)?,
                    })
                })
                .transpose()?;

            let attn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_attn_scale"))?
                .try_into()
                .map_err(|_| ModelError::Format(format!("{p}.hc_attn_scale len")))?;
            let ffn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_ffn_scale"))?
                .try_into()
                .map_err(|_| ModelError::Format(format!("{p}.hc_ffn_scale len")))?;

            window_kv.push(alloc_zeroed(dev, cfg.sliding_window * d * 4)?);
            let attn_sink_full = load_f32_vec(weights, &format!("{p}.attn.attn_sink"))?;
            let attn_sink = if local_heads > 0 {
                Some(alloc_upload_f32(dev, &attn_sink_full[head_start..head_start + local_heads])?)
            } else {
                None
            };
            layers.push(DevLayer {
                attn_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn_norm.weight"))?)?,
                ffn_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.ffn_norm.weight"))?)?,
                attn_sink,
                q_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn.q_norm.weight"))?)?,
                kv_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn.kv_norm.weight"))?)?,
                wq_a: DevLinear::load(dev, weights, &format!("{p}.attn.wq_a"), fmt)?,
                wq_b: DevLinear::load_row_slice(
                    dev,
                    weights,
                    &format!("{p}.attn.wq_b"),
                    fmt,
                    nh * d,
                    cfg.q_lora_rank,
                    head_start * d,
                    local_heads * d,
                )?,
                wkv: DevLinear::load(dev, weights, &format!("{p}.attn.wkv"), fmt)?,
                wo_a,
                wo_b: DevLinear::load_col_slice(
                    dev,
                    weights,
                    &format!("{p}.attn.wo_b"),
                    fmt,
                    h,
                    wo_a_rows,
                    wo_row_start,
                    local_wo_rows,
                )?,
                compressor,
                indexer,
                gate_weight: alloc_upload(dev, weights.bytes(&format!("{p}.ffn.gate.weight"))?)?,
                gate_bias: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.ffn.gate.bias"))?)?,
                gate_bias_vl: if cfg.vision.is_some() {
                    Some(alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.ffn.gate.bias_vl"))?)?)
                } else {
                    None
                },
                shared_w1: DevLinear::load_row_slice(
                    dev,
                    weights,
                    &format!("{p}.ffn.shared_experts.w1"),
                    fmt,
                    inter,
                    h,
                    shared_start,
                    shared_count,
                )?,
                shared_w2: DevLinear::load_col_slice(
                    dev,
                    weights,
                    &format!("{p}.ffn.shared_experts.w2"),
                    fmt,
                    h,
                    inter,
                    shared_start,
                    shared_count,
                )?,
                shared_w3: DevLinear::load_row_slice(
                    dev,
                    weights,
                    &format!("{p}.ffn.shared_experts.w3"),
                    fmt,
                    inter,
                    h,
                    shared_start,
                    shared_count,
                )?,
                routed,
                hc_attn_fn: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.hc_attn_fn"))?)?,
                hc_attn_base: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.hc_attn_base"))?)?,
                hc_attn_scale: attn_scale,
                hc_ffn_fn: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.hc_ffn_fn"))?)?,
                hc_ffn_base: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.hc_ffn_base"))?)?,
                hc_ffn_scale: ffn_scale,
                engram,
            });
        }

        let mb = MAX_PREFILL_BATCH.min(max_seq).max(1);
        // Optional 3-layer DSpark speculative draft stack (`mtp.0..num_nextn_predict_layers`).
        let dspark = if cfg.num_nextn_predict_layers > 0 && cfg.dspark_block_size > 0 {
            validate_dspark_weights(weights, &cfg)?;
            let (mtp_expert_offset, mtp_local_experts) = if use_tp_moe {
                (0, cfg.dspark_n_routed_experts)
            } else {
                balanced_partition(cfg.dspark_n_routed_experts, rank, world_size)
            };
            let mut mtp_layers = Vec::with_capacity(cfg.num_nextn_predict_layers);
            let mut mtp_window_kv = Vec::with_capacity(cfg.num_nextn_predict_layers);
            for m in 0..cfg.num_nextn_predict_layers {
                let p = format!("mtp.{m}");
                let wo_a = DevLinear::load_row_slice(
                    dev,
                    weights,
                    &format!("{p}.attn.wo_a"),
                    fmt,
                    wo_a_rows,
                    heads_per_group * d,
                    wo_row_start,
                    local_wo_rows,
                )?;
                let routed = load_routed_experts(
                    dev,
                    weights,
                    &p,
                    fmt,
                    h,
                    inter,
                    routed_inter_offset,
                    routed_local_inter,
                    mtp_expert_offset,
                    mtp_local_experts,
                    &mut slab_staging,
                )?;
                let attn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_attn_scale"))?
                    .try_into()
                    .map_err(|_| ModelError::Format(format!("{p}.hc_attn_scale len")))?;
                let ffn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_ffn_scale"))?
                    .try_into()
                    .map_err(|_| ModelError::Format(format!("{p}.hc_ffn_scale len")))?;
                let attn_sink_full = load_f32_vec(weights, &format!("{p}.attn.attn_sink"))?;
                let attn_sink = if local_heads > 0 {
                    Some(alloc_upload_f32(dev, &attn_sink_full[head_start..head_start + local_heads])?)
                } else {
                    None
                };
                mtp_window_kv.push(alloc_zeroed(dev, cfg.sliding_window * d * 4)?);
                mtp_layers.push(DevLayer {
                    attn_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn_norm.weight"))?)?,
                    ffn_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.ffn_norm.weight"))?)?,
                    attn_sink,
                    q_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn.q_norm.weight"))?)?,
                    kv_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn.kv_norm.weight"))?)?,
                    wq_a: DevLinear::load(dev, weights, &format!("{p}.attn.wq_a"), fmt)?,
                    wq_b: DevLinear::load_row_slice(
                        dev,
                        weights,
                        &format!("{p}.attn.wq_b"),
                        fmt,
                        nh * d,
                        cfg.q_lora_rank,
                        head_start * d,
                        local_heads * d,
                    )?,
                    wkv: DevLinear::load(dev, weights, &format!("{p}.attn.wkv"), fmt)?,
                    wo_a,
                    wo_b: DevLinear::load_col_slice(
                        dev,
                        weights,
                        &format!("{p}.attn.wo_b"),
                        fmt,
                        h,
                        wo_a_rows,
                        wo_row_start,
                        local_wo_rows,
                    )?,
                    compressor: None,
                    indexer: None,
                    gate_weight: alloc_upload(dev, weights.bytes(&format!("{p}.ffn.gate.weight"))?)?,
                    gate_bias: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.ffn.gate.bias"))?)?,
                    gate_bias_vl: None,
                    shared_w1: DevLinear::load_row_slice(
                        dev,
                        weights,
                        &format!("{p}.ffn.shared_experts.w1"),
                        fmt,
                        inter,
                        h,
                        shared_start,
                        shared_count,
                    )?,
                    shared_w2: DevLinear::load_col_slice(
                        dev,
                        weights,
                        &format!("{p}.ffn.shared_experts.w2"),
                        fmt,
                        h,
                        inter,
                        shared_start,
                        shared_count,
                    )?,
                    shared_w3: DevLinear::load_row_slice(
                        dev,
                        weights,
                        &format!("{p}.ffn.shared_experts.w3"),
                        fmt,
                        inter,
                        h,
                        shared_start,
                        shared_count,
                    )?,
                    routed,
                    hc_attn_fn: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.hc_attn_fn"))?)?,
                    hc_attn_base: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.hc_attn_base"))?)?,
                    hc_attn_scale: attn_scale,
                    hc_ffn_fn: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.hc_ffn_fn"))?)?,
                    hc_ffn_base: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.hc_ffn_base"))?)?,
                    hc_ffn_scale: ffn_scale,
                    engram: None,
                });
            }
            let lp = format!("mtp.{}", cfg.num_nextn_predict_layers - 1);
            let mrank = cfg.dspark_markov_rank;
            let markov_head = if vocab_count > 0 {
                let mh_bytes = weights.bytes(&format!("{lp}.markov_head.head.weight"))?;
                Some(alloc_upload(dev, &mh_bytes[vocab_start * mrank * 2..(vocab_start + vocab_count) * mrank * 2])?)
            } else {
                None
            };
            let verify_batch = (cfg.dspark_block_size + 1).max(MAX_MAPPED_F32_BATCH).min(mb);
            let mut verify_win_backup = Vec::with_capacity(cfg.num_hidden_layers);
            for _ in 0..cfg.num_hidden_layers {
                verify_win_backup.push(alloc_zeroed(dev, verify_batch * d * 4)?);
            }
            let mut verify_comp_kv_backup = HashMap::new();
            let mut verify_comp_score_backup = HashMap::new();
            for &l in &cfg.kv_source_layer_ids {
                let ratio = cfg.compress_ratios[l];
                verify_comp_kv_backup.insert(l, alloc_zeroed(dev, verify_batch * ratio * d * 4)?);
                verify_comp_score_backup.insert(l, alloc_zeroed(dev, verify_batch * ratio * d * 4)?);
            }
            Some(DevDspark {
                main_proj: DevLinear::load(dev, weights, "mtp.0.main_proj", fmt)?,
                main_norm: alloc_upload_f32(dev, &load_f32_vec(weights, "mtp.0.main_norm.weight")?)?,
                layers: mtp_layers,
                expert_offset: mtp_expert_offset,
                local_experts: mtp_local_experts,
                norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{lp}.norm.weight"))?)?,
                markov_embed: alloc_upload(dev, weights.bytes(&format!("{lp}.markov_head.embed.weight"))?)?,
                markov_head,
                mtp_window_kv,
                main_hidden: alloc_zeroed(dev, mb * cfg.dspark_target_layer_ids.len() * h * 4)?,
                main_x_raw: alloc_zeroed(dev, mb * h * 4)?,
                main_x: alloc_zeroed(dev, mb * h * 4)?,
                markov_emb_tmp: alloc_zeroed(dev, mrank * 4)?,
                argmax_pair: alloc_zeroed(dev, mb.max(3) * 2 * 4)?,
                sample_stats: alloc_zeroed(dev, verify_batch.max(1) * 6 * 4)?,
                draft_ids_u32: alloc_zeroed(dev, verify_batch.max(1) * 4)?,
                draft_logits: alloc_zeroed(dev, cfg.dspark_block_size * vocab_count.max(1) * 4)?,
                verify_logits: alloc_zeroed(dev, verify_batch * vocab_count.max(1) * 4)?,
                near_best_v: alloc_zeroed(dev, verify_batch.max(1) * 4)?,
                near_pairs: alloc_zeroed(dev, verify_batch.max(1) * NEAR_LOGITS_CAP * 8)?,
                near_counts: alloc_zeroed(dev, verify_batch.max(1) * 4)?,
                verify_batch_cap: verify_batch,
                verify_win_backup,
                verify_comp_kv_backup,
                verify_comp_score_backup,
                pending_verify: None,
                sampled_drafts: None,
            })
        } else {
            None
        };
        drop(slab_staging);
        weights.advise_dontneed_all();

        let max_engram_in = engram_layout.as_ref().map_or(1, |el| el.n_hash_cols() * cfg.engram_head_dim);
        let max_main_hidden = cfg.dspark_target_layer_ids.len() * h;
        let max_quant_len = h
            .max(inter)
            .max(cfg.q_lora_rank)
            .max(local_heads * d)
            .max(local_wo_rows)
            .max(max_engram_in)
            .max(max_main_hidden);
        let top_k = cfg.num_experts_per_tok.max(cfg.dspark_num_experts_per_tok);
        let max_gate_experts = cfg.n_routed_experts.max(cfg.dspark_n_routed_experts);
        let max_attn_splits = MAX_ATTN_PARTIAL_SLOTS;
        let max_comp_slots =
            cfg.kv_source_layer_ids.iter().map(|&l| max_seq / cfg.compress_ratios[l].max(1) + 1).max().unwrap_or(1);
        let cand_cap = cfg.candidate_topk_blocks.saturating_mul(cfg.candidate_block_size).min(max_comp_slots).max(1);
        let score_stride = max_comp_slots.max(cand_cap).next_multiple_of(4);
        let block_score_stride = (max_comp_slots / cfg.candidate_block_size.max(1) + 2).max(1).next_multiple_of(4);
        let all_idxs_stride = cfg.sliding_window + cfg.index_topk.max(cfg.dspark_block_size) + 1;
        let can_smem_mxf4 = matches!(fmt, DeepseekV41WeightFormat::Fp8Mxfp4)
            && h.is_multiple_of(128)
            && routed_local_inter.is_multiple_of(128);
        let moe_partials_b = if can_smem_mxf4 { mb.min(16) } else { mb };
        let moe_act_elems = if can_smem_mxf4 {
            (mb * shared_count).max(mb.min(16) * top_k * routed_local_inter).max(1)
        } else {
            mb * top_k * routed_local_inter.max(shared_count).max(1)
        };
        let max_t32 = max_gate_experts + (mb * top_k) / 32 + 1;
        let max_t64 = max_gate_experts + (mb * top_k) / 64 + 1;
        let scores_elems = scores_scratch_elems(score_stride);
        let block_scores_elems = block_scores_scratch_elems(block_score_stride, cfg.candidate_block_size);
        let shard_pairs_per_tok = cfg.index_topk.max(cfg.dspark_block_size)
            + if cfg.candidate_source_layer_id.is_some() { cfg.candidate_topk_blocks } else { 0 };
        let scratch = Scratch {
            tokens_u32: alloc_zeroed(dev, mb * 4)?,
            streams: alloc_zeroed(dev, mb * hc * h * 4)?,
            next_streams: alloc_zeroed(dev, mb * hc * h * 4)?,
            collapsed: alloc_zeroed(dev, mb * h * 4)?,
            normed: alloc_zeroed(dev, mb * h * 4)?,
            quant_tmp: alloc_zeroed(dev, mb * max_quant_len * 4)?,
            quant_e4m3: alloc_zeroed(dev, mb * max_quant_len)?,
            quant_scales: alloc_zeroed(dev, mb * (max_quant_len / 32).max(1) * 4)?,
            qr_raw: alloc_zeroed(dev, mb * cfg.q_lora_rank * 4)?,
            qr: alloc_zeroed(dev, mb * cfg.q_lora_rank * 4)?,
            q: alloc_zeroed(dev, mb * (local_heads * d).max(1) * 4)?,
            wkv_raw: alloc_zeroed(dev, mb * d * 4)?,
            wkv: alloc_zeroed(dev, mb * d * 4)?,
            attn_o: alloc_zeroed(dev, mb * (local_heads * d).max(1) * 4)?,
            attn_partial_o: alloc_zeroed(dev, max_attn_splits * (local_heads * d).max(1) * 4)?,
            attn_partial_m: alloc_zeroed(dev, max_attn_splits * local_heads.max(1) * 4)?,
            attn_partial_l: alloc_zeroed(dev, max_attn_splits * local_heads.max(1) * 4)?,
            wo_mid: alloc_zeroed(dev, mb * local_wo_rows.max(1) * 4)?,
            attn_out: alloc_zeroed(dev, mb * h * 4)?,
            gate_logits: alloc_zeroed(dev, mb * max_gate_experts * 4)?,
            chosen_ids: alloc_zeroed(dev, mb * top_k * 4)?,
            chosen_weights: alloc_zeroed(dev, mb * top_k * 4)?,
            moe_g: alloc_zeroed(dev, mb * shared_count.max(1) * 4)?,
            moe_u: alloc_zeroed(dev, mb * shared_count.max(1) * 4)?,
            moe_act: alloc_zeroed(dev, moe_act_elems * 4)?,
            moe_act_e4m3: alloc_zeroed(dev, mb * top_k * routed_local_inter.max(shared_count).max(1))?,
            moe_act_scales: alloc_zeroed(dev, (mb * top_k * routed_local_inter.max(shared_count).max(1) / 32).max(1))?,
            moe_out: alloc_zeroed(dev, mb * h * 4)?,
            moe_partials: alloc_zeroed(dev, moe_partials_b * top_k * h * 4)?,
            moe_grp_expert: alloc_zeroed(dev, MAX_MOE_GROUP_SLOTS * 4)?,
            moe_grp_start: alloc_zeroed(dev, MAX_MOE_GROUP_SLOTS * 4)?,
            moe_grp_count: alloc_zeroed(dev, MAX_MOE_GROUP_SLOTS * 4)?,
            moe_grp_slots: alloc_zeroed(dev, MAX_MOE_GROUP_SLOTS * 4)?,
            moe_grp_num: alloc_zeroed(dev, 4)?,
            moe_t32_expert: alloc_zeroed(dev, max_t32 * 4)?,
            moe_t32_start: alloc_zeroed(dev, max_t32 * 4)?,
            moe_t32_count: alloc_zeroed(dev, max_t32 * 4)?,
            moe_t32_num: alloc_zeroed(dev, 4)?,
            moe_t64_expert: alloc_zeroed(dev, max_t64 * 4)?,
            moe_t64_start: alloc_zeroed(dev, max_t64 * 4)?,
            moe_t64_count: alloc_zeroed(dev, max_t64 * 4)?,
            moe_t64_num: alloc_zeroed(dev, 4)?,
            hc_pre_a: alloc_zeroed(dev, mb * hc * 4)?,
            hc_pre_b: alloc_zeroed(dev, mb * hc * 4)?,
            hc_post_w: alloc_zeroed(dev, mb * hc * 4)?,
            hc_comb_w: alloc_zeroed(dev, mb * hc * hc * 4)?,
            hc_mixes_raw: alloc_zeroed(dev, mb * (2 + hc) * hc * 4)?,
            hc_rstd: alloc_zeroed(dev, mb * 4)?,
            iq: alloc_zeroed(dev, mb * cfg.index_n_heads * cfg.index_head_dim * 4)?,
            iq_bf16: alloc_zeroed(dev, mb * cfg.index_n_heads * ik_row_bytes)?,
            iw: alloc_zeroed(dev, mb * cfg.index_n_heads * 4)?,
            ik_tmp: alloc_zeroed(dev, mb * cfg.index_head_dim * 4)?,
            comp_kv_tmp: alloc_zeroed(dev, mb * d * 4)?,
            comp_score_tmp: alloc_zeroed(dev, mb * d * 4)?,
            comp_lat_tmp: alloc_zeroed(dev, mb * d * 4)?,
            scores: alloc_zeroed(dev, scores_elems * 4)?,
            block_scores: alloc_zeroed(dev, block_scores_elems * 4)?,
            shard_pairs: alloc_zeroed(dev, INDEX_SCORE_SUB_BATCH * shard_pairs_per_tok.max(1) * 8)?,
            cand_idxs: alloc_zeroed(dev, mb * cand_cap * 4)?,
            cand_counts: alloc_zeroed(dev, mb * 4)?,
            all_idxs: alloc_zeroed(dev, mb * all_idxs_stride * 4)?,
            engram_in_bf16: alloc_zeroed(dev, mb * max_engram_in * 2)?,
            engram_in: alloc_zeroed(dev, mb * max_engram_in * 4)?,
            engram_kv: alloc_zeroed(dev, mb * (hc + 1) * h * 4)?,
            logits: alloc_zeroed(dev, vocab_count.max(1) * 4)?,
            pos_u32: alloc_zeroed(dev, 4)?,
        };

        let sparse_moe = cfg.n_routed_experts >= 64;
        Ok(Self {
            dev,
            k,
            cfg,
            max_seq,
            max_prefill_batch: mb,
            comm,
            expert_offset,
            local_experts,
            routed_local_inter,
            local_o_groups,
            local_heads,
            local_wo_rows,
            shared_count,
            vocab_start,
            vocab_count,
            score_stride,
            block_score_stride,
            cand_cap,
            all_idxs_stride,
            use_packed_fp4_kv,
            embed,
            identity_pre,
            norm,
            head,
            freqs_base,
            freqs_compress,
            layers,
            dspark,
            engram_layout,
            token_map,
            pad_compressed_id,
            pending_engram_prefetch: None,
            window_kv,
            compress_kv,
            index_k,
            history: Vec::with_capacity(max_seq),
            pos: 0,
            scratch,
            reduce_mapped_f32: if world_size > 1 {
                Some(dev.alloc_mapped(MAX_MAPPED_F32_BATCH * h * 4).map_err(cuda_err)?)
            } else {
                None
            },
            reduce_mapped_bf16: if world_size > 1 {
                Some(dev.alloc_mapped(mb * h * 2).map_err(cuda_err)?)
            } else {
                None
            },
            reduce_host: vec![0.0f32; mb * h],
            graphs_enabled: std::env::var_os("DLUTH_NO_GRAPHS").is_none(),
            shard_indexer_min_comp: SHARD_INDEXER_MIN_COMP,
            // On large sparse MoE checkpoints (`n_routed_experts >= 64`), each extra draft token
            // activates ~5.5 additional unique experts (~7 ms DRAM), so optimal stopping drops
            // low-confidence DSpark tail slots early. Small dense/test fixtures stay unpruned
            // unless `DLUTH_DSPARK_STOP_RATIO` is set explicitly.
            dspark_stop_ratio_greedy: std::env::var("DLUTH_DSPARK_STOP_RATIO")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(if sparse_moe { 0.55 } else { 0.0 }),
            dspark_stop_ratio_sampled: std::env::var("DLUTH_DSPARK_STOP_RATIO")
                .ok()
                .and_then(|v| v.parse::<f32>().ok())
                .filter(|v| v.is_finite() && *v >= 0.0)
                .unwrap_or(if sparse_moe { 0.35 } else { 0.0 }),
            verify_graphs: HashMap::new(),
            dspark_graphs: None,
            profile: SweepProfile {
                enabled: std::env::var_os("DLUTH_PROFILE_SWEEP").is_some(),
                prefill_enabled: std::env::var_os("DLUTH_PROFILE_PREFILL").is_some(),
                ..Default::default()
            },
        })
    }

    #[inline]
    fn ckv_row_bytes(&self) -> usize {
        if self.use_packed_fp4_kv {
            288
        } else {
            self.cfg.head_dim * 2
        }
    }

    /// Overrides the minimum compressed length (`max_comp`) at which multi-rank DSA indexer scans
    /// shard across ranks. Defaults to `8192`. Primarily used by oracle parity tests.
    pub fn set_shard_indexer_min_comp(&mut self, min_comp: usize) {
        self.shard_indexer_min_comp = min_comp;
    }

    #[inline]
    fn ik_row_bytes(&self) -> usize {
        if self.use_packed_fp4_kv {
            80
        } else {
            self.cfg.index_head_dim * 2
        }
    }

    fn launch_quant_ik_rows(&self, in_ptr: u64, out_ptr: u64, rows: usize) -> Result<(), ModelError> {
        let idim = self.cfg.index_head_dim;
        if self.use_packed_fp4_kv {
            let mut ip = in_ptr;
            let mut op = out_ptr;
            let mut cols_u = idim as u32;
            let mut stride_u = 80u32;
            let mut args: [*mut c_void; 4] = [
                &mut ip as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut cols_u as *mut _ as *mut c_void,
                &mut stride_u as *mut _ as *mut c_void,
            ];
            let blocks = (rows * (idim / 32)) as u32;
            // SAFETY: `in_ptr` holds `rows * idim` f32s; `out_ptr` holds `rows * 80` packed MXFP4 bytes.
            unsafe { self.k.act_quant_fp4_ue8m0_pack_rows.launch((blocks, 1, 1), (32, 1, 1), &mut args) }
                .map_err(cuda_err)
        } else {
            let mut ip = in_ptr;
            let mut op = out_ptr;
            let mut nu = (rows * idim) as u32;
            let mut args: [*mut c_void; 3] =
                [&mut ip as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
            // SAFETY: `in_ptr` holds `rows * idim` f32s; `out_ptr` holds `rows * idim` BF16s.
            unsafe { self.k.act_quant_fp4_ue8m0_bf16.launch((nu / 32, 1, 1), (32, 1, 1), &mut args) }.map_err(cuda_err)
        }
    }

    fn launch_quant_ckv_rows(&self, in_ptr: u64, out_ptr: u64, rows: usize) -> Result<(), ModelError> {
        let d = self.cfg.head_dim;
        if self.use_packed_fp4_kv {
            let mut ip = in_ptr;
            let mut op = out_ptr;
            let mut cols_u = d as u32;
            let mut stride_u = 288u32;
            let mut args: [*mut c_void; 4] = [
                &mut ip as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut cols_u as *mut _ as *mut c_void,
                &mut stride_u as *mut _ as *mut c_void,
            ];
            let blocks = (rows * (d / 16)) as u32;
            // SAFETY: `in_ptr` holds `rows * d` f32s; `out_ptr` holds `rows * 288` packed NVFP4 bytes.
            unsafe { self.k.act_quant_fp4_e4m3_pack_rows.launch((blocks, 1, 1), (16, 1, 1), &mut args) }
                .map_err(cuda_err)
        } else {
            let mut ip = in_ptr;
            let mut op = out_ptr;
            let mut du = (rows * d) as u32;
            let mut args: [*mut c_void; 3] =
                [&mut ip as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void];
            // SAFETY: `in_ptr` holds `rows * d` f32s; `out_ptr` holds `rows * d` BF16s.
            unsafe { self.k.act_quant_fp4_e4m3_bf16.launch((du / 16, 1, 1), (16, 1, 1), &mut args) }.map_err(cuda_err)
        }
    }

    fn launch_linear(
        &self,
        lin: &DevLinear,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        accumulate: bool,
    ) -> Result<(), ModelError> {
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut acc = u32::from(accumulate);
        match lin {
            DevLinear::Fp8 { values, scales } => {
                self.dev.copy_dto_d(&self.scratch.quant_tmp, 0, x, 0, cols * 4).map_err(cuda_err)?;
                let mut qptr = self.scratch.quant_tmp.handle;
                let mut qargs: [*mut c_void; 2] = [&mut qptr as *mut _ as *mut c_void, &mut c as *mut _ as *mut c_void];
                // SAFETY: `quant_tmp` holds at least `cols` f32s and `cols` is a multiple of 32.
                unsafe { self.k.act_quant_fp8_ue8m0.launch((c / 32, 1, 1), (32, 1, 1), &mut qargs) }
                    .map_err(cuda_err)?;
                let mut vptr = values.handle;
                let mut sptr = scales.handle;
                let mut optr = out.handle;
                let mut args: [*mut c_void; 7] = [
                    &mut vptr as *mut _ as *mut c_void,
                    &mut sptr as *mut _ as *mut c_void,
                    &mut qptr as *mut _ as *mut c_void,
                    &mut optr as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut c as *mut _ as *mut c_void,
                    &mut acc as *mut _ as *mut c_void,
                ];
                // SAFETY: `values` is `[rows, cols]`, `scales` is `[rows/32, cols/32]`, `quant_tmp` is `[cols]`, `out` is `[rows]`.
                unsafe { self.k.fp8_block2d_matvec.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }
                    .map_err(cuda_err)
            }
            DevLinear::Bf16(w) => self.launch_bf16_matvec(w, x, out, rows, cols, accumulate),
        }
    }

    fn launch_bf16_matvec(
        &self,
        w: &Buffer,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        accumulate: bool,
    ) -> Result<(), ModelError> {
        let mut wptr = w.handle;
        let mut xptr = x.handle;
        let mut optr = out.handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut acc = u32::from(accumulate);
        let mut args: [*mut c_void; 6] = [
            &mut wptr as *mut _ as *mut c_void,
            &mut xptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: `w` holds `[rows, cols]` BF16 elements, `x` holds `[cols]` f32, `out` holds `[rows]` f32.
        unsafe { self.k.bf16_matvec.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_rmsnorm(&self, x: &Buffer, w: &Buffer, out: &Buffer, n: usize, eps: f32) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut wptr = w.handle;
        let mut optr = out.handle;
        let mut nu = n as u32;
        let mut e = eps;
        let mut args: [*mut c_void; 5] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut wptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        // SAFETY: `x`, `w`, and `out` all hold `n` f32 elements.
        unsafe { self.k.rmsnorm.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rope(
        &self,
        x: &Buffer,
        freqs: &Buffer,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        inverse: bool,
    ) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut fptr = freqs.handle;
        let mut nh = n_heads as u32;
        let mut hd = head_dim as u32;
        let mut rd = rope_dim as u32;
        let mut p = pos as u32;
        let mut inv = u32::from(inverse);
        let mut args: [*mut c_void; 7] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut fptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut inv as *mut _ as *mut c_void,
        ];
        // SAFETY: `x` holds `[n_heads, head_dim]` f32 and `freqs` holds `rope_dim / 2` f32.
        unsafe { self.k.rope_interleaved.launch((nh, 1, 1), (rd / 2, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_hc_mixes(
        &self,
        hc_fn: &Buffer,
        hc_base: &Buffer,
        hc_scale: [f32; 3],
        out_pre: &Buffer,
    ) -> Result<(), ModelError> {
        self.launch_hc_mixes_batch(hc_fn, hc_base, hc_scale, out_pre, 1)
    }

    fn launch_hc_pre(&self, pre: &Buffer) -> Result<(), ModelError> {
        let mut sptr = self.scratch.streams.handle;
        let mut pptr = pre.handle;
        let mut optr = self.scratch.collapsed.handle;
        let mut hc = self.cfg.hc_mult as u32;
        let mut h = self.cfg.hidden_size as u32;
        let mut args: [*mut c_void; 5] = [
            &mut sptr as *mut _ as *mut c_void,
            &mut pptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        // SAFETY: `streams` holds `[hc, h]`, `pre` holds `[hc]`, `collapsed` holds `[h]`.
        unsafe { self.k.hc_pre.launch((h.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_hc_post(&mut self, sub_out: &Buffer) -> Result<(), ModelError> {
        let mut sub_ptr = sub_out.handle;
        let mut sptr = self.scratch.streams.handle;
        let mut post_ptr = self.scratch.hc_post_w.handle;
        let mut comb_ptr = self.scratch.hc_comb_w.handle;
        let mut nptr = self.scratch.next_streams.handle;
        let mut hc = self.cfg.hc_mult as u32;
        let mut h = self.cfg.hidden_size as u32;
        let mut args: [*mut c_void; 7] = [
            &mut sub_ptr as *mut _ as *mut c_void,
            &mut sptr as *mut _ as *mut c_void,
            &mut post_ptr as *mut _ as *mut c_void,
            &mut comb_ptr as *mut _ as *mut c_void,
            &mut nptr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        // SAFETY: `sub_out` holds `[h]`, `streams` and `next_streams` hold `[hc, h]`,
        // `hc_post_w` holds `[hc]`, `hc_comb_w` holds `[hc, hc]`.
        unsafe { self.k.hc_post.launch((h.div_ceil(256), hc, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
        std::mem::swap(&mut self.scratch.streams, &mut self.scratch.next_streams);
        Ok(())
    }

    fn download_f32(&self, buf: &Buffer, dst: &mut [f32]) -> Result<(), ModelError> {
        self.dev.download(buf, f32_as_bytes_mut(dst)).map_err(cuda_err)
    }

    /// Runs one token on GPU (and synchronizes MoE partials over `self.comm`), returning `[vocab_size]` logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        self.pending_engram_prefetch = None;
        if (token as usize) >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("token id {token} >= vocab_size {}", self.cfg.vocab_size)));
        }
        if self.pos >= self.max_seq {
            return Err(ModelError::Capacity(format!("sequence length {} reached max_seq {}", self.pos, self.max_seq)));
        }
        let pos = self.pos;
        let h = self.cfg.hidden_size;
        let d = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let hc = self.cfg.hc_mult;
        let top_k = self.cfg.num_experts_per_tok;
        let eps = self.cfg.rms_norm_eps;
        let win = self.cfg.sliding_window;
        let world_size = self.comm.world_size();

        let engram_hashes = if let Some(layout) = &self.engram_layout {
            self.history.push(self.token_map[token as usize]);
            Some(layout.hash_at(&self.history, pos, self.pad_compressed_id))
        } else {
            None
        };
        let engram_rx = engram_hashes.as_ref().and_then(|hashes| {
            spawn_engram_prefetch(&self.layers, self.cfg.engram_head_dim, std::slice::from_ref(hashes))
        });

        // GPU embedding lookup + replication across `hc_mult` streams; reset `hc_pre_a` to identity.
        {
            let mut eptr = self.embed.handle;
            let mut sptr = self.scratch.streams.handle;
            let mut tok = token;
            let mut hcu = hc as u32;
            let mut hu = h as u32;
            let mut args: [*mut c_void; 5] = [
                &mut eptr as *mut _ as *mut c_void,
                &mut sptr as *mut _ as *mut c_void,
                &mut tok as *mut _ as *mut c_void,
                &mut hcu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
            ];
            // SAFETY: `embed` holds `[vocab_size, h]` BF16, `token < vocab_size`, `streams` holds `[hc, h]`.
            unsafe { self.k.embed_replicate.launch((hu.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }
        self.dev.copy_dto_d(&self.scratch.hc_pre_a, 0, &self.identity_pre, 0, hc * 4).map_err(cuda_err)?;

        // Fill sliding-window ring indices `all_idxs[0..win]` ONCE on GPU for all layers.
        {
            let mut idx_ptr = self.scratch.all_idxs.handle;
            let mut winu = win as u32;
            let mut posu = pos as u32;
            let mut args: [*mut c_void; 3] = [
                &mut idx_ptr as *mut _ as *mut c_void,
                &mut winu as *mut _ as *mut c_void,
                &mut posu as *mut _ as *mut c_void,
            ];
            // SAFETY: `all_idxs` holds at least `win` i32 elements.
            unsafe { self.k.fill_window_idxs.launch((winu.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }

        let mut shared_kv_owner: Option<usize> = None;
        let mut shared_topk_len: usize = 0;
        let mut has_candidates = false;
        let attn_out_buf = self.reduce_mapped_f32.as_ref().map_or(self.scratch.attn_out, MappedBuffer::device_buffer);
        let moe_out_buf = self.reduce_mapped_f32.as_ref().map_or(self.scratch.moe_out, MappedBuffer::device_buffer);
        let scoring_code: u32 = match self.cfg.scoring_func {
            ScoringFunc::SqrtSoftplus => 0,
            ScoringFunc::Sigmoid => 1,
            ScoringFunc::Softmax => 2,
        };

        for l in 0..self.cfg.num_hidden_layers {
            // 1. Optional disk-backed Engram injection (prefetched on a background thread before layer 0).
            if let Some(eg) = &self.layers[l].engram {
                if let Some(rx) = &engram_rx {
                    let (got_l, in_dim, gathered) =
                        rx.recv().map_err(|_| ModelError::Device("engram prefetch thread aborted".into()))??;
                    debug_assert_eq!(got_l, l);
                    self.dev.upload(&self.scratch.engram_in_bf16, u16_as_bytes(&gathered)).map_err(cuda_err)?;
                    {
                        let mut in_p = self.scratch.engram_in_bf16.handle;
                        let mut out_p = self.scratch.engram_in.handle;
                        let mut tot = gathered.len() as u32;
                        let mut cargs: [*mut c_void; 3] = [
                            &mut in_p as *mut _ as *mut c_void,
                            &mut out_p as *mut _ as *mut c_void,
                            &mut tot as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `engram_in_bf16` and `engram_in` both hold `>= tot` elements.
                        unsafe { self.k.bf16_to_f32_vec.launch((tot.div_ceil(1024), 1, 1), (256, 1, 1), &mut cargs) }
                            .map_err(cuda_err)?;
                    }
                    self.launch_linear(
                        &eg.wkv,
                        &self.scratch.engram_in,
                        &self.scratch.engram_kv,
                        (hc + 1) * h,
                        in_dim,
                        false,
                    )?;
                    let mut sptr = self.scratch.streams.handle;
                    let mut kvptr = self.scratch.engram_kv.handle;
                    let mut qwptr = eg.q_weight.handle;
                    let mut kwptr = eg.k_weight.handle;
                    let mut hcu = hc as u32;
                    let mut hu = h as u32;
                    let mut e = eps;
                    let mut args: [*mut c_void; 7] = [
                        &mut sptr as *mut _ as *mut c_void,
                        &mut kvptr as *mut _ as *mut c_void,
                        &mut qwptr as *mut _ as *mut c_void,
                        &mut kwptr as *mut _ as *mut c_void,
                        &mut hcu as *mut _ as *mut c_void,
                        &mut hu as *mut _ as *mut c_void,
                        &mut e as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `streams` holds `[hc, h]`, `engram_kv` holds `[hc + 1, h]`, `q_weight` and `k_weight` hold `[hc, h]`.
                    unsafe { self.k.engram_inject.launch((hcu, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
                }
            }

            // Capture target-layer attention input (`h.mean(dim=2)`) for DSpark MTP.
            if let Some(ds) = &self.dspark {
                if let Some(slot) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    self.launch_mean_streams(&ds.main_hidden, 1, self.cfg.dspark_target_layer_ids.len() * h, slot * h)?;
                }
            }

            // 2. Attention sub-block with GPU-resident lagged mHC (consumes `hc_pre_a`, writes next to `hc_pre_b`).
            self.launch_hc_mixes(
                &self.layers[l].hc_attn_fn,
                &self.layers[l].hc_attn_base,
                self.layers[l].hc_attn_scale,
                &self.scratch.hc_pre_b,
            )?;
            self.launch_hc_pre(&self.scratch.hc_pre_a)?;
            self.launch_rmsnorm(&self.scratch.collapsed, &self.layers[l].attn_norm, &self.scratch.normed, h, eps)?;

            let ratio = self.cfg.compress_ratios[l];
            let freqs = if ratio > 0 { &self.freqs_compress } else { &self.freqs_base };

            self.launch_linear(
                &self.layers[l].wq_a,
                &self.scratch.normed,
                &self.scratch.qr_raw,
                self.cfg.q_lora_rank,
                h,
                false,
            )?;
            self.launch_rmsnorm(
                &self.scratch.qr_raw,
                &self.layers[l].q_norm,
                &self.scratch.qr,
                self.cfg.q_lora_rank,
                eps,
            )?;
            if let Some(wq_b) = &self.layers[l].wq_b {
                self.launch_linear(
                    wq_b,
                    &self.scratch.qr,
                    &self.scratch.q,
                    self.local_heads * d,
                    self.cfg.q_lora_rank,
                    false,
                )?;
                self.launch_rope(&self.scratch.q, freqs, self.local_heads, d, rd, pos, false)?;
            }

            self.launch_linear(&self.layers[l].wkv, &self.scratch.normed, &self.scratch.wkv_raw, d, h, false)?;
            self.launch_rmsnorm(&self.scratch.wkv_raw, &self.layers[l].kv_norm, &self.scratch.wkv, d, eps)?;
            self.launch_rope(&self.scratch.wkv, freqs, 1, d, rd, pos, false)?;
            {
                let mut ptr = self.scratch.wkv.handle;
                let mut du = d as u32;
                let mut args: [*mut c_void; 2] = [&mut ptr as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void];
                // SAFETY: `wkv` holds `d` f32s and `d` is divisible by 32.
                unsafe { self.k.act_quant_fp8_ue8m0.launch((du / 32, 1, 1), (32, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            let win_slot = pos % win;
            self.dev.copy_dto_d(&self.window_kv[l], win_slot * d * 4, &self.scratch.wkv, 0, d * 4).map_err(cuda_err)?;

            let (comp_kv_ptr, n_slots): (u64, usize) = if let Some(nz_ratio) = std::num::NonZeroUsize::new(ratio) {
                let comp_len = (pos + 1) / nz_ratio;
                let mut did_pool = false;
                if let Some(comp_w) = &self.layers[l].compressor {
                    self.launch_bf16_matvec(&comp_w.wkv, &self.scratch.normed, &self.scratch.comp_kv_tmp, d, h, false)?;
                    let score_ptr = if let Some(wg) = &comp_w.wgate {
                        self.launch_bf16_matvec(wg, &self.scratch.normed, &self.scratch.comp_score_tmp, d, h, false)?;
                        self.scratch.comp_score_tmp.handle
                    } else {
                        0u64
                    };
                    did_pool = (pos + 1).is_multiple_of(ratio);
                    let mut kvin = self.scratch.comp_kv_tmp.handle;
                    let mut scin = score_ptr;
                    let mut kvs = comp_w.kv_state.handle;
                    let mut scs = comp_w.score_state.handle;
                    let mut nw = comp_w.norm.handle;
                    let mut out_lat = self.scratch.comp_lat_tmp.handle;
                    let mut rat = ratio as u32;
                    let mut du = d as u32;
                    let mut slot = (pos % ratio) as u32;
                    let mut dp = u32::from(did_pool);
                    let mut e = eps;
                    let mut args: [*mut c_void; 11] = [
                        &mut kvin as *mut _ as *mut c_void,
                        &mut scin as *mut _ as *mut c_void,
                        &mut kvs as *mut _ as *mut c_void,
                        &mut scs as *mut _ as *mut c_void,
                        &mut nw as *mut _ as *mut c_void,
                        &mut out_lat as *mut _ as *mut c_void,
                        &mut rat as *mut _ as *mut c_void,
                        &mut du as *mut _ as *mut c_void,
                        &mut slot as *mut _ as *mut c_void,
                        &mut dp as *mut _ as *mut c_void,
                        &mut e as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `comp_kv_tmp`/`comp_score_tmp`/`norm`/`comp_lat_tmp` hold `d <= 1024` f32s; `kv_state`/`score_state` hold `ratio * d` f32s.
                    unsafe { self.k.compressor_push_and_pool.launch((1, 1, 1), (256, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                    shared_kv_owner = Some(l);
                }

                let owner = shared_kv_owner.expect("kv_source precedes compressed layer");
                if let Some(idx_w) = &self.layers[l].indexer {
                    let idim = self.cfg.index_head_dim;
                    let ih = self.cfg.index_n_heads;
                    if did_pool {
                        if let (Some(wk), Some(kn)) = (&idx_w.wk, &idx_w.k_norm) {
                            self.launch_bf16_matvec(
                                wk,
                                &self.scratch.comp_lat_tmp,
                                &self.scratch.comp_kv_tmp,
                                idim,
                                d,
                                false,
                            )?;
                            self.launch_rmsnorm(&self.scratch.comp_kv_tmp, kn, &self.scratch.ik_tmp, idim, eps)?;
                            let fpos = pos + 1 - ratio;
                            self.launch_rope(&self.scratch.ik_tmp, freqs, 1, idim, rd, fpos, false)?;
                            let slot = pos / nz_ratio;
                            let out_ptr = self.index_k[&owner].handle + (slot * self.ik_row_bytes()) as u64;
                            self.launch_quant_ik_rows(self.scratch.ik_tmp.handle, out_ptr, 1)?;
                        }
                    }
                    if comp_len == 0 {
                        shared_topk_len = 0;
                    } else {
                        self.launch_linear(
                            &idx_w.wq_b,
                            &self.scratch.qr,
                            &self.scratch.iq,
                            ih * idim,
                            self.cfg.q_lora_rank,
                            false,
                        )?;
                        self.launch_rope(&self.scratch.iq, freqs, ih, idim, rd, pos, false)?;
                        self.launch_quant_ik_rows(self.scratch.iq.handle, self.scratch.iq_bf16.handle, ih)?;
                        self.launch_bf16_matvec(
                            &idx_w.weights_proj,
                            &self.scratch.normed,
                            &self.scratch.iw,
                            ih,
                            h,
                            false,
                        )?;
                        {
                            let mut iw_ptr = self.scratch.iw.handle;
                            let mut ihu = ih as u32;
                            let mut wscale = (idim as f32).powf(-0.5) * (ih as f32).powf(-0.5);
                            let mut args: [*mut c_void; 3] = [
                                &mut iw_ptr as *mut _ as *mut c_void,
                                &mut ihu as *mut _ as *mut c_void,
                                &mut wscale as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `iw` holds `ih` f32 elements.
                            unsafe { self.k.scale_f32.launch((ihu.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                                .map_err(cuda_err)?;
                        }
                        let topk_len = comp_len.min(self.cfg.index_topk);
                        self.launch_indexer_select_batch(
                            l,
                            owner,
                            pos,
                            ratio,
                            1,
                            win,
                            0,
                            topk_len,
                            &mut has_candidates,
                            false,
                        )?;
                        shared_topk_len = topk_len;
                    }
                }

                if did_pool {
                    let fpos = pos + 1 - ratio;
                    self.launch_rope(&self.scratch.comp_lat_tmp, freqs, 1, d, rd, fpos, false)?;
                    let slot = pos / nz_ratio;
                    let out_ptr = self.compress_kv[&owner].handle + (slot * self.ckv_row_bytes()) as u64;
                    self.launch_quant_ckv_rows(self.scratch.comp_lat_tmp.handle, out_ptr, 1)?;
                }

                (self.compress_kv[&owner].handle, win + shared_topk_len)
            } else {
                (self.window_kv[l].handle, win)
            };

            if self.local_heads > 0 {
                let attn_sink = self.layers[l].attn_sink.expect("local_heads > 0 implies attn_sink");
                let wo_a = self.layers[l].wo_a.as_ref().expect("local_heads > 0 implies wo_a");
                let wo_b = self.layers[l].wo_b.as_ref().expect("local_heads > 0 implies wo_b");
                {
                    let mut qptr = self.scratch.q.handle;
                    let mut wkv_ptr = self.window_kv[l].handle;
                    let mut ckv_ptr = comp_kv_ptr;
                    let mut sink_ptr = attn_sink.handle;
                    let mut idx_ptr = self.scratch.all_idxs.handle;
                    let mut optr = self.scratch.attn_o.handle;
                    let mut po_ptr = self.scratch.attn_partial_o.handle;
                    let mut pm_ptr = self.scratch.attn_partial_m.handle;
                    let mut pl_ptr = self.scratch.attn_partial_l.handle;
                    let mut nhu = self.local_heads as u32;
                    let mut du = d as u32;
                    let mut winu = win as u32;
                    let mut nsu = n_slots as u32;
                    let head_groups = nhu.div_ceil(16);
                    let target_splits = (96 / head_groups).min(48);
                    let mut num_splits = if nsu <= 64 { 1u32 } else { (nsu / 24).min(target_splits).max(1) };
                    let mut inv_sd = (d as f32).powf(-0.5);
                    let mut args: [*mut c_void; 15] = [
                        &mut qptr as *mut _ as *mut c_void,
                        &mut wkv_ptr as *mut _ as *mut c_void,
                        &mut ckv_ptr as *mut _ as *mut c_void,
                        &mut sink_ptr as *mut _ as *mut c_void,
                        &mut idx_ptr as *mut _ as *mut c_void,
                        &mut optr as *mut _ as *mut c_void,
                        &mut po_ptr as *mut _ as *mut c_void,
                        &mut pm_ptr as *mut _ as *mut c_void,
                        &mut pl_ptr as *mut _ as *mut c_void,
                        &mut nhu as *mut _ as *mut c_void,
                        &mut du as *mut _ as *mut c_void,
                        &mut winu as *mut _ as *mut c_void,
                        &mut nsu as *mut _ as *mut c_void,
                        &mut num_splits as *mut _ as *mut c_void,
                        &mut inv_sd as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `q` and `attn_o` hold `[local_heads, d]`, `d <= 512` divisible by 4, `partial_{o,m,l}` are
                    // sized for up to 48 splits, and `all_idxs` indices are within `window_kv[l]` or `compress_kv[owner]`.
                    let splitk_k = if self.use_packed_fp4_kv {
                        &self.k.sparse_attn_splitk_fp4
                    } else {
                        &self.k.sparse_attn_splitk
                    };
                    unsafe { splitk_k.launch((head_groups, num_splits, 1), (32, 8, 1), &mut args) }
                        .map_err(cuda_err)?;
                    if num_splits > 1 {
                        let mut cargs: [*mut c_void; 8] = [
                            &mut po_ptr as *mut _ as *mut c_void,
                            &mut pm_ptr as *mut _ as *mut c_void,
                            &mut pl_ptr as *mut _ as *mut c_void,
                            &mut sink_ptr as *mut _ as *mut c_void,
                            &mut optr as *mut _ as *mut c_void,
                            &mut nhu as *mut _ as *mut c_void,
                            &mut du as *mut _ as *mut c_void,
                            &mut num_splits as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `partial_{o,m,l}` hold `num_splits <= 48` entries per head and `attn_o` holds `[local_heads, d]`.
                        unsafe { self.k.sparse_attn_combine.launch((nhu, 1, 1), (128, 1, 1), &mut cargs) }
                            .map_err(cuda_err)?;
                    }
                }

                self.launch_rope(&self.scratch.attn_o, freqs, self.local_heads, d, rd, pos, true)?;
                {
                    let mut ptr = self.scratch.attn_o.handle;
                    let mut nu = (self.local_heads * d) as u32;
                    let mut args: [*mut c_void; 2] =
                        [&mut ptr as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
                    // SAFETY: `attn_o` holds `local_heads * d` f32s (divisible by 32).
                    unsafe { self.k.act_quant_fp8_ue8m0.launch((nu / 32, 1, 1), (32, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                }
                {
                    let mut optr = self.scratch.attn_o.handle;
                    let mut mptr = self.scratch.wo_mid.handle;
                    let mut og = self.local_o_groups as u32;
                    let mut gin = (self.cfg.heads_per_o_group() * d) as u32;
                    let mut olr = self.cfg.o_lora_rank as u32;
                    let total_rows = og * olr;
                    match wo_a {
                        DevLinear::Fp8 { values, scales } => {
                            let mut vptr = values.handle;
                            let mut sptr = scales.handle;
                            let mut args: [*mut c_void; 7] = [
                                &mut optr as *mut _ as *mut c_void,
                                &mut vptr as *mut _ as *mut c_void,
                                &mut sptr as *mut _ as *mut c_void,
                                &mut mptr as *mut _ as *mut c_void,
                                &mut og as *mut _ as *mut c_void,
                                &mut gin as *mut _ as *mut c_void,
                                &mut olr as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `attn_o` is `[og * gin]`, `wo_a` values `[og*olr, gin]`, scales `[og*olr/32, gin/32]`, `wo_mid` `[og*olr]`.
                            unsafe {
                                self.k.grouped_wo_a_fp8.launch((total_rows.div_ceil(4), 1, 1), (32, 4, 1), &mut args)
                            }
                            .map_err(cuda_err)?;
                        }
                        DevLinear::Bf16(w) => {
                            let mut wptr = w.handle;
                            let mut args: [*mut c_void; 6] = [
                                &mut optr as *mut _ as *mut c_void,
                                &mut wptr as *mut _ as *mut c_void,
                                &mut mptr as *mut _ as *mut c_void,
                                &mut og as *mut _ as *mut c_void,
                                &mut gin as *mut _ as *mut c_void,
                                &mut olr as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `attn_o` is `[og * gin]`, `wo_a` is `[og*olr, gin]` BF16, `wo_mid` is `[og*olr]`.
                            unsafe {
                                self.k.grouped_wo_a_bf16.launch((total_rows.div_ceil(4), 1, 1), (32, 4, 1), &mut args)
                            }
                            .map_err(cuda_err)?;
                        }
                    }
                }
                self.launch_linear(wo_b, &self.scratch.wo_mid, &attn_out_buf, h, self.local_wo_rows, false)?;
            }

            if world_size > 1 {
                self.dev.synchronize().map_err(cuda_err)?;
                let slice = self.reduce_mapped_f32.as_mut().expect("world_size > 1").as_f32_mut(h);
                if self.local_heads == 0 {
                    slice.fill(0.0);
                }
                self.comm.allreduce_sum_f32(slice)?;
            }
            self.launch_hc_post(&attn_out_buf)?;

            // 3. FFN / MoE sub-block with GPU-resident lagged mHC (consumes `hc_pre_b`, writes next to `hc_pre_a`).
            self.launch_hc_mixes(
                &self.layers[l].hc_ffn_fn,
                &self.layers[l].hc_ffn_base,
                self.layers[l].hc_ffn_scale,
                &self.scratch.hc_pre_a,
            )?;
            self.launch_hc_pre(&self.scratch.hc_pre_b)?;
            self.launch_rmsnorm(&self.scratch.collapsed, &self.layers[l].ffn_norm, &self.scratch.normed, h, eps)?;

            self.launch_bf16_matvec(
                &self.layers[l].gate_weight,
                &self.scratch.normed,
                &self.scratch.gate_logits,
                self.cfg.n_routed_experts,
                h,
                false,
            )?;
            {
                let mut gl_ptr = self.scratch.gate_logits.handle;
                let mut gb_ptr = self.layers[l].gate_bias.handle;
                let mut ids_ptr = self.scratch.chosen_ids.handle;
                let mut w_ptr = self.scratch.chosen_weights.handle;
                let mut ne = self.cfg.n_routed_experts as u32;
                let mut tk = top_k as u32;
                let mut sf = scoring_code;
                let mut norm_p = u32::from(self.cfg.norm_topk_prob);
                let mut rs = self.cfg.routed_scaling_factor;
                let mut args: [*mut c_void; 9] = [
                    &mut gl_ptr as *mut _ as *mut c_void,
                    &mut gb_ptr as *mut _ as *mut c_void,
                    &mut ids_ptr as *mut _ as *mut c_void,
                    &mut w_ptr as *mut _ as *mut c_void,
                    &mut ne as *mut _ as *mut c_void,
                    &mut tk as *mut _ as *mut c_void,
                    &mut sf as *mut _ as *mut c_void,
                    &mut norm_p as *mut _ as *mut c_void,
                    &mut rs as *mut _ as *mut c_void,
                ];
                // SAFETY: `gate_logits` and `gate_bias` hold `n_routed_experts` f32s; `chosen_ids` and `chosen_weights` hold `top_k`.
                unsafe { self.k.router_choose.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
            }

            let mut limit = self.cfg.swiglu_limit;
            let mut inter_u = self.routed_local_inter as u32;
            let mut h_u = h as u32;
            let mut tk_u = top_k as u32;
            let mut off_u = self.expert_offset as u32;
            let mut loc_u = self.local_experts as u32;

            match &self.layers[l].routed {
                DevRoutedExperts::Mxfp4 {
                    w1_codes_ptrs,
                    w1_scales_ptrs,
                    w2_codes_ptrs,
                    w2_scales_ptrs,
                    w3_codes_ptrs,
                    w3_scales_ptrs,
                    ..
                } => {
                    // Quantize `normed` once (block-32 FP8 UE8M0, W4A8) for both routed & shared experts!
                    self.dev
                        .copy_dto_d(&self.scratch.quant_tmp, 0, &self.scratch.normed, 0, h * 4)
                        .map_err(cuda_err)?;
                    {
                        let mut ptr = self.scratch.quant_tmp.handle;
                        let mut args: [*mut c_void; 2] =
                            [&mut ptr as *mut _ as *mut c_void, &mut h_u as *mut _ as *mut c_void];
                        // SAFETY: `quant_tmp` holds `h` f32s (divisible by 32).
                        unsafe { self.k.act_quant_fp8_ue8m0.launch((h_u / 32, 1, 1), (32, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                    {
                        let mut p1c = w1_codes_ptrs.handle;
                        let mut p1s = w1_scales_ptrs.handle;
                        let mut p3c = w3_codes_ptrs.handle;
                        let mut p3s = w3_scales_ptrs.handle;
                        let mut xptr = self.scratch.quant_tmp.handle;
                        let mut ids = self.scratch.chosen_ids.handle;
                        let mut wts = self.scratch.chosen_weights.handle;
                        let mut act = self.scratch.moe_act.handle;
                        let mut args: [*mut c_void; 13] = [
                            &mut p1c as *mut _ as *mut c_void,
                            &mut p1s as *mut _ as *mut c_void,
                            &mut p3c as *mut _ as *mut c_void,
                            &mut p3s as *mut _ as *mut c_void,
                            &mut xptr as *mut _ as *mut c_void,
                            &mut ids as *mut _ as *mut c_void,
                            &mut wts as *mut _ as *mut c_void,
                            &mut act as *mut _ as *mut c_void,
                            &mut inter_u as *mut _ as *mut c_void,
                            &mut h_u as *mut _ as *mut c_void,
                            &mut off_u as *mut _ as *mut c_void,
                            &mut loc_u as *mut _ as *mut c_void,
                            &mut limit as *mut _ as *mut c_void,
                        ];
                        // SAFETY: pointer tables hold `local_experts` valid device buffers; `moe_act` holds `[top_k, inter]`.
                        unsafe {
                            self.k.mxfp4_gate_up_silu_routed.launch(
                                (inter_u.div_ceil(4), tk_u, 1),
                                (32, 4, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    }
                    {
                        let mut act = self.scratch.moe_act.handle;
                        let mut ids = self.scratch.chosen_ids.handle;
                        let mut args: [*mut c_void; 5] = [
                            &mut act as *mut _ as *mut c_void,
                            &mut ids as *mut _ as *mut c_void,
                            &mut inter_u as *mut _ as *mut c_void,
                            &mut off_u as *mut _ as *mut c_void,
                            &mut loc_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `moe_act` holds `[top_k, inter]` f32s (`inter` divisible by 32).
                        unsafe {
                            self.k.act_quant_fp8_ue8m0_routed.launch((inter_u / 32, tk_u, 1), (32, 1, 1), &mut args)
                        }
                        .map_err(cuda_err)?;
                    }
                    {
                        let mut p2c = w2_codes_ptrs.handle;
                        let mut p2s = w2_scales_ptrs.handle;
                        let mut act = self.scratch.moe_act.handle;
                        let mut ids = self.scratch.chosen_ids.handle;
                        let mut out = moe_out_buf.handle;
                        let mut args: [*mut c_void; 10] = [
                            &mut p2c as *mut _ as *mut c_void,
                            &mut p2s as *mut _ as *mut c_void,
                            &mut act as *mut _ as *mut c_void,
                            &mut ids as *mut _ as *mut c_void,
                            &mut out as *mut _ as *mut c_void,
                            &mut h_u as *mut _ as *mut c_void,
                            &mut inter_u as *mut _ as *mut c_void,
                            &mut tk_u as *mut _ as *mut c_void,
                            &mut off_u as *mut _ as *mut c_void,
                            &mut loc_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: pointer tables hold `local_experts` valid device buffers; `moe_out` holds `[h]`.
                        unsafe { self.k.mxfp4_down_routed.launch((h_u.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                }
                DevRoutedExperts::Bf16 { w1_ptrs, w2_ptrs, w3_ptrs, .. } => {
                    {
                        let mut p1 = w1_ptrs.handle;
                        let mut p3 = w3_ptrs.handle;
                        let mut xptr = self.scratch.normed.handle;
                        let mut ids = self.scratch.chosen_ids.handle;
                        let mut wts = self.scratch.chosen_weights.handle;
                        let mut act = self.scratch.moe_act.handle;
                        let mut args: [*mut c_void; 11] = [
                            &mut p1 as *mut _ as *mut c_void,
                            &mut p3 as *mut _ as *mut c_void,
                            &mut xptr as *mut _ as *mut c_void,
                            &mut ids as *mut _ as *mut c_void,
                            &mut wts as *mut _ as *mut c_void,
                            &mut act as *mut _ as *mut c_void,
                            &mut inter_u as *mut _ as *mut c_void,
                            &mut h_u as *mut _ as *mut c_void,
                            &mut off_u as *mut _ as *mut c_void,
                            &mut loc_u as *mut _ as *mut c_void,
                            &mut limit as *mut _ as *mut c_void,
                        ];
                        // SAFETY: pointer tables hold `local_experts` valid BF16 device buffers; `moe_act` holds `[top_k, inter]`.
                        unsafe {
                            self.k.bf16_gate_up_silu_routed.launch(
                                (inter_u.div_ceil(4), tk_u, 1),
                                (32, 4, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    }
                    {
                        let mut p2 = w2_ptrs.handle;
                        let mut act = self.scratch.moe_act.handle;
                        let mut ids = self.scratch.chosen_ids.handle;
                        let mut out = moe_out_buf.handle;
                        let mut args: [*mut c_void; 9] = [
                            &mut p2 as *mut _ as *mut c_void,
                            &mut act as *mut _ as *mut c_void,
                            &mut ids as *mut _ as *mut c_void,
                            &mut out as *mut _ as *mut c_void,
                            &mut h_u as *mut _ as *mut c_void,
                            &mut inter_u as *mut _ as *mut c_void,
                            &mut tk_u as *mut _ as *mut c_void,
                            &mut off_u as *mut _ as *mut c_void,
                            &mut loc_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: pointer table holds `local_experts` valid BF16 device buffers; `moe_out` holds `[h]`.
                        unsafe { self.k.bf16_down_routed.launch((h_u.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                }
            }

            if self.shared_count > 0 {
                let sw1 = self.layers[l].shared_w1.as_ref().expect("shared_count > 0 implies shared_w1");
                let sw2 = self.layers[l].shared_w2.as_ref().expect("shared_count > 0 implies shared_w2");
                let sw3 = self.layers[l].shared_w3.as_ref().expect("shared_count > 0 implies shared_w3");
                let mut sh_u = self.shared_count as u32;
                match (sw1, sw3) {
                    (DevLinear::Fp8 { values: w1v, scales: w1s }, DevLinear::Fp8 { values: w3v, scales: w3s }) => {
                        // Reuse already-quantized `quant_tmp` (block-32 FP8 UE8M0 of `normed`)!
                        let mut v1 = w1v.handle;
                        let mut s1 = w1s.handle;
                        let mut v3 = w3v.handle;
                        let mut s3 = w3s.handle;
                        let mut xq = self.scratch.quant_tmp.handle;
                        let mut act = self.scratch.moe_act.handle;
                        let mut args: [*mut c_void; 9] = [
                            &mut v1 as *mut _ as *mut c_void,
                            &mut s1 as *mut _ as *mut c_void,
                            &mut v3 as *mut _ as *mut c_void,
                            &mut s3 as *mut _ as *mut c_void,
                            &mut xq as *mut _ as *mut c_void,
                            &mut act as *mut _ as *mut c_void,
                            &mut sh_u as *mut _ as *mut c_void,
                            &mut h_u as *mut _ as *mut c_void,
                            &mut limit as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `w1`/`w3` are `[shared_count, h]` 2D FP8, `quant_tmp` holds `[h]`, `moe_act` holds at least `[shared_count]`.
                        unsafe { self.k.fp8_gate_up_silu.launch((sh_u.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                    _ => {
                        self.launch_linear(
                            sw1,
                            &self.scratch.normed,
                            &self.scratch.moe_g,
                            self.shared_count,
                            h,
                            false,
                        )?;
                        self.launch_linear(
                            sw3,
                            &self.scratch.normed,
                            &self.scratch.moe_u,
                            self.shared_count,
                            h,
                            false,
                        )?;
                        let mut gptr = self.scratch.moe_g.handle;
                        let mut uptr = self.scratch.moe_u.handle;
                        let mut aptr = self.scratch.moe_act.handle;
                        let mut sc = 1.0f32;
                        let mut args: [*mut c_void; 6] = [
                            &mut gptr as *mut _ as *mut c_void,
                            &mut uptr as *mut _ as *mut c_void,
                            &mut aptr as *mut _ as *mut c_void,
                            &mut sh_u as *mut _ as *mut c_void,
                            &mut limit as *mut _ as *mut c_void,
                            &mut sc as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `moe_g`, `moe_u`, and `moe_act` hold at least `shared_count` f32s.
                        unsafe {
                            self.k.silu_mul_clamped_scale.launch((sh_u.div_ceil(256), 1, 1), (256, 1, 1), &mut args)
                        }
                        .map_err(cuda_err)?;
                    }
                }
                self.launch_linear(sw2, &self.scratch.moe_act, &moe_out_buf, h, self.shared_count, true)?;
            }

            if world_size > 1 {
                self.dev.synchronize().map_err(cuda_err)?;
                let slice = self.reduce_mapped_f32.as_mut().expect("world_size > 1").as_f32_mut(h);
                self.comm.allreduce_sum_f32(slice)?;
            }

            self.launch_hc_post(&moe_out_buf)?;
        }

        self.pos += 1;
        if self.dspark.is_some() {
            if let Some(ds) = self.dspark.as_mut() {
                ds.pending_verify = None;
            }
            self.seed_mtp_kv_batch(pos, 1)?;
        }

        self.launch_hc_pre(&self.scratch.hc_pre_a)?;
        self.launch_rmsnorm(&self.scratch.collapsed, &self.norm, &self.scratch.normed, h, eps)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        if let Some(head) = &self.head {
            self.launch_bf16_matvec(head, &self.scratch.normed, &self.scratch.logits, self.vocab_count, h, false)?;
            self.download_f32(
                &self.scratch.logits,
                &mut logits[self.vocab_start..self.vocab_start + self.vocab_count],
            )?;
        }
        if world_size > 1 {
            self.comm.allreduce_sum_f32(&mut logits)?;
        }
        Ok(logits)
    }

    fn launch_quantize_fp8_pack(
        &self,
        x: &Buffer,
        cols: usize,
        batch: usize,
        write_f32: bool,
    ) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut eptr = self.scratch.quant_e4m3.handle;
        let mut sptr = self.scratch.quant_scales.handle;
        let mut fptr = if write_f32 { self.scratch.quant_tmp.handle } else { 0u64 };
        let mut tot = (batch * cols) as u32;
        let mut qargs: [*mut c_void; 5] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut eptr as *mut _ as *mut c_void,
            &mut sptr as *mut _ as *mut c_void,
            &mut fptr as *mut _ as *mut c_void,
            &mut tot as *mut _ as *mut c_void,
        ];
        // SAFETY: `x` holds `batch * cols` f32s (`cols % 32 == 0`); `quant_e4m3`, `quant_scales`, and `quant_tmp`
        // are sized for `MAX_PREFILL_BATCH * max_quant_len`.
        unsafe { self.k.act_quant_fp8_pack.launch((tot / 32, 1, 1), (32, 1, 1), &mut qargs) }.map_err(cuda_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear_batch_prequantized(
        &self,
        lin: &DevLinear,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        batch: usize,
        accumulate: bool,
    ) -> Result<(), ModelError> {
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let mut acc = u32::from(accumulate);
        match lin {
            DevLinear::Fp8 { values, scales } => {
                let mut vptr = values.handle;
                let mut sptr = scales.handle;
                let mut optr = out.handle;
                let mut xeptr = self.scratch.quant_e4m3.handle;
                let mut xsptr = self.scratch.quant_scales.handle;
                let mut args: [*mut c_void; 9] = [
                    &mut vptr as *mut _ as *mut c_void,
                    &mut sptr as *mut _ as *mut c_void,
                    &mut xeptr as *mut _ as *mut c_void,
                    &mut xsptr as *mut _ as *mut c_void,
                    &mut optr as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut c as *mut _ as *mut c_void,
                    &mut b as *mut _ as *mut c_void,
                    &mut acc as *mut _ as *mut c_void,
                ];
                // SAFETY: `quant_e4m3` (`[batch, cols]`) and `quant_scales` (`[batch, cols/32]`) hold packed FP8 `x`.
                if batch <= 8 {
                    unsafe { self.k.fp8_tc_gemm_b8.launch((r.div_ceil(16), 1, 1), (128, 1, 1), &mut args) }
                        .map_err(cuda_err)
                } else if batch > 64 && rows >= 4096 && rows.is_multiple_of(32) && cols.is_multiple_of(64) {
                    unsafe {
                        self.k.fp8_tc_gemm_b128.launch((r.div_ceil(128), b.div_ceil(64), 1), (256, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)
                } else if batch > 64 && rows.is_multiple_of(32) && cols.is_multiple_of(64) {
                    unsafe {
                        self.k.fp8_tc_gemm_b64.launch((r.div_ceil(64), b.div_ceil(64), 1), (128, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)
                } else {
                    unsafe { self.k.fp8_tc_gemm_b16.launch((r.div_ceil(32), b.div_ceil(16), 1), (64, 1, 1), &mut args) }
                        .map_err(cuda_err)
                }
            }
            DevLinear::Bf16(w) => self.launch_bf16_gemm(w, x, out, rows, cols, batch, accumulate),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear_batch(
        &self,
        lin: &DevLinear,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        batch: usize,
        accumulate: bool,
    ) -> Result<(), ModelError> {
        if matches!(lin, DevLinear::Fp8 { .. }) {
            self.launch_quantize_fp8_pack(x, cols, batch, false)?;
        }
        self.launch_linear_batch_prequantized(lin, x, out, rows, cols, batch, accumulate)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_sparse_attn_batch(
        &self,
        win_kv: &Buffer,
        batch_kv: &Buffer,
        comp_kv_ptr: u64,
        attn_sink: &Buffer,
        all_idxs_stride: usize,
        batch_kv_len: usize,
        n_slots: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let d = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let mut qptr = self.scratch.q.handle;
        let mut wkv_ptr = win_kv.handle;
        let mut bkv_ptr = batch_kv.handle;
        let mut ckv_ptr = comp_kv_ptr;
        let mut sink_ptr = attn_sink.handle;
        let mut idx_ptr = self.scratch.all_idxs.handle;
        let mut optr = self.scratch.attn_o.handle;
        let mut po_ptr = self.scratch.attn_partial_o.handle;
        let mut pm_ptr = self.scratch.attn_partial_m.handle;
        let mut pl_ptr = self.scratch.attn_partial_l.handle;
        let mut nhu = self.local_heads as u32;
        let mut du = d as u32;
        let mut winu = win as u32;
        let mut bkvu = batch_kv_len as u32;
        let mut strideu = all_idxs_stride as u32;
        let mut nsu = n_slots as u32;
        let bu = batch as u32;
        let head_groups = nhu.div_ceil(16);
        let max_splits = (MAX_ATTN_PARTIAL_SLOTS as u32 / bu).clamp(1, 48);
        let target_splits = (96u32 / (head_groups * bu)).clamp(1, max_splits);
        let mut num_splits = if nsu <= 64 { 1u32 } else { (nsu / 24).min(target_splits).max(1) };
        let mut inv_sd = (d as f32).powf(-0.5);
        let mut args: [*mut c_void; 18] = [
            &mut qptr as *mut _ as *mut c_void,
            &mut wkv_ptr as *mut _ as *mut c_void,
            &mut bkv_ptr as *mut _ as *mut c_void,
            &mut ckv_ptr as *mut _ as *mut c_void,
            &mut sink_ptr as *mut _ as *mut c_void,
            &mut idx_ptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut po_ptr as *mut _ as *mut c_void,
            &mut pm_ptr as *mut _ as *mut c_void,
            &mut pl_ptr as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut du as *mut _ as *mut c_void,
            &mut winu as *mut _ as *mut c_void,
            &mut bkvu as *mut _ as *mut c_void,
            &mut strideu as *mut _ as *mut c_void,
            &mut nsu as *mut _ as *mut c_void,
            &mut num_splits as *mut _ as *mut c_void,
            &mut inv_sd as *mut _ as *mut c_void,
        ];
        // SAFETY: `q`/`attn_o` hold `[batch, local_heads, d]`, `partial_{o,m,l}` hold `>= batch * num_splits`
        // entries per head, and `all_idxs` addresses valid `(win_kv, batch_kv, comp_kv)`.
        if d == 512 && num_splits == 1 && self.local_heads > 16 && self.local_heads <= 24 {
            let mut tc24_args: [*mut c_void; 13] = [
                &mut qptr as *mut _ as *mut c_void,
                &mut wkv_ptr as *mut _ as *mut c_void,
                &mut bkv_ptr as *mut _ as *mut c_void,
                &mut ckv_ptr as *mut _ as *mut c_void,
                &mut sink_ptr as *mut _ as *mut c_void,
                &mut idx_ptr as *mut _ as *mut c_void,
                &mut optr as *mut _ as *mut c_void,
                &mut nhu as *mut _ as *mut c_void,
                &mut winu as *mut _ as *mut c_void,
                &mut bkvu as *mut _ as *mut c_void,
                &mut strideu as *mut _ as *mut c_void,
                &mut nsu as *mut _ as *mut c_void,
                &mut inv_sd as *mut _ as *mut c_void,
            ];
            let k24 = if self.use_packed_fp4_kv {
                &self.k.sparse_flash_mqa_tc_d512_24h_fp4
            } else {
                &self.k.sparse_flash_mqa_tc_d512_24h
            };
            unsafe { k24.launch((1, 1, bu), (256, 1, 1), &mut tc24_args) }.map_err(cuda_err)?;
        } else if d == 512 {
            let mut tc_args: [*mut c_void; 17] = [
                &mut qptr as *mut _ as *mut c_void,
                &mut wkv_ptr as *mut _ as *mut c_void,
                &mut bkv_ptr as *mut _ as *mut c_void,
                &mut ckv_ptr as *mut _ as *mut c_void,
                &mut sink_ptr as *mut _ as *mut c_void,
                &mut idx_ptr as *mut _ as *mut c_void,
                &mut optr as *mut _ as *mut c_void,
                &mut po_ptr as *mut _ as *mut c_void,
                &mut pm_ptr as *mut _ as *mut c_void,
                &mut pl_ptr as *mut _ as *mut c_void,
                &mut nhu as *mut _ as *mut c_void,
                &mut winu as *mut _ as *mut c_void,
                &mut bkvu as *mut _ as *mut c_void,
                &mut strideu as *mut _ as *mut c_void,
                &mut nsu as *mut _ as *mut c_void,
                &mut num_splits as *mut _ as *mut c_void,
                &mut inv_sd as *mut _ as *mut c_void,
            ];
            let kd512 = if self.use_packed_fp4_kv {
                &self.k.sparse_flash_mqa_tc_d512_fp4
            } else {
                &self.k.sparse_flash_mqa_tc_d512
            };
            unsafe { kd512.launch((head_groups, num_splits, bu), (128, 1, 1), &mut tc_args) }.map_err(cuda_err)?;
        } else {
            unsafe { self.k.sparse_attn_splitk_batch.launch((head_groups, num_splits, bu), (32, 8, 1), &mut args) }
                .map_err(cuda_err)?;
        }
        if num_splits > 1 {
            let mut cargs: [*mut c_void; 8] = [
                &mut po_ptr as *mut _ as *mut c_void,
                &mut pm_ptr as *mut _ as *mut c_void,
                &mut pl_ptr as *mut _ as *mut c_void,
                &mut sink_ptr as *mut _ as *mut c_void,
                &mut optr as *mut _ as *mut c_void,
                &mut nhu as *mut _ as *mut c_void,
                &mut du as *mut _ as *mut c_void,
                &mut num_splits as *mut _ as *mut c_void,
            ];
            // SAFETY: `partial_{o,m,l}` hold `batch * num_splits` entries per head and `attn_o` holds `[batch, local_heads, d]`.
            unsafe { self.k.sparse_attn_combine_batch.launch((nhu, bu, 1), (128, 1, 1), &mut cargs) }
                .map_err(cuda_err)?;
        }
        Ok(())
    }

    /// Batched BF16 indexer scoring (native `m16n8k16` Tensor Core when `idim == 128 && ih <= 32`)
    /// + compact candidate block selection + 512-thread 2-pass radix top-k selection.
    #[allow(clippy::too_many_arguments)]
    fn launch_indexer_select_batch(
        &self,
        layer: usize,
        owner: usize,
        pos0: usize,
        ratio: usize,
        batch: usize,
        idx_offset: usize,
        out_stride: usize,
        pad_to: usize,
        has_candidates: &mut bool,
        prof_idx: bool,
    ) -> Result<(u64, u64, u64), ModelError> {
        let win = self.cfg.sliding_window;
        let idim = self.cfg.index_head_dim;
        let ih = self.cfg.index_n_heads;
        let use_tc = idim == 128 && ih <= 32;
        let is_cand_src = self.cfg.candidate_source_layer_id == Some(layer);
        let use_cands = self.cfg.candidate_source_layer_id.is_some_and(|src| layer > src) && *has_candidates;
        let ik_ptr_base = self.index_k[&owner].handle;
        let mut sc_us = 0u64;
        let mut cb_us = 0u64;
        let mut tk_us = 0u64;

        // Keep the active `scores` working set inside L2 cache (~18 MiB) while staying a multiple of
        // 48 SMs (48 blocks = 1 full wave for `select_topk_compressed_batch`, 96 = 2 full waves).
        let max_comp_end = (pos0 + batch) / ratio;
        let eff_len = if use_cands { self.cand_cap.min(max_comp_end) } else { max_comp_end };
        let sub_limit =
            if eff_len > INDEX_SCORE_LARGE_THRESHOLD { INDEX_SCORE_LARGE_SUB_BATCH } else { INDEX_SCORE_SUB_BATCH };

        let mut local_pairs_u32: Vec<u32> = Vec::new();
        let mut all_pairs_u32: Vec<u32> = Vec::new();
        let mut merged_cand_idxs: Vec<i32> = Vec::new();
        let mut merged_cand_counts: Vec<u32> = Vec::new();
        let mut merged_topk: Vec<i32> = Vec::new();

        let mut t0 = 0usize;
        while t0 < batch {
            let sub = (batch - t0).min(sub_limit);
            let sub_pos0 = pos0 + t0;
            let max_comp = (sub_pos0 + sub) / ratio;
            let use_sharded = self.comm.world_size() > 1 && !use_cands && max_comp >= self.shard_indexer_min_comp;
            if use_sharded {
                let ws = self.comm.world_size();
                let rank = self.comm.rank();
                let blk_align = if is_cand_src { self.cfg.candidate_block_size.max(1) } else { 1 };
                let total_units = max_comp.div_ceil(blk_align);
                let (unit_start, unit_count) = balanced_partition(total_units, rank, ws);
                let k_start = (unit_start * blk_align).min(max_comp);
                let k_end = ((unit_start + unit_count) * blk_align).min(max_comp);
                let local_max = k_end - k_start;

                let mut dyn_score_stride = local_max.max(4).next_multiple_of(4);
                if dyn_score_stride.is_multiple_of(1024) && dyn_score_stride + 4 <= self.score_stride {
                    dyn_score_stride += 4;
                }
                dyn_score_stride = dyn_score_stride.min(self.score_stride);
                let dyn_block_stride = unit_count.max(4).next_multiple_of(4).min(self.block_score_stride);

                let iq_sub = self.scratch.iq_bf16.handle + (t0 * ih * self.ik_row_bytes()) as u64;
                let iw_sub = self.scratch.iw.handle + (t0 * ih * 4) as u64;
                let out_sub = self.scratch.all_idxs.handle + ((t0 * out_stride + win) * 4) as u64;

                let t_sc = if prof_idx {
                    self.dev.synchronize().map_err(cuda_err)?;
                    Some(Instant::now())
                } else {
                    None
                };
                if local_max > 0 {
                    let mut ks_u = k_start as u32;
                    let mut ke_u = k_end as u32;
                    if self.use_packed_fp4_kv {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut subu = sub as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut p0u = sub_pos0 as u32;
                        let mut ratu = ratio as u32;
                        let mut args: [*mut c_void; 11] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut subu as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                            &mut p0u as *mut _ as *mut c_void,
                            &mut ratu as *mut _ as *mut c_void,
                            &mut ks_u as *mut _ as *mut c_void,
                            &mut ke_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `iq_bf16`, `index_k`, and `scores` cover `[sub, local_max]` at `[k_start, k_end)`.
                        unsafe {
                            self.k.indexer_scores_mxf4_tc_shard.launch(
                                ((local_max as u32).div_ceil(128), 1, 1),
                                (256, 1, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    } else if use_tc {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut idu = idim as u32;
                        let mut subu = sub as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut p0u = sub_pos0 as u32;
                        let mut ratu = ratio as u32;
                        let mut args: [*mut c_void; 12] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut idu as *mut _ as *mut c_void,
                            &mut subu as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                            &mut p0u as *mut _ as *mut c_void,
                            &mut ratu as *mut _ as *mut c_void,
                            &mut ks_u as *mut _ as *mut c_void,
                            &mut ke_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `iq_bf16`, `index_k`, and `scores` cover `[sub, local_max]` at `[k_start, k_end)`.
                        unsafe {
                            self.k.indexer_scores_bf16_tc_shard.launch(
                                ((local_max as u32).div_ceil(64), 1, 1),
                                (256, 1, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    } else {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut idu = idim as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut p0u = sub_pos0 as u32;
                        let mut ratu = ratio as u32;
                        let mut args: [*mut c_void; 11] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut idu as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                            &mut p0u as *mut _ as *mut c_void,
                            &mut ratu as *mut _ as *mut c_void,
                            &mut ks_u as *mut _ as *mut c_void,
                            &mut ke_u as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `iq_bf16`, `index_k`, and `scores` cover `[sub, local_max]` at `[k_start, k_end)`.
                        unsafe {
                            self.k.indexer_scores_bf16_batch_shard.launch(
                                ((local_max as u32).div_ceil(8), sub as u32, 1),
                                (32, 8, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    }
                }
                if let Some(t0_sc) = t_sc {
                    self.dev.synchronize().map_err(cuda_err)?;
                    sc_us += t0_sc.elapsed().as_micros() as u64;
                }

                let cand_pairs_u32 = if is_cand_src { sub * self.cfg.candidate_topk_blocks * 2 } else { 0 };
                let topk_pairs_u32 = sub * self.cfg.index_topk * 2;
                let total_pairs_u32 = cand_pairs_u32 + topk_pairs_u32;

                let t_cb = if prof_idx && is_cand_src { Some(Instant::now()) } else { None };
                if is_cand_src {
                    let mut sc_p = self.scratch.scores.handle;
                    let mut bs_p = self.scratch.block_scores.handle;
                    let mut out_p = self.scratch.shard_pairs.handle;
                    let mut ssu = dyn_score_stride as u32;
                    let mut bsu = dyn_block_stride as u32;
                    let mut p0u = sub_pos0 as u32;
                    let mut ratu = ratio as u32;
                    let mut tkb = self.cfg.candidate_topk_blocks as u32;
                    let mut bsz = self.cfg.candidate_block_size as u32;
                    let mut ks_u = k_start as u32;
                    let mut ke_u = k_end as u32;
                    let mut args: [*mut c_void; 11] = [
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut bs_p as *mut _ as *mut c_void,
                        &mut out_p as *mut _ as *mut c_void,
                        &mut ssu as *mut _ as *mut c_void,
                        &mut bsu as *mut _ as *mut c_void,
                        &mut p0u as *mut _ as *mut c_void,
                        &mut ratu as *mut _ as *mut c_void,
                        &mut tkb as *mut _ as *mut c_void,
                        &mut bsz as *mut _ as *mut c_void,
                        &mut ks_u as *mut _ as *mut c_void,
                        &mut ke_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `scores`, `block_scores`, and `shard_pairs[0..cand_pairs_u32]` cover `sub` rows.
                    unsafe {
                        self.k.select_cand_block_pairs_shard_batch.launch((sub as u32, 1, 1), (512, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)?;
                }
                if let Some(t0_cb) = t_cb {
                    self.dev.synchronize().map_err(cuda_err)?;
                    cb_us += t0_cb.elapsed().as_micros() as u64;
                }

                let t_tk = if prof_idx { Some(Instant::now()) } else { None };
                {
                    let mut sc_p = self.scratch.scores.handle;
                    let mut out_p = self.scratch.shard_pairs.handle + (cand_pairs_u32 * 4) as u64;
                    let mut ssu = dyn_score_stride as u32;
                    let mut p0u = sub_pos0 as u32;
                    let mut ratu = ratio as u32;
                    let mut tku = self.cfg.index_topk as u32;
                    let mut ks_u = k_start as u32;
                    let mut ke_u = k_end as u32;
                    let mut args: [*mut c_void; 8] = [
                        &mut sc_p as *mut _ as *mut c_void,
                        &mut out_p as *mut _ as *mut c_void,
                        &mut ssu as *mut _ as *mut c_void,
                        &mut p0u as *mut _ as *mut c_void,
                        &mut ratu as *mut _ as *mut c_void,
                        &mut tku as *mut _ as *mut c_void,
                        &mut ks_u as *mut _ as *mut c_void,
                        &mut ke_u as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `scores` and `shard_pairs[cand_pairs_u32..total_pairs_u32]` cover `sub` rows.
                    unsafe { self.k.select_topk_pairs_shard_batch.launch((sub as u32, 1, 1), (512, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                }

                local_pairs_u32.resize(total_pairs_u32, 0);
                self.dev
                    .download_offset(&self.scratch.shard_pairs, 0, u32_as_bytes_mut(&mut local_pairs_u32))
                    .map_err(cuda_err)?;
                all_pairs_u32.resize(ws * total_pairs_u32, 0);
                self.comm.allgather_u32(&local_pairs_u32, &mut all_pairs_u32)?;

                if is_cand_src {
                    merge_sharded_cand_blocks(
                        &all_pairs_u32,
                        ws,
                        sub,
                        total_pairs_u32,
                        self.cfg.candidate_topk_blocks,
                        self.cfg.candidate_block_size,
                        self.cand_cap,
                        sub_pos0,
                        ratio,
                        &mut merged_cand_idxs,
                        &mut merged_cand_counts,
                    );
                    self.dev
                        .upload_offset(&self.scratch.cand_idxs, t0 * self.cand_cap * 4, i32_as_bytes(&merged_cand_idxs))
                        .map_err(cuda_err)?;
                    self.dev
                        .upload_offset(&self.scratch.cand_counts, t0 * 4, u32_as_bytes(&merged_cand_counts))
                        .map_err(cuda_err)?;
                }

                let out_cols = self.cfg.index_topk.min(max_comp).max(pad_to);
                if out_cols > 0 {
                    merge_sharded_topk_slots(
                        &all_pairs_u32,
                        ws,
                        sub,
                        total_pairs_u32,
                        cand_pairs_u32,
                        self.cfg.index_topk,
                        sub_pos0,
                        ratio,
                        idx_offset,
                        out_cols,
                        &mut merged_topk,
                    );
                    if sub == 1 {
                        self.dev
                            .upload_offset(
                                &self.scratch.all_idxs,
                                (t0 * out_stride + win) * 4,
                                i32_as_bytes(&merged_topk),
                            )
                            .map_err(cuda_err)?;
                    } else {
                        self.dev
                            .upload_offset(&self.scratch.shard_pairs, 0, i32_as_bytes(&merged_topk))
                            .map_err(cuda_err)?;
                        let mut src_p = self.scratch.shard_pairs.handle;
                        let mut dst_p = out_sub;
                        let mut cols_u = out_cols as u32;
                        let mut dst_su = out_stride as u32;
                        let mut args: [*mut c_void; 4] = [
                            &mut src_p as *mut _ as *mut c_void,
                            &mut dst_p as *mut _ as *mut c_void,
                            &mut cols_u as *mut _ as *mut c_void,
                            &mut dst_su as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `shard_pairs` holds `[sub, out_cols]` i32s and `all_idxs` holds `sub` rows of `out_stride`.
                        unsafe { self.k.scatter_i32_rows.launch((sub as u32, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                }
                if let Some(t0_tk) = t_tk {
                    self.dev.synchronize().map_err(cuda_err)?;
                    tk_us += t0_tk.elapsed().as_micros() as u64;
                }
                t0 += sub;
                continue;
            }
            let cand_grid = self.cand_cap.min(max_comp);
            let active_cols = if use_cands { cand_grid } else { max_comp };
            // Compact 16-byte-aligned row stride avoids 2 MiB power-of-2 L2 set aliasing while
            // strictly staying within `INDEX_SCORE_SUB_BATCH * self.score_stride`.
            let mut dyn_score_stride = active_cols.max(4).next_multiple_of(4);
            if dyn_score_stride.is_multiple_of(1024) && dyn_score_stride + 4 <= self.score_stride {
                dyn_score_stride += 4;
            }
            dyn_score_stride = dyn_score_stride.min(self.score_stride);
            let num_blks = max_comp.div_ceil(self.cfg.candidate_block_size.max(1)).max(4);
            let dyn_block_stride = num_blks.next_multiple_of(4).min(self.block_score_stride);

            let iq_sub = self.scratch.iq_bf16.handle + (t0 * ih * self.ik_row_bytes()) as u64;
            let iw_sub = self.scratch.iw.handle + (t0 * ih * 4) as u64;
            let cand_idxs_sub = self.scratch.cand_idxs.handle + (t0 * self.cand_cap * 4) as u64;
            let cand_counts_sub = self.scratch.cand_counts.handle + (t0 * 4) as u64;
            let out_sub = self.scratch.all_idxs.handle + ((t0 * out_stride + win) * 4) as u64;

            let t_sc = if prof_idx {
                self.dev.synchronize().map_err(cuda_err)?;
                Some(Instant::now())
            } else {
                None
            };
            if max_comp > 0 {
                if !use_cands {
                    if self.use_packed_fp4_kv {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut subu = sub as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut p0u = sub_pos0 as u32;
                        let mut ratu = ratio as u32;
                        let mut args: [*mut c_void; 9] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut subu as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                            &mut p0u as *mut _ as *mut c_void,
                            &mut ratu as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `iq_bf16` holds `[sub, ih, 80]` packed MXFP4, `index_k` holds `[>=max_comp, 80]` packed MXFP4, `scores` holds `[sub, dyn_score_stride]`.
                        unsafe {
                            self.k.indexer_scores_mxf4_tc.launch(
                                ((max_comp as u32).div_ceil(128), 1, 1),
                                (256, 1, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    } else if use_tc {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut idu = idim as u32;
                        let mut subu = sub as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut p0u = sub_pos0 as u32;
                        let mut ratu = ratio as u32;
                        let mut args: [*mut c_void; 10] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut idu as *mut _ as *mut c_void,
                            &mut subu as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                            &mut p0u as *mut _ as *mut c_void,
                            &mut ratu as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `iq_bf16` holds `[sub, ih, 128]` BF16, `index_k` holds `[>=max_comp, 128]` BF16, `scores` holds `[sub, dyn_score_stride]`.
                        unsafe {
                            self.k.indexer_scores_bf16_tc.launch(
                                ((max_comp as u32).div_ceil(64), 1, 1),
                                (256, 1, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    } else {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut ci_p = 0u64;
                        let mut cc_p = 0u64;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut idu = idim as u32;
                        let mut ccap = self.cand_cap as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut p0u = sub_pos0 as u32;
                        let mut ratu = ratio as u32;
                        let mut args: [*mut c_void; 12] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut ci_p as *mut _ as *mut c_void,
                            &mut cc_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut idu as *mut _ as *mut c_void,
                            &mut ccap as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                            &mut p0u as *mut _ as *mut c_void,
                            &mut ratu as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `iq_bf16`, `index_k`, `iw`, and `scores` cover `[sub, max_comp]`.
                        unsafe {
                            self.k.indexer_scores_bf16_batch.launch(
                                ((max_comp as u32).div_ceil(8), sub as u32, 1),
                                (32, 8, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    }
                } else {
                    let cand_grid_u = cand_grid as u32;
                    if self.use_packed_fp4_kv {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut ci_p = cand_idxs_sub;
                        let mut cc_p = cand_counts_sub;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut ccap = self.cand_cap as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut args: [*mut c_void; 9] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut ci_p as *mut _ as *mut c_void,
                            &mut cc_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut ccap as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `cand_idxs`/`cand_counts` hold `[sub, cand_cap]` valid indices into packed MXFP4 `index_k`.
                        unsafe {
                            self.k.indexer_scores_mxf4_tc_cands.launch(
                                (cand_grid_u.div_ceil(128), sub as u32, 1),
                                (256, 1, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    } else if use_tc {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut ci_p = cand_idxs_sub;
                        let mut cc_p = cand_counts_sub;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut idu = idim as u32;
                        let mut ccap = self.cand_cap as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut args: [*mut c_void; 10] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut ci_p as *mut _ as *mut c_void,
                            &mut cc_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut idu as *mut _ as *mut c_void,
                            &mut ccap as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `cand_idxs`/`cand_counts` hold `[sub, cand_cap]` valid indices into `index_k`.
                        unsafe {
                            self.k.indexer_scores_bf16_tc_cands.launch(
                                (cand_grid_u.div_ceil(64), sub as u32, 1),
                                (256, 1, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    } else {
                        let mut iq_p = iq_sub;
                        let mut ik_p = ik_ptr_base;
                        let mut iw_p = iw_sub;
                        let mut ci_p = cand_idxs_sub;
                        let mut cc_p = cand_counts_sub;
                        let mut sc_p = self.scratch.scores.handle;
                        let mut ihu = ih as u32;
                        let mut idu = idim as u32;
                        let mut ccap = self.cand_cap as u32;
                        let mut ssu = dyn_score_stride as u32;
                        let mut p0u = sub_pos0 as u32;
                        let mut ratu = ratio as u32;
                        let mut args: [*mut c_void; 12] = [
                            &mut iq_p as *mut _ as *mut c_void,
                            &mut ik_p as *mut _ as *mut c_void,
                            &mut iw_p as *mut _ as *mut c_void,
                            &mut ci_p as *mut _ as *mut c_void,
                            &mut cc_p as *mut _ as *mut c_void,
                            &mut sc_p as *mut _ as *mut c_void,
                            &mut ihu as *mut _ as *mut c_void,
                            &mut idu as *mut _ as *mut c_void,
                            &mut ccap as *mut _ as *mut c_void,
                            &mut ssu as *mut _ as *mut c_void,
                            &mut p0u as *mut _ as *mut c_void,
                            &mut ratu as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `cand_idxs`/`cand_counts` hold `[sub, cand_cap]` valid indices into `index_k`.
                        unsafe {
                            self.k.indexer_scores_bf16_batch.launch(
                                (cand_grid_u.div_ceil(8), sub as u32, 1),
                                (32, 8, 1),
                                &mut args,
                            )
                        }
                        .map_err(cuda_err)?;
                    }
                }
            }
            if let Some(t0_sc) = t_sc {
                self.dev.synchronize().map_err(cuda_err)?;
                sc_us += t0_sc.elapsed().as_micros() as u64;
            }

            let t_cb = if prof_idx && is_cand_src { Some(Instant::now()) } else { None };
            if is_cand_src {
                let mut sc_p = self.scratch.scores.handle;
                let mut bs_p = self.scratch.block_scores.handle;
                let mut ci_p = cand_idxs_sub;
                let mut cc_p = cand_counts_sub;
                let mut ssu = dyn_score_stride as u32;
                let mut bsu = dyn_block_stride as u32;
                let mut ccap = self.cand_cap as u32;
                let mut p0u = sub_pos0 as u32;
                let mut ratu = ratio as u32;
                let mut tkb = self.cfg.candidate_topk_blocks as u32;
                let mut bsz = self.cfg.candidate_block_size as u32;
                let mut args: [*mut c_void; 11] = [
                    &mut sc_p as *mut _ as *mut c_void,
                    &mut bs_p as *mut _ as *mut c_void,
                    &mut ci_p as *mut _ as *mut c_void,
                    &mut cc_p as *mut _ as *mut c_void,
                    &mut ssu as *mut _ as *mut c_void,
                    &mut bsu as *mut _ as *mut c_void,
                    &mut ccap as *mut _ as *mut c_void,
                    &mut p0u as *mut _ as *mut c_void,
                    &mut ratu as *mut _ as *mut c_void,
                    &mut tkb as *mut _ as *mut c_void,
                    &mut bsz as *mut _ as *mut c_void,
                ];
                // SAFETY: `scores`/`block_scores`/`cand_idxs`/`cand_counts` hold `sub` slices.
                unsafe { self.k.select_candidate_blocks_batch.launch((sub as u32, 1, 1), (512, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            if let Some(t0_cb) = t_cb {
                self.dev.synchronize().map_err(cuda_err)?;
                cb_us += t0_cb.elapsed().as_micros() as u64;
            }

            let t_tk = if prof_idx { Some(Instant::now()) } else { None };
            if max_comp > 0 || pad_to > 0 {
                let mut sc_p = self.scratch.scores.handle;
                let mut ci_p = if use_cands { cand_idxs_sub } else { 0u64 };
                let mut cc_p = if use_cands { cand_counts_sub } else { 0u64 };
                let mut out_p = out_sub;
                let mut ssu = dyn_score_stride as u32;
                let mut ccap = self.cand_cap as u32;
                let mut osu = out_stride as u32;
                let mut p0u = sub_pos0 as u32;
                let mut ratu = ratio as u32;
                let mut tku = self.cfg.index_topk as u32;
                let mut offu = idx_offset as u32;
                let mut padu = pad_to as u32;
                let mut args: [*mut c_void; 12] = [
                    &mut sc_p as *mut _ as *mut c_void,
                    &mut ci_p as *mut _ as *mut c_void,
                    &mut cc_p as *mut _ as *mut c_void,
                    &mut out_p as *mut _ as *mut c_void,
                    &mut ssu as *mut _ as *mut c_void,
                    &mut ccap as *mut _ as *mut c_void,
                    &mut osu as *mut _ as *mut c_void,
                    &mut p0u as *mut _ as *mut c_void,
                    &mut ratu as *mut _ as *mut c_void,
                    &mut tku as *mut _ as *mut c_void,
                    &mut offu as *mut _ as *mut c_void,
                    &mut padu as *mut _ as *mut c_void,
                ];
                // SAFETY: `all_idxs` holds `sub` rows of `out_stride` ints with `win + max(topk, pad_to) <= out_stride`.
                unsafe { self.k.select_topk_compressed_batch.launch((sub as u32, 1, 1), (512, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            if let Some(t0_tk) = t_tk {
                self.dev.synchronize().map_err(cuda_err)?;
                tk_us += t0_tk.elapsed().as_micros() as u64;
            }

            t0 += sub;
        }
        if is_cand_src {
            *has_candidates = true;
        }
        Ok((sc_us, cb_us, tk_us))
    }

    fn launch_kv_scatter_batch(
        &self,
        win_kv: &Buffer,
        batch_kv: &Buffer,
        backup: Option<&Buffer>,
        pos0: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let d = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        if batch <= win || backup.is_none() {
            // When `batch > win` and no rollback backup is needed, only the final `win` tokens survive
            // in the circular `win_kv` buffer; scattering those `win` slots is guaranteed collision-free.
            let skip = batch.saturating_sub(win);
            let keep = batch - skip;
            let mut wptr = win_kv.handle;
            let mut bptr = batch_kv.handle + (skip * d * 4) as u64;
            let mut bakptr = backup.map_or(0u64, |b| b.handle);
            let mut du = d as u32;
            let mut winu = win as u32;
            let mut p0 = (pos0 + skip) as u32;
            let mut args: [*mut c_void; 6] = [
                &mut wptr as *mut _ as *mut c_void,
                &mut bptr as *mut _ as *mut c_void,
                &mut bakptr as *mut _ as *mut c_void,
                &mut du as *mut _ as *mut c_void,
                &mut winu as *mut _ as *mut c_void,
                &mut p0 as *mut _ as *mut c_void,
            ];
            // SAFETY: `keep <= win` guarantees all `(pos0 + skip + tok) % win` slots are distinct; `d % 4 == 0`.
            unsafe { self.k.kv_scatter_batch.launch(((du / 4).div_ceil(128), keep as u32, 1), (128, 1, 1), &mut args) }
                .map_err(cuda_err)
        } else {
            for t in 0..batch {
                let win_slot = (pos0 + t) % win;
                if let Some(bak) = backup {
                    self.dev.copy_dto_d(bak, t * d * 4, win_kv, win_slot * d * 4, d * 4).map_err(cuda_err)?;
                }
                self.dev.copy_dto_d(win_kv, win_slot * d * 4, batch_kv, t * d * 4, d * 4).map_err(cuda_err)?;
            }
            Ok(())
        }
    }

    fn launch_grouped_wo_a_batch(&self, wo_a: &DevLinear, batch: usize) -> Result<(), ModelError> {
        let d = self.cfg.head_dim;
        let mut mptr = self.scratch.wo_mid.handle;
        let mut og = self.local_o_groups as u32;
        let mut gin = (self.cfg.heads_per_o_group() * d) as u32;
        let mut olr = self.cfg.o_lora_rank as u32;
        let mut bu = batch as u32;
        let total_rows = og * olr;
        match wo_a {
            DevLinear::Fp8 { values, scales } => {
                self.launch_quantize_fp8_pack(&self.scratch.attn_o, self.local_heads * d, batch, false)?;
                let mut xeptr = self.scratch.quant_e4m3.handle;
                let mut xsptr = self.scratch.quant_scales.handle;
                let mut vptr = values.handle;
                let mut sptr = scales.handle;
                let mut args: [*mut c_void; 9] = [
                    &mut xeptr as *mut _ as *mut c_void,
                    &mut xsptr as *mut _ as *mut c_void,
                    &mut vptr as *mut _ as *mut c_void,
                    &mut sptr as *mut _ as *mut c_void,
                    &mut mptr as *mut _ as *mut c_void,
                    &mut og as *mut _ as *mut c_void,
                    &mut gin as *mut _ as *mut c_void,
                    &mut olr as *mut _ as *mut c_void,
                    &mut bu as *mut _ as *mut c_void,
                ];
                // SAFETY: `quant_e4m3`/`quant_scales` hold packed FP8 `attn_o` `[batch, og * gin]`, `wo_mid` `[batch, og * olr]`.
                if batch <= 8 {
                    unsafe {
                        self.k.grouped_wo_a_fp8_tc_b8.launch((total_rows.div_ceil(16), 1, 1), (128, 1, 1), &mut args)
                    }
                    .map_err(cuda_err)
                } else if batch > 64 && olr.is_multiple_of(32) && gin.is_multiple_of(64) {
                    unsafe {
                        self.k.grouped_wo_a_fp8_tc_b64.launch(
                            (olr.div_ceil(64), bu.div_ceil(64), og),
                            (128, 1, 1),
                            &mut args,
                        )
                    }
                    .map_err(cuda_err)
                } else {
                    unsafe {
                        self.k.grouped_wo_a_fp8_tc_b16.launch(
                            (total_rows.div_ceil(32), bu.div_ceil(16), 1),
                            (64, 1, 1),
                            &mut args,
                        )
                    }
                    .map_err(cuda_err)
                }
            }
            DevLinear::Bf16(w) => {
                {
                    let mut ptr = self.scratch.attn_o.handle;
                    let mut tot = (batch * self.local_heads * d) as u32;
                    let mut args: [*mut c_void; 2] =
                        [&mut ptr as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void];
                    // SAFETY: `attn_o` holds `batch * local_heads * d` f32s (divisible by 32).
                    unsafe { self.k.act_quant_fp8_ue8m0.launch((tot / 32, 1, 1), (32, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                }
                let mut optr = self.scratch.attn_o.handle;
                let mut wptr = w.handle;
                let mut args: [*mut c_void; 7] = [
                    &mut optr as *mut _ as *mut c_void,
                    &mut wptr as *mut _ as *mut c_void,
                    &mut mptr as *mut _ as *mut c_void,
                    &mut og as *mut _ as *mut c_void,
                    &mut gin as *mut _ as *mut c_void,
                    &mut olr as *mut _ as *mut c_void,
                    &mut bu as *mut _ as *mut c_void,
                ];
                // SAFETY: `attn_o` holds `[batch, og * gin]`, `wo_mid` holds `[batch, og * olr]`.
                unsafe {
                    self.k.grouped_wo_a_bf16_batch.launch(
                        (total_rows.div_ceil(32), bu.div_ceil(16), 1),
                        (16, 16, 1),
                        &mut args,
                    )
                }
                .map_err(cuda_err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bf16_gemm(
        &self,
        w: &Buffer,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        batch: usize,
        accumulate: bool,
    ) -> Result<(), ModelError> {
        let mut wptr = w.handle;
        let mut xptr = x.handle;
        let mut optr = out.handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let mut acc = u32::from(accumulate);
        let mut args: [*mut c_void; 7] = [
            &mut wptr as *mut _ as *mut c_void,
            &mut xptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: `w` holds `[rows, cols]` BF16, `x` holds `[batch, cols]` f32, `out` holds `[batch, rows]` f32.
        if batch <= 8 && cols.is_multiple_of(8) {
            unsafe { self.k.bf16_small_batch.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }.map_err(cuda_err)
        } else if batch <= 16 && cols.is_multiple_of(8) {
            unsafe { self.k.bf16_small_batch_b16.launch((r.div_ceil(4), 1, 1), (32, 4, 1), &mut args) }
                .map_err(cuda_err)
        } else if batch >= 32 && cols.is_multiple_of(32) {
            unsafe { self.k.bf16_tc_gemm_b64.launch((r.div_ceil(64), b.div_ceil(64), 1), (128, 1, 1), &mut args) }
                .map_err(cuda_err)
        } else {
            unsafe { self.k.bf16_gemm.launch((r.div_ceil(32), b.div_ceil(16), 1), (16, 16, 1), &mut args) }
                .map_err(cuda_err)
        }
    }

    fn launch_rmsnorm_batch(
        &self,
        x: &Buffer,
        w: &Buffer,
        out: &Buffer,
        n: usize,
        eps: f32,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut wptr = w.handle;
        let mut optr = out.handle;
        let mut nu = n as u32;
        let mut e = eps;
        let mut args: [*mut c_void; 5] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut wptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        // SAFETY: `x` and `out` hold `[batch, n]` f32s; `w` holds `[n]` f32s.
        unsafe { self.k.rmsnorm.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rope_batch(
        &self,
        x: &Buffer,
        freqs: &Buffer,
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos0: usize,
        batch: usize,
        inverse: bool,
    ) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut fptr = freqs.handle;
        let mut nh = heads as u32;
        let mut hd = head_dim as u32;
        let mut rd = rope_dim as u32;
        let mut p = pos0 as u32;
        let mut inv = u32::from(inverse);
        let mut args: [*mut c_void; 7] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut fptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut inv as *mut _ as *mut c_void,
        ];
        // SAFETY: `x` holds `[batch, heads, head_dim]` f32s, `freqs` holds `rope_dim / 2` f32s.
        unsafe { self.k.rope_interleaved.launch((nh, batch as u32, 1), (rd / 2, 1, 1), &mut args) }.map_err(cuda_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rope_batch_pos_ptr(
        &self,
        x: &Buffer,
        freqs: &Buffer,
        heads: usize,
        head_dim: usize,
        rope_dim: usize,
        batch: usize,
        inverse: bool,
    ) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut fptr = freqs.handle;
        let mut nh = heads as u32;
        let mut hd = head_dim as u32;
        let mut rd = rope_dim as u32;
        let mut pptr = self.scratch.pos_u32.handle;
        let mut inv = u32::from(inverse);
        let mut args: [*mut c_void; 7] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut fptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut pptr as *mut _ as *mut c_void,
            &mut inv as *mut _ as *mut c_void,
        ];
        // SAFETY: `x` holds `[batch, heads, head_dim]` f32s, `freqs` holds `rope_dim / 2` f32s, `pos_u32` holds 1 u32.
        unsafe { self.k.rope_interleaved_pos_ptr.launch((nh, batch as u32, 1), (rd / 2, 1, 1), &mut args) }
            .map_err(cuda_err)
    }

    fn launch_hc_mixes_batch(
        &self,
        hc_fn: &Buffer,
        hc_base: &Buffer,
        scale: [f32; 3],
        out_pre: &Buffer,
        batch: usize,
    ) -> Result<(), ModelError> {
        self.launch_hc_mixes_batch_from(&self.scratch.streams, hc_fn, hc_base, scale, out_pre, batch)
    }

    fn launch_hc_mixes_batch_from(
        &self,
        streams: &Buffer,
        hc_fn: &Buffer,
        hc_base: &Buffer,
        scale: [f32; 3],
        out_pre: &Buffer,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut sptr = streams.handle;
        let mut fptr = hc_fn.handle;
        let mut mptr = self.scratch.hc_mixes_raw.handle;
        let mut rptr = self.scratch.hc_rstd.handle;
        let mut hc = self.cfg.hc_mult as u32;
        let mut h = self.cfg.hidden_size as u32;
        let mut bu = batch as u32;
        let mut neps = self.cfg.rms_norm_eps;
        let mix_hc = (2 + self.cfg.hc_mult) * self.cfg.hc_mult;
        let mut proj_args: [*mut c_void; 8] = [
            &mut sptr as *mut _ as *mut c_void,
            &mut fptr as *mut _ as *mut c_void,
            &mut mptr as *mut _ as *mut c_void,
            &mut rptr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut neps as *mut _ as *mut c_void,
        ];
        // SAFETY: `streams` holds `[batch, hc, h]`, `hc_fn` holds `[mix_hc, hc*h]`, `hc_mixes_raw` holds `[batch, mix_hc]`, `hc_rstd` holds `[batch]`.
        if batch >= 16 {
            unsafe { self.k.hc_mixes_proj_batch.launch((bu.div_ceil(16), 1, 1), (256, 1, 1), &mut proj_args) }
                .map_err(cuda_err)?;
        } else {
            unsafe { self.k.hc_mixes_proj.launch(((mix_hc + 1) as u32, 1, 1), (256, 1, 1), &mut proj_args) }
                .map_err(cuda_err)?;
        }

        let mut bptr = hc_base.handle;
        let mut s0 = scale[0];
        let mut s1 = scale[1];
        let mut s2 = scale[2];
        let mut pre_ptr = out_pre.handle;
        let mut post_ptr = self.scratch.hc_post_w.handle;
        let mut comb_ptr = self.scratch.hc_comb_w.handle;
        let mut iters = self.cfg.hc_sinkhorn_iters as u32;
        let mut heps = self.cfg.hc_eps;
        let mut sink_args: [*mut c_void; 13] = [
            &mut rptr as *mut _ as *mut c_void,
            &mut mptr as *mut _ as *mut c_void,
            &mut bptr as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut pre_ptr as *mut _ as *mut c_void,
            &mut post_ptr as *mut _ as *mut c_void,
            &mut comb_ptr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut iters as *mut _ as *mut c_void,
            &mut heps as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
        ];
        // SAFETY: `hc_rstd` holds `[batch]`, `hc_mixes_raw` holds `[batch, mix_hc]`, `out_pre`/`hc_post_w` hold `[batch, hc]`, `hc_comb_w` holds `[batch, hc, hc]`.
        unsafe { self.k.hc_mixes_sinkhorn_batch.launch((bu.div_ceil(256), 1, 1), (256, 1, 1), &mut sink_args) }
            .map_err(cuda_err)
    }

    fn launch_hc_pre_batch(&self, pre: &Buffer, batch: usize) -> Result<(), ModelError> {
        self.launch_hc_pre_batch_from(&self.scratch.streams, pre, batch)
    }

    fn launch_hc_pre_batch_from(&self, streams: &Buffer, pre: &Buffer, batch: usize) -> Result<(), ModelError> {
        let mut sptr = streams.handle;
        let mut pptr = pre.handle;
        let mut optr = self.scratch.collapsed.handle;
        let mut hc = self.cfg.hc_mult as u32;
        let mut h = self.cfg.hidden_size as u32;
        let mut args: [*mut c_void; 5] = [
            &mut sptr as *mut _ as *mut c_void,
            &mut pptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        // SAFETY: `streams` holds `[batch, hc, h]`, `pre` holds `[batch, hc]`, `collapsed` holds `[batch, h]`.
        unsafe { self.k.hc_pre.launch((h.div_ceil(256), batch as u32, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_hc_post_batch_to(
        &self,
        sub_out: &Buffer,
        streams_in: &Buffer,
        streams_out: &Buffer,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut sub_ptr = sub_out.handle;
        let mut sptr = streams_in.handle;
        let mut post_ptr = self.scratch.hc_post_w.handle;
        let mut comb_ptr = self.scratch.hc_comb_w.handle;
        let mut nptr = streams_out.handle;
        let mut hc = self.cfg.hc_mult as u32;
        let mut h = self.cfg.hidden_size as u32;
        let mut args: [*mut c_void; 7] = [
            &mut sub_ptr as *mut _ as *mut c_void,
            &mut sptr as *mut _ as *mut c_void,
            &mut post_ptr as *mut _ as *mut c_void,
            &mut comb_ptr as *mut _ as *mut c_void,
            &mut nptr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        // SAFETY: `sub_out` holds `[batch, h]`, `streams_in`/`streams_out` hold `[batch, hc, h]`.
        unsafe { self.k.hc_post.launch((h.div_ceil(256), hc, batch as u32), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_hc_post_batch(&mut self, sub_out: &Buffer, batch: usize) -> Result<(), ModelError> {
        self.launch_hc_post_batch_to(sub_out, &self.scratch.streams, &self.scratch.next_streams, batch)?;
        std::mem::swap(&mut self.scratch.streams, &mut self.scratch.next_streams);
        Ok(())
    }

    fn launch_hc_post_batch_bf16_to(
        &self,
        sub_out_bf16: &Buffer,
        streams_in: &Buffer,
        streams_out: &Buffer,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut sub_ptr = sub_out_bf16.handle;
        let mut sptr = streams_in.handle;
        let mut post_ptr = self.scratch.hc_post_w.handle;
        let mut comb_ptr = self.scratch.hc_comb_w.handle;
        let mut nptr = streams_out.handle;
        let mut hc = self.cfg.hc_mult as u32;
        let mut h = self.cfg.hidden_size as u32;
        let mut args: [*mut c_void; 7] = [
            &mut sub_ptr as *mut _ as *mut c_void,
            &mut sptr as *mut _ as *mut c_void,
            &mut post_ptr as *mut _ as *mut c_void,
            &mut comb_ptr as *mut _ as *mut c_void,
            &mut nptr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        // SAFETY: `sub_out_bf16` holds `[batch, h]` u16 BF16s, `streams_in`/`streams_out` hold `[batch, hc, h]` f32s.
        unsafe { self.k.hc_post_bf16.launch((h.div_ceil(256), hc, batch as u32), (256, 1, 1), &mut args) }
            .map_err(cuda_err)
    }

    fn launch_hc_post_batch_bf16(&mut self, sub_out_bf16: &Buffer, batch: usize) -> Result<(), ModelError> {
        self.launch_hc_post_batch_bf16_to(sub_out_bf16, &self.scratch.streams, &self.scratch.next_streams, batch)?;
        std::mem::swap(&mut self.scratch.streams, &mut self.scratch.next_streams);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mxfp4_moe_grouped(
        &self,
        w1_codes_ptrs: &Buffer,
        w1_scales_ptrs: &Buffer,
        w2_codes_ptrs: &Buffer,
        w2_scales_ptrs: &Buffer,
        w3_codes_ptrs: &Buffer,
        w3_scales_ptrs: &Buffer,
        out_buf: &Buffer,
        batch: usize,
        top_k: usize,
        expert_offset: usize,
        local_experts: usize,
    ) -> Result<(), ModelError> {
        let h = self.cfg.hidden_size;
        let inter = self.routed_local_inter;
        let mut h_u = h as u32;
        let mut inter_u = inter as u32;
        let mut batch_u = batch as u32;
        let mut tk_u = top_k as u32;
        let mut off_u = expert_offset as u32;
        let mut loc_u = local_experts as u32;
        let mut limit = self.cfg.swiglu_limit;
        let max_groups = (batch * top_k).min(local_experts).max(1) as u32;
        let use_mxf4_tc = h.is_multiple_of(128) && inter.is_multiple_of(128);

        // 1. Group active local `(tok, slot)` hits by `local_e` on GPU (512-thread parallel counting sort).
        {
            let mut ids = self.scratch.chosen_ids.handle;
            let mut ge = self.scratch.moe_grp_expert.handle;
            let mut gs = self.scratch.moe_grp_start.handle;
            let mut gc = self.scratch.moe_grp_count.handle;
            let mut gsl = self.scratch.moe_grp_slots.handle;
            let mut gn = self.scratch.moe_grp_num.handle;
            let mut args: [*mut c_void; 10] = [
                &mut ids as *mut _ as *mut c_void,
                &mut batch_u as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
                &mut off_u as *mut _ as *mut c_void,
                &mut loc_u as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
            ];
            // SAFETY: `batch * top_k <= MAX_MOE_GROUP_SLOTS` and group scratch arrays each hold `MAX_MOE_GROUP_SLOTS` u32s.
            if local_experts <= 512 {
                unsafe { self.k.moe_group_tokens_par.launch((1, 1, 1), (512, 1, 1), &mut args) }.map_err(cuda_err)?;
            } else {
                unsafe { self.k.moe_group_tokens.launch((1, 1, 1), (1, 1, 1), &mut args) }.map_err(cuda_err)?;
            }
        }

        if use_mxf4_tc && batch > 16 {
            // Prefill SMEM-tiled MXFP4 x FP8 TC MoE with coalesced `uint4` FP8 pack and 32-lane `atomicAdd`:
            // - `batch > 256`: `64x64` tiles
            // - `17..=256`: `32x64` gate+up + `64x64` down
            let max_t32 = (local_experts + (batch * top_k) / 32).max(1) as u32;
            let max_t64 = (local_experts + (batch * top_k) / 64).max(1) as u32;
            {
                let mut ge = self.scratch.moe_grp_expert.handle;
                let mut gs = self.scratch.moe_grp_start.handle;
                let mut gc = self.scratch.moe_grp_count.handle;
                let mut gn = self.scratch.moe_grp_num.handle;
                let mut t32e = self.scratch.moe_t32_expert.handle;
                let mut t32s = self.scratch.moe_t32_start.handle;
                let mut t32c = self.scratch.moe_t32_count.handle;
                let mut t32n = self.scratch.moe_t32_num.handle;
                let mut t64e = self.scratch.moe_t64_expert.handle;
                let mut t64s = self.scratch.moe_t64_start.handle;
                let mut t64c = self.scratch.moe_t64_count.handle;
                let mut t64n = self.scratch.moe_t64_num.handle;
                let mut args: [*mut c_void; 12] = [
                    &mut ge as *mut _ as *mut c_void,
                    &mut gs as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut gn as *mut _ as *mut c_void,
                    &mut t32e as *mut _ as *mut c_void,
                    &mut t32s as *mut _ as *mut c_void,
                    &mut t32c as *mut _ as *mut c_void,
                    &mut t32n as *mut _ as *mut c_void,
                    &mut t64e as *mut _ as *mut c_void,
                    &mut t64s as *mut _ as *mut c_void,
                    &mut t64c as *mut _ as *mut c_void,
                    &mut t64n as *mut _ as *mut c_void,
                ];
                // SAFETY: `moe_t32_*` and `moe_t64_*` are sized for `max_gate_experts + (mb * top_k) / {32,64} + 1`.
                unsafe { self.k.moe_build_tiles_32_64.launch((1, 1, 1), (1, 1, 1), &mut args) }.map_err(cuda_err)?;
            }
            {
                let use_t64 = batch > 256;
                let mut p1c = w1_codes_ptrs.handle;
                let mut p1s = w1_scales_ptrs.handle;
                let mut p3c = w3_codes_ptrs.handle;
                let mut p3s = w3_scales_ptrs.handle;
                let mut xe = self.scratch.quant_e4m3.handle;
                let mut xs = self.scratch.quant_scales.handle;
                let mut wts = self.scratch.chosen_weights.handle;
                let mut te =
                    if use_t64 { self.scratch.moe_t64_expert.handle } else { self.scratch.moe_t32_expert.handle };
                let mut ts =
                    if use_t64 { self.scratch.moe_t64_start.handle } else { self.scratch.moe_t32_start.handle };
                let mut tc =
                    if use_t64 { self.scratch.moe_t64_count.handle } else { self.scratch.moe_t32_count.handle };
                let mut gsl = self.scratch.moe_grp_slots.handle;
                let mut tn = if use_t64 { self.scratch.moe_t64_num.handle } else { self.scratch.moe_t32_num.handle };
                let mut ae = self.scratch.moe_act_e4m3.handle;
                let mut asc = self.scratch.moe_act_scales.handle;
                let mut args: [*mut c_void; 18] = [
                    &mut p1c as *mut _ as *mut c_void,
                    &mut p1s as *mut _ as *mut c_void,
                    &mut p3c as *mut _ as *mut c_void,
                    &mut p3s as *mut _ as *mut c_void,
                    &mut xe as *mut _ as *mut c_void,
                    &mut xs as *mut _ as *mut c_void,
                    &mut wts as *mut _ as *mut c_void,
                    &mut te as *mut _ as *mut c_void,
                    &mut ts as *mut _ as *mut c_void,
                    &mut tc as *mut _ as *mut c_void,
                    &mut gsl as *mut _ as *mut c_void,
                    &mut tn as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void,
                    &mut asc as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                    &mut limit as *mut _ as *mut c_void,
                ];
                // SAFETY: `hidden % 128 == 0`, `inter % 128 == 0`, `moe_act_{e4m3,scales}` cover `[batch, top_k, inter]`.
                if use_t64 {
                    unsafe {
                        self.k.mxfp4_fp8_tc_gate_up_silu_smem_64x64_pack.launch(
                            (inter_u / 64, max_t64, 1),
                            (256, 1, 1),
                            &mut args,
                        )
                    }
                    .map_err(cuda_err)?;
                } else {
                    unsafe {
                        self.k.mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack.launch(
                            (inter_u / 64, max_t32, 1),
                            (128, 1, 1),
                            &mut args,
                        )
                    }
                    .map_err(cuda_err)?;
                }
            }
            {
                let mut out = out_buf.handle;
                let mut tot = (batch * h) as u32;
                let mut zargs: [*mut c_void; 2] =
                    [&mut out as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void];
                // SAFETY: `out_buf` holds `batch * h` f32s.
                unsafe { self.k.zero_f32.launch((tot.div_ceil(1024), 1, 1), (256, 1, 1), &mut zargs) }
                    .map_err(cuda_err)?;
            }
            {
                let mut p2c = w2_codes_ptrs.handle;
                let mut p2s = w2_scales_ptrs.handle;
                let mut ae = self.scratch.moe_act_e4m3.handle;
                let mut asc = self.scratch.moe_act_scales.handle;
                let mut te = self.scratch.moe_t64_expert.handle;
                let mut ts = self.scratch.moe_t64_start.handle;
                let mut tc = self.scratch.moe_t64_count.handle;
                let mut gsl = self.scratch.moe_grp_slots.handle;
                let mut tn = self.scratch.moe_t64_num.handle;
                let mut out = out_buf.handle;
                let mut args: [*mut c_void; 13] = [
                    &mut p2c as *mut _ as *mut c_void,
                    &mut p2s as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void,
                    &mut asc as *mut _ as *mut c_void,
                    &mut te as *mut _ as *mut c_void,
                    &mut ts as *mut _ as *mut c_void,
                    &mut tc as *mut _ as *mut c_void,
                    &mut gsl as *mut _ as *mut c_void,
                    &mut tn as *mut _ as *mut c_void,
                    &mut out as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `moe_out` holds zeroed `[batch, h]` f32s; `moe_act_{e4m3,scales}` hold `[batch, top_k, inter]`.
                return unsafe {
                    self.k.mxfp4_fp8_tc_down_smem_64x64_atomic.launch((h_u / 64, max_t64, 1), (128, 1, 1), &mut args)
                }
                .map_err(cuda_err);
            }
        } else if use_mxf4_tc && batch <= 16 && h.is_multiple_of(256) && inter.is_multiple_of(256) {
            // Wave 8 coalesced K=256 (128B full-cacheline) `B<=8` / `B<=16` fused gate+up+SwiGLU+FP8-pack + down-projection.
            let gu_kernel = if batch <= 8 {
                &self.k.mxfp4_fp8_tc_gate_up_silu_pack_b8
            } else {
                &self.k.mxfp4_fp8_tc_gate_up_silu_pack_b16
            };
            let dn_kernel = if batch <= 8 { &self.k.mxfp4_fp8_tc_down_b8 } else { &self.k.mxfp4_fp8_tc_down_b16 };
            {
                let mut p1c = w1_codes_ptrs.handle;
                let mut p1s = w1_scales_ptrs.handle;
                let mut p3c = w3_codes_ptrs.handle;
                let mut p3s = w3_scales_ptrs.handle;
                let mut xe = self.scratch.quant_e4m3.handle;
                let mut xs = self.scratch.quant_scales.handle;
                let mut wts = self.scratch.chosen_weights.handle;
                let mut ge = self.scratch.moe_grp_expert.handle;
                let mut gs = self.scratch.moe_grp_start.handle;
                let mut gc = self.scratch.moe_grp_count.handle;
                let mut gsl = self.scratch.moe_grp_slots.handle;
                let mut gn = self.scratch.moe_grp_num.handle;
                let mut ae = self.scratch.moe_act_e4m3.handle;
                let mut asc = self.scratch.moe_act_scales.handle;
                let mut args: [*mut c_void; 18] = [
                    &mut p1c as *mut _ as *mut c_void,
                    &mut p1s as *mut _ as *mut c_void,
                    &mut p3c as *mut _ as *mut c_void,
                    &mut p3s as *mut _ as *mut c_void,
                    &mut xe as *mut _ as *mut c_void,
                    &mut xs as *mut _ as *mut c_void,
                    &mut wts as *mut _ as *mut c_void,
                    &mut ge as *mut _ as *mut c_void,
                    &mut gs as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut gsl as *mut _ as *mut c_void,
                    &mut gn as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void,
                    &mut asc as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                    &mut limit as *mut _ as *mut c_void,
                ];
                // SAFETY: `batch <= 16`, `hidden % 256 == 0`, `inter % 256 == 0`, `moe_act_{e4m3,scales}` cover `[batch, top_k, inter]`.
                unsafe { gu_kernel.launch((inter_u / 64, max_groups, 1), (128, 1, 1), &mut args) }.map_err(cuda_err)?;
            }
            {
                let mut p2c = w2_codes_ptrs.handle;
                let mut p2s = w2_scales_ptrs.handle;
                let mut ae = self.scratch.moe_act_e4m3.handle;
                let mut asc = self.scratch.moe_act_scales.handle;
                let mut ge = self.scratch.moe_grp_expert.handle;
                let mut gs = self.scratch.moe_grp_start.handle;
                let mut gc = self.scratch.moe_grp_count.handle;
                let mut gsl = self.scratch.moe_grp_slots.handle;
                let mut gn = self.scratch.moe_grp_num.handle;
                let mut part = self.scratch.moe_partials.handle;
                let mut args: [*mut c_void; 13] = [
                    &mut p2c as *mut _ as *mut c_void,
                    &mut p2s as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void,
                    &mut asc as *mut _ as *mut c_void,
                    &mut ge as *mut _ as *mut c_void,
                    &mut gs as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut gsl as *mut _ as *mut c_void,
                    &mut gn as *mut _ as *mut c_void,
                    &mut part as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `batch <= 16`, `hidden % 64 == 0`, `inter % 256 == 0`, `moe_partials` holds `[batch, top_k, h]`.
                unsafe { dn_kernel.launch((h_u / 64, max_groups, 1), (128, 1, 1), &mut args) }.map_err(cuda_err)?;
            }
        } else if use_mxf4_tc {
            // 2. Hardware `sm_121a` block-scaled MXFP4 x FP8 TC gate+up+SwiGLU (streams each active expert ONCE).
            {
                let mut p1c = w1_codes_ptrs.handle;
                let mut p1s = w1_scales_ptrs.handle;
                let mut p3c = w3_codes_ptrs.handle;
                let mut p3s = w3_scales_ptrs.handle;
                let mut xe = self.scratch.quant_e4m3.handle;
                let mut xs = self.scratch.quant_scales.handle;
                let mut wts = self.scratch.chosen_weights.handle;
                let mut ge = self.scratch.moe_grp_expert.handle;
                let mut gs = self.scratch.moe_grp_start.handle;
                let mut gc = self.scratch.moe_grp_count.handle;
                let mut gsl = self.scratch.moe_grp_slots.handle;
                let mut gn = self.scratch.moe_grp_num.handle;
                let mut act = self.scratch.moe_act.handle;
                let mut args: [*mut c_void; 17] = [
                    &mut p1c as *mut _ as *mut c_void,
                    &mut p1s as *mut _ as *mut c_void,
                    &mut p3c as *mut _ as *mut c_void,
                    &mut p3s as *mut _ as *mut c_void,
                    &mut xe as *mut _ as *mut c_void,
                    &mut xs as *mut _ as *mut c_void,
                    &mut wts as *mut _ as *mut c_void,
                    &mut ge as *mut _ as *mut c_void,
                    &mut gs as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut gsl as *mut _ as *mut c_void,
                    &mut gn as *mut _ as *mut c_void,
                    &mut act as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                    &mut limit as *mut _ as *mut c_void,
                ];
                // SAFETY: `quant_e4m3`/`quant_scales` hold packed FP8 `[batch, h]`, `moe_act` holds `[batch, top_k, inter]`.
                unsafe {
                    self.k.mxfp4_fp8_tc_gate_up_silu_grouped.launch(
                        (inter_u.div_ceil(64), max_groups, 1),
                        (128, 1, 1),
                        &mut args,
                    )
                }
                .map_err(cuda_err)?;
            }

            // 3. Pack active local `moe_act` slots into FP8 E4M3 + UE8M0 byte scales.
            {
                let mut act = self.scratch.moe_act.handle;
                let mut ids = self.scratch.chosen_ids.handle;
                let mut ae = self.scratch.moe_act_e4m3.handle;
                let mut asc = self.scratch.moe_act_scales.handle;
                let mut args: [*mut c_void; 8] = [
                    &mut act as *mut _ as *mut c_void,
                    &mut ids as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void,
                    &mut asc as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                    &mut off_u as *mut _ as *mut c_void,
                    &mut loc_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `moe_act_e4m3`/`moe_act_scales` cover `[batch, top_k, inter]` and `[batch, top_k, inter/32]`.
                unsafe {
                    self.k.act_quant_fp8_pack_routed.launch((inter_u / 32, tk_u, batch_u), (32, 1, 1), &mut args)
                }
                .map_err(cuda_err)?;
            }

            // 4. Hardware `sm_121a` block-scaled MXFP4 x FP8 TC down-projection.
            {
                let mut p2c = w2_codes_ptrs.handle;
                let mut p2s = w2_scales_ptrs.handle;
                let mut ae = self.scratch.moe_act_e4m3.handle;
                let mut asc = self.scratch.moe_act_scales.handle;
                let mut ge = self.scratch.moe_grp_expert.handle;
                let mut gs = self.scratch.moe_grp_start.handle;
                let mut gc = self.scratch.moe_grp_count.handle;
                let mut gsl = self.scratch.moe_grp_slots.handle;
                let mut gn = self.scratch.moe_grp_num.handle;
                let mut part = self.scratch.moe_partials.handle;
                let mut args: [*mut c_void; 13] = [
                    &mut p2c as *mut _ as *mut c_void,
                    &mut p2s as *mut _ as *mut c_void,
                    &mut ae as *mut _ as *mut c_void,
                    &mut asc as *mut _ as *mut c_void,
                    &mut ge as *mut _ as *mut c_void,
                    &mut gs as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut gsl as *mut _ as *mut c_void,
                    &mut gn as *mut _ as *mut c_void,
                    &mut part as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `moe_partials` holds `[batch, top_k, h]`, `moe_act_{e4m3,scales}` hold `[batch, top_k, inter]`.
                unsafe {
                    self.k.mxfp4_fp8_tc_down_grouped.launch((h_u.div_ceil(64), max_groups, 1), (128, 1, 1), &mut args)
                }
                .map_err(cuda_err)?;
            }
        } else {
            // 2. Scalar fallback grouped MXFP4 gate+up+SwiGLU for small test shapes (`h`/`inter` not divisible by 128).
            {
                let mut p1c = w1_codes_ptrs.handle;
                let mut p1s = w1_scales_ptrs.handle;
                let mut p3c = w3_codes_ptrs.handle;
                let mut p3s = w3_scales_ptrs.handle;
                let mut xptr = self.scratch.quant_tmp.handle;
                let mut wts = self.scratch.chosen_weights.handle;
                let mut ge = self.scratch.moe_grp_expert.handle;
                let mut gs = self.scratch.moe_grp_start.handle;
                let mut gc = self.scratch.moe_grp_count.handle;
                let mut gsl = self.scratch.moe_grp_slots.handle;
                let mut gn = self.scratch.moe_grp_num.handle;
                let mut act = self.scratch.moe_act.handle;
                let mut args: [*mut c_void; 16] = [
                    &mut p1c as *mut _ as *mut c_void,
                    &mut p1s as *mut _ as *mut c_void,
                    &mut p3c as *mut _ as *mut c_void,
                    &mut p3s as *mut _ as *mut c_void,
                    &mut xptr as *mut _ as *mut c_void,
                    &mut wts as *mut _ as *mut c_void,
                    &mut ge as *mut _ as *mut c_void,
                    &mut gs as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut gsl as *mut _ as *mut c_void,
                    &mut gn as *mut _ as *mut c_void,
                    &mut act as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                    &mut limit as *mut _ as *mut c_void,
                ];
                // SAFETY: `moe_act` holds `[batch, top_k, inter]`, `quant_tmp` holds `[batch, h]`.
                unsafe {
                    self.k.mxfp4_gate_up_silu_grouped.launch(
                        (inter_u.div_ceil(4), max_groups, 1),
                        (32, 4, 1),
                        &mut args,
                    )
                }
                .map_err(cuda_err)?;
            }

            // 3. Quantize active local `moe_act` slots in-place (FP8 UE8M0).
            {
                let mut act = self.scratch.moe_act.handle;
                let mut ids = self.scratch.chosen_ids.handle;
                let mut args: [*mut c_void; 5] = [
                    &mut act as *mut _ as *mut c_void,
                    &mut ids as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut off_u as *mut _ as *mut c_void,
                    &mut loc_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `moe_act` holds `[batch, top_k, inter]` f32s (`inter` divisible by 32).
                unsafe {
                    self.k.act_quant_fp8_ue8m0_routed.launch((inter_u / 32, tk_u, batch_u), (32, 1, 1), &mut args)
                }
                .map_err(cuda_err)?;
            }

            // 4. Scalar fallback grouped MXFP4 down-projection.
            {
                let mut p2c = w2_codes_ptrs.handle;
                let mut p2s = w2_scales_ptrs.handle;
                let mut act = self.scratch.moe_act.handle;
                let mut ge = self.scratch.moe_grp_expert.handle;
                let mut gs = self.scratch.moe_grp_start.handle;
                let mut gc = self.scratch.moe_grp_count.handle;
                let mut gsl = self.scratch.moe_grp_slots.handle;
                let mut gn = self.scratch.moe_grp_num.handle;
                let mut part = self.scratch.moe_partials.handle;
                let mut args: [*mut c_void; 12] = [
                    &mut p2c as *mut _ as *mut c_void,
                    &mut p2s as *mut _ as *mut c_void,
                    &mut act as *mut _ as *mut c_void,
                    &mut ge as *mut _ as *mut c_void,
                    &mut gs as *mut _ as *mut c_void,
                    &mut gc as *mut _ as *mut c_void,
                    &mut gsl as *mut _ as *mut c_void,
                    &mut gn as *mut _ as *mut c_void,
                    &mut part as *mut _ as *mut c_void,
                    &mut h_u as *mut _ as *mut c_void,
                    &mut inter_u as *mut _ as *mut c_void,
                    &mut tk_u as *mut _ as *mut c_void,
                ];
                // SAFETY: `moe_partials` holds `[batch, top_k, h]`, `moe_act` holds `[batch, top_k, inter]`.
                if inter <= 1024 {
                    unsafe {
                        self.k.mxfp4_down_grouped_8lane.launch((h_u.div_ceil(16), max_groups, 1), (32, 4, 1), &mut args)
                    }
                    .map_err(cuda_err)?;
                } else {
                    unsafe {
                        self.k.mxfp4_down_grouped.launch((h_u.div_ceil(4), max_groups, 1), (32, 4, 1), &mut args)
                    }
                    .map_err(cuda_err)?;
                }
            }
        }
        {
            let mut part = self.scratch.moe_partials.handle;
            let mut ids = self.scratch.chosen_ids.handle;
            let mut out = out_buf.handle;
            let mut args: [*mut c_void; 7] = [
                &mut part as *mut _ as *mut c_void,
                &mut ids as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut h_u as *mut _ as *mut c_void,
                &mut tk_u as *mut _ as *mut c_void,
                &mut off_u as *mut _ as *mut c_void,
                &mut loc_u as *mut _ as *mut c_void,
            ];
            // SAFETY: `moe_partials` holds `[batch, top_k, h]`, `out_buf` holds `[batch, h]`.
            unsafe { self.k.moe_sum_partials.launch((h_u.div_ceil(256), batch_u, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)
        }
    }

    fn launch_mean_streams(
        &self,
        dst: &Buffer,
        batch: usize,
        stride_out: usize,
        slot_offset: usize,
    ) -> Result<(), ModelError> {
        let mut sptr = self.scratch.streams.handle;
        let mut dptr = dst.handle;
        let mut hcu = self.cfg.hc_mult as u32;
        let mut hu = self.cfg.hidden_size as u32;
        let mut str_u = stride_out as u32;
        let mut off_u = slot_offset as u32;
        let mut args: [*mut c_void; 6] = [
            &mut sptr as *mut _ as *mut c_void,
            &mut dptr as *mut _ as *mut c_void,
            &mut hcu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut str_u as *mut _ as *mut c_void,
            &mut off_u as *mut _ as *mut c_void,
        ];
        // SAFETY: `streams` holds `[batch, hc, h]`; `dst` holds `[batch, stride_out]` with `slot_offset + h <= stride_out`.
        unsafe { self.k.mean_streams.launch((hu.div_ceil(256), batch as u32, 1), (256, 1, 1), &mut args) }
            .map_err(cuda_err)
    }

    fn seed_mtp_kv_batch(&self, base_pos: usize, count: usize) -> Result<(), ModelError> {
        let Some(ds) = &self.dspark else { return Ok(()) };
        if count == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let d = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let in_dim = self.cfg.dspark_target_layer_ids.len() * h;

        let win = self.cfg.sliding_window;
        let skip = count.saturating_sub(win);
        let keep = count - skip;
        let main_hidden_view =
            Buffer { bytes: keep * in_dim * 4, handle: ds.main_hidden.handle + (skip * in_dim * 4) as u64 };

        self.launch_linear_batch(&ds.main_proj, &main_hidden_view, &ds.main_x_raw, h, in_dim, keep, false)?;
        self.launch_rmsnorm_batch(&ds.main_x_raw, &ds.main_norm, &ds.main_x, h, eps, keep)?;

        for (m, layer) in ds.layers.iter().enumerate() {
            self.launch_linear_batch(&layer.wkv, &ds.main_x, &self.scratch.wkv_raw, d, h, keep, false)?;
            self.launch_rmsnorm_batch(&self.scratch.wkv_raw, &layer.kv_norm, &self.scratch.wkv, d, eps, keep)?;
            self.launch_rope_batch(&self.scratch.wkv, &self.freqs_base, 1, d, rd, base_pos + skip, keep, false)?;
            {
                let mut ptr = self.scratch.wkv.handle;
                let mut tot = (keep * d) as u32;
                let mut args: [*mut c_void; 2] = [&mut ptr as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void];
                // SAFETY: `wkv` holds `keep * d` f32s (`d` divisible by 32).
                unsafe { self.k.act_quant_fp8_ue8m0.launch((tot / 32, 1, 1), (32, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            self.launch_kv_scatter_batch(&ds.mtp_window_kv[m], &self.scratch.wkv, None, base_pos + skip, keep)?;
        }
        Ok(())
    }

    /// Batched prefill for `tokens` (splits into chunks of up to `MAX_PREFILL_BATCH = 2048`).
    /// Streams dense/shared/gate/wo_a weights ONCE per chunk and batches AllReduces across the chunk.
    /// Skips `lm_head` for all non-final tokens (and completely when `compute_logits` is false).
    pub fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        self.prefill_tokens_with_lookahead(tokens, &[], compute_logits)
    }

    /// Batched prefill for `tokens`, overlapping NVMe Engram reads for the next chunk (`lookahead`
    /// or the next slice within `tokens`) behind the current chunk's GPU forward pass.
    pub fn prefill_tokens_with_lookahead(
        &mut self,
        tokens: &[u32],
        lookahead: &[u32],
        compute_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = None;
        }
        if tokens.len() == 1 && compute_logits && lookahead.is_empty() {
            return self.step(tokens[0]);
        }
        let mut last = Vec::new();
        let mut offset = 0usize;
        while offset < tokens.len() {
            let end = (offset + self.max_prefill_batch).min(tokens.len());
            let mode = if compute_logits && end == tokens.len() { LogitsMode::Last } else { LogitsMode::None };
            let next_chunk = if end < tokens.len() {
                let next_end = (end + self.max_prefill_batch).min(tokens.len());
                &tokens[end..next_end]
            } else if !lookahead.is_empty() {
                &lookahead[..lookahead.len().min(self.max_prefill_batch)]
            } else {
                &[]
            };
            let mut out = self.prefill_batch_inner(&tokens[offset..end], None, mode, true, false, next_chunk)?;
            if let Some(v) = out.pop() {
                last = v;
            }
            offset = end;
        }
        Ok(last)
    }

    /// Batched prefill for a contiguous image span (`image_mask = true`, `engram_mask = false`,
    /// routing via `gate.bias_vl`).
    pub fn prefill_image_embeddings(&mut self, embeds: &[f32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        self.pending_engram_prefetch = None;
        let h = self.cfg.hidden_size;
        if embeds.is_empty() {
            return Ok(Vec::new());
        }
        if !embeds.len().is_multiple_of(h) {
            return Err(ModelError::Format(format!(
                "image embeddings len {} not divisible by hidden_size {h}",
                embeds.len()
            )));
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = None;
        }
        let n_tokens = embeds.len() / h;
        let mut last = Vec::new();
        let mut offset = 0usize;
        while offset < n_tokens {
            let end = (offset + self.max_prefill_batch).min(n_tokens);
            let mode = if compute_logits && end == n_tokens { LogitsMode::Last } else { LogitsMode::None };
            let slice = &embeds[offset * h..end * h];
            let mut out = self.prefill_batch_inner(&[], Some(slice), mode, true, false, &[])?;
            if let Some(v) = out.pop() {
                last = v;
            }
            offset = end;
        }
        Ok(last)
    }

    fn prefill_batch_inner(
        &mut self,
        tokens: &[u32],
        image_embeds: Option<&[f32]>,
        logits_mode: LogitsMode,
        seed_mtp: bool,
        record_rollback: bool,
        next_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>, ModelError> {
        let h = self.cfg.hidden_size;
        let is_image = image_embeds.is_some();
        let batch = if let Some(em) = image_embeds { em.len() / h } else { tokens.len() };
        debug_assert!((1..=self.max_prefill_batch).contains(&batch));
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(ModelError::Format(format!("token id {tok} >= vocab_size {}", self.cfg.vocab_size)));
            }
        }
        if self.pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} + {} exceeds max_seq {}",
                self.pos, batch, self.max_seq
            )));
        }

        let pos0 = self.pos;
        let d = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let hc = self.cfg.hc_mult;
        let top_k = self.cfg.num_experts_per_tok;
        let eps = self.cfg.rms_norm_eps;
        let win = self.cfg.sliding_window;
        let world_size = self.comm.world_size();

        let prefetched = self.pending_engram_prefetch.take();
        let engram_rx = if let Some(layout) = &self.engram_layout {
            if is_image {
                for _ in 0..batch {
                    self.history.push(dluth_kernels::deepseek_engram::DEAD_TOKEN);
                }
                None
            } else {
                let mut matched_rx = None;
                if let Some(p) = prefetched {
                    if p.start_pos == pos0 && p.tokens.as_slice() == tokens {
                        matched_rx = Some(p.rx);
                    }
                }
                if matched_rx.is_some() {
                    for &tok in tokens {
                        self.history.push(self.token_map[tok as usize]);
                    }
                    matched_rx
                } else {
                    let mut per_tok = Vec::with_capacity(batch);
                    for (t, &tok) in tokens.iter().enumerate() {
                        self.history.push(self.token_map[tok as usize]);
                        per_tok.push(layout.hash_at(&self.history, pos0 + t, self.pad_compressed_id));
                    }
                    spawn_engram_prefetch(&self.layers, self.cfg.engram_head_dim, &per_tok)
                }
            }
        } else {
            None
        };
        let last_engram_layer = self.cfg.engram_layer_ids.iter().copied().max();
        let mut next_engram_prefetch: Option<PendingEngramPrefetch> = None;

        if let Some(em) = image_embeds {
            self.dev.upload(&self.scratch.collapsed, f32_as_bytes(em)).map_err(cuda_err)?;
            let mut emptr = self.scratch.collapsed.handle;
            let mut idptr = self.identity_pre.handle;
            let mut sptr = self.scratch.streams.handle;
            let mut preptr = self.scratch.hc_pre_a.handle;
            let mut hcu = hc as u32;
            let mut hu = h as u32;
            let mut args: [*mut c_void; 6] = [
                &mut emptr as *mut _ as *mut c_void,
                &mut idptr as *mut _ as *mut c_void,
                &mut sptr as *mut _ as *mut c_void,
                &mut preptr as *mut _ as *mut c_void,
                &mut hcu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
            ];
            // SAFETY: `collapsed` holds `[batch, h]` f32; `streams` holds `[batch, hc, h]`; `hc_pre_a` holds `[batch, hc]`.
            unsafe {
                self.k.embed_f32_replicate_batch.launch((hu.div_ceil(256), batch as u32, 1), (256, 1, 1), &mut args)
            }
            .map_err(cuda_err)?;
        } else {
            self.dev.upload(&self.scratch.tokens_u32, u32_as_bytes(tokens)).map_err(cuda_err)?;
            let mut eptr = self.embed.handle;
            let mut tptr = self.scratch.tokens_u32.handle;
            let mut idptr = self.identity_pre.handle;
            let mut sptr = self.scratch.streams.handle;
            let mut preptr = self.scratch.hc_pre_a.handle;
            let mut hcu = hc as u32;
            let mut hu = h as u32;
            let mut args: [*mut c_void; 7] = [
                &mut eptr as *mut _ as *mut c_void,
                &mut tptr as *mut _ as *mut c_void,
                &mut idptr as *mut _ as *mut c_void,
                &mut sptr as *mut _ as *mut c_void,
                &mut preptr as *mut _ as *mut c_void,
                &mut hcu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
            ];
            // SAFETY: `tokens_u32` holds `batch` valid ids; `streams` holds `[batch, hc, h]`; `hc_pre_a` holds `[batch, hc]`.
            unsafe { self.k.embed_replicate_batch.launch((hu.div_ceil(256), batch as u32, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }

        // Fill causal sliding-window indices once on GPU for all `batch` tokens in ONE launch.
        {
            let mut idx_ptr = self.scratch.all_idxs.handle;
            let mut strideu = self.all_idxs_stride as u32;
            let mut winu = win as u32;
            let mut p0 = pos0 as u32;
            let mut args: [*mut c_void; 4] = [
                &mut idx_ptr as *mut _ as *mut c_void,
                &mut strideu as *mut _ as *mut c_void,
                &mut winu as *mut _ as *mut c_void,
                &mut p0 as *mut _ as *mut c_void,
            ];
            // SAFETY: `all_idxs` holds `batch * all_idxs_stride` i32s with `all_idxs_stride >= win`.
            unsafe {
                self.k.fill_window_idxs_batch.launch((winu.div_ceil(256), batch as u32, 1), (256, 1, 1), &mut args)
            }
            .map_err(cuda_err)?;
        }

        let mut shared_kv_owner: Option<usize> = None;
        let mut shared_max_topk_len: usize = 0;
        let mut has_candidates = false;
        let mut reduce_host = std::mem::take(&mut self.reduce_host);
        reduce_host.resize(batch * h, 0.0);
        let use_mapped_f32 = world_size > 1 && batch <= MAX_MAPPED_F32_BATCH;
        let use_bf16_ar = world_size > 1 && batch >= 32;
        let attn_out_buf = if use_mapped_f32 {
            self.reduce_mapped_f32.as_ref().expect("world_size > 1").device_buffer()
        } else {
            self.scratch.attn_out
        };
        let moe_out_buf = if use_mapped_f32 {
            self.reduce_mapped_f32.as_ref().expect("world_size > 1").device_buffer()
        } else {
            self.scratch.moe_out
        };
        let red_bf16_buf = self.reduce_mapped_bf16.as_ref().map(MappedBuffer::device_buffer);
        let scoring_code: u32 = match self.cfg.scoring_func {
            ScoringFunc::SqrtSoftplus => 0,
            ScoringFunc::Sigmoid => 1,
            ScoringFunc::Softmax => 2,
        };

        let prof_prefill = self.profile.prefill_enabled && !record_rollback && batch >= 64;
        let prof = (self.profile.enabled && record_rollback) || prof_prefill;
        if prof_prefill {
            self.profile.reset_prefill_phases();
        }
        let use_graphs =
            self.graphs_enabled && !prof && !is_image && !self.dev.timing() && batch <= MAX_MAPPED_F32_BATCH;
        if use_graphs {
            let p0 = pos0 as u32;
            self.dev.upload(&self.scratch.pos_u32, &p0.to_le_bytes()).map_err(cuda_err)?;
        }
        let mut batch_graphs = if use_graphs {
            let mut g = self
                .verify_graphs
                .remove(&batch)
                .unwrap_or_else(|| LayerBatchGraphs::new(self.cfg.num_hidden_layers, self.scratch.streams.handle));
            if g.streams_handle != self.scratch.streams.handle {
                g.destroy(self.dev);
                g = LayerBatchGraphs::new(self.cfg.num_hidden_layers, self.scratch.streams.handle);
            }
            Some(g)
        } else {
            None
        };
        let mut t_mark = if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            Instant::now()
        } else {
            Instant::now()
        };
        let dev = self.dev;
        let mut dummy_slot: Option<CudaGraphExec> = None;
        let loop_res: Result<(), ModelError> = (|| {
            for l in 0..self.cfg.num_hidden_layers {
                // 1. Optional disk-backed Engram injection (prefetched in parallel on a background thread before layer 0).
                if let Some(eg) = &self.layers[l].engram {
                    if let Some(rx) = &engram_rx {
                        let (got_l, in_dim, gathered) =
                            rx.recv().map_err(|_| ModelError::Device("engram prefetch thread aborted".into()))??;
                        debug_assert_eq!(got_l, l);
                        // Once the final Engram layer of this chunk has finished NVMe I/O, start
                        // prefetching the upcoming chunk's Engram rows behind the remaining GPU layers.
                        if last_engram_layer == Some(l)
                            && !is_image
                            && !next_tokens.is_empty()
                            && pos0 + batch + next_tokens.len() <= self.max_seq
                            && next_tokens.iter().all(|&tok| (tok as usize) < self.cfg.vocab_size)
                        {
                            if let Some(layout) = &self.engram_layout {
                                let keep = self.history.len().min(layout.max_ngram_size - 1);
                                let mut next_hist = Vec::with_capacity(keep + next_tokens.len());
                                next_hist.extend_from_slice(&self.history[self.history.len() - keep..]);
                                for &tok in next_tokens {
                                    next_hist.push(self.token_map[tok as usize]);
                                }
                                let mut next_hashes = Vec::with_capacity(next_tokens.len());
                                for t in 0..next_tokens.len() {
                                    next_hashes.push(layout.hash_at(&next_hist, keep + t, self.pad_compressed_id));
                                }
                                if let Some(next_rx) =
                                    spawn_engram_prefetch(&self.layers, self.cfg.engram_head_dim, &next_hashes)
                                {
                                    next_engram_prefetch = Some(PendingEngramPrefetch {
                                        start_pos: pos0 + batch,
                                        tokens: next_tokens.to_vec(),
                                        rx: next_rx,
                                    });
                                }
                            }
                        }
                        self.dev.upload(&self.scratch.engram_in_bf16, u16_as_bytes(&gathered)).map_err(cuda_err)?;
                        {
                            let mut in_p = self.scratch.engram_in_bf16.handle;
                            let mut out_p = self.scratch.engram_in.handle;
                            let mut tot = gathered.len() as u32;
                            let mut cargs: [*mut c_void; 3] = [
                                &mut in_p as *mut _ as *mut c_void,
                                &mut out_p as *mut _ as *mut c_void,
                                &mut tot as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `engram_in_bf16` and `engram_in` both hold `batch * in_dim >= tot` elements.
                            unsafe {
                                self.k.bf16_to_f32_vec.launch((tot.div_ceil(1024), 1, 1), (256, 1, 1), &mut cargs)
                            }
                            .map_err(cuda_err)?;
                        }
                        self.launch_linear_batch(
                            &eg.wkv,
                            &self.scratch.engram_in,
                            &self.scratch.engram_kv,
                            (hc + 1) * h,
                            in_dim,
                            batch,
                            false,
                        )?;
                        let mut sptr = self.scratch.streams.handle;
                        let mut kvptr = self.scratch.engram_kv.handle;
                        let mut qwptr = eg.q_weight.handle;
                        let mut kwptr = eg.k_weight.handle;
                        let mut hcu = hc as u32;
                        let mut hu = h as u32;
                        let mut e = eps;
                        let mut args: [*mut c_void; 7] = [
                            &mut sptr as *mut _ as *mut c_void,
                            &mut kvptr as *mut _ as *mut c_void,
                            &mut qwptr as *mut _ as *mut c_void,
                            &mut kwptr as *mut _ as *mut c_void,
                            &mut hcu as *mut _ as *mut c_void,
                            &mut hu as *mut _ as *mut c_void,
                            &mut e as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `streams` holds `[batch, hc, h]`, `engram_kv` holds `[batch, hc + 1, h]`.
                        unsafe { self.k.engram_inject.launch((hcu, batch as u32, 1), (256, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                }

                // Capture target-layer attention input (`h.mean(dim=2)`) for DSpark MTP.
                if prof {
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.profile.verify_engram_us += t_mark.elapsed().as_micros() as u64;
                    t_mark = Instant::now();
                }
                let ratio = self.cfg.compress_ratios[l];
                let freqs = if ratio > 0 { &self.freqs_compress } else { &self.freqs_base };
                let attn_pre_slot = batch_graphs.as_mut().map_or(&mut dummy_slot, |g| &mut g.attn_pre[l]);
                run_or_capture_graph(dev, attn_pre_slot, use_graphs, || {
                    if let Some(ds) = &self.dspark {
                        if let Some(slot) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l) {
                            self.launch_mean_streams(
                                &ds.main_hidden,
                                batch,
                                self.cfg.dspark_target_layer_ids.len() * h,
                                slot * h,
                            )?;
                        }
                    }

                    // 2. Attention sub-block (batched mHC + norm + Q/KV projections).
                    self.launch_hc_mixes_batch(
                        &self.layers[l].hc_attn_fn,
                        &self.layers[l].hc_attn_base,
                        self.layers[l].hc_attn_scale,
                        &self.scratch.hc_pre_b,
                        batch,
                    )?;
                    self.launch_hc_pre_batch(&self.scratch.hc_pre_a, batch)?;
                    self.launch_rmsnorm_batch(
                        &self.scratch.collapsed,
                        &self.layers[l].attn_norm,
                        &self.scratch.normed,
                        h,
                        eps,
                        batch,
                    )?;

                    // Quantize `normed` once for both `wq_a` and `wkv` when FP8.
                    if matches!(self.layers[l].wq_a, DevLinear::Fp8 { .. })
                        || matches!(self.layers[l].wkv, DevLinear::Fp8 { .. })
                    {
                        self.launch_quantize_fp8_pack(&self.scratch.normed, h, batch, false)?;
                    }
                    self.launch_linear_batch_prequantized(
                        &self.layers[l].wq_a,
                        &self.scratch.normed,
                        &self.scratch.qr_raw,
                        self.cfg.q_lora_rank,
                        h,
                        batch,
                        false,
                    )?;
                    self.launch_linear_batch_prequantized(
                        &self.layers[l].wkv,
                        &self.scratch.normed,
                        &self.scratch.wkv_raw,
                        d,
                        h,
                        batch,
                        false,
                    )?;
                    self.launch_rmsnorm_batch(
                        &self.scratch.qr_raw,
                        &self.layers[l].q_norm,
                        &self.scratch.qr,
                        self.cfg.q_lora_rank,
                        eps,
                        batch,
                    )?;
                    // Quantize `qr` once for both `wq_b` and `indexer.wq_b` when FP8!
                    let qr_fp8 = self.layers[l].wq_b.as_ref().is_some_and(|w| matches!(w, DevLinear::Fp8 { .. }))
                        || self.layers[l].indexer.as_ref().is_some_and(|idx| matches!(idx.wq_b, DevLinear::Fp8 { .. }));
                    if qr_fp8 {
                        self.launch_quantize_fp8_pack(&self.scratch.qr, self.cfg.q_lora_rank, batch, false)?;
                    }
                    if let Some(wq_b) = &self.layers[l].wq_b {
                        self.launch_linear_batch_prequantized(
                            wq_b,
                            &self.scratch.qr,
                            &self.scratch.q,
                            self.local_heads * d,
                            self.cfg.q_lora_rank,
                            batch,
                            false,
                        )?;
                        if use_graphs {
                            self.launch_rope_batch_pos_ptr(
                                &self.scratch.q,
                                freqs,
                                self.local_heads,
                                d,
                                rd,
                                batch,
                                false,
                            )?;
                        } else {
                            self.launch_rope_batch(
                                &self.scratch.q,
                                freqs,
                                self.local_heads,
                                d,
                                rd,
                                pos0,
                                batch,
                                false,
                            )?;
                        }
                    }

                    self.launch_rmsnorm_batch(
                        &self.scratch.wkv_raw,
                        &self.layers[l].kv_norm,
                        &self.scratch.wkv,
                        d,
                        eps,
                        batch,
                    )?;
                    if use_graphs {
                        self.launch_rope_batch_pos_ptr(&self.scratch.wkv, freqs, 1, d, rd, batch, false)?;
                    } else {
                        self.launch_rope_batch(&self.scratch.wkv, freqs, 1, d, rd, pos0, batch, false)?;
                    }
                    {
                        let mut ptr = self.scratch.wkv.handle;
                        let mut tot = (batch * d) as u32;
                        let mut args: [*mut c_void; 2] =
                            [&mut ptr as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void];
                        // SAFETY: `wkv` holds `batch * d` f32s (`d` divisible by 32).
                        unsafe { self.k.act_quant_fp8_ue8m0.launch((tot / 32, 1, 1), (32, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }

                    if ratio > 0 {
                        if let Some(comp_w) = &self.layers[l].compressor {
                            self.launch_bf16_gemm(
                                &comp_w.wkv,
                                &self.scratch.normed,
                                &self.scratch.comp_kv_tmp,
                                d,
                                h,
                                batch,
                                false,
                            )?;
                            if let Some(wg) = &comp_w.wgate {
                                self.launch_bf16_gemm(
                                    wg,
                                    &self.scratch.normed,
                                    &self.scratch.comp_score_tmp,
                                    d,
                                    h,
                                    batch,
                                    false,
                                )?;
                            }
                        }
                    }
                    Ok(())
                })?;

                // Batched compressor ownership & indexer projections (1 weight load for all `batch` tokens).
                if let Some(nz_ratio) = std::num::NonZeroUsize::new(ratio) {
                    if self.layers[l].compressor.is_some() {
                        shared_kv_owner = Some(l);
                    }
                    if let Some(idx_w) = &self.layers[l].indexer {
                        let max_comp_len = (pos0 + batch) / nz_ratio;
                        if max_comp_len > 0 {
                            let idim = self.cfg.index_head_dim;
                            let ih = self.cfg.index_n_heads;
                            self.launch_linear_batch_prequantized(
                                &idx_w.wq_b,
                                &self.scratch.qr,
                                &self.scratch.iq,
                                ih * idim,
                                self.cfg.q_lora_rank,
                                batch,
                                false,
                            )?;
                            self.launch_rope_batch(&self.scratch.iq, freqs, ih, idim, rd, pos0, batch, false)?;
                            self.launch_quant_ik_rows(self.scratch.iq.handle, self.scratch.iq_bf16.handle, batch * ih)?;
                            self.launch_bf16_gemm(
                                &idx_w.weights_proj,
                                &self.scratch.normed,
                                &self.scratch.iw,
                                ih,
                                h,
                                batch,
                                false,
                            )?;
                            {
                                let mut iw_ptr = self.scratch.iw.handle;
                                let mut tot = (batch * ih) as u32;
                                let mut wscale = (idim as f32).powf(-0.5) * (ih as f32).powf(-0.5);
                                let mut args: [*mut c_void; 3] = [
                                    &mut iw_ptr as *mut _ as *mut c_void,
                                    &mut tot as *mut _ as *mut c_void,
                                    &mut wscale as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `iw` holds `batch * ih` f32s.
                                unsafe { self.k.scale_f32.launch((tot.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                                    .map_err(cuda_err)?;
                            }
                        }
                    }
                }

                // Compressor pooling & indexer top-k (only on the 4 compressor / 8 indexer layers; skipped on 32/40 layers!).
                if prof {
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.profile.verify_attn_proj_us += t_mark.elapsed().as_micros() as u64;
                    t_mark = Instant::now();
                }
                let (comp_kv_ptr, n_slots): (u64, usize) = if let Some(nz_ratio) = std::num::NonZeroUsize::new(ratio) {
                    let owner = shared_kv_owner.expect("kv_source precedes compressed layer");
                    if self.layers[l].compressor.is_some() || self.layers[l].indexer.is_some() {
                        // Phase A: push compressor state and append newly pooled BF16 `index_k` / `compress_kv` slots
                        // (strictly increasing slot indices; Phase B enforces each token's exact causal `comp_len_t`).
                        if let Some(comp_w) = &self.layers[l].compressor {
                            if !record_rollback && batch > 1 {
                                let rem0 = pos0 % ratio;
                                let total = rem0 + batch;
                                let n_pooled = total / ratio;
                                let rem_end = total % ratio;
                                if n_pooled > 0 {
                                    let mut kvin = self.scratch.comp_kv_tmp.handle;
                                    let mut scin =
                                        if comp_w.wgate.is_some() { self.scratch.comp_score_tmp.handle } else { 0u64 };
                                    let mut kvs = comp_w.kv_state.handle;
                                    let mut scs = comp_w.score_state.handle;
                                    let mut nw = comp_w.norm.handle;
                                    let mut out_lat = self.scratch.comp_lat_tmp.handle;
                                    let mut rat = ratio as u32;
                                    let mut du = d as u32;
                                    let mut r0u = rem0 as u32;
                                    let mut e = eps;
                                    let mut args: [*mut c_void; 10] = [
                                        &mut kvin as *mut _ as *mut c_void,
                                        &mut scin as *mut _ as *mut c_void,
                                        &mut kvs as *mut _ as *mut c_void,
                                        &mut scs as *mut _ as *mut c_void,
                                        &mut nw as *mut _ as *mut c_void,
                                        &mut out_lat as *mut _ as *mut c_void,
                                        &mut rat as *mut _ as *mut c_void,
                                        &mut du as *mut _ as *mut c_void,
                                        &mut r0u as *mut _ as *mut c_void,
                                        &mut e as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `comp_lat_tmp` holds `[mb, d]` (`n_pooled <= batch <= mb`), `comp_{kv,score}_tmp` hold `[batch, d]`.
                                    unsafe {
                                        self.k.compressor_pool_batch.launch(
                                            (n_pooled as u32, 1, 1),
                                            (256, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;

                                    let slot0 = pos0 / nz_ratio;
                                    let fpos0 = slot0 * ratio;
                                    if let Some(idx_w) = &self.layers[l].indexer {
                                        if let (Some(wk), Some(kn)) = (&idx_w.wk, &idx_w.k_norm) {
                                            let idim = self.cfg.index_head_dim;
                                            self.launch_bf16_gemm(
                                                wk,
                                                &self.scratch.comp_lat_tmp,
                                                &self.scratch.wkv_raw,
                                                idim,
                                                d,
                                                n_pooled,
                                                false,
                                            )?;
                                            self.launch_rmsnorm_batch(
                                                &self.scratch.wkv_raw,
                                                kn,
                                                &self.scratch.ik_tmp,
                                                idim,
                                                eps,
                                                n_pooled,
                                            )?;
                                            {
                                                let mut xptr = self.scratch.ik_tmp.handle;
                                                let mut fptr = freqs.handle;
                                                let mut nh = 1u32;
                                                let mut hd = idim as u32;
                                                let mut rdu = rd as u32;
                                                let mut fp0 = fpos0 as u32;
                                                let mut str_u = ratio as u32;
                                                let mut rargs: [*mut c_void; 7] = [
                                                    &mut xptr as *mut _ as *mut c_void,
                                                    &mut fptr as *mut _ as *mut c_void,
                                                    &mut nh as *mut _ as *mut c_void,
                                                    &mut hd as *mut _ as *mut c_void,
                                                    &mut rdu as *mut _ as *mut c_void,
                                                    &mut fp0 as *mut _ as *mut c_void,
                                                    &mut str_u as *mut _ as *mut c_void,
                                                ];
                                                // SAFETY: `ik_tmp` holds `[n_pooled, idim]` f32s; `freqs` holds `rd / 2` f32s.
                                                unsafe {
                                                    self.k.rope_strided_batch.launch(
                                                        (1, n_pooled as u32, 1),
                                                        ((rd / 2) as u32, 1, 1),
                                                        &mut rargs,
                                                    )
                                                }
                                                .map_err(cuda_err)?;
                                            }
                                            {
                                                let out_ptr =
                                                    self.index_k[&owner].handle + (slot0 * self.ik_row_bytes()) as u64;
                                                self.launch_quant_ik_rows(
                                                    self.scratch.ik_tmp.handle,
                                                    out_ptr,
                                                    n_pooled,
                                                )?;
                                            }
                                        }
                                    }
                                    {
                                        let mut xptr = self.scratch.comp_lat_tmp.handle;
                                        let mut fptr = freqs.handle;
                                        let mut nh = 1u32;
                                        let mut hd = d as u32;
                                        let mut rdu = rd as u32;
                                        let mut fp0 = fpos0 as u32;
                                        let mut str_u = ratio as u32;
                                        let mut rargs: [*mut c_void; 7] = [
                                            &mut xptr as *mut _ as *mut c_void,
                                            &mut fptr as *mut _ as *mut c_void,
                                            &mut nh as *mut _ as *mut c_void,
                                            &mut hd as *mut _ as *mut c_void,
                                            &mut rdu as *mut _ as *mut c_void,
                                            &mut fp0 as *mut _ as *mut c_void,
                                            &mut str_u as *mut _ as *mut c_void,
                                        ];
                                        // SAFETY: `comp_lat_tmp` holds `[n_pooled, d]` f32s; `freqs` holds `rd / 2` f32s.
                                        unsafe {
                                            self.k.rope_strided_batch.launch(
                                                (1, n_pooled as u32, 1),
                                                ((rd / 2) as u32, 1, 1),
                                                &mut rargs,
                                            )
                                        }
                                        .map_err(cuda_err)?;
                                    }
                                    {
                                        let out_ptr =
                                            self.compress_kv[&owner].handle + (slot0 * self.ckv_row_bytes()) as u64;
                                        self.launch_quant_ckv_rows(
                                            self.scratch.comp_lat_tmp.handle,
                                            out_ptr,
                                            n_pooled,
                                        )?;
                                    }
                                }
                                if ratio > 1 && rem_end > 0 {
                                    let mut kvin = self.scratch.comp_kv_tmp.handle;
                                    let mut scin = self.scratch.comp_score_tmp.handle;
                                    let mut kvs = comp_w.kv_state.handle;
                                    let mut scs = comp_w.score_state.handle;
                                    let mut rat = ratio as u32;
                                    let mut du = d as u32;
                                    let mut r0u = rem0 as u32;
                                    let mut npu = n_pooled as u32;
                                    let mut reu = rem_end as u32;
                                    let mut uargs: [*mut c_void; 9] = [
                                        &mut kvin as *mut _ as *mut c_void,
                                        &mut scin as *mut _ as *mut c_void,
                                        &mut kvs as *mut _ as *mut c_void,
                                        &mut scs as *mut _ as *mut c_void,
                                        &mut rat as *mut _ as *mut c_void,
                                        &mut du as *mut _ as *mut c_void,
                                        &mut r0u as *mut _ as *mut c_void,
                                        &mut npu as *mut _ as *mut c_void,
                                        &mut reu as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `kv_state`/`score_state` hold `[ratio, d]` and `rem_end < ratio`.
                                    unsafe {
                                        self.k.compressor_update_state_batch.launch((1, 1, 1), (256, 1, 1), &mut uargs)
                                    }
                                    .map_err(cuda_err)?;
                                }
                            } else {
                                for t in 0..batch {
                                    let pos_t = pos0 + t;
                                    let did_pool = (pos_t + 1).is_multiple_of(ratio);
                                    let mut kvin = self.scratch.comp_kv_tmp.handle + (t * d * 4) as u64;
                                    let mut scin = if comp_w.wgate.is_some() {
                                        self.scratch.comp_score_tmp.handle + (t * d * 4) as u64
                                    } else {
                                        0u64
                                    };
                                    let mut kvs = comp_w.kv_state.handle;
                                    let mut scs = comp_w.score_state.handle;
                                    let mut nw = comp_w.norm.handle;
                                    let mut out_lat = self.scratch.comp_lat_tmp.handle;
                                    let mut rat = ratio as u32;
                                    let mut du = d as u32;
                                    let mut slot = (pos_t % ratio) as u32;
                                    let mut dp = u32::from(did_pool);
                                    let mut e = eps;
                                    let mut args: [*mut c_void; 11] = [
                                        &mut kvin as *mut _ as *mut c_void,
                                        &mut scin as *mut _ as *mut c_void,
                                        &mut kvs as *mut _ as *mut c_void,
                                        &mut scs as *mut _ as *mut c_void,
                                        &mut nw as *mut _ as *mut c_void,
                                        &mut out_lat as *mut _ as *mut c_void,
                                        &mut rat as *mut _ as *mut c_void,
                                        &mut du as *mut _ as *mut c_void,
                                        &mut slot as *mut _ as *mut c_void,
                                        &mut dp as *mut _ as *mut c_void,
                                        &mut e as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: per-token slices are within `comp_kv_tmp`/`comp_score_tmp` (`[batch, d]`).
                                    unsafe {
                                        self.k.compressor_push_and_pool.launch((1, 1, 1), (256, 1, 1), &mut args)
                                    }
                                    .map_err(cuda_err)?;
                                    if record_rollback {
                                        if let Some(ds) = &self.dspark {
                                            let bytes = ratio * d * 4;
                                            self.dev
                                                .copy_dto_d(
                                                    &ds.verify_comp_kv_backup[&l],
                                                    t * bytes,
                                                    &comp_w.kv_state,
                                                    0,
                                                    bytes,
                                                )
                                                .map_err(cuda_err)?;
                                            self.dev
                                                .copy_dto_d(
                                                    &ds.verify_comp_score_backup[&l],
                                                    t * bytes,
                                                    &comp_w.score_state,
                                                    0,
                                                    bytes,
                                                )
                                                .map_err(cuda_err)?;
                                        }
                                    }
                                    if did_pool {
                                        let fpos = pos_t + 1 - ratio;
                                        let dst_slot = pos_t / nz_ratio;
                                        if let Some(idx_w) = &self.layers[l].indexer {
                                            if let (Some(wk), Some(kn)) = (&idx_w.wk, &idx_w.k_norm) {
                                                let idim = self.cfg.index_head_dim;
                                                self.launch_bf16_matvec(
                                                    wk,
                                                    &self.scratch.comp_lat_tmp,
                                                    &self.scratch.wkv_raw,
                                                    idim,
                                                    d,
                                                    false,
                                                )?;
                                                self.launch_rmsnorm(
                                                    &self.scratch.wkv_raw,
                                                    kn,
                                                    &self.scratch.ik_tmp,
                                                    idim,
                                                    eps,
                                                )?;
                                                self.launch_rope(
                                                    &self.scratch.ik_tmp,
                                                    freqs,
                                                    1,
                                                    idim,
                                                    rd,
                                                    fpos,
                                                    false,
                                                )?;
                                                let out_ptr = self.index_k[&owner].handle
                                                    + (dst_slot * self.ik_row_bytes()) as u64;
                                                self.launch_quant_ik_rows(self.scratch.ik_tmp.handle, out_ptr, 1)?;
                                            }
                                        }
                                        self.launch_rope(&self.scratch.comp_lat_tmp, freqs, 1, d, rd, fpos, false)?;
                                        let out_ptr =
                                            self.compress_kv[&owner].handle + (dst_slot * self.ckv_row_bytes()) as u64;
                                        self.launch_quant_ckv_rows(self.scratch.comp_lat_tmp.handle, out_ptr, 1)?;
                                    }
                                }
                            }
                        }
                        // Phase B: batched BF16 TC indexer scoring + compact candidate selection + 512-thread radix top-k.
                        if self.layers[l].indexer.is_some() {
                            let max_topk = ((pos0 + batch) / nz_ratio).min(self.cfg.index_topk);
                            shared_max_topk_len = max_topk;
                            let (sc_us, cb_us, tk_us) = self.launch_indexer_select_batch(
                                l,
                                owner,
                                pos0,
                                ratio,
                                batch,
                                win + batch,
                                self.all_idxs_stride,
                                max_topk,
                                &mut has_candidates,
                                self.profile.prefill_enabled,
                            )?;
                            if self.profile.prefill_enabled {
                                self.profile.idx_scores_us += sc_us;
                                self.profile.idx_cands_us += cb_us;
                                self.profile.idx_topk_us += tk_us;
                            }
                        }
                    }
                    (self.compress_kv[&owner].handle, win + shared_max_topk_len)
                } else {
                    (self.window_kv[l].handle, win)
                };

                // ONE batched Split-K FlashMQA launch across all `batch` tokens (reads untouched pre-batch `window_kv[l]`
                // + current-batch `scratch.wkv` + `compress_kv`), followed by ONE batched `window_kv[l]` scatter + backup!
                if prof {
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.profile.verify_indexer_us += t_mark.elapsed().as_micros() as u64;
                    t_mark = Instant::now();
                }
                if self.local_heads > 0 {
                    let attn_sink = self.layers[l].attn_sink.expect("local_heads > 0 implies attn_sink");
                    self.launch_sparse_attn_batch(
                        &self.window_kv[l],
                        &self.scratch.wkv,
                        comp_kv_ptr,
                        &attn_sink,
                        self.all_idxs_stride,
                        batch,
                        n_slots,
                        batch,
                    )?;
                }
                let backup_buf =
                    if record_rollback { self.dspark.as_ref().map(|ds| &ds.verify_win_backup[l]) } else { None };
                self.launch_kv_scatter_batch(&self.window_kv[l], &self.scratch.wkv, backup_buf, pos0, batch)?;

                // Batched Attention output (`wo_a`, `wo_b`, 1 batched AllReduce, `hc_post`).
                if self.local_heads > 0 {
                    let attn_post_slot = batch_graphs.as_mut().map_or(&mut dummy_slot, |g| &mut g.attn_post[l]);
                    run_or_capture_graph(dev, attn_post_slot, use_graphs, || {
                        let wo_a = self.layers[l].wo_a.as_ref().expect("local_heads > 0 implies wo_a");
                        let wo_b = self.layers[l].wo_b.as_ref().expect("local_heads > 0 implies wo_b");
                        if use_graphs {
                            self.launch_rope_batch_pos_ptr(
                                &self.scratch.attn_o,
                                freqs,
                                self.local_heads,
                                d,
                                rd,
                                batch,
                                true,
                            )?;
                        } else {
                            self.launch_rope_batch(
                                &self.scratch.attn_o,
                                freqs,
                                self.local_heads,
                                d,
                                rd,
                                pos0,
                                batch,
                                true,
                            )?;
                        }
                        self.launch_grouped_wo_a_batch(wo_a, batch)?;
                        self.launch_linear_batch(
                            wo_b,
                            &self.scratch.wo_mid,
                            &attn_out_buf,
                            h,
                            self.local_wo_rows,
                            batch,
                            false,
                        )
                    })?;
                }

                if prof {
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.profile.verify_flashmqa_us += t_mark.elapsed().as_micros() as u64;
                    t_mark = Instant::now();
                }
                if world_size > 1 {
                    if use_bf16_ar {
                        let mut tot = (batch * h) as u32;
                        let rb = red_bf16_buf.expect("world_size > 1");
                        if self.local_heads > 0 {
                            let mut in_p = self.scratch.attn_out.handle;
                            let mut out_p = rb.handle;
                            let mut cargs: [*mut c_void; 3] = [
                                &mut in_p as *mut _ as *mut c_void,
                                &mut out_p as *mut _ as *mut c_void,
                                &mut tot as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `attn_out` and `reduce_mapped_bf16` hold `batch * h` elements.
                            unsafe {
                                self.k.f32_to_bf16_vec.launch((tot.div_ceil(1024), 1, 1), (256, 1, 1), &mut cargs)
                            }
                            .map_err(cuda_err)?;
                        }
                        self.dev.synchronize().map_err(cuda_err)?;
                        let slice = self.reduce_mapped_bf16.as_mut().expect("world_size > 1").as_u16_mut(batch * h);
                        if self.local_heads == 0 {
                            slice.fill(0);
                        }
                        self.comm.allreduce_sum_bf16(slice)?;
                    } else if use_mapped_f32 {
                        self.dev.synchronize().map_err(cuda_err)?;
                        let slice = self.reduce_mapped_f32.as_mut().expect("world_size > 1").as_f32_mut(batch * h);
                        if self.local_heads == 0 {
                            slice.fill(0.0);
                        }
                        self.comm.allreduce_sum_f32(slice)?;
                    } else {
                        if self.local_heads > 0 {
                            self.download_f32(&self.scratch.attn_out, &mut reduce_host)?;
                        } else {
                            reduce_host.fill(0.0);
                        }
                        self.comm.allreduce_sum_f32(&mut reduce_host)?;
                        self.dev.upload(&self.scratch.attn_out, f32_as_bytes(&reduce_host)).map_err(cuda_err)?;
                    }
                }

                if prof {
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.profile.verify_attn_rdma_us += t_mark.elapsed().as_micros() as u64;
                    t_mark = Instant::now();
                }
                let moe_slot = batch_graphs.as_mut().map_or(&mut dummy_slot, |g| &mut g.moe[l]);
                run_or_capture_graph(dev, moe_slot, use_graphs, || {
                    if use_bf16_ar {
                        self.launch_hc_post_batch_bf16_to(
                            &red_bf16_buf.expect("world_size > 1"),
                            &self.scratch.streams,
                            &self.scratch.next_streams,
                            batch,
                        )?;
                    } else {
                        self.launch_hc_post_batch_to(
                            &attn_out_buf,
                            &self.scratch.streams,
                            &self.scratch.next_streams,
                            batch,
                        )?;
                    }

                    // 3. Batched FFN / MoE sub-block (consumes `hc_pre_b`, writes next to `hc_pre_a`).
                    self.launch_hc_mixes_batch_from(
                        &self.scratch.next_streams,
                        &self.layers[l].hc_ffn_fn,
                        &self.layers[l].hc_ffn_base,
                        self.layers[l].hc_ffn_scale,
                        &self.scratch.hc_pre_a,
                        batch,
                    )?;
                    self.launch_hc_pre_batch_from(&self.scratch.next_streams, &self.scratch.hc_pre_b, batch)?;
                    self.launch_rmsnorm_batch(
                        &self.scratch.collapsed,
                        &self.layers[l].ffn_norm,
                        &self.scratch.normed,
                        h,
                        eps,
                        batch,
                    )?;

                    self.launch_bf16_gemm(
                        &self.layers[l].gate_weight,
                        &self.scratch.normed,
                        &self.scratch.gate_logits,
                        self.cfg.n_routed_experts,
                        h,
                        batch,
                        false,
                    )?;
                    {
                        let mut lptr = self.scratch.gate_logits.handle;
                        let mut bptr = if is_image {
                            self.layers[l].gate_bias_vl.as_ref().unwrap_or(&self.layers[l].gate_bias).handle
                        } else {
                            self.layers[l].gate_bias.handle
                        };
                        let mut iptr = self.scratch.chosen_ids.handle;
                        let mut wptr = self.scratch.chosen_weights.handle;
                        let mut ne = self.cfg.n_routed_experts as u32;
                        let mut tk = top_k as u32;
                        let mut sf = scoring_code;
                        let mut norm_tk = u32::from(self.cfg.norm_topk_prob);
                        let mut rscale = self.cfg.routed_scaling_factor;
                        let mut args: [*mut c_void; 9] = [
                            &mut lptr as *mut _ as *mut c_void,
                            &mut bptr as *mut _ as *mut c_void,
                            &mut iptr as *mut _ as *mut c_void,
                            &mut wptr as *mut _ as *mut c_void,
                            &mut ne as *mut _ as *mut c_void,
                            &mut tk as *mut _ as *mut c_void,
                            &mut sf as *mut _ as *mut c_void,
                            &mut norm_tk as *mut _ as *mut c_void,
                            &mut rscale as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `gate_logits` holds `[batch, n_routed_experts]`, `chosen_{ids,weights}` hold `[batch, top_k]`.
                        unsafe { self.k.router_choose.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }

                    let mut limit = self.cfg.swiglu_limit;
                    let mut inter_u = self.routed_local_inter as u32;
                    let mut h_u = h as u32;
                    let mut tk_u = top_k as u32;
                    let mut off_u = self.expert_offset as u32;
                    let mut loc_u = self.local_experts as u32;
                    let batch_u = batch as u32;

                    match &self.layers[l].routed {
                        DevRoutedExperts::Mxfp4 {
                            w1_codes_ptrs,
                            w1_scales_ptrs,
                            w2_codes_ptrs,
                            w2_scales_ptrs,
                            w3_codes_ptrs,
                            w3_scales_ptrs,
                            ..
                        } => {
                            let use_mxf4_tc = batch > 1
                                && batch * top_k <= MAX_MOE_GROUP_SLOTS
                                && h.is_multiple_of(128)
                                && self.routed_local_inter.is_multiple_of(128);
                            self.launch_quantize_fp8_pack(&self.scratch.normed, h, batch, !use_mxf4_tc)?;
                            if batch > 1 && batch * top_k <= MAX_MOE_GROUP_SLOTS {
                                self.launch_mxfp4_moe_grouped(
                                    w1_codes_ptrs,
                                    w1_scales_ptrs,
                                    w2_codes_ptrs,
                                    w2_scales_ptrs,
                                    w3_codes_ptrs,
                                    w3_scales_ptrs,
                                    &moe_out_buf,
                                    batch,
                                    top_k,
                                    self.expert_offset,
                                    self.local_experts,
                                )?;
                            } else {
                                {
                                    let mut p1c = w1_codes_ptrs.handle;
                                    let mut p1s = w1_scales_ptrs.handle;
                                    let mut p3c = w3_codes_ptrs.handle;
                                    let mut p3s = w3_scales_ptrs.handle;
                                    let mut xptr = self.scratch.quant_tmp.handle;
                                    let mut ids = self.scratch.chosen_ids.handle;
                                    let mut wts = self.scratch.chosen_weights.handle;
                                    let mut act = self.scratch.moe_act.handle;
                                    let mut args: [*mut c_void; 13] = [
                                        &mut p1c as *mut _ as *mut c_void,
                                        &mut p1s as *mut _ as *mut c_void,
                                        &mut p3c as *mut _ as *mut c_void,
                                        &mut p3s as *mut _ as *mut c_void,
                                        &mut xptr as *mut _ as *mut c_void,
                                        &mut ids as *mut _ as *mut c_void,
                                        &mut wts as *mut _ as *mut c_void,
                                        &mut act as *mut _ as *mut c_void,
                                        &mut inter_u as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut off_u as *mut _ as *mut c_void,
                                        &mut loc_u as *mut _ as *mut c_void,
                                        &mut limit as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `moe_act` holds `[batch, top_k, inter]`, `quant_tmp` holds `[batch, h]`.
                                    unsafe {
                                        self.k.mxfp4_gate_up_silu_routed.launch(
                                            (inter_u.div_ceil(4), tk_u, batch_u),
                                            (32, 4, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                                {
                                    let mut act = self.scratch.moe_act.handle;
                                    let mut ids = self.scratch.chosen_ids.handle;
                                    let mut args: [*mut c_void; 5] = [
                                        &mut act as *mut _ as *mut c_void,
                                        &mut ids as *mut _ as *mut c_void,
                                        &mut inter_u as *mut _ as *mut c_void,
                                        &mut off_u as *mut _ as *mut c_void,
                                        &mut loc_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `moe_act` holds `[batch, top_k, inter]` f32s (`inter` divisible by 32).
                                    unsafe {
                                        self.k.act_quant_fp8_ue8m0_routed.launch(
                                            (inter_u / 32, tk_u, batch_u),
                                            (32, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                                {
                                    let mut p2c = w2_codes_ptrs.handle;
                                    let mut p2s = w2_scales_ptrs.handle;
                                    let mut act = self.scratch.moe_act.handle;
                                    let mut ids = self.scratch.chosen_ids.handle;
                                    let mut out = moe_out_buf.handle;
                                    let mut args: [*mut c_void; 10] = [
                                        &mut p2c as *mut _ as *mut c_void,
                                        &mut p2s as *mut _ as *mut c_void,
                                        &mut act as *mut _ as *mut c_void,
                                        &mut ids as *mut _ as *mut c_void,
                                        &mut out as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut inter_u as *mut _ as *mut c_void,
                                        &mut tk_u as *mut _ as *mut c_void,
                                        &mut off_u as *mut _ as *mut c_void,
                                        &mut loc_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `moe_out` holds `[batch, h]`, `moe_act` holds `[batch, top_k, inter]`.
                                    unsafe {
                                        self.k.mxfp4_down_routed.launch(
                                            (h_u.div_ceil(4), batch_u, 1),
                                            (32, 4, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                            }
                        }
                        DevRoutedExperts::Bf16 { w1_ptrs, w2_ptrs, w3_ptrs, .. } => {
                            {
                                let mut p1 = w1_ptrs.handle;
                                let mut p3 = w3_ptrs.handle;
                                let mut xptr = self.scratch.normed.handle;
                                let mut ids = self.scratch.chosen_ids.handle;
                                let mut wts = self.scratch.chosen_weights.handle;
                                let mut act = self.scratch.moe_act.handle;
                                let mut args: [*mut c_void; 11] = [
                                    &mut p1 as *mut _ as *mut c_void,
                                    &mut p3 as *mut _ as *mut c_void,
                                    &mut xptr as *mut _ as *mut c_void,
                                    &mut ids as *mut _ as *mut c_void,
                                    &mut wts as *mut _ as *mut c_void,
                                    &mut act as *mut _ as *mut c_void,
                                    &mut inter_u as *mut _ as *mut c_void,
                                    &mut h_u as *mut _ as *mut c_void,
                                    &mut off_u as *mut _ as *mut c_void,
                                    &mut loc_u as *mut _ as *mut c_void,
                                    &mut limit as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `moe_act` holds `[batch, top_k, inter]`.
                                unsafe {
                                    self.k.bf16_gate_up_silu_routed.launch(
                                        (inter_u.div_ceil(4), tk_u, batch_u),
                                        (32, 4, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }
                            {
                                let mut p2 = w2_ptrs.handle;
                                let mut act = self.scratch.moe_act.handle;
                                let mut ids = self.scratch.chosen_ids.handle;
                                let mut out = moe_out_buf.handle;
                                let mut args: [*mut c_void; 9] = [
                                    &mut p2 as *mut _ as *mut c_void,
                                    &mut act as *mut _ as *mut c_void,
                                    &mut ids as *mut _ as *mut c_void,
                                    &mut out as *mut _ as *mut c_void,
                                    &mut h_u as *mut _ as *mut c_void,
                                    &mut inter_u as *mut _ as *mut c_void,
                                    &mut tk_u as *mut _ as *mut c_void,
                                    &mut off_u as *mut _ as *mut c_void,
                                    &mut loc_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `moe_out` holds `[batch, h]`.
                                unsafe {
                                    self.k.bf16_down_routed.launch((h_u.div_ceil(4), batch_u, 1), (32, 4, 1), &mut args)
                                }
                                .map_err(cuda_err)?;
                            }
                        }
                    }

                    if prof {
                        self.dev.synchronize().map_err(cuda_err)?;
                        self.profile.verify_moe_routed_us += t_mark.elapsed().as_micros() as u64;
                        t_mark = Instant::now();
                    }
                    if self.shared_count > 0 {
                        let sw1 = self.layers[l].shared_w1.as_ref().expect("shared_count > 0 implies shared_w1");
                        let sw2 = self.layers[l].shared_w2.as_ref().expect("shared_count > 0 implies shared_w2");
                        let sw3 = self.layers[l].shared_w3.as_ref().expect("shared_count > 0 implies shared_w3");
                        let mut sh_u = self.shared_count as u32;
                        let mut bu = batch_u;
                        match (sw1, sw3) {
                            (
                                DevLinear::Fp8 { values: w1v, scales: w1s },
                                DevLinear::Fp8 { values: w3v, scales: w3s },
                            ) => {
                                if !matches!(self.layers[l].routed, DevRoutedExperts::Mxfp4 { .. }) {
                                    self.launch_quantize_fp8_pack(&self.scratch.normed, h, batch, false)?;
                                }
                                let mut v1 = w1v.handle;
                                let mut s1 = w1s.handle;
                                let mut v3 = w3v.handle;
                                let mut s3 = w3s.handle;
                                let mut xe = self.scratch.quant_e4m3.handle;
                                let mut xs = self.scratch.quant_scales.handle;
                                let mut act = self.scratch.moe_act.handle;
                                let mut args: [*mut c_void; 11] = [
                                    &mut v1 as *mut _ as *mut c_void,
                                    &mut s1 as *mut _ as *mut c_void,
                                    &mut v3 as *mut _ as *mut c_void,
                                    &mut s3 as *mut _ as *mut c_void,
                                    &mut xe as *mut _ as *mut c_void,
                                    &mut xs as *mut _ as *mut c_void,
                                    &mut act as *mut _ as *mut c_void,
                                    &mut sh_u as *mut _ as *mut c_void,
                                    &mut h_u as *mut _ as *mut c_void,
                                    &mut bu as *mut _ as *mut c_void,
                                    &mut limit as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `quant_e4m3`/`quant_scales` hold packed FP8 `normed`, `moe_act` holds `[batch, shared_count]`.
                                if batch <= 8 {
                                    unsafe {
                                        self.k.fp8_tc_gate_up_silu_b8.launch(
                                            (sh_u.div_ceil(16), 1, 1),
                                            (128, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                } else if batch > 64 && self.shared_count.is_multiple_of(32) && h.is_multiple_of(64) {
                                    unsafe {
                                        self.k.fp8_tc_gate_up_silu_b64.launch(
                                            (sh_u.div_ceil(64), bu.div_ceil(64), 1),
                                            (128, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                } else {
                                    unsafe {
                                        self.k.fp8_tc_gate_up_silu_b16.launch(
                                            (sh_u.div_ceil(16), bu.div_ceil(16), 1),
                                            (128, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                            }
                            _ => {
                                self.launch_linear_batch(
                                    sw1,
                                    &self.scratch.normed,
                                    &self.scratch.moe_g,
                                    self.shared_count,
                                    h,
                                    batch,
                                    false,
                                )?;
                                self.launch_linear_batch(
                                    sw3,
                                    &self.scratch.normed,
                                    &self.scratch.moe_u,
                                    self.shared_count,
                                    h,
                                    batch,
                                    false,
                                )?;
                                let mut gptr = self.scratch.moe_g.handle;
                                let mut uptr = self.scratch.moe_u.handle;
                                let mut aptr = self.scratch.moe_act.handle;
                                let mut tot = (batch * self.shared_count) as u32;
                                let mut sc = 1.0f32;
                                let mut args: [*mut c_void; 6] = [
                                    &mut gptr as *mut _ as *mut c_void,
                                    &mut uptr as *mut _ as *mut c_void,
                                    &mut aptr as *mut _ as *mut c_void,
                                    &mut tot as *mut _ as *mut c_void,
                                    &mut limit as *mut _ as *mut c_void,
                                    &mut sc as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `moe_g`, `moe_u`, and `moe_act` hold at least `batch * shared_count` f32s.
                                unsafe {
                                    self.k.silu_mul_clamped_scale.launch(
                                        (tot.div_ceil(256), 1, 1),
                                        (256, 1, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }
                        }
                        self.launch_linear_batch(
                            sw2,
                            &self.scratch.moe_act,
                            &moe_out_buf,
                            h,
                            self.shared_count,
                            batch,
                            true,
                        )?;
                    }
                    Ok(())
                })?;
                std::mem::swap(&mut self.scratch.streams, &mut self.scratch.next_streams);

                if prof {
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.profile.verify_moe_shared_us += t_mark.elapsed().as_micros() as u64;
                    t_mark = Instant::now();
                }
                if world_size > 1 {
                    if use_bf16_ar {
                        let mut tot = (batch * h) as u32;
                        let rb = red_bf16_buf.expect("world_size > 1");
                        let mut in_p = self.scratch.moe_out.handle;
                        let mut out_p = rb.handle;
                        let mut cargs: [*mut c_void; 3] = [
                            &mut in_p as *mut _ as *mut c_void,
                            &mut out_p as *mut _ as *mut c_void,
                            &mut tot as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `moe_out` and `reduce_mapped_bf16` hold `batch * h` elements.
                        unsafe { self.k.f32_to_bf16_vec.launch((tot.div_ceil(1024), 1, 1), (256, 1, 1), &mut cargs) }
                            .map_err(cuda_err)?;
                        self.dev.synchronize().map_err(cuda_err)?;
                        let slice = self.reduce_mapped_bf16.as_mut().expect("world_size > 1").as_u16_mut(batch * h);
                        self.comm.allreduce_sum_bf16(slice)?;
                    } else if use_mapped_f32 {
                        self.dev.synchronize().map_err(cuda_err)?;
                        let slice = self.reduce_mapped_f32.as_mut().expect("world_size > 1").as_f32_mut(batch * h);
                        self.comm.allreduce_sum_f32(slice)?;
                    } else {
                        self.download_f32(&self.scratch.moe_out, &mut reduce_host)?;
                        self.comm.allreduce_sum_f32(&mut reduce_host)?;
                        self.dev.upload(&self.scratch.moe_out, f32_as_bytes(&reduce_host)).map_err(cuda_err)?;
                    }
                }

                if prof {
                    self.dev.synchronize().map_err(cuda_err)?;
                    self.profile.verify_moe_rdma_us += t_mark.elapsed().as_micros() as u64;
                    t_mark = Instant::now();
                }
                if use_bf16_ar {
                    self.launch_hc_post_batch_bf16(&red_bf16_buf.expect("world_size > 1"), batch)?;
                } else {
                    self.launch_hc_post_batch(&moe_out_buf, batch)?;
                }
            }
            Ok(())
        })();
        if let Some(g) = batch_graphs {
            self.verify_graphs.insert(batch, g);
        }
        self.reduce_host = reduce_host;
        loop_res?;
        self.pending_engram_prefetch = next_engram_prefetch;

        self.pos += batch;
        if seed_mtp && self.dspark.is_some() {
            self.seed_mtp_kv_batch(pos0, batch)?;
        }
        if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            self.profile.verify_mtp_seed_us += t_mark.elapsed().as_micros() as u64;
            if prof_prefill {
                self.profile.report_prefill(self.comm.rank(), pos0, batch);
            }
        }

        match logits_mode {
            LogitsMode::None => Ok(Vec::new()),
            LogitsMode::Last => {
                // Only run final collapse + RMSNorm + `lm_head` on the last token (`batch - 1`).
                let last_t = batch - 1;
                {
                    let mut sptr = self.scratch.streams.handle + (last_t * hc * h * 4) as u64;
                    let mut pptr = self.scratch.hc_pre_a.handle + (last_t * hc * 4) as u64;
                    let mut optr = self.scratch.collapsed.handle;
                    let mut hcu = hc as u32;
                    let mut hu = h as u32;
                    let mut args: [*mut c_void; 5] = [
                        &mut sptr as *mut _ as *mut c_void,
                        &mut pptr as *mut _ as *mut c_void,
                        &mut optr as *mut _ as *mut c_void,
                        &mut hcu as *mut _ as *mut c_void,
                        &mut hu as *mut _ as *mut c_void,
                    ];
                    // SAFETY: token `last_t` slice of `streams`/`hc_pre_a` is within allocation; `collapsed` holds `[h]`.
                    unsafe { self.k.hc_pre.launch((hu.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                }
                self.launch_rmsnorm(&self.scratch.collapsed, &self.norm, &self.scratch.normed, h, eps)?;
                let mut logits = vec![0.0f32; self.cfg.vocab_size];
                if let Some(head) = &self.head {
                    self.launch_bf16_matvec(
                        head,
                        &self.scratch.normed,
                        &self.scratch.logits,
                        self.vocab_count,
                        h,
                        false,
                    )?;
                    self.download_f32(
                        &self.scratch.logits,
                        &mut logits[self.vocab_start..self.vocab_start + self.vocab_count],
                    )?;
                }
                if world_size > 1 {
                    self.comm.allreduce_sum_f32(&mut logits)?;
                }
                Ok(vec![logits])
            }
            LogitsMode::All => {
                let ds_verify_logits = self
                    .dspark
                    .as_ref()
                    .map(|ds| ds.verify_logits)
                    .ok_or_else(|| ModelError::Format("LogitsMode::All requires DSpark buffers".into()))?;
                self.launch_hc_pre_batch(&self.scratch.hc_pre_a, batch)?;
                self.launch_rmsnorm_batch(&self.scratch.collapsed, &self.norm, &self.scratch.normed, h, eps, batch)?;
                let mut flat = vec![0.0f32; batch * self.cfg.vocab_size];
                if let Some(head) = &self.head {
                    self.launch_bf16_gemm(
                        head,
                        &self.scratch.normed,
                        &ds_verify_logits,
                        self.vocab_count,
                        h,
                        batch,
                        false,
                    )?;
                    let mut local = vec![0.0f32; batch * self.vocab_count];
                    self.download_f32(&ds_verify_logits, &mut local)?;
                    for t in 0..batch {
                        let dst = &mut flat[t * self.cfg.vocab_size + self.vocab_start
                            ..t * self.cfg.vocab_size + self.vocab_start + self.vocab_count];
                        dst.copy_from_slice(&local[t * self.vocab_count..(t + 1) * self.vocab_count]);
                    }
                }
                if world_size > 1 {
                    self.comm.allreduce_sum_f32(&mut flat)?;
                }
                let mut out = Vec::with_capacity(batch);
                for t in 0..batch {
                    out.push(flat[t * self.cfg.vocab_size..(t + 1) * self.cfg.vocab_size].to_vec());
                }
                Ok(out)
            }
        }
    }

    /// Runs the GPU 3-layer DSpark speculative draft stack conditioned on `last_token` and the
    /// already-seeded `mtp_window_kv`, returning up to `max_drafts` greedy draft tokens.
    pub fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
        self.dspark_draft_inner(last_token, max_drafts, None)
    }

    /// Overrides the optimal-stopping marginal-verify cost ratios for greedy and sampled DSpark
    /// drafting (`0.0` disables early truncation).
    pub fn set_dspark_stop_ratios(&mut self, greedy: f32, sampled: f32) {
        self.dspark_stop_ratio_greedy = if greedy.is_finite() && greedy >= 0.0 { greedy } else { 0.0 };
        self.dspark_stop_ratio_sampled = if sampled.is_finite() && sampled >= 0.0 { sampled } else { 0.0 };
    }

    /// Runs the GPU 3-layer DSpark speculative draft stack and samples up to `max_drafts`
    /// probabilistic draft tokens at `temperature > 0` using `seed`, keeping the post-Markov
    /// draft logits on GPU for distributed exact rejection sampling in `verify_tokens_sampled`.
    pub fn dspark_draft_sampled(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        if !(temperature > 0.0 && temperature.is_finite()) {
            return Err(ModelError::Format(format!(
                "dspark_draft_sampled requires temperature > 0, got {temperature}"
            )));
        }
        self.dspark_draft_inner(last_token, max_drafts, Some((temperature, seed)))
    }

    fn vocab_owner_rank(&self, token_id: u32) -> usize {
        let world_size = self.comm.world_size();
        let tid = token_id as usize;
        for r in 0..world_size {
            let (start, count) = balanced_partition(self.cfg.vocab_size, r, world_size);
            if tid >= start && tid < start + count {
                return r;
            }
        }
        0
    }

    fn dspark_draft_inner(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        sampled: Option<(f32, u64)>,
    ) -> Result<Vec<u32>, ModelError> {
        if let Some(ds) = self.dspark.as_mut() {
            ds.sampled_drafts = None;
        }
        let Some(n_mtp_layers) = self.dspark.as_ref().map(|ds| ds.layers.len()) else {
            return Ok(Vec::new());
        };
        let prof = self.profile.enabled;
        let mut t_mark = if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            Instant::now()
        } else {
            Instant::now()
        };
        let block = self.cfg.dspark_block_size;
        let pos = self.pos;
        if block == 0 || max_drafts == 0 || pos == 0 || pos + block > self.max_seq || block > self.max_prefill_batch {
            return Ok(Vec::new());
        }
        if (last_token as usize) >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("draft token {last_token} >= vocab_size {}", self.cfg.vocab_size)));
        }

        let h = self.cfg.hidden_size;
        let d = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let hc = self.cfg.hc_mult;
        let top_k = self.cfg.dspark_num_experts_per_tok;
        let eps = self.cfg.rms_norm_eps;
        let win = self.cfg.sliding_window;
        let world_size = self.comm.world_size();
        let rank = self.comm.rank();
        let scoring_code: u32 = match self.cfg.scoring_func {
            ScoringFunc::SqrtSoftplus => 0,
            ScoringFunc::Sigmoid => 1,
            ScoringFunc::Softmax => 2,
        };

        let mut draft_in = vec![self.cfg.dspark_noise_token_id; block];
        draft_in[0] = last_token;
        self.dev.upload(&self.scratch.tokens_u32, u32_as_bytes(&draft_in)).map_err(cuda_err)?;
        {
            let mut eptr = self.embed.handle;
            let mut tptr = self.scratch.tokens_u32.handle;
            let mut idptr = self.identity_pre.handle;
            let mut sptr = self.scratch.streams.handle;
            let mut preptr = self.scratch.hc_pre_a.handle;
            let mut hcu = hc as u32;
            let mut hu = h as u32;
            let mut args: [*mut c_void; 7] = [
                &mut eptr as *mut _ as *mut c_void,
                &mut tptr as *mut _ as *mut c_void,
                &mut idptr as *mut _ as *mut c_void,
                &mut sptr as *mut _ as *mut c_void,
                &mut preptr as *mut _ as *mut c_void,
                &mut hcu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
            ];
            // SAFETY: `tokens_u32` holds `block` valid ids; `streams` holds `[block, hc, h]`; `hc_pre_a` holds `[block, hc]`.
            unsafe { self.k.embed_replicate_batch.launch((hu.div_ceil(256), block as u32, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }

        let valid_win = win.min(pos);
        let n_slots = valid_win + block;
        {
            let mut idx_ptr = self.scratch.all_idxs.handle;
            let mut vw = valid_win as u32;
            let mut winu = win as u32;
            let mut bu = block as u32;
            let mut args: [*mut c_void; 4] = [
                &mut idx_ptr as *mut _ as *mut c_void,
                &mut vw as *mut _ as *mut c_void,
                &mut winu as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
            ];
            // SAFETY: `all_idxs` holds at least `win + block` i32s.
            unsafe { self.k.dspark_fill_idxs.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
        }

        let use_mapped_f32 = world_size > 1 && block <= MAX_MAPPED_F32_BATCH;
        let use_graphs = self.graphs_enabled && !prof && !self.dev.timing() && block <= MAX_MAPPED_F32_BATCH;
        if use_graphs {
            let p0 = pos as u32;
            self.dev.upload(&self.scratch.pos_u32, &p0.to_le_bytes()).map_err(cuda_err)?;
        }
        let mut ds_graphs = if use_graphs {
            let mut g = self
                .dspark_graphs
                .take()
                .unwrap_or_else(|| LayerBatchGraphs::new(n_mtp_layers, self.scratch.streams.handle));
            if g.streams_handle != self.scratch.streams.handle || g.attn_pre.len() != n_mtp_layers {
                g.destroy(self.dev);
                g = LayerBatchGraphs::new(n_mtp_layers, self.scratch.streams.handle);
            }
            Some(g)
        } else {
            None
        };
        let attn_out_buf = if use_mapped_f32 {
            self.reduce_mapped_f32.as_ref().expect("world_size > 1").device_buffer()
        } else {
            self.scratch.attn_out
        };
        let moe_out_buf = if use_mapped_f32 {
            self.reduce_mapped_f32.as_ref().expect("world_size > 1").device_buffer()
        } else {
            self.scratch.moe_out
        };
        let mut reduce_host = if world_size > 1 && !use_mapped_f32 { vec![0.0f32; block * h] } else { Vec::new() };
        let (mtp_expert_offset, mtp_local_experts) = {
            let ds = self.dspark.as_ref().expect("checked");
            (ds.expert_offset, ds.local_experts)
        };
        let dev = self.dev;
        let mut dummy_slot: Option<CudaGraphExec> = None;

        let ds_loop_res: Result<(), ModelError> = (|| {
            for m in 0..n_mtp_layers {
                // 1. Attention sub-block (bidirectional over `mtp_window_kv[m]` + `draft_kv`).
                let attn_pre_slot = ds_graphs.as_mut().map_or(&mut dummy_slot, |g| &mut g.attn_pre[m]);
                run_or_capture_graph(dev, attn_pre_slot, use_graphs, || {
                    let layer = &self.dspark.as_ref().expect("checked").layers[m];
                    self.launch_hc_mixes_batch(
                        &layer.hc_attn_fn,
                        &layer.hc_attn_base,
                        layer.hc_attn_scale,
                        &self.scratch.hc_pre_b,
                        block,
                    )?;
                    self.launch_hc_pre_batch(&self.scratch.hc_pre_a, block)?;
                    self.launch_rmsnorm_batch(
                        &self.scratch.collapsed,
                        &layer.attn_norm,
                        &self.scratch.normed,
                        h,
                        eps,
                        block,
                    )?;

                    if matches!(layer.wq_a, DevLinear::Fp8 { .. }) || matches!(layer.wkv, DevLinear::Fp8 { .. }) {
                        self.launch_quantize_fp8_pack(&self.scratch.normed, h, block, false)?;
                    }
                    self.launch_linear_batch_prequantized(
                        &layer.wq_a,
                        &self.scratch.normed,
                        &self.scratch.qr_raw,
                        self.cfg.q_lora_rank,
                        h,
                        block,
                        false,
                    )?;
                    self.launch_linear_batch_prequantized(
                        &layer.wkv,
                        &self.scratch.normed,
                        &self.scratch.wkv_raw,
                        d,
                        h,
                        block,
                        false,
                    )?;
                    self.launch_rmsnorm_batch(
                        &self.scratch.qr_raw,
                        &layer.q_norm,
                        &self.scratch.qr,
                        self.cfg.q_lora_rank,
                        eps,
                        block,
                    )?;
                    if let Some(wq_b) = &layer.wq_b {
                        self.launch_linear_batch(
                            wq_b,
                            &self.scratch.qr,
                            &self.scratch.q,
                            self.local_heads * d,
                            self.cfg.q_lora_rank,
                            block,
                            false,
                        )?;
                        if use_graphs {
                            self.launch_rope_batch_pos_ptr(
                                &self.scratch.q,
                                &self.freqs_base,
                                self.local_heads,
                                d,
                                rd,
                                block,
                                false,
                            )?;
                        } else {
                            self.launch_rope_batch(
                                &self.scratch.q,
                                &self.freqs_base,
                                self.local_heads,
                                d,
                                rd,
                                pos,
                                block,
                                false,
                            )?;
                        }
                    }

                    self.launch_rmsnorm_batch(&self.scratch.wkv_raw, &layer.kv_norm, &self.scratch.wkv, d, eps, block)?;
                    if use_graphs {
                        self.launch_rope_batch_pos_ptr(&self.scratch.wkv, &self.freqs_base, 1, d, rd, block, false)?;
                    } else {
                        self.launch_rope_batch(&self.scratch.wkv, &self.freqs_base, 1, d, rd, pos, block, false)?;
                    }
                    {
                        let mut ptr = self.scratch.wkv.handle;
                        let mut tot = (block * d) as u32;
                        let mut args: [*mut c_void; 2] =
                            [&mut ptr as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void];
                        // SAFETY: `wkv` holds `block * d` f32s (`d` divisible by 32).
                        unsafe { self.k.act_quant_fp8_ue8m0.launch((tot / 32, 1, 1), (32, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                    Ok(())
                })?;

                if self.local_heads > 0 {
                    {
                        let ds = self.dspark.as_ref().expect("checked");
                        let layer = &ds.layers[m];
                        let attn_sink = layer.attn_sink.expect("local_heads > 0 implies attn_sink");
                        self.launch_sparse_attn_batch(
                            &ds.mtp_window_kv[m],
                            &self.scratch.wkv,
                            self.scratch.wkv.handle,
                            &attn_sink,
                            0,
                            block,
                            n_slots,
                            block,
                        )?;
                    }
                    let attn_post_slot = ds_graphs.as_mut().map_or(&mut dummy_slot, |g| &mut g.attn_post[m]);
                    run_or_capture_graph(dev, attn_post_slot, use_graphs, || {
                        let layer = &self.dspark.as_ref().expect("checked").layers[m];
                        let wo_a = layer.wo_a.as_ref().expect("local_heads > 0 implies wo_a");
                        let wo_b = layer.wo_b.as_ref().expect("local_heads > 0 implies wo_b");
                        if use_graphs {
                            self.launch_rope_batch_pos_ptr(
                                &self.scratch.attn_o,
                                &self.freqs_base,
                                self.local_heads,
                                d,
                                rd,
                                block,
                                true,
                            )?;
                        } else {
                            self.launch_rope_batch(
                                &self.scratch.attn_o,
                                &self.freqs_base,
                                self.local_heads,
                                d,
                                rd,
                                pos,
                                block,
                                true,
                            )?;
                        }
                        self.launch_grouped_wo_a_batch(wo_a, block)?;
                        self.launch_linear_batch(
                            wo_b,
                            &self.scratch.wo_mid,
                            &attn_out_buf,
                            h,
                            self.local_wo_rows,
                            block,
                            false,
                        )
                    })?;
                }

                if world_size > 1 {
                    if use_mapped_f32 {
                        self.dev.synchronize().map_err(cuda_err)?;
                        let slice = self.reduce_mapped_f32.as_mut().expect("world_size > 1").as_f32_mut(block * h);
                        if self.local_heads == 0 {
                            slice.fill(0.0);
                        }
                        self.comm.allreduce_sum_f32(slice)?;
                    } else {
                        if self.local_heads > 0 {
                            self.download_f32(&self.scratch.attn_out, &mut reduce_host)?;
                        } else {
                            reduce_host.fill(0.0);
                        }
                        self.comm.allreduce_sum_f32(&mut reduce_host)?;
                        self.dev.upload(&self.scratch.attn_out, f32_as_bytes(&reduce_host)).map_err(cuda_err)?;
                    }
                }
                let ds_moe_slot = ds_graphs.as_mut().map_or(&mut dummy_slot, |g| &mut g.moe[m]);
                run_or_capture_graph(dev, ds_moe_slot, use_graphs, || {
                    self.launch_hc_post_batch_to(
                        &attn_out_buf,
                        &self.scratch.streams,
                        &self.scratch.next_streams,
                        block,
                    )?;

                    // 2. FFN / MoE sub-block (128 MTP routed experts with balanced partition + shared expert).
                    let layer = &self.dspark.as_ref().expect("checked").layers[m];
                    self.launch_hc_mixes_batch_from(
                        &self.scratch.next_streams,
                        &layer.hc_ffn_fn,
                        &layer.hc_ffn_base,
                        layer.hc_ffn_scale,
                        &self.scratch.hc_pre_a,
                        block,
                    )?;
                    self.launch_hc_pre_batch_from(&self.scratch.next_streams, &self.scratch.hc_pre_b, block)?;
                    self.launch_rmsnorm_batch(
                        &self.scratch.collapsed,
                        &layer.ffn_norm,
                        &self.scratch.normed,
                        h,
                        eps,
                        block,
                    )?;
                    self.launch_bf16_gemm(
                        &layer.gate_weight,
                        &self.scratch.normed,
                        &self.scratch.gate_logits,
                        self.cfg.dspark_n_routed_experts,
                        h,
                        block,
                        false,
                    )?;
                    {
                        let mut lptr = self.scratch.gate_logits.handle;
                        let mut bptr = layer.gate_bias.handle;
                        let mut iptr = self.scratch.chosen_ids.handle;
                        let mut wptr = self.scratch.chosen_weights.handle;
                        let mut ne = self.cfg.dspark_n_routed_experts as u32;
                        let mut tk = top_k as u32;
                        let mut sf = scoring_code;
                        let mut norm_tk = u32::from(self.cfg.norm_topk_prob);
                        let mut rscale = self.cfg.routed_scaling_factor;
                        let mut args: [*mut c_void; 9] = [
                            &mut lptr as *mut _ as *mut c_void,
                            &mut bptr as *mut _ as *mut c_void,
                            &mut iptr as *mut _ as *mut c_void,
                            &mut wptr as *mut _ as *mut c_void,
                            &mut ne as *mut _ as *mut c_void,
                            &mut tk as *mut _ as *mut c_void,
                            &mut sf as *mut _ as *mut c_void,
                            &mut norm_tk as *mut _ as *mut c_void,
                            &mut rscale as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `gate_logits` holds `[block, dspark_n_routed_experts]`; `chosen_{ids,weights}` hold `[block, top_k]`.
                        unsafe { self.k.router_choose.launch((block as u32, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }

                    let mut limit = self.cfg.swiglu_limit;
                    let mut inter_u = self.routed_local_inter as u32;
                    let mut h_u = h as u32;
                    let mut tk_u = top_k as u32;
                    let mut off_u = mtp_expert_offset as u32;
                    let mut loc_u = mtp_local_experts as u32;
                    let batch_u = block as u32;

                    match &layer.routed {
                        DevRoutedExperts::Mxfp4 {
                            w1_codes_ptrs,
                            w1_scales_ptrs,
                            w2_codes_ptrs,
                            w2_scales_ptrs,
                            w3_codes_ptrs,
                            w3_scales_ptrs,
                            ..
                        } => {
                            self.launch_quantize_fp8_pack(&self.scratch.normed, h, block, true)?;
                            if block > 1 && block * top_k <= MAX_MOE_GROUP_SLOTS {
                                self.launch_mxfp4_moe_grouped(
                                    w1_codes_ptrs,
                                    w1_scales_ptrs,
                                    w2_codes_ptrs,
                                    w2_scales_ptrs,
                                    w3_codes_ptrs,
                                    w3_scales_ptrs,
                                    &moe_out_buf,
                                    block,
                                    top_k,
                                    mtp_expert_offset,
                                    mtp_local_experts,
                                )?;
                            } else {
                                {
                                    let mut p1c = w1_codes_ptrs.handle;
                                    let mut p1s = w1_scales_ptrs.handle;
                                    let mut p3c = w3_codes_ptrs.handle;
                                    let mut p3s = w3_scales_ptrs.handle;
                                    let mut xptr = self.scratch.quant_tmp.handle;
                                    let mut ids = self.scratch.chosen_ids.handle;
                                    let mut wts = self.scratch.chosen_weights.handle;
                                    let mut act = self.scratch.moe_act.handle;
                                    let mut args: [*mut c_void; 13] = [
                                        &mut p1c as *mut _ as *mut c_void,
                                        &mut p1s as *mut _ as *mut c_void,
                                        &mut p3c as *mut _ as *mut c_void,
                                        &mut p3s as *mut _ as *mut c_void,
                                        &mut xptr as *mut _ as *mut c_void,
                                        &mut ids as *mut _ as *mut c_void,
                                        &mut wts as *mut _ as *mut c_void,
                                        &mut act as *mut _ as *mut c_void,
                                        &mut inter_u as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut off_u as *mut _ as *mut c_void,
                                        &mut loc_u as *mut _ as *mut c_void,
                                        &mut limit as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `moe_act` holds `[block, top_k, inter]`, `quant_tmp` holds `[block, h]`.
                                    unsafe {
                                        self.k.mxfp4_gate_up_silu_routed.launch(
                                            (inter_u.div_ceil(4), tk_u, batch_u),
                                            (32, 4, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                                {
                                    let mut act = self.scratch.moe_act.handle;
                                    let mut ids = self.scratch.chosen_ids.handle;
                                    let mut args: [*mut c_void; 5] = [
                                        &mut act as *mut _ as *mut c_void,
                                        &mut ids as *mut _ as *mut c_void,
                                        &mut inter_u as *mut _ as *mut c_void,
                                        &mut off_u as *mut _ as *mut c_void,
                                        &mut loc_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `moe_act` holds `[block, top_k, inter]` f32s (`inter` divisible by 32).
                                    unsafe {
                                        self.k.act_quant_fp8_ue8m0_routed.launch(
                                            (inter_u / 32, tk_u, batch_u),
                                            (32, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                                {
                                    let mut p2c = w2_codes_ptrs.handle;
                                    let mut p2s = w2_scales_ptrs.handle;
                                    let mut act = self.scratch.moe_act.handle;
                                    let mut ids = self.scratch.chosen_ids.handle;
                                    let mut out = moe_out_buf.handle;
                                    let mut args: [*mut c_void; 10] = [
                                        &mut p2c as *mut _ as *mut c_void,
                                        &mut p2s as *mut _ as *mut c_void,
                                        &mut act as *mut _ as *mut c_void,
                                        &mut ids as *mut _ as *mut c_void,
                                        &mut out as *mut _ as *mut c_void,
                                        &mut h_u as *mut _ as *mut c_void,
                                        &mut inter_u as *mut _ as *mut c_void,
                                        &mut tk_u as *mut _ as *mut c_void,
                                        &mut off_u as *mut _ as *mut c_void,
                                        &mut loc_u as *mut _ as *mut c_void,
                                    ];
                                    // SAFETY: `moe_out` holds `[block, h]`, `moe_act` holds `[block, top_k, inter]`.
                                    unsafe {
                                        self.k.mxfp4_down_routed.launch(
                                            (h_u.div_ceil(4), batch_u, 1),
                                            (32, 4, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                            }
                        }
                        DevRoutedExperts::Bf16 { w1_ptrs, w2_ptrs, w3_ptrs, .. } => {
                            {
                                let mut p1 = w1_ptrs.handle;
                                let mut p3 = w3_ptrs.handle;
                                let mut xptr = self.scratch.normed.handle;
                                let mut ids = self.scratch.chosen_ids.handle;
                                let mut wts = self.scratch.chosen_weights.handle;
                                let mut act = self.scratch.moe_act.handle;
                                let mut args: [*mut c_void; 11] = [
                                    &mut p1 as *mut _ as *mut c_void,
                                    &mut p3 as *mut _ as *mut c_void,
                                    &mut xptr as *mut _ as *mut c_void,
                                    &mut ids as *mut _ as *mut c_void,
                                    &mut wts as *mut _ as *mut c_void,
                                    &mut act as *mut _ as *mut c_void,
                                    &mut inter_u as *mut _ as *mut c_void,
                                    &mut h_u as *mut _ as *mut c_void,
                                    &mut off_u as *mut _ as *mut c_void,
                                    &mut loc_u as *mut _ as *mut c_void,
                                    &mut limit as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `moe_act` holds `[block, top_k, inter]`.
                                unsafe {
                                    self.k.bf16_gate_up_silu_routed.launch(
                                        (inter_u.div_ceil(4), tk_u, batch_u),
                                        (32, 4, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }
                            {
                                let mut p2 = w2_ptrs.handle;
                                let mut act = self.scratch.moe_act.handle;
                                let mut ids = self.scratch.chosen_ids.handle;
                                let mut out = moe_out_buf.handle;
                                let mut args: [*mut c_void; 9] = [
                                    &mut p2 as *mut _ as *mut c_void,
                                    &mut act as *mut _ as *mut c_void,
                                    &mut ids as *mut _ as *mut c_void,
                                    &mut out as *mut _ as *mut c_void,
                                    &mut h_u as *mut _ as *mut c_void,
                                    &mut inter_u as *mut _ as *mut c_void,
                                    &mut tk_u as *mut _ as *mut c_void,
                                    &mut off_u as *mut _ as *mut c_void,
                                    &mut loc_u as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `moe_out` holds `[block, h]`.
                                unsafe {
                                    self.k.bf16_down_routed.launch((h_u.div_ceil(4), batch_u, 1), (32, 4, 1), &mut args)
                                }
                                .map_err(cuda_err)?;
                            }
                        }
                    }

                    if self.shared_count > 0 {
                        let sw1 = layer.shared_w1.as_ref().expect("shared_count > 0 implies shared_w1");
                        let sw2 = layer.shared_w2.as_ref().expect("shared_count > 0 implies shared_w2");
                        let sw3 = layer.shared_w3.as_ref().expect("shared_count > 0 implies shared_w3");
                        let mut sh_u = self.shared_count as u32;
                        let mut bu = batch_u;
                        match (sw1, sw3) {
                            (
                                DevLinear::Fp8 { values: w1v, scales: w1s },
                                DevLinear::Fp8 { values: w3v, scales: w3s },
                            ) => {
                                if !matches!(layer.routed, DevRoutedExperts::Mxfp4 { .. }) {
                                    self.launch_quantize_fp8_pack(&self.scratch.normed, h, block, false)?;
                                }
                                let mut v1 = w1v.handle;
                                let mut s1 = w1s.handle;
                                let mut v3 = w3v.handle;
                                let mut s3 = w3s.handle;
                                let mut xe = self.scratch.quant_e4m3.handle;
                                let mut xs = self.scratch.quant_scales.handle;
                                let mut act = self.scratch.moe_act.handle;
                                let mut args: [*mut c_void; 11] = [
                                    &mut v1 as *mut _ as *mut c_void,
                                    &mut s1 as *mut _ as *mut c_void,
                                    &mut v3 as *mut _ as *mut c_void,
                                    &mut s3 as *mut _ as *mut c_void,
                                    &mut xe as *mut _ as *mut c_void,
                                    &mut xs as *mut _ as *mut c_void,
                                    &mut act as *mut _ as *mut c_void,
                                    &mut sh_u as *mut _ as *mut c_void,
                                    &mut h_u as *mut _ as *mut c_void,
                                    &mut bu as *mut _ as *mut c_void,
                                    &mut limit as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `quant_e4m3`/`quant_scales` hold packed FP8 `normed`, `moe_act` holds `[block, shared_count]`.
                                if block <= 8 {
                                    unsafe {
                                        self.k.fp8_tc_gate_up_silu_b8.launch(
                                            (sh_u.div_ceil(16), 1, 1),
                                            (128, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                } else {
                                    unsafe {
                                        self.k.fp8_tc_gate_up_silu_b16.launch(
                                            (sh_u.div_ceil(16), bu.div_ceil(16), 1),
                                            (128, 1, 1),
                                            &mut args,
                                        )
                                    }
                                    .map_err(cuda_err)?;
                                }
                            }
                            _ => {
                                self.launch_linear_batch(
                                    sw1,
                                    &self.scratch.normed,
                                    &self.scratch.moe_g,
                                    self.shared_count,
                                    h,
                                    block,
                                    false,
                                )?;
                                self.launch_linear_batch(
                                    sw3,
                                    &self.scratch.normed,
                                    &self.scratch.moe_u,
                                    self.shared_count,
                                    h,
                                    block,
                                    false,
                                )?;
                                let mut gptr = self.scratch.moe_g.handle;
                                let mut uptr = self.scratch.moe_u.handle;
                                let mut aptr = self.scratch.moe_act.handle;
                                let mut tot = (block * self.shared_count) as u32;
                                let mut sc = 1.0f32;
                                let mut args: [*mut c_void; 6] = [
                                    &mut gptr as *mut _ as *mut c_void,
                                    &mut uptr as *mut _ as *mut c_void,
                                    &mut aptr as *mut _ as *mut c_void,
                                    &mut tot as *mut _ as *mut c_void,
                                    &mut limit as *mut _ as *mut c_void,
                                    &mut sc as *mut _ as *mut c_void,
                                ];
                                // SAFETY: `moe_g`, `moe_u`, and `moe_act` hold at least `block * shared_count` f32s.
                                unsafe {
                                    self.k.silu_mul_clamped_scale.launch(
                                        (tot.div_ceil(256), 1, 1),
                                        (256, 1, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(cuda_err)?;
                            }
                        }
                        self.launch_linear_batch(
                            sw2,
                            &self.scratch.moe_act,
                            &moe_out_buf,
                            h,
                            self.shared_count,
                            block,
                            true,
                        )?;
                    }
                    Ok(())
                })?;
                std::mem::swap(&mut self.scratch.streams, &mut self.scratch.next_streams);

                if world_size > 1 {
                    if use_mapped_f32 {
                        self.dev.synchronize().map_err(cuda_err)?;
                        let slice = self.reduce_mapped_f32.as_mut().expect("world_size > 1").as_f32_mut(block * h);
                        self.comm.allreduce_sum_f32(slice)?;
                    } else {
                        self.download_f32(&self.scratch.moe_out, &mut reduce_host)?;
                        self.comm.allreduce_sum_f32(&mut reduce_host)?;
                        self.dev.upload(&self.scratch.moe_out, f32_as_bytes(&reduce_host)).map_err(cuda_err)?;
                    }
                }
                self.launch_hc_post_batch(&moe_out_buf, block)?;
            }
            Ok(())
        })();
        if let Some(g) = ds_graphs {
            self.dspark_graphs = Some(g);
        }
        ds_loop_res?;

        if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            self.profile.dspark_layers_us += t_mark.elapsed().as_micros() as u64;
            t_mark = Instant::now();
        }
        // Markov head (`forward_head`): batched `lm_head` once, then sequential Markov bias + distributed argmax or sampling.
        let (
            ds_norm,
            ds_draft_logits,
            ds_markov_embed,
            ds_markov_emb_tmp,
            ds_markov_head,
            ds_argmax_pair,
            ds_sample_stats,
        ) = {
            let ds = self.dspark.as_ref().expect("checked");
            (
                ds.norm,
                ds.draft_logits,
                ds.markov_embed,
                ds.markov_emb_tmp,
                ds.markov_head,
                ds.argmax_pair,
                ds.sample_stats,
            )
        };
        self.launch_hc_pre_batch(&self.scratch.hc_pre_a, block)?;
        self.launch_rmsnorm_batch(&self.scratch.collapsed, &ds_norm, &self.scratch.normed, h, eps, block)?;
        if let Some(head) = &self.head {
            self.launch_bf16_gemm(head, &self.scratch.normed, &ds_draft_logits, self.vocab_count, h, block, false)?;
        }

        let keep = max_drafts.min(block);
        let mrank = self.cfg.dspark_markov_rank;
        let mut drafts = Vec::with_capacity(keep);
        let mut prev_tok = last_token;
        let mut triple_host = [0.0f32; 3];
        let mut all_triples = vec![0.0f32; world_size * 3];
        let mut all_g5 = vec![0.0f32; world_size * 5];
        let mut max_q = Vec::with_capacity(if sampled.is_some() { keep } else { 0 });
        let mut sum_q = Vec::with_capacity(if sampled.is_some() { keep } else { 0 });
        let mut prob_q = Vec::with_capacity(if sampled.is_some() { keep } else { 0 });
        let stop_ratio =
            if sampled.is_some() { self.dspark_stop_ratio_sampled } else { self.dspark_stop_ratio_greedy } as f64;
        let mut surv_prob = 1.0f64;
        let mut expected_toks = 1.0f64;

        for b in 0..keep {
            {
                let mut tptr = ds_markov_embed.handle;
                let mut optr = ds_markov_emb_tmp.handle;
                let mut tid = prev_tok;
                let mut dim = mrank as u32;
                let mut args: [*mut c_void; 4] = [
                    &mut tptr as *mut _ as *mut c_void,
                    &mut optr as *mut _ as *mut c_void,
                    &mut tid as *mut _ as *mut c_void,
                    &mut dim as *mut _ as *mut c_void,
                ];
                // SAFETY: `prev_tok < vocab_size`, `markov_emb_tmp` holds `mrank` f32s.
                unsafe { self.k.bf16_embed_row.launch((dim.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            let logits_b = Buffer {
                handle: ds_draft_logits.handle + (b * self.vocab_count * 4) as u64,
                bytes: self.vocab_count * 4,
            };
            if let Some(mh) = &ds_markov_head {
                self.launch_bf16_matvec(mh, &ds_markov_emb_tmp, &logits_b, self.vocab_count, mrank, true)?;
            }

            let (next_tok, slot_conf, sampled_entry) = if let Some((temp, base_seed)) = sampled {
                // Single-round Gumbel-Max draw + exact softmax stats (60 bytes inline RDMA for 3 ranks).
                let mut local6 = [f32::MIN, 0.0f32, f32::MIN, 0.0f32, 0.0f32, 0.0f32];
                if self.vocab_count > 0 {
                    let mut lptr = logits_b.handle;
                    let mut dptr = 0u64;
                    let mut sptr = ds_sample_stats.handle;
                    let mut nu = self.vocab_count as u32;
                    let mut vs = self.vocab_start as u32;
                    let mut inv_t = 1.0f32 / temp;
                    let mut sb = base_seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let mut ss = 0u64;
                    let mut args: [*mut c_void; 8] = [
                        &mut lptr as *mut _ as *mut c_void,
                        &mut dptr as *mut _ as *mut c_void,
                        &mut sptr as *mut _ as *mut c_void,
                        &mut nu as *mut _ as *mut c_void,
                        &mut vs as *mut _ as *mut c_void,
                        &mut inv_t as *mut _ as *mut c_void,
                        &mut sb as *mut _ as *mut c_void,
                        &mut ss as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `logits_b` holds `vocab_count` f32s; `sample_stats` holds at least 6 f32s.
                    unsafe { self.k.gumbel_softmax_batch.launch((1, 1, 1), (256, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                    self.download_f32(&ds_sample_stats, &mut local6)?;
                }
                if world_size > 1 {
                    all_g5.fill(0.0);
                    all_g5[5 * rank..5 * rank + 5].copy_from_slice(&local6[..5]);
                    self.comm.allreduce_sum_f32(&mut all_g5)?;
                } else {
                    all_g5[..5].copy_from_slice(&local6[..5]);
                }
                let inv_t_f64 = 1.0 / (temp as f64);
                let mut mq = f32::NEG_INFINITY;
                let mut best_g = f32::NEG_INFINITY;
                let mut best_tok = 0u32;
                let mut best_logit = 0.0f32;
                let mut has_g = false;
                for r in 0..world_size {
                    let base = 5 * r;
                    let rm = all_g5[base];
                    let rs = all_g5[base + 1];
                    if rs > 0.0 {
                        if rm > mq {
                            mq = rm;
                        }
                        let rg = all_g5[base + 2];
                        let rtok = all_g5[base + 3] as u32;
                        if !has_g || rg > best_g || (rg == best_g && rtok < best_tok) {
                            best_g = rg;
                            best_tok = rtok;
                            best_logit = all_g5[base + 4];
                            has_g = true;
                        }
                    }
                }
                let mut zq = 0.0f64;
                if mq.is_finite() {
                    for r in 0..world_size {
                        let base = 5 * r;
                        let rs = all_g5[base + 1];
                        if rs > 0.0 {
                            zq += (rs as f64) * (((all_g5[base] - mq) as f64) * inv_t_f64).exp();
                        }
                    }
                }
                let prob =
                    if mq.is_finite() && zq > 0.0 { (((best_logit - mq) as f64) * inv_t_f64).exp() / zq } else { 1.0 };
                (best_tok, prob, Some((mq, zq, prob)))
            } else {
                let (local_val, local_id, local_sec) = if ds_markov_head.is_some() {
                    {
                        let mut lptr = logits_b.handle;
                        let mut pptr = ds_argmax_pair.handle;
                        let mut nu = self.vocab_count as u32;
                        let mut vs = self.vocab_start as u32;
                        let mut args: [*mut c_void; 4] = [
                            &mut lptr as *mut _ as *mut c_void,
                            &mut pptr as *mut _ as *mut c_void,
                            &mut nu as *mut _ as *mut c_void,
                            &mut vs as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `logits_b` holds `vocab_count` f32s; `argmax_pair` holds at least 3 f32s.
                        unsafe { self.k.argmax_f32_top2.launch((1, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                    self.download_f32(&ds_argmax_pair, &mut triple_host)?;
                    (triple_host[0], triple_host[1] as u32, triple_host[2])
                } else {
                    (f32::NEG_INFINITY, 0u32, f32::NEG_INFINITY)
                };

                let (best_id, margin) = if world_size > 1 {
                    all_triples.fill(0.0);
                    all_triples[3 * rank] = local_val;
                    all_triples[3 * rank + 1] = local_id as f32;
                    all_triples[3 * rank + 2] = local_sec;
                    self.comm.allreduce_sum_f32(&mut all_triples)?;
                    let mut best_v = f32::NEG_INFINITY;
                    let mut best_id = 0u32;
                    let mut sec_v = f32::NEG_INFINITY;
                    let mut has_any = false;
                    for r in 0..world_size {
                        let v = all_triples[3 * r];
                        let id = all_triples[3 * r + 1] as u32;
                        let sv = all_triples[3 * r + 2];
                        if !v.is_finite() {
                            continue;
                        }
                        if !has_any {
                            best_v = v;
                            best_id = id;
                            sec_v = sv;
                            has_any = true;
                        } else if v > best_v || (v == best_v && id > best_id) {
                            sec_v = sv.max(best_v);
                            best_v = v;
                            best_id = id;
                        } else {
                            sec_v = sec_v.max(v);
                        }
                    }
                    let m = if best_v.is_finite() && sec_v.is_finite() { (best_v - sec_v).max(0.0) } else { 10.0 };
                    (best_id, m)
                } else {
                    let m = if local_val.is_finite() && local_sec.is_finite() {
                        (local_val - local_sec).max(0.0)
                    } else {
                        10.0
                    };
                    (local_id, m)
                };
                // Upper-bound top-1 softmax probability `1 / (1 + exp(-margin))`.
                let p_est = 1.0 / (1.0 + (-(margin as f64)).exp());
                (best_id, p_est, None)
            };

            // Optional optimal-stopping truncation: drop slot `b >= 1` when its cumulative
            // survival probability falls below the marginal-verify cost break-even rate.
            surv_prob *= slot_conf;
            if stop_ratio > 0.0 && b >= 1 {
                let threshold = expected_toks / ((1.0 / stop_ratio) + (b as f64));
                if surv_prob < threshold {
                    break;
                }
            }
            expected_toks += surv_prob;
            if let Some((mq, zq, prob)) = sampled_entry {
                max_q.push(mq);
                sum_q.push(zq);
                prob_q.push(prob);
            }
            drafts.push(next_tok);
            prev_tok = next_tok;
        }
        if let Some((temp, _)) = sampled {
            if let Some(ds) = self.dspark.as_mut() {
                ds.sampled_drafts =
                    Some(SampledDraftGpu { draft_ids: drafts.clone(), temperature: temp, max_q, sum_q, prob_q });
            }
        }
        if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            self.profile.dspark_head_us += t_mark.elapsed().as_micros() as u64;
        }
        Ok(drafts)
    }

    pub fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_tokens called with empty slice".into()));
        }
        let max_verify = self.dspark.as_ref().map_or(0, |ds| ds.verify_batch_cap);
        if self.dspark.is_none() || tokens.len() > max_verify {
            let mut out = Vec::with_capacity(tokens.len());
            for &tok in tokens {
                out.push(self.step(tok)?);
            }
            return Ok(out);
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = None;
        }
        let base_pos = self.pos;
        let out = self.prefill_batch_inner(tokens, None, LogitsMode::All, false, true, &[])?;
        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = Some(PendingVerifyGpu { base_pos, batch_len: tokens.len() });
        }
        Ok(out)
    }

    /// Fast greedy verification: computes `lm_head` and lowest-id GPU argmax per token, then merges
    /// `(best_val, best_id)` across ranks with a `world_size * batch * 8`-byte AllReduce (144 bytes
    /// for 3 ranks x 6 tokens instead of 3+ MiB of full vocabulary logits).
    pub fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_tokens_greedy called with empty slice".into()));
        }
        let max_verify = self.dspark.as_ref().map_or(0, |ds| ds.verify_batch_cap);
        if self.dspark.is_none() || tokens.len() > max_verify {
            let logits = self.verify_tokens(tokens)?;
            return Ok(logits
                .iter()
                .map(|row| {
                    let mut best = 0usize;
                    for (i, &v) in row.iter().enumerate() {
                        if v > row[best] {
                            best = i;
                        }
                    }
                    best as u32
                })
                .collect());
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = None;
        }
        let base_pos = self.pos;
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let world_size = self.comm.world_size();
        let rank = self.comm.rank();

        self.prefill_batch_inner(tokens, None, LogitsMode::None, false, true, &[])?;

        let prof = self.profile.enabled;
        let t_head = if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            Instant::now()
        } else {
            Instant::now()
        };

        let (ds_verify_logits, ds_argmax_pair) = {
            let ds = self.dspark.as_ref().expect("checked");
            (ds.verify_logits, ds.argmax_pair)
        };
        self.launch_hc_pre_batch(&self.scratch.hc_pre_a, batch)?;
        self.launch_rmsnorm_batch(&self.scratch.collapsed, &self.norm, &self.scratch.normed, h, eps, batch)?;

        let mut local_pairs = vec![0.0f32; batch * 2];
        if let Some(head) = &self.head {
            self.launch_bf16_gemm(head, &self.scratch.normed, &ds_verify_logits, self.vocab_count, h, batch, false)?;
            let mut lptr = ds_verify_logits.handle;
            let mut pptr = ds_argmax_pair.handle;
            let mut nu = self.vocab_count as u32;
            let mut vsu = self.vocab_start as u32;
            let mut args: [*mut c_void; 4] = [
                &mut lptr as *mut _ as *mut c_void,
                &mut pptr as *mut _ as *mut c_void,
                &mut nu as *mut _ as *mut c_void,
                &mut vsu as *mut _ as *mut c_void,
            ];
            // SAFETY: `ds_verify_logits` holds `[batch, vocab_count]`; `ds_argmax_pair` holds `[batch, 2]` f32s.
            unsafe { self.k.argmax_f32_batch_low_tie.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
            self.download_f32(&ds_argmax_pair, &mut local_pairs)?;
        } else {
            for t in 0..batch {
                local_pairs[t * 2] = f32::NEG_INFINITY;
                local_pairs[t * 2 + 1] = 0.0;
            }
        }

        let picks = if world_size > 1 {
            let mut gather = vec![0.0f32; world_size * batch * 2];
            gather[rank * batch * 2..(rank + 1) * batch * 2].copy_from_slice(&local_pairs);
            self.comm.allreduce_sum_f32(&mut gather)?;
            let mut out = Vec::with_capacity(batch);
            for t in 0..batch {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_id = 0u32;
                let mut has_any = false;
                for r in 0..world_size {
                    let base = (r * batch + t) * 2;
                    let rv = gather[base];
                    let rid = gather[base + 1] as u32;
                    if !has_any || rv > best_v || (rv == best_v && rid < best_id) {
                        best_v = rv;
                        best_id = rid;
                        has_any = true;
                    }
                }
                out.push(best_id);
            }
            out
        } else {
            (0..batch).map(|t| local_pairs[t * 2 + 1] as u32).collect()
        };

        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = Some(PendingVerifyGpu { base_pos, batch_len: batch });
        }
        if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            self.profile.verify_head_sample_us += t_head.elapsed().as_micros() as u64;
            self.profile.maybe_report(rank);
        }
        Ok(picks)
    }

    /// Bit-exact GPU near-best candidate verification for filtered sampling (`top_p < 1`,
    /// `top_k > 0`, `presence_penalty == 0`): computes sharded `lm_head` on GPU, exchanges global
    /// row maxima in one tiny AllReduce, filters each shard on GPU to `logit >= best_v - delta`,
    /// and gathers only the surviving `(token_id, logit)` pairs across ranks instead of 3+ MiB of
    /// full vocabulary logits. Falls back per-row if any shard overflows `NEAR_LOGITS_CAP`.
    #[allow(clippy::type_complexity)]
    pub fn verify_tokens_near(
        &mut self,
        tokens: &[u32],
        delta: f32,
    ) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_tokens_near called with empty slice".into()));
        }
        if !(delta >= 0.0 && delta.is_finite()) {
            return Ok(None);
        }
        let max_verify = self.dspark.as_ref().map_or(0, |ds| ds.verify_batch_cap);
        if self.dspark.is_none() || tokens.len() > max_verify {
            return Ok(None);
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = None;
        }
        let base_pos = self.pos;
        let batch = tokens.len();
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let world_size = self.comm.world_size();
        let rank = self.comm.rank();

        self.prefill_batch_inner(tokens, None, LogitsMode::None, false, true, &[])?;

        let prof = self.profile.enabled;
        let t_head = if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            Instant::now()
        } else {
            Instant::now()
        };

        let (ds_verify_logits, ds_argmax_pair, ds_near_best_v, ds_near_pairs, ds_near_counts) = {
            let ds = self.dspark.as_ref().expect("checked");
            (ds.verify_logits, ds.argmax_pair, ds.near_best_v, ds.near_pairs, ds.near_counts)
        };
        self.launch_hc_pre_batch(&self.scratch.hc_pre_a, batch)?;
        self.launch_rmsnorm_batch(&self.scratch.collapsed, &self.norm, &self.scratch.normed, h, eps, batch)?;

        let mut local_pairs = vec![0.0f32; batch * 2];
        if let Some(head) = &self.head {
            self.launch_bf16_gemm(head, &self.scratch.normed, &ds_verify_logits, self.vocab_count, h, batch, false)?;
            let mut lptr = ds_verify_logits.handle;
            let mut pptr = ds_argmax_pair.handle;
            let mut nu = self.vocab_count as u32;
            let mut vsu = self.vocab_start as u32;
            let mut args: [*mut c_void; 4] = [
                &mut lptr as *mut _ as *mut c_void,
                &mut pptr as *mut _ as *mut c_void,
                &mut nu as *mut _ as *mut c_void,
                &mut vsu as *mut _ as *mut c_void,
            ];
            // SAFETY: `ds_verify_logits` holds `[batch, vocab_count]`; `ds_argmax_pair` holds `[batch, 2]` f32s.
            unsafe { self.k.argmax_f32_batch_low_tie.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
            self.download_f32(&ds_argmax_pair, &mut local_pairs)?;
        } else {
            for t in 0..batch {
                local_pairs[t * 2] = f32::NEG_INFINITY;
                local_pairs[t * 2 + 1] = 0.0;
            }
        }

        let mut best_v = vec![f32::NEG_INFINITY; batch];
        if world_size > 1 {
            let mut gather = vec![0.0f32; world_size * batch * 2];
            gather[rank * batch * 2..(rank + 1) * batch * 2].copy_from_slice(&local_pairs);
            self.comm.allreduce_sum_f32(&mut gather)?;
            for (t, bv) in best_v.iter_mut().enumerate().take(batch) {
                let mut m = f32::NEG_INFINITY;
                for r in 0..world_size {
                    let rv = gather[(r * batch + t) * 2];
                    if rv > m {
                        m = rv;
                    }
                }
                *bv = m;
            }
        } else {
            for t in 0..batch {
                best_v[t] = local_pairs[t * 2];
            }
        }

        let mut local_counts = vec![0u32; batch];
        if self.vocab_count > 0 {
            self.dev.upload(&ds_near_best_v, f32_as_bytes(&best_v)).map_err(cuda_err)?;
            self.dev.upload(&ds_near_counts, u32_as_bytes(&local_counts)).map_err(cuda_err)?;
            let mut lptr = ds_verify_logits.handle;
            let mut bptr = ds_near_best_v.handle;
            let mut pptr = ds_near_pairs.handle;
            let mut cptr = ds_near_counts.handle;
            let mut bu = batch as u32;
            let mut vc = self.vocab_count as u32;
            let mut vs = self.vocab_start as u32;
            let mut dlt = delta;
            let mut cap = NEAR_LOGITS_CAP as u32;
            let mut args: [*mut c_void; 9] = [
                &mut lptr as *mut _ as *mut c_void,
                &mut bptr as *mut _ as *mut c_void,
                &mut pptr as *mut _ as *mut c_void,
                &mut cptr as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
                &mut vc as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
                &mut dlt as *mut _ as *mut c_void,
                &mut cap as *mut _ as *mut c_void,
            ];
            // SAFETY: `ds_near_pairs` holds `[batch, NEAR_LOGITS_CAP]` uint2s; `ds_near_counts`/`ds_near_best_v` hold `batch`.
            unsafe { self.k.filter_near_logits.launch((64, bu, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
            let mut cnt_bytes = vec![0u8; batch * 4];
            self.dev.download(&ds_near_counts, &mut cnt_bytes).map_err(cuda_err)?;
            for (t, c) in local_counts.iter_mut().enumerate().take(batch) {
                *c = u32::from_le_bytes(cnt_bytes[t * 4..(t + 1) * 4].try_into().expect("4 bytes"));
            }
        }

        // Exchange per-rank candidate counts (<= `NEAR_LOGITS_CAP + 1` clamped so exact in f32).
        let mut all_counts = vec![0usize; world_size * batch];
        if world_size > 1 {
            let mut cf = vec![0.0f32; world_size * batch];
            for t in 0..batch {
                cf[rank * batch + t] = local_counts[t].min((NEAR_LOGITS_CAP + 1) as u32) as f32;
            }
            self.comm.allreduce_sum_f32(&mut cf)?;
            for (dst, &v) in all_counts.iter_mut().zip(&cf) {
                *dst = v as usize;
            }
        } else {
            for t in 0..batch {
                all_counts[t] = (local_counts[t] as usize).min(NEAR_LOGITS_CAP + 1);
            }
        }

        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); batch];
        let mut overflow = vec![false; batch];
        for t in 0..batch {
            if !best_v[t].is_finite() || (0..world_size).any(|r| all_counts[r * batch + t] > NEAR_LOGITS_CAP) {
                overflow[t] = true;
            }
        }

        // Download local non-overflow surviving pairs from GPU.
        let mut local_packed: Vec<u32> = Vec::new();
        for (t, &is_ov) in overflow.iter().enumerate().take(batch) {
            if is_ov {
                continue;
            }
            let cnt = all_counts[rank * batch + t];
            if cnt == 0 {
                continue;
            }
            let mut raw = vec![0u8; cnt * 8];
            self.dev.download_offset(&ds_near_pairs, t * NEAR_LOGITS_CAP * 8, &mut raw).map_err(cuda_err)?;
            local_packed.reserve(cnt * 2);
            for &chunk in raw.as_chunks::<4>().0 {
                local_packed.push(u32::from_le_bytes(chunk));
            }
        }

        // Gather non-overflow candidates from all ranks.
        for r in 0..world_size {
            let total_r: usize = (0..batch).filter(|&t| !overflow[t]).map(|t| all_counts[r * batch + t]).sum();
            if total_r == 0 {
                continue;
            }
            let mut buf = if r == rank { local_packed.clone() } else { vec![0u32; total_r * 2] };
            if world_size > 1 {
                self.comm.broadcast_u32(r, &mut buf)?;
            }
            let mut off = 0usize;
            for (t, &is_ov) in overflow.iter().enumerate().take(batch) {
                if is_ov {
                    continue;
                }
                let cnt = all_counts[r * batch + t];
                if cnt == 0 {
                    continue;
                }
                rows[t].reserve(cnt);
                for i in 0..cnt {
                    let tid = buf[off + i * 2];
                    let val = f32::from_bits(buf[off + i * 2 + 1]);
                    rows[t].push((tid, val));
                }
                off += cnt * 2;
            }
        }

        // Per-row exact fallback if any shard overflowed `NEAR_LOGITS_CAP` or hit NaN/Inf.
        for (t, &is_ov) in overflow.iter().enumerate().take(batch) {
            if !is_ov {
                continue;
            }
            rows[t].reserve(self.cfg.vocab_size);
            for r in 0..world_size {
                let (v_start, v_cnt) = balanced_partition(self.cfg.vocab_size, r, world_size);
                if v_cnt == 0 {
                    continue;
                }
                let mut bits = vec![0u32; v_cnt];
                if r == rank {
                    let mut raw = vec![0u8; v_cnt * 4];
                    self.dev
                        .download_offset(&ds_verify_logits, t * self.vocab_count * 4, &mut raw)
                        .map_err(cuda_err)?;
                    for (dst, &chunk) in bits.iter_mut().zip(raw.as_chunks::<4>().0) {
                        *dst = u32::from_le_bytes(chunk);
                    }
                }
                if world_size > 1 {
                    self.comm.broadcast_u32(r, &mut bits)?;
                }
                for (i, b) in bits.into_iter().enumerate() {
                    rows[t].push(((v_start + i) as u32, f32::from_bits(b)));
                }
            }
        }

        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = Some(PendingVerifyGpu { base_pos, batch_len: batch });
        }
        if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            self.profile.verify_head_sample_us += t_head.elapsed().as_micros() as u64;
            self.profile.maybe_report(rank);
        }
        Ok(Some(rows))
    }

    /// Fast distributed lossless speculative rejection sampling for `temperature > 0`
    /// (`top_p == 1`, `top_k == 0`, `presence_penalty == 0`): computes sharded `lm_head` on GPU,
    /// exchanges `world_size * batch * 12` bytes of softmax stats (216 bytes for 3 ranks x 6 tokens
    /// instead of 3.1 MiB of logits), runs exact `min(1, p(d)/q(d))` acceptance, and draws any
    /// residual `norm(max(0, p - q))` or bonus token directly on the winning vocab shard.
    pub fn verify_tokens_sampled(
        &mut self,
        tokens: &[u32],
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_tokens_sampled called with empty slice".into()));
        }
        if !(temperature > 0.0 && temperature.is_finite()) {
            return Err(ModelError::Format(format!(
                "verify_tokens_sampled requires temperature > 0, got {temperature}"
            )));
        }
        let max_verify = (self.cfg.dspark_block_size + 1).min(self.max_prefill_batch);
        if self.dspark.is_none() || tokens.len() > max_verify {
            return Err(ModelError::Format(
                "verify_tokens_sampled requires active DSpark buffers and tokens.len() <= block + 1".into(),
            ));
        }
        let cache = self.dspark.as_mut().and_then(|ds| ds.sampled_drafts.take()).ok_or_else(|| {
            ModelError::Format("verify_tokens_sampled called without preceding dspark_draft_sampled".into())
        })?;
        if tokens.len() != 1 + cache.draft_ids.len()
            || tokens[1..] != cache.draft_ids[..]
            || cache.temperature != temperature
        {
            return Err(ModelError::Format(
                "verify_tokens_sampled tokens or temperature do not match dspark_draft_sampled".into(),
            ));
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = None;
        }
        let base_pos = self.pos;
        let batch = tokens.len();
        let k = cache.draft_ids.len();
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let world_size = self.comm.world_size();
        let rank = self.comm.rank();
        let inv_t_f32 = 1.0f32 / temperature;
        let inv_t_f64 = 1.0 / (temperature as f64);

        self.prefill_batch_inner(tokens, None, LogitsMode::None, false, true, &[])?;

        let prof = self.profile.enabled;
        let t_head = if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            Instant::now()
        } else {
            Instant::now()
        };

        let (ds_verify_logits, ds_draft_logits, ds_sample_stats, ds_draft_ids_u32, ds_argmax_pair) = {
            let ds = self.dspark.as_ref().expect("checked");
            (ds.verify_logits, ds.draft_logits, ds.sample_stats, ds.draft_ids_u32, ds.argmax_pair)
        };
        self.launch_hc_pre_batch(&self.scratch.hc_pre_a, batch)?;
        self.launch_rmsnorm_batch(&self.scratch.collapsed, &self.norm, &self.scratch.normed, h, eps, batch)?;

        let mut local_stats = vec![0.0f32; batch * 6];
        if let Some(head) = &self.head {
            self.launch_bf16_gemm(head, &self.scratch.normed, &ds_verify_logits, self.vocab_count, h, batch, false)?;
            let mut draft_padded = vec![0u32; batch];
            draft_padded[..k].copy_from_slice(&cache.draft_ids);
            self.dev.upload(&ds_draft_ids_u32, u32_as_bytes(&draft_padded)).map_err(cuda_err)?;
            let mut lptr = ds_verify_logits.handle;
            let mut dptr = ds_draft_ids_u32.handle;
            let mut sptr = ds_sample_stats.handle;
            let mut nu = self.vocab_count as u32;
            let mut vs = self.vocab_start as u32;
            let mut inv_t = inv_t_f32;
            let mut sb = seed.wrapping_add(0xD6E8_FEB8_6659_FD93);
            let mut ss = 0xD6E8_FEB8_6659_FD93u64;
            let mut args: [*mut c_void; 8] = [
                &mut lptr as *mut _ as *mut c_void,
                &mut dptr as *mut _ as *mut c_void,
                &mut sptr as *mut _ as *mut c_void,
                &mut nu as *mut _ as *mut c_void,
                &mut vs as *mut _ as *mut c_void,
                &mut inv_t as *mut _ as *mut c_void,
                &mut sb as *mut _ as *mut c_void,
                &mut ss as *mut _ as *mut c_void,
            ];
            // SAFETY: `verify_logits` holds `[batch, vocab_count]`, `draft_ids_u32` holds `batch`, `sample_stats` holds `batch * 6`.
            unsafe { self.k.gumbel_softmax_batch.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
            self.download_f32(&ds_sample_stats, &mut local_stats)?;
        } else {
            for t in 0..batch {
                local_stats[t * 6] = f32::MIN;
                local_stats[t * 6 + 1] = 0.0;
                local_stats[t * 6 + 2] = f32::MIN;
                local_stats[t * 6 + 3] = 0.0;
                local_stats[t * 6 + 4] = 0.0;
                local_stats[t * 6 + 5] = 0.0;
            }
        }

        let gather = if world_size > 1 {
            let mut g = vec![0.0f32; world_size * batch * 6];
            g[rank * batch * 6..(rank + 1) * batch * 6].copy_from_slice(&local_stats);
            self.comm.allreduce_sum_f32(&mut g)?;
            g
        } else {
            local_stats
        };

        let mut p_max = vec![f32::NEG_INFINITY; batch];
        let mut p_sum = vec![0.0f64; batch];
        let mut p_pick = vec![0u32; batch];
        let mut p_prob = vec![0.0f64; k];
        for t in 0..batch {
            let mut gm = f32::NEG_INFINITY;
            let mut best_g = f32::NEG_INFINITY;
            let mut best_tok = 0u32;
            let mut has_g = false;
            for r in 0..world_size {
                let base = (r * batch + t) * 6;
                if gather[base + 1] > 0.0 {
                    if gather[base] > gm {
                        gm = gather[base];
                    }
                    let rg = gather[base + 2];
                    let rtok = gather[base + 3] as u32;
                    if !has_g || rg > best_g || (rg == best_g && rtok < best_tok) {
                        best_g = rg;
                        best_tok = rtok;
                        has_g = true;
                    }
                }
            }
            let mut gz = 0.0f64;
            if gm.is_finite() {
                for r in 0..world_size {
                    let base = (r * batch + t) * 6;
                    let s = gather[base + 1];
                    if s > 0.0 {
                        gz += (s as f64) * (((gather[base] - gm) as f64) * inv_t_f64).exp();
                    }
                }
            }
            p_max[t] = gm;
            p_sum[t] = gz;
            p_pick[t] = best_tok;
            if t < k && gm.is_finite() && gz > 0.0 {
                let owner = self.vocab_owner_rank(cache.draft_ids[t]);
                let dlogit = gather[(owner * batch + t) * 6 + 5];
                p_prob[t] = (((dlogit - gm) as f64) * inv_t_f64).exp() / gz;
            }
        }

        let mut emitted = Vec::with_capacity(batch);
        let mut rejected_at: Option<usize> = None;
        let mut acc_rng = seed;
        for (i, &p) in p_prob.iter().enumerate().take(k) {
            let u_acc = splitmix64_next(&mut acc_rng);
            if cache.prob_q[i] > 0.0 && u_acc * cache.prob_q[i] <= p {
                emitted.push(cache.draft_ids[i]);
            } else {
                rejected_at = Some(i);
                break;
            }
        }

        let final_tok = if let Some(r_idx) = rejected_at {
            // Single-round distributed Gumbel-Max residual draw (24 bytes inline RDMA for 3 ranks).
            let p_row = Buffer {
                handle: ds_verify_logits.handle + (r_idx * self.vocab_count * 4) as u64,
                bytes: self.vocab_count * 4,
            };
            let q_row = Buffer {
                handle: ds_draft_logits.handle + (r_idx * self.vocab_count * 4) as u64,
                bytes: self.vocab_count * 4,
            };
            let p_inv_z = if p_sum[r_idx] > 0.0 { (1.0 / p_sum[r_idx]) as f32 } else { 0.0f32 };
            let q_inv_z = if cache.sum_q[r_idx] > 0.0 { (1.0 / cache.sum_q[r_idx]) as f32 } else { 0.0f32 };
            let mut local_pair = [-1.0e38f32, 0.0f32];
            if self.vocab_count > 0 && p_inv_z > 0.0 && q_inv_z > 0.0 {
                let mut pptr = p_row.handle;
                let mut qptr = q_row.handle;
                let mut optr = ds_argmax_pair.handle;
                let mut nu = self.vocab_count as u32;
                let mut vs = self.vocab_start as u32;
                let mut pm = p_max[r_idx];
                let mut pinv = p_inv_z;
                let mut qm = cache.max_q[r_idx];
                let mut qinv = q_inv_z;
                let mut inv_t = inv_t_f32;
                let mut res_seed = seed.wrapping_add(((r_idx + 1) as u64).wrapping_mul(0xA076_1D64_78BD_642F));
                let mut args: [*mut c_void; 11] = [
                    &mut pptr as *mut _ as *mut c_void,
                    &mut qptr as *mut _ as *mut c_void,
                    &mut optr as *mut _ as *mut c_void,
                    &mut nu as *mut _ as *mut c_void,
                    &mut vs as *mut _ as *mut c_void,
                    &mut pm as *mut _ as *mut c_void,
                    &mut pinv as *mut _ as *mut c_void,
                    &mut qm as *mut _ as *mut c_void,
                    &mut qinv as *mut _ as *mut c_void,
                    &mut inv_t as *mut _ as *mut c_void,
                    &mut res_seed as *mut _ as *mut c_void,
                ];
                // SAFETY: `p_row` and `q_row` hold `vocab_count` f32s; `argmax_pair` holds 2 f32s.
                unsafe { self.k.gumbel_residual_sample.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
                self.download_f32(&ds_argmax_pair, &mut local_pair)?;
            }
            let res_pairs = if world_size > 1 {
                let mut v = vec![0.0f32; world_size * 2];
                v[2 * rank] = local_pair[0];
                v[2 * rank + 1] = local_pair[1];
                self.comm.allreduce_sum_f32(&mut v)?;
                v
            } else {
                local_pair.to_vec()
            };
            let mut best_sc = -1.0e37f32;
            let mut best_tok = p_pick[r_idx];
            let mut has_res = false;
            for r in 0..world_size {
                let sc = res_pairs[2 * r];
                let tok = res_pairs[2 * r + 1] as u32;
                if sc > -1.0e37f32 && (!has_res || sc > best_sc || (sc == best_sc && tok < best_tok)) {
                    best_sc = sc;
                    best_tok = tok;
                    has_res = true;
                }
            }
            best_tok
        } else {
            // All drafts accepted: bonus token already sampled in the single AllReduce above!
            p_pick[k]
        };
        emitted.push(final_tok);

        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = Some(PendingVerifyGpu { base_pos, batch_len: batch });
        }
        if prof {
            self.dev.synchronize().map_err(cuda_err)?;
            self.profile.verify_head_sample_us += t_head.elapsed().as_micros() as u64;
            self.profile.maybe_report(rank);
        }
        Ok(emitted)
    }

    pub fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        let pending = self
            .dspark
            .as_mut()
            .and_then(|ds| ds.pending_verify.take())
            .ok_or_else(|| ModelError::Format("commit_verified called without pending verify_tokens".into()))?;
        if keep == 0 || keep > pending.batch_len {
            return Err(ModelError::Format(format!(
                "commit_verified keep {keep} out of range 1..={}",
                pending.batch_len
            )));
        }
        let d = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        if keep < pending.batch_len {
            let ds = self.dspark.as_ref().expect("checked");
            // Restore overwritten `window_kv` slots in reverse order so even wrapping restores cleanly.
            for l in 0..self.cfg.num_hidden_layers {
                for t in (keep..pending.batch_len).rev() {
                    let win_slot = (pending.base_pos + t) % win;
                    self.dev
                        .copy_dto_d(&self.window_kv[l], win_slot * d * 4, &ds.verify_win_backup[l], t * d * 4, d * 4)
                        .map_err(cuda_err)?;
                }
            }
            // Restore each `kv_source` compressor state to post-step `keep - 1`.
            for &l in &self.cfg.kv_source_layer_ids {
                if let Some(comp_w) = &self.layers[l].compressor {
                    let bytes = comp_w.ratio * d * 4;
                    let src_off = (keep - 1) * bytes;
                    self.dev
                        .copy_dto_d(&comp_w.kv_state, 0, &ds.verify_comp_kv_backup[&l], src_off, bytes)
                        .map_err(cuda_err)?;
                    self.dev
                        .copy_dto_d(&comp_w.score_state, 0, &ds.verify_comp_score_backup[&l], src_off, bytes)
                        .map_err(cuda_err)?;
                }
            }
            self.pos = pending.base_pos + keep;
            if self.engram_layout.is_some() {
                self.history.truncate(self.pos);
            }
        }
        // Seed `mtp_window_kv` for the committed `[base_pos .. base_pos + keep)` tokens using GPU `main_hidden`.
        self.seed_mtp_kv_batch(pending.base_pos, keep)?;
        Ok(())
    }
}

impl DeepseekV41Model for DeepseekV41Cuda<'_, '_> {
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    fn capacity(&self) -> usize {
        self.max_seq
    }

    fn next_position(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.history.clear();
        self.pending_engram_prefetch = None;
        let d = self.cfg.head_dim;
        for layer in &self.layers {
            if let Some(c) = &layer.compressor {
                let zeros = vec![0u8; c.ratio * d * 4];
                let neg_inf = vec![f32::NEG_INFINITY; c.ratio * d];
                let _ = self.dev.upload(&c.kv_state, &zeros);
                let _ = self.dev.upload(&c.score_state, f32_as_bytes(&neg_inf));
            }
        }
        let win_zeros = vec![0u8; self.cfg.sliding_window * d * 4];
        for w in &self.window_kv {
            let _ = self.dev.upload(w, &win_zeros);
        }
        if let Some(ds) = self.dspark.as_mut() {
            ds.pending_verify = None;
            ds.sampled_drafts = None;
            for w in &ds.mtp_window_kv {
                let _ = self.dev.upload(w, &win_zeros);
            }
        }
    }

    fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        self.step(token)
    }

    fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        DeepseekV41Cuda::prefill_tokens(self, tokens, compute_logits)
    }

    fn prefill_tokens_with_lookahead(
        &mut self,
        tokens: &[u32],
        lookahead: &[u32],
        compute_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        DeepseekV41Cuda::prefill_tokens_with_lookahead(self, tokens, lookahead, compute_logits)
    }

    fn prefill_image_embeddings(&mut self, embeds: &[f32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        DeepseekV41Cuda::prefill_image_embeddings(self, embeds, compute_logits)
    }

    fn dspark_block_size(&self) -> usize {
        if self.dspark.is_some() {
            self.cfg.dspark_block_size
        } else {
            0
        }
    }

    fn max_verify_guesses(&self) -> usize {
        self.dspark.as_ref().map_or(0, |ds| ds.verify_batch_cap.saturating_sub(1))
    }

    fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
        DeepseekV41Cuda::dspark_draft(self, last_token, max_drafts)
    }

    fn dspark_draft_sampled(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        DeepseekV41Cuda::dspark_draft_sampled(self, last_token, max_drafts, temperature, seed)
    }

    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        DeepseekV41Cuda::verify_tokens(self, tokens)
    }

    fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        DeepseekV41Cuda::verify_tokens_greedy(self, tokens)
    }

    fn verify_tokens_near(&mut self, tokens: &[u32], delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        DeepseekV41Cuda::verify_tokens_near(self, tokens, delta)
    }

    fn verify_tokens_sampled(&mut self, tokens: &[u32], temperature: f32, seed: u64) -> Result<Vec<u32>, ModelError> {
        DeepseekV41Cuda::verify_tokens_sampled(self, tokens, temperature, seed)
    }

    fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        DeepseekV41Cuda::commit_verified(self, keep)
    }

    fn estimate_snapshot_bytes(&self) -> usize {
        let d = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let f32_bytes = std::mem::size_of::<f32>();
        let ckv_rb = self.ckv_row_bytes();
        let ik_rb = self.ik_row_bytes();
        let win_bytes = self.window_kv.len() * win * d * f32_bytes;
        let mtp_bytes = self.dspark.as_ref().map_or(0, |ds| ds.mtp_window_kv.len() * win * d * f32_bytes);
        let comp_bytes: usize =
            self.layers.iter().filter_map(|l| l.compressor.as_ref()).map(|c| 2 * c.ratio * d * f32_bytes).sum();
        let ckv_bytes: usize = self
            .compress_kv
            .keys()
            .map(|&owner| self.pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0) * ckv_rb)
            .sum();
        let ik_bytes: usize = self
            .index_k
            .keys()
            .map(|&owner| self.pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0) * ik_rb)
            .sum();
        let hist_bytes = self.history.len() * std::mem::size_of::<i64>();
        win_bytes + mtp_bytes + comp_bytes + ckv_bytes + ik_bytes + hist_bytes
    }

    fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
        let d = self.cfg.head_dim;
        let win = self.cfg.sliding_window;
        let ckv_u16s = self.ckv_row_bytes() / 2;
        let ik_u16s = self.ik_row_bytes() / 2;
        let mut window_kv = Vec::with_capacity(self.window_kv.len());
        for w in &self.window_kv {
            let mut buf = vec![0.0f32; win * d];
            self.download_f32(w, &mut buf)?;
            window_kv.push(buf);
        }
        let mut mtp_window_kv = Vec::new();
        if let Some(ds) = &self.dspark {
            mtp_window_kv.reserve(ds.mtp_window_kv.len());
            for w in &ds.mtp_window_kv {
                let mut buf = vec![0.0f32; win * d];
                self.download_f32(w, &mut buf)?;
                mtp_window_kv.push(buf);
            }
        }
        let mut compress_kv = HashMap::with_capacity(self.compress_kv.len());
        for (&owner, b) in &self.compress_kv {
            let used = self.pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0);
            let mut raw = vec![0u16; used * ckv_u16s];
            if !raw.is_empty() {
                self.dev.download(b, u16_as_bytes_mut(&mut raw)).map_err(cuda_err)?;
            }
            compress_kv.insert(owner, raw);
        }
        let mut index_k = HashMap::with_capacity(self.index_k.len());
        for (&owner, b) in &self.index_k {
            let used = self.pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0);
            let mut raw = vec![0u16; used * ik_u16s];
            if !raw.is_empty() {
                self.dev.download(b, u16_as_bytes_mut(&mut raw)).map_err(cuda_err)?;
            }
            index_k.insert(owner, raw);
        }
        let mut compressors = HashMap::new();
        for (l, layer) in self.layers.iter().enumerate() {
            if let Some(c) = &layer.compressor {
                let mut kv_state = vec![0.0f32; c.ratio * d];
                let mut score_state = vec![0.0f32; c.ratio * d];
                self.download_f32(&c.kv_state, &mut kv_state)?;
                self.download_f32(&c.score_state, &mut score_state)?;
                compressors.insert(l, CompressorState { ratio: c.ratio, head_dim: d, kv_state, score_state });
            }
        }
        Ok(DeepseekV41Snapshot {
            id: 0,
            pos: self.pos,
            window_kv,
            mtp_window_kv,
            compressors,
            compress_kv,
            index_k,
            history: self.history.clone(),
        })
    }

    fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError> {
        if snap.pos > self.max_seq {
            return Err(ModelError::Capacity(format!("snapshot pos {} exceeds max_seq {}", snap.pos, self.max_seq)));
        }
        if snap.window_kv.len() != self.window_kv.len() {
            return Err(ModelError::Format("snapshot layer count mismatch".into()));
        }
        self.reset();
        self.pos = snap.pos;
        self.history = snap.history.clone();
        for (dst, src) in self.window_kv.iter().zip(&snap.window_kv) {
            self.dev.upload(dst, f32_as_bytes(src)).map_err(cuda_err)?;
        }
        if !snap.mtp_window_kv.is_empty() {
            if let Some(ds) = &self.dspark {
                if snap.mtp_window_kv.len() != ds.mtp_window_kv.len() {
                    return Err(ModelError::Format("snapshot mtp_window_kv layer count mismatch".into()));
                }
                for (dst, src) in ds.mtp_window_kv.iter().zip(&snap.mtp_window_kv) {
                    self.dev.upload(dst, f32_as_bytes(src)).map_err(cuda_err)?;
                }
            }
        }
        for (&owner, src) in &snap.compressors {
            let dst = self
                .layers
                .get(owner)
                .and_then(|l| l.compressor.as_ref())
                .ok_or_else(|| ModelError::Format(format!("snapshot compressor owner {owner} missing")))?;
            self.dev.upload(&dst.kv_state, f32_as_bytes(&src.kv_state)).map_err(cuda_err)?;
            self.dev.upload(&dst.score_state, f32_as_bytes(&src.score_state)).map_err(cuda_err)?;
        }
        for (&owner, src) in &snap.compress_kv {
            let dst = self
                .compress_kv
                .get_mut(&owner)
                .ok_or_else(|| ModelError::Format(format!("snapshot compress_kv owner {owner} missing")))?;
            if !src.is_empty() {
                self.dev.upload(dst, u16_as_bytes(src)).map_err(cuda_err)?;
            }
        }
        for (&owner, src) in &snap.index_k {
            let dst = self
                .index_k
                .get_mut(&owner)
                .ok_or_else(|| ModelError::Format(format!("snapshot index_k owner {owner} missing")))?;
            if !src.is_empty() {
                self.dev.upload(dst, u16_as_bytes(src)).map_err(cuda_err)?;
            }
        }
        Ok(())
    }
}

fn free_dev_layer(dev: &CudaDevice, l: DevLayer) {
    let _ = dev.free(l.attn_norm);
    let _ = dev.free(l.ffn_norm);
    if let Some(s) = l.attn_sink {
        let _ = dev.free(s);
    }
    let _ = dev.free(l.q_norm);
    let _ = dev.free(l.kv_norm);
    l.wq_a.free(dev);
    if let Some(wb) = l.wq_b {
        wb.free(dev);
    }
    l.wkv.free(dev);
    if let Some(wa) = l.wo_a {
        wa.free(dev);
    }
    if let Some(wb) = l.wo_b {
        wb.free(dev);
    }
    if let Some(c) = l.compressor {
        let _ = dev.free(c.norm);
        let _ = dev.free(c.wkv);
        if let Some(g) = c.wgate {
            let _ = dev.free(g);
        }
        let _ = dev.free(c.kv_state);
        let _ = dev.free(c.score_state);
    }
    if let Some(idx) = l.indexer {
        idx.wq_b.free(dev);
        let _ = dev.free(idx.weights_proj);
        if let Some(wk) = idx.wk {
            let _ = dev.free(wk);
        }
        if let Some(kn) = idx.k_norm {
            let _ = dev.free(kn);
        }
    }
    let _ = dev.free(l.gate_weight);
    let _ = dev.free(l.gate_bias);
    if let Some(bvl) = l.gate_bias_vl {
        let _ = dev.free(bvl);
    }
    if let Some(sw1) = l.shared_w1 {
        sw1.free(dev);
    }
    if let Some(sw2) = l.shared_w2 {
        sw2.free(dev);
    }
    if let Some(sw3) = l.shared_w3 {
        sw3.free(dev);
    }
    match l.routed {
        DevRoutedExperts::Mxfp4 {
            w1_codes_slab,
            w1_scales_slab,
            w2_codes_slab,
            w2_scales_slab,
            w3_codes_slab,
            w3_scales_slab,
            w1_codes_ptrs,
            w1_scales_ptrs,
            w2_codes_ptrs,
            w2_scales_ptrs,
            w3_codes_ptrs,
            w3_scales_ptrs,
        } => {
            for b in [
                w1_codes_slab,
                w1_scales_slab,
                w2_codes_slab,
                w2_scales_slab,
                w3_codes_slab,
                w3_scales_slab,
                w1_codes_ptrs,
                w1_scales_ptrs,
                w2_codes_ptrs,
                w2_scales_ptrs,
                w3_codes_ptrs,
                w3_scales_ptrs,
            ] {
                let _ = dev.free(b);
            }
        }
        DevRoutedExperts::Bf16 { experts, w1_ptrs, w2_ptrs, w3_ptrs } => {
            for (w1, w2, w3) in experts {
                let _ = dev.free(w1);
                let _ = dev.free(w2);
                let _ = dev.free(w3);
            }
            for b in [w1_ptrs, w2_ptrs, w3_ptrs] {
                let _ = dev.free(b);
            }
        }
    }
    let _ = dev.free(l.hc_attn_fn);
    let _ = dev.free(l.hc_attn_base);
    let _ = dev.free(l.hc_ffn_fn);
    let _ = dev.free(l.hc_ffn_base);
    if let Some(eg) = l.engram {
        eg.wkv.free(dev);
        let _ = dev.free(eg.q_weight);
        let _ = dev.free(eg.k_weight);
    }
}

impl Drop for DeepseekV41Cuda<'_, '_> {
    fn drop(&mut self) {
        for (_, g) in self.verify_graphs.drain() {
            g.destroy(self.dev);
        }
        if let Some(g) = self.dspark_graphs.take() {
            g.destroy(self.dev);
        }
        let _ = self.dev.free(self.embed);
        let _ = self.dev.free(self.identity_pre);
        let _ = self.dev.free(self.norm);
        if let Some(head) = self.head {
            let _ = self.dev.free(head);
        }
        let _ = self.dev.free(self.freqs_base);
        let _ = self.dev.free(self.freqs_compress);
        for w in self.window_kv.drain(..) {
            let _ = self.dev.free(w);
        }
        for (_, b) in self.compress_kv.drain() {
            let _ = self.dev.free(b);
        }
        for (_, b) in self.index_k.drain() {
            let _ = self.dev.free(b);
        }
        for l in self.layers.drain(..) {
            free_dev_layer(self.dev, l);
        }
        if let Some(ds) = self.dspark.take() {
            ds.main_proj.free(self.dev);
            let _ = self.dev.free(ds.main_norm);
            for l in ds.layers {
                free_dev_layer(self.dev, l);
            }
            let _ = self.dev.free(ds.norm);
            let _ = self.dev.free(ds.markov_embed);
            if let Some(mh) = ds.markov_head {
                let _ = self.dev.free(mh);
            }
            for w in ds.mtp_window_kv {
                let _ = self.dev.free(w);
            }
            for b in [
                ds.main_hidden,
                ds.main_x_raw,
                ds.main_x,
                ds.markov_emb_tmp,
                ds.argmax_pair,
                ds.sample_stats,
                ds.draft_ids_u32,
                ds.draft_logits,
                ds.verify_logits,
                ds.near_best_v,
                ds.near_pairs,
                ds.near_counts,
            ] {
                let _ = self.dev.free(b);
            }
            for b in ds.verify_win_backup {
                let _ = self.dev.free(b);
            }
            for (_, b) in ds.verify_comp_kv_backup {
                let _ = self.dev.free(b);
            }
            for (_, b) in ds.verify_comp_score_backup {
                let _ = self.dev.free(b);
            }
        }
        if let Some(m) = self.reduce_mapped_f32.take() {
            let _ = self.dev.free_mapped(m);
        }
        if let Some(m) = self.reduce_mapped_bf16.take() {
            let _ = self.dev.free_mapped(m);
        }
        let s = &self.scratch;
        for b in [
            s.tokens_u32,
            s.streams,
            s.next_streams,
            s.collapsed,
            s.normed,
            s.quant_tmp,
            s.quant_e4m3,
            s.quant_scales,
            s.qr_raw,
            s.qr,
            s.q,
            s.wkv_raw,
            s.wkv,
            s.attn_o,
            s.attn_partial_o,
            s.attn_partial_m,
            s.attn_partial_l,
            s.wo_mid,
            s.attn_out,
            s.gate_logits,
            s.chosen_ids,
            s.chosen_weights,
            s.moe_g,
            s.moe_u,
            s.moe_act,
            s.moe_act_e4m3,
            s.moe_act_scales,
            s.moe_out,
            s.moe_partials,
            s.moe_grp_expert,
            s.moe_grp_start,
            s.moe_grp_count,
            s.moe_grp_slots,
            s.moe_grp_num,
            s.moe_t32_expert,
            s.moe_t32_start,
            s.moe_t32_count,
            s.moe_t32_num,
            s.moe_t64_expert,
            s.moe_t64_start,
            s.moe_t64_count,
            s.moe_t64_num,
            s.hc_pre_a,
            s.hc_pre_b,
            s.hc_post_w,
            s.hc_comb_w,
            s.hc_mixes_raw,
            s.hc_rstd,
            s.iq,
            s.iq_bf16,
            s.iw,
            s.ik_tmp,
            s.comp_kv_tmp,
            s.comp_score_tmp,
            s.comp_lat_tmp,
            s.scores,
            s.block_scores,
            s.shard_pairs,
            s.cand_idxs,
            s.cand_counts,
            s.all_idxs,
            s.engram_in_bf16,
            s.engram_in,
            s.engram_kv,
            s.logits,
            s.pos_u32,
        ] {
            let _ = self.dev.free(b);
        }
    }
}

/// Merges `world_size` per-rank local top-`topk` `(score_bits, global_slot)` pairs into the exact
/// global top-`topk` ascending slot list per token, matching `deepseek_attn::select_topk_compressed`
/// bit-for-bit (including lower-index tie-breaking and `-1` padding up to `out_cols`).
#[allow(clippy::too_many_arguments)]
fn merge_sharded_topk_slots(
    all_pairs: &[u32],
    world_size: usize,
    sub: usize,
    rank_stride_u32: usize,
    rank_offset_u32: usize,
    topk: usize,
    sub_pos0: usize,
    ratio: usize,
    idx_offset: usize,
    out_cols: usize,
    out: &mut Vec<i32>,
) {
    out.clear();
    out.resize(sub * out_cols, -1);
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(world_size * topk);
    for b in 0..sub {
        let comp_b = (sub_pos0 + b + 1) / ratio;
        let k = topk.min(comp_b);
        if k == 0 {
            continue;
        }
        cand.clear();
        for r in 0..world_size {
            let base = r * rank_stride_u32 + rank_offset_u32 + b * topk * 2;
            for i in 0..topk {
                let gidx = all_pairs[base + i * 2 + 1];
                if gidx == u32::MAX {
                    continue;
                }
                let score = f32::from_bits(all_pairs[base + i * 2]);
                cand.push((score, gidx));
            }
        }
        let cmp = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        if cand.len() > k {
            cand.select_nth_unstable_by(k, cmp);
            cand.truncate(k);
        }
        cand.sort_unstable_by_key(|&(_, idx)| idx);
        let dst = &mut out[b * out_cols..b * out_cols + k.min(out_cols)];
        for (slot, &(score, gidx)) in dst.iter_mut().zip(&cand) {
            *slot = if score > f32::NEG_INFINITY { (gidx as usize + idx_offset) as i32 } else { -1 };
        }
    }
}

/// Merges `world_size` per-rank local top-`topk_blocks` `(score_bits, global_blk)` pairs into
/// compact ascending `cand_idxs[b, 0..cand_counts[b]]`, matching `deepseek_attn::select_candidate_blocks`
/// bit-for-bit.
#[allow(clippy::too_many_arguments)]
fn merge_sharded_cand_blocks(
    all_pairs: &[u32],
    world_size: usize,
    sub: usize,
    rank_stride_u32: usize,
    topk_blocks: usize,
    block_size: usize,
    cand_cap: usize,
    sub_pos0: usize,
    ratio: usize,
    out_idxs: &mut Vec<i32>,
    out_counts: &mut Vec<u32>,
) {
    out_idxs.clear();
    out_idxs.resize(sub * cand_cap, -1);
    out_counts.clear();
    out_counts.resize(sub, 0);
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(world_size * topk_blocks);
    for b in 0..sub {
        let comp_b = (sub_pos0 + b + 1) / ratio;
        if comp_b == 0 || block_size == 0 || topk_blocks == 0 {
            continue;
        }
        let num_blocks = comp_b.div_ceil(block_size);
        let k = topk_blocks.min(num_blocks);
        cand.clear();
        for r in 0..world_size {
            let base = r * rank_stride_u32 + b * topk_blocks * 2;
            for i in 0..topk_blocks {
                let gblk = all_pairs[base + i * 2 + 1];
                if gblk == u32::MAX {
                    continue;
                }
                let score = f32::from_bits(all_pairs[base + i * 2]);
                cand.push((score, gblk));
            }
        }
        let cmp = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1));
        if cand.len() > k {
            cand.select_nth_unstable_by(k, cmp);
            cand.truncate(k);
        }
        cand.retain(|&(score, _)| score > f32::NEG_INFINITY);
        cand.sort_unstable_by_key(|&(_, gblk)| gblk);
        let dst = &mut out_idxs[b * cand_cap..(b + 1) * cand_cap];
        let mut count = 0usize;
        for &(_, gblk) in &cand {
            let start = (gblk as usize) * block_size;
            let end = (start + block_size).min(comp_b);
            for slot in start..end {
                if count >= cand_cap {
                    break;
                }
                dst[count] = slot as i32;
                count += 1;
            }
            if count >= cand_cap {
                break;
            }
        }
        out_counts[b] = count as u32;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sharded_topk_and_cand_block_merges_match_cpu_oracle_with_ties_and_neg_inf() {
        let comp_len = 75usize;
        let topk = 12usize;
        let block_size = 8usize;
        let topk_blocks = 4usize;
        let cand_cap = topk_blocks * block_size;
        let ws = 3usize;
        // Include ties across shard boundaries, -inf entries, and varied magnitudes.
        let mut scores = vec![0.0f32; comp_len];
        for (i, s) in scores.iter_mut().enumerate() {
            *s = match i % 11 {
                0 => 5.0,
                3 => f32::NEG_INFINITY,
                7 => 5.0,
                _ => ((i * 37) % 29) as f32 * 0.25 - 2.0,
            };
        }
        let want_topk = deepseek_attn::select_topk_compressed(&scores, comp_len, None, topk, 128);
        let want_mask = deepseek_attn::select_candidate_blocks(&scores, comp_len, topk_blocks, block_size);
        let want_cands: Vec<i32> =
            want_mask.iter().enumerate().filter_map(|(i, &keep)| keep.then_some(i as i32)).collect();

        // Simulate 3-way block-aligned shard local top-k + cand-block pairs.
        let total_blks = comp_len.div_ceil(block_size);
        let rank_stride = (topk_blocks + topk) * 2;
        let mut all_pairs = vec![0u32; ws * rank_stride];
        for r in 0..ws {
            let (b_start, b_count) = balanced_partition(total_blks, r, ws);
            let k_start = (b_start * block_size).min(comp_len);
            let k_end = ((b_start + b_count) * block_size).min(comp_len);

            // Local block pairs
            let mut blk_pairs: Vec<(f32, u32)> = (b_start..b_start + b_count)
                .map(|gb| {
                    let s = if gb == total_blks - 1 {
                        f32::INFINITY
                    } else {
                        let lo = gb * block_size;
                        let hi = ((gb + 1) * block_size).min(comp_len);
                        scores[lo..hi].iter().copied().fold(f32::NEG_INFINITY, f32::max)
                    };
                    (s, gb as u32)
                })
                .collect();
            blk_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            blk_pairs.truncate(topk_blocks);
            for i in 0..topk_blocks {
                let off = r * rank_stride + i * 2;
                if let Some(&(s, gb)) = blk_pairs.get(i) {
                    all_pairs[off] = s.to_bits();
                    all_pairs[off + 1] = gb;
                } else {
                    all_pairs[off] = f32::NEG_INFINITY.to_bits();
                    all_pairs[off + 1] = u32::MAX;
                }
            }

            // Local slot pairs
            let mut slot_pairs: Vec<(f32, u32)> = (k_start..k_end).map(|i| (scores[i], i as u32)).collect();
            slot_pairs.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            slot_pairs.truncate(topk);
            for i in 0..topk {
                let off = r * rank_stride + topk_blocks * 2 + i * 2;
                if let Some(&(s, gidx)) = slot_pairs.get(i) {
                    all_pairs[off] = s.to_bits();
                    all_pairs[off + 1] = gidx;
                } else {
                    all_pairs[off] = f32::NEG_INFINITY.to_bits();
                    all_pairs[off + 1] = u32::MAX;
                }
            }
        }

        let mut got_cands = Vec::new();
        let mut got_counts = Vec::new();
        merge_sharded_cand_blocks(
            &all_pairs,
            ws,
            1,
            rank_stride,
            topk_blocks,
            block_size,
            cand_cap,
            comp_len - 1,
            1,
            &mut got_cands,
            &mut got_counts,
        );
        assert_eq!(got_counts, vec![want_cands.len() as u32]);
        assert_eq!(&got_cands[..want_cands.len()], want_cands.as_slice());

        let mut got_topk = Vec::new();
        merge_sharded_topk_slots(
            &all_pairs,
            ws,
            1,
            rank_stride,
            topk_blocks * 2,
            topk,
            comp_len - 1,
            1,
            128,
            topk,
            &mut got_topk,
        );
        assert_eq!(got_topk, want_topk);
    }
}

//! Native CUDA (`sm_121a`) backend for Muse-Glimmer-1.5 dense NVFP4 / BF16 models.
//!
//! Keeps all text weights, BF16 sliding-window ring KV caches, BF16 global NoPE KV caches,
//! and activations resident on the GB10. Implements `dluth_model::muse_glimmer::MuseGlimmerOps`
//! so `MuseGlimmer<CudaMuseGlimmerOps>` shares the exact same high-level API as `MuseGlimmerCpu`.

use crate::device::{CudaDevice, CudaGraphExec};
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, Backend, Buffer};
use dluth_model::muse_glimmer::config::{validate_weights, MuseGlimmerConfig, MuseGlimmerWeightFormat};
use dluth_model::muse_glimmer::dflash2::{
    validate_dflash2_weights, MuseGlimmerDFlashConfig, MuseGlimmerDFlashWeightFormat, MUSE_GLIMMER_DFLASH_RING_SLACK,
    MUSE_GLIMMER_MAX_DRAFT,
};
use dluth_model::muse_glimmer::{MuseGlimmerKvMode, MuseGlimmerOps};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::collections::HashMap;
use std::ffi::c_void;

/// Maximum tokens processed in one batched prefill pass through the layers.
const PREFILL_CHUNK: usize = 1024;
const TILE_B: u32 = 8;
/// Dynamic shared memory size (2 XOR-swizzled stages of `MgNvfp4GemmM128N64K128Stage`) for 2-CTA/SM prefill MMA.
const SMEM_M128N64_K128: u32 = 46_080;
/// Maximum dynamic shared memory size for `mg_nvfp4_quantize_acts_3p_smem` (`24,576 * 4 = 98,304 B <= 99 KB`).
const SMEM_QUANT_ACTS_MAX: u32 = 98_304;
/// Minimum batch size where Blackwell native `m16n8k64` NVFP4 MMA runs (vs `B = 1` GEMV).
const MMA_MIN_BATCH: usize = 2;
const NVFP4_ACT_PIECES: usize = 3;
const ARGMAX_BLOCKS: usize = 256;
/// Maximum batch size for speculative verification (`1 anchor + MUSE_GLIMMER_MAX_DRAFT`).
const MAX_VERIFY_BATCH: usize = MUSE_GLIMMER_MAX_DRAFT + 1;
/// FlashDecoding split-K threshold and max splits for long-context attention.
const ATTN_SPLIT_MIN_KV: usize = 512;
const ATTN_MAX_SPLITS: usize = 32;
const DFLASH_TOPK_CHUNK: usize = 2048;
const DFLASH_TOPK_MAX: usize = 32;
const MG_TOPK_CHUNK: usize = 2048;
const MG_VERIFY_TOPK_MAX: usize = 64;
const MG_TOPK_MAX_BLOCKS: usize = 1024;

fn failed(e: impl std::fmt::Display) -> ModelError {
    ModelError::Device(e.to_string())
}

fn ptr(p: &mut u64) -> *mut c_void {
    p as *mut u64 as *mut c_void
}
fn num(p: &mut u32) -> *mut c_void {
    p as *mut u32 as *mut c_void
}
fn real(p: &mut f32) -> *mut c_void {
    p as *mut f32 as *mut c_void
}

fn read_f32_scalar(w: &Weights, name: &str) -> Result<f32, ModelError> {
    let bytes = w.bytes(name)?;
    if bytes.len() != 4 {
        return Err(ModelError::Format(format!("{name}: expected 4 bytes for f32 scalar, got {}", bytes.len())));
    }
    Ok(f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
}

fn upload_bytes(dev: &CudaDevice, owned: &mut Vec<Buffer>, bytes: &[u8]) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(bytes.len()).map_err(failed)?;
    if let Err(e) = dev.upload(&buf, bytes) {
        let _ = dev.free(buf);
        return Err(failed(e));
    }
    owned.push(buf);
    Ok(buf)
}

fn alloc_zeroed(dev: &CudaDevice, owned: &mut Vec<Buffer>, bytes: usize) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(bytes.max(4)).map_err(failed)?;
    owned.push(buf);
    Ok(buf)
}

fn upload_f32_from_bf16(dev: &CudaDevice, owned: &mut Vec<Buffer>, bytes: &[u8]) -> Result<Buffer, ModelError> {
    let raw: Vec<u8> =
        bytes.as_chunks::<2>().0.iter().flat_map(|c| bf16_to_f32(u16::from_le_bytes(*c)).to_le_bytes()).collect();
    upload_bytes(dev, owned, &raw)
}

fn u64_arg(p: &mut u64) -> *mut c_void {
    p as *mut u64 as *mut c_void
}

#[derive(Clone, Copy)]
enum DevLinear {
    Bf16 { weight: Buffer },
    Nvfp4 { codes: Buffer, scales: Buffer, scale2: f32 },
}

impl DevLinear {
    fn upload(
        dev: &CudaDevice,
        owned: &mut Vec<Buffer>,
        w: &Weights,
        prefix: &str,
        fmt: MuseGlimmerWeightFormat,
    ) -> Result<Self, ModelError> {
        match fmt {
            MuseGlimmerWeightFormat::Bf16 => {
                let weight = upload_bytes(dev, owned, w.bytes(&format!("{prefix}.weight"))?)?;
                Ok(Self::Bf16 { weight })
            }
            MuseGlimmerWeightFormat::ModelOptNvfp4 => {
                let codes = upload_bytes(dev, owned, w.bytes(&format!("{prefix}.weight"))?)?;
                let scales = upload_bytes(dev, owned, w.bytes(&format!("{prefix}.weight_scale"))?)?;
                let scale2 = read_f32_scalar(w, &format!("{prefix}.weight_scale_2"))?;
                Ok(Self::Nvfp4 { codes, scales, scale2 })
            }
        }
    }

    fn upload_dflash(
        dev: &CudaDevice,
        owned: &mut Vec<Buffer>,
        w: &Weights,
        prefix: &str,
        fmt: MuseGlimmerDFlashWeightFormat,
    ) -> Result<Self, ModelError> {
        let mfmt = match fmt {
            MuseGlimmerDFlashWeightFormat::Bf16 => MuseGlimmerWeightFormat::Bf16,
            MuseGlimmerDFlashWeightFormat::W4A16Nvfp4 => MuseGlimmerWeightFormat::ModelOptNvfp4,
        };
        Self::upload(dev, owned, w, prefix, mfmt)
    }
}

struct CudaDraftConv {
    base_f32: Buffer,
    kernel_proj_bf16: Buffer,
}

struct CudaDraftLayer {
    input_norm_f32: Buffer,
    post_norm_f32: Buffer,
    q_proj: DevLinear,
    k_proj: DevLinear,
    v_proj: DevLinear,
    o_proj: DevLinear,
    q_norm_f32: Buffer,
    k_norm_f32: Buffer,
    attn_conv: CudaDraftConv,
    gate_proj: DevLinear,
    up_proj: DevLinear,
    down_proj: DevLinear,
    mlp_conv: CudaDraftConv,
    k_ring: Buffer,
    v_ring: Buffer,
}

struct CudaDFlashState<'m> {
    cfg: MuseGlimmerDFlashConfig,
    ring_cap: usize,
    weight_bytes: usize,
    written: usize,
    valid_from: usize,

    // Kernels from dflash2.cu and muse_glimmer.cu
    scatter_tap: Kernel<'m>,
    dflash_rmsnorm: Kernel<'m>,
    grouped_conv: Kernel<'m>,
    qk_norm_rope: Kernel<'m>,
    ring_write: Kernel<'m>,
    dflash_attend: Kernel<'m>,
    topk_stage1: Kernel<'m>,
    topk_stage2: Kernel<'m>,
    candidate_select: Kernel<'m>,

    // Weights
    fc: DevLinear,
    hidden_norm_f32: Buffer,
    norm_f32: Buffer,
    layers: Vec<CudaDraftLayer>,
    hidden_proj_bf16: Buffer,
    pred_codebook_bf16: Buffer,
    succ_codebook_bf16: Buffer,

    // Scratch buffers
    tapped_buf: Buffer,
    ing_proj_buf: Buffer,
    ing_ctx_buf: Buffer,
    ing_k_buf: Buffer,
    ing_v_buf: Buffer,
    hidden_buf: Buffer,
    normed_buf: Buffer,
    conv_proj_buf: Buffer,
    pre_sub_buf: Buffer,
    q_buf: Buffer,
    k_draft_buf: Buffer,
    v_draft_buf: Buffer,
    attn_raw_buf: Buffer,
    attn_proj_buf: Buffer,
    gate_buf: Buffer,
    up_buf: Buffer,
    mlp_out_buf: Buffer,
    final_hidden_buf: Buffer,
    part_ids_buf: Buffer,
    part_vals_buf: Buffer,
    cand_ids_buf: Buffer,
    unary_logits_buf: Buffer,
    h_proj_buf: Buffer,
    out_tokens_buf: Buffer,
    /// Packed graph-replay metadata: `[pos_u32 (0), anchor_u32 (4), pos_u64 (8), block_ids[bs] (16)]`.
    draft_meta_buf: Buffer,
    /// Captured `draft_step` CUDA graphs keyed by proposal count `want`.
    draft_graphs: HashMap<usize, CudaGraphExec>,

    owned: Vec<Buffer>,
}

enum CudaKvStore {
    Bf16 { k_ring: Buffer, v_ring: Buffer },
    Nvfp4 { k_codes: Buffer, k_scales: Buffer, v_codes: Buffer, v_scales: Buffer },
}

enum CudaQkvg {
    Fused { codes: Buffer, scales: Buffer, q_scale2: f32, k_scale2: f32, v_scale2: f32, g_scale2: f32 },
    Separate { q_proj: DevLinear, k_proj: DevLinear, v_proj: DevLinear, attn_gate_proj: DevLinear },
}

impl CudaQkvg {
    fn upload(
        dev: &CudaDevice,
        owned: &mut Vec<Buffer>,
        w: &Weights,
        layer_prefix: &str,
        cfg: &MuseGlimmerConfig,
    ) -> Result<Self, ModelError> {
        let fmt = cfg.weight_format;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let h = cfg.hidden_size;
        if fmt == MuseGlimmerWeightFormat::ModelOptNvfp4
            && q_dim.is_multiple_of(128)
            && kv_dim.is_multiple_of(128)
            && h.is_multiple_of(512)
        {
            let qp = format!("{layer_prefix}.self_attn.q_proj");
            let kp = format!("{layer_prefix}.self_attn.k_proj");
            let vp = format!("{layer_prefix}.self_attn.v_proj");
            let gp = format!("{layer_prefix}.self_attn.gate_proj");
            let (qw, kw, vw, gw) = (
                w.bytes(&format!("{qp}.weight"))?,
                w.bytes(&format!("{kp}.weight"))?,
                w.bytes(&format!("{vp}.weight"))?,
                w.bytes(&format!("{gp}.weight"))?,
            );
            let mut cat_codes = Vec::with_capacity(qw.len() + kw.len() + vw.len() + gw.len());
            cat_codes.extend_from_slice(qw);
            cat_codes.extend_from_slice(kw);
            cat_codes.extend_from_slice(vw);
            cat_codes.extend_from_slice(gw);
            let codes = upload_bytes(dev, owned, &cat_codes)?;
            drop(cat_codes);

            let (qs, ks, vs, gs) = (
                w.bytes(&format!("{qp}.weight_scale"))?,
                w.bytes(&format!("{kp}.weight_scale"))?,
                w.bytes(&format!("{vp}.weight_scale"))?,
                w.bytes(&format!("{gp}.weight_scale"))?,
            );
            let mut cat_scales = Vec::with_capacity(qs.len() + ks.len() + vs.len() + gs.len());
            cat_scales.extend_from_slice(qs);
            cat_scales.extend_from_slice(ks);
            cat_scales.extend_from_slice(vs);
            cat_scales.extend_from_slice(gs);
            let scales = upload_bytes(dev, owned, &cat_scales)?;
            drop(cat_scales);

            Ok(Self::Fused {
                codes,
                scales,
                q_scale2: read_f32_scalar(w, &format!("{qp}.weight_scale_2"))?,
                k_scale2: read_f32_scalar(w, &format!("{kp}.weight_scale_2"))?,
                v_scale2: read_f32_scalar(w, &format!("{vp}.weight_scale_2"))?,
                g_scale2: read_f32_scalar(w, &format!("{gp}.weight_scale_2"))?,
            })
        } else {
            Ok(Self::Separate {
                q_proj: DevLinear::upload(dev, owned, w, &format!("{layer_prefix}.self_attn.q_proj"), fmt)?,
                k_proj: DevLinear::upload(dev, owned, w, &format!("{layer_prefix}.self_attn.k_proj"), fmt)?,
                v_proj: DevLinear::upload(dev, owned, w, &format!("{layer_prefix}.self_attn.v_proj"), fmt)?,
                attn_gate_proj: DevLinear::upload(dev, owned, w, &format!("{layer_prefix}.self_attn.gate_proj"), fmt)?,
            })
        }
    }
}

struct CudaLayer {
    input_norm: Buffer,
    post_attn_norm: Buffer,
    pre_ffn_norm: Buffer,
    post_ffn_norm: Buffer,
    qkvg: CudaQkvg,
    o_proj: DevLinear,
    mlp_gate_proj: DevLinear,
    mlp_up_proj: DevLinear,
    mlp_down_proj: DevLinear,
    kv_cap: usize,
    window: usize,
    rope_theta: f32,
    kv: CudaKvStore,
}

/// GPU-resident Muse-Glimmer-1.5 backend implementing `MuseGlimmerOps`.
pub struct CudaMuseGlimmerOps<'m> {
    dev: &'m CudaDevice,
    cfg: MuseGlimmerConfig,
    max_seq: usize,
    cached: usize,
    weight_bytes: usize,

    // Kernels
    embed_nvfp4_norm: Kernel<'m>,
    embed_bf16_norm: Kernel<'m>,
    rmsnorm: Kernel<'m>,
    post_norm_res_pre_norm: Kernel<'m>,
    post_norm_res_pre_norm_q3p: Kernel<'m>,
    nvfp4_gemv_b1: Kernel<'m>,
    nvfp4_gemv_b1_qkvg: Kernel<'m>,
    nvfp4_gate_up_swiglu_b1: Kernel<'m>,
    nvfp4_quantize_acts: Kernel<'m>,
    nvfp4_quantize_acts_smem: Kernel<'m>,
    nvfp4_quantize_acts_wide: Kernel<'m>,
    nvfp4_mma_gemm: Kernel<'m>,
    nvfp4_mma_gemm_k128: Kernel<'m>,
    nvfp4_mma_gemm_m128_k128: Kernel<'m>,
    nvfp4_mma_gemm_m128_k128_qkvg: Kernel<'m>,
    nvfp4_mma_gemm_m128n64_k128: Kernel<'m>,
    nvfp4_mma_gemm_m128n64_k128_qkvg: Kernel<'m>,
    nvfp4_mma_gemm_b16: Kernel<'m>,
    nvfp4_mma_gemm_b16_k128: Kernel<'m>,
    nvfp4_mma_gemm_b16_k128_argmax: Kernel<'m>,
    nvfp4_mma_gemm_b16_k128_m32: Kernel<'m>,
    nvfp4_mma_gemm_b16_k128_m32_splitk: Kernel<'m>,
    splitk_reduce: Kernel<'m>,
    nvfp4_mma_gemm_b16_k128_qkvg_m32: Kernel<'m>,
    nvfp4_mma_gemm_b16_k128_softcap_m32: Kernel<'m>,
    nvfp4_mma_gemm_b16_k128_argmax_m32: Kernel<'m>,
    nvfp4_mma_gate_up_swiglu: Kernel<'m>,
    nvfp4_mma_gate_up_swiglu_k128: Kernel<'m>,
    nvfp4_mma_gate_up_swiglu_n64_k128: Kernel<'m>,
    nvfp4_mma_gate_up_b16: Kernel<'m>,
    nvfp4_mma_gate_up_b16_k128: Kernel<'m>,
    nvfp4_gemm: Kernel<'m>,
    nvfp4_gemm_tc: Kernel<'m>,
    nvfp4_gate_up_swiglu: Kernel<'m>,
    silu_mul_inplace: Kernel<'m>,
    bf16_gemm: Kernel<'m>,
    bf16_gemm_b16: Kernel<'m>,
    bf16_gate_up_swiglu: Kernel<'m>,
    qk_norm_rope_kv_write: Kernel<'m>,
    qk_norm_rope_kv_write_nvfp4: Kernel<'m>,
    attn_ring_gated: Kernel<'m>,
    attn_ring_gated_split: Kernel<'m>,
    attn_ring_gated_nvfp4: Kernel<'m>,
    attn_ring_gated_nvfp4_split: Kernel<'m>,
    attn_ring_gated_reduce: Kernel<'m>,
    attn_prefill_tc_bf16: Kernel<'m>,
    attn_prefill_tc_nvfp4: Kernel<'m>,
    attn_decode_tc_split_bf16: Kernel<'m>,
    attn_decode_tc_split_nvfp4: Kernel<'m>,
    lm_head_nvfp4_softcap: Kernel<'m>,
    lm_head_nvfp4_softcap_vec4: Kernel<'m>,
    lm_head_bf16_softcap: Kernel<'m>,
    scale_softcap_batch: Kernel<'m>,
    argmax_stage1: Kernel<'m>,
    argmax_stage2: Kernel<'m>,
    topk_stage1: Kernel<'m>,
    topk_stage2: Kernel<'m>,

    // Device weights
    embed: DevLinear,
    lm_head: DevLinear,
    final_norm: Buffer,
    layers: Vec<CudaLayer>,

    // Fixed scratch buffers (sized for `PREFILL_CHUNK` tokens)
    tok_ids_buf: Buffer,
    x_buf: Buffer,
    normed_buf: Buffer,
    q_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_gate_buf: Buffer,
    attended_buf: Buffer,
    attn_part_m: Buffer,
    attn_part_l: Buffer,
    attn_part_o: Buffer,
    delta_buf: Buffer,
    mlp_gated_buf: Buffer,
    act_codes_buf: Buffer,
    act_scales_buf: Buffer,
    act_gscales_buf: Buffer,
    act_max_cols: usize,
    mma_splitk_buf: Buffer,
    mma_splitk_cap: usize,
    logits_buf: Buffer,
    argmax_vals_buf: Buffer,
    argmax_ids_buf: Buffer,
    lm_argmax_vals_buf: Buffer,
    lm_argmax_ids_buf: Buffer,
    argmax_out_buf: Buffer,
    topk_part_ids_buf: Buffer,
    topk_part_vals_buf: Buffer,
    topk_out_ids_buf: Buffer,
    topk_out_vals_buf: Buffer,
    /// Packed graph-replay metadata for `verify_batch_*`: `[start_pos_u32 (0), tokens[..batch] (4)]`.
    verify_meta_buf: Buffer,
    /// Captured `verify_batch_argmax` CUDA graphs keyed by `(batch, sliding_splits, global_splits)`.
    verify_graphs: HashMap<(usize, u32, u32), CudaGraphExec>,
    /// Captured `verify_batch_topk` CUDA graphs keyed by `(batch, sliding_splits, global_splits, keep)`.
    verify_topk_graphs: HashMap<(usize, u32, u32, usize), CudaGraphExec>,
    /// Captured `verify_batch_logits` CUDA graphs keyed by `(batch, sliding_splits, global_splits)`.
    verify_logits_graphs: HashMap<(usize, u32, u32), CudaGraphExec>,

    // Optional DFlash-2 drafter state
    drafter: Option<CudaDFlashState<'m>>,
    tap_slot: Vec<Option<usize>>,
    verify_batch_len: usize,
    staging_verify: bool,
    skip_drafter_ingest: bool,

    /// Every device allocation owned by this struct, freed on `Drop`.
    owned: Vec<Buffer>,
}

impl<'m> CudaMuseGlimmerOps<'m> {
    pub fn new(
        dev: &'m CudaDevice,
        module: &'m Module<'m>,
        cfg: MuseGlimmerConfig,
        w: &Weights,
        max_seq: usize,
    ) -> Result<Self, ModelError> {
        Self::with_kv_mode(dev, module, cfg, w, max_seq, MuseGlimmerKvMode::Bf16)
    }

    pub fn with_kv_mode(
        dev: &'m CudaDevice,
        module: &'m Module<'m>,
        cfg: MuseGlimmerConfig,
        w: &Weights,
        max_seq: usize,
        kv_mode: MuseGlimmerKvMode,
    ) -> Result<Self, ModelError> {
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Capacity(format!(
                "max_seq {max_seq} must be between 1 and the model's limit of {}",
                cfg.max_position_embeddings
            )));
        }
        if cfg.head_dim > 128 {
            return Err(ModelError::Unsupported(format!(
                "CudaMuseGlimmerOps supports head_dim <= 128, got {}",
                cfg.head_dim
            )));
        }
        if kv_mode == MuseGlimmerKvMode::Nvfp4Global && !cfg.head_dim.is_multiple_of(16) {
            return Err(ModelError::Unsupported(format!(
                "Nvfp4Global KV cache requires head_dim multiple of 16, got {}",
                cfg.head_dim
            )));
        }
        validate_weights(w, &cfg)?;

        let k = |name: &str| module.kernel(name).map_err(failed);
        let embed_nvfp4_norm = k("mg_embed_nvfp4_norm")?;
        let embed_bf16_norm = k("mg_embed_bf16_norm")?;
        let rmsnorm = k("mg_rmsnorm")?;
        let post_norm_res_pre_norm = k("mg_post_norm_res_pre_norm")?;
        let post_norm_res_pre_norm_q3p = k("mg_post_norm_res_pre_norm_q3p")?;
        let nvfp4_gemv_b1 = k("mg_nvfp4_gemv_b1")?;
        let nvfp4_gemv_b1_qkvg = k("mg_nvfp4_gemv_b1_qkvg")?;
        let nvfp4_gate_up_swiglu_b1 = k("mg_nvfp4_gate_up_swiglu_b1")?;
        let nvfp4_quantize_acts = k("mg_nvfp4_quantize_acts_3p")?;
        let nvfp4_quantize_acts_smem = k("mg_nvfp4_quantize_acts_3p_smem")?;
        let nvfp4_quantize_acts_wide = k("mg_nvfp4_quantize_acts_3p_wide")?;
        nvfp4_quantize_acts_smem.set_max_dynamic_shared_bytes(SMEM_QUANT_ACTS_MAX).map_err(failed)?;
        let nvfp4_mma_gemm = k("mg_nvfp4_mma_gemm")?;
        let nvfp4_mma_gemm_k128 = k("mg_nvfp4_mma_gemm_k128")?;
        let nvfp4_mma_gemm_m128_k128 = k("mg_nvfp4_mma_gemm_m128_k128")?;
        let nvfp4_mma_gemm_m128_k128_qkvg = k("mg_nvfp4_mma_gemm_m128_k128_qkvg")?;
        let nvfp4_mma_gemm_m128n64_k128 = k("mg_nvfp4_mma_gemm_m128n64_k128")?;
        let nvfp4_mma_gemm_m128n64_k128_qkvg = k("mg_nvfp4_mma_gemm_m128n64_k128_qkvg")?;
        let nvfp4_mma_gemm_b16 = k("mg_nvfp4_mma_gemm_b16")?;
        let nvfp4_mma_gemm_b16_k128 = k("mg_nvfp4_mma_gemm_b16_k128")?;
        let nvfp4_mma_gemm_b16_k128_argmax = k("mg_nvfp4_mma_gemm_b16_k128_argmax")?;
        let nvfp4_mma_gemm_b16_k128_m32 = k("mg_nvfp4_mma_gemm_b16_k128_m32")?;
        let nvfp4_mma_gemm_b16_k128_m32_splitk = k("mg_nvfp4_mma_gemm_b16_k128_m32_splitk")?;
        let splitk_reduce = k("mg_splitk_reduce")?;
        let nvfp4_mma_gemm_b16_k128_qkvg_m32 = k("mg_nvfp4_mma_gemm_b16_k128_qkvg_m32")?;
        let nvfp4_mma_gemm_b16_k128_softcap_m32 = k("mg_nvfp4_mma_gemm_b16_k128_softcap_m32")?;
        let nvfp4_mma_gemm_b16_k128_argmax_m32 = k("mg_nvfp4_mma_gemm_b16_k128_argmax_m32")?;
        let nvfp4_mma_gate_up_swiglu = k("mg_nvfp4_mma_gate_up_swiglu")?;
        let nvfp4_mma_gate_up_swiglu_k128 = k("mg_nvfp4_mma_gate_up_swiglu_k128")?;
        let nvfp4_mma_gate_up_swiglu_n64_k128 = k("mg_nvfp4_mma_gate_up_swiglu_n64_k128")?;
        let nvfp4_mma_gate_up_b16 = k("mg_nvfp4_mma_gate_up_b16")?;
        let nvfp4_mma_gate_up_b16_k128 = k("mg_nvfp4_mma_gate_up_b16_k128")?;
        // 30.3 KB static smem fits 3 CTAs/SM (91 KB <= 99 KB) once max smem carveout is requested.
        nvfp4_mma_gemm_b16_k128_m32.set_preferred_smem_carveout_max().map_err(failed)?;
        nvfp4_mma_gemm_b16_k128_m32_splitk.set_preferred_smem_carveout_max().map_err(failed)?;
        nvfp4_mma_gemm_b16_k128_qkvg_m32.set_preferred_smem_carveout_max().map_err(failed)?;
        nvfp4_mma_gemm_b16_k128_softcap_m32.set_preferred_smem_carveout_max().map_err(failed)?;
        nvfp4_mma_gemm_b16_k128_argmax_m32.set_preferred_smem_carveout_max().map_err(failed)?;
        nvfp4_mma_gate_up_b16_k128.set_preferred_smem_carveout_max().map_err(failed)?;
        nvfp4_mma_gemm_m128n64_k128.set_max_dynamic_shared_bytes(SMEM_M128N64_K128).map_err(failed)?;
        nvfp4_mma_gemm_m128n64_k128.set_preferred_smem_carveout_max().map_err(failed)?;
        nvfp4_mma_gemm_m128n64_k128_qkvg.set_max_dynamic_shared_bytes(SMEM_M128N64_K128).map_err(failed)?;
        nvfp4_mma_gemm_m128n64_k128_qkvg.set_preferred_smem_carveout_max().map_err(failed)?;
        nvfp4_mma_gate_up_swiglu_n64_k128.set_max_dynamic_shared_bytes(SMEM_M128N64_K128).map_err(failed)?;
        nvfp4_mma_gate_up_swiglu_n64_k128.set_preferred_smem_carveout_max().map_err(failed)?;
        let nvfp4_gemm = k("mg_nvfp4_gemm")?;
        let nvfp4_gemm_tc = k("mg_nvfp4_gemm_tc")?;
        let nvfp4_gate_up_swiglu = k("mg_nvfp4_gate_up_swiglu")?;
        let silu_mul_inplace = k("mg_silu_mul_inplace")?;
        let bf16_gemm = k("mg_bf16_gemm")?;
        let bf16_gemm_b16 = k("mg_bf16_gemm_b16")?;
        let bf16_gate_up_swiglu = k("mg_bf16_gate_up_swiglu")?;
        let qk_norm_rope_kv_write = k("mg_qk_norm_rope_kv_write")?;
        let qk_norm_rope_kv_write_nvfp4 = k("mg_qk_norm_rope_kv_write_nvfp4")?;
        let attn_ring_gated = k("mg_attn_ring_gated")?;
        let attn_ring_gated_split = k("mg_attn_ring_gated_split")?;
        let attn_ring_gated_nvfp4 = k("mg_attn_ring_gated_nvfp4")?;
        let attn_ring_gated_nvfp4_split = k("mg_attn_ring_gated_nvfp4_split")?;
        let attn_ring_gated_reduce = k("mg_attn_ring_gated_reduce")?;
        let attn_prefill_tc_bf16 = k("mg_attn_prefill_tc_bf16")?;
        let attn_prefill_tc_nvfp4 = k("mg_attn_prefill_tc_nvfp4")?;
        let attn_decode_tc_split_bf16 = k("mg_attn_decode_tc_split_bf16")?;
        let attn_decode_tc_split_nvfp4 = k("mg_attn_decode_tc_split_nvfp4")?;
        let lm_head_nvfp4_softcap = k("mg_lm_head_nvfp4_softcap")?;
        let lm_head_nvfp4_softcap_vec4 = k("mg_lm_head_nvfp4_softcap_vec4")?;
        let lm_head_bf16_softcap = k("mg_lm_head_bf16_softcap")?;
        let scale_softcap_batch = k("mg_scale_softcap_batch")?;
        let argmax_stage1 = k("mg_argmax_stage1")?;
        let argmax_stage2 = k("mg_argmax_stage2")?;
        let topk_stage1 = k("mg_topk_stage1")?;
        let topk_stage2 = k("mg_topk_stage2")?;

        let mut owned = Vec::new();
        let build = (|| -> Result<_, ModelError> {
            let fmt = cfg.weight_format;
            let embed = DevLinear::upload(dev, &mut owned, w, "model.language_model.embed_tokens", fmt)?;
            let lm_head = DevLinear::upload(dev, &mut owned, w, "lm_head", fmt)?;
            let final_norm = upload_bytes(dev, &mut owned, w.bytes("model.language_model.norm.weight")?)?;

            let kv_dim = cfg.kv_dim();
            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                let p = format!("model.language_model.layers.{i}");
                let is_sliding = cfg.is_sliding(i);
                let window = if is_sliding { cfg.sliding_window } else { 0 };
                // Add PREFILL_CHUNK slack to sliding ring capacity so a batched prefill chunk
                // never overwrites KV slots still needed by earlier tokens in the same chunk.
                let kv_cap = if is_sliding { max_seq.min(cfg.sliding_window + PREFILL_CHUNK) } else { max_seq };
                let kv = if !is_sliding && kv_mode == MuseGlimmerKvMode::Nvfp4Global {
                    let code_bytes = kv_cap
                        .checked_mul(kv_dim / 2)
                        .ok_or_else(|| ModelError::Capacity("NVFP4 KV code byte size overflow".into()))?;
                    let scale_bytes = kv_cap
                        .checked_mul(kv_dim / 16)
                        .ok_or_else(|| ModelError::Capacity("NVFP4 KV scale byte size overflow".into()))?;
                    CudaKvStore::Nvfp4 {
                        k_codes: alloc_zeroed(dev, &mut owned, code_bytes)?,
                        k_scales: alloc_zeroed(dev, &mut owned, scale_bytes)?,
                        v_codes: alloc_zeroed(dev, &mut owned, code_bytes)?,
                        v_scales: alloc_zeroed(dev, &mut owned, scale_bytes)?,
                    }
                } else {
                    let kv_bytes = kv_cap
                        .checked_mul(kv_dim)
                        .and_then(|n| n.checked_mul(2))
                        .ok_or_else(|| ModelError::Capacity("KV cache byte size overflow".into()))?;
                    CudaKvStore::Bf16 {
                        k_ring: alloc_zeroed(dev, &mut owned, kv_bytes)?,
                        v_ring: alloc_zeroed(dev, &mut owned, kv_bytes)?,
                    }
                };
                layers.push(CudaLayer {
                    input_norm: upload_bytes(dev, &mut owned, w.bytes(&format!("{p}.input_layernorm.weight"))?)?,
                    post_attn_norm: upload_bytes(
                        dev,
                        &mut owned,
                        w.bytes(&format!("{p}.post_attention_layernorm.weight"))?,
                    )?,
                    pre_ffn_norm: upload_bytes(
                        dev,
                        &mut owned,
                        w.bytes(&format!("{p}.pre_feedforward_layernorm.weight"))?,
                    )?,
                    post_ffn_norm: upload_bytes(
                        dev,
                        &mut owned,
                        w.bytes(&format!("{p}.post_feedforward_layernorm.weight"))?,
                    )?,
                    qkvg: CudaQkvg::upload(dev, &mut owned, w, &p, &cfg)?,
                    o_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.self_attn.o_proj"), fmt)?,
                    mlp_gate_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.mlp.gate_proj"), fmt)?,
                    mlp_up_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.mlp.up_proj"), fmt)?,
                    mlp_down_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.mlp.down_proj"), fmt)?,
                    kv_cap,
                    window,
                    rope_theta: cfg.layer_rope_theta[i],
                    kv,
                });
            }

            let weight_bytes: usize = owned.iter().map(|b| b.bytes).sum();

            let h = cfg.hidden_size;
            let q_dim = cfg.q_dim();
            let inter = cfg.intermediate_size;
            let tok_ids_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * 4)?;
            let x_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * h * 4)?;
            let normed_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * h * 4)?;
            let q_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * q_dim * 4)?;
            let k_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * kv_dim * 4)?;
            let v_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * kv_dim * 4)?;
            let attn_gate_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * q_dim * 4)?;
            let attended_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * q_dim * 4)?;
            // GQA-16 `head_dim == 128` switches to FlashAttention TC prefill at `batch >= 32`,
            // so split-K scratch only needs `32` batch rows on that path.
            let split_batch = if cfg.head_dim == 128 && cfg.kv_groups() == 16 { 32 } else { PREFILL_CHUNK };
            let split_rows = split_batch * cfg.num_attention_heads * ATTN_MAX_SPLITS;
            let attn_part_m = alloc_zeroed(dev, &mut owned, split_rows * 4)?;
            let attn_part_l = alloc_zeroed(dev, &mut owned, split_rows * 4)?;
            let attn_part_o = alloc_zeroed(dev, &mut owned, split_rows * cfg.head_dim * 4)?;
            let delta_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * h * 4)?;
            let mlp_gated_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * inter * 4)?;
            let act_max_cols = h.max(inter).max(q_dim).next_multiple_of(64);
            let act_codes_buf = alloc_zeroed(dev, &mut owned, NVFP4_ACT_PIECES * PREFILL_CHUNK * (act_max_cols / 2))?;
            let act_scales_buf = alloc_zeroed(dev, &mut owned, NVFP4_ACT_PIECES * PREFILL_CHUNK * (act_max_cols / 16))?;
            let act_gscales_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * 2 * 4)?;
            let mma_splitk_cap = 4 * 16 * h.max(8192);
            let mma_splitk_buf = alloc_zeroed(dev, &mut owned, mma_splitk_cap * 4)?;
            let logits_buf = alloc_zeroed(dev, &mut owned, MAX_VERIFY_BATCH * cfg.vocab_size * 4)?;
            let argmax_vals_buf = alloc_zeroed(dev, &mut owned, MAX_VERIFY_BATCH * ARGMAX_BLOCKS * 4)?;
            let argmax_ids_buf = alloc_zeroed(dev, &mut owned, MAX_VERIFY_BATCH * ARGMAX_BLOCKS * 4)?;
            let lm_argmax_tiles = cfg.vocab_size.div_ceil(16);
            let lm_argmax_vals_buf = alloc_zeroed(dev, &mut owned, MAX_VERIFY_BATCH * lm_argmax_tiles * 4)?;
            let lm_argmax_ids_buf = alloc_zeroed(dev, &mut owned, MAX_VERIFY_BATCH * lm_argmax_tiles * 4)?;
            let argmax_out_buf = alloc_zeroed(dev, &mut owned, MAX_VERIFY_BATCH * 4)?;
            let topk_blocks = cfg.vocab_size.div_ceil(MG_TOPK_CHUNK);
            let topk_part_elems = MAX_VERIFY_BATCH * topk_blocks * MG_VERIFY_TOPK_MAX;
            let topk_part_ids_buf = alloc_zeroed(dev, &mut owned, topk_part_elems * 4)?;
            let topk_part_vals_buf = alloc_zeroed(dev, &mut owned, topk_part_elems * 4)?;
            let topk_out_ids_buf = alloc_zeroed(dev, &mut owned, MAX_VERIFY_BATCH * MG_VERIFY_TOPK_MAX * 4)?;
            let topk_out_vals_buf = alloc_zeroed(dev, &mut owned, MAX_VERIFY_BATCH * MG_VERIFY_TOPK_MAX * 4)?;
            let verify_meta_buf = alloc_zeroed(dev, &mut owned, (1 + MAX_VERIFY_BATCH) * 4)?;

            dev.synchronize().map_err(failed)?;

            Ok((
                embed,
                lm_head,
                final_norm,
                layers,
                weight_bytes,
                tok_ids_buf,
                x_buf,
                normed_buf,
                q_buf,
                k_buf,
                v_buf,
                attn_gate_buf,
                attended_buf,
                attn_part_m,
                attn_part_l,
                attn_part_o,
                delta_buf,
                mlp_gated_buf,
                act_codes_buf,
                act_scales_buf,
                act_gscales_buf,
                act_max_cols,
                mma_splitk_buf,
                mma_splitk_cap,
                logits_buf,
                argmax_vals_buf,
                argmax_ids_buf,
                lm_argmax_vals_buf,
                lm_argmax_ids_buf,
                argmax_out_buf,
                topk_part_ids_buf,
                topk_part_vals_buf,
                topk_out_ids_buf,
                topk_out_vals_buf,
                verify_meta_buf,
            ))
        })();

        let (
            embed,
            lm_head,
            final_norm,
            layers,
            weight_bytes,
            tok_ids_buf,
            x_buf,
            normed_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_gate_buf,
            attended_buf,
            attn_part_m,
            attn_part_l,
            attn_part_o,
            delta_buf,
            mlp_gated_buf,
            act_codes_buf,
            act_scales_buf,
            act_gscales_buf,
            act_max_cols,
            mma_splitk_buf,
            mma_splitk_cap,
            logits_buf,
            argmax_vals_buf,
            argmax_ids_buf,
            lm_argmax_vals_buf,
            lm_argmax_ids_buf,
            argmax_out_buf,
            topk_part_ids_buf,
            topk_part_vals_buf,
            topk_out_ids_buf,
            topk_out_vals_buf,
            verify_meta_buf,
        ) = match build {
            Ok(v) => v,
            Err(e) => {
                for buf in owned {
                    let _ = dev.free(buf);
                }
                return Err(e);
            }
        };

        let num_layers = cfg.num_hidden_layers;
        Ok(Self {
            dev,
            cfg,
            max_seq,
            cached: 0,
            weight_bytes,
            embed_nvfp4_norm,
            embed_bf16_norm,
            rmsnorm,
            post_norm_res_pre_norm,
            post_norm_res_pre_norm_q3p,
            nvfp4_gemv_b1,
            nvfp4_gemv_b1_qkvg,
            nvfp4_gate_up_swiglu_b1,
            nvfp4_quantize_acts,
            nvfp4_quantize_acts_smem,
            nvfp4_quantize_acts_wide,
            nvfp4_mma_gemm,
            nvfp4_mma_gemm_k128,
            nvfp4_mma_gemm_m128_k128,
            nvfp4_mma_gemm_m128_k128_qkvg,
            nvfp4_mma_gemm_m128n64_k128,
            nvfp4_mma_gemm_m128n64_k128_qkvg,
            nvfp4_mma_gemm_b16,
            nvfp4_mma_gemm_b16_k128,
            nvfp4_mma_gemm_b16_k128_argmax,
            nvfp4_mma_gemm_b16_k128_m32,
            nvfp4_mma_gemm_b16_k128_m32_splitk,
            splitk_reduce,
            nvfp4_mma_gemm_b16_k128_qkvg_m32,
            nvfp4_mma_gemm_b16_k128_softcap_m32,
            nvfp4_mma_gemm_b16_k128_argmax_m32,
            nvfp4_mma_gate_up_swiglu,
            nvfp4_mma_gate_up_swiglu_k128,
            nvfp4_mma_gate_up_swiglu_n64_k128,
            nvfp4_mma_gate_up_b16,
            nvfp4_mma_gate_up_b16_k128,
            nvfp4_gemm,
            nvfp4_gemm_tc,
            nvfp4_gate_up_swiglu,
            silu_mul_inplace,
            bf16_gemm,
            bf16_gemm_b16,
            bf16_gate_up_swiglu,
            qk_norm_rope_kv_write,
            qk_norm_rope_kv_write_nvfp4,
            attn_ring_gated,
            attn_ring_gated_split,
            attn_ring_gated_nvfp4,
            attn_ring_gated_nvfp4_split,
            attn_ring_gated_reduce,
            attn_prefill_tc_bf16,
            attn_prefill_tc_nvfp4,
            attn_decode_tc_split_bf16,
            attn_decode_tc_split_nvfp4,
            lm_head_nvfp4_softcap,
            lm_head_nvfp4_softcap_vec4,
            lm_head_bf16_softcap,
            scale_softcap_batch,
            argmax_stage1,
            argmax_stage2,
            topk_stage1,
            topk_stage2,
            embed,
            lm_head,
            final_norm,
            layers,
            tok_ids_buf,
            x_buf,
            normed_buf,
            q_buf,
            k_buf,
            v_buf,
            attn_gate_buf,
            attended_buf,
            attn_part_m,
            attn_part_l,
            attn_part_o,
            delta_buf,
            mlp_gated_buf,
            act_codes_buf,
            act_scales_buf,
            act_gscales_buf,
            act_max_cols,
            mma_splitk_buf,
            mma_splitk_cap,
            logits_buf,
            argmax_vals_buf,
            argmax_ids_buf,
            lm_argmax_vals_buf,
            lm_argmax_ids_buf,
            argmax_out_buf,
            topk_part_ids_buf,
            topk_part_vals_buf,
            topk_out_ids_buf,
            topk_out_vals_buf,
            verify_meta_buf,
            verify_graphs: HashMap::new(),
            verify_topk_graphs: HashMap::new(),
            verify_logits_graphs: HashMap::new(),
            drafter: None,
            tap_slot: vec![None; num_layers],
            verify_batch_len: 0,
            staging_verify: false,
            skip_drafter_ingest: false,
            owned,
        })
    }

    /// Bytes of weights + KV caches uploaded on the GPU (including attached drafter if any).
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes + self.drafter.as_ref().map_or(0, |d| d.weight_bytes)
    }

    /// Attaches a GPU-resident W4A16 NVFP4 or BF16 DFlash-2 drafter sharing this backend's
    /// raw `embed_tokens` and `lm_head`.
    pub fn attach_dflash2(
        &mut self,
        module: &'m Module<'m>,
        cfg: MuseGlimmerDFlashConfig,
        draft_weights: &Weights,
    ) -> Result<(), ModelError> {
        validate_dflash2_weights(draft_weights, &cfg)?;
        if cfg.head_dim > 128 {
            return Err(ModelError::Unsupported(format!(
                "CUDA Muse-Glimmer DFlash-2 head_dim {} exceeds 128",
                cfg.head_dim
            )));
        }
        if cfg.selector_top_k > DFLASH_TOPK_MAX {
            return Err(ModelError::Unsupported(format!(
                "CUDA Muse-Glimmer DFlash-2 selector_top_k {} exceeds {DFLASH_TOPK_MAX}",
                cfg.selector_top_k
            )));
        }

        let k = |name: &str| module.kernel(name).map_err(failed);
        let scatter_tap = k("dflash2_scatter_tap")?;
        let dflash_rmsnorm = k("dflash2_rmsnorm")?;
        let grouped_conv = k("dflash2_grouped_conv")?;
        let qk_norm_rope = k("dflash2_qk_norm_rope")?;
        let ring_write = k("dflash2_ring_write")?;
        let dflash_attend = k("mg_dflash2_attend")?;
        let topk_stage1 = k("dflash2_topk_stage1")?;
        let topk_stage2 = k("dflash2_topk_stage2")?;
        let candidate_select = k("dflash2_candidate_select")?;

        let mut owned = Vec::new();
        let build = (|| -> Result<_, ModelError> {
            let dev = self.dev;
            let fmt = cfg.weight_format;
            let h = cfg.hidden_size;
            let q_w = cfg.q_dim();
            let kv_w = cfg.kv_dim();
            let inter = cfg.intermediate_size;
            let bs = cfg.block_size;
            let conv_out = 2 * cfg.conv_kernel_size * cfg.num_conv_groups();

            let fc = DevLinear::upload_dflash(dev, &mut owned, draft_weights, "fc", fmt)?;
            let hidden_norm_f32 = upload_f32_from_bf16(dev, &mut owned, draft_weights.bytes("hidden_norm.weight")?)?;
            let norm_f32 = upload_f32_from_bf16(dev, &mut owned, draft_weights.bytes("norm.weight")?)?;
            let hidden_proj_bf16 =
                upload_bytes(dev, &mut owned, draft_weights.bytes("candidate_selector.hidden_projection.weight")?)?;
            let pred_codebook_bf16 =
                upload_bytes(dev, &mut owned, draft_weights.bytes("candidate_selector.predecessor_codebook")?)?;
            let succ_codebook_bf16 =
                upload_bytes(dev, &mut owned, draft_weights.bytes("candidate_selector.successor_codebook")?)?;

            let ring_cap = cfg.sliding_window + MUSE_GLIMMER_DFLASH_RING_SLACK;
            let ring_bytes = ring_cap * kv_w * 2;
            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                let p = format!("layers.{i}");
                let load_conv = |owned: &mut Vec<Buffer>, prefix: &str| -> Result<CudaDraftConv, ModelError> {
                    Ok(CudaDraftConv {
                        base_f32: upload_f32_from_bf16(
                            dev,
                            owned,
                            draft_weights.bytes(&format!("{prefix}.base_kernel"))?,
                        )?,
                        kernel_proj_bf16: upload_bytes(
                            dev,
                            owned,
                            draft_weights.bytes(&format!("{prefix}.kernel_projection.weight"))?,
                        )?,
                    })
                };
                let attn_conv = load_conv(&mut owned, &format!("{p}.attention_conv"))?;
                let mlp_conv = load_conv(&mut owned, &format!("{p}.mlp_conv"))?;
                layers.push(CudaDraftLayer {
                    input_norm_f32: upload_f32_from_bf16(
                        dev,
                        &mut owned,
                        draft_weights.bytes(&format!("{p}.input_layernorm.weight"))?,
                    )?,
                    post_norm_f32: upload_f32_from_bf16(
                        dev,
                        &mut owned,
                        draft_weights.bytes(&format!("{p}.post_attention_layernorm.weight"))?,
                    )?,
                    q_proj: DevLinear::upload_dflash(
                        dev,
                        &mut owned,
                        draft_weights,
                        &format!("{p}.self_attn.q_proj"),
                        fmt,
                    )?,
                    k_proj: DevLinear::upload_dflash(
                        dev,
                        &mut owned,
                        draft_weights,
                        &format!("{p}.self_attn.k_proj"),
                        fmt,
                    )?,
                    v_proj: DevLinear::upload_dflash(
                        dev,
                        &mut owned,
                        draft_weights,
                        &format!("{p}.self_attn.v_proj"),
                        fmt,
                    )?,
                    o_proj: DevLinear::upload_dflash(
                        dev,
                        &mut owned,
                        draft_weights,
                        &format!("{p}.self_attn.o_proj"),
                        fmt,
                    )?,
                    q_norm_f32: upload_f32_from_bf16(
                        dev,
                        &mut owned,
                        draft_weights.bytes(&format!("{p}.self_attn.q_norm.weight"))?,
                    )?,
                    k_norm_f32: upload_f32_from_bf16(
                        dev,
                        &mut owned,
                        draft_weights.bytes(&format!("{p}.self_attn.k_norm.weight"))?,
                    )?,
                    attn_conv,
                    gate_proj: DevLinear::upload_dflash(
                        dev,
                        &mut owned,
                        draft_weights,
                        &format!("{p}.mlp.gate_proj"),
                        fmt,
                    )?,
                    up_proj: DevLinear::upload_dflash(
                        dev,
                        &mut owned,
                        draft_weights,
                        &format!("{p}.mlp.up_proj"),
                        fmt,
                    )?,
                    down_proj: DevLinear::upload_dflash(
                        dev,
                        &mut owned,
                        draft_weights,
                        &format!("{p}.mlp.down_proj"),
                        fmt,
                    )?,
                    mlp_conv,
                    k_ring: alloc_zeroed(dev, &mut owned, ring_bytes)?,
                    v_ring: alloc_zeroed(dev, &mut owned, ring_bytes)?,
                });
            }

            let weight_bytes: usize = owned.iter().map(|b| b.bytes).sum();

            let num_taps = cfg.target_layer_ids.len();
            let tapped_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * num_taps * h * 4)?;
            let ing_proj_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * h * 4)?;
            let ing_ctx_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * h * 4)?;
            let ing_k_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * kv_w * 4)?;
            let ing_v_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * kv_w * 4)?;

            let hidden_buf = alloc_zeroed(dev, &mut owned, bs * h * 4)?;
            let normed_buf = alloc_zeroed(dev, &mut owned, bs * h * 4)?;
            let conv_proj_buf = alloc_zeroed(dev, &mut owned, bs * conv_out * 4)?;
            let pre_sub_buf = alloc_zeroed(dev, &mut owned, bs * h * 4)?;
            let q_buf = alloc_zeroed(dev, &mut owned, bs * q_w * 4)?;
            let k_draft_buf = alloc_zeroed(dev, &mut owned, bs * kv_w * 4)?;
            let v_draft_buf = alloc_zeroed(dev, &mut owned, bs * kv_w * 4)?;
            let attn_raw_buf = alloc_zeroed(dev, &mut owned, bs * q_w * 4)?;
            let attn_proj_buf = alloc_zeroed(dev, &mut owned, bs * h * 4)?;
            let gate_buf = alloc_zeroed(dev, &mut owned, bs * inter * 4)?;
            let up_buf = alloc_zeroed(dev, &mut owned, bs * inter * 4)?;
            let mlp_out_buf = alloc_zeroed(dev, &mut owned, bs * h * 4)?;
            let final_hidden_buf = alloc_zeroed(dev, &mut owned, bs * h * 4)?;

            let max_slots = cfg.max_proposals();
            let blocks_per_row = cfg.vocab_size.div_ceil(DFLASH_TOPK_CHUNK);
            let part_elems = max_slots * blocks_per_row * cfg.selector_top_k;
            let part_ids_buf = alloc_zeroed(dev, &mut owned, part_elems * 4)?;
            let part_vals_buf = alloc_zeroed(dev, &mut owned, part_elems * 4)?;
            let cand_ids_buf = alloc_zeroed(dev, &mut owned, max_slots * cfg.selector_top_k * 4)?;
            let unary_logits_buf = alloc_zeroed(dev, &mut owned, max_slots * cfg.selector_top_k * 4)?;
            let h_proj_buf = alloc_zeroed(dev, &mut owned, max_slots * cfg.selector_rank * 4)?;
            let out_tokens_buf = alloc_zeroed(dev, &mut owned, max_slots * 4)?;
            let draft_meta_buf = alloc_zeroed(dev, &mut owned, 16 + bs * 4)?;

            dev.synchronize().map_err(failed)?;

            Ok(CudaDFlashState {
                cfg,
                ring_cap,
                weight_bytes,
                written: 0,
                valid_from: 0,
                scatter_tap,
                dflash_rmsnorm,
                grouped_conv,
                qk_norm_rope,
                ring_write,
                dflash_attend,
                topk_stage1,
                topk_stage2,
                candidate_select,
                fc,
                hidden_norm_f32,
                norm_f32,
                layers,
                hidden_proj_bf16,
                pred_codebook_bf16,
                succ_codebook_bf16,
                tapped_buf,
                ing_proj_buf,
                ing_ctx_buf,
                ing_k_buf,
                ing_v_buf,
                hidden_buf,
                normed_buf,
                conv_proj_buf,
                pre_sub_buf,
                q_buf,
                k_draft_buf,
                v_draft_buf,
                attn_raw_buf,
                attn_proj_buf,
                gate_buf,
                up_buf,
                mlp_out_buf,
                final_hidden_buf,
                part_ids_buf,
                part_vals_buf,
                cand_ids_buf,
                unary_logits_buf,
                h_proj_buf,
                out_tokens_buf,
                draft_meta_buf,
                draft_graphs: HashMap::new(),
                owned: Vec::new(),
            })
        })();

        let state = match build {
            Ok(mut s) => {
                s.owned = owned;
                s
            }
            Err(e) => {
                for buf in owned {
                    let _ = self.dev.free(buf);
                }
                return Err(e);
            }
        };

        // Free any previously attached drafter and invalidate captured target verify graphs.
        for (_, exec) in self.verify_graphs.drain() {
            let _ = self.dev.destroy_graph(exec);
        }
        for (_, exec) in self.verify_topk_graphs.drain() {
            let _ = self.dev.destroy_graph(exec);
        }
        for (_, exec) in self.verify_logits_graphs.drain() {
            let _ = self.dev.destroy_graph(exec);
        }
        if let Some(mut prev) = self.drafter.take() {
            for (_, exec) in prev.draft_graphs.drain() {
                let _ = self.dev.destroy_graph(exec);
            }
            for buf in prev.owned.drain(..) {
                let _ = self.dev.free(buf);
            }
        }

        // Grow 3-piece NVFP4 activation scratch if `fc` input (`num_taps * hidden`) exceeds current capacity.
        let fc_in = state.cfg.target_layer_ids.len() * state.cfg.hidden_size;
        if fc_in > self.act_max_cols {
            let need_cols = fc_in.next_multiple_of(64);
            let codes = alloc_zeroed(self.dev, &mut self.owned, NVFP4_ACT_PIECES * PREFILL_CHUNK * (need_cols / 2))?;
            let scales = alloc_zeroed(self.dev, &mut self.owned, NVFP4_ACT_PIECES * PREFILL_CHUNK * (need_cols / 16))?;
            self.act_codes_buf = codes;
            self.act_scales_buf = scales;
            self.act_max_cols = need_cols;
        }

        let mut tap_slot = vec![None; self.cfg.num_hidden_layers];
        for (slot, &lid) in state.cfg.target_layer_ids.iter().enumerate() {
            tap_slot[lid] = Some(slot);
        }
        self.tap_slot = tap_slot;
        self.drafter = Some(state);
        self.reset();
        Ok(())
    }

    fn quantize_acts(&self, x_handle: u64, batch: usize, cols: usize) -> Result<(), ModelError> {
        debug_assert!(cols.is_multiple_of(64) && cols <= self.act_max_cols && batch <= PREFILL_CHUNK);
        let mut xh = x_handle;
        let mut ch = self.act_codes_buf.handle;
        let mut sh = self.act_scales_buf.handle;
        let mut gsh = self.act_gscales_buf.handle;
        let mut nv = batch as u32;
        let mut c = cols as u32;
        let mut args = [ptr(&mut xh), ptr(&mut ch), ptr(&mut sh), ptr(&mut gsh), num(&mut nv), num(&mut c)];
        // SAFETY: `act_codes_buf`, `act_scales_buf`, and `act_gscales_buf` are sized for `PREFILL_CHUNK * act_max_cols`.
        if cols <= 8192 {
            unsafe { self.nvfp4_quantize_acts.launch_with_smem((nv, 1, 1), (512, 1, 1), (cols * 4) as u32, &mut args) }
                .map_err(failed)
        } else if cols <= 24_576 {
            unsafe {
                self.nvfp4_quantize_acts_smem.launch_with_smem((nv, 1, 1), (512, 1, 1), (cols * 4) as u32, &mut args)
            }
            .map_err(failed)
        } else {
            unsafe { self.nvfp4_quantize_acts_wide.launch((nv, 1, 1), (512, 1, 1), &mut args) }.map_err(failed)
        }
    }

    fn launch_mma_linear_prequant(
        &self,
        lin: DevLinear,
        y_handle: u64,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let DevLinear::Nvfp4 { codes, scales, scale2 } = lin else {
            unreachable!("launch_mma_linear_prequant requires DevLinear::Nvfp4")
        };
        let mut wch = codes.handle;
        let mut wsh = scales.handle;
        let mut s2 = scale2;
        let mut ach = self.act_codes_buf.handle;
        let mut ash = self.act_scales_buf.handle;
        let mut agsh = self.act_gscales_buf.handle;
        let mut yh = y_handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let mut args = [
            ptr(&mut wch),
            ptr(&mut wsh),
            real(&mut s2),
            ptr(&mut ach),
            ptr(&mut ash),
            ptr(&mut agsh),
            ptr(&mut yh),
            num(&mut r),
            num(&mut c),
            num(&mut b),
        ];
        // SAFETY: `rows` and `cols` are multiples of 64; weight and pre-quantized activation buffers cover `(rows, cols, batch)`.
        if batch <= 16 && cols.is_multiple_of(512) {
            if rows.is_multiple_of(32) {
                let m_tiles = rows / 32;
                let k_tiles = cols / 512;
                let split_k = if (m_tiles <= 64 && k_tiles >= 8) || (m_tiles <= 256 && k_tiles >= 16) {
                    4usize
                } else if m_tiles <= 256 && k_tiles >= 4 {
                    2usize
                } else {
                    1usize
                };
                if split_k > 1 && split_k * batch * rows <= self.mma_splitk_cap {
                    let mut ph = self.mma_splitk_buf.handle;
                    let mut sk = split_k as u32;
                    let mut args_sk = [
                        ptr(&mut wch),
                        ptr(&mut wsh),
                        real(&mut s2),
                        ptr(&mut ach),
                        ptr(&mut ash),
                        ptr(&mut agsh),
                        ptr(&mut ph),
                        num(&mut r),
                        num(&mut c),
                        num(&mut b),
                        num(&mut sk),
                    ];
                    // SAFETY: `mma_splitk_buf` holds at least `split_k * batch * rows` floats and `k_tiles >= split_k`.
                    unsafe {
                        self.nvfp4_mma_gemm_b16_k128_m32_splitk.launch(
                            (m_tiles as u32, sk, 1),
                            (128, 1, 1),
                            &mut args_sk,
                        )
                    }
                    .map_err(failed)?;
                    let mut n_elems = (batch * rows) as u32;
                    let n4_blocks = (n_elems / 4).div_ceil(256);
                    let mut args_red = [ptr(&mut ph), ptr(&mut yh), num(&mut n_elems), num(&mut sk)];
                    // SAFETY: `rows % 32 == 0` guarantees `n_elems % 4 == 0`; `mma_splitk_buf` and `y_handle` cover `n_elems`.
                    unsafe { self.splitk_reduce.launch((n4_blocks, 1, 1), (256, 1, 1), &mut args_red) }.map_err(failed)
                } else {
                    unsafe { self.nvfp4_mma_gemm_b16_k128_m32.launch((r / 32, 1, 1), (128, 1, 1), &mut args) }
                        .map_err(failed)
                }
            } else {
                unsafe { self.nvfp4_mma_gemm_b16_k128.launch((r / 16, 1, 1), (128, 1, 1), &mut args) }.map_err(failed)
            }
        } else if batch <= 16 {
            unsafe { self.nvfp4_mma_gemm_b16.launch((r / 64, 1, 1), (128, 1, 1), &mut args) }.map_err(failed)
        } else if batch > 32 && rows.is_multiple_of(128) && cols.is_multiple_of(128) {
            unsafe {
                self.nvfp4_mma_gemm_m128n64_k128.launch_with_smem(
                    (b.div_ceil(64), r / 128, 1),
                    (256, 1, 1),
                    SMEM_M128N64_K128,
                    &mut args,
                )
            }
            .map_err(failed)
        } else if rows.is_multiple_of(128) && cols.is_multiple_of(128) {
            unsafe { self.nvfp4_mma_gemm_m128_k128.launch((b.div_ceil(32), r / 128, 1), (128, 1, 1), &mut args) }
                .map_err(failed)
        } else if cols.is_multiple_of(128) {
            unsafe { self.nvfp4_mma_gemm_k128.launch((b.div_ceil(64), r / 64, 1), (128, 1, 1), &mut args) }
                .map_err(failed)
        } else {
            unsafe { self.nvfp4_mma_gemm.launch((b.div_ceil(64), r / 64, 1), (128, 1, 1), &mut args) }.map_err(failed)
        }
    }

    fn launch_mma_gate_up_swiglu_prequant(
        &self,
        gate: DevLinear,
        up: DevLinear,
        y_handle: u64,
        inter: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let (
            DevLinear::Nvfp4 { codes: gc, scales: gs, scale2: gs2 },
            DevLinear::Nvfp4 { codes: uc, scales: us, scale2: us2 },
        ) = (gate, up)
        else {
            unreachable!("launch_mma_gate_up_swiglu_prequant requires DevLinear::Nvfp4")
        };
        let mut gch = gc.handle;
        let mut gsh = gs.handle;
        let mut gs2v = gs2;
        let mut uch = uc.handle;
        let mut ush = us.handle;
        let mut us2v = us2;
        let mut ach = self.act_codes_buf.handle;
        let mut ash = self.act_scales_buf.handle;
        let mut agsh = self.act_gscales_buf.handle;
        let mut yh = y_handle;
        let mut iv = inter as u32;
        let mut cv = cols as u32;
        let mut bv = batch as u32;
        let mut args = [
            ptr(&mut gch),
            ptr(&mut gsh),
            real(&mut gs2v),
            ptr(&mut uch),
            ptr(&mut ush),
            real(&mut us2v),
            ptr(&mut ach),
            ptr(&mut ash),
            ptr(&mut agsh),
            ptr(&mut yh),
            num(&mut iv),
            num(&mut cv),
            num(&mut bv),
        ];
        // SAFETY: `inter` and `cols` are multiples of 64; weight, activation, and output buffers cover `(inter, cols, batch)`.
        if batch <= 16 && cols.is_multiple_of(512) {
            unsafe { self.nvfp4_mma_gate_up_b16_k128.launch((iv / 16, 1, 1), (128, 1, 1), &mut args) }.map_err(failed)
        } else if batch <= 16 {
            unsafe { self.nvfp4_mma_gate_up_b16.launch((iv / 64, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)
        } else if batch > 32 && cols.is_multiple_of(128) {
            unsafe {
                self.nvfp4_mma_gate_up_swiglu_n64_k128.launch_with_smem(
                    (bv.div_ceil(64), iv / 64, 1),
                    (256, 1, 1),
                    SMEM_M128N64_K128,
                    &mut args,
                )
            }
            .map_err(failed)
        } else if cols.is_multiple_of(128) {
            unsafe { self.nvfp4_mma_gate_up_swiglu_k128.launch((bv.div_ceil(32), iv / 64, 1), (128, 1, 1), &mut args) }
                .map_err(failed)
        } else {
            unsafe { self.nvfp4_mma_gate_up_swiglu.launch((bv.div_ceil(64), iv / 64, 1), (256, 1, 1), &mut args) }
                .map_err(failed)
        }
    }

    fn launch_linear(
        &self,
        lin: DevLinear,
        x_handle: u64,
        y_handle: u64,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let grid = (r.div_ceil(8), b.div_ceil(TILE_B), 1);
        let mut xh = x_handle;
        let mut yh = y_handle;
        match lin {
            DevLinear::Nvfp4 { codes, scales, scale2 } if batch == 1 && cols.is_multiple_of(32) => {
                let mut ch = codes.handle;
                let mut sh = scales.handle;
                let mut s2 = scale2;
                let mut args =
                    [ptr(&mut ch), ptr(&mut sh), real(&mut s2), ptr(&mut xh), ptr(&mut yh), num(&mut r), num(&mut c)];
                // SAFETY: `codes`, `scales`, `x_handle`, and `y_handle` are valid device allocations
                // sized for `(rows, cols)` NVFP4 weights with `cols % 32 == 0` and 1 activation row.
                unsafe { self.nvfp4_gemv_b1.launch((r.div_ceil(8), 1, 1), (256, 1, 1), &mut args) }.map_err(failed)
            }
            DevLinear::Nvfp4 { .. } if batch >= MMA_MIN_BATCH && rows.is_multiple_of(64) && cols.is_multiple_of(64) => {
                self.quantize_acts(x_handle, batch, cols)?;
                self.launch_mma_linear_prequant(lin, y_handle, rows, cols, batch)
            }
            DevLinear::Nvfp4 { codes, scales, scale2 } if batch >= 8 => {
                let mut ch = codes.handle;
                let mut sh = scales.handle;
                let mut s2 = scale2;
                let mut args = [
                    ptr(&mut ch),
                    ptr(&mut sh),
                    real(&mut s2),
                    ptr(&mut xh),
                    ptr(&mut yh),
                    num(&mut r),
                    num(&mut c),
                    num(&mut b),
                ];
                // SAFETY: `codes`, `scales`, `x_handle`, and `y_handle` are valid device allocations
                // sized for `(rows, cols)` NVFP4 weights (`cols % 16 == 0`) and `(batch, cols/rows)` activations.
                unsafe { self.nvfp4_gemm_tc.launch((r.div_ceil(64), b.div_ceil(64), 1), (256, 1, 1), &mut args) }
                    .map_err(failed)
            }
            DevLinear::Nvfp4 { codes, scales, scale2 } => {
                let mut ch = codes.handle;
                let mut sh = scales.handle;
                let mut s2 = scale2;
                let mut args = [
                    ptr(&mut ch),
                    ptr(&mut sh),
                    real(&mut s2),
                    ptr(&mut xh),
                    ptr(&mut yh),
                    num(&mut r),
                    num(&mut c),
                    num(&mut b),
                ];
                // SAFETY: `codes`, `scales`, `x_handle`, and `y_handle` are valid device allocations
                // sized for `(rows, cols)` NVFP4 weights and `(batch, cols/rows)` f32 activations.
                unsafe { self.nvfp4_gemm.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
            DevLinear::Bf16 { weight } if (2..=16).contains(&batch) && cols.is_multiple_of(8) => {
                let mut wh = weight.handle;
                let mut args = [ptr(&mut wh), ptr(&mut xh), ptr(&mut yh), num(&mut r), num(&mut c), num(&mut b)];
                // SAFETY: `weight`, `x_handle`, and `y_handle` are valid device allocations sized
                // for `(rows, cols)` BF16 weights (`cols % 8 == 0`) and `batch <= 16` rows.
                unsafe { self.bf16_gemm_b16.launch((r.div_ceil(16), 1, 1), (256, 1, 1), &mut args) }.map_err(failed)
            }
            DevLinear::Bf16 { weight } => {
                let mut wh = weight.handle;
                let mut args = [ptr(&mut wh), ptr(&mut xh), ptr(&mut yh), num(&mut r), num(&mut c), num(&mut b)];
                // SAFETY: `weight`, `x_handle`, and `y_handle` are valid device allocations sized
                // for `(rows, cols)` BF16 weights and `(batch, cols/rows)` f32 activations.
                unsafe { self.bf16_gemm.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
        }
    }

    fn launch_gate_up_swiglu(
        &self,
        layer: &CudaLayer,
        x_handle: u64,
        y_handle: u64,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut r = self.cfg.intermediate_size as u32;
        let mut c = self.cfg.hidden_size as u32;
        let mut b = batch as u32;
        let grid = (r.div_ceil(8), b.div_ceil(TILE_B), 1);
        let mut xh = x_handle;
        let mut yh = y_handle;
        match (layer.mlp_gate_proj, layer.mlp_up_proj) {
            (
                DevLinear::Nvfp4 { codes: gc, scales: gs, scale2: gs2 },
                DevLinear::Nvfp4 { codes: uc, scales: us, scale2: us2 },
            ) if batch == 1 && self.cfg.hidden_size.is_multiple_of(32) => {
                let mut gch = gc.handle;
                let mut gsh = gs.handle;
                let mut gs2v = gs2;
                let mut uch = uc.handle;
                let mut ush = us.handle;
                let mut us2v = us2;
                let mut args = [
                    ptr(&mut gch),
                    ptr(&mut gsh),
                    real(&mut gs2v),
                    ptr(&mut uch),
                    ptr(&mut ush),
                    real(&mut us2v),
                    ptr(&mut xh),
                    ptr(&mut yh),
                    num(&mut r),
                    num(&mut c),
                ];
                // SAFETY: gate and up NVFP4 buffers, `x_handle`, and `y_handle` are valid device
                // allocations sized for `(inter, hidden)` with `hidden % 32 == 0` and 1 activation row.
                unsafe { self.nvfp4_gate_up_swiglu_b1.launch((r.div_ceil(8), 1, 1), (256, 1, 1), &mut args) }
                    .map_err(failed)
            }
            (
                DevLinear::Nvfp4 { codes: gc, scales: gs, scale2: gs2 },
                DevLinear::Nvfp4 { codes: uc, scales: us, scale2: us2 },
            ) => {
                let mut gch = gc.handle;
                let mut gsh = gs.handle;
                let mut gs2v = gs2;
                let mut uch = uc.handle;
                let mut ush = us.handle;
                let mut us2v = us2;
                let mut args = [
                    ptr(&mut gch),
                    ptr(&mut gsh),
                    real(&mut gs2v),
                    ptr(&mut uch),
                    ptr(&mut ush),
                    real(&mut us2v),
                    ptr(&mut xh),
                    ptr(&mut yh),
                    num(&mut r),
                    num(&mut c),
                    num(&mut b),
                ];
                // SAFETY: gate and up NVFP4 buffers, `x_handle`, and `y_handle` are valid device
                // allocations sized for `(inter, hidden)` and `batch` rows.
                unsafe { self.nvfp4_gate_up_swiglu.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
            (DevLinear::Bf16 { weight: gw }, DevLinear::Bf16 { weight: uw }) => {
                let mut gwh = gw.handle;
                let mut uwh = uw.handle;
                let mut args =
                    [ptr(&mut gwh), ptr(&mut uwh), ptr(&mut xh), ptr(&mut yh), num(&mut r), num(&mut c), num(&mut b)];
                // SAFETY: gate and up BF16 buffers, `x_handle`, and `y_handle` are valid device
                // allocations sized for `(inter, hidden)` and `batch` rows.
                unsafe { self.bf16_gate_up_swiglu.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
            _ => unreachable!("gate and up projections always share the model weight format"),
        }
    }

    fn launch_embed_from_buf(
        &self,
        tok_ids_handle: u64,
        batch: usize,
        out_handle: u64,
        apply_norm: bool,
    ) -> Result<(), ModelError> {
        debug_assert!(batch > 0 && batch <= PREFILL_CHUNK);
        let mut th = tok_ids_handle;
        let mut oh = out_handle;
        let mut h = self.cfg.hidden_size as u32;
        let mut eps = self.cfg.rms_norm_eps;
        let mut norm_flag = u32::from(apply_norm);
        let grid = (batch as u32, 1, 1);

        match self.embed {
            DevLinear::Nvfp4 { codes, scales, scale2 } => {
                let mut ch = codes.handle;
                let mut sh = scales.handle;
                let mut s2 = scale2;
                let mut args = [
                    ptr(&mut ch),
                    ptr(&mut sh),
                    real(&mut s2),
                    ptr(&mut th),
                    ptr(&mut oh),
                    num(&mut h),
                    real(&mut eps),
                    num(&mut norm_flag),
                ];
                // SAFETY: `codes`, `scales`, `tok_ids_handle`, and `out_handle` are valid device
                // buffers and every token id was bounds-checked against `vocab_size`.
                unsafe { self.embed_nvfp4_norm.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
            DevLinear::Bf16 { weight } => {
                let mut wh = weight.handle;
                let mut args =
                    [ptr(&mut wh), ptr(&mut th), ptr(&mut oh), num(&mut h), real(&mut eps), num(&mut norm_flag)];
                // SAFETY: `weight`, `tok_ids_handle`, and `out_handle` are valid device buffers and
                // every token id was bounds-checked against `vocab_size`.
                unsafe { self.embed_bf16_norm.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
        }
    }

    fn launch_embed(&self, tokens: &[u32], out_handle: u64, apply_norm: bool) -> Result<(), ModelError> {
        let batch = tokens.len();
        debug_assert!(batch > 0 && batch <= PREFILL_CHUNK);
        let mut raw_bytes = Vec::with_capacity(batch * 4);
        for &t in tokens {
            if (t as usize) >= self.cfg.vocab_size {
                return Err(ModelError::Format(format!(
                    "token id {t} out of range for vocab_size {}",
                    self.cfg.vocab_size
                )));
            }
            raw_bytes.extend_from_slice(&t.to_le_bytes());
        }
        self.dev.upload(&self.tok_ids_buf, &raw_bytes).map_err(failed)?;
        self.launch_embed_from_buf(self.tok_ids_buf.handle, batch, out_handle, apply_norm)
    }

    fn tc_decode_splits(eff_kv: usize, batch: usize) -> u32 {
        if eff_kv < 128 {
            1
        } else if eff_kv < 512 {
            4
        } else if batch <= 4 {
            if eff_kv >= 2048 {
                32
            } else {
                16
            }
        } else if batch <= 16 {
            if eff_kv >= 4096 {
                16
            } else {
                8
            }
        } else {
            8
        }
    }

    fn launch_post_norm_res_pre_norm_q3p(
        &self,
        post_w: u64,
        pre_w: u64,
        pre_centered: u32,
        batch: usize,
    ) -> Result<(), ModelError> {
        let h = self.cfg.hidden_size;
        debug_assert!(h <= 8192 && h.is_multiple_of(64) && batch <= PREFILL_CHUNK);
        let mut xh = self.x_buf.handle;
        let mut dh = self.delta_buf.handle;
        let mut pw = post_w;
        let mut nw = pre_w;
        let mut ch = self.act_codes_buf.handle;
        let mut sh = self.act_scales_buf.handle;
        let mut gsh = self.act_gscales_buf.handle;
        let mut h_u32 = h as u32;
        let mut post_eps = self.cfg.post_norm_eps;
        let mut pre_eps = self.cfg.rms_norm_eps;
        let mut pc = pre_centered;
        let mut b_u32 = batch as u32;
        let mut args = [
            ptr(&mut xh),
            ptr(&mut dh),
            ptr(&mut pw),
            ptr(&mut nw),
            ptr(&mut ch),
            ptr(&mut sh),
            ptr(&mut gsh),
            num(&mut h_u32),
            real(&mut post_eps),
            real(&mut pre_eps),
            num(&mut pc),
            num(&mut b_u32),
        ];
        // SAFETY: `x_buf`, `delta_buf`, norm weights, and 3-piece NVFP4 activation scratch buffers
        // cover `batch * hidden` elements with `hidden <= 8192` and `hidden % 64 == 0`.
        unsafe {
            self.post_norm_res_pre_norm_q3p.launch_with_smem((b_u32, 1, 1), (512, 1, 1), (h * 4) as u32, &mut args)
        }
        .map_err(failed)
    }

    fn launch_lm_head_b16_argmax_prequant(&self, batch: usize, acts_prequant: bool) -> Result<(), ModelError> {
        let DevLinear::Nvfp4 { codes, scales, scale2 } = self.lm_head else {
            unreachable!("launch_lm_head_b16_argmax_prequant requires NVFP4 lm_head");
        };
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        if !acts_prequant {
            self.quantize_acts(self.normed_buf.handle, batch, h)?;
        }
        let mut wch = codes.handle;
        let mut wsh = scales.handle;
        let mut s2 = scale2;
        let mut ach = self.act_codes_buf.handle;
        let mut ash = self.act_scales_buf.handle;
        let mut agsh = self.act_gscales_buf.handle;
        let mut bvh = self.lm_argmax_vals_buf.handle;
        let mut bih = self.lm_argmax_ids_buf.handle;
        let mut vv = vocab as u32;
        let mut cv = h as u32;
        let mut bv = batch as u32;
        let mut om = self.cfg.output_multiplier;
        let mut sc = self.cfg.final_logit_softcapping;
        let use_m32 = vocab.is_multiple_of(32);
        let mut n_tiles = if use_m32 { vocab / 32 } else { vocab / 16 } as u32;
        let mut args1 = [
            ptr(&mut wch),
            ptr(&mut wsh),
            real(&mut s2),
            ptr(&mut ach),
            ptr(&mut ash),
            ptr(&mut agsh),
            ptr(&mut bvh),
            ptr(&mut bih),
            num(&mut vv),
            num(&mut cv),
            num(&mut bv),
            real(&mut om),
            real(&mut sc),
        ];
        // SAFETY: `vocab % 16 == 0`, `h % 512 == 0`, `batch <= 16`, and `lm_argmax_{vals,ids}_buf`
        // hold `MAX_VERIFY_BATCH * (vocab / 16)` elements.
        if use_m32 {
            unsafe { self.nvfp4_mma_gemm_b16_k128_argmax_m32.launch((n_tiles, 1, 1), (128, 1, 1), &mut args1) }
                .map_err(failed)?;
        } else {
            unsafe { self.nvfp4_mma_gemm_b16_k128_argmax.launch((n_tiles, 1, 1), (128, 1, 1), &mut args1) }
                .map_err(failed)?;
        }
        let mut outh = self.argmax_out_buf.handle;
        let mut args2 = [ptr(&mut bvh), ptr(&mut bih), ptr(&mut outh), num(&mut n_tiles)];
        // SAFETY: `lm_argmax_{vals,ids}_buf` and `argmax_out_buf` cover `batch` rows of `n_tiles`.
        unsafe { self.argmax_stage2.launch((1, bv, 1), (256, 1, 1), &mut args2) }.map_err(failed)
    }

    fn launch_lm_head_b16_softcap_prequant(
        &self,
        x_handle: u64,
        batch: usize,
        acts_prequant: bool,
        out_mult: f32,
        softcap: f32,
    ) -> Result<(), ModelError> {
        let DevLinear::Nvfp4 { codes, scales, scale2 } = self.lm_head else {
            unreachable!("launch_lm_head_b16_softcap_prequant requires NVFP4 lm_head");
        };
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        if !acts_prequant {
            self.quantize_acts(x_handle, batch, h)?;
        }
        let mut wch = codes.handle;
        let mut wsh = scales.handle;
        let mut s2 = scale2;
        let mut ach = self.act_codes_buf.handle;
        let mut ash = self.act_scales_buf.handle;
        let mut agsh = self.act_gscales_buf.handle;
        let mut lh = self.logits_buf.handle;
        let mut vv = vocab as u32;
        let mut cv = h as u32;
        let mut bv = batch as u32;
        let mut om = out_mult;
        let mut sc = softcap;
        let mut args = [
            ptr(&mut wch),
            ptr(&mut wsh),
            real(&mut s2),
            ptr(&mut ach),
            ptr(&mut ash),
            ptr(&mut agsh),
            ptr(&mut lh),
            num(&mut vv),
            num(&mut cv),
            num(&mut bv),
            real(&mut om),
            real(&mut sc),
        ];
        // SAFETY: `vocab % 32 == 0`, `h % 512 == 0`, `batch <= 16`, and `logits_buf` holds `MAX_VERIFY_BATCH * vocab` floats.
        unsafe { self.nvfp4_mma_gemm_b16_k128_softcap_m32.launch((vv / 32, 1, 1), (128, 1, 1), &mut args) }
            .map_err(failed)
    }

    fn launch_topk_batch(&self, batch: usize, keep: usize) -> Result<(), ModelError> {
        let vocab = self.cfg.vocab_size;
        let blocks_per_row = vocab.div_ceil(MG_TOPK_CHUNK);
        debug_assert!(blocks_per_row <= MG_TOPK_MAX_BLOCKS && (1..=MG_VERIFY_TOPK_MAX).contains(&keep));
        let mut lh = self.logits_buf.handle;
        let mut pids = self.topk_part_ids_buf.handle;
        let mut pvals = self.topk_part_vals_buf.handle;
        let mut vv = vocab as u32;
        let mut kv = keep as u32;
        let mut bpr = blocks_per_row as u32;
        let b_u32 = batch as u32;
        let mut args1 = [ptr(&mut lh), ptr(&mut pids), ptr(&mut pvals), num(&mut vv), num(&mut kv), num(&mut bpr)];
        // SAFETY: `logits_buf` and `topk_part_{ids,vals}_buf` cover `batch <= MAX_VERIFY_BATCH` rows.
        unsafe { self.topk_stage1.launch((bpr, b_u32, 1), (256, 1, 1), &mut args1) }.map_err(failed)?;

        let mut oids = self.topk_out_ids_buf.handle;
        let mut ovals = self.topk_out_vals_buf.handle;
        let mut args2 = [ptr(&mut pids), ptr(&mut pvals), ptr(&mut oids), ptr(&mut ovals), num(&mut bpr), num(&mut kv)];
        // SAFETY: `topk_part_{ids,vals}_buf` and `topk_out_{ids,vals}_buf` cover `batch` rows and `blocks_per_row <= 1024`.
        unsafe { self.topk_stage2.launch((b_u32, 1, 1), (256, 1, 1), &mut args2) }.map_err(failed)
    }

    fn download_topk_batch(&self, batch: usize, keep: usize) -> Result<Vec<Vec<(u32, f32)>>, ModelError> {
        let n = batch * keep;
        let mut id_bytes = vec![0u8; n * 4];
        let mut val_bytes = vec![0u8; n * 4];
        let id_view = Buffer { bytes: id_bytes.len(), handle: self.topk_out_ids_buf.handle };
        let val_view = Buffer { bytes: val_bytes.len(), handle: self.topk_out_vals_buf.handle };
        self.dev.download(&id_view, &mut id_bytes).map_err(failed)?;
        self.dev.download(&val_view, &mut val_bytes).map_err(failed)?;
        let ids = id_bytes.as_chunks::<4>().0;
        let vals = val_bytes.as_chunks::<4>().0;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            let mut row = Vec::with_capacity(keep);
            for j in 0..keep {
                let idx = b * keep + j;
                row.push((u32::from_le_bytes(ids[idx]), f32::from_le_bytes(vals[idx])));
            }
            out.push(row);
        }
        Ok(out)
    }

    /// Launches all decoder layers for `batch` embeddings already resident in `self.x_buf`.
    /// When `d_start_pos_handle != 0`, position-dependent kernels read `*d_start_pos` from device
    /// memory so the launch sequence can be captured into a CUDA graph and replayed across steps.
    /// Returns `true` when the final layer's output was fused directly into `act_{codes,scales,gscales}_buf`.
    fn launch_forward_layers(
        &self,
        start_pos: usize,
        batch: usize,
        d_start_pos_handle: u64,
        skip_drafter: bool,
        final_quantize_acts: bool,
    ) -> Result<bool, ModelError> {
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let q_dim = self.cfg.q_dim();
        let kv_dim = self.cfg.kv_dim();
        let n_layers = self.layers.len();

        let mut h_u32 = h as u32;
        let mut eps = self.cfg.rms_norm_eps;
        let mut post_eps = self.cfg.post_norm_eps;
        let mut n_heads = self.cfg.num_attention_heads as u32;
        let mut n_kv = self.cfg.num_key_value_heads as u32;
        let mut hd = self.cfg.head_dim as u32;
        let mut qk_scale = self.cfg.qk_scale_factor;
        let mut sp = start_pos as u32;
        let mut dsp = d_start_pos_handle;
        let b_u32 = batch as u32;

        // Initial pre-attention centered RMSNorm for layer 0.
        {
            let mut xh = self.x_buf.handle;
            let mut wh = self.layers[0].input_norm.handle;
            let mut nh = self.normed_buf.handle;
            let mut centered = 1u32;
            let mut args =
                [ptr(&mut xh), ptr(&mut wh), ptr(&mut nh), num(&mut h_u32), real(&mut eps), num(&mut centered)];
            // SAFETY: `x_buf`, `input_norm`, and `normed_buf` cover `batch * hidden` elements.
            unsafe { self.rmsnorm.launch((b_u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        let use_mma_qkv = batch >= MMA_MIN_BATCH
            && self.cfg.weight_format == MuseGlimmerWeightFormat::ModelOptNvfp4
            && h.is_multiple_of(64);
        let use_mma_mlp = batch >= MMA_MIN_BATCH
            && self.cfg.weight_format == MuseGlimmerWeightFormat::ModelOptNvfp4
            && h.is_multiple_of(64)
            && inter.is_multiple_of(64);
        let can_fuse_norm_q3p = batch >= MMA_MIN_BATCH
            && self.cfg.weight_format == MuseGlimmerWeightFormat::ModelOptNvfp4
            && h <= 8192
            && h.is_multiple_of(64);

        let mut qkv_prequant = false;
        let mut final_prequant = false;

        for li in 0..n_layers {
            let layer = &self.layers[li];

            // 1. Q, K, V, and attention output gate projections (fused single launch when aligned,
            // otherwise quantize normed_buf once and dispatch separate MMA/GEMV projections).
            match layer.qkvg {
                CudaQkvg::Fused { codes, scales, q_scale2, k_scale2, v_scale2, g_scale2 } => {
                    let total_rows = (2 * q_dim + 2 * kv_dim) as u32;
                    let mut wch = codes.handle;
                    let mut wsh = scales.handle;
                    let mut qs2 = q_scale2;
                    let mut ks2 = k_scale2;
                    let mut vs2 = v_scale2;
                    let mut gs2 = g_scale2;
                    let mut yq = self.q_buf.handle;
                    let mut yk = self.k_buf.handle;
                    let mut yv = self.v_buf.handle;
                    let mut yg = self.attn_gate_buf.handle;
                    let mut qd = q_dim as u32;
                    let mut kvd = kv_dim as u32;
                    let mut cv = h as u32;
                    if batch == 1 {
                        let mut xh = self.normed_buf.handle;
                        let mut args = [
                            ptr(&mut wch),
                            ptr(&mut wsh),
                            real(&mut qs2),
                            real(&mut ks2),
                            real(&mut vs2),
                            real(&mut gs2),
                            ptr(&mut xh),
                            ptr(&mut yq),
                            ptr(&mut yk),
                            ptr(&mut yv),
                            ptr(&mut yg),
                            num(&mut qd),
                            num(&mut kvd),
                            num(&mut cv),
                        ];
                        // SAFETY: fused `[q, k, v, gate]` weights and output buffers cover `q_dim`, `kv_dim`, `h` (`h % 512 == 0`).
                        unsafe { self.nvfp4_gemv_b1_qkvg.launch((total_rows / 8, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(failed)?;
                    } else {
                        if !qkv_prequant {
                            self.quantize_acts(self.normed_buf.handle, batch, h)?;
                        }
                        let mut ach = self.act_codes_buf.handle;
                        let mut ash = self.act_scales_buf.handle;
                        let mut agsh = self.act_gscales_buf.handle;
                        let mut bv = b_u32;
                        let mut args = [
                            ptr(&mut wch),
                            ptr(&mut wsh),
                            real(&mut qs2),
                            real(&mut ks2),
                            real(&mut vs2),
                            real(&mut gs2),
                            ptr(&mut ach),
                            ptr(&mut ash),
                            ptr(&mut agsh),
                            ptr(&mut yq),
                            ptr(&mut yk),
                            ptr(&mut yv),
                            ptr(&mut yg),
                            num(&mut qd),
                            num(&mut kvd),
                            num(&mut cv),
                            num(&mut bv),
                        ];
                        // SAFETY: `q_dim` and `kv_dim` are multiples of 128, `h` is a multiple of 512, and all
                        // pre-quantized activation and Q/K/V/gate output buffers cover `batch` rows.
                        if batch <= 16 {
                            unsafe {
                                self.nvfp4_mma_gemm_b16_k128_qkvg_m32.launch(
                                    (total_rows / 32, 1, 1),
                                    (128, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(failed)?;
                        } else if batch > 32 {
                            unsafe {
                                self.nvfp4_mma_gemm_m128n64_k128_qkvg.launch_with_smem(
                                    (b_u32.div_ceil(64), total_rows / 128, 1),
                                    (256, 1, 1),
                                    SMEM_M128N64_K128,
                                    &mut args,
                                )
                            }
                            .map_err(failed)?;
                        } else {
                            unsafe {
                                self.nvfp4_mma_gemm_m128_k128_qkvg.launch(
                                    (b_u32.div_ceil(32), total_rows / 128, 1),
                                    (128, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(failed)?;
                        }
                    }
                }
                CudaQkvg::Separate { q_proj, k_proj, v_proj, attn_gate_proj } => {
                    if use_mma_qkv {
                        if !qkv_prequant {
                            self.quantize_acts(self.normed_buf.handle, batch, h)?;
                        }
                        if q_dim.is_multiple_of(64) {
                            self.launch_mma_linear_prequant(q_proj, self.q_buf.handle, q_dim, h, batch)?;
                            self.launch_mma_linear_prequant(
                                attn_gate_proj,
                                self.attn_gate_buf.handle,
                                q_dim,
                                h,
                                batch,
                            )?;
                        } else {
                            self.launch_linear(q_proj, self.normed_buf.handle, self.q_buf.handle, q_dim, h, batch)?;
                            self.launch_linear(
                                attn_gate_proj,
                                self.normed_buf.handle,
                                self.attn_gate_buf.handle,
                                q_dim,
                                h,
                                batch,
                            )?;
                        }
                        if kv_dim.is_multiple_of(64) {
                            self.launch_mma_linear_prequant(k_proj, self.k_buf.handle, kv_dim, h, batch)?;
                            self.launch_mma_linear_prequant(v_proj, self.v_buf.handle, kv_dim, h, batch)?;
                        } else {
                            self.launch_linear(k_proj, self.normed_buf.handle, self.k_buf.handle, kv_dim, h, batch)?;
                            self.launch_linear(v_proj, self.normed_buf.handle, self.v_buf.handle, kv_dim, h, batch)?;
                        }
                    } else {
                        self.launch_linear(q_proj, self.normed_buf.handle, self.q_buf.handle, q_dim, h, batch)?;
                        self.launch_linear(k_proj, self.normed_buf.handle, self.k_buf.handle, kv_dim, h, batch)?;
                        self.launch_linear(v_proj, self.normed_buf.handle, self.v_buf.handle, kv_dim, h, batch)?;
                        self.launch_linear(
                            attn_gate_proj,
                            self.normed_buf.handle,
                            self.attn_gate_buf.handle,
                            q_dim,
                            h,
                            batch,
                        )?;
                    }
                }
            }

            // 2. Weightless QK RMSNorm + qk_scale + optional RoPE + BF16 or unit-scale NVFP4 KV write.
            // 3. Causal GQA over ring/global KV + fused sigmoid attention output gating.
            let max_seq_in_chunk = start_pos + batch;
            let eff_kv = if layer.window == 0 { max_seq_in_chunk } else { max_seq_in_chunk.min(layer.window) };
            let is_gqa16_hd128 = self.cfg.head_dim == 128 && self.cfg.kv_groups() == 16;
            let use_tc_prefill_attn = batch >= 32 && is_gqa16_hd128;
            let use_tc_decode_split = !use_tc_prefill_attn && is_gqa16_hd128 && (batch >= 2 || eff_kv >= 128);
            let tc_splits = Self::tc_decode_splits(eff_kv, batch);
            match layer.kv {
                CudaKvStore::Bf16 { k_ring, v_ring } => {
                    let mut qh = self.q_buf.handle;
                    let mut kh = self.k_buf.handle;
                    let mut vh = self.v_buf.handle;
                    let mut krh = k_ring.handle;
                    let mut vrh = v_ring.handle;
                    let mut theta = layer.rope_theta;
                    let mut kv_cap = layer.kv_cap as u32;
                    let mut args = [
                        ptr(&mut qh),
                        ptr(&mut kh),
                        ptr(&mut vh),
                        ptr(&mut krh),
                        ptr(&mut vrh),
                        num(&mut n_heads),
                        num(&mut n_kv),
                        num(&mut hd),
                        real(&mut eps),
                        real(&mut qk_scale),
                        real(&mut theta),
                        num(&mut sp),
                        num(&mut kv_cap),
                        ptr(&mut dsp),
                    ];
                    // SAFETY: all Q/K/V and BF16 ring buffers are sized for `batch` and `kv_cap`; `head_dim <= 128`.
                    unsafe { self.qk_norm_rope_kv_write.launch((n_heads + n_kv, b_u32, 1), (128, 1, 1), &mut args) }
                        .map_err(failed)?;

                    let mut window = layer.window as u32;
                    if use_tc_prefill_attn {
                        let mut gh = self.attn_gate_buf.handle;
                        let mut oh = self.attended_buf.handle;
                        let mut b_arg = b_u32;
                        let mut args_tc = [
                            ptr(&mut qh),
                            ptr(&mut krh),
                            ptr(&mut vrh),
                            ptr(&mut gh),
                            ptr(&mut oh),
                            num(&mut n_heads),
                            num(&mut n_kv),
                            num(&mut kv_cap),
                            num(&mut sp),
                            num(&mut window),
                            num(&mut b_arg),
                        ];
                        // SAFETY: `head_dim == 128`, `n_heads == 16 * n_kv`, and all buffers cover `batch` and `kv_cap`.
                        unsafe {
                            self.attn_prefill_tc_bf16.launch((n_kv, b_u32.div_ceil(4), 1), (128, 1, 1), &mut args_tc)
                        }
                        .map_err(failed)?;
                    } else if use_tc_decode_split {
                        let mut num_splits = tc_splits;
                        let mut b_arg = b_u32;
                        let mut pmh = self.attn_part_m.handle;
                        let mut plh = self.attn_part_l.handle;
                        let mut poh = self.attn_part_o.handle;
                        let mut args_s = [
                            ptr(&mut qh),
                            ptr(&mut krh),
                            ptr(&mut vrh),
                            ptr(&mut pmh),
                            ptr(&mut plh),
                            ptr(&mut poh),
                            num(&mut n_heads),
                            num(&mut n_kv),
                            num(&mut kv_cap),
                            num(&mut sp),
                            num(&mut window),
                            num(&mut b_arg),
                            num(&mut num_splits),
                            ptr(&mut dsp),
                        ];
                        // SAFETY: `head_dim == 128`, `n_heads == 16 * n_kv`, `num_splits <= ATTN_MAX_SPLITS`, and all buffers cover `batch` and `kv_cap`.
                        unsafe {
                            self.attn_decode_tc_split_bf16.launch(
                                (n_kv, b_u32.div_ceil(4), num_splits),
                                (128, 1, 1),
                                &mut args_s,
                            )
                        }
                        .map_err(failed)?;

                        let mut gh = self.attn_gate_buf.handle;
                        let mut oh = self.attended_buf.handle;
                        let mut args_r = [
                            ptr(&mut pmh),
                            ptr(&mut plh),
                            ptr(&mut poh),
                            ptr(&mut gh),
                            ptr(&mut oh),
                            num(&mut n_heads),
                            num(&mut hd),
                            num(&mut num_splits),
                        ];
                        // SAFETY: split-K partials, `attn_gate_buf`, and `attended_buf` cover `(batch, n_heads, head_dim)`.
                        unsafe { self.attn_ring_gated_reduce.launch((n_heads, b_u32, 1), (128, 1, 1), &mut args_r) }
                            .map_err(failed)?;
                    } else if eff_kv >= ATTN_SPLIT_MIN_KV {
                        let mut num_splits = if eff_kv >= 4096 { 32u32 } else { 16u32 };
                        let mut pmh = self.attn_part_m.handle;
                        let mut plh = self.attn_part_l.handle;
                        let mut poh = self.attn_part_o.handle;
                        let mut args_s = [
                            ptr(&mut qh),
                            ptr(&mut krh),
                            ptr(&mut vrh),
                            ptr(&mut pmh),
                            ptr(&mut plh),
                            ptr(&mut poh),
                            num(&mut n_heads),
                            num(&mut n_kv),
                            num(&mut hd),
                            num(&mut kv_cap),
                            num(&mut sp),
                            num(&mut window),
                            num(&mut num_splits),
                        ];
                        // SAFETY: attention and split-K scratch buffers cover `PREFILL_CHUNK * n_heads * ATTN_MAX_SPLITS`.
                        unsafe {
                            self.attn_ring_gated_split.launch((n_heads, b_u32, num_splits), (32, 1, 1), &mut args_s)
                        }
                        .map_err(failed)?;

                        let mut gh = self.attn_gate_buf.handle;
                        let mut oh = self.attended_buf.handle;
                        let mut args_r = [
                            ptr(&mut pmh),
                            ptr(&mut plh),
                            ptr(&mut poh),
                            ptr(&mut gh),
                            ptr(&mut oh),
                            num(&mut n_heads),
                            num(&mut hd),
                            num(&mut num_splits),
                        ];
                        // SAFETY: split-K partials, `attn_gate_buf`, and `attended_buf` cover `(batch, n_heads, head_dim)`.
                        unsafe { self.attn_ring_gated_reduce.launch((n_heads, b_u32, 1), (128, 1, 1), &mut args_r) }
                            .map_err(failed)?;
                    } else {
                        let mut gh = self.attn_gate_buf.handle;
                        let mut oh = self.attended_buf.handle;
                        let mut args_a = [
                            ptr(&mut qh),
                            ptr(&mut krh),
                            ptr(&mut vrh),
                            ptr(&mut gh),
                            ptr(&mut oh),
                            num(&mut n_heads),
                            num(&mut n_kv),
                            num(&mut hd),
                            num(&mut kv_cap),
                            num(&mut sp),
                            num(&mut window),
                        ];
                        // SAFETY: attention buffers are valid allocations sized for `batch` and `kv_cap`.
                        unsafe { self.attn_ring_gated.launch((n_heads, b_u32, 1), (128, 1, 1), &mut args_a) }
                            .map_err(failed)?;
                    }
                }
                CudaKvStore::Nvfp4 { k_codes, k_scales, v_codes, v_scales } => {
                    let mut qh = self.q_buf.handle;
                    let mut kh = self.k_buf.handle;
                    let mut vh = self.v_buf.handle;
                    let mut kch = k_codes.handle;
                    let mut ksh = k_scales.handle;
                    let mut vch = v_codes.handle;
                    let mut vsh = v_scales.handle;
                    let mut theta = layer.rope_theta;
                    let mut kv_cap = layer.kv_cap as u32;
                    let mut args = [
                        ptr(&mut qh),
                        ptr(&mut kh),
                        ptr(&mut vh),
                        ptr(&mut kch),
                        ptr(&mut ksh),
                        ptr(&mut vch),
                        ptr(&mut vsh),
                        num(&mut n_heads),
                        num(&mut n_kv),
                        num(&mut hd),
                        real(&mut eps),
                        real(&mut qk_scale),
                        real(&mut theta),
                        num(&mut sp),
                        num(&mut kv_cap),
                        ptr(&mut dsp),
                    ];
                    // SAFETY: Q/K/V and unit-scale NVFP4 KV buffers are sized for `batch` and `kv_cap`; `head_dim % 16 == 0`.
                    unsafe {
                        self.qk_norm_rope_kv_write_nvfp4.launch((n_heads + n_kv, b_u32, 1), (128, 1, 1), &mut args)
                    }
                    .map_err(failed)?;

                    let mut window = layer.window as u32;
                    if use_tc_prefill_attn {
                        let mut gh = self.attn_gate_buf.handle;
                        let mut oh = self.attended_buf.handle;
                        let mut b_arg = b_u32;
                        let mut args_tc = [
                            ptr(&mut qh),
                            ptr(&mut kch),
                            ptr(&mut ksh),
                            ptr(&mut vch),
                            ptr(&mut vsh),
                            ptr(&mut gh),
                            ptr(&mut oh),
                            num(&mut n_heads),
                            num(&mut n_kv),
                            num(&mut kv_cap),
                            num(&mut sp),
                            num(&mut window),
                            num(&mut b_arg),
                        ];
                        // SAFETY: `head_dim == 128`, `n_heads == 16 * n_kv`, and all NVFP4 KV and attention buffers cover `batch` and `kv_cap`.
                        unsafe {
                            self.attn_prefill_tc_nvfp4.launch((n_kv, b_u32.div_ceil(4), 1), (128, 1, 1), &mut args_tc)
                        }
                        .map_err(failed)?;
                    } else if use_tc_decode_split {
                        let mut num_splits = tc_splits;
                        let mut b_arg = b_u32;
                        let mut pmh = self.attn_part_m.handle;
                        let mut plh = self.attn_part_l.handle;
                        let mut poh = self.attn_part_o.handle;
                        let mut args_s = [
                            ptr(&mut qh),
                            ptr(&mut kch),
                            ptr(&mut ksh),
                            ptr(&mut vch),
                            ptr(&mut vsh),
                            ptr(&mut pmh),
                            ptr(&mut plh),
                            ptr(&mut poh),
                            num(&mut n_heads),
                            num(&mut n_kv),
                            num(&mut kv_cap),
                            num(&mut sp),
                            num(&mut window),
                            num(&mut b_arg),
                            num(&mut num_splits),
                            ptr(&mut dsp),
                        ];
                        // SAFETY: `head_dim == 128`, `n_heads == 16 * n_kv`, `num_splits <= ATTN_MAX_SPLITS`, and all NVFP4 KV and split-K buffers cover `batch` and `kv_cap`.
                        unsafe {
                            self.attn_decode_tc_split_nvfp4.launch(
                                (n_kv, b_u32.div_ceil(4), num_splits),
                                (128, 1, 1),
                                &mut args_s,
                            )
                        }
                        .map_err(failed)?;

                        let mut gh = self.attn_gate_buf.handle;
                        let mut oh = self.attended_buf.handle;
                        let mut args_r = [
                            ptr(&mut pmh),
                            ptr(&mut plh),
                            ptr(&mut poh),
                            ptr(&mut gh),
                            ptr(&mut oh),
                            num(&mut n_heads),
                            num(&mut hd),
                            num(&mut num_splits),
                        ];
                        // SAFETY: split-K partials, `attn_gate_buf`, and `attended_buf` cover `(batch, n_heads, head_dim)`.
                        unsafe { self.attn_ring_gated_reduce.launch((n_heads, b_u32, 1), (128, 1, 1), &mut args_r) }
                            .map_err(failed)?;
                    } else if eff_kv >= ATTN_SPLIT_MIN_KV {
                        let mut num_splits = if eff_kv >= 4096 { 32u32 } else { 16u32 };
                        let mut pmh = self.attn_part_m.handle;
                        let mut plh = self.attn_part_l.handle;
                        let mut poh = self.attn_part_o.handle;
                        let mut args_s = [
                            ptr(&mut qh),
                            ptr(&mut kch),
                            ptr(&mut ksh),
                            ptr(&mut vch),
                            ptr(&mut vsh),
                            ptr(&mut pmh),
                            ptr(&mut plh),
                            ptr(&mut poh),
                            num(&mut n_heads),
                            num(&mut n_kv),
                            num(&mut hd),
                            num(&mut kv_cap),
                            num(&mut sp),
                            num(&mut window),
                            num(&mut num_splits),
                        ];
                        // SAFETY: NVFP4 KV and split-K scratch buffers cover `PREFILL_CHUNK * n_heads * ATTN_MAX_SPLITS`.
                        unsafe {
                            self.attn_ring_gated_nvfp4_split.launch(
                                (n_heads, b_u32, num_splits),
                                (32, 1, 1),
                                &mut args_s,
                            )
                        }
                        .map_err(failed)?;

                        let mut gh = self.attn_gate_buf.handle;
                        let mut oh = self.attended_buf.handle;
                        let mut args_r = [
                            ptr(&mut pmh),
                            ptr(&mut plh),
                            ptr(&mut poh),
                            ptr(&mut gh),
                            ptr(&mut oh),
                            num(&mut n_heads),
                            num(&mut hd),
                            num(&mut num_splits),
                        ];
                        // SAFETY: split-K partials, `attn_gate_buf`, and `attended_buf` cover `(batch, n_heads, head_dim)`.
                        unsafe { self.attn_ring_gated_reduce.launch((n_heads, b_u32, 1), (128, 1, 1), &mut args_r) }
                            .map_err(failed)?;
                    } else {
                        let mut gh = self.attn_gate_buf.handle;
                        let mut oh = self.attended_buf.handle;
                        let mut args_a = [
                            ptr(&mut qh),
                            ptr(&mut kch),
                            ptr(&mut ksh),
                            ptr(&mut vch),
                            ptr(&mut vsh),
                            ptr(&mut gh),
                            ptr(&mut oh),
                            num(&mut n_heads),
                            num(&mut n_kv),
                            num(&mut hd),
                            num(&mut kv_cap),
                            num(&mut sp),
                            num(&mut window),
                        ];
                        // SAFETY: NVFP4 KV and attention buffers cover `batch` and `kv_cap`.
                        unsafe { self.attn_ring_gated_nvfp4.launch((n_heads, b_u32, 1), (128, 1, 1), &mut args_a) }
                            .map_err(failed)?;
                    }
                }
            }

            // 4. O projection.
            self.launch_linear(layer.o_proj, self.attended_buf.handle, self.delta_buf.handle, h, q_dim, batch)?;

            // 5. Fused post-attention centered RMSNorm + residual + pre-FFN centered RMSNorm
            // (+ fused 3-piece NVFP4 activation quantization when the MLP uses NVFP4 MMA).
            let mlp_prequant = if can_fuse_norm_q3p && use_mma_mlp {
                self.launch_post_norm_res_pre_norm_q3p(
                    layer.post_attn_norm.handle,
                    layer.pre_ffn_norm.handle,
                    1u32,
                    batch,
                )?;
                true
            } else {
                let mut xh = self.x_buf.handle;
                let mut dh = self.delta_buf.handle;
                let mut pw = layer.post_attn_norm.handle;
                let mut nw = layer.pre_ffn_norm.handle;
                let mut oh = self.normed_buf.handle;
                let mut pre_centered = 1u32;
                let mut args = [
                    ptr(&mut xh),
                    ptr(&mut dh),
                    ptr(&mut pw),
                    ptr(&mut nw),
                    ptr(&mut oh),
                    num(&mut h_u32),
                    real(&mut post_eps),
                    real(&mut eps),
                    num(&mut pre_centered),
                ];
                // SAFETY: all hidden and norm buffers cover `batch * hidden` elements.
                unsafe { self.post_norm_res_pre_norm.launch((b_u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
                false
            };

            // 6. SwiGLU MLP: fused native `m16n8k64` NVFP4 MMA for `B >= 2`, fused `uint4` GEMV for `B == 1`.
            if use_mma_mlp {
                if !mlp_prequant {
                    self.quantize_acts(self.normed_buf.handle, batch, h)?;
                }
                self.launch_mma_gate_up_swiglu_prequant(
                    layer.mlp_gate_proj,
                    layer.mlp_up_proj,
                    self.mlp_gated_buf.handle,
                    inter,
                    h,
                    batch,
                )?;
            } else {
                self.launch_gate_up_swiglu(layer, self.normed_buf.handle, self.mlp_gated_buf.handle, batch)?;
            }
            self.launch_linear(layer.mlp_down_proj, self.mlp_gated_buf.handle, self.delta_buf.handle, h, inter, batch)?;

            // 7. Fused post-FFN centered RMSNorm + residual + next layer input_norm (or final plain norm)
            // (+ fused 3-piece NVFP4 activation quantization when the next consumer reads prequant acts).
            {
                let (next_norm, pre_centered_val, fuse_q3p) = if li + 1 < n_layers {
                    let next_qkv_all_mma = match self.layers[li + 1].qkvg {
                        CudaQkvg::Fused { .. } => batch >= MMA_MIN_BATCH,
                        CudaQkvg::Separate { .. } => {
                            use_mma_qkv && q_dim.is_multiple_of(64) && kv_dim.is_multiple_of(64)
                        }
                    };
                    (self.layers[li + 1].input_norm.handle, 1u32, can_fuse_norm_q3p && next_qkv_all_mma)
                } else {
                    (self.final_norm.handle, 0u32, can_fuse_norm_q3p && final_quantize_acts)
                };
                if fuse_q3p {
                    self.launch_post_norm_res_pre_norm_q3p(
                        layer.post_ffn_norm.handle,
                        next_norm,
                        pre_centered_val,
                        batch,
                    )?;
                    if li + 1 < n_layers {
                        qkv_prequant = true;
                    } else {
                        final_prequant = true;
                    }
                } else {
                    let mut xh = self.x_buf.handle;
                    let mut dh = self.delta_buf.handle;
                    let mut pw = layer.post_ffn_norm.handle;
                    let mut nw = next_norm;
                    let mut oh = self.normed_buf.handle;
                    let mut pre_centered = pre_centered_val;
                    let mut args = [
                        ptr(&mut xh),
                        ptr(&mut dh),
                        ptr(&mut pw),
                        ptr(&mut nw),
                        ptr(&mut oh),
                        num(&mut h_u32),
                        real(&mut post_eps),
                        real(&mut eps),
                        num(&mut pre_centered),
                    ];
                    // SAFETY: all hidden and norm buffers cover `batch * hidden` elements.
                    unsafe { self.post_norm_res_pre_norm.launch((b_u32, 1, 1), (256, 1, 1), &mut args) }
                        .map_err(failed)?;
                    if li + 1 < n_layers {
                        qkv_prequant = false;
                    }
                }
            }

            // Capture tapped layer output (`x_buf` after residual add = `hidden_states[li + 1]`) for DFlash-2.
            if !skip_drafter {
                if let (Some(tslot), Some(d)) = (self.tap_slot[li], self.drafter.as_ref()) {
                    let mut src = self.x_buf.handle;
                    let mut dst = d.tapped_buf.handle;
                    let mut b_arg = b_u32;
                    let mut h_arg = h_u32;
                    let mut nt_arg = d.cfg.target_layer_ids.len() as u32;
                    let mut slot_arg = tslot as u32;
                    let total = (batch * h) as u32;
                    let mut args = [
                        ptr(&mut src),
                        ptr(&mut dst),
                        num(&mut b_arg),
                        num(&mut h_arg),
                        num(&mut nt_arg),
                        num(&mut slot_arg),
                    ];
                    // SAFETY: `x_buf` holds `batch * hidden` floats and `tapped_buf` holds `batch * num_taps * hidden` floats.
                    unsafe { d.scatter_tap.launch((total.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                        .map_err(failed)?;
                }
            }
        }

        Ok(final_prequant)
    }

    /// Runs `batch` (`1..=PREFILL_CHUNK`) embeddings already resident in `self.x_buf` through all
    /// decoder layers at positions `self.cached .. self.cached + batch`, and optionally computes
    /// softcapped logits for the LAST token in the chunk.
    fn forward_chunk(&mut self, batch: usize, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        let start_pos = self.cached;
        let skip_drafter = self.skip_drafter_ingest && !self.staging_verify;
        let _ = self.launch_forward_layers(start_pos, batch, 0, skip_drafter, false)?;
        self.cached = start_pos + batch;

        if self.drafter.is_some() {
            if self.staging_verify {
                self.verify_batch_len = batch;
            } else if skip_drafter {
                if let Some(d_mut) = self.drafter.as_mut() {
                    d_mut.written = start_pos + batch;
                    d_mut.valid_from = d_mut.written;
                }
            } else {
                self.ingest_drafter_from_tapped(start_pos, batch)?;
            }
        }

        if !want_logits {
            return Ok(None);
        }

        // LM head on the LAST token row (`normed_buf + (batch - 1) * hidden * 4`) + softcap.
        self.launch_lm_head(batch)?;
        let mut raw = vec![0u8; self.cfg.vocab_size * 4];
        let view = Buffer { bytes: raw.len(), handle: self.logits_buf.handle };
        self.dev.download(&view, &mut raw).map_err(failed)?;
        let logits: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
    }

    /// Ingests `count` (`1..=PREFILL_CHUNK`) tapped target context rows already resident in
    /// `drafter.tapped_buf[0..count]` at positions `start_pos .. start_pos + count` into the
    /// attached DFlash-2 drafter's sliding-window KV ring.
    fn ingest_drafter_from_tapped(&mut self, start_pos: usize, count: usize) -> Result<(), ModelError> {
        if count == 0 {
            return Ok(());
        }
        let Some(d) = self.drafter.as_ref() else {
            return Ok(());
        };
        let h = d.cfg.hidden_size;
        let in_width = d.cfg.target_layer_ids.len() * h;
        let kv_w = d.cfg.kv_dim();
        let kv_heads = d.cfg.num_key_value_heads as u32;
        let hd = d.cfg.head_dim as u32;
        let ring_cap = d.ring_cap as u32;
        let eps = d.cfg.rms_norm_eps;
        let theta = d.cfg.rope_theta;

        // 1. fc: [count, num_taps * h] -> [count, h]
        self.launch_linear(d.fc, d.tapped_buf.handle, d.ing_proj_buf.handle, h, in_width, count)?;

        // 2. hidden_norm: [count, h] -> [count, h]
        {
            let mut xh = d.ing_proj_buf.handle;
            let mut wh = d.hidden_norm_f32.handle;
            let mut oh = d.ing_ctx_buf.handle;
            let mut h_u32 = h as u32;
            let mut eps_v = eps;
            let mut args = [ptr(&mut xh), ptr(&mut wh), ptr(&mut oh), num(&mut h_u32), real(&mut eps_v)];
            // SAFETY: `ing_proj_buf`, `hidden_norm_f32`, and `ing_ctx_buf` cover `count * h` floats.
            unsafe { d.dflash_rmsnorm.launch((count as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        // 3. Per draft layer: k_proj, v_proj -> k_norm + RoPE -> ring_write
        let mut null_ptr = 0u64;
        let mut heads_zero = 0u32;
        let mut kv_h = kv_heads;
        let mut hd_v = hd;
        let mut theta_v = theta;
        let mut eps_v = eps;
        let mut pos_u64 = start_pos as u64;
        let mut kv_w_u32 = kv_w as u32;
        let mut ring_cap_u32 = ring_cap;
        let mut batch_u32 = count as u32;
        let ring_blocks = ((count * kv_w) as u32).div_ceil(256);
        let prequant_kv = d.cfg.weight_format == MuseGlimmerDFlashWeightFormat::W4A16Nvfp4
            && count >= MMA_MIN_BATCH
            && h.is_multiple_of(64)
            && kv_w.is_multiple_of(64);
        if prequant_kv {
            self.quantize_acts(d.ing_ctx_buf.handle, count, h)?;
        }

        for layer in &d.layers {
            if prequant_kv {
                self.launch_mma_linear_prequant(layer.k_proj, d.ing_k_buf.handle, kv_w, h, count)?;
                self.launch_mma_linear_prequant(layer.v_proj, d.ing_v_buf.handle, kv_w, h, count)?;
            } else {
                self.launch_linear(layer.k_proj, d.ing_ctx_buf.handle, d.ing_k_buf.handle, kv_w, h, count)?;
                self.launch_linear(layer.v_proj, d.ing_ctx_buf.handle, d.ing_v_buf.handle, kv_w, h, count)?;
            }
            {
                let mut kh = d.ing_k_buf.handle;
                let mut qnh = layer.q_norm_f32.handle;
                let mut knh = layer.k_norm_f32.handle;
                let mut args = [
                    ptr(&mut null_ptr),
                    ptr(&mut kh),
                    ptr(&mut qnh),
                    ptr(&mut knh),
                    num(&mut heads_zero),
                    num(&mut kv_h),
                    num(&mut hd_v),
                    real(&mut theta_v),
                    real(&mut eps_v),
                    u64_arg(&mut pos_u64),
                    ptr(&mut null_ptr),
                ];
                // SAFETY: `q == nullptr`, so `dflash2_qk_norm_rope` processes `kv_heads` K heads over `count` rows.
                unsafe { d.qk_norm_rope.launch((kv_heads, batch_u32, 1), (128, 1, 1), &mut args) }.map_err(failed)?;
            }
            {
                let mut kh = d.ing_k_buf.handle;
                let mut vh = d.ing_v_buf.handle;
                let mut krh = layer.k_ring.handle;
                let mut vrh = layer.v_ring.handle;
                let mut args = [
                    ptr(&mut kh),
                    ptr(&mut vh),
                    ptr(&mut krh),
                    ptr(&mut vrh),
                    num(&mut kv_w_u32),
                    num(&mut ring_cap_u32),
                    u64_arg(&mut pos_u64),
                    ptr(&mut null_ptr),
                    num(&mut batch_u32),
                ];
                // SAFETY: `ing_k_buf`, `ing_v_buf`, `k_ring`, and `v_ring` cover `count * kv_w` and `ring_cap * kv_w`.
                unsafe { d.ring_write.launch((ring_blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
            }
        }
        if let Some(d_mut) = self.drafter.as_mut() {
            d_mut.written = start_pos + count;
        }
        Ok(())
    }

    fn launch_lm_head_batch(&self, x_handle: u64, batch: usize, out_mult: f32, softcap: f32) -> Result<(), ModelError> {
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        if matches!(self.lm_head, DevLinear::Nvfp4 { .. })
            && (MMA_MIN_BATCH..=16).contains(&batch)
            && vocab.is_multiple_of(32)
            && h.is_multiple_of(512)
        {
            return self.launch_lm_head_b16_softcap_prequant(x_handle, batch, false, out_mult, softcap);
        }
        self.launch_linear(self.lm_head, x_handle, self.logits_buf.handle, vocab, h, batch)?;
        if softcap > 0.0 || (out_mult - 1.0).abs() > 1e-6 {
            let mut lh = self.logits_buf.handle;
            let mut n = (batch * vocab) as u32;
            let mut om = out_mult;
            let mut sc = softcap;
            let mut args = [ptr(&mut lh), num(&mut n), real(&mut om), real(&mut sc)];
            // SAFETY: `logits_buf` holds at least `batch * vocab` floats (`batch <= MAX_VERIFY_BATCH`).
            unsafe { self.scale_softcap_batch.launch((n.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(failed)?;
        }
        Ok(())
    }

    fn launch_argmax_batch(&self, batch: usize) -> Result<Vec<u32>, ModelError> {
        let mut lh = self.logits_buf.handle;
        let mut bvh = self.argmax_vals_buf.handle;
        let mut bih = self.argmax_ids_buf.handle;
        let mut outh = self.argmax_out_buf.handle;
        let mut vocab = self.cfg.vocab_size as u32;
        let mut n_blocks = ARGMAX_BLOCKS as u32;
        let b_u32 = batch as u32;
        let mut args1 = [ptr(&mut lh), ptr(&mut bvh), ptr(&mut bih), num(&mut vocab)];
        // SAFETY: `logits_buf`, `argmax_vals_buf`, and `argmax_ids_buf` cover `batch <= MAX_VERIFY_BATCH` rows.
        unsafe { self.argmax_stage1.launch((n_blocks, b_u32, 1), (256, 1, 1), &mut args1) }.map_err(failed)?;
        let mut args2 = [ptr(&mut bvh), ptr(&mut bih), ptr(&mut outh), num(&mut n_blocks)];
        // SAFETY: `argmax_vals_buf`, `argmax_ids_buf`, and `argmax_out_buf` cover `batch` rows.
        unsafe { self.argmax_stage2.launch((1, b_u32, 1), (256, 1, 1), &mut args2) }.map_err(failed)?;
        let mut bytes = vec![0u8; batch * 4];
        let view = Buffer { bytes: bytes.len(), handle: self.argmax_out_buf.handle };
        self.dev.download(&view, &mut bytes).map_err(failed)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
    }

    fn launch_lm_head(&self, batch: usize) -> Result<(), ModelError> {
        let h = self.cfg.hidden_size;
        let mut h_u32 = h as u32;
        let mut last_x = self.normed_buf.handle + ((batch - 1) * h * 4) as u64;
        let mut lh = self.logits_buf.handle;
        let mut vocab = self.cfg.vocab_size as u32;
        let mut out_mult = self.cfg.output_multiplier;
        let mut softcap = self.cfg.final_logit_softcapping;
        let grid = (vocab.div_ceil(8), 1, 1);
        match self.lm_head {
            DevLinear::Nvfp4 { codes, scales, scale2 } if h.is_multiple_of(32) => {
                let mut ch = codes.handle;
                let mut sh = scales.handle;
                let mut s2 = scale2;
                let mut args = [
                    ptr(&mut ch),
                    ptr(&mut sh),
                    real(&mut s2),
                    ptr(&mut last_x),
                    ptr(&mut lh),
                    num(&mut vocab),
                    num(&mut h_u32),
                    real(&mut out_mult),
                    real(&mut softcap),
                ];
                // SAFETY: `codes`, `scales`, `last_x`, and `logits_buf` are valid device allocations (`hidden % 32 == 0`).
                unsafe { self.lm_head_nvfp4_softcap_vec4.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
            DevLinear::Nvfp4 { codes, scales, scale2 } => {
                let mut ch = codes.handle;
                let mut sh = scales.handle;
                let mut s2 = scale2;
                let mut args = [
                    ptr(&mut ch),
                    ptr(&mut sh),
                    real(&mut s2),
                    ptr(&mut last_x),
                    ptr(&mut lh),
                    num(&mut vocab),
                    num(&mut h_u32),
                    real(&mut out_mult),
                    real(&mut softcap),
                ];
                // SAFETY: `codes`, `scales`, `last_x`, and `logits_buf` are valid device allocations.
                unsafe { self.lm_head_nvfp4_softcap.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
            DevLinear::Bf16 { weight } => {
                let mut wh = weight.handle;
                let mut args = [
                    ptr(&mut wh),
                    ptr(&mut last_x),
                    ptr(&mut lh),
                    num(&mut vocab),
                    num(&mut h_u32),
                    real(&mut out_mult),
                    real(&mut softcap),
                ];
                // SAFETY: `weight`, `last_x`, and `logits_buf` are valid device allocations.
                unsafe { self.lm_head_bf16_softcap.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
        }
    }

    fn launch_argmax(&self) -> Result<u32, ModelError> {
        Ok(self.launch_argmax_batch(1)?[0])
    }

    /// Launches the full DFlash-2 draft body (`embed -> layers -> final norm -> shared lm_head ->
    /// top-k -> bilinear candidate selector`). Reads `pos`, `anchor`, and `block_ids` from
    /// `d.draft_meta_buf` so the sequence can be captured into a CUDA graph and replayed across steps.
    fn launch_draft_body(&self, want: usize, pos: usize, anchor: u32, use_d_meta: bool) -> Result<(), ModelError> {
        let d = self.drafter.as_ref().expect("drafter must be attached");
        let bs = d.cfg.block_size;
        let h = d.cfg.hidden_size;
        let q_w = d.cfg.q_dim();
        let kv_w = d.cfg.kv_dim();
        let inter = d.cfg.intermediate_size;
        let heads = d.cfg.num_attention_heads as u32;
        let kv_heads = d.cfg.num_key_value_heads as u32;
        let hd = d.cfg.head_dim as u32;
        let conv_out = 2 * d.cfg.conv_kernel_size * d.cfg.num_conv_groups();
        let ksz = d.cfg.conv_kernel_size as u32;
        let gsz = d.cfg.conv_group_size as u32;
        let bs_u32 = bs as u32;
        let h_u32 = h as u32;
        let eps = d.cfg.rms_norm_eps;
        let theta = d.cfg.rope_theta;
        let win = d.cfg.sliding_window as u32;
        let is_causal = u32::from(d.cfg.is_causal);
        let conv_blocks = ((bs * h) as u32).div_ceil(256);

        let mut null_ptr = 0u64;
        let mut d_pos_u32 = if use_d_meta { d.draft_meta_buf.handle } else { 0u64 };
        let mut d_anchor_u32 = if use_d_meta { d.draft_meta_buf.handle + 4 } else { 0u64 };
        let mut d_pos_u64 = if use_d_meta { d.draft_meta_buf.handle + 8 } else { 0u64 };
        let tok_ids_handle = d.draft_meta_buf.handle + 16;

        // 1. Raw (un-normed) target embeddings for `[anchor, mask, ..., mask]`.
        self.launch_embed_from_buf(tok_ids_handle, bs, d.hidden_buf.handle, false)?;

        let mut pos_u64 = pos as u64;

        // 2. Draft transformer layers.
        for layer in &d.layers {
            // input_layernorm
            {
                let mut xh = d.hidden_buf.handle;
                let mut wh = layer.input_norm_f32.handle;
                let mut oh = d.normed_buf.handle;
                let mut hv = h_u32;
                let mut ev = eps;
                let mut args = [ptr(&mut xh), ptr(&mut wh), ptr(&mut oh), num(&mut hv), real(&mut ev)];
                // SAFETY: `hidden_buf`, `input_norm_f32`, and `normed_buf` cover `bs * h` floats.
                unsafe { d.dflash_rmsnorm.launch((bs_u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
            }
            // attention_conv prepare
            self.launch_linear(
                DevLinear::Bf16 { weight: layer.attn_conv.kernel_proj_bf16 },
                d.normed_buf.handle,
                d.conv_proj_buf.handle,
                conv_out,
                h,
                bs,
            )?;
            {
                let mut xh = d.normed_buf.handle;
                let mut ph = d.conv_proj_buf.handle;
                let mut bh = layer.attn_conv.base_f32.handle;
                let mut oh = d.pre_sub_buf.handle;
                let mut bsv = bs_u32;
                let mut hv = h_u32;
                let mut kv = ksz;
                let mut gv = gsz;
                let mut side = 0u32;
                let mut args = [
                    ptr(&mut xh),
                    ptr(&mut ph),
                    ptr(&mut bh),
                    ptr(&mut null_ptr),
                    ptr(&mut oh),
                    num(&mut bsv),
                    num(&mut hv),
                    num(&mut kv),
                    num(&mut gv),
                    num(&mut side),
                ];
                // SAFETY: all conv buffers cover `bs * h` and `bs * conv_out`.
                unsafe { d.grouped_conv.launch((conv_blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
            }

            // Q, K, V projections (quantize `pre_sub_buf` once when using NVFP4 MMA).
            if d.cfg.weight_format == MuseGlimmerDFlashWeightFormat::W4A16Nvfp4
                && bs >= MMA_MIN_BATCH
                && h.is_multiple_of(64)
                && q_w.is_multiple_of(64)
                && kv_w.is_multiple_of(64)
            {
                self.quantize_acts(d.pre_sub_buf.handle, bs, h)?;
                self.launch_mma_linear_prequant(layer.q_proj, d.q_buf.handle, q_w, h, bs)?;
                self.launch_mma_linear_prequant(layer.k_proj, d.k_draft_buf.handle, kv_w, h, bs)?;
                self.launch_mma_linear_prequant(layer.v_proj, d.v_draft_buf.handle, kv_w, h, bs)?;
            } else {
                self.launch_linear(layer.q_proj, d.pre_sub_buf.handle, d.q_buf.handle, q_w, h, bs)?;
                self.launch_linear(layer.k_proj, d.pre_sub_buf.handle, d.k_draft_buf.handle, kv_w, h, bs)?;
                self.launch_linear(layer.v_proj, d.pre_sub_buf.handle, d.v_draft_buf.handle, kv_w, h, bs)?;
            }

            // Q/K RMSNorm + NeoX RoPE
            {
                let mut qh = d.q_buf.handle;
                let mut kh = d.k_draft_buf.handle;
                let mut qnh = layer.q_norm_f32.handle;
                let mut knh = layer.k_norm_f32.handle;
                let mut nh = heads;
                let mut nkv = kv_heads;
                let mut hdv = hd;
                let mut tv = theta;
                let mut ev = eps;
                let mut args = [
                    ptr(&mut qh),
                    ptr(&mut kh),
                    ptr(&mut qnh),
                    ptr(&mut knh),
                    num(&mut nh),
                    num(&mut nkv),
                    num(&mut hdv),
                    real(&mut tv),
                    real(&mut ev),
                    u64_arg(&mut pos_u64),
                    ptr(&mut d_pos_u64),
                ];
                // SAFETY: `q_buf`, `k_draft_buf`, `q_norm_f32`, and `k_norm_f32` cover `bs` rows.
                unsafe { d.qk_norm_rope.launch((heads + kv_heads, bs_u32, 1), (128, 1, 1), &mut args) }
                    .map_err(failed)?;
            }

            // Sliding-window GQA attention over context ring + draft block (non-causal or causal)
            {
                let mut qh = d.q_buf.handle;
                let mut krh = layer.k_ring.handle;
                let mut vrh = layer.v_ring.handle;
                let mut kdh = d.k_draft_buf.handle;
                let mut vdh = d.v_draft_buf.handle;
                let mut oh = d.attn_raw_buf.handle;
                let mut nh = heads;
                let mut nkv = kv_heads;
                let mut hdv = hd;
                let mut wv = win;
                let mut rcv = d.ring_cap as u32;
                let mut pv = pos as u32;
                let mut bsv = bs_u32;
                let mut ic = is_causal;
                let mut args = [
                    ptr(&mut qh),
                    ptr(&mut krh),
                    ptr(&mut vrh),
                    ptr(&mut kdh),
                    ptr(&mut vdh),
                    ptr(&mut oh),
                    num(&mut nh),
                    num(&mut nkv),
                    num(&mut hdv),
                    num(&mut wv),
                    num(&mut rcv),
                    num(&mut pv),
                    num(&mut bsv),
                    num(&mut ic),
                    ptr(&mut d_pos_u32),
                ];
                // SAFETY: all attention and ring buffers are valid allocations for `bs`, `heads`, `kv_heads`, `ring_cap`.
                unsafe { d.dflash_attend.launch((heads, bs_u32, 1), (128, 1, 1), &mut args) }.map_err(failed)?;
            }

            // o_proj + attention_conv finish + residual add into hidden_buf
            self.launch_linear(layer.o_proj, d.attn_raw_buf.handle, d.attn_proj_buf.handle, h, q_w, bs)?;
            {
                let mut xh = d.attn_proj_buf.handle;
                let mut ph = d.conv_proj_buf.handle;
                let mut bh = layer.attn_conv.base_f32.handle;
                let mut rh = d.hidden_buf.handle;
                let mut oh = d.hidden_buf.handle;
                let mut bsv = bs_u32;
                let mut hv = h_u32;
                let mut kv = ksz;
                let mut gv = gsz;
                let mut side = 1u32;
                let mut args = [
                    ptr(&mut xh),
                    ptr(&mut ph),
                    ptr(&mut bh),
                    ptr(&mut rh),
                    ptr(&mut oh),
                    num(&mut bsv),
                    num(&mut hv),
                    num(&mut kv),
                    num(&mut gv),
                    num(&mut side),
                ];
                // SAFETY: `attn_proj_buf` is distinct from `hidden_buf`; `residual == out` reads/writes element `idx` only.
                unsafe { d.grouped_conv.launch((conv_blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
            }

            // post_attention_layernorm
            {
                let mut xh = d.hidden_buf.handle;
                let mut wh = layer.post_norm_f32.handle;
                let mut oh = d.normed_buf.handle;
                let mut hv = h_u32;
                let mut ev = eps;
                let mut args = [ptr(&mut xh), ptr(&mut wh), ptr(&mut oh), num(&mut hv), real(&mut ev)];
                // SAFETY: `hidden_buf`, `post_norm_f32`, and `normed_buf` cover `bs * h` floats.
                unsafe { d.dflash_rmsnorm.launch((bs_u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
            }

            // mlp_conv prepare
            self.launch_linear(
                DevLinear::Bf16 { weight: layer.mlp_conv.kernel_proj_bf16 },
                d.normed_buf.handle,
                d.conv_proj_buf.handle,
                conv_out,
                h,
                bs,
            )?;
            {
                let mut xh = d.normed_buf.handle;
                let mut ph = d.conv_proj_buf.handle;
                let mut bh = layer.mlp_conv.base_f32.handle;
                let mut oh = d.pre_sub_buf.handle;
                let mut bsv = bs_u32;
                let mut hv = h_u32;
                let mut kv = ksz;
                let mut gv = gsz;
                let mut side = 0u32;
                let mut args = [
                    ptr(&mut xh),
                    ptr(&mut ph),
                    ptr(&mut bh),
                    ptr(&mut null_ptr),
                    ptr(&mut oh),
                    num(&mut bsv),
                    num(&mut hv),
                    num(&mut kv),
                    num(&mut gv),
                    num(&mut side),
                ];
                // SAFETY: all conv buffers cover `bs * h` and `bs * conv_out`.
                unsafe { d.grouped_conv.launch((conv_blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
            }

            // SwiGLU MLP (fused native NVFP4 MMA when dimensions are multiples of 64)
            if d.cfg.weight_format == MuseGlimmerDFlashWeightFormat::W4A16Nvfp4
                && bs >= MMA_MIN_BATCH
                && inter.is_multiple_of(64)
                && h.is_multiple_of(64)
            {
                self.quantize_acts(d.pre_sub_buf.handle, bs, h)?;
                self.launch_mma_gate_up_swiglu_prequant(
                    layer.gate_proj,
                    layer.up_proj,
                    d.gate_buf.handle,
                    inter,
                    h,
                    bs,
                )?;
            } else {
                self.launch_linear(layer.gate_proj, d.pre_sub_buf.handle, d.gate_buf.handle, inter, h, bs)?;
                self.launch_linear(layer.up_proj, d.pre_sub_buf.handle, d.up_buf.handle, inter, h, bs)?;
                let mut gh = d.gate_buf.handle;
                let mut uh = d.up_buf.handle;
                let mut n = (bs * inter) as u32;
                let mut args = [ptr(&mut gh), ptr(&mut uh), num(&mut n)];
                // SAFETY: `gate_buf` and `up_buf` hold `bs * inter` floats.
                unsafe { self.silu_mul_inplace.launch((n.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                    .map_err(failed)?;
            }
            self.launch_linear(layer.down_proj, d.gate_buf.handle, d.mlp_out_buf.handle, h, inter, bs)?;

            // mlp_conv finish + residual add into hidden_buf
            {
                let mut xh = d.mlp_out_buf.handle;
                let mut ph = d.conv_proj_buf.handle;
                let mut bh = layer.mlp_conv.base_f32.handle;
                let mut rh = d.hidden_buf.handle;
                let mut oh = d.hidden_buf.handle;
                let mut bsv = bs_u32;
                let mut hv = h_u32;
                let mut kv = ksz;
                let mut gv = gsz;
                let mut side = 1u32;
                let mut args = [
                    ptr(&mut xh),
                    ptr(&mut ph),
                    ptr(&mut bh),
                    ptr(&mut rh),
                    ptr(&mut oh),
                    num(&mut bsv),
                    num(&mut hv),
                    num(&mut kv),
                    num(&mut gv),
                    num(&mut side),
                ];
                // SAFETY: `mlp_out_buf` is distinct from `hidden_buf`; `residual == out` reads/writes element `idx` only.
                unsafe { d.grouped_conv.launch((conv_blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
            }
        }

        // 3. Final norm
        {
            let mut xh = d.hidden_buf.handle;
            let mut wh = d.norm_f32.handle;
            let mut oh = d.final_hidden_buf.handle;
            let mut hv = h_u32;
            let mut ev = eps;
            let mut args = [ptr(&mut xh), ptr(&mut wh), ptr(&mut oh), num(&mut hv), real(&mut ev)];
            // SAFETY: `hidden_buf`, `norm_f32`, and `final_hidden_buf` cover `bs * h` floats.
            unsafe { d.dflash_rmsnorm.launch((bs_u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        // 4. Shared target `lm_head` on slots `1..=want` -> top-k -> bilinear candidate selector.
        let pred_hidden = d.final_hidden_buf.handle + (h * 4) as u64;
        self.launch_lm_head_batch(
            pred_hidden,
            want,
            d.cfg.output_multiplier,
            d.cfg.final_logit_softcapping.unwrap_or(0.0),
        )?;

        let vocab = d.cfg.vocab_size;
        let top_k = d.cfg.selector_top_k;
        let rank = d.cfg.selector_rank;
        let blocks_per_row = vocab.div_ceil(DFLASH_TOPK_CHUNK);
        {
            let mut lh = self.logits_buf.handle;
            let mut pids = d.part_ids_buf.handle;
            let mut pvals = d.part_vals_buf.handle;
            let mut vv = vocab as u32;
            let mut kv = top_k as u32;
            let mut bpr = blocks_per_row as u32;
            let mut args = [
                ptr(&mut lh),
                ptr(&mut pids),
                ptr(&mut pvals),
                num(&mut vv),
                num(&mut kv),
                num(&mut bpr),
                ptr(&mut null_ptr),
                ptr(&mut null_ptr),
            ];
            // SAFETY: `logits_buf`, `part_ids_buf`, and `part_vals_buf` cover `want` rows.
            unsafe { d.topk_stage1.launch((bpr, want as u32, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }
        {
            let mut pids = d.part_ids_buf.handle;
            let mut pvals = d.part_vals_buf.handle;
            let mut cids = d.cand_ids_buf.handle;
            let mut uvals = d.unary_logits_buf.handle;
            let mut total_parts = (blocks_per_row * top_k) as u32;
            let mut kv = top_k as u32;
            let mut args =
                [ptr(&mut pids), ptr(&mut pvals), ptr(&mut cids), ptr(&mut uvals), num(&mut total_parts), num(&mut kv)];
            // SAFETY: partial and output top-k buffers cover `want` rows.
            unsafe { d.topk_stage2.launch((want as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        // hidden_projection: [want, h] -> [want, rank]
        self.launch_linear(
            DevLinear::Bf16 { weight: d.hidden_proj_bf16 },
            pred_hidden,
            d.h_proj_buf.handle,
            rank,
            h,
            want,
        )?;

        {
            let mut cids = d.cand_ids_buf.handle;
            let mut uvals = d.unary_logits_buf.handle;
            let mut hph = d.h_proj_buf.handle;
            let mut pcb = d.pred_codebook_bf16.handle;
            let mut scb = d.succ_codebook_bf16.handle;
            let mut outh = d.out_tokens_buf.handle;
            let mut anch = anchor;
            let mut slots = want as u32;
            let mut kv = top_k as u32;
            let mut rv = rank as u32;
            let mut args = [
                ptr(&mut cids),
                ptr(&mut uvals),
                ptr(&mut hph),
                ptr(&mut pcb),
                ptr(&mut scb),
                ptr(&mut outh),
                num(&mut anch),
                ptr(&mut d_anchor_u32),
                num(&mut slots),
                num(&mut kv),
                num(&mut rv),
            ];
            // SAFETY: candidate selector buffers and codebooks cover `want`, `top_k`, `rank`, and `vocab`.
            unsafe { d.candidate_select.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        Ok(())
    }
}

impl Drop for CudaMuseGlimmerOps<'_> {
    fn drop(&mut self) {
        for (_, exec) in self.verify_graphs.drain() {
            let _ = self.dev.destroy_graph(exec);
        }
        for (_, exec) in self.verify_topk_graphs.drain() {
            let _ = self.dev.destroy_graph(exec);
        }
        for (_, exec) in self.verify_logits_graphs.drain() {
            let _ = self.dev.destroy_graph(exec);
        }
        if let Some(mut d) = self.drafter.take() {
            for (_, exec) in d.draft_graphs.drain() {
                let _ = self.dev.destroy_graph(exec);
            }
            for buf in d.owned.drain(..) {
                let _ = self.dev.free(buf);
            }
        }
        for buf in self.owned.drain(..) {
            let _ = self.dev.free(buf);
        }
    }
}

impl MuseGlimmerOps for CudaMuseGlimmerOps<'_> {
    fn cfg(&self) -> &MuseGlimmerConfig {
        &self.cfg
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn cached(&self) -> usize {
        self.cached
    }

    fn reset(&mut self) {
        self.cached = 0;
        if let Some(d) = self.drafter.as_mut() {
            d.written = 0;
            d.valid_from = 0;
        }
        self.verify_batch_len = 0;
        self.staging_verify = false;
        self.skip_drafter_ingest = false;
    }

    fn can_truncate_to(&self, pos: usize) -> bool {
        if pos > self.cached {
            return false;
        }
        let target_ok = self
            .layers
            .iter()
            .all(|l| l.window == 0 || self.cached <= pos.saturating_sub(l.window).saturating_add(l.kv_cap));
        let drafter_ok = self.drafter.as_ref().is_none_or(|d| {
            pos <= d.written
                && d.valid_from <= pos.saturating_sub(d.cfg.sliding_window)
                && d.written <= pos.saturating_sub(d.cfg.sliding_window) + d.ring_cap
        });
        target_ok && drafter_ok
    }

    fn truncate(&mut self, pos: usize) -> Result<(), ModelError> {
        if !self.can_truncate_to(pos) {
            return Err(ModelError::Capacity(format!(
                "cannot truncate Muse-Glimmer KV cache from {} to {pos}",
                self.cached
            )));
        }
        self.cached = pos;
        if let Some(d) = self.drafter.as_mut() {
            if d.written > pos {
                d.written = pos;
            }
        }
        Ok(())
    }

    fn raw_embed(&self, token: u32, out: &mut [f32]) -> Result<(), ModelError> {
        if out.len() != self.cfg.hidden_size {
            return Err(ModelError::Format(format!(
                "raw_embed output len {} != hidden_size {}",
                out.len(),
                self.cfg.hidden_size
            )));
        }
        self.launch_embed(&[token], self.delta_buf.handle, false)?;
        let mut raw = vec![0u8; self.cfg.hidden_size * 4];
        let view = Buffer { bytes: raw.len(), handle: self.delta_buf.handle };
        self.dev.download(&view, &mut raw).map_err(failed)?;
        for (dst, chunk) in out.iter_mut().zip(raw.as_chunks::<4>().0) {
            *dst = f32::from_le_bytes(*chunk);
        }
        Ok(())
    }

    fn step_embed(&mut self, normed_embed: &[f32], want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        if normed_embed.len() != self.cfg.hidden_size {
            return Err(ModelError::Format(format!(
                "step_embed len {} != hidden_size {}",
                normed_embed.len(),
                self.cfg.hidden_size
            )));
        }
        if self.cached >= self.max_seq {
            return Err(ModelError::Capacity(format!("sequence length exceeds max_seq {}", self.max_seq)));
        }
        let mut bytes = Vec::with_capacity(normed_embed.len() * 4);
        for &v in normed_embed {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.dev.upload(&self.x_buf, &bytes).map_err(failed)?;
        self.forward_chunk(1, want_logits)
    }

    fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        if self.cached >= self.max_seq {
            return Err(ModelError::Capacity(format!("sequence length exceeds max_seq {}", self.max_seq)));
        }
        self.launch_embed(&[token], self.x_buf.handle, true)?;
        Ok(self.forward_chunk(1, true)?.expect("forward_chunk(..., true) returns logits"))
    }

    fn step_token_no_logits(&mut self, token: u32) -> Result<(), ModelError> {
        if self.cached >= self.max_seq {
            return Err(ModelError::Capacity(format!("sequence length exceeds max_seq {}", self.max_seq)));
        }
        self.launch_embed(&[token], self.x_buf.handle, true)?;
        let _ = self.forward_chunk(1, false)?;
        Ok(())
    }

    fn step_token_argmax(&mut self, token: u32) -> Result<u32, ModelError> {
        if self.cached >= self.max_seq {
            return Err(ModelError::Capacity(format!("sequence length exceeds max_seq {}", self.max_seq)));
        }
        self.launch_embed(&[token], self.x_buf.handle, true)?;
        let _ = self.forward_chunk(1, false)?;
        self.launch_lm_head(1)?;
        self.launch_argmax()
    }

    fn prefill_embeds_no_logits(&mut self, normed_embeds: &[f32]) -> Result<(), ModelError> {
        let d = self.cfg.hidden_size;
        if !normed_embeds.len().is_multiple_of(d) {
            return Err(ModelError::Format(format!(
                "prefill_embeds_no_logits length {} is not a multiple of hidden_size {d}",
                normed_embeds.len()
            )));
        }
        let total = normed_embeds.len() / d;
        if total == 0 {
            return Ok(());
        }
        if self.cached + total > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                self.cached + total,
                self.max_seq
            )));
        }
        let drafter_win = self.drafter_window();
        let prev_skip = self.skip_drafter_ingest;
        let mut offset = 0usize;
        while offset < total {
            let chunk_len = (total - offset).min(PREFILL_CHUNK);
            let slice = &normed_embeds[offset * d..(offset + chunk_len) * d];
            let mut bytes = Vec::with_capacity(slice.len() * 4);
            for &v in slice {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.dev.upload(&self.x_buf, &bytes).map_err(failed)?;
            self.skip_drafter_ingest = prev_skip || (drafter_win > 0 && total - (offset + chunk_len) >= drafter_win);
            let res = self.forward_chunk(chunk_len, false);
            self.skip_drafter_ingest = prev_skip;
            let _ = res?;
            offset += chunk_len;
        }
        Ok(())
    }

    fn step_embeds_batch(&mut self, normed_embeds: &[f32]) -> Result<Vec<f32>, ModelError> {
        let d = self.cfg.hidden_size;
        if !normed_embeds.len().is_multiple_of(d) || normed_embeds.is_empty() {
            return Err(ModelError::Format(format!(
                "step_embeds_batch length {} must be a positive multiple of hidden_size {d}",
                normed_embeds.len()
            )));
        }
        let total = normed_embeds.len() / d;
        if self.cached + total > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                self.cached + total,
                self.max_seq
            )));
        }
        let drafter_win = self.drafter_window();
        let prev_skip = self.skip_drafter_ingest;
        let mut offset = 0usize;
        while offset < total {
            let chunk_len = (total - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == total;
            let slice = &normed_embeds[offset * d..(offset + chunk_len) * d];
            let mut bytes = Vec::with_capacity(slice.len() * 4);
            for &v in slice {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            self.dev.upload(&self.x_buf, &bytes).map_err(failed)?;
            self.skip_drafter_ingest = prev_skip || (drafter_win > 0 && total - (offset + chunk_len) >= drafter_win);
            let res = self.forward_chunk(chunk_len, is_last);
            self.skip_drafter_ingest = prev_skip;
            let maybe_logits = res?;
            if is_last {
                return Ok(maybe_logits.expect("last chunk returns logits"));
            }
            offset += chunk_len;
        }
        unreachable!("normed_embeds is non-empty")
    }

    fn prefill_no_logits(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if self.cached + tokens.len() > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                self.cached + tokens.len(),
                self.max_seq
            )));
        }
        let drafter_win = self.drafter_window();
        let prev_skip = self.skip_drafter_ingest;
        let total = tokens.len();
        let mut offset = 0usize;
        while offset < total {
            let chunk_len = (total - offset).min(PREFILL_CHUNK);
            self.launch_embed(&tokens[offset..offset + chunk_len], self.x_buf.handle, true)?;
            self.skip_drafter_ingest = prev_skip || (drafter_win > 0 && total - (offset + chunk_len) >= drafter_win);
            let res = self.forward_chunk(chunk_len, false);
            self.skip_drafter_ingest = prev_skip;
            let _ = res?;
            offset += chunk_len;
        }
        Ok(())
    }

    fn step_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Capacity("prompt must not be empty".into()));
        }
        if self.cached + tokens.len() > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                self.cached + tokens.len(),
                self.max_seq
            )));
        }
        let drafter_win = self.drafter_window();
        let prev_skip = self.skip_drafter_ingest;
        let total = tokens.len();
        let mut offset = 0usize;
        while offset < total {
            let chunk_len = (total - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == total;
            self.launch_embed(&tokens[offset..offset + chunk_len], self.x_buf.handle, true)?;
            self.skip_drafter_ingest = prev_skip || (drafter_win > 0 && total - (offset + chunk_len) >= drafter_win);
            let res = self.forward_chunk(chunk_len, is_last);
            self.skip_drafter_ingest = prev_skip;
            let maybe_logits = res?;
            if is_last {
                return Ok(maybe_logits.expect("last chunk returns logits"));
            }
            offset += chunk_len;
        }
        unreachable!("tokens is non-empty")
    }

    fn has_drafter(&self) -> bool {
        self.drafter.is_some()
    }

    fn max_draft(&self) -> usize {
        self.drafter.as_ref().map_or(0, |d| d.cfg.max_proposals())
    }

    fn drafter_window(&self) -> usize {
        self.drafter.as_ref().map_or(0, |d| d.cfg.sliding_window)
    }

    fn set_skip_drafter_ingest(&mut self, skip: bool) {
        self.skip_drafter_ingest = skip;
    }

    fn draft_step(&mut self, anchor: u32, guesses: usize) -> Result<Vec<u32>, ModelError> {
        let Some(d) = self.drafter.as_ref() else {
            return Ok(Vec::new());
        };
        let want = guesses.min(d.cfg.max_proposals());
        if want == 0 {
            return Ok(Vec::new());
        }
        let pos = self.cached;
        if pos != d.written {
            return Err(ModelError::Capacity(format!(
                "CUDA dflash2 draft at pos {pos}, expected written {}",
                d.written
            )));
        }
        if d.valid_from > pos.saturating_sub(d.cfg.sliding_window) {
            return Err(ModelError::Capacity(format!(
                "CUDA dflash2 context ring missing positions before {} (need from {})",
                d.valid_from,
                pos.saturating_sub(d.cfg.sliding_window)
            )));
        }
        let bs = d.cfg.block_size;
        let mask_id = d.cfg.mask_token_id;
        if (anchor as usize) >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!(
                "token id {anchor} out of range for vocab_size {}",
                self.cfg.vocab_size
            )));
        }
        if (mask_id as usize) >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!(
                "token id {mask_id} out of range for vocab_size {}",
                self.cfg.vocab_size
            )));
        }

        // Pack `[pos_u32 (0), anchor_u32 (4), pos_u64 (8), block_ids[bs] (16)]` in one upload.
        let mut meta = Vec::with_capacity(16 + bs * 4);
        meta.extend_from_slice(&(pos as u32).to_le_bytes());
        meta.extend_from_slice(&anchor.to_le_bytes());
        meta.extend_from_slice(&(pos as u64).to_le_bytes());
        meta.extend_from_slice(&anchor.to_le_bytes());
        for _ in 1..bs {
            meta.extend_from_slice(&mask_id.to_le_bytes());
        }
        self.dev.upload(&d.draft_meta_buf, &meta).map_err(failed)?;

        if self.dev.timing() {
            self.launch_draft_body(want, pos, anchor, false)?;
        } else {
            let has_graph = self.drafter.as_ref().is_some_and(|st| st.draft_graphs.contains_key(&want));
            if !has_graph {
                self.dev.begin_capture().map_err(failed)?;
                let cap_res = self.launch_draft_body(want, pos, anchor, true);
                let exec = match cap_res {
                    Ok(()) => self.dev.end_capture().map_err(failed)?,
                    Err(e) => {
                        self.dev.abort_capture();
                        return Err(e);
                    }
                };
                self.drafter.as_mut().expect("drafter attached").draft_graphs.insert(want, exec);
            }
            let exec = &self.drafter.as_ref().expect("drafter attached").draft_graphs[&want];
            self.dev.launch_graph(exec).map_err(failed)?;
        }

        let out_handle = self.drafter.as_ref().expect("drafter attached").out_tokens_buf.handle;
        let mut raw = vec![0u8; want * 4];
        let view = Buffer { bytes: raw.len(), handle: out_handle };
        self.dev.download(&view, &mut raw).map_err(failed)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
    }

    fn verify_batch_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        let batch = tokens.len();
        if batch == 0 || batch > MAX_VERIFY_BATCH {
            return Err(ModelError::Capacity(format!(
                "verify_batch_argmax len {batch} outside 1..={MAX_VERIFY_BATCH}",
            )));
        }
        let start_pos = self.cached;
        if start_pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                start_pos + batch,
                self.max_seq
            )));
        }

        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let fused_lm_argmax = matches!(self.lm_head, DevLinear::Nvfp4 { .. })
            && (MMA_MIN_BATCH..=16).contains(&batch)
            && vocab.is_multiple_of(16)
            && h.is_multiple_of(512);
        let is_gqa16_hd128 = self.cfg.head_dim == 128 && self.cfg.kv_groups() == 16;
        let sliding_win = self.layers.iter().find_map(|l| (l.window > 0).then_some(l.window)).unwrap_or(0);
        let all_sliding_same = self.layers.iter().all(|l| l.window == 0 || l.window == sliding_win);
        let can_use_verify_graph = !self.dev.timing() && fused_lm_argmax && is_gqa16_hd128 && all_sliding_same;

        if can_use_verify_graph {
            let mut meta = Vec::with_capacity((1 + batch) * 4);
            meta.extend_from_slice(&(start_pos as u32).to_le_bytes());
            for &t in tokens {
                if (t as usize) >= vocab {
                    return Err(ModelError::Format(format!("token id {t} out of range for vocab_size {vocab}")));
                }
                meta.extend_from_slice(&t.to_le_bytes());
            }
            self.dev.upload(&self.verify_meta_buf, &meta).map_err(failed)?;

            let max_seq_in_chunk = start_pos + batch;
            let sliding_splits =
                if sliding_win > 0 { Self::tc_decode_splits(max_seq_in_chunk.min(sliding_win), batch) } else { 0 };
            let global_splits = Self::tc_decode_splits(max_seq_in_chunk, batch);
            let key = (batch, sliding_splits, global_splits);

            if !self.verify_graphs.contains_key(&key) {
                self.dev.begin_capture().map_err(failed)?;
                let cap_res = (|| -> Result<(), ModelError> {
                    self.launch_embed_from_buf(self.verify_meta_buf.handle + 4, batch, self.x_buf.handle, true)?;
                    let final_prequant =
                        self.launch_forward_layers(start_pos, batch, self.verify_meta_buf.handle, false, true)?;
                    self.launch_lm_head_b16_argmax_prequant(batch, final_prequant)
                })();
                let exec = match cap_res {
                    Ok(()) => self.dev.end_capture().map_err(failed)?,
                    Err(e) => {
                        self.dev.abort_capture();
                        return Err(e);
                    }
                };
                self.verify_graphs.insert(key, exec);
            }

            self.dev.launch_graph(&self.verify_graphs[&key]).map_err(failed)?;
            self.cached = start_pos + batch;
            if self.drafter.is_some() {
                self.verify_batch_len = batch;
            }
            let mut bytes = vec![0u8; batch * 4];
            let view = Buffer { bytes: bytes.len(), handle: self.argmax_out_buf.handle };
            self.dev.download(&view, &mut bytes).map_err(failed)?;
            return Ok(bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect());
        }

        self.launch_embed(tokens, self.x_buf.handle, true)?;
        if fused_lm_argmax {
            let final_prequant = self.launch_forward_layers(start_pos, batch, 0, false, true)?;
            self.cached = start_pos + batch;
            if self.drafter.is_some() {
                self.verify_batch_len = batch;
            }
            self.launch_lm_head_b16_argmax_prequant(batch, final_prequant)?;
            let mut bytes = vec![0u8; batch * 4];
            let view = Buffer { bytes: bytes.len(), handle: self.argmax_out_buf.handle };
            self.dev.download(&view, &mut bytes).map_err(failed)?;
            return Ok(bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect());
        }

        self.staging_verify = true;
        let res = (|| {
            let _ = self.forward_chunk(batch, false)?;
            self.launch_lm_head_batch(
                self.normed_buf.handle,
                batch,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            )?;
            self.launch_argmax_batch(batch)
        })();
        self.staging_verify = false;
        res
    }

    fn verify_batch_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        let batch = tokens.len();
        if batch == 0 || batch > MAX_VERIFY_BATCH {
            return Err(ModelError::Capacity(format!(
                "verify_batch_logits len {batch} outside 1..={MAX_VERIFY_BATCH}",
            )));
        }
        let start_pos = self.cached;
        if start_pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                start_pos + batch,
                self.max_seq
            )));
        }
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let fused_lm_softcap = matches!(self.lm_head, DevLinear::Nvfp4 { .. })
            && (MMA_MIN_BATCH..=16).contains(&batch)
            && vocab.is_multiple_of(32)
            && h.is_multiple_of(512);
        let is_gqa16_hd128 = self.cfg.head_dim == 128 && self.cfg.kv_groups() == 16;
        let sliding_win = self.layers.iter().find_map(|l| (l.window > 0).then_some(l.window)).unwrap_or(0);
        let all_sliding_same = self.layers.iter().all(|l| l.window == 0 || l.window == sliding_win);
        let can_use_graph = !self.dev.timing() && fused_lm_softcap && is_gqa16_hd128 && all_sliding_same;

        if can_use_graph {
            let mut meta = Vec::with_capacity((1 + batch) * 4);
            meta.extend_from_slice(&(start_pos as u32).to_le_bytes());
            for &t in tokens {
                if (t as usize) >= vocab {
                    return Err(ModelError::Format(format!("token id {t} out of range for vocab_size {vocab}")));
                }
                meta.extend_from_slice(&t.to_le_bytes());
            }
            self.dev.upload(&self.verify_meta_buf, &meta).map_err(failed)?;

            let max_seq_in_chunk = start_pos + batch;
            let sliding_splits =
                if sliding_win > 0 { Self::tc_decode_splits(max_seq_in_chunk.min(sliding_win), batch) } else { 0 };
            let global_splits = Self::tc_decode_splits(max_seq_in_chunk, batch);
            let key = (batch, sliding_splits, global_splits);

            if !self.verify_logits_graphs.contains_key(&key) {
                self.dev.begin_capture().map_err(failed)?;
                let cap_res = (|| -> Result<(), ModelError> {
                    self.launch_embed_from_buf(self.verify_meta_buf.handle + 4, batch, self.x_buf.handle, true)?;
                    let final_prequant =
                        self.launch_forward_layers(start_pos, batch, self.verify_meta_buf.handle, false, true)?;
                    self.launch_lm_head_b16_softcap_prequant(
                        self.normed_buf.handle,
                        batch,
                        final_prequant,
                        self.cfg.output_multiplier,
                        self.cfg.final_logit_softcapping,
                    )
                })();
                let exec = match cap_res {
                    Ok(()) => self.dev.end_capture().map_err(failed)?,
                    Err(e) => {
                        self.dev.abort_capture();
                        return Err(e);
                    }
                };
                self.verify_logits_graphs.insert(key, exec);
            }

            self.dev.launch_graph(&self.verify_logits_graphs[&key]).map_err(failed)?;
            self.cached = start_pos + batch;
            if self.drafter.is_some() {
                self.verify_batch_len = batch;
            }
            let mut raw = vec![0u8; batch * vocab * 4];
            let view = Buffer { bytes: raw.len(), handle: self.logits_buf.handle };
            self.dev.download(&view, &mut raw).map_err(failed)?;
            let flat: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            return Ok(flat.chunks_exact(vocab).map(|s| s.to_vec()).collect());
        }

        self.launch_embed(tokens, self.x_buf.handle, true)?;
        if fused_lm_softcap {
            let final_prequant = self.launch_forward_layers(start_pos, batch, 0, false, true)?;
            self.cached = start_pos + batch;
            if self.drafter.is_some() {
                self.verify_batch_len = batch;
            }
            self.launch_lm_head_b16_softcap_prequant(
                self.normed_buf.handle,
                batch,
                final_prequant,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            )?;
            let mut raw = vec![0u8; batch * vocab * 4];
            let view = Buffer { bytes: raw.len(), handle: self.logits_buf.handle };
            self.dev.download(&view, &mut raw).map_err(failed)?;
            let flat: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            return Ok(flat.chunks_exact(vocab).map(|s| s.to_vec()).collect());
        }

        self.staging_verify = true;
        let res = (|| {
            let _ = self.forward_chunk(batch, false)?;
            self.launch_lm_head_batch(
                self.normed_buf.handle,
                batch,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            )?;
            let mut raw = vec![0u8; batch * vocab * 4];
            let view = Buffer { bytes: raw.len(), handle: self.logits_buf.handle };
            self.dev.download(&view, &mut raw).map_err(failed)?;
            let flat: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            Ok(flat.chunks_exact(vocab).map(|s| s.to_vec()).collect())
        })();
        self.staging_verify = false;
        res
    }

    fn verify_batch_topk(&mut self, tokens: &[u32], k: usize) -> Result<Vec<Vec<(u32, f32)>>, ModelError> {
        let batch = tokens.len();
        if batch == 0 || batch > MAX_VERIFY_BATCH {
            return Err(ModelError::Capacity(format!("verify_batch_topk len {batch} outside 1..={MAX_VERIFY_BATCH}",)));
        }
        if k == 0 || k > MG_VERIFY_TOPK_MAX {
            return Err(ModelError::Format(format!("verify_batch_topk k={k} outside 1..={MG_VERIFY_TOPK_MAX}")));
        }
        let vocab = self.cfg.vocab_size;
        let blocks_per_row = vocab.div_ceil(MG_TOPK_CHUNK);
        if blocks_per_row > MG_TOPK_MAX_BLOCKS {
            let logits_batch = self.verify_batch_logits(tokens)?;
            let keep = k.min(vocab);
            return Ok(logits_batch
                .iter()
                .map(|row| {
                    let mut ranked: Vec<(u32, f32)> = row
                        .iter()
                        .enumerate()
                        .map(|(i, &v)| (i as u32, if v.is_nan() { f32::NEG_INFINITY } else { v }))
                        .collect();
                    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                    ranked.truncate(keep);
                    ranked
                })
                .collect());
        }
        let start_pos = self.cached;
        if start_pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds max_seq {}",
                start_pos + batch,
                self.max_seq
            )));
        }
        let keep = k.min(vocab);
        let h = self.cfg.hidden_size;
        let fused_lm_softcap = matches!(self.lm_head, DevLinear::Nvfp4 { .. })
            && (MMA_MIN_BATCH..=16).contains(&batch)
            && vocab.is_multiple_of(32)
            && h.is_multiple_of(512);
        let is_gqa16_hd128 = self.cfg.head_dim == 128 && self.cfg.kv_groups() == 16;
        let sliding_win = self.layers.iter().find_map(|l| (l.window > 0).then_some(l.window)).unwrap_or(0);
        let all_sliding_same = self.layers.iter().all(|l| l.window == 0 || l.window == sliding_win);
        let can_use_graph = !self.dev.timing() && fused_lm_softcap && is_gqa16_hd128 && all_sliding_same;

        if can_use_graph {
            let mut meta = Vec::with_capacity((1 + batch) * 4);
            meta.extend_from_slice(&(start_pos as u32).to_le_bytes());
            for &t in tokens {
                if (t as usize) >= vocab {
                    return Err(ModelError::Format(format!("token id {t} out of range for vocab_size {vocab}")));
                }
                meta.extend_from_slice(&t.to_le_bytes());
            }
            self.dev.upload(&self.verify_meta_buf, &meta).map_err(failed)?;

            let max_seq_in_chunk = start_pos + batch;
            let sliding_splits =
                if sliding_win > 0 { Self::tc_decode_splits(max_seq_in_chunk.min(sliding_win), batch) } else { 0 };
            let global_splits = Self::tc_decode_splits(max_seq_in_chunk, batch);
            let key = (batch, sliding_splits, global_splits, keep);

            if !self.verify_topk_graphs.contains_key(&key) {
                self.dev.begin_capture().map_err(failed)?;
                let cap_res = (|| -> Result<(), ModelError> {
                    self.launch_embed_from_buf(self.verify_meta_buf.handle + 4, batch, self.x_buf.handle, true)?;
                    let final_prequant =
                        self.launch_forward_layers(start_pos, batch, self.verify_meta_buf.handle, false, true)?;
                    self.launch_lm_head_b16_softcap_prequant(
                        self.normed_buf.handle,
                        batch,
                        final_prequant,
                        self.cfg.output_multiplier,
                        self.cfg.final_logit_softcapping,
                    )?;
                    self.launch_topk_batch(batch, keep)
                })();
                let exec = match cap_res {
                    Ok(()) => self.dev.end_capture().map_err(failed)?,
                    Err(e) => {
                        self.dev.abort_capture();
                        return Err(e);
                    }
                };
                self.verify_topk_graphs.insert(key, exec);
            }

            self.dev.launch_graph(&self.verify_topk_graphs[&key]).map_err(failed)?;
            self.cached = start_pos + batch;
            if self.drafter.is_some() {
                self.verify_batch_len = batch;
            }
            return self.download_topk_batch(batch, keep);
        }

        self.launch_embed(tokens, self.x_buf.handle, true)?;
        if fused_lm_softcap {
            let final_prequant = self.launch_forward_layers(start_pos, batch, 0, false, true)?;
            self.cached = start_pos + batch;
            if self.drafter.is_some() {
                self.verify_batch_len = batch;
            }
            self.launch_lm_head_b16_softcap_prequant(
                self.normed_buf.handle,
                batch,
                final_prequant,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            )?;
            self.launch_topk_batch(batch, keep)?;
            return self.download_topk_batch(batch, keep);
        }

        self.staging_verify = true;
        let res = (|| {
            let _ = self.forward_chunk(batch, false)?;
            self.launch_lm_head_batch(
                self.normed_buf.handle,
                batch,
                self.cfg.output_multiplier,
                self.cfg.final_logit_softcapping,
            )?;
            self.launch_topk_batch(batch, keep)?;
            self.download_topk_batch(batch, keep)
        })();
        self.staging_verify = false;
        res
    }

    fn commit_verified(&mut self, start_pos: usize, committed: usize) -> Result<(), ModelError> {
        if committed == 0 || committed > self.verify_batch_len {
            return Err(ModelError::Format(format!(
                "commit_verified committed={committed} out of range 1..={}",
                self.verify_batch_len
            )));
        }
        self.cached = start_pos + committed;
        if self.drafter.is_some() {
            self.ingest_drafter_from_tapped(start_pos, committed)?;
        }
        self.verify_batch_len = 0;
        Ok(())
    }
}

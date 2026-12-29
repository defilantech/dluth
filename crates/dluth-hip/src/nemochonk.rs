//! AMD Strix Halo (`gfx1151`) HIP implementation of `NemoChonkOps`.
//!
//! Runs the entire 72-sublayer NemoChonk forward pass on the GPU with zero per-layer host
//! synchronizations:
//! - Wide Residual read+RMSNorm and write (`nemochonk_wide_read_rmsnorm`, `nemochonk_wide_write`);
//! - Wave32 coalesced BF16 GEMV (`nemochonk_matvec_bf16`);
//! - Fused GDP causal conv1d+SiLU and Householder-3 delta-rule + Mamba2 post-gate RMSNorm
//!   (`nemochonk_gdp_conv1d_silu`, `nemochonk_gdp_recurrent_norm`);
//! - DSA lightning indexer + NoPE sparse MQA (`nemochonk_layernorm`, `nemochonk_fp8_roundtrip_128`,
//!   `nemochonk_dsa_indexer_scores`, `nemochonk_dsa_select_topk`, `nemochonk_sparse_mqa`);
//! - Device-side `NORMALIZED_SIGMOID` + score-bias router and packed `top_k`-batched MXFP4/BF16
//!   routed experts (`nemochonk_sigmoid_score_bias_route`, `nemochonk_moe_mxfp4_matvec`,
//!   `nemochonk_moe_bf16_matvec`, `nemochonk_moe_reduce_rmsnorm`).

use crate::device::{HipDevice, HipGraphExec};
use crate::error::HipError;
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, Backend, Buffer, CoreError, DType};
use dluth_model::nemochonk::{
    validate_weights, NemoChonk, NemoChonkBlockKind, NemoChonkConfig, NemoChonkDsaBufSnapshot, NemoChonkDsaSnapshot,
    NemoChonkGdpSnapshot, NemoChonkMtpSnapshot, NemoChonkOps, NemoChonkSnapshot, NemoChonkWeightFormat,
};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;

const INDEXER_AMAX_FLOOR: f32 = 1e-10;
const FP8_CACHE_GROUP: usize = 128;
const MAX_GPU_BATCH: usize = 4096;
const MAX_SPEC_GUESSES: usize = 15;
const DSA_PREFILL_SUB_CAP: usize = 256;
const ARGMAX_PARTS: u32 = 64;

fn hip_err(e: HipError) -> ModelError {
    ModelError::Device(e.to_string())
}

fn core_err(e: CoreError) -> ModelError {
    ModelError::Device(e.to_string())
}

fn upload_bytes(dev: &HipDevice, data: &[u8]) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(data.len()).map_err(core_err)?;
    dev.upload(&buf, data).map_err(core_err)?;
    Ok(buf)
}

fn upload_f32_slice(dev: &HipDevice, vals: &[f32]) -> Result<Buffer, ModelError> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_bytes(dev, &bytes)
}

fn upload_f32_into(dev: &HipDevice, buf: &Buffer, vals: &[f32]) -> Result<(), ModelError> {
    if vals.is_empty() {
        return Ok(());
    }
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    dev.upload(buf, &bytes).map_err(core_err)
}

fn download_f32_vec(dev: &HipDevice, buf: &Buffer, elems: usize) -> Result<Vec<f32>, ModelError> {
    if elems == 0 {
        return Ok(Vec::new());
    }
    let mut bytes = vec![0u8; elems * 4];
    dev.download(buf, &mut bytes).map_err(core_err)?;
    Ok(bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

fn upload_f32_tensor(dev: &HipDevice, w: &Weights, name: &str) -> Result<Buffer, ModelError> {
    let info = w.info(name)?;
    let raw = w.bytes(name)?;
    match info.dtype {
        DType::F32 => upload_bytes(dev, raw),
        DType::BF16 => {
            let vals: Vec<f32> = raw.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect();
            upload_f32_slice(dev, &vals)
        }
        other => Err(ModelError::Format(format!("{name}: unexpected dtype {other:?}"))),
    }
}

fn alloc_zero_f32(dev: &HipDevice, elems: usize) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(elems * 4).map_err(core_err)?;
    dev.zero_async(&buf).map_err(core_err)?;
    Ok(buf)
}

fn alloc_zero_bytes(dev: &HipDevice, bytes: usize) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(bytes.max(1)).map_err(core_err)?;
    dev.zero_async(&buf).map_err(core_err)?;
    Ok(buf)
}

/// Uploads multiple row-major BF16 weight matrices concatenated into a single contiguous device
/// buffer (zero extra VRAM, zero extra host RAM via 16 MiB staged upload).
fn upload_bf16_concat(dev: &HipDevice, w: &Weights, names: &[&str]) -> Result<Buffer, ModelError> {
    let mut slices = Vec::with_capacity(names.len());
    let mut total = 0usize;
    for &n in names {
        let raw = w.bytes(n)?;
        total += raw.len();
        slices.push(raw);
    }
    let buf = dev.alloc(total).map_err(core_err)?;
    dev.upload_staged_slices(&buf, &slices).map_err(core_err)?;
    Ok(buf)
}

/// Target linear-weight precision for `HipNemoChonkOps`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NemoChonkLinearQuant {
    /// Keep all non-expert target linear projections in exact checkpoint BF16 (default).
    #[default]
    Bf16,
    /// Quantize eligible (`cols % 32 == 0`) BF16 target linear projections on-load to block-32
    /// symmetric `Q8_0` (`int8` + `f32` scale, ~1.78x less DRAM bandwidth and ~3.7 GB saved on 95.2B).
    Q8,
}

fn should_rotate_k(cols: usize) -> bool {
    cols >= 4096 && cols.is_multiple_of(4096) && cols <= 12288
}

#[allow(clippy::too_many_arguments)]
fn launch_rotate_rows_in_place(
    k_rot: &Kernel<'_>,
    buf: &Buffer,
    total_rows: usize,
    rows_per_matrix: usize,
    row_bytes: usize,
    unit_bytes: usize,
) -> Result<(), ModelError> {
    let mut ptr = buf.handle;
    let mut tr = total_rows as u32;
    let mut rpm = rows_per_matrix as u32;
    let mut rb = row_bytes as u32;
    let mut ub = unit_bytes as u32;
    let mut args = [ptr_arg(&mut ptr), u32_arg(&mut tr), u32_arg(&mut rpm), u32_arg(&mut rb), u32_arg(&mut ub)];
    // SAFETY: `buf` holds `total_rows * row_bytes` bytes with `row_bytes <= 24576` and `(31 * unit_bytes) < row_bytes`.
    unsafe { k_rot.launch((tr, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
}

/// Linear projection weight stored in raw BF16, block-32 symmetric Q8_0 (`i8[rows, cols]` +
/// `f32[rows, cols / 32]`), or draft-only block-32 symmetric Q4_0 (`u8[rows, cols/2]` +
/// `bf16[rows, cols / 32]`).
enum DevLinear {
    Bf16 { buf: Buffer, k_rotated: bool },
    Q8 { codes: Buffer, scales: Buffer, k_rotated: bool },
    Q4 { codes: Buffer, scales: Buffer },
}

impl DevLinear {
    fn k_rotated(&self) -> bool {
        match self {
            Self::Bf16 { k_rotated, .. } | Self::Q8 { k_rotated, .. } => *k_rotated,
            Self::Q4 { .. } => false,
        }
    }

    fn upload_quant(
        dev: &HipDevice,
        quant_q8: Option<&Kernel<'_>>,
        rot_k: Option<&Kernel<'_>>,
        w: &Weights,
        name: &str,
    ) -> Result<Self, ModelError> {
        let raw = w.bytes(name)?;
        let shape = &w.info(name)?.shape;
        let rotate_k = rot_k.filter(|_| shape.len() == 2 && shape[0] > 0 && should_rotate_k(shape[1]));
        if let Some(k_q8) = quant_q8 {
            if shape.len() == 2 && shape[0] > 0 && shape[1] > 0 && shape[1].is_multiple_of(32) {
                let tmp = upload_bytes(dev, raw)?;
                let mut res = Ok(());
                if let Some(k_rot) = rotate_k {
                    res = launch_rotate_rows_in_place(k_rot, &tmp, shape[0], shape[0], shape[1] * 2, 128);
                }
                let q8_res = res.and_then(|()| {
                    Self::quantize_from_bf16_q8_gpu(dev, k_q8, &tmp, shape[0], shape[1], rotate_k.is_some())
                });
                let sync_res = dev.synchronize().map_err(core_err);
                let _ = dev.free(tmp);
                sync_res?;
                return q8_res;
            }
        }
        let buf = upload_bytes(dev, raw)?;
        if let Some(k_rot) = rotate_k {
            launch_rotate_rows_in_place(k_rot, &buf, shape[0], shape[0], shape[1] * 2, 128)?;
            dev.synchronize().map_err(core_err)?;
            return Ok(DevLinear::Bf16 { buf, k_rotated: true });
        }
        Ok(DevLinear::Bf16 { buf, k_rotated: false })
    }

    fn upload_quant_concat(
        dev: &HipDevice,
        quant_q8: Option<&Kernel<'_>>,
        w: &Weights,
        names: &[&str],
    ) -> Result<Self, ModelError> {
        if let Some(k_q8) = quant_q8 {
            let mut total_rows = 0usize;
            let mut cols = 0usize;
            let mut ok = !names.is_empty();
            for &n in names {
                let shape = &w.info(n)?.shape;
                if shape.len() != 2 || shape[0] == 0 || !shape[1].is_multiple_of(32) {
                    ok = false;
                    break;
                }
                if cols == 0 {
                    cols = shape[1];
                } else if cols != shape[1] {
                    ok = false;
                    break;
                }
                total_rows += shape[0];
            }
            if ok && total_rows > 0 && cols > 0 {
                let tmp = upload_bf16_concat(dev, w, names)?;
                let res = Self::quantize_from_bf16_q8_gpu(dev, k_q8, &tmp, total_rows, cols, false);
                let sync_res = dev.synchronize().map_err(core_err);
                let _ = dev.free(tmp);
                sync_res?;
                return res;
            }
        }
        Ok(DevLinear::Bf16 { buf: upload_bf16_concat(dev, w, names)?, k_rotated: false })
    }

    fn quantize_from_bf16_q8_gpu(
        dev: &HipDevice,
        k: &Kernel<'_>,
        src_bf16: &Buffer,
        rows: usize,
        cols: usize,
        k_rotated: bool,
    ) -> Result<Self, ModelError> {
        let num_blocks = cols / 32;
        let codes = dev.alloc(rows * cols).map_err(core_err)?;
        let scales = dev.alloc(rows * num_blocks * 4).map_err(core_err)?;
        let mut s = src_bf16.handle;
        let mut c = codes.handle;
        let mut sc = scales.handle;
        let mut r = rows as u32;
        let mut col = cols as u32;
        let mut args = [ptr_arg(&mut s), ptr_arg(&mut c), ptr_arg(&mut sc), u32_arg(&mut r), u32_arg(&mut col)];
        // SAFETY: `src_bf16[rows, cols]` BF16, `codes[rows, cols]` i8, `scales[rows, cols/32]` f32.
        unsafe { k.launch((r, (num_blocks as u32).div_ceil(8), 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        Ok(DevLinear::Q8 { codes, scales, k_rotated })
    }

    fn quantize_from_bf16_q4_gpu(
        dev: &HipDevice,
        k: &Kernel<'_>,
        src_bf16: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<Self, ModelError> {
        let num_blocks = cols / 32;
        let codes = dev.alloc(rows * (cols / 2)).map_err(core_err)?;
        let scales = dev.alloc(rows * num_blocks * 2).map_err(core_err)?;
        let mut s = src_bf16.handle;
        let mut c = codes.handle;
        let mut sc = scales.handle;
        let mut r = rows as u32;
        let mut col = cols as u32;
        let mut args = [ptr_arg(&mut s), ptr_arg(&mut c), ptr_arg(&mut sc), u32_arg(&mut r), u32_arg(&mut col)];
        // SAFETY: `src_bf16[rows, cols]` BF16, `codes[rows, cols/2]` u8, `scales[rows, cols/32]` u16 BF16.
        unsafe { k.launch((r, (num_blocks as u32).div_ceil(8), 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        Ok(DevLinear::Q4 { codes, scales })
    }
}

struct WideConnDev {
    read_logit: Buffer,
    write_logit: Buffer,
    retention_logit: Buffer,
}

impl WideConnDev {
    fn upload(dev: &HipDevice, w: &Weights, prefix: &str) -> Result<Self, ModelError> {
        Ok(Self {
            read_logit: upload_f32_tensor(dev, w, &format!("{prefix}.reader.read_logit"))?,
            write_logit: upload_f32_tensor(dev, w, &format!("{prefix}.writer.write_logit"))?,
            retention_logit: upload_f32_tensor(dev, w, &format!("{prefix}.writer.discount.retention_logit"))?,
        })
    }
}

struct GdpDevWeights {
    norm: Buffer,
    conn: WideConnDev,
    /// Fused `[wq | wk | wv | wo_gate | w_decay | w_beta]` BF16 projection sharing `attn_in`.
    w_qkvgdb: DevLinear,
    wo: DevLinear,
    o_norm: Buffer,
    q_conv: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
}

impl GdpDevWeights {
    fn upload(dev: &HipDevice, quant_q8: Option<&Kernel<'_>>, w: &Weights, p: &str) -> Result<Self, ModelError> {
        let names = [
            format!("{p}.attention.wq.weight"),
            format!("{p}.attention.wk.weight"),
            format!("{p}.attention.wv.weight"),
            format!("{p}.attention.wo_gate.weight"),
            format!("{p}.attention.w_decay.weight"),
            format!("{p}.attention.w_beta.weight"),
        ];
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        Ok(Self {
            norm: upload_f32_tensor(dev, w, &format!("{p}.attention_norm.weight"))?,
            conn: WideConnDev::upload(dev, w, &format!("{p}.attention_connection"))?,
            w_qkvgdb: DevLinear::upload_quant_concat(dev, quant_q8, w, &refs)?,
            wo: DevLinear::upload_quant(dev, quant_q8, None, w, &format!("{p}.attention.wo.weight"))?,
            o_norm: upload_f32_tensor(dev, w, &format!("{p}.attention.o_norm.weight"))?,
            q_conv: upload_f32_tensor(dev, w, &format!("{p}.attention.q_conv1d.weight"))?,
            k_conv: upload_f32_tensor(dev, w, &format!("{p}.attention.k_conv1d.weight"))?,
            v_conv: upload_f32_tensor(dev, w, &format!("{p}.attention.v_conv1d.weight"))?,
            a_log: upload_f32_tensor(dev, w, &format!("{p}.attention.decay.A_log"))?,
            dt_bias: upload_f32_tensor(dev, w, &format!("{p}.attention.decay.dt_bias"))?,
        })
    }
}

struct DsaDevWeights {
    norm: Buffer,
    conn: WideConnDev,
    /// Fused `[wq | wk | wv | idx_wk]` BF16 projection sharing `attn_in`.
    w_qkvk: DevLinear,
    wo: DevLinear,
    q_input_norm_w: Buffer,
    q_input_norm_b: Buffer,
    k_norm_w: Buffer,
    k_norm_b: Buffer,
    idx_wq_b: DevLinear,
    idx_weights_proj: DevLinear,
}

impl DsaDevWeights {
    fn upload(
        dev: &HipDevice,
        quant_q8: Option<&Kernel<'_>>,
        rot_k: &Kernel<'_>,
        w: &Weights,
        p: &str,
    ) -> Result<Self, ModelError> {
        let names = [
            format!("{p}.attention.wq.weight"),
            format!("{p}.attention.wk.weight"),
            format!("{p}.attention.wv.weight"),
            format!("{p}.attention.indexer.wk.weight"),
        ];
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        Ok(Self {
            norm: upload_f32_tensor(dev, w, &format!("{p}.attention_norm.weight"))?,
            conn: WideConnDev::upload(dev, w, &format!("{p}.attention_connection"))?,
            w_qkvk: DevLinear::upload_quant_concat(dev, quant_q8, w, &refs)?,
            wo: DevLinear::upload_quant(dev, quant_q8, Some(rot_k), w, &format!("{p}.attention.wo.weight"))?,
            q_input_norm_w: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.q_input_norm.weight"))?,
            q_input_norm_b: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.q_input_norm.bias"))?,
            k_norm_w: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.k_norm.weight"))?,
            k_norm_b: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.k_norm.bias"))?,
            idx_wq_b: DevLinear::upload_quant(dev, quant_q8, None, w, &format!("{p}.attention.indexer.wq_b.weight"))?,
            idx_weights_proj: DevLinear::upload_quant(
                dev,
                quant_q8,
                None,
                w,
                &format!("{p}.attention.indexer.weights_proj.weight"),
            )?,
        })
    }
}

struct DenseFfnDevWeights {
    norm: Buffer,
    conn: WideConnDev,
    w1: DevLinear,
    w2: DevLinear,
}

impl DenseFfnDevWeights {
    fn upload(
        dev: &HipDevice,
        quant_q8: Option<&Kernel<'_>>,
        rot_k: &Kernel<'_>,
        w: &Weights,
        p: &str,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            norm: upload_f32_tensor(dev, w, &format!("{p}.ffn_norm.weight"))?,
            conn: WideConnDev::upload(dev, w, &format!("{p}.ffn_connection"))?,
            w1: DevLinear::upload_quant(dev, quant_q8, None, w, &format!("{p}.ffn.ffn.w1.weight"))?,
            w2: DevLinear::upload_quant(dev, quant_q8, Some(rot_k), w, &format!("{p}.ffn.ffn.w2.weight"))?,
        })
    }
}

enum DevExperts {
    Mxfp4 { w1_codes: Buffer, w1_scales: Buffer, w2_codes: Buffer, w2_scales: Buffer, w2_k_rotated: bool },
    Bf16 { w1: Buffer, w2: Buffer },
}

struct MoeDevWeights {
    ffn_norm: Buffer,
    ffn_conn: WideConnDev,
    shortcut_norm: Buffer,
    shortcut_read_logit: Buffer,
    /// Fused `[gate | down_proj]` BF16 projection sharing `shortcut_in`.
    w_gate_down: DevLinear,
    router_biases: Buffer,
    latent_norm: Buffer,
    up_proj: DevLinear,
    shared_w1: DevLinear,
    shared_w2: DevLinear,
    experts: DevExperts,
}

impl DevExperts {
    fn upload(
        dev: &HipDevice,
        rot_k: &Kernel<'_>,
        w: &Weights,
        p: &str,
        cfg: &NemoChonkConfig,
    ) -> Result<Self, ModelError> {
        let m = &cfg.moe;
        match cfg.weight_format {
            NemoChonkWeightFormat::Fp8Mxfp4 => {
                let bs = cfg.quant.expect("quant present for Fp8Mxfp4").block_size_in;
                let w1_code_stride = m.expert_hidden_dim * (m.expert_latent_dim / 2);
                let w1_scale_stride = m.expert_hidden_dim * (m.expert_latent_dim / bs);
                let w2_code_stride = m.expert_latent_dim * (m.expert_hidden_dim / 2);
                let w2_scale_stride = m.expert_latent_dim * (m.expert_hidden_dim / bs);

                let w1_codes = dev.alloc(m.num_experts * w1_code_stride).map_err(core_err)?;
                let w1_scales = dev.alloc(m.num_experts * w1_scale_stride).map_err(core_err)?;
                let w2_codes = dev.alloc(m.num_experts * w2_code_stride).map_err(core_err)?;
                let w2_scales = dev.alloc(m.num_experts * w2_scale_stride).map_err(core_err)?;

                let mut w1c = Vec::with_capacity(m.num_experts);
                let mut w1s = Vec::with_capacity(m.num_experts);
                let mut w2c = Vec::with_capacity(m.num_experts);
                let mut w2s = Vec::with_capacity(m.num_experts);
                for e in 0..m.num_experts {
                    let ep = format!("{p}.experts.{e}");
                    w1c.push(w.bytes(&format!("{ep}.w1.weight"))?);
                    w1s.push(w.bytes(&format!("{ep}.w1.weight_scale"))?);
                    w2c.push(w.bytes(&format!("{ep}.w2.weight"))?);
                    w2s.push(w.bytes(&format!("{ep}.w2.weight_scale"))?);
                }
                dev.upload_staged_slices(&w1_codes, &w1c).map_err(core_err)?;
                dev.upload_staged_slices(&w1_scales, &w1s).map_err(core_err)?;
                dev.upload_staged_slices(&w2_codes, &w2c).map_err(core_err)?;
                dev.upload_staged_slices(&w2_scales, &w2s).map_err(core_err)?;
                let w2_k_rotated = should_rotate_k(m.expert_hidden_dim) && bs == 32;
                if w2_k_rotated {
                    let total_rows = m.num_experts * m.expert_latent_dim;
                    launch_rotate_rows_in_place(
                        rot_k,
                        &w2_codes,
                        total_rows,
                        m.expert_latent_dim,
                        m.expert_hidden_dim / 2,
                        32,
                    )?;
                    launch_rotate_rows_in_place(
                        rot_k,
                        &w2_scales,
                        total_rows,
                        m.expert_latent_dim,
                        m.expert_hidden_dim / bs,
                        2,
                    )?;
                    dev.synchronize().map_err(core_err)?;
                }
                Ok(DevExperts::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales, w2_k_rotated })
            }
            NemoChonkWeightFormat::Bf16 => {
                let w1_stride = m.expert_hidden_dim * m.expert_latent_dim * 2;
                let w2_stride = m.expert_latent_dim * m.expert_hidden_dim * 2;
                let w1 = dev.alloc(m.num_experts * w1_stride).map_err(core_err)?;
                let w2 = dev.alloc(m.num_experts * w2_stride).map_err(core_err)?;
                let mut w1s = Vec::with_capacity(m.num_experts);
                let mut w2s = Vec::with_capacity(m.num_experts);
                for e in 0..m.num_experts {
                    let ep = format!("{p}.experts.{e}");
                    w1s.push(w.bytes(&format!("{ep}.w1.weight"))?);
                    w2s.push(w.bytes(&format!("{ep}.w2.weight"))?);
                }
                dev.upload_staged_slices(&w1, &w1s).map_err(core_err)?;
                dev.upload_staged_slices(&w2, &w2s).map_err(core_err)?;
                Ok(DevExperts::Bf16 { w1, w2 })
            }
        }
    }
}

impl MoeDevWeights {
    fn upload(
        dev: &HipDevice,
        quant_q8: Option<&Kernel<'_>>,
        rot_k: &Kernel<'_>,
        w: &Weights,
        p: &str,
        cfg: &NemoChonkConfig,
    ) -> Result<Self, ModelError> {
        let experts = DevExperts::upload(dev, rot_k, w, p, cfg)?;
        let gd_names = [format!("{p}.gate.weight"), format!("{p}.routed_expert_down_proj.weight")];
        let gd_refs: Vec<&str> = gd_names.iter().map(String::as_str).collect();

        Ok(Self {
            ffn_norm: upload_f32_tensor(dev, w, &format!("{p}.ffn_norm.weight"))?,
            ffn_conn: WideConnDev::upload(dev, w, &format!("{p}.ffn_connection"))?,
            shortcut_norm: upload_f32_tensor(dev, w, &format!("{p}.shortcut_moe_pre_norm.weight"))?,
            shortcut_read_logit: upload_f32_tensor(dev, w, &format!("{p}.shortcut_moe_reader.read_logit"))?,
            w_gate_down: DevLinear::upload_quant_concat(dev, quant_q8, w, &gd_refs)?,
            router_biases: upload_f32_tensor(dev, w, &format!("{p}.router_biases"))?,
            latent_norm: upload_f32_tensor(dev, w, &format!("{p}.routed_expert_norm.weight"))?,
            up_proj: DevLinear::upload_quant(dev, quant_q8, None, w, &format!("{p}.routed_expert_up_proj.weight"))?,
            shared_w1: DevLinear::upload_quant(dev, quant_q8, None, w, &format!("{p}.shared_experts.w1.weight"))?,
            shared_w2: DevLinear::upload_quant(
                dev,
                quant_q8,
                Some(rot_k),
                w,
                &format!("{p}.shared_experts.w2.weight"),
            )?,
            experts,
        })
    }
}

enum DevBlock {
    GdpOnly { gdp: GdpDevWeights, gdp_slot: usize },
    DsaOnly { dsa: DsaDevWeights, dsa_slot: usize },
    DenseFfn { ffn: DenseFfnDevWeights },
    GdpMoe { gdp: GdpDevWeights, gdp_slot: usize, moe: MoeDevWeights },
    DsaMoe { dsa: DsaDevWeights, dsa_slot: usize, moe: MoeDevWeights },
}

struct DevGdpState {
    q_conv: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    recurrent: Buffer,
}

impl DevGdpState {
    fn new(dev: &HipDevice, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        let g = &cfg.gdp;
        let taps = (g.conv_kernel_size - 1).max(1);
        Ok(Self {
            q_conv: alloc_zero_f32(dev, g.q_dim() * taps)?,
            k_conv: alloc_zero_f32(dev, g.k_dim() * taps)?,
            v_conv: alloc_zero_f32(dev, g.v_dim() * taps)?,
            recurrent: alloc_zero_f32(dev, g.n_v_heads * g.v_head_dim * g.qk_head_dim)?,
        })
    }

    fn reset(&self, dev: &HipDevice) -> Result<(), ModelError> {
        dev.zero_async(&self.q_conv).map_err(core_err)?;
        dev.zero_async(&self.k_conv).map_err(core_err)?;
        dev.zero_async(&self.v_conv).map_err(core_err)?;
        dev.zero_async(&self.recurrent).map_err(core_err)?;
        Ok(())
    }

    fn copy_from_snapshot(&self, dev: &HipDevice, snap: &DevGdpSnapshots, idx: usize) -> Result<(), ModelError> {
        dev.copy_dto_d(&self.q_conv, 0, &snap.q_conv, idx * snap.q_conv_bytes, snap.q_conv_bytes).map_err(core_err)?;
        dev.copy_dto_d(&self.k_conv, 0, &snap.k_conv, idx * snap.k_conv_bytes, snap.k_conv_bytes).map_err(core_err)?;
        dev.copy_dto_d(&self.v_conv, 0, &snap.v_conv, idx * snap.v_conv_bytes, snap.v_conv_bytes).map_err(core_err)?;
        dev.copy_dto_d(&self.recurrent, 0, &snap.recurrent, idx * snap.rec_bytes, snap.rec_bytes).map_err(core_err)?;
        Ok(())
    }
}

/// Contiguous strided rollback snapshots for one GDP layer (`[max_snaps, ...]`).
struct DevGdpSnapshots {
    q_conv: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    recurrent: Buffer,
    q_conv_bytes: usize,
    k_conv_bytes: usize,
    v_conv_bytes: usize,
    rec_bytes: usize,
    max_snaps: usize,
}

impl DevGdpSnapshots {
    fn new(dev: &HipDevice, cfg: &NemoChonkConfig, max_snaps: usize) -> Result<Self, ModelError> {
        let g = &cfg.gdp;
        let taps = (g.conv_kernel_size - 1).max(1);
        let q_elems = g.q_dim() * taps;
        let k_elems = g.k_dim() * taps;
        let v_elems = g.v_dim() * taps;
        let r_elems = g.n_v_heads * g.v_head_dim * g.qk_head_dim;
        Ok(Self {
            q_conv: alloc_zero_f32(dev, max_snaps * q_elems)?,
            k_conv: alloc_zero_f32(dev, max_snaps * k_elems)?,
            v_conv: alloc_zero_f32(dev, max_snaps * v_elems)?,
            recurrent: alloc_zero_f32(dev, max_snaps * r_elems)?,
            q_conv_bytes: q_elems * 4,
            k_conv_bytes: k_elems * 4,
            v_conv_bytes: v_elems * 4,
            rec_bytes: r_elems * 4,
            max_snaps,
        })
    }
}

struct MtpLayerDev {
    attn_norm: Buffer,
    w_qkvk: DevLinear,
    wo: DevLinear,
    q_input_norm_w: Buffer,
    q_input_norm_b: Buffer,
    k_norm_w: Buffer,
    k_norm_b: Buffer,
    idx_wq_b: DevLinear,
    idx_weights_proj: DevLinear,
    ffn_norm: Buffer,
    shortcut_norm: Buffer,
    w_gate_down: DevLinear,
    router_biases: Buffer,
    latent_norm: Buffer,
    up_proj: DevLinear,
    shared_w1: DevLinear,
    shared_w2: DevLinear,
    experts: DevExperts,
}

impl MtpLayerDev {
    fn upload(
        dev: &HipDevice,
        quant_q8: Option<&Kernel<'_>>,
        rot_k: &Kernel<'_>,
        w: &Weights,
        p: &str,
        cfg: &NemoChonkConfig,
    ) -> Result<Self, ModelError> {
        let experts = DevExperts::upload(dev, rot_k, w, p, cfg)?;
        let qkvk_names = [
            format!("{p}.attention.wq.weight"),
            format!("{p}.attention.wk.weight"),
            format!("{p}.attention.wv.weight"),
            format!("{p}.attention.indexer.wk.weight"),
        ];
        let qkvk_refs: Vec<&str> = qkvk_names.iter().map(String::as_str).collect();
        let gd_names = [format!("{p}.gate.weight"), format!("{p}.routed_expert_down_proj.weight")];
        let gd_refs: Vec<&str> = gd_names.iter().map(String::as_str).collect();

        Ok(Self {
            attn_norm: upload_f32_tensor(dev, w, &format!("{p}.attention_norm.weight"))?,
            w_qkvk: DevLinear::upload_quant_concat(dev, quant_q8, w, &qkvk_refs)?,
            wo: DevLinear::upload_quant(dev, quant_q8, Some(rot_k), w, &format!("{p}.attention.wo.weight"))?,
            q_input_norm_w: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.q_input_norm.weight"))?,
            q_input_norm_b: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.q_input_norm.bias"))?,
            k_norm_w: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.k_norm.weight"))?,
            k_norm_b: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.k_norm.bias"))?,
            idx_wq_b: DevLinear::upload_quant(dev, quant_q8, None, w, &format!("{p}.attention.indexer.wq_b.weight"))?,
            idx_weights_proj: DevLinear::upload_quant(
                dev,
                quant_q8,
                None,
                w,
                &format!("{p}.attention.indexer.weights_proj.weight"),
            )?,
            ffn_norm: upload_f32_tensor(dev, w, &format!("{p}.ffn_norm.weight"))?,
            shortcut_norm: upload_f32_tensor(dev, w, &format!("{p}.shortcut_moe_pre_norm.weight"))?,
            w_gate_down: DevLinear::upload_quant_concat(dev, quant_q8, w, &gd_refs)?,
            router_biases: upload_f32_tensor(dev, w, &format!("{p}.router_biases"))?,
            latent_norm: upload_f32_tensor(dev, w, &format!("{p}.routed_expert_norm.weight"))?,
            up_proj: DevLinear::upload_quant(dev, quant_q8, None, w, &format!("{p}.routed_expert_up_proj.weight"))?,
            shared_w1: DevLinear::upload_quant(dev, quant_q8, None, w, &format!("{p}.shared_experts.w1.weight"))?,
            shared_w2: DevLinear::upload_quant(
                dev,
                quant_q8,
                Some(rot_k),
                w,
                &format!("{p}.shared_experts.w2.weight"),
            )?,
            experts,
        })
    }
}

struct MtpDev {
    norm_e: Buffer,
    norm_h: Buffer,
    linear: DevLinear,
    final_norm: Buffer,
    /// Optional Q4_0 copy of `output.weight` used strictly for speculative drafting (never for
    /// target verification), cutting draft head DRAM to ~226 MB (1.89x smaller than Q8_0) with
    /// zero target quality loss.
    lm_head_q4: Option<DevLinear>,
    layers: Vec<MtpLayerDev>,
    caches: Vec<DevDsaCache>,
    // Persistent target hidden states for MTP sync & rollback.
    last_target_hidden: Buffer,
    prev_target_hidden_verify: Buffer,
    verify_hiddens: Buffer,
    // Scratch buffers for batched MTP execution & multi-step drafting.
    concat: Buffer,
    residual: Buffer,
    prev_h_batch: Buffer,
    next_h_a: Buffer,
    next_h_b: Buffer,
    draft_toks: Buffer,
    // Per-layer strided GDP snapshots for speculative verification rollback (`max_snaps` slots).
    gdp_snapshots: Vec<DevGdpSnapshots>,
    max_snaps: usize,
}

impl MtpDev {
    #[allow(clippy::too_many_arguments)]
    fn upload(
        dev: &HipDevice,
        quant_q8: Option<&Kernel<'_>>,
        quant_q4_kernel: &Kernel<'_>,
        rot_k: &Kernel<'_>,
        output_weight_bf16: &Buffer,
        w: &Weights,
        cfg: &NemoChonkConfig,
        max_seq: usize,
        num_gdp: usize,
    ) -> Result<Option<Self>, ModelError> {
        let Some(mtp) = cfg.mtp else {
            return Ok(None);
        };
        let d = cfg.dim;
        let max_snaps = mtp.depth.max(MAX_SPEC_GUESSES);
        let max_verify = (max_snaps + 1).min(MAX_GPU_BATCH);
        let mut layers = Vec::with_capacity(mtp.n_layers);
        let mut caches = Vec::with_capacity(mtp.n_layers);
        for i in 0..mtp.n_layers {
            layers.push(MtpLayerDev::upload(dev, quant_q8, rot_k, w, &format!("mtp_layers.{i}"), cfg)?);
            caches.push(DevDsaCache::new(dev, max_seq, cfg.attn_kv_dim(), cfg.n_kv_heads, &mtp.dsa)?);
        }
        let mut gdp_snapshots = Vec::with_capacity(num_gdp);
        for _ in 0..num_gdp {
            gdp_snapshots.push(DevGdpSnapshots::new(dev, cfg, max_snaps)?);
        }
        let norm_e = upload_f32_tensor(dev, w, "mtp_norm_e.weight")?;
        let norm_h = upload_f32_tensor(dev, w, "mtp_norm_h.weight")?;
        let linear = DevLinear::upload_quant(dev, quant_q8, None, w, "mtp_linear.weight")?;
        let final_norm = upload_f32_tensor(dev, w, "mtp_norm.weight")?;
        let lm_head_q4 = if d.is_multiple_of(32) && cfg.weight_format == NemoChonkWeightFormat::Fp8Mxfp4 {
            Some(DevLinear::quantize_from_bf16_q4_gpu(dev, quant_q4_kernel, output_weight_bf16, cfg.vocab_size, d)?)
        } else {
            None
        };
        w.advise_dontneed_all();

        Ok(Some(Self {
            norm_e,
            norm_h,
            linear,
            final_norm,
            lm_head_q4,
            layers,
            caches,
            last_target_hidden: alloc_zero_f32(dev, d)?,
            prev_target_hidden_verify: alloc_zero_f32(dev, d)?,
            verify_hiddens: alloc_zero_f32(dev, max_verify * d)?,
            concat: alloc_zero_f32(dev, MAX_GPU_BATCH * 2 * d)?,
            residual: alloc_zero_f32(dev, MAX_GPU_BATCH * d)?,
            prev_h_batch: alloc_zero_f32(dev, MAX_GPU_BATCH * d)?,
            next_h_a: alloc_zero_f32(dev, d)?,
            next_h_b: alloc_zero_f32(dev, d)?,
            draft_toks: alloc_zero_f32(dev, max_snaps + 2)?,
            gdp_snapshots,
            max_snaps,
        }))
    }

    fn reset(&mut self, dev: &HipDevice) -> Result<(), ModelError> {
        dev.zero_async(&self.last_target_hidden).map_err(core_err)?;
        for c in &self.caches {
            c.reset(dev)?;
        }
        Ok(())
    }
}

struct PendingVerifyDev {
    start_pos: usize,
    tokens: Vec<u32>,
}

enum DevDsaBuf {
    Fp32(Buffer),
    Fp8 { q: Buffer, sc: Buffer },
}

impl DevDsaBuf {
    fn new(dev: &HipDevice, max_seq: usize, dim: usize, packed_fp8: bool) -> Result<Self, ModelError> {
        if packed_fp8 {
            let groups = dim / FP8_CACHE_GROUP;
            Ok(Self::Fp8 { q: alloc_zero_bytes(dev, max_seq * dim)?, sc: alloc_zero_f32(dev, max_seq * groups)? })
        } else {
            Ok(Self::Fp32(alloc_zero_f32(dev, max_seq * dim)?))
        }
    }

    fn reset(&self, dev: &HipDevice) -> Result<(), ModelError> {
        match self {
            Self::Fp32(b) => dev.zero_async(b).map_err(core_err)?,
            Self::Fp8 { q, sc } => {
                dev.zero_async(q).map_err(core_err)?;
                dev.zero_async(sc).map_err(core_err)?;
            }
        }
        Ok(())
    }

    fn estimate_bytes(&self, pos: usize, dim: usize) -> usize {
        match self {
            Self::Fp32(_) => pos * dim * std::mem::size_of::<f32>(),
            Self::Fp8 { .. } => {
                let groups = dim / FP8_CACHE_GROUP;
                pos * (dim + groups * std::mem::size_of::<f32>())
            }
        }
    }

    fn snapshot(&self, dev: &HipDevice, pos: usize, dim: usize) -> Result<NemoChonkDsaBufSnapshot, ModelError> {
        match self {
            Self::Fp32(b) => Ok(NemoChonkDsaBufSnapshot::Fp32(download_f32_vec(dev, b, pos * dim)?)),
            Self::Fp8 { q, sc } => {
                let groups = dim / FP8_CACHE_GROUP;
                let mut q_bytes = vec![0u8; pos * dim];
                if !q_bytes.is_empty() {
                    dev.download(q, &mut q_bytes).map_err(core_err)?;
                }
                let sc_vals = download_f32_vec(dev, sc, pos * groups)?;
                Ok(NemoChonkDsaBufSnapshot::Fp8 { q: q_bytes, sc: sc_vals })
            }
        }
    }

    fn validate_snapshot(&self, snap: &NemoChonkDsaBufSnapshot, pos: usize, dim: usize) -> Result<(), ModelError> {
        match (self, snap) {
            (Self::Fp32(_), NemoChonkDsaBufSnapshot::Fp32(v)) if v.len() == pos * dim => Ok(()),
            (Self::Fp8 { .. }, NemoChonkDsaBufSnapshot::Fp8 { q, sc })
                if q.len() == pos * dim && sc.len() == pos * (dim / FP8_CACHE_GROUP) =>
            {
                Ok(())
            }
            _ => Err(ModelError::Format("snapshot DSA buffer format or length mismatch".into())),
        }
    }

    fn restore(&self, dev: &HipDevice, snap: &NemoChonkDsaBufSnapshot) -> Result<(), ModelError> {
        match (self, snap) {
            (Self::Fp32(b), NemoChonkDsaBufSnapshot::Fp32(v)) => upload_f32_into(dev, b, v),
            (Self::Fp8 { q, sc }, NemoChonkDsaBufSnapshot::Fp8 { q: q_bytes, sc: sc_vals }) => {
                if !q_bytes.is_empty() {
                    dev.upload(q, q_bytes).map_err(core_err)?;
                }
                upload_f32_into(dev, sc, sc_vals)
            }
            _ => Err(ModelError::Format("snapshot DSA buffer format mismatch".into())),
        }
    }
}

struct DevDsaCache {
    k: DevDsaBuf,
    v: DevDsaBuf,
    idx_k: DevDsaBuf,
    kv_dim: usize,
    idx_dim: usize,
}

impl DevDsaCache {
    fn new(
        dev: &HipDevice,
        max_seq: usize,
        kv_dim: usize,
        n_kv_heads: usize,
        dcfg: &dluth_model::nemochonk::NemoChonkDsaConfig,
    ) -> Result<Self, ModelError> {
        let packed_kv = dcfg.fp8_kv_cache && n_kv_heads == 1 && kv_dim == 256;
        let packed_idx = dcfg.fp8_indexer && dcfg.head_dim == 128 && dcfg.n_heads == 4;
        Ok(Self {
            k: DevDsaBuf::new(dev, max_seq, kv_dim, packed_kv)?,
            v: DevDsaBuf::new(dev, max_seq, kv_dim, packed_kv)?,
            idx_k: DevDsaBuf::new(dev, max_seq, dcfg.head_dim, packed_idx)?,
            kv_dim,
            idx_dim: dcfg.head_dim,
        })
    }

    fn reset(&self, dev: &HipDevice) -> Result<(), ModelError> {
        self.k.reset(dev)?;
        self.v.reset(dev)?;
        self.idx_k.reset(dev)?;
        Ok(())
    }

    fn estimate_bytes(&self, pos: usize) -> usize {
        self.k.estimate_bytes(pos, self.kv_dim)
            + self.v.estimate_bytes(pos, self.kv_dim)
            + self.idx_k.estimate_bytes(pos, self.idx_dim)
    }

    fn snapshot(&self, dev: &HipDevice, pos: usize) -> Result<NemoChonkDsaSnapshot, ModelError> {
        Ok(NemoChonkDsaSnapshot {
            k: self.k.snapshot(dev, pos, self.kv_dim)?,
            v: self.v.snapshot(dev, pos, self.kv_dim)?,
            idx_k: self.idx_k.snapshot(dev, pos, self.idx_dim)?,
        })
    }

    fn validate_snapshot(&self, snap: &NemoChonkDsaSnapshot, pos: usize) -> Result<(), ModelError> {
        self.k.validate_snapshot(&snap.k, pos, self.kv_dim)?;
        self.v.validate_snapshot(&snap.v, pos, self.kv_dim)?;
        self.idx_k.validate_snapshot(&snap.idx_k, pos, self.idx_dim)?;
        Ok(())
    }

    fn restore(&self, dev: &HipDevice, snap: &NemoChonkDsaSnapshot) -> Result<(), ModelError> {
        self.k.restore(dev, &snap.k)?;
        self.v.restore(dev, &snap.v)?;
        self.idx_k.restore(dev, &snap.idx_k)?;
        Ok(())
    }
}

struct Scratch {
    token_ids: Buffer,
    d_pos: Buffer,
    d_mtp_pos: Buffer,
    img_slot_ids: Buffer,
    mixed_img_embeds: Buffer,
    flat_embeds: Buffer,
    streams: Buffer,
    attn_in: Buffer,
    shortcut_in: Buffer,
    ffn_in: Buffer,
    update: Buffer,
    extra_update: Buffer,
    // GDP scratch (batched to MAX_GPU_BATCH)
    gdp_q_raw: Buffer,
    gdp_k_raw: Buffer,
    gdp_v_raw: Buffer,
    gdp_q: Buffer,
    gdp_k: Buffer,
    gdp_v: Buffer,
    gdp_gate: Buffer,
    gdp_decay: Buffer,
    gdp_beta: Buffer,
    gdp_normed: Buffer,
    gdp_conv_hist_tmp: Buffer,
    // DSA scratch (batched to MAX_GPU_BATCH)
    dsa_q: Buffer,
    dsa_k: Buffer,
    dsa_v: Buffer,
    dsa_ctx: Buffer,
    dsa_q_in_ln: Buffer,
    dsa_idx_q: Buffer,
    dsa_idx_k_raw: Buffer,
    dsa_idx_k: Buffer,
    dsa_idx_w: Buffer,
    dsa_scores: Buffer,
    dsa_scores_cap: usize,
    dsa_selected: Buffer,
    dsa_topk_s1_scores: Buffer,
    dsa_topk_s1_indices: Buffer,
    // FFN / MoE scratch (batched to MAX_GPU_BATCH)
    dense_mid: Buffer,
    shared_mid: Buffer,
    router_logits: Buffer,
    topk_ids: Buffer,
    topk_weights: Buffer,
    moe_offsets: Buffer,
    moe_sorted_slots: Buffer,
    moe_active_experts: Buffer,
    moe_n_active: Buffer,
    moe_tile_eid: Buffer,
    moe_tile_start: Buffer,
    moe_tile_count: Buffer,
    moe_n_tiles: Buffer,
    latent: Buffer,
    exp_mid: Buffer,
    exp_out: Buffer,
    routed_latent: Buffer,
    // Fused projection staging buffer `[MAX_GPU_BATCH, max(gdp_fused, dsa_fused, moe_fused)]`
    fused_out: Buffer,
    // Pre-cast BF16 activations for WMMA matmul & grouped MoE `[MAX_GPU_BATCH, max_cols]` u16
    x_bf16: Buffer,
    // Logits & greedy tokens
    final_h: Buffer,
    logits: Buffer,
    logits_verify: Buffer,
    argmax_tok: Buffer,
    argmax_part_v: Buffer,
    argmax_part_i: Buffer,
    argmax_part_v2: Buffer,
    near_pairs: Buffer,
    near_counts: Buffer,
}

const NEAR_LOGITS_CAP: usize = 2048;

impl Scratch {
    fn new(dev: &HipDevice, cfg: &NemoChonkConfig, max_seq: usize) -> Result<Self, ModelError> {
        let b = MAX_GPU_BATCH;
        let max_verify = cfg.mtp.map_or(1, |m| m.depth.max(MAX_SPEC_GUESSES) + 1).min(b);
        let d = cfg.dim;
        let g = &cfg.gdp;
        let m = &cfg.moe;
        let top_k = m.num_experts_per_tok;
        let idx_q_dim = cfg.dsa.q_dim().max(cfg.mtp.map_or(0, |mt| mt.dsa.q_dim()));
        let idx_hd = cfg.dsa.head_dim.max(cfg.mtp.map_or(0, |mt| mt.dsa.head_dim));
        let idx_nh = cfg.dsa.n_heads.max(cfg.mtp.map_or(0, |mt| mt.dsa.n_heads));
        let topk_cap = cfg.dsa.topk.max(cfg.mtp.map_or(0, |mt| mt.dsa.topk)).min(max_seq).max(1);
        // Up to 64 MiB (16M f32s) of batched indexer scores so >topk prefill processes up to 64
        // tokens simultaneously even at 256K context and >topk verify HIP Graphs always fit.
        let dsa_scores_cap = (max_verify * max_seq).max((64 * max_seq).min(16 * 1024 * 1024));
        let fused_rows = (g.q_dim() + g.k_dim() + g.v_dim() + g.o_dim() + g.n_v_heads + g.beta_dim())
            .max(cfg.attn_q_dim() + 2 * cfg.attn_kv_dim() + idx_hd)
            .max(m.num_experts + m.expert_latent_dim);
        let gdp_wy_capable = g.n_qk_heads == g.n_v_heads
            && g.v_head_dim == 64
            && g.qk_head_dim == 128
            && g.num_householder == 3
            && g.conv_kernel_size == 4;
        // When the zero-copy chunked WY prefill path is available (`batch >= 32`), `gdp_*_raw` and
        // `gdp_gate` are only needed for small batches (`< 32`) / MTP verify, and `gdp_{q,k,v}`
        // store head-major BF16 (2 B/elem), saving ~435 MB of unified memory at `MAX_GPU_BATCH=4096`.
        let gdp_raw_b = if gdp_wy_capable { max_verify.max(32).min(b) } else { b };
        let gdp_qkv_elems = |dim: usize| {
            if gdp_wy_capable {
                (b * dim).div_ceil(2).max(gdp_raw_b * dim)
            } else {
                b * dim
            }
        };
        let conv_hist_tmp_elems = (g.q_dim() + g.k_dim() + g.v_dim()) * (g.conv_kernel_size - 1).max(1);
        let max_moe_tiles = (b * top_k).min(m.num_experts) + (b * top_k) / 32 + 1;
        // MXFP4 prefill (`batch >= 48`) writes `exp_mid` in BF16 (2 B/elem), halving scratch from
        // 671 MB to 335 MB at `MAX_GPU_BATCH = 4096`, while small-batch (`< 48`) and BF16 models
        // still get full FP32 capacity.
        let mxfp4_moe_wmma_capable = cfg.weight_format == NemoChonkWeightFormat::Fp8Mxfp4
            && m.num_experts <= 512
            && m.expert_latent_dim.is_multiple_of(64)
            && m.expert_hidden_dim.is_multiple_of(64);
        let exp_mid_f32s = if mxfp4_moe_wmma_capable {
            (b * top_k * m.expert_hidden_dim).div_ceil(2).max(48.min(b) * top_k * m.expert_hidden_dim)
        } else {
            b * top_k * m.expert_hidden_dim
        };
        let max_x_bf16_cols = d
            .max(2 * d)
            .max(cfg.hidden_dim)
            .max(cfg.attn_q_dim())
            .max(idx_q_dim)
            .max(g.o_dim())
            .max(m.expert_hidden_dim)
            .max(m.expert_latent_dim);
        Ok(Self {
            token_ids: alloc_zero_f32(dev, b)?,
            d_pos: alloc_zero_f32(dev, 1)?,
            d_mtp_pos: alloc_zero_f32(dev, 1)?,
            img_slot_ids: alloc_zero_f32(dev, b)?,
            mixed_img_embeds: alloc_zero_f32(dev, b * d)?,
            flat_embeds: alloc_zero_f32(dev, b * d)?,
            streams: alloc_zero_f32(dev, b * cfg.wide_residual.num_residuals * d)?,
            attn_in: alloc_zero_f32(dev, b * d)?,
            shortcut_in: alloc_zero_f32(dev, b * d)?,
            ffn_in: alloc_zero_f32(dev, b * d)?,
            update: alloc_zero_f32(dev, b * d)?,
            extra_update: alloc_zero_f32(dev, b * d)?,
            gdp_q_raw: alloc_zero_f32(dev, gdp_raw_b * g.q_dim())?,
            gdp_k_raw: alloc_zero_f32(dev, gdp_raw_b * g.k_dim())?,
            gdp_v_raw: alloc_zero_f32(dev, gdp_raw_b * g.v_dim())?,
            gdp_q: alloc_zero_f32(dev, gdp_qkv_elems(g.q_dim()))?,
            gdp_k: alloc_zero_f32(dev, gdp_qkv_elems(g.k_dim()))?,
            gdp_v: alloc_zero_f32(dev, gdp_qkv_elems(g.v_dim()))?,
            gdp_gate: alloc_zero_f32(dev, gdp_raw_b * g.o_dim())?,
            gdp_decay: alloc_zero_f32(dev, b * g.n_v_heads)?,
            gdp_beta: alloc_zero_f32(dev, b * g.beta_dim())?,
            gdp_normed: alloc_zero_f32(dev, b * g.o_dim())?,
            gdp_conv_hist_tmp: alloc_zero_f32(dev, conv_hist_tmp_elems)?,
            dsa_q: alloc_zero_f32(dev, b * cfg.attn_q_dim())?,
            dsa_k: alloc_zero_f32(dev, b * cfg.attn_kv_dim())?,
            dsa_v: alloc_zero_f32(dev, b * cfg.attn_kv_dim())?,
            dsa_ctx: alloc_zero_f32(dev, b * cfg.attn_q_dim())?,
            dsa_q_in_ln: alloc_zero_f32(dev, b * d)?,
            dsa_idx_q: alloc_zero_f32(dev, b * idx_q_dim)?,
            dsa_idx_k_raw: alloc_zero_f32(dev, b * idx_hd)?,
            dsa_idx_k: alloc_zero_f32(dev, b * idx_hd)?,
            dsa_idx_w: alloc_zero_f32(dev, b * idx_nh)?,
            dsa_scores: alloc_zero_f32(dev, dsa_scores_cap)?,
            dsa_scores_cap,
            dsa_selected: alloc_zero_f32(dev, DSA_PREFILL_SUB_CAP * topk_cap)?,
            dsa_topk_s1_scores: alloc_zero_f32(dev, max_verify * 8 * topk_cap)?,
            dsa_topk_s1_indices: alloc_zero_f32(dev, max_verify * 8 * topk_cap)?,
            dense_mid: alloc_zero_f32(dev, b * cfg.hidden_dim)?,
            shared_mid: alloc_zero_f32(dev, b * m.expert_hidden_dim)?,
            router_logits: alloc_zero_f32(dev, b * m.num_experts)?,
            topk_ids: alloc_zero_f32(dev, b * top_k)?,
            topk_weights: alloc_zero_f32(dev, b * top_k)?,
            moe_offsets: alloc_zero_f32(dev, m.num_experts + 1)?,
            moe_sorted_slots: alloc_zero_f32(dev, b * top_k)?,
            moe_active_experts: alloc_zero_f32(dev, m.num_experts)?,
            moe_n_active: alloc_zero_f32(dev, 1)?,
            moe_tile_eid: alloc_zero_f32(dev, max_moe_tiles)?,
            moe_tile_start: alloc_zero_f32(dev, max_moe_tiles)?,
            moe_tile_count: alloc_zero_f32(dev, max_moe_tiles)?,
            moe_n_tiles: alloc_zero_f32(dev, 1)?,
            latent: alloc_zero_f32(dev, b * m.expert_latent_dim)?,
            exp_mid: alloc_zero_f32(dev, exp_mid_f32s)?,
            exp_out: alloc_zero_f32(dev, b * top_k * m.expert_latent_dim)?,
            routed_latent: alloc_zero_f32(dev, b * m.expert_latent_dim)?,
            fused_out: alloc_zero_f32(dev, b * fused_rows)?,
            x_bf16: alloc_zero_f32(dev, b * max_x_bf16_cols.div_ceil(2))?,
            final_h: alloc_zero_f32(dev, b * d)?,
            logits: alloc_zero_f32(dev, cfg.vocab_size)?,
            logits_verify: alloc_zero_f32(dev, max_verify * cfg.vocab_size)?,
            argmax_tok: alloc_zero_f32(dev, max_verify)?,
            argmax_part_v: alloc_zero_f32(dev, max_verify * ARGMAX_PARTS as usize)?,
            argmax_part_i: alloc_zero_f32(dev, max_verify * ARGMAX_PARTS as usize)?,
            argmax_part_v2: alloc_zero_f32(dev, max_verify * ARGMAX_PARTS as usize)?,
            near_pairs: alloc_zero_f32(dev, max_verify * NEAR_LOGITS_CAP * 2)?,
            near_counts: alloc_zero_f32(dev, max_verify)?,
        })
    }
}

struct Kernels<'m> {
    embed_broadcast: Kernel<'m>,
    wide_read_rmsnorm: Kernel<'m>,
    wide_write: Kernel<'m>,
    matvec_bf16: Kernel<'m>,
    gdp_conv1d_silu: Kernel<'m>,
    layernorm: Kernel<'m>,
    fp8_roundtrip_128: Kernel<'m>,
    dsa_indexer_scores: Kernel<'m>,
    dsa_select_topk: Kernel<'m>,
    sparse_mqa: Kernel<'m>,
    sigmoid_route: Kernel<'m>,
    moe_mxfp4_matvec: Kernel<'m>,
    moe_bf16_matvec: Kernel<'m>,
    moe_reduce_rmsnorm: Kernel<'m>,
    // Batched & MTP kernels
    embed_broadcast_batch: Kernel<'m>,
    wide_write_read_rmsnorm_batch: Kernel<'m>,
    matmul_bf16: Kernel<'m>,
    matmul_bf16_b8: Kernel<'m>,
    layernorm_batch: Kernel<'m>,
    sigmoid_route_batch: Kernel<'m>,
    moe_mxfp4_matvec_batch: Kernel<'m>,
    moe_bf16_matvec_batch: Kernel<'m>,
    moe_reduce_rmsnorm_batch: Kernel<'m>,
    mtp_fuse_norm: Kernel<'m>,
    rmsnorm_batch: Kernel<'m>,
    add_inplace: Kernel<'m>,
    embed_mixed_batch: Kernel<'m>,
    mtp_fuse_norm_f32: Kernel<'m>,
    // Strix Halo performance kernels (Q8_0/Q4_0, WMMA, fused GDP, grouped MoE, d_pos graphs)
    quantize_bf16_to_q8: Kernel<'m>,
    matvec_q8: Kernel<'m>,
    matmul_q8_b8: Kernel<'m>,
    matmul_q8_dot2_b8: Kernel<'m>,
    matmul_q8_dot2_b12: Kernel<'m>,
    matmul_q8_dot2_b16: Kernel<'m>,
    matmul_q8_wmma_128: Kernel<'m>,
    matmul_q8_wmma_256: Kernel<'m>,
    quantize_bf16_to_q4: Kernel<'m>,
    matvec_q4: Kernel<'m>,
    matmul_bf16_dot2_b12: Kernel<'m>,
    matmul_bf16_dot2_b16: Kernel<'m>,
    matmul_bf16_wmma: Kernel<'m>,
    matmul_bf16_wmma_128: Kernel<'m>,
    matmul_bf16_wmma_256: Kernel<'m>,
    gdp_conv1d_silu_fused_batch: Kernel<'m>,
    gdp_recurrent_norm_batch: Kernel<'m>,
    moe_group_slots: Kernel<'m>,
    moe_mxfp4_grouped: Kernel<'m>,
    moe_mxfp4_grouped_8l: Kernel<'m>,
    moe_mxfp4_grouped_wmma: Kernel<'m>,
    moe_mxfp4_grouped_wmma_m64: Kernel<'m>,
    moe_mxfp4_grouped_wmma_m128: Kernel<'m>,
    moe_mxfp4_grouped_wmma_m128_n256: Kernel<'m>,
    dsa_cache_write_dpos: Kernel<'m>,
    dsa_sparse_mqa_dpos: Kernel<'m>,
    deinterleave_6: Kernel<'m>,
    argmax_part: Kernel<'m>,
    argmax_reduce: Kernel<'m>,
    argmax_part_top2: Kernel<'m>,
    argmax_reduce_top2: Kernel<'m>,
    gdp_conv1d_silu_prefill: Kernel<'m>,
    gdp_conv1d_prep_hm: Kernel<'m>,
    gdp_wy_all_in_one_c16: Kernel<'m>,
    gdp_prep_wy_p1_c16: Kernel<'m>,
    gdp_prep_wy_p1_c16_bf16: Kernel<'m>,
    gdp_wy_p2_c16: Kernel<'m>,
    gdp_prep_prefill: Kernel<'m>,
    gdp_prefill_split: Kernel<'m>,
    gdp_post_norm_batch: Kernel<'m>,
    dsa_indexer_scores_batch: Kernel<'m>,
    dsa_select_topk_batch: Kernel<'m>,
    dsa_cache_write_fp8_128: Kernel<'m>,
    dsa_indexer_scores_wmma: Kernel<'m>,
    dsa_select_topk_dpos_s1: Kernel<'m>,
    dsa_select_topk_dpos: Kernel<'m>,
    dsa_sparse_mqa_dpos_fp8: Kernel<'m>,
    dsa_mqa_shared_fp8_wmma: Kernel<'m>,
    f32_to_bf16: Kernel<'m>,
    f32_to_bf16_strided: Kernel<'m>,
    f32_to_bf16_rot: Kernel<'m>,
    rotate_rows_in_place: Kernel<'m>,
    filter_near_logits: Kernel<'m>,
}

impl<'m> Kernels<'m> {
    fn load(module: &'m Module<'_>) -> Result<Self, ModelError> {
        Ok(Self {
            embed_broadcast: module.kernel("nemochonk_embed_broadcast_bf16").map_err(hip_err)?,
            wide_read_rmsnorm: module.kernel("nemochonk_wide_read_rmsnorm").map_err(hip_err)?,
            wide_write: module.kernel("nemochonk_wide_write").map_err(hip_err)?,
            matvec_bf16: module.kernel("nemochonk_matvec_bf16").map_err(hip_err)?,
            gdp_conv1d_silu: module.kernel("nemochonk_gdp_conv1d_silu").map_err(hip_err)?,
            layernorm: module.kernel("nemochonk_layernorm").map_err(hip_err)?,
            fp8_roundtrip_128: module.kernel("nemochonk_fp8_roundtrip_128").map_err(hip_err)?,
            dsa_indexer_scores: module.kernel("nemochonk_dsa_indexer_scores").map_err(hip_err)?,
            dsa_select_topk: module.kernel("nemochonk_dsa_select_topk").map_err(hip_err)?,
            sparse_mqa: module.kernel("nemochonk_sparse_mqa").map_err(hip_err)?,
            sigmoid_route: module.kernel("nemochonk_sigmoid_score_bias_route").map_err(hip_err)?,
            moe_mxfp4_matvec: module.kernel("nemochonk_moe_mxfp4_matvec").map_err(hip_err)?,
            moe_bf16_matvec: module.kernel("nemochonk_moe_bf16_matvec").map_err(hip_err)?,
            moe_reduce_rmsnorm: module.kernel("nemochonk_moe_reduce_rmsnorm").map_err(hip_err)?,
            embed_broadcast_batch: module.kernel("nemochonk_embed_broadcast_bf16_batch").map_err(hip_err)?,
            wide_write_read_rmsnorm_batch: module.kernel("nemochonk_wide_write_read_rmsnorm_batch").map_err(hip_err)?,
            matmul_bf16: module.kernel("nemochonk_matmul_bf16").map_err(hip_err)?,
            matmul_bf16_b8: module.kernel("nemochonk_matmul_bf16_b8").map_err(hip_err)?,
            layernorm_batch: module.kernel("nemochonk_layernorm_batch").map_err(hip_err)?,
            sigmoid_route_batch: module.kernel("nemochonk_sigmoid_score_bias_route_batch").map_err(hip_err)?,
            moe_mxfp4_matvec_batch: module.kernel("nemochonk_moe_mxfp4_matvec_batch").map_err(hip_err)?,
            moe_bf16_matvec_batch: module.kernel("nemochonk_moe_bf16_matvec_batch").map_err(hip_err)?,
            moe_reduce_rmsnorm_batch: module.kernel("nemochonk_moe_reduce_rmsnorm_batch").map_err(hip_err)?,
            mtp_fuse_norm: module.kernel("nemochonk_mtp_fuse_norm").map_err(hip_err)?,
            rmsnorm_batch: module.kernel("nemochonk_rmsnorm_batch").map_err(hip_err)?,
            add_inplace: module.kernel("nemochonk_add_inplace").map_err(hip_err)?,
            embed_mixed_batch: module.kernel("nemochonk_embed_mixed_batch").map_err(hip_err)?,
            mtp_fuse_norm_f32: module.kernel("nemochonk_mtp_fuse_norm_f32").map_err(hip_err)?,
            quantize_bf16_to_q8: module.kernel("nemochonk_quantize_bf16_to_q8").map_err(hip_err)?,
            matvec_q8: module.kernel("nemochonk_matvec_q8").map_err(hip_err)?,
            matmul_q8_b8: module.kernel("nemochonk_matmul_q8_b8").map_err(hip_err)?,
            matmul_q8_dot2_b8: module.kernel("nemochonk_matmul_q8_dot2_b8").map_err(hip_err)?,
            matmul_q8_dot2_b12: module.kernel("nemochonk_matmul_q8_dot2_b12").map_err(hip_err)?,
            matmul_q8_dot2_b16: module.kernel("nemochonk_matmul_q8_dot2_b16").map_err(hip_err)?,
            matmul_q8_wmma_128: module.kernel("nemochonk_matmul_q8_wmma_128").map_err(hip_err)?,
            matmul_q8_wmma_256: module.kernel("nemochonk_matmul_q8_wmma_256").map_err(hip_err)?,
            quantize_bf16_to_q4: module.kernel("nemochonk_quantize_bf16_to_q4").map_err(hip_err)?,
            matvec_q4: module.kernel("nemochonk_matvec_q4").map_err(hip_err)?,
            matmul_bf16_dot2_b12: module.kernel("nemochonk_matmul_bf16_dot2_b12").map_err(hip_err)?,
            matmul_bf16_dot2_b16: module.kernel("nemochonk_matmul_bf16_dot2_b16").map_err(hip_err)?,
            matmul_bf16_wmma: module.kernel("nemochonk_matmul_bf16_wmma").map_err(hip_err)?,
            matmul_bf16_wmma_128: module.kernel("nemochonk_matmul_bf16_wmma_128").map_err(hip_err)?,
            matmul_bf16_wmma_256: module.kernel("nemochonk_matmul_bf16_wmma_256").map_err(hip_err)?,
            gdp_conv1d_silu_fused_batch: module.kernel("nemochonk_gdp_conv1d_silu_fused_batch").map_err(hip_err)?,
            gdp_recurrent_norm_batch: module.kernel("nemochonk_gdp_recurrent_norm_batch").map_err(hip_err)?,
            moe_group_slots: module.kernel("nemochonk_moe_group_slots").map_err(hip_err)?,
            moe_mxfp4_grouped: module.kernel("nemochonk_moe_mxfp4_grouped").map_err(hip_err)?,
            moe_mxfp4_grouped_8l: module.kernel("nemochonk_moe_mxfp4_grouped_8l").map_err(hip_err)?,
            moe_mxfp4_grouped_wmma: module.kernel("nemochonk_moe_mxfp4_grouped_wmma").map_err(hip_err)?,
            moe_mxfp4_grouped_wmma_m64: module.kernel("nemochonk_moe_mxfp4_grouped_wmma_m64").map_err(hip_err)?,
            moe_mxfp4_grouped_wmma_m128: module.kernel("nemochonk_moe_mxfp4_grouped_wmma_m128").map_err(hip_err)?,
            moe_mxfp4_grouped_wmma_m128_n256: module
                .kernel("nemochonk_moe_mxfp4_grouped_wmma_m128_n256")
                .map_err(hip_err)?,
            dsa_cache_write_dpos: module.kernel("nemochonk_dsa_cache_write_dpos").map_err(hip_err)?,
            dsa_sparse_mqa_dpos: module.kernel("nemochonk_dsa_sparse_mqa_dpos").map_err(hip_err)?,
            deinterleave_6: module.kernel("nemochonk_deinterleave_6").map_err(hip_err)?,
            argmax_part: module.kernel("nemochonk_argmax_part").map_err(hip_err)?,
            argmax_reduce: module.kernel("nemochonk_argmax_reduce").map_err(hip_err)?,
            argmax_part_top2: module.kernel("nemochonk_argmax_part_top2").map_err(hip_err)?,
            argmax_reduce_top2: module.kernel("nemochonk_argmax_reduce_top2").map_err(hip_err)?,
            gdp_conv1d_silu_prefill: module.kernel("nemochonk_gdp_conv1d_silu_prefill").map_err(hip_err)?,
            gdp_conv1d_prep_hm: module.kernel("nemochonk_gdp_conv1d_prep_hm").map_err(hip_err)?,
            gdp_wy_all_in_one_c16: module.kernel("nemochonk_gdp_wy_all_in_one_c16").map_err(hip_err)?,
            gdp_prep_wy_p1_c16: module.kernel("nemochonk_gdp_prep_wy_p1_c16").map_err(hip_err)?,
            gdp_prep_wy_p1_c16_bf16: module.kernel("nemochonk_gdp_prep_wy_p1_c16_bf16").map_err(hip_err)?,
            gdp_wy_p2_c16: module.kernel("nemochonk_gdp_wy_p2_c16").map_err(hip_err)?,
            gdp_prep_prefill: module.kernel("nemochonk_gdp_prep_prefill").map_err(hip_err)?,
            gdp_prefill_split: module.kernel("nemochonk_gdp_prefill_split").map_err(hip_err)?,
            gdp_post_norm_batch: module.kernel("nemochonk_gdp_post_norm_batch").map_err(hip_err)?,
            dsa_indexer_scores_batch: module.kernel("nemochonk_dsa_indexer_scores_batch").map_err(hip_err)?,
            dsa_select_topk_batch: module.kernel("nemochonk_dsa_select_topk_batch").map_err(hip_err)?,
            dsa_cache_write_fp8_128: module.kernel("nemochonk_dsa_cache_write_fp8_128").map_err(hip_err)?,
            dsa_indexer_scores_wmma: module.kernel("nemochonk_dsa_indexer_scores_wmma").map_err(hip_err)?,
            dsa_select_topk_dpos_s1: module.kernel("nemochonk_dsa_select_topk_dpos_s1").map_err(hip_err)?,
            dsa_select_topk_dpos: module.kernel("nemochonk_dsa_select_topk_dpos").map_err(hip_err)?,
            dsa_sparse_mqa_dpos_fp8: module.kernel("nemochonk_dsa_sparse_mqa_dpos_fp8").map_err(hip_err)?,
            dsa_mqa_shared_fp8_wmma: module.kernel("nemochonk_dsa_mqa_shared_fp8_wmma").map_err(hip_err)?,
            f32_to_bf16: module.kernel("nemochonk_f32_to_bf16").map_err(hip_err)?,
            f32_to_bf16_strided: module.kernel("nemochonk_f32_to_bf16_strided").map_err(hip_err)?,
            f32_to_bf16_rot: module.kernel("nemochonk_f32_to_bf16_rot").map_err(hip_err)?,
            rotate_rows_in_place: module.kernel("nemochonk_rotate_rows_in_place").map_err(hip_err)?,
            filter_near_logits: module.kernel("nemochonk_filter_near_logits").map_err(hip_err)?,
        })
    }
}

struct WideWriteSpec<'a> {
    update: &'a Buffer,
    extra: Option<&'a Buffer>,
    conn: &'a WideConnDev,
}

struct WideReadSpec<'a> {
    read_logit: &'a Buffer,
    norm_w: &'a Buffer,
    out_f32: u64,
    out_bf16: u64,
}

/// GPU implementation of `NemoChonkOps` for AMD Strix Halo (`gfx1151`).
pub struct HipNemoChonkOps<'d, 'm> {
    dev: &'d HipDevice,
    k: Kernels<'m>,
    cfg: NemoChonkConfig,
    linear_quant: NemoChonkLinearQuant,
    max_seq: usize,
    pos: usize,
    tok_embeddings: Buffer,
    final_norm: Buffer,
    wide_readout: Buffer,
    output_weight: DevLinear,
    blocks: Vec<DevBlock>,
    gdp_states: Vec<DevGdpState>,
    dsa_caches: Vec<DevDsaCache>,
    scratch: Scratch,
    mtp: Option<MtpDev>,
    mtp_pos: usize,
    mtp_slot0_synced: Option<(usize, u32)>,
    pending_verify: Option<PendingVerifyDev>,
    graph_decode: Option<HipGraphExec>,
    graph_decode_sparse: Option<HipGraphExec>,
    graph_verify: Vec<Option<HipGraphExec>>,
    graph_verify_sparse: Vec<Option<HipGraphExec>>,
    graph_draft: Option<(usize, HipGraphExec)>,
    graph_draft_sparse: Option<(usize, HipGraphExec)>,
    graph_draft_step: [Option<HipGraphExec>; 3],
    graph_draft_step_sparse: [Option<HipGraphExec>; 3],
}

impl Drop for HipNemoChonkOps<'_, '_> {
    fn drop(&mut self) {
        if let Some(g) = self.graph_decode.take() {
            let _ = self.dev.destroy_graph(g);
        }
        if let Some(g) = self.graph_decode_sparse.take() {
            let _ = self.dev.destroy_graph(g);
        }
        for slot in &mut self.graph_verify {
            if let Some(g) = slot.take() {
                let _ = self.dev.destroy_graph(g);
            }
        }
        for slot in &mut self.graph_verify_sparse {
            if let Some(g) = slot.take() {
                let _ = self.dev.destroy_graph(g);
            }
        }
        if let Some((_, g)) = self.graph_draft.take() {
            let _ = self.dev.destroy_graph(g);
        }
        if let Some((_, g)) = self.graph_draft_sparse.take() {
            let _ = self.dev.destroy_graph(g);
        }
        for slot in &mut self.graph_draft_step {
            if let Some(g) = slot.take() {
                let _ = self.dev.destroy_graph(g);
            }
        }
        for slot in &mut self.graph_draft_step_sparse {
            if let Some(g) = slot.take() {
                let _ = self.dev.destroy_graph(g);
            }
        }
    }
}

/// NemoChonk decoder running on an AMD HIP device.
pub type HipNemoChonk<'d, 'm> = NemoChonk<HipNemoChonkOps<'d, 'm>>;

fn ptr_arg(val: &mut u64) -> *mut c_void {
    val as *mut u64 as *mut c_void
}

fn u32_arg(val: &mut u32) -> *mut c_void {
    val as *mut u32 as *mut c_void
}

fn f32_arg(val: &mut f32) -> *mut c_void {
    val as *mut f32 as *mut c_void
}

impl<'d, 'm> HipNemoChonkOps<'d, 'm> {
    /// Validates `weights`, uploads all text-backbone weights to `dev` in exact BF16 (periodically
    /// dropping host mmap page cache so unified-memory systems never double-count weights), and
    /// allocates device state for sequences up to `max_seq`.
    pub fn load(
        dev: &'d HipDevice,
        module: &'m Module<'d>,
        cfg: NemoChonkConfig,
        weights: &Weights,
        max_seq: usize,
    ) -> Result<Self, ModelError> {
        Self::load_with_quant(dev, module, cfg, weights, max_seq, NemoChonkLinearQuant::Bf16)
    }

    /// Validates `weights`, uploads all text-backbone weights to `dev` with optional on-load
    /// block-32 `Q8_0` quantization of eligible BF16 target linear projections, and allocates
    /// device state for sequences up to `max_seq`.
    pub fn load_with_quant(
        dev: &'d HipDevice,
        module: &'m Module<'d>,
        cfg: NemoChonkConfig,
        weights: &Weights,
        max_seq: usize,
        linear_quant: NemoChonkLinearQuant,
    ) -> Result<Self, ModelError> {
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Capacity(format!(
                "max_seq {max_seq} must be in 1..={}",
                cfg.max_position_embeddings
            )));
        }
        if cfg.gdp.qk_head_dim > 256 || cfg.gdp.v_head_dim > 256 || cfg.head_dim > 256 {
            return Err(ModelError::Unsupported(
                "HIP NemoChonk kernels require gdp.qk_head_dim, gdp.v_head_dim, and head_dim <= 256".into(),
            ));
        }
        if cfg.wide_residual.num_residuals > 16 {
            return Err(ModelError::Unsupported(
                "HIP NemoChonk kernels require wide_residual.num_residuals <= 16".into(),
            ));
        }
        validate_weights(weights, &cfg)?;
        let k = Kernels::load(module)?;
        let quant_q8 = match linear_quant {
            NemoChonkLinearQuant::Bf16 => None,
            NemoChonkLinearQuant::Q8 => Some(&k.quantize_bf16_to_q8),
        };

        let tok_embeddings = upload_bytes(dev, weights.bytes("tok_embeddings.weight")?)?;
        let final_norm = upload_f32_tensor(dev, weights, "norm.weight")?;
        let wide_readout = upload_f32_tensor(dev, weights, "wide_residual_readout.read_logit")?;
        let output_weight_buf = upload_bytes(dev, weights.bytes("output.weight")?)?;
        weights.advise_dontneed_all();

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        let mut gdp_states = Vec::new();
        let mut dsa_caches = Vec::new();

        for (i, b) in cfg.blocks.iter().enumerate() {
            let p = format!("layers.{}", b.layer_idx);
            let blk = match b.kind {
                NemoChonkBlockKind::GdpOnly => {
                    let gdp_slot = gdp_states.len();
                    gdp_states.push(DevGdpState::new(dev, &cfg)?);
                    DevBlock::GdpOnly { gdp: GdpDevWeights::upload(dev, quant_q8, weights, &p)?, gdp_slot }
                }
                NemoChonkBlockKind::DsaOnly => {
                    let dsa_slot = dsa_caches.len();
                    dsa_caches.push(DevDsaCache::new(dev, max_seq, cfg.attn_kv_dim(), cfg.n_kv_heads, &cfg.dsa)?);
                    DevBlock::DsaOnly {
                        dsa: DsaDevWeights::upload(dev, quant_q8, &k.rotate_rows_in_place, weights, &p)?,
                        dsa_slot,
                    }
                }
                NemoChonkBlockKind::DenseFfn => DevBlock::DenseFfn {
                    ffn: DenseFfnDevWeights::upload(dev, quant_q8, &k.rotate_rows_in_place, weights, &p)?,
                },
                NemoChonkBlockKind::GdpMoe => {
                    let gdp_slot = gdp_states.len();
                    gdp_states.push(DevGdpState::new(dev, &cfg)?);
                    DevBlock::GdpMoe {
                        gdp: GdpDevWeights::upload(dev, quant_q8, weights, &p)?,
                        gdp_slot,
                        moe: MoeDevWeights::upload(dev, quant_q8, &k.rotate_rows_in_place, weights, &p, &cfg)?,
                    }
                }
                NemoChonkBlockKind::DsaMoe => {
                    let dsa_slot = dsa_caches.len();
                    dsa_caches.push(DevDsaCache::new(dev, max_seq, cfg.attn_kv_dim(), cfg.n_kv_heads, &cfg.dsa)?);
                    DevBlock::DsaMoe {
                        dsa: DsaDevWeights::upload(dev, quant_q8, &k.rotate_rows_in_place, weights, &p)?,
                        dsa_slot,
                        moe: MoeDevWeights::upload(dev, quant_q8, &k.rotate_rows_in_place, weights, &p, &cfg)?,
                    }
                }
            };
            blocks.push(blk);
            // Release host page cache periodically so unified-memory pods stay well within limits.
            if (i + 1) % 2 == 0 {
                weights.advise_dontneed_all();
            }
        }
        weights.advise_dontneed_all();

        let mtp = MtpDev::upload(
            dev,
            quant_q8,
            &k.quantize_bf16_to_q4,
            &k.rotate_rows_in_place,
            &output_weight_buf,
            weights,
            &cfg,
            max_seq,
            gdp_states.len(),
        )?;
        let max_verify_slots = cfg.mtp.map_or(1, |m| m.depth.max(MAX_SPEC_GUESSES) + 1).min(MAX_GPU_BATCH) + 1;
        let output_weight = if let Some(k_q8) = quant_q8 {
            if cfg.dim.is_multiple_of(32) {
                let res =
                    DevLinear::quantize_from_bf16_q8_gpu(dev, k_q8, &output_weight_buf, cfg.vocab_size, cfg.dim, false);
                let sync_res = dev.synchronize().map_err(core_err);
                let _ = dev.free(output_weight_buf);
                sync_res?;
                res?
            } else {
                DevLinear::Bf16 { buf: output_weight_buf, k_rotated: false }
            }
        } else {
            DevLinear::Bf16 { buf: output_weight_buf, k_rotated: false }
        };
        let scratch = Scratch::new(dev, &cfg, max_seq)?;
        dev.synchronize().map_err(core_err)?;

        Ok(Self {
            dev,
            k,
            cfg,
            linear_quant,
            max_seq,
            pos: 0,
            tok_embeddings,
            final_norm,
            wide_readout,
            output_weight,
            blocks,
            gdp_states,
            dsa_caches,
            scratch,
            mtp,
            mtp_pos: 0,
            mtp_slot0_synced: None,
            pending_verify: None,
            graph_decode: None,
            graph_decode_sparse: None,
            graph_verify: (0..max_verify_slots).map(|_| None).collect(),
            graph_verify_sparse: (0..max_verify_slots).map(|_| None).collect(),
            graph_draft: None,
            graph_draft_sparse: None,
            graph_draft_step: [None, None, None],
            graph_draft_step_sparse: [None, None, None],
        })
    }

    fn launch_wide_read_norm(&self, read_logit: &Buffer, norm_w: &Buffer, out: &Buffer) -> Result<(), ModelError> {
        let mut streams = self.scratch.streams.handle;
        let mut rl = read_logit.handle;
        let mut nw = norm_w.handle;
        let mut out_p = out.handle;
        let mut ns = self.cfg.wide_residual.num_residuals as u32;
        let mut dim = self.cfg.dim as u32;
        let mut eps = self.cfg.norm_eps;
        let mut args = [
            ptr_arg(&mut streams),
            ptr_arg(&mut rl),
            ptr_arg(&mut nw),
            ptr_arg(&mut out_p),
            u32_arg(&mut ns),
            u32_arg(&mut dim),
            f32_arg(&mut eps),
        ];
        // SAFETY: `nemochonk_wide_read_rmsnorm` reads `streams[ns, dim]`, `read_logit[ns]`,
        // `norm_w[dim]` and writes `out[dim]`; all buffers were allocated to these exact sizes.
        unsafe { self.k.wide_read_rmsnorm.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_wide_write(&self, update: &Buffer, extra: Option<&Buffer>, conn: &WideConnDev) -> Result<(), ModelError> {
        let mut streams = self.scratch.streams.handle;
        let mut upd = update.handle;
        let mut ext = extra.map_or(0u64, |b| b.handle);
        let mut wl = conn.write_logit.handle;
        let mut rl = conn.retention_logit.handle;
        let mut max_f = self.cfg.wide_residual.retention_max_forget;
        let mut ns = self.cfg.wide_residual.num_residuals as u32;
        let mut dim = self.cfg.dim as u32;
        let mut args = [
            ptr_arg(&mut streams),
            ptr_arg(&mut upd),
            ptr_arg(&mut ext),
            ptr_arg(&mut wl),
            ptr_arg(&mut rl),
            f32_arg(&mut max_f),
            u32_arg(&mut ns),
            u32_arg(&mut dim),
        ];
        let blocks = dim.div_ceil(256);
        // SAFETY: `streams[ns, dim]`, `update[dim]`, optional `extra[dim]`, and `conn` logits[ns]
        // all cover the launched thread indices `0..dim`.
        unsafe { self.k.wide_write.launch((blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_matvec_bf16(
        &self,
        weight: &DevLinear,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        relu2: bool,
    ) -> Result<(), ModelError> {
        self.launch_matmul_bf16_ptr(weight, x.handle, out.handle, rows, cols, 1, relu2)
    }

    fn launch_layernorm(
        &self,
        x: &Buffer,
        w: &Buffer,
        b: &Buffer,
        out: &Buffer,
        dim: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        let mut x_p = x.handle;
        let mut w_p = w.handle;
        let mut b_p = b.handle;
        let mut o_p = out.handle;
        let mut d = dim as u32;
        let mut e = eps;
        let mut args = [
            ptr_arg(&mut x_p),
            ptr_arg(&mut w_p),
            ptr_arg(&mut b_p),
            ptr_arg(&mut o_p),
            u32_arg(&mut d),
            f32_arg(&mut e),
        ];
        // SAFETY: all 4 buffers have `dim` f32 elements.
        unsafe { self.k.layernorm.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_fp8_roundtrip_128(
        &self,
        src: u64,
        dst: u64,
        total_elems: usize,
        amax_floor: f32,
    ) -> Result<(), ModelError> {
        let mut s_p = src;
        let mut d_p = dst;
        let mut ng = (total_elems / FP8_CACHE_GROUP) as u32;
        let mut fl = amax_floor;
        let mut args = [ptr_arg(&mut s_p), ptr_arg(&mut d_p), u32_arg(&mut ng), f32_arg(&mut fl)];
        // SAFETY: `src` and `dst` each cover `ng * 128` f32 elements inside live allocations.
        unsafe { self.k.fp8_roundtrip_128.launch((ng, 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_deinterleave_6(&self, batch: usize, dsts: [(u64, usize); 6]) -> Result<(), ModelError> {
        let total: usize = dsts.iter().map(|&(_, d)| d).sum();
        let mut src = self.scratch.fused_out.handle;
        let mut p0 = dsts[0].0;
        let mut d0 = dsts[0].1 as u32;
        let mut p1 = dsts[1].0;
        let mut d1 = dsts[1].1 as u32;
        let mut p2 = dsts[2].0;
        let mut d2 = dsts[2].1 as u32;
        let mut p3 = dsts[3].0;
        let mut d3 = dsts[3].1 as u32;
        let mut p4 = dsts[4].0;
        let mut d4 = dsts[4].1 as u32;
        let mut p5 = dsts[5].0;
        let mut d5 = dsts[5].1 as u32;
        let mut nb = batch as u32;
        let mut tot = total as u32;
        let mut args = [
            ptr_arg(&mut src),
            ptr_arg(&mut p0),
            u32_arg(&mut d0),
            ptr_arg(&mut p1),
            u32_arg(&mut d1),
            ptr_arg(&mut p2),
            u32_arg(&mut d2),
            ptr_arg(&mut p3),
            u32_arg(&mut d3),
            ptr_arg(&mut p4),
            u32_arg(&mut d4),
            ptr_arg(&mut p5),
            u32_arg(&mut d5),
            u32_arg(&mut nb),
            u32_arg(&mut tot),
        ];
        let units = if (d0 | d1 | d2 | d3 | d4 | d5) & 3 == 0 { tot >> 2 } else { tot };
        // SAFETY: `fused_out` holds `batch * total` f32s and each non-zero `dst` holds `batch * d_i` f32s.
        unsafe { self.k.deinterleave_6.launch((units.div_ceil(256), nb, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_argmax_fast(&self, logits_ptr: u64, out_ptr: u64, batch: usize) -> Result<(), ModelError> {
        let mut lg = logits_ptr;
        let mut pv = self.scratch.argmax_part_v.handle;
        let mut pi = self.scratch.argmax_part_i.handle;
        let mut nb = batch as u32;
        let mut vs = self.cfg.vocab_size as u32;
        let mut args1 = [ptr_arg(&mut lg), ptr_arg(&mut pv), ptr_arg(&mut pi), u32_arg(&mut nb), u32_arg(&mut vs)];
        // SAFETY: `logits_ptr[batch, vocab_size]` and `argmax_part_{v,i}[batch, ARGMAX_PARTS]` are valid.
        unsafe { self.k.argmax_part.launch((ARGMAX_PARTS, nb, 1), (256, 1, 1), &mut args1) }.map_err(hip_err)?;

        let mut out = out_ptr;
        let mut np = ARGMAX_PARTS;
        let mut args2 = [ptr_arg(&mut pv), ptr_arg(&mut pi), ptr_arg(&mut out), u32_arg(&mut nb), u32_arg(&mut np)];
        // SAFETY: `argmax_part_{v,i}[batch, 64]` and `out_ptr[batch]` are valid.
        unsafe { self.k.argmax_reduce.launch((nb, 1, 1), (ARGMAX_PARTS, 1, 1), &mut args2) }.map_err(hip_err)
    }

    fn launch_argmax_top2(
        &self,
        logits_ptr: u64,
        out_tok_ptr: u64,
        out_margin_ptr: u64,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut lg = logits_ptr;
        let mut pv1 = self.scratch.argmax_part_v.handle;
        let mut pi1 = self.scratch.argmax_part_i.handle;
        let mut pv2 = self.scratch.argmax_part_v2.handle;
        let mut nb = batch as u32;
        let mut vs = self.cfg.vocab_size as u32;
        let mut args1 = [
            ptr_arg(&mut lg),
            ptr_arg(&mut pv1),
            ptr_arg(&mut pi1),
            ptr_arg(&mut pv2),
            u32_arg(&mut nb),
            u32_arg(&mut vs),
        ];
        // SAFETY: `logits_ptr[batch, vocab_size]` and `argmax_part_{v,i,v2}[batch, ARGMAX_PARTS]` are valid.
        unsafe { self.k.argmax_part_top2.launch((ARGMAX_PARTS, nb, 1), (256, 1, 1), &mut args1) }.map_err(hip_err)?;

        let mut ot = out_tok_ptr;
        let mut om = out_margin_ptr;
        let mut np = ARGMAX_PARTS;
        let mut args2 = [
            ptr_arg(&mut pv1),
            ptr_arg(&mut pi1),
            ptr_arg(&mut pv2),
            ptr_arg(&mut ot),
            ptr_arg(&mut om),
            u32_arg(&mut nb),
            u32_arg(&mut np),
        ];
        // SAFETY: `argmax_part_{v,i,v2}[batch, 64]`, `out_tok_ptr[batch]`, and `out_margin_ptr[batch]` are valid.
        unsafe { self.k.argmax_reduce_top2.launch((nb, 1, 1), (ARGMAX_PARTS, 1, 1), &mut args2) }.map_err(hip_err)
    }

    fn run_gdp(&self, gdp: &GdpDevWeights, gdp_slot: usize) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let g = &self.cfg.gdp;
        let st = &self.gdp_states[gdp_slot];
        let total_rows = g.q_dim() + g.k_dim() + g.v_dim() + g.o_dim() + g.n_v_heads + g.beta_dim();

        self.launch_wide_read_norm(&gdp.conn.read_logit, &gdp.norm, &self.scratch.attn_in)?;
        self.launch_matvec_bf16(&gdp.w_qkvgdb, &self.scratch.attn_in, &self.scratch.fused_out, total_rows, d, false)?;

        // For `batch == 1`, all 6 fused outputs sit contiguously in `scratch.fused_out` (zero split copy!).
        let base = self.scratch.fused_out.handle;
        let q_raw_ptr = base;
        let k_raw_ptr = q_raw_ptr + (g.q_dim() * 4) as u64;
        let v_raw_ptr = k_raw_ptr + (g.k_dim() * 4) as u64;
        let gate_ptr = v_raw_ptr + (g.v_dim() * 4) as u64;
        let decay_ptr = gate_ptr + (g.o_dim() * 4) as u64;
        let beta_ptr = decay_ptr + (g.n_v_heads * 4) as u64;

        for (hist, x_ptr, ch, w_conv, out_buf) in [
            (&st.q_conv, q_raw_ptr, g.q_dim(), &gdp.q_conv, &self.scratch.gdp_q),
            (&st.k_conv, k_raw_ptr, g.k_dim(), &gdp.k_conv, &self.scratch.gdp_k),
            (&st.v_conv, v_raw_ptr, g.v_dim(), &gdp.v_conv, &self.scratch.gdp_v),
        ] {
            let mut h_p = hist.handle;
            let mut x_p = x_ptr;
            let mut w_p = w_conv.handle;
            let mut o_p = out_buf.handle;
            let mut c = ch as u32;
            let mut ksz = g.conv_kernel_size as u32;
            let mut args = [
                ptr_arg(&mut h_p),
                ptr_arg(&mut x_p),
                ptr_arg(&mut w_p),
                ptr_arg(&mut o_p),
                u32_arg(&mut c),
                u32_arg(&mut ksz),
            ];
            // SAFETY: `x_ptr` points to `ch` f32s inside `scratch.fused_out`.
            unsafe { self.k.gdp_conv1d_silu.launch((c.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(hip_err)?;
        }

        let mut rec = st.recurrent.handle;
        let mut q = self.scratch.gdp_q.handle;
        let mut k = self.scratch.gdp_k.handle;
        let mut v = self.scratch.gdp_v.handle;
        let mut gate = gate_ptr;
        let mut decay = decay_ptr;
        let mut beta = beta_ptr;
        let mut a_log = gdp.a_log.handle;
        let mut dt_bias = gdp.dt_bias.handle;
        let mut o_norm = gdp.o_norm.handle;
        let mut normed = self.scratch.gdp_normed.handle;
        let mut snap_base = 0u64;
        let mut max_snaps = 0u32;
        let mut hqk = g.n_qk_heads as u32;
        let mut hv = g.n_v_heads as u32;
        let mut qkd = g.qk_head_dim as u32;
        let mut vd = g.v_head_dim as u32;
        let mut nh = g.num_householder as u32;
        let mut nb = 1u32;
        let mut eps = self.cfg.norm_eps;
        let mut gdb_stride = 0u32;
        let mut args = [
            ptr_arg(&mut rec),
            ptr_arg(&mut q),
            ptr_arg(&mut k),
            ptr_arg(&mut v),
            ptr_arg(&mut gate),
            ptr_arg(&mut decay),
            ptr_arg(&mut beta),
            ptr_arg(&mut a_log),
            ptr_arg(&mut dt_bias),
            ptr_arg(&mut o_norm),
            ptr_arg(&mut normed),
            ptr_arg(&mut snap_base),
            u32_arg(&mut max_snaps),
            u32_arg(&mut hqk),
            u32_arg(&mut hv),
            u32_arg(&mut qkd),
            u32_arg(&mut vd),
            u32_arg(&mut nh),
            u32_arg(&mut nb),
            f32_arg(&mut eps),
            u32_arg(&mut gdb_stride),
        ];
        // SAFETY: register-resident batched GDP kernel with `batch = 1`; all buffers match `cfg.gdp`.
        unsafe { self.k.gdp_recurrent_norm_batch.launch((hv, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;

        self.launch_matvec_bf16(&gdp.wo, &self.scratch.gdp_normed, &self.scratch.update, d, g.o_dim(), false)?;
        self.launch_wide_write(&self.scratch.update, None, &gdp.conn)
    }

    fn run_dsa(&self, dsa: &DsaDevWeights, dsa_slot: usize, pos: usize) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let q_dim = self.cfg.attn_q_dim();
        let kv_dim = self.cfg.attn_kv_dim();
        let dcfg = &self.cfg.dsa;
        let cache = &self.dsa_caches[dsa_slot];
        let total_rows = q_dim + 2 * kv_dim + dcfg.head_dim;

        self.launch_wide_read_norm(&dsa.conn.read_logit, &dsa.norm, &self.scratch.attn_in)?;
        self.launch_matvec_bf16(&dsa.w_qkvk, &self.scratch.attn_in, &self.scratch.fused_out, total_rows, d, false)?;

        let q_ptr = self.scratch.fused_out.handle;
        let k_ptr = q_ptr + (q_dim * 4) as u64;
        let v_ptr = k_ptr + (kv_dim * 4) as u64;
        let idx_k_raw_ptr = v_ptr + (kv_dim * 4) as u64;

        // Write K and V into cache at `pos` (packed FP8 or FP32).
        self.launch_dsa_buf_write(k_ptr, &cache.k, 0, pos as u32, 1, kv_dim, dcfg.fp8_kv_cache, 0.0)?;
        self.launch_dsa_buf_write(v_ptr, &cache.v, 0, pos as u32, 1, kv_dim, dcfg.fp8_kv_cache, 0.0)?;

        // Indexer K LayerNorm + cache write (always needed for future positions).
        self.launch_layernorm_batch(
            idx_k_raw_ptr,
            &dsa.k_norm_w,
            &dsa.k_norm_b,
            self.scratch.dsa_idx_k.handle,
            1,
            dcfg.head_dim,
            dcfg.norm_eps,
        )?;
        self.launch_dsa_buf_write(
            self.scratch.dsa_idx_k.handle,
            &cache.idx_k,
            0,
            pos as u32,
            1,
            dcfg.head_dim,
            dcfg.fp8_indexer,
            INDEXER_AMAX_FLOOR,
        )?;

        let seq_len = pos + 1;
        let n_sel = seq_len.min(dcfg.topk);
        if seq_len > dcfg.topk {
            self.launch_layernorm(
                &self.scratch.attn_in,
                &dsa.q_input_norm_w,
                &dsa.q_input_norm_b,
                &self.scratch.dsa_q_in_ln,
                d,
                dcfg.norm_eps,
            )?;
            self.launch_matvec_bf16(
                &dsa.idx_wq_b,
                &self.scratch.dsa_q_in_ln,
                &self.scratch.dsa_idx_q,
                dcfg.q_dim(),
                d,
                false,
            )?;
            if dcfg.fp8_indexer && dcfg.head_dim.is_multiple_of(FP8_CACHE_GROUP) {
                self.launch_fp8_roundtrip_128(
                    self.scratch.dsa_idx_q.handle,
                    self.scratch.dsa_idx_q.handle,
                    dcfg.q_dim(),
                    INDEXER_AMAX_FLOOR,
                )?;
            }
            self.launch_matvec_bf16(
                &dsa.idx_weights_proj,
                &self.scratch.attn_in,
                &self.scratch.dsa_idx_w,
                dcfg.n_heads,
                d,
                false,
            )?;

            let w_scale = (dcfg.head_dim as f32).powf(-0.5) * (dcfg.n_heads as f32).powf(-0.5);
            if dcfg.n_heads == 4 && dcfg.head_dim == 128 {
                self.launch_dsa_indexer_wmma(
                    self.scratch.dsa_idx_q.handle,
                    self.scratch.dsa_idx_w.handle,
                    &cache.idx_k,
                    0,
                    pos as u32,
                    1,
                    seq_len,
                    dcfg.topk,
                    w_scale,
                )?;
            } else if let DevDsaBuf::Fp32(ref ik_buf) = cache.idx_k {
                let mut iq = self.scratch.dsa_idx_q.handle;
                let mut iw = self.scratch.dsa_idx_w.handle;
                let mut ikc = ik_buf.handle;
                let mut sc = self.scratch.dsa_scores.handle;
                let mut sl = seq_len as u32;
                let mut nh = dcfg.n_heads as u32;
                let mut hd = dcfg.head_dim as u32;
                let mut ws = w_scale;
                let mut args = [
                    ptr_arg(&mut iq),
                    ptr_arg(&mut iw),
                    ptr_arg(&mut ikc),
                    ptr_arg(&mut sc),
                    u32_arg(&mut sl),
                    u32_arg(&mut nh),
                    u32_arg(&mut hd),
                    f32_arg(&mut ws),
                ];
                let grid_x = sl.div_ceil(4);
                // SAFETY: `idx_k_cache` has `max_seq >= seq_len` rows of `head_dim`, and `scores` has `max_seq` f32s.
                unsafe { self.k.dsa_indexer_scores.launch((grid_x, 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)?;
            }
        }

        // Select `0..seq_len` or top-`topk` indices into `dsa_selected`.
        {
            let mut sc = self.scratch.dsa_scores.handle;
            let mut sel = self.scratch.dsa_selected.handle;
            let mut sl = seq_len as u32;
            let mut tk = dcfg.topk as u32;
            let mut args = [ptr_arg(&mut sc), ptr_arg(&mut sel), u32_arg(&mut sl), u32_arg(&mut tk)];
            // SAFETY: `dsa_selected` holds at least `min(seq_len, topk)` u32s.
            unsafe { self.k.dsa_select_topk.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        // Sparse MQA attention over `dsa_selected[0..n_sel]`.
        if matches!(cache.k, DevDsaBuf::Fp8 { .. }) {
            let sel_ptr = if seq_len > dcfg.topk { self.scratch.dsa_selected.handle } else { 0 };
            self.launch_dsa_mqa_dpos(q_ptr, cache, sel_ptr, 0, pos as u32, 1, dcfg.topk)?;
        } else if let (DevDsaBuf::Fp32(ref kc_buf), DevDsaBuf::Fp32(ref vc_buf)) = (&cache.k, &cache.v) {
            let mut q = q_ptr;
            let mut kc = kc_buf.handle;
            let mut vc = vc_buf.handle;
            let mut sel = self.scratch.dsa_selected.handle;
            let mut out = self.scratch.dsa_ctx.handle;
            let mut ns = n_sel as u32;
            let mut nh = self.cfg.n_heads as u32;
            let mut nkv = self.cfg.n_kv_heads as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut args = [
                ptr_arg(&mut q),
                ptr_arg(&mut kc),
                ptr_arg(&mut vc),
                ptr_arg(&mut sel),
                ptr_arg(&mut out),
                u32_arg(&mut ns),
                u32_arg(&mut nh),
                u32_arg(&mut nkv),
                u32_arg(&mut hd),
            ];
            // SAFETY: all selected indices lie in `0..seq_len <= max_seq` and `head_dim <= 256`.
            unsafe { self.k.sparse_mqa.launch((nh, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        self.launch_matvec_bf16(&dsa.wo, &self.scratch.dsa_ctx, &self.scratch.update, d, q_dim, false)?;
        self.launch_wide_write(&self.scratch.update, None, &dsa.conn)
    }

    fn run_dense_ffn(&self, ffn: &DenseFfnDevWeights) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let h = self.cfg.hidden_dim;
        self.launch_wide_read_norm(&ffn.conn.read_logit, &ffn.norm, &self.scratch.ffn_in)?;
        self.launch_matvec_bf16(&ffn.w1, &self.scratch.ffn_in, &self.scratch.dense_mid, h, d, true)?;
        self.launch_matvec_bf16(&ffn.w2, &self.scratch.dense_mid, &self.scratch.update, d, h, false)?;
        self.launch_wide_write(&self.scratch.update, None, &ffn.conn)
    }

    fn run_moe(&self, moe: &MoeDevWeights) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let m = &self.cfg.moe;
        let top_k = m.num_experts_per_tok as u32;

        // Shared expert runs on post-attention ffn_in.
        self.launch_wide_read_norm(&moe.ffn_conn.read_logit, &moe.ffn_norm, &self.scratch.ffn_in)?;
        self.launch_matvec_bf16(
            &moe.shared_w1,
            &self.scratch.ffn_in,
            &self.scratch.shared_mid,
            m.expert_hidden_dim,
            d,
            true,
        )?;
        self.launch_matvec_bf16(
            &moe.shared_w2,
            &self.scratch.shared_mid,
            &self.scratch.update,
            d,
            m.expert_hidden_dim,
            false,
        )?;

        // Router & routed experts run on pre-attention shortcut_in (already computed before mixer).
        let gd_rows = m.num_experts + m.expert_latent_dim;
        self.launch_matvec_bf16(
            &moe.w_gate_down,
            &self.scratch.shortcut_in,
            &self.scratch.fused_out,
            gd_rows,
            d,
            false,
        )?;
        let router_ptr = self.scratch.fused_out.handle;
        let latent_ptr = router_ptr + (m.num_experts * 4) as u64;
        {
            let mut rl = router_ptr;
            let mut rb = moe.router_biases.handle;
            let mut ids = self.scratch.topk_ids.handle;
            let mut ws = self.scratch.topk_weights.handle;
            let mut ne = m.num_experts as u32;
            let mut tk = top_k;
            let mut rs = m.routed_scale;
            let mut args = [
                ptr_arg(&mut rl),
                ptr_arg(&mut rb),
                ptr_arg(&mut ids),
                ptr_arg(&mut ws),
                u32_arg(&mut ne),
                u32_arg(&mut tk),
                f32_arg(&mut rs),
            ];
            // SAFETY: router logits/biases have `num_experts` f32s; topk_ids/weights have `top_k` entries.
            unsafe { self.k.sigmoid_route.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        // Launch all `top_k` experts for w1 + clamped_relu2, then w2 in two batched grid launches.
        match &moe.experts {
            DevExperts::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales, w2_k_rotated } => {
                // w1: [expert_hidden_dim, expert_latent_dim]
                {
                    let mut c = w1_codes.handle;
                    let mut s = w1_scales.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = latent_ptr;
                    let mut out = self.scratch.exp_mid.handle;
                    let mut rows = m.expert_hidden_dim as u32;
                    let mut cols = m.expert_latent_dim as u32;
                    let mut per_slot = 0u32;
                    let mut relu2 = 1u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut c),
                        ptr_arg(&mut s),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked expert tables hold `num_experts` matrices; `topk_ids` are in `0..num_experts`.
                    unsafe { self.k.moe_mxfp4_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
                // w2: [expert_latent_dim, expert_hidden_dim]
                {
                    let mut c = w2_codes.handle;
                    let mut s = w2_scales.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.exp_mid.handle;
                    let mut out = self.scratch.exp_out.handle;
                    let mut rows = m.expert_latent_dim as u32;
                    let mut cols = m.expert_hidden_dim as u32;
                    let mut per_slot = 1u32 | (u32::from(*w2_k_rotated) << 2);
                    let mut relu2 = 0u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut c),
                        ptr_arg(&mut s),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `exp_mid` has `top_k * expert_hidden_dim` and `exp_out` has `top_k * expert_latent_dim` f32s.
                    unsafe { self.k.moe_mxfp4_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
            }
            DevExperts::Bf16 { w1, w2 } => {
                {
                    let mut w = w1.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = latent_ptr;
                    let mut out = self.scratch.exp_mid.handle;
                    let mut rows = m.expert_hidden_dim as u32;
                    let mut cols = m.expert_latent_dim as u32;
                    let mut per_slot = 0u32;
                    let mut relu2 = 1u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut w),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked BF16 expert table holds `num_experts` matrices.
                    unsafe { self.k.moe_bf16_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
                {
                    let mut w = w2.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.exp_mid.handle;
                    let mut out = self.scratch.exp_out.handle;
                    let mut rows = m.expert_latent_dim as u32;
                    let mut cols = m.expert_hidden_dim as u32;
                    let mut per_slot = 1u32;
                    let mut relu2 = 0u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut w),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked BF16 expert table holds `num_experts` matrices.
                    unsafe { self.k.moe_bf16_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
            }
        }

        // Weighted sum across `top_k` slots + latent RMSNorm.
        {
            let mut so = self.scratch.exp_out.handle;
            let mut ws = self.scratch.topk_weights.handle;
            let mut nw = moe.latent_norm.handle;
            let mut out = self.scratch.routed_latent.handle;
            let mut tk = top_k;
            let mut ld = m.expert_latent_dim as u32;
            let mut eps = self.cfg.norm_eps;
            let mut args = [
                ptr_arg(&mut so),
                ptr_arg(&mut ws),
                ptr_arg(&mut nw),
                ptr_arg(&mut out),
                u32_arg(&mut tk),
                u32_arg(&mut ld),
                f32_arg(&mut eps),
            ];
            // SAFETY: `exp_out[top_k, latent_dim]`, `topk_weights[top_k]`, `latent_norm[latent_dim]`, `routed_latent[latent_dim]`.
            unsafe { self.k.moe_reduce_rmsnorm.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        self.launch_matvec_bf16(
            &moe.up_proj,
            &self.scratch.routed_latent,
            &self.scratch.extra_update,
            d,
            m.expert_latent_dim,
            false,
        )?;
        self.launch_wide_write(&self.scratch.update, Some(&self.scratch.extra_update), &moe.ffn_conn)
    }

    fn enqueue_step(&mut self, token: u32, want_logits: bool) -> Result<(), ModelError> {
        if (token as usize) >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("token id {token} out of range 0..{}", self.cfg.vocab_size)));
        }
        if self.pos >= self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds the cache of {}",
                self.pos + 1,
                self.max_seq
            )));
        }
        let pos = self.pos;
        let d = self.cfg.dim as u32;
        let ns = self.cfg.wide_residual.num_residuals as u32;

        // Embed + broadcast across streams.
        {
            let mut tbl = self.tok_embeddings.handle;
            let mut st = self.scratch.streams.handle;
            let mut tid = token;
            let mut n_s = ns;
            let mut dim = d;
            let mut args =
                [ptr_arg(&mut tbl), ptr_arg(&mut st), u32_arg(&mut tid), u32_arg(&mut n_s), u32_arg(&mut dim)];
            // SAFETY: `token < vocab_size` was checked above; `streams` has `num_residuals * dim` f32s.
            unsafe { self.k.embed_broadcast.launch((d.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(hip_err)?;
        }

        for blk in &self.blocks {
            match blk {
                DevBlock::GdpOnly { gdp, gdp_slot } => {
                    self.run_gdp(gdp, *gdp_slot)?;
                }
                DevBlock::DsaOnly { dsa, dsa_slot } => {
                    self.run_dsa(dsa, *dsa_slot, pos)?;
                }
                DevBlock::DenseFfn { ffn } => {
                    self.run_dense_ffn(ffn)?;
                }
                DevBlock::GdpMoe { gdp, gdp_slot, moe } => {
                    self.launch_wide_read_norm(
                        &moe.shortcut_read_logit,
                        &moe.shortcut_norm,
                        &self.scratch.shortcut_in,
                    )?;
                    self.run_gdp(gdp, *gdp_slot)?;
                    self.run_moe(moe)?;
                }
                DevBlock::DsaMoe { dsa, dsa_slot, moe } => {
                    self.launch_wide_read_norm(
                        &moe.shortcut_read_logit,
                        &moe.shortcut_norm,
                        &self.scratch.shortcut_in,
                    )?;
                    self.run_dsa(dsa, *dsa_slot, pos)?;
                    self.run_moe(moe)?;
                }
            }
        }

        self.pos += 1;
        let need_final_h = want_logits || self.mtp.is_some();
        if need_final_h {
            self.launch_wide_read_norm(&self.wide_readout, &self.final_norm, &self.scratch.final_h)?;
            if let Some(mtp) = &self.mtp {
                self.dev
                    .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, 0, self.cfg.dim * 4)
                    .map_err(core_err)?;
            }
        }
        if want_logits {
            self.launch_matvec_bf16(
                &self.output_weight,
                &self.scratch.final_h,
                &self.scratch.logits,
                self.cfg.vocab_size,
                self.cfg.dim,
                false,
            )?;
        }
        Ok(())
    }

    fn upload_u32s(&self, buf: &Buffer, vals: &[u32]) -> Result<(), ModelError> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.dev.upload(buf, &bytes).map_err(core_err)
    }

    fn upload_f32s(&self, buf: &Buffer, vals: &[f32]) -> Result<(), ModelError> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.dev.upload(buf, &bytes).map_err(core_err)
    }

    fn uses_wmma_bf16(&self, weight: &DevLinear, cols: usize, batch: usize) -> bool {
        match weight {
            DevLinear::Q8 { .. } => batch >= 5 && cols.is_multiple_of(64),
            DevLinear::Bf16 { .. } => {
                (batch >= 17 && cols.is_multiple_of(64))
                    || ((9..=16).contains(&batch) && cols >= 128 && cols.is_multiple_of(64))
            }
            DevLinear::Q4 { .. } => false,
        }
    }

    fn uses_wmma_bf16_128(&self, weight: &DevLinear, rows: usize, cols: usize, batch: usize) -> bool {
        matches!(weight, DevLinear::Bf16 { .. } | DevLinear::Q8 { .. })
            && batch >= 1536
            && rows >= 1024
            && cols.is_multiple_of(64)
    }

    fn launch_wide_write_read_batch(
        &self,
        write: Option<WideWriteSpec<'_>>,
        read1: Option<WideReadSpec<'_>>,
        read2: Option<WideReadSpec<'_>>,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut streams = self.scratch.streams.handle;
        let (mut upd, mut ext, mut wl, mut rl) = match write {
            Some(w) => (
                w.update.handle,
                w.extra.map_or(0u64, |b| b.handle),
                w.conn.write_logit.handle,
                w.conn.retention_logit.handle,
            ),
            None => (0u64, 0u64, 0u64, 0u64),
        };
        let mut max_f = self.cfg.wide_residual.retention_max_forget;
        let (mut rl1, mut nw1, mut o1f, mut o1b) = match read1 {
            Some(r) => (r.read_logit.handle, r.norm_w.handle, r.out_f32, r.out_bf16),
            None => (0u64, 0u64, 0u64, 0u64),
        };
        let (mut rl2, mut nw2, mut o2f, mut o2b) = match read2 {
            Some(r) => (r.read_logit.handle, r.norm_w.handle, r.out_f32, r.out_bf16),
            None => (0u64, 0u64, 0u64, 0u64),
        };
        let mut b = batch as u32;
        let mut ns = self.cfg.wide_residual.num_residuals as u32;
        let mut dim = self.cfg.dim as u32;
        let mut eps = self.cfg.norm_eps;
        let mut args = [
            ptr_arg(&mut streams),
            ptr_arg(&mut upd),
            ptr_arg(&mut ext),
            ptr_arg(&mut wl),
            ptr_arg(&mut rl),
            f32_arg(&mut max_f),
            ptr_arg(&mut rl1),
            ptr_arg(&mut nw1),
            ptr_arg(&mut o1f),
            ptr_arg(&mut o1b),
            ptr_arg(&mut rl2),
            ptr_arg(&mut nw2),
            ptr_arg(&mut o2f),
            ptr_arg(&mut o2b),
            u32_arg(&mut b),
            u32_arg(&mut ns),
            u32_arg(&mut dim),
            f32_arg(&mut eps),
        ];
        // SAFETY: `num_residuals <= 16` was verified in `load`; all non-null buffers cover `batch <= MAX_GPU_BATCH`.
        unsafe { self.k.wide_write_read_rmsnorm_batch.launch((b, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn block_entry_reads<'a>(
        &'a self,
        blk: &'a DevBlock,
        batch: usize,
    ) -> (WideReadSpec<'a>, Option<WideReadSpec<'a>>) {
        let d = self.cfg.dim;
        match blk {
            DevBlock::GdpOnly { gdp, .. } => {
                let wmma = self.uses_wmma_bf16(&gdp.w_qkvgdb, d, batch);
                (
                    WideReadSpec {
                        read_logit: &gdp.conn.read_logit,
                        norm_w: &gdp.norm,
                        out_f32: if wmma { 0 } else { self.scratch.attn_in.handle },
                        out_bf16: if wmma { self.scratch.x_bf16.handle } else { 0 },
                    },
                    None,
                )
            }
            DevBlock::DsaOnly { dsa, .. } => {
                let wmma = self.uses_wmma_bf16(&dsa.w_qkvk, d, batch);
                (
                    WideReadSpec {
                        read_logit: &dsa.conn.read_logit,
                        norm_w: &dsa.norm,
                        out_f32: self.scratch.attn_in.handle,
                        out_bf16: if wmma { self.scratch.x_bf16.handle } else { 0 },
                    },
                    None,
                )
            }
            DevBlock::DenseFfn { ffn } => {
                let wmma = self.uses_wmma_bf16(&ffn.w1, d, batch);
                (
                    WideReadSpec {
                        read_logit: &ffn.conn.read_logit,
                        norm_w: &ffn.norm,
                        out_f32: if wmma { 0 } else { self.scratch.ffn_in.handle },
                        out_bf16: if wmma { self.scratch.x_bf16.handle } else { 0 },
                    },
                    None,
                )
            }
            DevBlock::GdpMoe { gdp, moe, .. } => {
                let wmma_gdp = self.uses_wmma_bf16(&gdp.w_qkvgdb, d, batch);
                let wmma_sc = self.uses_wmma_bf16(&moe.w_gate_down, d, batch);
                (
                    WideReadSpec {
                        read_logit: &gdp.conn.read_logit,
                        norm_w: &gdp.norm,
                        out_f32: if wmma_gdp { 0 } else { self.scratch.attn_in.handle },
                        out_bf16: if wmma_gdp { self.scratch.x_bf16.handle } else { 0 },
                    },
                    Some(WideReadSpec {
                        read_logit: &moe.shortcut_read_logit,
                        norm_w: &moe.shortcut_norm,
                        out_f32: if wmma_sc { 0 } else { self.scratch.shortcut_in.handle },
                        out_bf16: if wmma_sc { self.scratch.shortcut_in.handle } else { 0 },
                    }),
                )
            }
            DevBlock::DsaMoe { dsa, moe, .. } => {
                let wmma_dsa = self.uses_wmma_bf16(&dsa.w_qkvk, d, batch);
                let wmma_sc = self.uses_wmma_bf16(&moe.w_gate_down, d, batch);
                (
                    WideReadSpec {
                        read_logit: &dsa.conn.read_logit,
                        norm_w: &dsa.norm,
                        out_f32: self.scratch.attn_in.handle,
                        out_bf16: if wmma_dsa { self.scratch.x_bf16.handle } else { 0 },
                    },
                    Some(WideReadSpec {
                        read_logit: &moe.shortcut_read_logit,
                        norm_w: &moe.shortcut_norm,
                        out_f32: if wmma_sc { 0 } else { self.scratch.shortcut_in.handle },
                        out_bf16: if wmma_sc { self.scratch.shortcut_in.handle } else { 0 },
                    }),
                )
            }
        }
    }

    fn launch_f32_to_bf16(&self, src_ptr: u64, dst_ptr: u64, elems: usize) -> Result<(), ModelError> {
        let mut s_p = src_ptr;
        let mut d_p = dst_ptr;
        let mut n = elems as u32;
        let units = if n.is_multiple_of(8) { n / 8 } else { n };
        let mut args = [ptr_arg(&mut s_p), ptr_arg(&mut d_p), u32_arg(&mut n)];
        // SAFETY: `src_ptr` holds `elems` f32s and `dst_ptr` holds `elems` u16s (both 16B-aligned when `elems % 8 == 0`).
        unsafe { self.k.f32_to_bf16.launch((units.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_f32_to_bf16_rot(&self, src_ptr: u64, dst_ptr: u64, batch: usize, cols: usize) -> Result<(), ModelError> {
        let mut s_p = src_ptr;
        let mut d_p = dst_ptr;
        let mut b = batch as u32;
        let mut c = cols as u32;
        let mut args = [ptr_arg(&mut s_p), ptr_arg(&mut d_p), u32_arg(&mut b), u32_arg(&mut c)];
        // SAFETY: `src_ptr` holds `batch * cols` f32s and `dst_ptr` holds `batch * cols` u16s with `cols >= 4096`.
        unsafe { self.k.f32_to_bf16_rot.launch((c.div_ceil(256), b, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_matmul_bf16_ptr(
        &self,
        weight: &DevLinear,
        x_ptr: u64,
        out_ptr: u64,
        rows: usize,
        cols: usize,
        batch: usize,
        relu2: bool,
    ) -> Result<(), ModelError> {
        self.launch_matmul_bf16_ex_rot(weight, x_ptr, false, false, out_ptr, false, false, rows, cols, batch, relu2)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_matmul_bf16_ex(
        &self,
        weight: &DevLinear,
        x_ptr: u64,
        x_is_bf16: bool,
        out_ptr: u64,
        out_is_bf16: bool,
        rows: usize,
        cols: usize,
        batch: usize,
        relu2: bool,
    ) -> Result<(), ModelError> {
        self.launch_matmul_bf16_ex_rot(
            weight,
            x_ptr,
            x_is_bf16,
            false,
            out_ptr,
            out_is_bf16,
            false,
            rows,
            cols,
            batch,
            relu2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_matmul_bf16_ex_rot(
        &self,
        weight: &DevLinear,
        x_ptr: u64,
        x_is_bf16: bool,
        x_is_rot: bool,
        out_ptr: u64,
        out_is_bf16: bool,
        out_is_rot: bool,
        rows: usize,
        cols: usize,
        batch: usize,
        relu2: bool,
    ) -> Result<(), ModelError> {
        let mut x_p = x_ptr;
        let mut o_p = out_ptr;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let w_rot = weight.k_rotated();
        let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
        match weight {
            DevLinear::Bf16 { buf, .. } => {
                let mut w_p = buf.handle;
                if batch == 1 {
                    debug_assert!(!x_is_bf16 && !x_is_rot && !out_is_bf16 && !out_is_rot);
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1);
                    let mut args = [
                        ptr_arg(&mut w_p),
                        ptr_arg(&mut x_p),
                        ptr_arg(&mut o_p),
                        u32_arg(&mut r),
                        u32_arg(&mut c),
                        u32_arg(&mut apply),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `buf[rows, cols]` BF16, `x_ptr[cols]` f32, `out_ptr[rows]` f32.
                    return unsafe { self.k.matvec_bf16.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err);
                }
                if batch >= 17 && cols.is_multiple_of(64) {
                    let (mut xb_p, effective_x_rot) = if x_is_bf16 {
                        (x_ptr, x_is_rot)
                    } else if w_rot {
                        self.launch_f32_to_bf16_rot(x_ptr, self.scratch.x_bf16.handle, batch, cols)?;
                        (self.scratch.x_bf16.handle, true)
                    } else {
                        self.launch_f32_to_bf16(x_ptr, self.scratch.x_bf16.handle, batch * cols)?;
                        (self.scratch.x_bf16.handle, false)
                    };
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1) | (u32::from(effective_x_rot) << 2);
                    if batch >= 1536 && rows >= 1024 {
                        let mut ob = if out_is_bf16 {
                            if out_is_rot {
                                2u32
                            } else {
                                1u32
                            }
                        } else {
                            0u32
                        };
                        let mut args = [
                            ptr_arg(&mut w_p),
                            ptr_arg(&mut xb_p),
                            ptr_arg(&mut o_p),
                            u32_arg(&mut r),
                            u32_arg(&mut c),
                            u32_arg(&mut b),
                            u32_arg(&mut apply),
                            f32_arg(&mut clamp),
                            u32_arg(&mut ob),
                        ];
                        if rows >= 8192 {
                            // SAFETY: `cols % 64 == 0`, `buf[rows, cols]` BF16, `xb_p[batch, cols]` BF16, `out_ptr[batch, rows]` f32/bf16.
                            unsafe {
                                self.k.matmul_bf16_wmma_256.launch(
                                    (b.div_ceil(128), r.div_ceil(256), 1),
                                    (512, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(hip_err)
                        } else {
                            // SAFETY: `cols % 64 == 0`, `buf[rows, cols]` BF16, `xb_p[batch, cols]` BF16, `out_ptr[batch, rows]` f32/bf16.
                            unsafe {
                                self.k.matmul_bf16_wmma_128.launch(
                                    (b.div_ceil(128), r.div_ceil(128), 1),
                                    (256, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(hip_err)
                        }
                    } else {
                        debug_assert!(!out_is_bf16 && !out_is_rot);
                        let mut args = [
                            ptr_arg(&mut w_p),
                            ptr_arg(&mut xb_p),
                            ptr_arg(&mut o_p),
                            u32_arg(&mut r),
                            u32_arg(&mut c),
                            u32_arg(&mut b),
                            u32_arg(&mut apply),
                            f32_arg(&mut clamp),
                        ];
                        // SAFETY: `cols % 64 == 0`, `buf[rows, cols]` BF16, `xb_p[batch, cols]` BF16, `out_ptr[batch, rows]` f32.
                        unsafe {
                            self.k.matmul_bf16_wmma.launch((b.div_ceil(128), r.div_ceil(64), 1), (256, 1, 1), &mut args)
                        }
                        .map_err(hip_err)
                    }
                } else if (9..=16).contains(&batch) && cols >= 128 && cols.is_multiple_of(64) {
                    debug_assert!(!x_is_rot && !out_is_bf16 && !out_is_rot);
                    let mut xb_p = if x_is_bf16 {
                        x_ptr
                    } else {
                        self.launch_f32_to_bf16(x_ptr, self.scratch.x_bf16.handle, batch * cols)?;
                        self.scratch.x_bf16.handle
                    };
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1);
                    let mut args = [
                        ptr_arg(&mut w_p),
                        ptr_arg(&mut xb_p),
                        ptr_arg(&mut o_p),
                        u32_arg(&mut r),
                        u32_arg(&mut c),
                        u32_arg(&mut b),
                        u32_arg(&mut apply),
                        f32_arg(&mut clamp),
                    ];
                    let kern = if batch <= 12 { &self.k.matmul_bf16_dot2_b12 } else { &self.k.matmul_bf16_dot2_b16 };
                    // SAFETY: `cols % 64 == 0`, `buf[rows, cols]` BF16, `xb_p[batch, cols]` BF16, `out_ptr[batch, rows]` f32.
                    unsafe { kern.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
                } else if batch >= 2 {
                    debug_assert!(!x_is_bf16 && !x_is_rot && !out_is_bf16 && !out_is_rot);
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1);
                    let mut args = [
                        ptr_arg(&mut w_p),
                        ptr_arg(&mut x_p),
                        ptr_arg(&mut o_p),
                        u32_arg(&mut r),
                        u32_arg(&mut c),
                        u32_arg(&mut b),
                        u32_arg(&mut apply),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `buf[rows, cols]` BF16, `x_ptr[batch, cols]` f32, `out_ptr[batch, rows]` f32.
                    unsafe { self.k.matmul_bf16_b8.launch((r.div_ceil(4), b.div_ceil(8), 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)
                } else {
                    debug_assert!(!x_is_bf16 && !x_is_rot && !out_is_bf16 && !out_is_rot);
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1);
                    let mut args = [
                        ptr_arg(&mut w_p),
                        ptr_arg(&mut x_p),
                        ptr_arg(&mut o_p),
                        u32_arg(&mut r),
                        u32_arg(&mut c),
                        u32_arg(&mut b),
                        u32_arg(&mut apply),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `buf[rows, cols]` BF16, `x_ptr[batch, cols]` f32, `out_ptr[batch, rows]` f32.
                    unsafe { self.k.matmul_bf16.launch((r.div_ceil(4), b.div_ceil(4), 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)
                }
            }
            DevLinear::Q8 { codes, scales, .. } => {
                let mut c_p = codes.handle;
                let mut s_p = scales.handle;
                if batch == 1 {
                    debug_assert!(!x_is_bf16 && !x_is_rot && !out_is_bf16 && !out_is_rot);
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1);
                    let mut args = [
                        ptr_arg(&mut c_p),
                        ptr_arg(&mut s_p),
                        ptr_arg(&mut x_p),
                        ptr_arg(&mut o_p),
                        u32_arg(&mut r),
                        u32_arg(&mut c),
                        u32_arg(&mut apply),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `codes[rows, cols]` i8, `scales[rows, cols/32]` f32, `x_ptr[cols]` f32, `out_ptr[rows]` f32.
                    return unsafe { self.k.matvec_q8.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err);
                }
                if batch >= 17 && cols.is_multiple_of(64) {
                    let (mut xb_p, effective_x_rot) = if x_is_bf16 {
                        (x_ptr, x_is_rot)
                    } else if w_rot {
                        self.launch_f32_to_bf16_rot(x_ptr, self.scratch.x_bf16.handle, batch, cols)?;
                        (self.scratch.x_bf16.handle, true)
                    } else {
                        self.launch_f32_to_bf16(x_ptr, self.scratch.x_bf16.handle, batch * cols)?;
                        (self.scratch.x_bf16.handle, false)
                    };
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1) | (u32::from(effective_x_rot) << 2);
                    let mut ob = if out_is_bf16 {
                        if out_is_rot {
                            2u32
                        } else {
                            1u32
                        }
                    } else {
                        0u32
                    };
                    let mut args = [
                        ptr_arg(&mut c_p),
                        ptr_arg(&mut s_p),
                        ptr_arg(&mut xb_p),
                        ptr_arg(&mut o_p),
                        u32_arg(&mut r),
                        u32_arg(&mut c),
                        u32_arg(&mut b),
                        u32_arg(&mut apply),
                        f32_arg(&mut clamp),
                        u32_arg(&mut ob),
                    ];
                    if batch >= 1536 && rows >= 8192 {
                        // SAFETY: `cols % 64 == 0`, `codes[rows, cols]` i8, `scales[rows, cols/32]` f32,
                        // `xb_p[batch, cols]` BF16, `out_ptr[batch, rows]` f32/bf16.
                        unsafe {
                            self.k.matmul_q8_wmma_256.launch(
                                (b.div_ceil(128), r.div_ceil(256), 1),
                                (512, 1, 1),
                                &mut args,
                            )
                        }
                        .map_err(hip_err)
                    } else {
                        // SAFETY: `cols % 64 == 0`, `codes[rows, cols]` i8, `scales[rows, cols/32]` f32,
                        // `xb_p[batch, cols]` BF16, `out_ptr[batch, rows]` f32/bf16.
                        unsafe {
                            self.k.matmul_q8_wmma_128.launch(
                                (b.div_ceil(128), r.div_ceil(128), 1),
                                (256, 1, 1),
                                &mut args,
                            )
                        }
                        .map_err(hip_err)
                    }
                } else if (5..=16).contains(&batch) && cols.is_multiple_of(64) {
                    debug_assert!(!x_is_rot && !out_is_bf16 && !out_is_rot);
                    let mut xb_p = if x_is_bf16 {
                        x_ptr
                    } else {
                        self.launch_f32_to_bf16(x_ptr, self.scratch.x_bf16.handle, batch * cols)?;
                        self.scratch.x_bf16.handle
                    };
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1);
                    let mut args = [
                        ptr_arg(&mut c_p),
                        ptr_arg(&mut s_p),
                        ptr_arg(&mut xb_p),
                        ptr_arg(&mut o_p),
                        u32_arg(&mut r),
                        u32_arg(&mut c),
                        u32_arg(&mut b),
                        u32_arg(&mut apply),
                        f32_arg(&mut clamp),
                    ];
                    let kern = if batch <= 8 {
                        &self.k.matmul_q8_dot2_b8
                    } else if batch <= 12 {
                        &self.k.matmul_q8_dot2_b12
                    } else {
                        &self.k.matmul_q8_dot2_b16
                    };
                    // SAFETY: `cols % 32 == 0`, `codes[rows, cols]` i8, `scales[rows, cols/32]` f32,
                    // `xb_p[batch, cols]` BF16, `out_ptr[batch, rows]` f32.
                    unsafe { kern.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
                } else {
                    debug_assert!(!x_is_bf16 && !x_is_rot && !out_is_bf16 && !out_is_rot);
                    let mut apply = u32::from(relu2) | (u32::from(w_rot) << 1);
                    let mut args = [
                        ptr_arg(&mut c_p),
                        ptr_arg(&mut s_p),
                        ptr_arg(&mut x_p),
                        ptr_arg(&mut o_p),
                        u32_arg(&mut r),
                        u32_arg(&mut c),
                        u32_arg(&mut b),
                        u32_arg(&mut apply),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `cols % 32 == 0`, `codes[rows, cols]` i8, `scales[rows, cols/32]` f32,
                    // `x_ptr[batch, cols]` f32, `out_ptr[batch, rows]` f32.
                    unsafe { self.k.matmul_q8_b8.launch((r.div_ceil(4), b.div_ceil(8), 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)
                }
            }
            DevLinear::Q4 { codes, scales } => {
                if batch != 1 {
                    return Err(ModelError::Unsupported("Q4_0 draft head only supports batch == 1".into()));
                }
                let mut c_p = codes.handle;
                let mut s_p = scales.handle;
                let mut apply = u32::from(relu2);
                let mut args = [
                    ptr_arg(&mut c_p),
                    ptr_arg(&mut s_p),
                    ptr_arg(&mut x_p),
                    ptr_arg(&mut o_p),
                    u32_arg(&mut r),
                    u32_arg(&mut c),
                    u32_arg(&mut apply),
                    f32_arg(&mut clamp),
                ];
                // SAFETY: `codes[rows, cols/2]` u8, `scales[rows, cols/32]` u16 BF16, `x_ptr[cols]` f32, `out_ptr[rows]` f32.
                unsafe { self.k.matvec_q4.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_layernorm_batch(
        &self,
        x_ptr: u64,
        w: &Buffer,
        b_buf: &Buffer,
        out_ptr: u64,
        batch: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        let mut x_p = x_ptr;
        let mut w_p = w.handle;
        let mut b_p = b_buf.handle;
        let mut o_p = out_ptr;
        let mut nb = batch as u32;
        let mut d = dim as u32;
        let mut e = eps;
        let mut args = [
            ptr_arg(&mut x_p),
            ptr_arg(&mut w_p),
            ptr_arg(&mut b_p),
            ptr_arg(&mut o_p),
            u32_arg(&mut nb),
            u32_arg(&mut d),
            f32_arg(&mut e),
        ];
        // SAFETY: `x_ptr[batch, dim]`, `out_ptr[batch, dim]`, `w[dim]`, `b_buf[dim]` are valid device allocations.
        unsafe { self.k.layernorm_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_rmsnorm_batch_ptr(
        &self,
        x_ptr: u64,
        norm_w: &Buffer,
        out_ptr: u64,
        batch: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        let mut x_p = x_ptr;
        let mut nw = norm_w.handle;
        let mut o_p = out_ptr;
        let mut nb = batch as u32;
        let mut d = dim as u32;
        let mut e = eps;
        let mut args = [
            ptr_arg(&mut x_p),
            ptr_arg(&mut nw),
            ptr_arg(&mut o_p),
            u32_arg(&mut nb),
            u32_arg(&mut d),
            f32_arg(&mut e),
        ];
        // SAFETY: `x_ptr[batch, dim]`, `out_ptr[batch, dim]`, and `norm_w[dim]` are valid device allocations.
        unsafe { self.k.rmsnorm_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_add_inplace_ptr(&self, dst: u64, a: u64, b: u64, n: usize) -> Result<(), ModelError> {
        let mut d_p = dst;
        let mut a_p = a;
        let mut b_p = b;
        let mut len = n as u32;
        let mut args = [ptr_arg(&mut d_p), ptr_arg(&mut a_p), ptr_arg(&mut b_p), u32_arg(&mut len)];
        // SAFETY: `dst`, `a`, and optional non-zero `b` each cover at least `n` f32 elements.
        unsafe { self.k.add_inplace.launch((len.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn run_gdp_batch_body(
        &self,
        gdp: &GdpDevWeights,
        gdp_slot: usize,
        batch: usize,
        save_snapshots: bool,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let g = &self.cfg.gdp;
        let st = &self.gdp_states[gdp_slot];
        let total_rows = g.q_dim() + g.k_dim() + g.v_dim() + g.o_dim() + g.n_v_heads + g.beta_dim();

        let use_parallel_prefill = batch >= 32 && !save_snapshots;
        let wy_capable = use_parallel_prefill
            && g.n_qk_heads == g.n_v_heads
            && g.v_head_dim == 64
            && g.qk_head_dim == 128
            && g.num_householder == 3
            && g.conv_kernel_size == 4;
        let w_bytes = g.n_v_heads * batch * 384 * 2;
        let at_off = w_bytes.next_multiple_of(256);
        let at_bytes = g.n_v_heads * batch.div_ceil(16) * 16 * 48 * 2;
        let use_wy_split = wy_capable && self.scratch.exp_mid.bytes >= at_off + at_bytes;
        let fused_bf16 = use_wy_split && self.uses_wmma_bf16_128(&gdp.w_qkvgdb, total_rows, d, batch);

        let in_bf16 = self.uses_wmma_bf16(&gdp.w_qkvgdb, d, batch);
        let in_ptr = if in_bf16 { self.scratch.x_bf16.handle } else { self.scratch.attn_in.handle };
        self.launch_matmul_bf16_ex(
            &gdp.w_qkvgdb,
            in_ptr,
            in_bf16,
            self.scratch.fused_out.handle,
            fused_bf16,
            total_rows,
            d,
            batch,
            false,
        )?;

        if wy_capable {
            // Zero-copy strided conv1d+SiLU + L2-norm + decay/beta prep directly from `fused_out`
            // into head-major BF16 (`gdp_{q,k,v}`) + FP32 (`gdp_{decay,beta}`), followed by the
            // all-in-LDS WMMA Chunked WY kernel with fused strided `silu(gate)` + `o_norm`.
            let q_off = 0usize;
            let k_off = st.q_conv.bytes;
            let v_off = k_off + st.k_conv.bytes;
            self.dev
                .copy_dto_d(&self.scratch.gdp_conv_hist_tmp, q_off, &st.q_conv, 0, st.q_conv.bytes)
                .map_err(core_err)?;
            self.dev
                .copy_dto_d(&self.scratch.gdp_conv_hist_tmp, k_off, &st.k_conv, 0, st.k_conv.bytes)
                .map_err(core_err)?;
            self.dev
                .copy_dto_d(&self.scratch.gdp_conv_hist_tmp, v_off, &st.v_conv, 0, st.v_conv.bytes)
                .map_err(core_err)?;

            let mut fused = self.scratch.fused_out.handle;
            let mut qhi = self.scratch.gdp_conv_hist_tmp.handle + q_off as u64;
            let mut khi = self.scratch.gdp_conv_hist_tmp.handle + k_off as u64;
            let mut vhi = self.scratch.gdp_conv_hist_tmp.handle + v_off as u64;
            let mut qcw = gdp.q_conv.handle;
            let mut kcw = gdp.k_conv.handle;
            let mut vcw = gdp.v_conv.handle;
            let mut alog = gdp.a_log.handle;
            let mut dtb = gdp.dt_bias.handle;
            let mut qho = st.q_conv.handle;
            let mut kho = st.k_conv.handle;
            let mut vho = st.v_conv.handle;
            let mut qhm = self.scratch.gdp_q.handle;
            let mut khm = self.scratch.gdp_k.handle;
            let mut vhm = self.scratch.gdp_v.handle;
            let mut ldhm = self.scratch.gdp_decay.handle;
            let mut bthm = self.scratch.gdp_beta.handle;
            let mut hv = g.n_v_heads as u32;
            let mut nb = batch as u32;
            let mut fstride = (total_rows as u32) | if fused_bf16 { 0x8000_0000 } else { 0 };

            let wo_bf16 = self.uses_wmma_bf16(&gdp.wo, g.o_dim(), batch);
            let wo_in_ptr = if wo_bf16 { self.scratch.x_bf16.handle } else { self.scratch.gdp_normed.handle };
            let mut rec = st.recurrent.handle;
            let mut onw = gdp.o_norm.handle;
            let mut out_p = wo_in_ptr;
            let mut goff = (g.q_dim() + g.k_dim() + g.v_dim()) as u32;
            let mut eps = self.cfg.norm_eps;
            let mut ob16 = u32::from(wo_bf16);

            // Prefer the 2-phase fused parallel WY split (`gdp_prep_wy_p1_c16` + `gdp_wy_p2_c16`)
            // whenever `scratch.exp_mid` (idle during GDP) can host the temporary `W` + `at`
            // buffers with zero extra VRAM; fall back to `gdp_conv1d_prep_hm + gdp_wy_all_in_one_c16`
            // on tiny configs with small `exp_mid`.
            if use_wy_split {
                let mut w_ptr = self.scratch.exp_mid.handle;
                let mut at_ptr = self.scratch.exp_mid.handle + at_off as u64;
                let mut args_p1 = [
                    ptr_arg(&mut fused),
                    ptr_arg(&mut qhi),
                    ptr_arg(&mut khi),
                    ptr_arg(&mut vhi),
                    ptr_arg(&mut qcw),
                    ptr_arg(&mut kcw),
                    ptr_arg(&mut vcw),
                    ptr_arg(&mut alog),
                    ptr_arg(&mut dtb),
                    ptr_arg(&mut qho),
                    ptr_arg(&mut kho),
                    ptr_arg(&mut vho),
                    ptr_arg(&mut qhm),
                    ptr_arg(&mut khm),
                    ptr_arg(&mut vhm),
                    ptr_arg(&mut ldhm),
                    ptr_arg(&mut w_ptr),
                    ptr_arg(&mut at_ptr),
                    u32_arg(&mut hv),
                    u32_arg(&mut nb),
                    u32_arg(&mut fstride),
                ];
                let k_p1 = if fused_bf16 { &self.k.gdp_prep_wy_p1_c16_bf16 } else { &self.k.gdp_prep_wy_p1_c16 };
                // SAFETY: `exp_mid.bytes >= at_off + at_bytes` was verified above; `gdp_q/k/v` hold
                // head-major BF16 `q/kd/u0`, `gdp_decay` holds `heads_v * batch` f32s, and
                // `gdp_conv_hist_tmp` holds all 3 frozen histories.
                unsafe { k_p1.launch((hv, nb.div_ceil(16), 1), (256, 1, 1), &mut args_p1) }.map_err(hip_err)?;

                let mut args_p2 = [
                    ptr_arg(&mut rec),
                    ptr_arg(&mut qhm),
                    ptr_arg(&mut khm),
                    ptr_arg(&mut vhm),
                    ptr_arg(&mut w_ptr),
                    ptr_arg(&mut at_ptr),
                    ptr_arg(&mut fused),
                    ptr_arg(&mut ldhm),
                    ptr_arg(&mut onw),
                    ptr_arg(&mut out_p),
                    u32_arg(&mut hv),
                    u32_arg(&mut nb),
                    u32_arg(&mut fstride),
                    u32_arg(&mut goff),
                    f32_arg(&mut eps),
                    u32_arg(&mut ob16),
                ];
                // SAFETY: `st.recurrent` holds `[heads_v, 64, 128]` f32s; `w_ptr` and `at_ptr`
                // sit inside `scratch.exp_mid`; `out_p` holds `batch * heads_v * 64` BF16 or FP32 elements.
                unsafe { self.k.gdp_wy_p2_c16.launch((hv, 1, 1), (256, 1, 1), &mut args_p2) }.map_err(hip_err)?;
            } else {
                let mut args_p = [
                    ptr_arg(&mut fused),
                    ptr_arg(&mut qhi),
                    ptr_arg(&mut khi),
                    ptr_arg(&mut vhi),
                    ptr_arg(&mut qcw),
                    ptr_arg(&mut kcw),
                    ptr_arg(&mut vcw),
                    ptr_arg(&mut alog),
                    ptr_arg(&mut dtb),
                    ptr_arg(&mut qho),
                    ptr_arg(&mut kho),
                    ptr_arg(&mut vho),
                    ptr_arg(&mut qhm),
                    ptr_arg(&mut khm),
                    ptr_arg(&mut vhm),
                    ptr_arg(&mut ldhm),
                    ptr_arg(&mut bthm),
                    u32_arg(&mut hv),
                    u32_arg(&mut nb),
                    u32_arg(&mut fstride),
                ];
                // SAFETY: `n_qk_heads == n_v_heads`, `qk_head_dim == 128`, `v_head_dim == 64`, `num_householder == 3`,
                // `conv_kernel_size == 4`, `gdp_conv_hist_tmp` holds all 3 frozen histories, and `gdp_{q,k,v}` hold BF16 head-major outputs.
                unsafe { self.k.gdp_conv1d_prep_hm.launch((hv, nb.div_ceil(16), 1), (128, 1, 1), &mut args_p) }
                    .map_err(hip_err)?;

                let mut args_w = [
                    ptr_arg(&mut rec),
                    ptr_arg(&mut qhm),
                    ptr_arg(&mut khm),
                    ptr_arg(&mut vhm),
                    ptr_arg(&mut fused),
                    ptr_arg(&mut ldhm),
                    ptr_arg(&mut bthm),
                    ptr_arg(&mut onw),
                    ptr_arg(&mut out_p),
                    u32_arg(&mut hv),
                    u32_arg(&mut nb),
                    u32_arg(&mut fstride),
                    u32_arg(&mut goff),
                    f32_arg(&mut eps),
                    u32_arg(&mut ob16),
                ];
                // SAFETY: `st.recurrent` holds `[heads_v, 64, 128]` f32s; `out_p` holds `batch * heads_v * 64` BF16 or FP32 elements.
                unsafe { self.k.gdp_wy_all_in_one_c16.launch((hv, 1, 1), (256, 1, 1), &mut args_w) }
                    .map_err(hip_err)?;
            }

            return self.launch_matmul_bf16_ex(
                &gdp.wo,
                wo_in_ptr,
                wo_bf16,
                self.scratch.update.handle,
                false,
                d,
                g.o_dim(),
                batch,
                false,
            );
        }

        // Fused batched conv1d+SiLU across `0..batch` tokens, writing strided per-step history
        // snapshots directly for rollback when `save_snapshots`.
        let snap_info = |sel: fn(&DevGdpSnapshots) -> u64| -> (u64, u32) {
            if !save_snapshots {
                return (0, 0);
            }
            if let Some(mtp) = &self.mtp {
                mtp.gdp_snapshots.get(gdp_slot).map_or((0, 0), |s| (sel(s), s.max_snaps as u32))
            } else {
                (0, 0)
            }
        };

        let (gate_ptr, decay_ptr, beta_ptr, gdb_stride) = if use_parallel_prefill {
            self.launch_deinterleave_6(
                batch,
                [
                    (self.scratch.gdp_q_raw.handle, g.q_dim()),
                    (self.scratch.gdp_k_raw.handle, g.k_dim()),
                    (self.scratch.gdp_v_raw.handle, g.v_dim()),
                    (self.scratch.gdp_gate.handle, g.o_dim()),
                    (self.scratch.gdp_decay.handle, g.n_v_heads),
                    (self.scratch.gdp_beta.handle, g.beta_dim()),
                ],
            )?;
            for (hist, x_ptr, stride, w_conv, out_buf) in [
                (&st.q_conv, self.scratch.gdp_q_raw.handle, g.q_dim(), &gdp.q_conv, &self.scratch.gdp_q),
                (&st.k_conv, self.scratch.gdp_k_raw.handle, g.k_dim(), &gdp.k_conv, &self.scratch.gdp_k),
                (&st.v_conv, self.scratch.gdp_v_raw.handle, g.v_dim(), &gdp.v_conv, &self.scratch.gdp_v),
            ] {
                self.dev.copy_dto_d(&self.scratch.gdp_conv_hist_tmp, 0, hist, 0, hist.bytes).map_err(core_err)?;
                let mut oh_p = self.scratch.gdp_conv_hist_tmp.handle;
                let mut h_p = hist.handle;
                let mut x_p = x_ptr;
                let mut w_p = w_conv.handle;
                let mut o_p = out_buf.handle;
                let mut ch = stride as u32;
                let mut ksz = g.conv_kernel_size as u32;
                let mut nb = batch as u32;
                let mut args = [
                    ptr_arg(&mut oh_p),
                    ptr_arg(&mut h_p),
                    ptr_arg(&mut x_p),
                    ptr_arg(&mut w_p),
                    ptr_arg(&mut o_p),
                    u32_arg(&mut ch),
                    u32_arg(&mut ksz),
                    u32_arg(&mut nb),
                ];
                // SAFETY: `gdp_conv_hist_tmp` holds a frozen copy of `hist`; `x_ptr`/`out_buf` hold `batch * stride`.
                unsafe {
                    self.k.gdp_conv1d_silu_prefill.launch(
                        (ch.div_ceil(256), nb.div_ceil(16), 1),
                        (256, 1, 1),
                        &mut args,
                    )
                }
                .map_err(hip_err)?;
            }
            (self.scratch.gdp_gate.handle, self.scratch.gdp_decay.handle, self.scratch.gdp_beta.handle, 0u32)
        } else {
            // Decode / verification path: read Q/K/V/gate/decay/beta directly strided from
            // `fused_out` (zero `deinterleave_6` and 1 fused conv1d launch instead of 3!).
            let (mut q_snap, mut max_snaps) = snap_info(|s| s.q_conv.handle);
            let (mut k_snap, _) = snap_info(|s| s.k_conv.handle);
            let (mut v_snap, _) = snap_info(|s| s.v_conv.handle);
            let mut fused = self.scratch.fused_out.handle;
            let mut qh = st.q_conv.handle;
            let mut kh = st.k_conv.handle;
            let mut vh = st.v_conv.handle;
            let mut qw = gdp.q_conv.handle;
            let mut kw = gdp.k_conv.handle;
            let mut vw = gdp.v_conv.handle;
            let mut qo = self.scratch.gdp_q.handle;
            let mut ko = self.scratch.gdp_k.handle;
            let mut vo = self.scratch.gdp_v.handle;
            let mut qd = g.q_dim() as u32;
            let mut kd = g.k_dim() as u32;
            let mut vd = g.v_dim() as u32;
            let mut fs = total_rows as u32;
            let mut ksz = g.conv_kernel_size as u32;
            let mut nb = batch as u32;
            let mut args = [
                ptr_arg(&mut fused),
                ptr_arg(&mut qh),
                ptr_arg(&mut kh),
                ptr_arg(&mut vh),
                ptr_arg(&mut qw),
                ptr_arg(&mut kw),
                ptr_arg(&mut vw),
                ptr_arg(&mut qo),
                ptr_arg(&mut ko),
                ptr_arg(&mut vo),
                ptr_arg(&mut q_snap),
                ptr_arg(&mut k_snap),
                ptr_arg(&mut v_snap),
                u32_arg(&mut max_snaps),
                u32_arg(&mut qd),
                u32_arg(&mut kd),
                u32_arg(&mut vd),
                u32_arg(&mut fs),
                u32_arg(&mut ksz),
                u32_arg(&mut nb),
            ];
            let total_qkv = qd + kd + vd;
            // SAFETY: `fused_out` holds `batch * total_rows` f32s; `gdp_{q,k,v}` and optional snapshots cover `batch`.
            unsafe {
                self.k.gdp_conv1d_silu_fused_batch.launch((total_qkv.div_ceil(256), 1, 1), (256, 1, 1), &mut args)
            }
            .map_err(hip_err)?;

            let base = self.scratch.fused_out.handle;
            let gt = base + ((g.q_dim() + g.k_dim() + g.v_dim()) * 4) as u64;
            let dc = gt + (g.o_dim() * 4) as u64;
            let bt = dc + (g.n_v_heads * 4) as u64;
            (gt, dc, bt, total_rows as u32)
        };

        // Register-resident recurrent update across `0..batch` tokens (fallback for non-WY configs
        // or small batches / MTP verification).
        if use_parallel_prefill
            && g.n_qk_heads == g.n_v_heads
            && g.v_head_dim == 64
            && g.qk_head_dim == 128
            && g.num_householder == 3
        {
            let mut q = self.scratch.gdp_q.handle;
            let mut k = self.scratch.gdp_k.handle;
            let mut decay = decay_ptr;
            let mut beta = beta_ptr;
            let mut a_log = gdp.a_log.handle;
            let mut dt_bias = gdp.dt_bias.handle;
            let mut hv = g.n_v_heads as u32;
            let mut nb = batch as u32;
            let mut args_p = [
                ptr_arg(&mut q),
                ptr_arg(&mut k),
                ptr_arg(&mut decay),
                ptr_arg(&mut beta),
                ptr_arg(&mut a_log),
                ptr_arg(&mut dt_bias),
                u32_arg(&mut hv),
                u32_arg(&mut nb),
            ];
            // SAFETY: `n_qk_heads == n_v_heads`, `qk_head_dim == 128`, `num_householder == 3`, all buffers cover `batch`.
            unsafe { self.k.gdp_prep_prefill.launch((hv, nb, 1), (128, 1, 1), &mut args_p) }.map_err(hip_err)?;

            let mut rec = st.recurrent.handle;
            let mut v = self.scratch.gdp_v.handle;
            let mut gate = gate_ptr;
            let mut gated = self.scratch.gdp_normed.handle;
            let mut args = [
                ptr_arg(&mut rec),
                ptr_arg(&mut q),
                ptr_arg(&mut k),
                ptr_arg(&mut v),
                ptr_arg(&mut gate),
                ptr_arg(&mut decay),
                ptr_arg(&mut beta),
                ptr_arg(&mut gated),
                u32_arg(&mut hv),
                u32_arg(&mut nb),
            ];
            // SAFETY: `v_head_dim == 64`, `qk_head_dim == 128`, `num_householder == 3`, all buffers cover `batch`.
            unsafe { self.k.gdp_prefill_split.launch((16, hv, 1), (32, 1, 1), &mut args) }.map_err(hip_err)?;

            let mut onw = gdp.o_norm.handle;
            let mut eps = self.cfg.norm_eps;
            let mut args_n =
                [ptr_arg(&mut gated), ptr_arg(&mut onw), u32_arg(&mut hv), u32_arg(&mut nb), f32_arg(&mut eps)];
            // SAFETY: `gdp_normed` holds `batch * heads_v * 64` f32s; `o_norm` holds `heads_v * 64` f32s.
            unsafe { self.k.gdp_post_norm_batch.launch((nb, hv.div_ceil(4), 1), (128, 1, 1), &mut args_n) }
                .map_err(hip_err)?;
        } else {
            let (mut snap_base, mut max_snaps) = snap_info(|s| s.recurrent.handle);
            let mut rec = st.recurrent.handle;
            let mut q = self.scratch.gdp_q.handle;
            let mut k = self.scratch.gdp_k.handle;
            let mut v = self.scratch.gdp_v.handle;
            let mut gate = gate_ptr;
            let mut decay = decay_ptr;
            let mut beta = beta_ptr;
            let mut a_log = gdp.a_log.handle;
            let mut dt_bias = gdp.dt_bias.handle;
            let mut o_norm = gdp.o_norm.handle;
            let mut normed = self.scratch.gdp_normed.handle;
            let mut hqk = g.n_qk_heads as u32;
            let mut hv = g.n_v_heads as u32;
            let mut qkd = g.qk_head_dim as u32;
            let mut vd = g.v_head_dim as u32;
            let mut nh = g.num_householder as u32;
            let mut nb = batch as u32;
            let mut eps = self.cfg.norm_eps;
            let mut gdbs = gdb_stride;
            let mut args = [
                ptr_arg(&mut rec),
                ptr_arg(&mut q),
                ptr_arg(&mut k),
                ptr_arg(&mut v),
                ptr_arg(&mut gate),
                ptr_arg(&mut decay),
                ptr_arg(&mut beta),
                ptr_arg(&mut a_log),
                ptr_arg(&mut dt_bias),
                ptr_arg(&mut o_norm),
                ptr_arg(&mut normed),
                ptr_arg(&mut snap_base),
                u32_arg(&mut max_snaps),
                u32_arg(&mut hqk),
                u32_arg(&mut hv),
                u32_arg(&mut qkd),
                u32_arg(&mut vd),
                u32_arg(&mut nh),
                u32_arg(&mut nb),
                f32_arg(&mut eps),
                u32_arg(&mut gdbs),
            ];
            // SAFETY: all batched GDP scratch and optional strided snapshot buffers match `batch <= MAX_GPU_BATCH`.
            unsafe { self.k.gdp_recurrent_norm_batch.launch((hv, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        self.launch_matmul_bf16_ptr(
            &gdp.wo,
            self.scratch.gdp_normed.handle,
            self.scratch.update.handle,
            d,
            g.o_dim(),
            batch,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_buf_write(
        &self,
        src_ptr: u64,
        dst: &DevDsaBuf,
        pos_ptr: u64,
        pos_offset: u32,
        batch: usize,
        dim: usize,
        fp8_roundtrip: bool,
        amax_floor: f32,
    ) -> Result<(), ModelError> {
        let nb = batch as u32;
        let d_u32 = dim as u32;
        match dst {
            DevDsaBuf::Fp8 { q, sc } => {
                let mut s = src_ptr;
                let mut cq = q.handle;
                let mut csc = sc.handle;
                let mut pp = pos_ptr;
                let mut po = pos_offset;
                let mut b = nb;
                let mut dm = d_u32;
                let mut fl = amax_floor;
                let mut args = [
                    ptr_arg(&mut s),
                    ptr_arg(&mut cq),
                    ptr_arg(&mut csc),
                    ptr_arg(&mut pp),
                    u32_arg(&mut po),
                    u32_arg(&mut b),
                    u32_arg(&mut dm),
                    f32_arg(&mut fl),
                ];
                let grid_x = nb * (d_u32 / FP8_CACHE_GROUP as u32);
                // SAFETY: `dim % 128 == 0`, `cache_q[max_seq, dim]` u8 and `cache_sc[max_seq, dim/128]` f32 fit `pos + batch`.
                unsafe { self.k.dsa_cache_write_fp8_128.launch((grid_x, 1, 1), (128, 1, 1), &mut args) }
                    .map_err(hip_err)
            }
            DevDsaBuf::Fp32(buf) => {
                let mut s = src_ptr;
                let mut c = buf.handle;
                let mut pp = pos_ptr;
                let mut po = pos_offset;
                let mut b = nb;
                let mut dm = d_u32;
                let mut fp8 = u32::from(fp8_roundtrip && dim.is_multiple_of(FP8_CACHE_GROUP));
                let mut fl = amax_floor;
                let mut args = [
                    ptr_arg(&mut s),
                    ptr_arg(&mut c),
                    ptr_arg(&mut pp),
                    u32_arg(&mut po),
                    u32_arg(&mut b),
                    u32_arg(&mut dm),
                    u32_arg(&mut fp8),
                    f32_arg(&mut fl),
                ];
                let grid_x = (nb * d_u32).div_ceil(128);
                // SAFETY: `buf[max_seq, dim]` f32 fits `pos + batch`; `pos_ptr == 0` uses `pos_offset` directly.
                unsafe { self.k.dsa_cache_write_dpos.launch((grid_x, 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_indexer_wmma(
        &self,
        idx_q_ptr: u64,
        idx_w_ptr: u64,
        idx_k: &DevDsaBuf,
        pos_ptr: u64,
        pos_offset: u32,
        batch: usize,
        score_stride: usize,
        topk: usize,
        w_scale: f32,
    ) -> Result<(), ModelError> {
        self.launch_f32_to_bf16(idx_q_ptr, self.scratch.x_bf16.handle, batch * 4 * 128)?;
        self.launch_dsa_indexer_wmma_bf16(
            self.scratch.x_bf16.handle,
            idx_w_ptr,
            idx_k,
            pos_ptr,
            pos_offset,
            batch,
            score_stride,
            topk,
            w_scale,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_indexer_wmma_bf16(
        &self,
        idx_q_bf16_ptr: u64,
        idx_w_ptr: u64,
        idx_k: &DevDsaBuf,
        pos_ptr: u64,
        pos_offset: u32,
        batch: usize,
        score_stride: usize,
        topk: usize,
        w_scale: f32,
    ) -> Result<(), ModelError> {
        let (mut ik_q, mut ik_sc, mut ik_f32) = match idx_k {
            DevDsaBuf::Fp8 { q, sc } => (q.handle, sc.handle, 0u64),
            DevDsaBuf::Fp32(buf) => (0u64, 0u64, buf.handle),
        };
        let mut iq_bf16 = idx_q_bf16_ptr;
        let mut iw = idx_w_ptr;
        let mut sc = self.scratch.dsa_scores.handle;
        let mut pp = pos_ptr;
        let mut po = pos_offset;
        let mut sb = batch as u32;
        let mut ss = score_stride as u32;
        let mut tk = topk as u32;
        let mut ws = w_scale;
        let mut args = [
            ptr_arg(&mut iq_bf16),
            ptr_arg(&mut iw),
            ptr_arg(&mut ik_q),
            ptr_arg(&mut ik_sc),
            ptr_arg(&mut ik_f32),
            ptr_arg(&mut sc),
            ptr_arg(&mut pp),
            u32_arg(&mut po),
            u32_arg(&mut sb),
            u32_arg(&mut ss),
            u32_arg(&mut tk),
            f32_arg(&mut ws),
        ];
        let (grid, block) = if pos_ptr != 0 {
            ((160u32, sb.div_ceil(8), 1u32), (128u32, 1u32, 1u32))
        } else {
            let max_sl = pos_offset + sb;
            ((max_sl.div_ceil(64), sb.div_ceil(64), 1u32), (256u32, 1u32, 1u32))
        };
        // SAFETY: `n_heads == 4`, `head_dim == 128`, `idx_q_bf16_ptr` holds `batch * 4 * 128` u16s, and
        // `dsa_scores` holds `batch * score_stride` f32s.
        unsafe { self.k.dsa_indexer_scores_wmma.launch(grid, block, &mut args) }.map_err(hip_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_mqa_dpos(
        &self,
        q_ptr: u64,
        cache: &DevDsaCache,
        selected_ptr: u64,
        pos_ptr: u64,
        pos_offset: u32,
        batch: usize,
        topk: usize,
    ) -> Result<(), ModelError> {
        let mut q = q_ptr;
        let mut sel = selected_ptr;
        let mut pp = pos_ptr;
        let mut po = pos_offset;
        let mut out = self.scratch.dsa_ctx.handle;
        let mut b = batch as u32;
        let mut tk = topk as u32;
        let mut nh = self.cfg.n_heads as u32;
        match (&cache.k, &cache.v) {
            (DevDsaBuf::Fp8 { q: kq, sc: ksc }, DevDsaBuf::Fp8 { q: vq, sc: vsc }) => {
                let mut kq_p = kq.handle;
                let mut ksc_p = ksc.handle;
                let mut vq_p = vq.handle;
                let mut vsc_p = vsc.handle;
                let mut args = [
                    ptr_arg(&mut q),
                    ptr_arg(&mut kq_p),
                    ptr_arg(&mut ksc_p),
                    ptr_arg(&mut vq_p),
                    ptr_arg(&mut vsc_p),
                    ptr_arg(&mut sel),
                    ptr_arg(&mut pp),
                    u32_arg(&mut po),
                    ptr_arg(&mut out),
                    u32_arg(&mut b),
                    u32_arg(&mut tk),
                    u32_arg(&mut nh),
                ];
                // SAFETY: packed FP8 KV is only constructed for `n_kv_heads == 1, head_dim == 256`;
                // `selected_ptr` holds `batch * topk` u32s whenever `seq_len > topk`.
                unsafe { self.k.dsa_sparse_mqa_dpos_fp8.launch((nh, b, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
            }
            (DevDsaBuf::Fp32(kc_buf), DevDsaBuf::Fp32(vc_buf)) => {
                let mut kc = kc_buf.handle;
                let mut vc = vc_buf.handle;
                let mut nkv = self.cfg.n_kv_heads as u32;
                let mut hd = self.cfg.head_dim as u32;
                let mut args = [
                    ptr_arg(&mut q),
                    ptr_arg(&mut kc),
                    ptr_arg(&mut vc),
                    ptr_arg(&mut sel),
                    ptr_arg(&mut pp),
                    u32_arg(&mut po),
                    ptr_arg(&mut out),
                    u32_arg(&mut b),
                    u32_arg(&mut tk),
                    u32_arg(&mut nh),
                    u32_arg(&mut nkv),
                    u32_arg(&mut hd),
                ];
                // SAFETY: `head_dim <= 256`, cache covers `seq_len <= max_seq`, and `selected_ptr` holds `batch * topk` when non-null.
                unsafe { self.k.dsa_sparse_mqa_dpos.launch((nh, b, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
            }
            _ => Err(ModelError::Format("inconsistent DSA K/V cache storage formats".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dsa_mqa_shared(
        &self,
        q_ptr: u64,
        cache: &DevDsaCache,
        selected_ptr: u64,
        out_ptr: u64,
        start_pos: usize,
        sub: usize,
        topk: usize,
    ) -> Result<(), ModelError> {
        let mut q = q_ptr;
        let mut sel = selected_ptr;
        let mut out = out_ptr;
        let mut sp = start_pos as u32;
        let mut sb = sub as u32;
        let mut tk = topk as u32;
        match (&cache.k, &cache.v) {
            (DevDsaBuf::Fp8 { q: kq, sc: ksc }, DevDsaBuf::Fp8 { q: vq, sc: vsc }) => {
                let mut kq_p = kq.handle;
                let mut ksc_p = ksc.handle;
                let mut vq_p = vq.handle;
                let mut vsc_p = vsc.handle;
                let mut args = [
                    ptr_arg(&mut q),
                    ptr_arg(&mut kq_p),
                    ptr_arg(&mut ksc_p),
                    ptr_arg(&mut vq_p),
                    ptr_arg(&mut vsc_p),
                    ptr_arg(&mut sel),
                    ptr_arg(&mut out),
                    u32_arg(&mut sp),
                    u32_arg(&mut sb),
                    u32_arg(&mut tk),
                ];
                // SAFETY: `n_heads == 16`, `n_kv_heads == 1`, `head_dim == 256`, `selected_ptr` holds `sub * topk` when non-null.
                unsafe { self.k.dsa_mqa_shared_fp8_wmma.launch((sb, 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
            }
            (DevDsaBuf::Fp32(kc_buf), DevDsaBuf::Fp32(vc_buf)) => {
                let mut kq_p = kc_buf.handle;
                let mut ksc_p = 0u64;
                let mut vq_p = vc_buf.handle;
                let mut vsc_p = 0u64;
                let mut args = [
                    ptr_arg(&mut q),
                    ptr_arg(&mut kq_p),
                    ptr_arg(&mut ksc_p),
                    ptr_arg(&mut vq_p),
                    ptr_arg(&mut vsc_p),
                    ptr_arg(&mut sel),
                    ptr_arg(&mut out),
                    u32_arg(&mut sp),
                    u32_arg(&mut sb),
                    u32_arg(&mut tk),
                ];
                // SAFETY: `n_heads == 16`, `n_kv_heads == 1`, `head_dim == 256`; `k_sc == nullptr` reads FP32 KV caches directly.
                unsafe { self.k.dsa_mqa_shared_fp8_wmma.launch((sb, 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
            }
            _ => Err(ModelError::Format("inconsistent DSA K/V cache storage formats".into())),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dsa_core_batch(
        &self,
        attn_in_ptr: u64,
        attn_in_bf16_ptr: u64,
        w_qkvk: &DevLinear,
        wo: &DevLinear,
        q_input_norm_w: &Buffer,
        q_input_norm_b: &Buffer,
        k_norm_w: &Buffer,
        k_norm_b: &Buffer,
        idx_wq_b: &DevLinear,
        idx_weights_proj: &DevLinear,
        dcfg: &dluth_model::nemochonk::NemoChonkDsaConfig,
        cache: &DevDsaCache,
        start_pos: usize,
        batch: usize,
        out_ptr: u64,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let q_dim = self.cfg.attn_q_dim();
        let kv_dim = self.cfg.attn_kv_dim();
        let total_rows = q_dim + 2 * kv_dim + dcfg.head_dim;

        let (qkvk_in, qkvk_bf16) = if attn_in_bf16_ptr != 0 { (attn_in_bf16_ptr, true) } else { (attn_in_ptr, false) };
        self.launch_matmul_bf16_ex(
            w_qkvk,
            qkvk_in,
            qkvk_bf16,
            self.scratch.fused_out.handle,
            false,
            total_rows,
            d,
            batch,
            false,
        )?;

        let (q_ptr, k_ptr, v_ptr, idx_k_raw_ptr) = if batch == 1 {
            let base = self.scratch.fused_out.handle;
            let q = base;
            let k = q + (q_dim * 4) as u64;
            let v = k + (kv_dim * 4) as u64;
            let ik = v + (kv_dim * 4) as u64;
            (q, k, v, ik)
        } else {
            self.launch_deinterleave_6(
                batch,
                [
                    (self.scratch.dsa_q.handle, q_dim),
                    (self.scratch.dsa_k.handle, kv_dim),
                    (self.scratch.dsa_v.handle, kv_dim),
                    (self.scratch.dsa_idx_k_raw.handle, dcfg.head_dim),
                    (0, 0),
                    (0, 0),
                ],
            )?;
            (
                self.scratch.dsa_q.handle,
                self.scratch.dsa_k.handle,
                self.scratch.dsa_v.handle,
                self.scratch.dsa_idx_k_raw.handle,
            )
        };

        self.launch_dsa_buf_write(k_ptr, &cache.k, 0, start_pos as u32, batch, kv_dim, dcfg.fp8_kv_cache, 0.0)?;
        self.launch_dsa_buf_write(v_ptr, &cache.v, 0, start_pos as u32, batch, kv_dim, dcfg.fp8_kv_cache, 0.0)?;

        // Indexer K LayerNorm + cache write for all `batch` tokens.
        self.launch_layernorm_batch(
            idx_k_raw_ptr,
            k_norm_w,
            k_norm_b,
            self.scratch.dsa_idx_k.handle,
            batch,
            dcfg.head_dim,
            dcfg.norm_eps,
        )?;
        self.launch_dsa_buf_write(
            self.scratch.dsa_idx_k.handle,
            &cache.idx_k,
            0,
            start_pos as u32,
            batch,
            dcfg.head_dim,
            dcfg.fp8_indexer,
            INDEXER_AMAX_FLOOR,
        )?;

        // Only compute indexer Q + weights if at least one position in the batch exceeds `topk`.
        let max_seq_len = start_pos + batch;
        if max_seq_len > dcfg.topk {
            self.launch_layernorm_batch(
                attn_in_ptr,
                q_input_norm_w,
                q_input_norm_b,
                self.scratch.dsa_q_in_ln.handle,
                batch,
                d,
                dcfg.norm_eps,
            )?;
            self.launch_matmul_bf16_ptr(
                idx_wq_b,
                self.scratch.dsa_q_in_ln.handle,
                self.scratch.dsa_idx_q.handle,
                dcfg.q_dim(),
                d,
                batch,
                false,
            )?;
            if dcfg.fp8_indexer && dcfg.head_dim.is_multiple_of(FP8_CACHE_GROUP) {
                self.launch_fp8_roundtrip_128(
                    self.scratch.dsa_idx_q.handle,
                    self.scratch.dsa_idx_q.handle,
                    batch * dcfg.q_dim(),
                    INDEXER_AMAX_FLOOR,
                )?;
            }
            self.launch_matmul_bf16_ptr(
                idx_weights_proj,
                attn_in_ptr,
                self.scratch.dsa_idx_w.handle,
                dcfg.n_heads,
                d,
                batch,
                false,
            )?;
        }

        if max_seq_len <= dcfg.topk {
            if batch >= 32 && self.cfg.n_heads == 16 && self.cfg.n_kv_heads == 1 && self.cfg.head_dim == 256 {
                // 16-wave shared-KV FlashAttention MQA: reads K/V once across all 16 query heads!
                self.launch_dsa_mqa_shared(q_ptr, cache, 0, self.scratch.dsa_ctx.handle, start_pos, batch, dcfg.topk)?;
            } else {
                // All positions in this batch attend causally to `0..=pos` without top-k selection:
                // launch the batched MQA kernel once across `(n_heads, batch)` instead of `2 * batch` launches.
                self.launch_dsa_mqa_dpos(q_ptr, cache, 0, 0, start_pos as u32, batch, dcfg.topk)?;
            }
        } else if self.cfg.n_heads == 16 && self.cfg.n_kv_heads == 1 && self.cfg.head_dim == 256 {
            // Handle any prefix tokens with `pos < topk` directly via contiguous causal MQA (no
            // indexer scores, top-k selection, or scattered gathers needed), then run sparse >topk
            // prefill in chunks of up to `DSA_PREFILL_SUB_CAP` (256) tokens to keep all 40 CUs busy.
            let mut b0 = 0usize;
            if start_pos < dcfg.topk {
                let prefix = (dcfg.topk - start_pos).min(batch);
                if prefix >= 32 {
                    self.launch_dsa_mqa_shared(
                        q_ptr,
                        cache,
                        0,
                        self.scratch.dsa_ctx.handle,
                        start_pos,
                        prefix,
                        dcfg.topk,
                    )?;
                } else {
                    self.launch_dsa_mqa_dpos(q_ptr, cache, 0, 0, start_pos as u32, prefix, dcfg.topk)?;
                }
                b0 = prefix;
            }
            let w_scale = (dcfg.head_dim as f32).powf(-0.5) * (dcfg.n_heads as f32).powf(-0.5);
            let b_sparse_start = b0;
            if b0 < batch && dcfg.n_heads == 4 && dcfg.head_dim == 128 {
                let src = self.scratch.dsa_idx_q.handle + (b0 * dcfg.q_dim() * 4) as u64;
                self.launch_f32_to_bf16(src, self.scratch.x_bf16.handle, (batch - b0) * 4 * 128)?;
            }
            while b0 < batch {
                let rem = batch - b0;
                let max_sl_cap = start_pos + batch;
                let sub = (self.scratch.dsa_scores_cap / max_sl_cap.max(1)).clamp(1, DSA_PREFILL_SUB_CAP).min(rem);
                let sub_start = start_pos + b0;
                let max_sl = sub_start + sub;
                let score_stride = max_sl;
                let iq_ptr = self.scratch.dsa_idx_q.handle + (b0 * dcfg.q_dim() * 4) as u64;
                let iw_ptr = self.scratch.dsa_idx_w.handle + (b0 * dcfg.n_heads * 4) as u64;
                if dcfg.n_heads == 4 && dcfg.head_dim == 128 {
                    let iq_bf16 = self.scratch.x_bf16.handle + ((b0 - b_sparse_start) * 4 * 128 * 2) as u64;
                    self.launch_dsa_indexer_wmma_bf16(
                        iq_bf16,
                        iw_ptr,
                        &cache.idx_k,
                        0,
                        sub_start as u32,
                        sub,
                        score_stride,
                        dcfg.topk,
                        w_scale,
                    )?;
                } else if let DevDsaBuf::Fp32(ref ik_buf) = cache.idx_k {
                    let mut iq = iq_ptr;
                    let mut iw = iw_ptr;
                    let mut ikc = ik_buf.handle;
                    let mut sc = self.scratch.dsa_scores.handle;
                    let mut sp = sub_start as u32;
                    let mut sb = sub as u32;
                    let mut ss = score_stride as u32;
                    let mut tk = dcfg.topk as u32;
                    let mut nh = dcfg.n_heads as u32;
                    let mut hd = dcfg.head_dim as u32;
                    let mut ws = w_scale;
                    let mut args = [
                        ptr_arg(&mut iq),
                        ptr_arg(&mut iw),
                        ptr_arg(&mut ikc),
                        ptr_arg(&mut sc),
                        u32_arg(&mut sp),
                        u32_arg(&mut sb),
                        u32_arg(&mut ss),
                        u32_arg(&mut tk),
                        u32_arg(&mut nh),
                        u32_arg(&mut hd),
                        f32_arg(&mut ws),
                    ];
                    // SAFETY: `sub * score_stride <= dsa_scores_cap` and `max_sl <= max_seq`.
                    unsafe {
                        self.k.dsa_indexer_scores_batch.launch(
                            ((max_sl as u32).div_ceil(4), sb, 1),
                            (128, 1, 1),
                            &mut args,
                        )
                    }
                    .map_err(hip_err)?;
                }
                {
                    let mut sc = self.scratch.dsa_scores.handle;
                    let mut sel = self.scratch.dsa_selected.handle;
                    let mut sp = sub_start as u32;
                    let mut sb = sub as u32;
                    let mut ss = score_stride as u32;
                    let mut tk = dcfg.topk as u32;
                    let mut args = [
                        ptr_arg(&mut sc),
                        ptr_arg(&mut sel),
                        u32_arg(&mut sp),
                        u32_arg(&mut sb),
                        u32_arg(&mut ss),
                        u32_arg(&mut tk),
                    ];
                    // SAFETY: `sub <= 64`, `dsa_selected` holds `64 * topk`, `dsa_scores` holds `sub * score_stride`.
                    unsafe { self.k.dsa_select_topk_batch.launch((sb, 1, 1), (256, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
                self.launch_dsa_mqa_shared(
                    q_ptr + (b0 * q_dim * 4) as u64,
                    cache,
                    self.scratch.dsa_selected.handle,
                    self.scratch.dsa_ctx.handle + (b0 * q_dim * 4) as u64,
                    sub_start,
                    sub,
                    dcfg.topk,
                )?;
                b0 += sub;
            }
        } else {
            let w_scale = (dcfg.head_dim as f32).powf(-0.5) * (dcfg.n_heads as f32).powf(-0.5);
            for b in 0..batch {
                let seq_len = start_pos + b + 1;
                let n_sel = seq_len.min(dcfg.topk);
                if seq_len > dcfg.topk {
                    let iq_ptr = self.scratch.dsa_idx_q.handle + (b * dcfg.q_dim() * 4) as u64;
                    let iw_ptr = self.scratch.dsa_idx_w.handle + (b * dcfg.n_heads * 4) as u64;
                    if dcfg.n_heads == 4 && dcfg.head_dim == 128 {
                        self.launch_dsa_indexer_wmma(
                            iq_ptr,
                            iw_ptr,
                            &cache.idx_k,
                            0,
                            (start_pos + b) as u32,
                            1,
                            seq_len,
                            dcfg.topk,
                            w_scale,
                        )?;
                    } else if let DevDsaBuf::Fp32(ref ik_buf) = cache.idx_k {
                        let mut iq = iq_ptr;
                        let mut iw = iw_ptr;
                        let mut ikc = ik_buf.handle;
                        let mut sc = self.scratch.dsa_scores.handle;
                        let mut sl = seq_len as u32;
                        let mut nh = dcfg.n_heads as u32;
                        let mut hd = dcfg.head_dim as u32;
                        let mut ws = w_scale;
                        let mut args = [
                            ptr_arg(&mut iq),
                            ptr_arg(&mut iw),
                            ptr_arg(&mut ikc),
                            ptr_arg(&mut sc),
                            u32_arg(&mut sl),
                            u32_arg(&mut nh),
                            u32_arg(&mut hd),
                            f32_arg(&mut ws),
                        ];
                        // SAFETY: per-token indexer slices lie inside `[MAX_GPU_BATCH, ...]` scratch buffers.
                        unsafe { self.k.dsa_indexer_scores.launch((sl.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }
                            .map_err(hip_err)?;
                    }
                }
                {
                    let mut sc = self.scratch.dsa_scores.handle;
                    let mut sel = self.scratch.dsa_selected.handle;
                    let mut sl = seq_len as u32;
                    let mut tk = dcfg.topk as u32;
                    let mut args = [ptr_arg(&mut sc), ptr_arg(&mut sel), u32_arg(&mut sl), u32_arg(&mut tk)];
                    // SAFETY: `dsa_selected` holds at least `min(seq_len, topk)` u32s.
                    unsafe { self.k.dsa_select_topk.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
                }
                if matches!(cache.k, DevDsaBuf::Fp8 { .. }) {
                    let sel_ptr = if seq_len > dcfg.topk { self.scratch.dsa_selected.handle } else { 0 };
                    let mut q = q_ptr + (b * q_dim * 4) as u64;
                    let mut out = self.scratch.dsa_ctx.handle + (b * q_dim * 4) as u64;
                    let mut sel = sel_ptr;
                    let mut pp = 0u64;
                    let mut po = (start_pos + b) as u32;
                    let mut one = 1u32;
                    let mut tk = dcfg.topk as u32;
                    let mut nh = self.cfg.n_heads as u32;
                    if let (DevDsaBuf::Fp8 { q: kq, sc: ksc }, DevDsaBuf::Fp8 { q: vq, sc: vsc }) = (&cache.k, &cache.v)
                    {
                        let mut kq_p = kq.handle;
                        let mut ksc_p = ksc.handle;
                        let mut vq_p = vq.handle;
                        let mut vsc_p = vsc.handle;
                        let mut args = [
                            ptr_arg(&mut q),
                            ptr_arg(&mut kq_p),
                            ptr_arg(&mut ksc_p),
                            ptr_arg(&mut vq_p),
                            ptr_arg(&mut vsc_p),
                            ptr_arg(&mut sel),
                            ptr_arg(&mut pp),
                            u32_arg(&mut po),
                            ptr_arg(&mut out),
                            u32_arg(&mut one),
                            u32_arg(&mut tk),
                            u32_arg(&mut nh),
                        ];
                        // SAFETY: packed FP8 KV has `n_kv_heads == 1, head_dim == 256`; `out` slice lies inside `dsa_ctx`.
                        unsafe { self.k.dsa_sparse_mqa_dpos_fp8.launch((nh, 1, 1), (256, 1, 1), &mut args) }
                            .map_err(hip_err)?;
                    }
                } else if let (DevDsaBuf::Fp32(ref kc_buf), DevDsaBuf::Fp32(ref vc_buf)) = (&cache.k, &cache.v) {
                    let mut q = q_ptr + (b * q_dim * 4) as u64;
                    let mut kc = kc_buf.handle;
                    let mut vc = vc_buf.handle;
                    let mut sel = self.scratch.dsa_selected.handle;
                    let mut out = self.scratch.dsa_ctx.handle + (b * q_dim * 4) as u64;
                    let mut ns = n_sel as u32;
                    let mut nh = self.cfg.n_heads as u32;
                    let mut nkv = self.cfg.n_kv_heads as u32;
                    let mut hd = self.cfg.head_dim as u32;
                    let mut args = [
                        ptr_arg(&mut q),
                        ptr_arg(&mut kc),
                        ptr_arg(&mut vc),
                        ptr_arg(&mut sel),
                        ptr_arg(&mut out),
                        u32_arg(&mut ns),
                        u32_arg(&mut nh),
                        u32_arg(&mut nkv),
                        u32_arg(&mut hd),
                    ];
                    // SAFETY: all selected indices lie in `0..seq_len <= max_seq` and per-token q/out slices fit scratch.
                    unsafe { self.k.sparse_mqa.launch((nh, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
                }
            }
        }

        self.launch_matmul_bf16_ptr(wo, self.scratch.dsa_ctx.handle, out_ptr, d, q_dim, batch, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dsa_core_dpos(
        &self,
        attn_in_ptr: u64,
        attn_in_bf16_ptr: u64,
        w_qkvk: &DevLinear,
        wo: &DevLinear,
        q_input_norm_w: &Buffer,
        q_input_norm_b: &Buffer,
        k_norm_w: &Buffer,
        k_norm_b: &Buffer,
        idx_wq_b: &DevLinear,
        idx_weights_proj: &DevLinear,
        dcfg: &dluth_model::nemochonk::NemoChonkDsaConfig,
        cache: &DevDsaCache,
        pos_ptr: u64,
        pos_offset: u32,
        batch: usize,
        sparse_gt_topk: bool,
        out_ptr: u64,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let q_dim = self.cfg.attn_q_dim();
        let kv_dim = self.cfg.attn_kv_dim();
        let nb = batch as u32;
        let total_rows = q_dim + 2 * kv_dim + dcfg.head_dim;

        let (qkvk_in, qkvk_bf16) = if attn_in_bf16_ptr != 0 { (attn_in_bf16_ptr, true) } else { (attn_in_ptr, false) };
        self.launch_matmul_bf16_ex(
            w_qkvk,
            qkvk_in,
            qkvk_bf16,
            self.scratch.fused_out.handle,
            false,
            total_rows,
            d,
            batch,
            false,
        )?;

        let (q_ptr, k_ptr, v_ptr, idx_k_raw_ptr) = if batch == 1 {
            let base = self.scratch.fused_out.handle;
            let q = base;
            let k = q + (q_dim * 4) as u64;
            let v = k + (kv_dim * 4) as u64;
            let ik = v + (kv_dim * 4) as u64;
            (q, k, v, ik)
        } else {
            self.launch_deinterleave_6(
                batch,
                [
                    (self.scratch.dsa_q.handle, q_dim),
                    (self.scratch.dsa_k.handle, kv_dim),
                    (self.scratch.dsa_v.handle, kv_dim),
                    (self.scratch.dsa_idx_k_raw.handle, dcfg.head_dim),
                    (0, 0),
                    (0, 0),
                ],
            )?;
            (
                self.scratch.dsa_q.handle,
                self.scratch.dsa_k.handle,
                self.scratch.dsa_v.handle,
                self.scratch.dsa_idx_k_raw.handle,
            )
        };

        self.launch_dsa_buf_write(k_ptr, &cache.k, pos_ptr, pos_offset, batch, kv_dim, dcfg.fp8_kv_cache, 0.0)?;
        self.launch_dsa_buf_write(v_ptr, &cache.v, pos_ptr, pos_offset, batch, kv_dim, dcfg.fp8_kv_cache, 0.0)?;

        self.launch_layernorm_batch(
            idx_k_raw_ptr,
            k_norm_w,
            k_norm_b,
            self.scratch.dsa_idx_k.handle,
            batch,
            dcfg.head_dim,
            dcfg.norm_eps,
        )?;
        self.launch_dsa_buf_write(
            self.scratch.dsa_idx_k.handle,
            &cache.idx_k,
            pos_ptr,
            pos_offset,
            batch,
            dcfg.head_dim,
            dcfg.fp8_indexer,
            INDEXER_AMAX_FLOOR,
        )?;

        let sel_ptr = if sparse_gt_topk {
            self.launch_layernorm_batch(
                attn_in_ptr,
                q_input_norm_w,
                q_input_norm_b,
                self.scratch.dsa_q_in_ln.handle,
                batch,
                d,
                dcfg.norm_eps,
            )?;
            self.launch_matmul_bf16_ptr(
                idx_wq_b,
                self.scratch.dsa_q_in_ln.handle,
                self.scratch.dsa_idx_q.handle,
                dcfg.q_dim(),
                d,
                batch,
                false,
            )?;
            if dcfg.fp8_indexer && dcfg.head_dim.is_multiple_of(FP8_CACHE_GROUP) {
                self.launch_fp8_roundtrip_128(
                    self.scratch.dsa_idx_q.handle,
                    self.scratch.dsa_idx_q.handle,
                    batch * dcfg.q_dim(),
                    INDEXER_AMAX_FLOOR,
                )?;
            }
            self.launch_matmul_bf16_ptr(
                idx_weights_proj,
                attn_in_ptr,
                self.scratch.dsa_idx_w.handle,
                dcfg.n_heads,
                d,
                batch,
                false,
            )?;
            let w_scale = (dcfg.head_dim as f32).powf(-0.5) * (dcfg.n_heads as f32).powf(-0.5);
            self.launch_dsa_indexer_wmma(
                self.scratch.dsa_idx_q.handle,
                self.scratch.dsa_idx_w.handle,
                &cache.idx_k,
                pos_ptr,
                pos_offset,
                batch,
                self.max_seq,
                dcfg.topk,
                w_scale,
            )?;
            {
                let mut sc = self.scratch.dsa_scores.handle;
                let mut s1_sc = self.scratch.dsa_topk_s1_scores.handle;
                let mut s1_idx = self.scratch.dsa_topk_s1_indices.handle;
                let mut sel = self.scratch.dsa_selected.handle;
                let mut pp = pos_ptr;
                let mut po = pos_offset;
                let mut b = nb;
                let mut ss = self.max_seq as u32;
                let mut tk = dcfg.topk as u32;
                let mut a1 = [
                    ptr_arg(&mut sc),
                    ptr_arg(&mut s1_sc),
                    ptr_arg(&mut s1_idx),
                    ptr_arg(&mut sel),
                    ptr_arg(&mut pp),
                    u32_arg(&mut po),
                    u32_arg(&mut b),
                    u32_arg(&mut ss),
                    u32_arg(&mut tk),
                ];
                // SAFETY: `dsa_scores` holds `batch * max_seq` f32s; stage-1 scratch holds `batch * 8 * topk`.
                unsafe { self.k.dsa_select_topk_dpos_s1.launch((8, nb, 1), (256, 1, 1), &mut a1) }.map_err(hip_err)?;
                let mut a2 = [
                    ptr_arg(&mut s1_sc),
                    ptr_arg(&mut s1_idx),
                    ptr_arg(&mut sel),
                    ptr_arg(&mut pp),
                    u32_arg(&mut po),
                    u32_arg(&mut b),
                    u32_arg(&mut tk),
                ];
                // SAFETY: stage-1 scratch holds `batch * 8 * topk` candidates; `dsa_selected` holds `64 * topk`.
                unsafe { self.k.dsa_select_topk_dpos.launch((nb, 1, 1), (256, 1, 1), &mut a2) }.map_err(hip_err)?;
            }
            self.scratch.dsa_selected.handle
        } else {
            0
        };

        self.launch_dsa_mqa_dpos(q_ptr, cache, sel_ptr, pos_ptr, pos_offset, batch, dcfg.topk)?;
        self.launch_matmul_bf16_ptr(wo, self.scratch.dsa_ctx.handle, out_ptr, d, q_dim, batch, false)
    }

    fn run_dense_ffn_batch_body(&self, ffn: &DenseFfnDevWeights, batch: usize) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let h = self.cfg.hidden_dim;
        let in_bf16 = self.uses_wmma_bf16(&ffn.w1, d, batch);
        let in_ptr = if in_bf16 { self.scratch.x_bf16.handle } else { self.scratch.ffn_in.handle };
        let mid_bf16 = self.uses_wmma_bf16_128(&ffn.w1, h, d, batch) && self.uses_wmma_bf16(&ffn.w2, h, batch);
        let mid_rot = mid_bf16 && ffn.w2.k_rotated();
        self.launch_matmul_bf16_ex_rot(
            &ffn.w1,
            in_ptr,
            in_bf16,
            false,
            self.scratch.dense_mid.handle,
            mid_bf16,
            mid_rot,
            h,
            d,
            batch,
            true,
        )?;
        self.launch_matmul_bf16_ex_rot(
            &ffn.w2,
            self.scratch.dense_mid.handle,
            mid_bf16,
            mid_rot,
            self.scratch.update.handle,
            false,
            false,
            d,
            h,
            batch,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_core_batch(
        &self,
        ffn_in_ptr: u64,
        ffn_in_is_bf16: bool,
        shortcut_in_ptr: u64,
        shortcut_in_is_bf16: bool,
        shared_w1: &DevLinear,
        shared_w2: &DevLinear,
        w_gate_down: &DevLinear,
        router_biases: &Buffer,
        latent_norm: &Buffer,
        up_proj: &DevLinear,
        experts: &DevExperts,
        batch: usize,
        shared_out_ptr: u64,
        routed_out_ptr: u64,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let m = &self.cfg.moe;
        let top_k = m.num_experts_per_tok as u32;
        let nb = batch as u32;

        let shared_mid_bf16 = self.uses_wmma_bf16_128(shared_w1, m.expert_hidden_dim, d, batch)
            && self.uses_wmma_bf16(shared_w2, m.expert_hidden_dim, batch);
        let shared_mid_rot = shared_mid_bf16 && shared_w2.k_rotated();
        self.launch_matmul_bf16_ex_rot(
            shared_w1,
            ffn_in_ptr,
            ffn_in_is_bf16,
            false,
            self.scratch.shared_mid.handle,
            shared_mid_bf16,
            shared_mid_rot,
            m.expert_hidden_dim,
            d,
            batch,
            true,
        )?;
        self.launch_matmul_bf16_ex_rot(
            shared_w2,
            self.scratch.shared_mid.handle,
            shared_mid_bf16,
            shared_mid_rot,
            shared_out_ptr,
            false,
            false,
            d,
            m.expert_hidden_dim,
            batch,
            false,
        )?;

        let gd_rows = m.num_experts + m.expert_latent_dim;
        self.launch_matmul_bf16_ex(
            w_gate_down,
            shortcut_in_ptr,
            shortcut_in_is_bf16,
            self.scratch.fused_out.handle,
            false,
            gd_rows,
            d,
            batch,
            false,
        )?;
        let mxfp4_strided = batch >= 2
            && m.num_experts <= 512
            && m.num_experts.is_multiple_of(4)
            && gd_rows <= 0xFFFF
            && m.expert_latent_dim.is_multiple_of(8)
            && matches!(experts, DevExperts::Mxfp4 { .. });
        let (router_ptr, router_ne_packed, latent_ptr, latent_stride) = if batch == 1 {
            let base = self.scratch.fused_out.handle;
            (base, m.num_experts as u32, base + (m.num_experts * 4) as u64, 0u32)
        } else if mxfp4_strided {
            let base = self.scratch.fused_out.handle;
            (base, (m.num_experts as u32) | ((gd_rows as u32) << 16), base + (m.num_experts * 4) as u64, gd_rows as u32)
        } else {
            self.launch_deinterleave_6(
                batch,
                [
                    (self.scratch.router_logits.handle, m.num_experts),
                    (self.scratch.latent.handle, m.expert_latent_dim),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ],
            )?;
            (self.scratch.router_logits.handle, m.num_experts as u32, self.scratch.latent.handle, 0u32)
        };
        {
            let mut rl = router_ptr;
            let mut rb = router_biases.handle;
            let mut ids = self.scratch.topk_ids.handle;
            let mut ws = self.scratch.topk_weights.handle;
            let mut b = nb;
            let mut ne = router_ne_packed;
            let mut tk = top_k;
            let mut rs = m.routed_scale;
            let mut args = [
                ptr_arg(&mut rl),
                ptr_arg(&mut rb),
                ptr_arg(&mut ids),
                ptr_arg(&mut ws),
                u32_arg(&mut b),
                u32_arg(&mut ne),
                u32_arg(&mut tk),
                f32_arg(&mut rs),
            ];
            // SAFETY: router scratch buffers were allocated for `MAX_GPU_BATCH >= batch`.
            unsafe { self.k.sigmoid_route_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        match experts {
            DevExperts::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales, w2_k_rotated } => {
                if batch >= 2 && m.num_experts <= 512 {
                    let use_moe_wmma =
                        batch >= 48 && m.expert_latent_dim.is_multiple_of(64) && m.expert_hidden_dim.is_multiple_of(64);
                    let tile_m_usize = if !use_moe_wmma {
                        0usize
                    } else if batch >= 2560 {
                        128usize
                    } else if batch >= 1280 {
                        64usize
                    } else {
                        32usize
                    };
                    let w1_out_rot = *w2_k_rotated && use_moe_wmma && tile_m_usize == 128;
                    // Group slots by expert on GPU and (for WMMA prefill) build a flat load-balanced
                    // `(tile_eid, tile_start, tile_count)` worklist of up to `tile_m` tokens per tile.
                    {
                        let mut ids = self.scratch.topk_ids.handle;
                        let mut off = self.scratch.moe_offsets.handle;
                        let mut ss = self.scratch.moe_sorted_slots.handle;
                        let mut act = self.scratch.moe_active_experts.handle;
                        let mut n_act = self.scratch.moe_n_active.handle;
                        let mut teid = self.scratch.moe_tile_eid.handle;
                        let mut tstart = self.scratch.moe_tile_start.handle;
                        let mut tcnt = self.scratch.moe_tile_count.handle;
                        let mut nt = self.scratch.moe_n_tiles.handle;
                        let mut total_slots = (batch * m.num_experts_per_tok) as u32;
                        let mut ne = m.num_experts as u32;
                        let mut tile_m = tile_m_usize as u32;
                        let mut args = [
                            ptr_arg(&mut ids),
                            ptr_arg(&mut off),
                            ptr_arg(&mut ss),
                            ptr_arg(&mut act),
                            ptr_arg(&mut n_act),
                            ptr_arg(&mut teid),
                            ptr_arg(&mut tstart),
                            ptr_arg(&mut tcnt),
                            ptr_arg(&mut nt),
                            u32_arg(&mut total_slots),
                            u32_arg(&mut ne),
                            u32_arg(&mut tile_m),
                        ];
                        // SAFETY: `num_experts <= 512`; tile buffers hold `min(total_slots, num_experts) + total_slots/32 + 1`.
                        unsafe { self.k.moe_group_slots.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
                    }
                    let total_slots = batch * m.num_experts_per_tok;
                    let ne_grid = total_slots.min(m.num_experts) as u32;
                    let max_tiles = total_slots
                        .checked_div(tile_m_usize)
                        .map_or(0u32, |q| (total_slots.min(m.num_experts) + q) as u32);
                    let pick_moe_wmma = |rows: u32| -> (&Kernel<'_>, u32, u32) {
                        match tile_m_usize {
                            128 if rows >= 256 => (&self.k.moe_mxfp4_grouped_wmma_m128_n256, 256, 512),
                            128 => (&self.k.moe_mxfp4_grouped_wmma_m128, 128, 256),
                            64 => (&self.k.moe_mxfp4_grouped_wmma_m64, 128, 256),
                            _ => (&self.k.moe_mxfp4_grouped_wmma, 128, 256),
                        }
                    };
                    if use_moe_wmma {
                        if latent_stride != 0 {
                            let mut s_p = latent_ptr;
                            let mut d_p = self.scratch.x_bf16.handle;
                            let mut nb_u = batch as u32;
                            let mut c_u = m.expert_latent_dim as u32;
                            let mut st_u = latent_stride;
                            let mut args = [
                                ptr_arg(&mut s_p),
                                ptr_arg(&mut d_p),
                                u32_arg(&mut nb_u),
                                u32_arg(&mut c_u),
                                u32_arg(&mut st_u),
                            ];
                            let total_v8 = (batch * (m.expert_latent_dim / 8)) as u32;
                            // SAFETY: `latent_ptr` sits inside `fused_out` with stride `latent_stride` and `cols % 8 == 0`.
                            unsafe {
                                self.k.f32_to_bf16_strided.launch(
                                    (total_v8.div_ceil(256), 1, 1),
                                    (256, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(hip_err)?;
                        } else {
                            self.launch_f32_to_bf16(
                                latent_ptr,
                                self.scratch.x_bf16.handle,
                                batch * m.expert_latent_dim,
                            )?;
                        }
                    }
                    {
                        let mut c = w1_codes.handle;
                        let mut s = w1_scales.handle;
                        let mut x = if use_moe_wmma { self.scratch.x_bf16.handle } else { latent_ptr };
                        let mut out = self.scratch.exp_mid.handle;
                        let mut rows = m.expert_hidden_dim as u32;
                        let mut cols = m.expert_latent_dim as u32;
                        let mut tk = top_k;
                        let mut per_slot = if use_moe_wmma { 0u32 } else { latent_stride << 16 };
                        let mut relu2 = 1u32;
                        let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                        if use_moe_wmma {
                            let mut teid = self.scratch.moe_tile_eid.handle;
                            let mut tstart = self.scratch.moe_tile_start.handle;
                            let mut tcnt = self.scratch.moe_tile_count.handle;
                            let mut nt = self.scratch.moe_n_tiles.handle;
                            let mut ss = self.scratch.moe_sorted_slots.handle;
                            let mut out_bf16 = if w1_out_rot { 2u32 } else { 1u32 };
                            let mut args = [
                                ptr_arg(&mut c),
                                ptr_arg(&mut s),
                                ptr_arg(&mut teid),
                                ptr_arg(&mut tstart),
                                ptr_arg(&mut tcnt),
                                ptr_arg(&mut nt),
                                ptr_arg(&mut ss),
                                ptr_arg(&mut x),
                                ptr_arg(&mut out),
                                u32_arg(&mut rows),
                                u32_arg(&mut cols),
                                u32_arg(&mut tk),
                                u32_arg(&mut per_slot),
                                u32_arg(&mut relu2),
                                f32_arg(&mut clamp),
                                u32_arg(&mut out_bf16),
                            ];
                            let (k_w1, bn, threads) = pick_moe_wmma(rows);
                            // SAFETY: `cols % 64 == 0`, `*n_tiles <= max_tiles`, `x_bf16` holds `batch * cols` BF16s, `exp_mid` holds `total_slots * rows` BF16s.
                            unsafe { k_w1.launch((rows.div_ceil(bn), max_tiles, 1), (threads, 1, 1), &mut args) }
                                .map_err(hip_err)?;
                        } else {
                            let mut act = self.scratch.moe_active_experts.handle;
                            let mut n_act = self.scratch.moe_n_active.handle;
                            let mut off = self.scratch.moe_offsets.handle;
                            let mut ss = self.scratch.moe_sorted_slots.handle;
                            let mut args = [
                                ptr_arg(&mut c),
                                ptr_arg(&mut s),
                                ptr_arg(&mut act),
                                ptr_arg(&mut n_act),
                                ptr_arg(&mut off),
                                ptr_arg(&mut ss),
                                ptr_arg(&mut x),
                                ptr_arg(&mut out),
                                u32_arg(&mut rows),
                                u32_arg(&mut cols),
                                u32_arg(&mut tk),
                                u32_arg(&mut per_slot),
                                u32_arg(&mut relu2),
                                f32_arg(&mut clamp),
                            ];
                            if m.expert_latent_dim < 2048 && m.expert_latent_dim.is_multiple_of(256) {
                                // SAFETY: active experts list has at most `min(batch * top_k, num_experts)` entries.
                                unsafe {
                                    self.k.moe_mxfp4_grouped_8l.launch(
                                        (rows.div_ceil(16), ne_grid, 1),
                                        (128, 1, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(hip_err)?;
                            } else {
                                // SAFETY: active experts list has at most `min(batch * top_k, num_experts)` entries.
                                unsafe {
                                    self.k.moe_mxfp4_grouped.launch(
                                        (rows.div_ceil(4), ne_grid, 1),
                                        (128, 1, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(hip_err)?;
                            }
                        }
                    }
                    {
                        let mut c = w2_codes.handle;
                        let mut s = w2_scales.handle;
                        let mut x = self.scratch.exp_mid.handle;
                        let mut out = self.scratch.exp_out.handle;
                        let mut rows = m.expert_latent_dim as u32;
                        let mut cols = m.expert_hidden_dim as u32;
                        let mut tk = top_k;
                        let mut per_slot = 1u32 | (u32::from(w1_out_rot) << 1) | (u32::from(*w2_k_rotated) << 2);
                        let mut relu2 = 0u32;
                        let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                        if use_moe_wmma {
                            let mut teid = self.scratch.moe_tile_eid.handle;
                            let mut tstart = self.scratch.moe_tile_start.handle;
                            let mut tcnt = self.scratch.moe_tile_count.handle;
                            let mut nt = self.scratch.moe_n_tiles.handle;
                            let mut ss = self.scratch.moe_sorted_slots.handle;
                            let mut out_bf16 = 0u32;
                            let mut args = [
                                ptr_arg(&mut c),
                                ptr_arg(&mut s),
                                ptr_arg(&mut teid),
                                ptr_arg(&mut tstart),
                                ptr_arg(&mut tcnt),
                                ptr_arg(&mut nt),
                                ptr_arg(&mut ss),
                                ptr_arg(&mut x),
                                ptr_arg(&mut out),
                                u32_arg(&mut rows),
                                u32_arg(&mut cols),
                                u32_arg(&mut tk),
                                u32_arg(&mut per_slot),
                                u32_arg(&mut relu2),
                                f32_arg(&mut clamp),
                                u32_arg(&mut out_bf16),
                            ];
                            let (k_w2, bn, threads) = pick_moe_wmma(rows);
                            // SAFETY: `cols % 64 == 0`, `exp_mid` holds `total_slots * cols` BF16s from `w1`, `exp_out` holds `total_slots * rows` f32s.
                            unsafe { k_w2.launch((rows.div_ceil(bn), max_tiles, 1), (threads, 1, 1), &mut args) }
                                .map_err(hip_err)?;
                        } else {
                            let mut act = self.scratch.moe_active_experts.handle;
                            let mut n_act = self.scratch.moe_n_active.handle;
                            let mut off = self.scratch.moe_offsets.handle;
                            let mut ss = self.scratch.moe_sorted_slots.handle;
                            let mut args = [
                                ptr_arg(&mut c),
                                ptr_arg(&mut s),
                                ptr_arg(&mut act),
                                ptr_arg(&mut n_act),
                                ptr_arg(&mut off),
                                ptr_arg(&mut ss),
                                ptr_arg(&mut x),
                                ptr_arg(&mut out),
                                u32_arg(&mut rows),
                                u32_arg(&mut cols),
                                u32_arg(&mut tk),
                                u32_arg(&mut per_slot),
                                u32_arg(&mut relu2),
                                f32_arg(&mut clamp),
                            ];
                            if m.expert_hidden_dim < 2048 && m.expert_hidden_dim.is_multiple_of(256) {
                                // SAFETY: `exp_mid` and `exp_out` hold `batch * top_k` slots.
                                unsafe {
                                    self.k.moe_mxfp4_grouped_8l.launch(
                                        (rows.div_ceil(16), ne_grid, 1),
                                        (128, 1, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(hip_err)?;
                            } else {
                                // SAFETY: `exp_mid` and `exp_out` hold `batch * top_k` slots.
                                unsafe {
                                    self.k.moe_mxfp4_grouped.launch(
                                        (rows.div_ceil(4), ne_grid, 1),
                                        (128, 1, 1),
                                        &mut args,
                                    )
                                }
                                .map_err(hip_err)?;
                            }
                        }
                    }
                } else {
                    {
                        let mut c = w1_codes.handle;
                        let mut s = w1_scales.handle;
                        let mut ids = self.scratch.topk_ids.handle;
                        let mut x = latent_ptr;
                        let mut out = self.scratch.exp_mid.handle;
                        let mut rows = m.expert_hidden_dim as u32;
                        let mut cols = m.expert_latent_dim as u32;
                        let mut tk = top_k;
                        let mut per_slot = 0u32;
                        let mut relu2 = 1u32;
                        let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                        if batch == 1 {
                            let mut args = [
                                ptr_arg(&mut c),
                                ptr_arg(&mut s),
                                ptr_arg(&mut ids),
                                ptr_arg(&mut x),
                                ptr_arg(&mut out),
                                u32_arg(&mut rows),
                                u32_arg(&mut cols),
                                u32_arg(&mut per_slot),
                                u32_arg(&mut relu2),
                                f32_arg(&mut clamp),
                            ];
                            // SAFETY: stacked expert tables cover `0..num_experts` and scratch holds `top_k`.
                            unsafe {
                                self.k.moe_mxfp4_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args)
                            }
                            .map_err(hip_err)?;
                        } else {
                            let mut args = [
                                ptr_arg(&mut c),
                                ptr_arg(&mut s),
                                ptr_arg(&mut ids),
                                ptr_arg(&mut x),
                                ptr_arg(&mut out),
                                u32_arg(&mut rows),
                                u32_arg(&mut cols),
                                u32_arg(&mut tk),
                                u32_arg(&mut per_slot),
                                u32_arg(&mut relu2),
                                f32_arg(&mut clamp),
                            ];
                            // SAFETY: stacked expert tables cover `0..num_experts` and scratch buffers hold `batch * top_k`.
                            unsafe {
                                self.k.moe_mxfp4_matvec_batch.launch(
                                    (rows.div_ceil(4), top_k, nb),
                                    (128, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(hip_err)?;
                        }
                    }
                    {
                        let mut c = w2_codes.handle;
                        let mut s = w2_scales.handle;
                        let mut ids = self.scratch.topk_ids.handle;
                        let mut x = self.scratch.exp_mid.handle;
                        let mut out = self.scratch.exp_out.handle;
                        let mut rows = m.expert_latent_dim as u32;
                        let mut cols = m.expert_hidden_dim as u32;
                        let mut tk = top_k;
                        let mut per_slot = 1u32 | (u32::from(*w2_k_rotated) << 2);
                        let mut relu2 = 0u32;
                        let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                        if batch == 1 {
                            let mut args = [
                                ptr_arg(&mut c),
                                ptr_arg(&mut s),
                                ptr_arg(&mut ids),
                                ptr_arg(&mut x),
                                ptr_arg(&mut out),
                                u32_arg(&mut rows),
                                u32_arg(&mut cols),
                                u32_arg(&mut per_slot),
                                u32_arg(&mut relu2),
                                f32_arg(&mut clamp),
                            ];
                            // SAFETY: `exp_mid` and `exp_out` hold `top_k` slots.
                            unsafe {
                                self.k.moe_mxfp4_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args)
                            }
                            .map_err(hip_err)?;
                        } else {
                            let mut args = [
                                ptr_arg(&mut c),
                                ptr_arg(&mut s),
                                ptr_arg(&mut ids),
                                ptr_arg(&mut x),
                                ptr_arg(&mut out),
                                u32_arg(&mut rows),
                                u32_arg(&mut cols),
                                u32_arg(&mut tk),
                                u32_arg(&mut per_slot),
                                u32_arg(&mut relu2),
                                f32_arg(&mut clamp),
                            ];
                            // SAFETY: `exp_mid` and `exp_out` hold `batch * top_k` slots.
                            unsafe {
                                self.k.moe_mxfp4_matvec_batch.launch(
                                    (rows.div_ceil(4), top_k, nb),
                                    (128, 1, 1),
                                    &mut args,
                                )
                            }
                            .map_err(hip_err)?;
                        }
                    }
                }
            }
            DevExperts::Bf16 { w1, w2 } => {
                {
                    let mut w = w1.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = latent_ptr;
                    let mut out = self.scratch.exp_mid.handle;
                    let mut rows = m.expert_hidden_dim as u32;
                    let mut cols = m.expert_latent_dim as u32;
                    let mut tk = top_k;
                    let mut per_slot = 0u32;
                    let mut relu2 = 1u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut w),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut tk),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked BF16 expert table covers `0..num_experts` and scratch holds `batch * top_k`.
                    unsafe {
                        self.k.moe_bf16_matvec_batch.launch((rows.div_ceil(4), top_k, nb), (128, 1, 1), &mut args)
                    }
                    .map_err(hip_err)?;
                }
                {
                    let mut w = w2.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.exp_mid.handle;
                    let mut out = self.scratch.exp_out.handle;
                    let mut rows = m.expert_latent_dim as u32;
                    let mut cols = m.expert_hidden_dim as u32;
                    let mut tk = top_k;
                    let mut per_slot = 1u32;
                    let mut relu2 = 0u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut w),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut tk),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `exp_mid` and `exp_out` hold `batch * top_k` slots.
                    unsafe {
                        self.k.moe_bf16_matvec_batch.launch((rows.div_ceil(4), top_k, nb), (128, 1, 1), &mut args)
                    }
                    .map_err(hip_err)?;
                }
            }
        }

        let up_bf16 = self.uses_wmma_bf16(up_proj, m.expert_latent_dim, batch);
        {
            let mut so = self.scratch.exp_out.handle;
            let mut ws = self.scratch.topk_weights.handle;
            let mut nw = latent_norm.handle;
            let mut out = if up_bf16 { 0u64 } else { self.scratch.routed_latent.handle };
            let mut out_bf16 = if up_bf16 { self.scratch.x_bf16.handle } else { 0u64 };
            let mut b = nb;
            let mut tk = top_k;
            let mut ld = m.expert_latent_dim as u32;
            let mut eps = self.cfg.norm_eps;
            let mut args = [
                ptr_arg(&mut so),
                ptr_arg(&mut ws),
                ptr_arg(&mut nw),
                ptr_arg(&mut out),
                ptr_arg(&mut out_bf16),
                u32_arg(&mut b),
                u32_arg(&mut tk),
                u32_arg(&mut ld),
                f32_arg(&mut eps),
            ];
            // SAFETY: batched reduce buffers were allocated for `MAX_GPU_BATCH >= batch`.
            unsafe { self.k.moe_reduce_rmsnorm_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        let up_in_ptr = if up_bf16 { self.scratch.x_bf16.handle } else { self.scratch.routed_latent.handle };
        self.launch_matmul_bf16_ex(
            up_proj,
            up_in_ptr,
            up_bf16,
            routed_out_ptr,
            false,
            d,
            m.expert_latent_dim,
            batch,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_batch_inner(
        &self,
        mtp: &MtpDev,
        mtp_start_pos: usize,
        dpos: Option<(u64, u32, bool)>,
        tokens_ptr: u64,
        prev_h_ptr: u64,
        batch: usize,
        out_h_ptr: u64,
        want_last_logits: bool,
        use_draft_lm_head: bool,
    ) -> Result<(), ModelError> {
        if self.cfg.mtp.is_none() {
            return Err(ModelError::Format("checkpoint has no MTP head".into()));
        }
        if dpos.is_none() && mtp_start_pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "MTP batch ({} + {}) exceeds cache of {}",
                mtp_start_pos, batch, self.max_seq
            )));
        }
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let nb = batch as u32;

        // Fuse `[rmsnorm(emb[tok], norm_e), rmsnorm(prev_h, norm_h)]` -> `mtp.concat[batch, 2*d]`.
        {
            let mut emb = self.tok_embeddings.handle;
            let mut toks = tokens_ptr;
            let mut ph = prev_h_ptr;
            let mut ne = mtp.norm_e.handle;
            let mut nh = mtp.norm_h.handle;
            let mut out = mtp.concat.handle;
            let mut b = nb;
            let mut dim = d as u32;
            let mut e = eps;
            let mut args = [
                ptr_arg(&mut emb),
                ptr_arg(&mut toks),
                ptr_arg(&mut ph),
                ptr_arg(&mut ne),
                ptr_arg(&mut nh),
                ptr_arg(&mut out),
                u32_arg(&mut b),
                u32_arg(&mut dim),
                f32_arg(&mut e),
            ];
            // SAFETY: `tokens_ptr[batch]`, `prev_h_ptr[batch, dim]`, and `mtp.concat[batch, 2*dim]` are valid.
            unsafe { self.k.mtp_fuse_norm.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        // `mtp.residual[batch, d] = mtp_linear @ mtp.concat`.
        self.enqueue_mtp_after_fuse(mtp, mtp_start_pos, dpos, batch, out_h_ptr, want_last_logits, use_draft_lm_head)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_batch(
        &self,
        mtp: &MtpDev,
        mtp_start_pos: usize,
        tokens_ptr: u64,
        prev_h_ptr: u64,
        batch: usize,
        out_h_ptr: u64,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        self.enqueue_mtp_batch_inner(
            mtp,
            mtp_start_pos,
            None,
            tokens_ptr,
            prev_h_ptr,
            batch,
            out_h_ptr,
            want_last_logits,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_batch_f32(
        &self,
        mtp: &MtpDev,
        mtp_start_pos: usize,
        flat_embeds_ptr: u64,
        prev_h_ptr: u64,
        batch: usize,
        out_h_ptr: u64,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        if mtp_start_pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "MTP batch ({} + {}) exceeds cache of {}",
                mtp_start_pos, batch, self.max_seq
            )));
        }
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let nb = batch as u32;
        {
            let mut fe = flat_embeds_ptr;
            let mut ph = prev_h_ptr;
            let mut ne = mtp.norm_e.handle;
            let mut nh = mtp.norm_h.handle;
            let mut out = mtp.concat.handle;
            let mut b = nb;
            let mut dim = d as u32;
            let mut e = eps;
            let mut args = [
                ptr_arg(&mut fe),
                ptr_arg(&mut ph),
                ptr_arg(&mut ne),
                ptr_arg(&mut nh),
                ptr_arg(&mut out),
                u32_arg(&mut b),
                u32_arg(&mut dim),
                f32_arg(&mut e),
            ];
            // SAFETY: `flat_embeds_ptr[batch, dim]`, `prev_h_ptr[batch, dim]`, and `mtp.concat[batch, 2*dim]` are valid.
            unsafe { self.k.mtp_fuse_norm_f32.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }
        self.enqueue_mtp_after_fuse(mtp, mtp_start_pos, None, batch, out_h_ptr, want_last_logits, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_after_fuse(
        &self,
        mtp: &MtpDev,
        mtp_start_pos: usize,
        dpos: Option<(u64, u32, bool)>,
        batch: usize,
        out_h_ptr: u64,
        want_last_logits: bool,
        use_draft_lm_head: bool,
    ) -> Result<(), ModelError> {
        let mtp_cfg = self.cfg.mtp.ok_or_else(|| ModelError::Format("checkpoint has no MTP head".into()))?;
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        self.launch_matmul_bf16_ptr(&mtp.linear, mtp.concat.handle, mtp.residual.handle, d, 2 * d, batch, false)?;

        for (l_idx, layer) in mtp.layers.iter().enumerate() {
            self.launch_rmsnorm_batch_ptr(
                mtp.residual.handle,
                &layer.attn_norm,
                self.scratch.attn_in.handle,
                batch,
                d,
                eps,
            )?;
            self.launch_rmsnorm_batch_ptr(
                mtp.residual.handle,
                &layer.shortcut_norm,
                self.scratch.shortcut_in.handle,
                batch,
                d,
                eps,
            )?;

            if let Some((pos_ptr, pos_offset, sparse_gt_topk)) = dpos {
                self.run_dsa_core_dpos(
                    self.scratch.attn_in.handle,
                    0,
                    &layer.w_qkvk,
                    &layer.wo,
                    &layer.q_input_norm_w,
                    &layer.q_input_norm_b,
                    &layer.k_norm_w,
                    &layer.k_norm_b,
                    &layer.idx_wq_b,
                    &layer.idx_weights_proj,
                    &mtp_cfg.dsa,
                    &mtp.caches[l_idx],
                    pos_ptr,
                    pos_offset,
                    batch,
                    sparse_gt_topk,
                    self.scratch.update.handle,
                )?;
            } else {
                self.run_dsa_core_batch(
                    self.scratch.attn_in.handle,
                    0,
                    &layer.w_qkvk,
                    &layer.wo,
                    &layer.q_input_norm_w,
                    &layer.q_input_norm_b,
                    &layer.k_norm_w,
                    &layer.k_norm_b,
                    &layer.idx_wq_b,
                    &layer.idx_weights_proj,
                    &mtp_cfg.dsa,
                    &mtp.caches[l_idx],
                    mtp_start_pos,
                    batch,
                    self.scratch.update.handle,
                )?;
            }
            self.launch_add_inplace_ptr(mtp.residual.handle, self.scratch.update.handle, 0, batch * d)?;

            self.launch_rmsnorm_batch_ptr(
                mtp.residual.handle,
                &layer.ffn_norm,
                self.scratch.ffn_in.handle,
                batch,
                d,
                eps,
            )?;
            self.run_moe_core_batch(
                self.scratch.ffn_in.handle,
                false,
                self.scratch.shortcut_in.handle,
                false,
                &layer.shared_w1,
                &layer.shared_w2,
                &layer.w_gate_down,
                &layer.router_biases,
                &layer.latent_norm,
                &layer.up_proj,
                &layer.experts,
                batch,
                self.scratch.update.handle,
                self.scratch.extra_update.handle,
            )?;
            self.launch_add_inplace_ptr(
                mtp.residual.handle,
                self.scratch.update.handle,
                self.scratch.extra_update.handle,
                batch * d,
            )?;
        }

        if out_h_ptr != 0 {
            self.launch_rmsnorm_batch_ptr(mtp.residual.handle, &mtp.final_norm, out_h_ptr, batch, d, eps)?;
        }
        if want_last_logits {
            let last_h_ptr = out_h_ptr + ((batch - 1) * d * 4) as u64;
            let head = if use_draft_lm_head {
                mtp.lm_head_q4.as_ref().unwrap_or(&self.output_weight)
            } else {
                &self.output_weight
            };
            self.launch_matmul_bf16_ptr(
                head,
                last_h_ptr,
                self.scratch.logits.handle,
                self.cfg.vocab_size,
                d,
                1,
                false,
            )?;
        }
        Ok(())
    }

    fn enqueue_target_batch(
        &mut self,
        tokens: &[u32],
        save_gdp_snapshots: bool,
        want_all_logits: bool,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        let batch = tokens.len();
        if batch == 0 || batch > MAX_GPU_BATCH {
            return Err(ModelError::Format(format!("target batch {batch} must be in 1..={MAX_GPU_BATCH}")));
        }
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(ModelError::Format(format!("token id {tok} out of range 0..{}", self.cfg.vocab_size)));
            }
        }
        if self.pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds the cache of {}",
                self.pos + batch,
                self.max_seq
            )));
        }

        let start_pos = self.pos;
        let d = self.cfg.dim;
        self.upload_u32s(&self.scratch.token_ids, tokens)?;

        {
            let mut tbl = self.tok_embeddings.handle;
            let mut tids = self.scratch.token_ids.handle;
            let mut st = self.scratch.streams.handle;
            let mut nb = batch as u32;
            let mut ns = self.cfg.wide_residual.num_residuals as u32;
            let mut dim = d as u32;
            let mut args = [
                ptr_arg(&mut tbl),
                ptr_arg(&mut tids),
                ptr_arg(&mut st),
                u32_arg(&mut nb),
                u32_arg(&mut ns),
                u32_arg(&mut dim),
            ];
            // SAFETY: all token ids were checked `< vocab_size` and `streams` fits `MAX_GPU_BATCH`.
            unsafe { self.k.embed_broadcast_batch.launch((dim.div_ceil(256), nb, 1), (256, 1, 1), &mut args) }
                .map_err(hip_err)?;
        }

        self.enqueue_target_batch_from_streams(start_pos, batch, save_gdp_snapshots, want_all_logits, want_last_logits)
    }

    fn enqueue_target_batch_from_streams(
        &mut self,
        start_pos: usize,
        batch: usize,
        save_gdp_snapshots: bool,
        want_all_logits: bool,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let need_final_h = want_all_logits || want_last_logits || self.mtp.is_some();

        {
            let mut pending_write: Option<WideWriteSpec<'_>> = None;
            for blk in &self.blocks {
                let (read1, read2) = self.block_entry_reads(blk, batch);
                self.launch_wide_write_read_batch(pending_write.take(), Some(read1), read2, batch)?;
                match blk {
                    DevBlock::GdpOnly { gdp, gdp_slot } => {
                        self.run_gdp_batch_body(gdp, *gdp_slot, batch, save_gdp_snapshots)?;
                        pending_write =
                            Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &gdp.conn });
                    }
                    DevBlock::DsaOnly { dsa, dsa_slot } => {
                        let bf16_in =
                            if self.uses_wmma_bf16(&dsa.w_qkvk, d, batch) { self.scratch.x_bf16.handle } else { 0 };
                        self.run_dsa_core_batch(
                            self.scratch.attn_in.handle,
                            bf16_in,
                            &dsa.w_qkvk,
                            &dsa.wo,
                            &dsa.q_input_norm_w,
                            &dsa.q_input_norm_b,
                            &dsa.k_norm_w,
                            &dsa.k_norm_b,
                            &dsa.idx_wq_b,
                            &dsa.idx_weights_proj,
                            &self.cfg.dsa,
                            &self.dsa_caches[*dsa_slot],
                            start_pos,
                            batch,
                            self.scratch.update.handle,
                        )?;
                        pending_write =
                            Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &dsa.conn });
                    }
                    DevBlock::DenseFfn { ffn } => {
                        self.run_dense_ffn_batch_body(ffn, batch)?;
                        pending_write =
                            Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &ffn.conn });
                    }
                    DevBlock::GdpMoe { gdp, gdp_slot, moe } => {
                        self.run_gdp_batch_body(gdp, *gdp_slot, batch, save_gdp_snapshots)?;
                        let ffn_bf16 = self.uses_wmma_bf16(&moe.shared_w1, d, batch);
                        let sc_bf16 = self.uses_wmma_bf16(&moe.w_gate_down, d, batch);
                        self.launch_wide_write_read_batch(
                            Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &gdp.conn }),
                            Some(WideReadSpec {
                                read_logit: &moe.ffn_conn.read_logit,
                                norm_w: &moe.ffn_norm,
                                out_f32: if ffn_bf16 { 0 } else { self.scratch.ffn_in.handle },
                                out_bf16: if ffn_bf16 { self.scratch.x_bf16.handle } else { 0 },
                            }),
                            None,
                            batch,
                        )?;
                        let ffn_ptr = if ffn_bf16 { self.scratch.x_bf16.handle } else { self.scratch.ffn_in.handle };
                        self.run_moe_core_batch(
                            ffn_ptr,
                            ffn_bf16,
                            self.scratch.shortcut_in.handle,
                            sc_bf16,
                            &moe.shared_w1,
                            &moe.shared_w2,
                            &moe.w_gate_down,
                            &moe.router_biases,
                            &moe.latent_norm,
                            &moe.up_proj,
                            &moe.experts,
                            batch,
                            self.scratch.update.handle,
                            self.scratch.extra_update.handle,
                        )?;
                        pending_write = Some(WideWriteSpec {
                            update: &self.scratch.update,
                            extra: Some(&self.scratch.extra_update),
                            conn: &moe.ffn_conn,
                        });
                    }
                    DevBlock::DsaMoe { dsa, dsa_slot, moe } => {
                        let bf16_in =
                            if self.uses_wmma_bf16(&dsa.w_qkvk, d, batch) { self.scratch.x_bf16.handle } else { 0 };
                        self.run_dsa_core_batch(
                            self.scratch.attn_in.handle,
                            bf16_in,
                            &dsa.w_qkvk,
                            &dsa.wo,
                            &dsa.q_input_norm_w,
                            &dsa.q_input_norm_b,
                            &dsa.k_norm_w,
                            &dsa.k_norm_b,
                            &dsa.idx_wq_b,
                            &dsa.idx_weights_proj,
                            &self.cfg.dsa,
                            &self.dsa_caches[*dsa_slot],
                            start_pos,
                            batch,
                            self.scratch.update.handle,
                        )?;
                        let ffn_bf16 = self.uses_wmma_bf16(&moe.shared_w1, d, batch);
                        let sc_bf16 = self.uses_wmma_bf16(&moe.w_gate_down, d, batch);
                        self.launch_wide_write_read_batch(
                            Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &dsa.conn }),
                            Some(WideReadSpec {
                                read_logit: &moe.ffn_conn.read_logit,
                                norm_w: &moe.ffn_norm,
                                out_f32: if ffn_bf16 { 0 } else { self.scratch.ffn_in.handle },
                                out_bf16: if ffn_bf16 { self.scratch.x_bf16.handle } else { 0 },
                            }),
                            None,
                            batch,
                        )?;
                        let ffn_ptr = if ffn_bf16 { self.scratch.x_bf16.handle } else { self.scratch.ffn_in.handle };
                        self.run_moe_core_batch(
                            ffn_ptr,
                            ffn_bf16,
                            self.scratch.shortcut_in.handle,
                            sc_bf16,
                            &moe.shared_w1,
                            &moe.shared_w2,
                            &moe.w_gate_down,
                            &moe.router_biases,
                            &moe.latent_norm,
                            &moe.up_proj,
                            &moe.experts,
                            batch,
                            self.scratch.update.handle,
                            self.scratch.extra_update.handle,
                        )?;
                        pending_write = Some(WideWriteSpec {
                            update: &self.scratch.update,
                            extra: Some(&self.scratch.extra_update),
                            conn: &moe.ffn_conn,
                        });
                    }
                }
            }
            let final_read = need_final_h.then_some(WideReadSpec {
                read_logit: &self.wide_readout,
                norm_w: &self.final_norm,
                out_f32: self.scratch.final_h.handle,
                out_bf16: 0,
            });
            if pending_write.is_some() || final_read.is_some() {
                self.launch_wide_write_read_batch(pending_write, final_read, None, batch)?;
            }
        }

        self.pos += batch;
        if want_all_logits {
            self.launch_matmul_bf16_ptr(
                &self.output_weight,
                self.scratch.final_h.handle,
                self.scratch.logits_verify.handle,
                self.cfg.vocab_size,
                d,
                batch,
                false,
            )?;
        } else if want_last_logits {
            let last_h_ptr = self.scratch.final_h.handle + ((batch - 1) * d * 4) as u64;
            self.launch_matmul_bf16_ptr(
                &self.output_weight,
                last_h_ptr,
                self.scratch.logits.handle,
                self.cfg.vocab_size,
                d,
                1,
                false,
            )?;
        }
        Ok(())
    }

    fn enqueue_target_graph_body(
        &self,
        batch: usize,
        save_gdp_snapshots: bool,
        sparse_gt_topk: bool,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let nb = batch as u32;
        if save_gdp_snapshots {
            if let Some(mtp) = &self.mtp {
                self.dev
                    .copy_dto_d(&mtp.prev_target_hidden_verify, 0, &mtp.last_target_hidden, 0, d * 4)
                    .map_err(core_err)?;
            }
        }
        {
            let mut tbl = self.tok_embeddings.handle;
            let mut tids = self.scratch.token_ids.handle;
            let mut st = self.scratch.streams.handle;
            let mut b = nb;
            let mut ns = self.cfg.wide_residual.num_residuals as u32;
            let mut dim = d as u32;
            let mut args = [
                ptr_arg(&mut tbl),
                ptr_arg(&mut tids),
                ptr_arg(&mut st),
                u32_arg(&mut b),
                u32_arg(&mut ns),
                u32_arg(&mut dim),
            ];
            // SAFETY: `token_ids[batch]` were range-checked before launch and `streams` fits `MAX_GPU_BATCH`.
            unsafe { self.k.embed_broadcast_batch.launch((dim.div_ceil(256), b, 1), (256, 1, 1), &mut args) }
                .map_err(hip_err)?;
        }

        let pos_ptr = self.scratch.d_pos.handle;
        let mut pending_write: Option<WideWriteSpec<'_>> = None;
        for blk in &self.blocks {
            let (read1, read2) = self.block_entry_reads(blk, batch);
            self.launch_wide_write_read_batch(pending_write.take(), Some(read1), read2, batch)?;
            match blk {
                DevBlock::GdpOnly { gdp, gdp_slot } => {
                    self.run_gdp_batch_body(gdp, *gdp_slot, batch, save_gdp_snapshots)?;
                    pending_write = Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &gdp.conn });
                }
                DevBlock::DsaOnly { dsa, dsa_slot } => {
                    let bf16_in =
                        if self.uses_wmma_bf16(&dsa.w_qkvk, d, batch) { self.scratch.x_bf16.handle } else { 0 };
                    self.run_dsa_core_dpos(
                        self.scratch.attn_in.handle,
                        bf16_in,
                        &dsa.w_qkvk,
                        &dsa.wo,
                        &dsa.q_input_norm_w,
                        &dsa.q_input_norm_b,
                        &dsa.k_norm_w,
                        &dsa.k_norm_b,
                        &dsa.idx_wq_b,
                        &dsa.idx_weights_proj,
                        &self.cfg.dsa,
                        &self.dsa_caches[*dsa_slot],
                        pos_ptr,
                        0,
                        batch,
                        sparse_gt_topk,
                        self.scratch.update.handle,
                    )?;
                    pending_write = Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &dsa.conn });
                }
                DevBlock::DenseFfn { ffn } => {
                    self.run_dense_ffn_batch_body(ffn, batch)?;
                    pending_write = Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &ffn.conn });
                }
                DevBlock::GdpMoe { gdp, gdp_slot, moe } => {
                    self.run_gdp_batch_body(gdp, *gdp_slot, batch, save_gdp_snapshots)?;
                    let ffn_bf16 = self.uses_wmma_bf16(&moe.shared_w1, d, batch);
                    let sc_bf16 = self.uses_wmma_bf16(&moe.w_gate_down, d, batch);
                    self.launch_wide_write_read_batch(
                        Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &gdp.conn }),
                        Some(WideReadSpec {
                            read_logit: &moe.ffn_conn.read_logit,
                            norm_w: &moe.ffn_norm,
                            out_f32: if ffn_bf16 { 0 } else { self.scratch.ffn_in.handle },
                            out_bf16: if ffn_bf16 { self.scratch.x_bf16.handle } else { 0 },
                        }),
                        None,
                        batch,
                    )?;
                    let ffn_ptr = if ffn_bf16 { self.scratch.x_bf16.handle } else { self.scratch.ffn_in.handle };
                    self.run_moe_core_batch(
                        ffn_ptr,
                        ffn_bf16,
                        self.scratch.shortcut_in.handle,
                        sc_bf16,
                        &moe.shared_w1,
                        &moe.shared_w2,
                        &moe.w_gate_down,
                        &moe.router_biases,
                        &moe.latent_norm,
                        &moe.up_proj,
                        &moe.experts,
                        batch,
                        self.scratch.update.handle,
                        self.scratch.extra_update.handle,
                    )?;
                    pending_write = Some(WideWriteSpec {
                        update: &self.scratch.update,
                        extra: Some(&self.scratch.extra_update),
                        conn: &moe.ffn_conn,
                    });
                }
                DevBlock::DsaMoe { dsa, dsa_slot, moe } => {
                    let bf16_in =
                        if self.uses_wmma_bf16(&dsa.w_qkvk, d, batch) { self.scratch.x_bf16.handle } else { 0 };
                    self.run_dsa_core_dpos(
                        self.scratch.attn_in.handle,
                        bf16_in,
                        &dsa.w_qkvk,
                        &dsa.wo,
                        &dsa.q_input_norm_w,
                        &dsa.q_input_norm_b,
                        &dsa.k_norm_w,
                        &dsa.k_norm_b,
                        &dsa.idx_wq_b,
                        &dsa.idx_weights_proj,
                        &self.cfg.dsa,
                        &self.dsa_caches[*dsa_slot],
                        pos_ptr,
                        0,
                        batch,
                        sparse_gt_topk,
                        self.scratch.update.handle,
                    )?;
                    let ffn_bf16 = self.uses_wmma_bf16(&moe.shared_w1, d, batch);
                    let sc_bf16 = self.uses_wmma_bf16(&moe.w_gate_down, d, batch);
                    self.launch_wide_write_read_batch(
                        Some(WideWriteSpec { update: &self.scratch.update, extra: None, conn: &dsa.conn }),
                        Some(WideReadSpec {
                            read_logit: &moe.ffn_conn.read_logit,
                            norm_w: &moe.ffn_norm,
                            out_f32: if ffn_bf16 { 0 } else { self.scratch.ffn_in.handle },
                            out_bf16: if ffn_bf16 { self.scratch.x_bf16.handle } else { 0 },
                        }),
                        None,
                        batch,
                    )?;
                    let ffn_ptr = if ffn_bf16 { self.scratch.x_bf16.handle } else { self.scratch.ffn_in.handle };
                    self.run_moe_core_batch(
                        ffn_ptr,
                        ffn_bf16,
                        self.scratch.shortcut_in.handle,
                        sc_bf16,
                        &moe.shared_w1,
                        &moe.shared_w2,
                        &moe.w_gate_down,
                        &moe.router_biases,
                        &moe.latent_norm,
                        &moe.up_proj,
                        &moe.experts,
                        batch,
                        self.scratch.update.handle,
                        self.scratch.extra_update.handle,
                    )?;
                    pending_write = Some(WideWriteSpec {
                        update: &self.scratch.update,
                        extra: Some(&self.scratch.extra_update),
                        conn: &moe.ffn_conn,
                    });
                }
            }
        }

        self.launch_wide_write_read_batch(
            pending_write,
            Some(WideReadSpec {
                read_logit: &self.wide_readout,
                norm_w: &self.final_norm,
                out_f32: self.scratch.final_h.handle,
                out_bf16: 0,
            }),
            None,
            batch,
        )?;
        if save_gdp_snapshots {
            if let Some(mtp) = &self.mtp {
                self.dev
                    .copy_dto_d(&mtp.verify_hiddens, 0, &self.scratch.final_h, 0, batch * d * 4)
                    .map_err(core_err)?;
            }
            self.launch_matmul_bf16_ptr(
                &self.output_weight,
                self.scratch.final_h.handle,
                self.scratch.logits_verify.handle,
                self.cfg.vocab_size,
                d,
                batch,
                false,
            )?;
            self.launch_argmax_fast(self.scratch.logits_verify.handle, self.scratch.argmax_tok.handle, batch)?;
        } else {
            if let Some(mtp) = &self.mtp {
                self.dev.copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, 0, d * 4).map_err(core_err)?;
            }
            self.launch_matmul_bf16_ptr(
                &self.output_weight,
                self.scratch.final_h.handle,
                self.scratch.logits.handle,
                self.cfg.vocab_size,
                d,
                1,
                false,
            )?;
            self.launch_argmax_fast(self.scratch.logits.handle, self.scratch.argmax_tok.handle, 1)?;
        }
        Ok(())
    }

    pub fn step_greedy_target_only(&mut self, token: u32) -> Result<u32, ModelError> {
        self.pending_verify = None;
        self.mtp_slot0_synced = None;
        if (token as usize) >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("token id {token} out of range 0..{}", self.cfg.vocab_size)));
        }
        if self.pos >= self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds the cache of {}",
                self.pos + 1,
                self.max_seq
            )));
        }
        // Use captured HIP Graph across all context lengths (dense <= topk, or sparse > topk with WMMA indexer).
        let sparse_gt_topk = self.pos >= self.cfg.dsa.topk;
        let can_graph =
            !self.dev.timing() && (!sparse_gt_topk || (self.cfg.dsa.n_heads == 4 && self.cfg.dsa.head_dim == 128));
        if can_graph {
            self.upload_u32s(&self.scratch.token_ids, &[token])?;
            self.upload_u32s(&self.scratch.d_pos, &[self.pos as u32])?;
            let need_capture =
                if sparse_gt_topk { self.graph_decode_sparse.is_none() } else { self.graph_decode.is_none() };
            if need_capture {
                self.dev.begin_capture().map_err(hip_err)?;
                let body = self.enqueue_target_graph_body(1, false, sparse_gt_topk);
                let captured = self.dev.end_capture().map_err(hip_err);
                body?;
                if sparse_gt_topk {
                    self.graph_decode_sparse = Some(captured?);
                } else {
                    self.graph_decode = Some(captured?);
                }
            }
            let graph = if sparse_gt_topk {
                self.graph_decode_sparse.as_ref().expect("captured above")
            } else {
                self.graph_decode.as_ref().expect("captured above")
            };
            self.dev.launch_graph(graph).map_err(hip_err)?;
            self.pos += 1;
            let mut bytes = [0u8; 4];
            self.dev.download(&self.scratch.argmax_tok, &mut bytes).map_err(core_err)?;
            return Ok(u32::from_le_bytes(bytes));
        }

        self.enqueue_step(token, true)?;
        self.launch_argmax_fast(self.scratch.logits.handle, self.scratch.argmax_tok.handle, 1)?;
        let mut bytes = [0u8; 4];
        self.dev.download(&self.scratch.argmax_tok, &mut bytes).map_err(core_err)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Runs one decode step and returns only the greedy argmax token ID (4-byte D2H copy instead
    /// of copying all `vocab_size * 4` logit bytes to the host).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32, ModelError> {
        self.pending_verify = None;
        self.mtp_slot0_synced = None;
        if self.pos > 0 {
            if let Some(mtp) = &self.mtp {
                self.upload_u32s(&self.scratch.token_ids, &[token])?;
                self.enqueue_mtp_batch(
                    mtp,
                    self.mtp_pos,
                    self.scratch.token_ids.handle,
                    mtp.last_target_hidden.handle,
                    1,
                    0,
                    false,
                )?;
                self.mtp_pos += 1;
            }
        }
        self.step_greedy_target_only(token)
    }

    fn max_verify_batch_len(&self) -> usize {
        self.mtp.as_ref().map_or(1, |m| m.max_snaps + 1).min(MAX_GPU_BATCH)
    }

    fn verify_batch_inner(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_batch requires at least one token".into()));
        }
        let max_verify = self.max_verify_batch_len();
        if tokens.len() > max_verify {
            return Err(ModelError::Format(format!(
                "verify_batch length {} exceeds maximum {max_verify}",
                tokens.len()
            )));
        }
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(ModelError::Format(format!("token id {tok} out of range 0..{}", self.cfg.vocab_size)));
            }
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds the cache of {}",
                self.pos + tokens.len(),
                self.max_seq
            )));
        }
        let start_pos = self.pos;
        let b_len = tokens.len();
        let sparse_gt_topk = start_pos + b_len > self.cfg.dsa.topk;
        let can_graph = !self.dev.timing()
            && (!sparse_gt_topk
                || (self.cfg.dsa.n_heads == 4
                    && self.cfg.dsa.head_dim == 128
                    && b_len * self.max_seq <= self.scratch.dsa_scores_cap));
        if can_graph {
            self.upload_u32s(&self.scratch.token_ids, tokens)?;
            self.upload_u32s(&self.scratch.d_pos, &[start_pos as u32])?;
            let need_capture = if sparse_gt_topk {
                self.graph_verify_sparse[b_len].is_none()
            } else {
                self.graph_verify[b_len].is_none()
            };
            if need_capture {
                self.dev.begin_capture().map_err(hip_err)?;
                let body = self.enqueue_target_graph_body(b_len, true, sparse_gt_topk);
                let captured = self.dev.end_capture().map_err(hip_err);
                body?;
                if sparse_gt_topk {
                    self.graph_verify_sparse[b_len] = Some(captured?);
                } else {
                    self.graph_verify[b_len] = Some(captured?);
                }
            }
            let graph = if sparse_gt_topk {
                self.graph_verify_sparse[b_len].as_ref().expect("captured above")
            } else {
                self.graph_verify[b_len].as_ref().expect("captured above")
            };
            self.dev.launch_graph(graph).map_err(hip_err)?;
            self.pos += b_len;
            self.pending_verify = Some(PendingVerifyDev { start_pos, tokens: tokens.to_vec() });
            return Ok(());
        }

        if let Some(mtp) = &self.mtp {
            self.dev
                .copy_dto_d(&mtp.prev_target_hidden_verify, 0, &mtp.last_target_hidden, 0, self.cfg.dim * 4)
                .map_err(core_err)?;
        }
        self.enqueue_target_batch(tokens, true, true, false)?;
        if let Some(mtp) = &self.mtp {
            self.dev
                .copy_dto_d(&mtp.verify_hiddens, 0, &self.scratch.final_h, 0, b_len * self.cfg.dim * 4)
                .map_err(core_err)?;
        }
        self.pending_verify = Some(PendingVerifyDev { start_pos, tokens: tokens.to_vec() });
        self.launch_argmax_fast(self.scratch.logits_verify.handle, self.scratch.argmax_tok.handle, b_len)?;
        Ok(())
    }

    /// Runs a batched target verification pass over `tokens` (`1 + K`) and returns only the `1 + K`
    /// greedy argmax token IDs (4*(1+K) bytes D2H instead of transferring full FP32 logits).
    /// Must be followed by `commit_verified(accepted)`.
    pub fn verify_batch_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        self.verify_batch_inner(tokens)?;
        let mut bytes = vec![0u8; tokens.len() * 4];
        self.dev.download(&self.scratch.argmax_tok, &mut bytes).map_err(core_err)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
    }

    /// Runs a batched prompt prefill and returns the greedy argmax of the final prompt token.
    pub fn prefill_greedy(&mut self, prompt: &[u32]) -> Result<u32, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Format("prefill_greedy requires at least one token".into()));
        }
        self.pending_verify = None;
        let total = prompt.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + MAX_GPU_BATCH).min(total);
            let is_last = end == total;
            self.prefill_chunk_inner(&prompt[offset..end], is_last)?;
            offset = end;
        }
        self.launch_argmax_fast(self.scratch.logits.handle, self.scratch.argmax_tok.handle, 1)?;
        let mut bytes = [0u8; 4];
        self.dev.download(&self.scratch.argmax_tok, &mut bytes).map_err(core_err)?;
        Ok(u32::from_le_bytes(bytes))
    }

    /// Runs greedy MTP speculative decoding entirely on GPU (zero logit transfers to host).
    pub fn generate_greedy_speculative(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        guesses: usize,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<dluth_model::nemochonk::SpecStats, ModelError> {
        self.generate_greedy_speculative_mixed(prompt, None, max_new, eos, guesses, on_token)
    }

    /// Runs greedy MTP speculative decoding entirely on GPU from a text or mixed text+image prompt.
    pub fn generate_greedy_speculative_mixed(
        &mut self,
        prompt: &[u32],
        image: Option<(u32, &[f32])>,
        max_new: usize,
        eos: u32,
        guesses: usize,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<dluth_model::nemochonk::SpecStats, ModelError> {
        let mut stats = dluth_model::nemochonk::SpecStats::default();
        if prompt.is_empty() {
            return Err(ModelError::Format("prompt must contain at least one token".into()));
        }
        if prompt.len() + max_new > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "prompt ({}) + max_new ({max_new}) exceeds the cache of {}",
                prompt.len(),
                self.max_seq
            )));
        }
        self.reset();
        if max_new == 0 {
            return Ok(stats);
        }

        let mut anchor = if let Some((image_token_id, image_embeds)) = image {
            let logits = self
                .prefill_mixed(prompt, image_token_id, image_embeds, true)?
                .ok_or_else(|| ModelError::Format("prefill_mixed returned no logits".into()))?;
            logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(eos)
        } else {
            self.prefill_greedy(prompt)?
        };
        on_token(anchor);
        stats.produced += 1;
        stats.sweeps += 1;
        if anchor == eos || stats.produced == max_new {
            return Ok(stats);
        }

        let use_mtp = guesses > 0 && self.has_mtp();
        if !use_mtp {
            while stats.produced < max_new {
                anchor = self.step_greedy_target_only(anchor)?;
                on_token(anchor);
                stats.produced += 1;
                stats.sweeps += 1;
                if anchor == eos {
                    break;
                }
            }
            return Ok(stats);
        }

        let depth = guesses.min(self.max_verify_guesses());
        while stats.produced < max_new {
            let remaining = max_new - stats.produced;
            let want = depth.min(remaining.saturating_sub(1));
            if want == 0 {
                anchor = self.step_greedy(anchor)?;
                on_token(anchor);
                stats.produced += 1;
                stats.sweeps += 1;
                break;
            }
            let (drafts, _) = self.draft_mtp(anchor, want, false)?;
            if drafts.is_empty() {
                anchor = self.step_greedy(anchor)?;
                on_token(anchor);
                stats.produced += 1;
                stats.sweeps += 1;
                if anchor == eos {
                    break;
                }
                continue;
            }
            let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
            verify_tokens.push(anchor);
            verify_tokens.extend_from_slice(&drafts);
            let verified = self.verify_batch_greedy(&verify_tokens)?;
            stats.sweeps += 1;
            stats.drafted += drafts.len();

            let mut accepted = 0usize;
            for (j, &d) in drafts.iter().enumerate() {
                if verified[j] == d {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let bonus = verified[accepted];
            stats.accepted += accepted;
            self.commit_verified(accepted)?;

            let mut hit_eos = false;
            for &tok in &drafts[..accepted] {
                on_token(tok);
                stats.produced += 1;
                if tok == eos || stats.produced == max_new {
                    hit_eos = true;
                    break;
                }
            }
            if hit_eos {
                break;
            }
            on_token(bonus);
            stats.produced += 1;
            anchor = bonus;
            if bonus == eos || stats.produced == max_new {
                break;
            }
        }
        Ok(stats)
    }

    fn prefill_chunk_inner(&mut self, chunk: &[u32], want_last_logits: bool) -> Result<(), ModelError> {
        let b = chunk.len();
        let d = self.cfg.dim;
        let start_pos = self.pos;
        if b == 1 {
            if start_pos > 0 {
                if let Some(mtp) = &self.mtp {
                    self.upload_u32s(&self.scratch.token_ids, chunk)?;
                    self.enqueue_mtp_batch(
                        mtp,
                        self.mtp_pos,
                        self.scratch.token_ids.handle,
                        mtp.last_target_hidden.handle,
                        1,
                        0,
                        false,
                    )?;
                    self.mtp_pos += 1;
                }
            }
            return self.enqueue_step(chunk[0], want_last_logits);
        }

        // Save previous `last_target_hidden` before target overwrites `final_h` when `start_pos > 0`.
        if let Some(mtp) = &self.mtp {
            if start_pos > 0 {
                self.dev.copy_dto_d(&mtp.prev_h_batch, 0, &mtp.last_target_hidden, 0, d * 4).map_err(core_err)?;
            }
        }

        self.enqueue_target_batch(chunk, false, false, want_last_logits)?;

        if let Some(mtp) = &self.mtp {
            if start_pos == 0 {
                let count = b - 1;
                if count > 0 {
                    self.dev
                        .copy_dto_d(&mtp.prev_h_batch, 0, &self.scratch.final_h, 0, count * d * 4)
                        .map_err(core_err)?;
                    self.dev
                        .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, (b - 1) * d * 4, d * 4)
                        .map_err(core_err)?;
                    self.enqueue_mtp_batch(
                        mtp,
                        self.mtp_pos,
                        self.scratch.token_ids.handle + 4,
                        mtp.prev_h_batch.handle,
                        count,
                        0,
                        false,
                    )?;
                    self.mtp_pos += count;
                }
            } else {
                self.dev
                    .copy_dto_d(&mtp.prev_h_batch, d * 4, &self.scratch.final_h, 0, (b - 1) * d * 4)
                    .map_err(core_err)?;
                self.dev
                    .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, (b - 1) * d * 4, d * 4)
                    .map_err(core_err)?;
                self.enqueue_mtp_batch(
                    mtp,
                    self.mtp_pos,
                    self.scratch.token_ids.handle,
                    mtp.prev_h_batch.handle,
                    b,
                    0,
                    false,
                )?;
                self.mtp_pos += b;
            }
        }
        Ok(())
    }
}

impl NemoChonkOps for HipNemoChonkOps<'_, '_> {
    fn cfg(&self) -> &NemoChonkConfig {
        &self.cfg
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn cached(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.mtp_pos = 0;
        self.mtp_slot0_synced = None;
        self.pending_verify = None;
        for st in &self.gdp_states {
            let _ = st.reset(self.dev);
        }
        for c in &self.dsa_caches {
            let _ = c.reset(self.dev);
        }
        if let Some(mtp) = &mut self.mtp {
            let _ = mtp.reset(self.dev);
        }
        let _ = self.dev.synchronize();
    }

    fn step_token_inner(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        self.pending_verify = None;
        self.mtp_slot0_synced = None;
        if self.pos > 0 {
            if let Some(mtp) = &self.mtp {
                self.upload_u32s(&self.scratch.token_ids, &[token])?;
                self.enqueue_mtp_batch(
                    mtp,
                    self.mtp_pos,
                    self.scratch.token_ids.handle,
                    mtp.last_target_hidden.handle,
                    1,
                    0,
                    false,
                )?;
                self.mtp_pos += 1;
            }
        }
        self.enqueue_step(token, want_logits)?;
        if !want_logits {
            return Ok(None);
        }
        let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
        self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
        let logits: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
    }

    fn prefill_batch(&mut self, tokens: &[u32], want_last_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill_batch requires at least one token".into()));
        }
        self.pending_verify = None;
        let total = tokens.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + MAX_GPU_BATCH).min(total);
            let is_last = end == total;
            self.prefill_chunk_inner(&tokens[offset..end], is_last && want_last_logits)?;
            offset = end;
        }
        if !want_last_logits {
            return Ok(None);
        }
        let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
        self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
        let logits: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
    }

    fn step_embed_inner(&mut self, embed: &[f32], want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        let d = self.cfg.dim;
        if embed.len() != d {
            return Err(ModelError::Format(format!("embed length {} != dim {d}", embed.len())));
        }
        self.prefill_mixed(&[0], 0, embed, want_logits)
    }

    fn prefill_mixed(
        &mut self,
        tokens: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
        want_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill_mixed requires at least one token".into()));
        }
        if image_embeds.is_empty() {
            return self.prefill_batch(tokens, want_last_logits);
        }
        let d = self.cfg.dim;
        let n_img = tokens.iter().filter(|&&t| t == image_token_id).count();
        if image_embeds.len() != n_img * d {
            return Err(ModelError::Format(format!(
                "prefill_mixed: {n_img} image tokens require {} floats, got {}",
                n_img * d,
                image_embeds.len()
            )));
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds the cache of {}",
                self.pos + tokens.len(),
                self.max_seq
            )));
        }
        self.pending_verify = None;
        self.mtp_slot0_synced = None;

        let total = tokens.len();
        let mut offset = 0usize;
        let mut img_cursor = 0usize;
        while offset < total {
            let end = (offset + MAX_GPU_BATCH).min(total);
            let chunk = &tokens[offset..end];
            let b = chunk.len();
            let is_last = end == total;
            let start_pos = self.pos;

            let mut slots = Vec::with_capacity(b);
            let mut chunk_imgs = Vec::new();
            let mut local_slot = 0u32;
            for &tok in chunk {
                if tok == image_token_id {
                    slots.push(local_slot);
                    local_slot += 1;
                    chunk_imgs.extend_from_slice(&image_embeds[img_cursor * d..(img_cursor + 1) * d]);
                    img_cursor += 1;
                } else {
                    if (tok as usize) >= self.cfg.vocab_size {
                        return Err(ModelError::Format(format!(
                            "token id {tok} out of range 0..{}",
                            self.cfg.vocab_size
                        )));
                    }
                    slots.push(u32::MAX);
                }
            }

            if local_slot == 0 {
                self.prefill_chunk_inner(chunk, is_last && want_last_logits)?;
            } else {
                if let Some(mtp) = &self.mtp {
                    if start_pos > 0 {
                        self.dev
                            .copy_dto_d(&mtp.prev_h_batch, 0, &mtp.last_target_hidden, 0, d * 4)
                            .map_err(core_err)?;
                    }
                }
                self.upload_u32s(&self.scratch.token_ids, chunk)?;
                self.upload_u32s(&self.scratch.img_slot_ids, &slots)?;
                self.upload_f32s(&self.scratch.mixed_img_embeds, &chunk_imgs)?;

                {
                    let mut tbl = self.tok_embeddings.handle;
                    let mut tids = self.scratch.token_ids.handle;
                    let mut sl = self.scratch.img_slot_ids.handle;
                    let mut ie = self.scratch.mixed_img_embeds.handle;
                    let mut st = self.scratch.streams.handle;
                    let mut fe = if self.mtp.is_some() { self.scratch.flat_embeds.handle } else { 0u64 };
                    let mut nb = b as u32;
                    let mut ns = self.cfg.wide_residual.num_residuals as u32;
                    let mut dim = d as u32;
                    let mut args = [
                        ptr_arg(&mut tbl),
                        ptr_arg(&mut tids),
                        ptr_arg(&mut sl),
                        ptr_arg(&mut ie),
                        ptr_arg(&mut st),
                        ptr_arg(&mut fe),
                        u32_arg(&mut nb),
                        u32_arg(&mut ns),
                        u32_arg(&mut dim),
                    ];
                    // SAFETY: all text token ids < vocab_size, image slots < local_slot, and scratch holds `MAX_GPU_BATCH`.
                    unsafe { self.k.embed_mixed_batch.launch((dim.div_ceil(256), nb, 1), (256, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }

                self.enqueue_target_batch_from_streams(start_pos, b, false, false, is_last && want_last_logits)?;

                if let Some(mtp) = &self.mtp {
                    if start_pos == 0 {
                        let count = b.saturating_sub(1);
                        self.dev
                            .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, (b - 1) * d * 4, d * 4)
                            .map_err(core_err)?;
                        if count > 0 {
                            self.dev
                                .copy_dto_d(&mtp.prev_h_batch, 0, &self.scratch.final_h, 0, count * d * 4)
                                .map_err(core_err)?;
                            self.enqueue_mtp_batch_f32(
                                mtp,
                                self.mtp_pos,
                                self.scratch.flat_embeds.handle + (d * 4) as u64,
                                mtp.prev_h_batch.handle,
                                count,
                                0,
                                false,
                            )?;
                            self.mtp_pos += count;
                        }
                    } else {
                        if b > 1 {
                            self.dev
                                .copy_dto_d(&mtp.prev_h_batch, d * 4, &self.scratch.final_h, 0, (b - 1) * d * 4)
                                .map_err(core_err)?;
                        }
                        self.dev
                            .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, (b - 1) * d * 4, d * 4)
                            .map_err(core_err)?;
                        self.enqueue_mtp_batch_f32(
                            mtp,
                            self.mtp_pos,
                            self.scratch.flat_embeds.handle,
                            mtp.prev_h_batch.handle,
                            b,
                            0,
                            false,
                        )?;
                        self.mtp_pos += b;
                    }
                }
            }
            offset = end;
        }

        if !want_last_logits {
            return Ok(None);
        }
        let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
        self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
        let logits: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
    }

    fn max_verify_guesses(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.max_snaps)
    }

    fn draft_mtp(
        &mut self,
        anchor_token: u32,
        num_drafts: usize,
        return_logits: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), ModelError> {
        let Some(mtp_cfg) = self.cfg.mtp else {
            return Ok((Vec::new(), Vec::new()));
        };
        if num_drafts == 0 || self.pos == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let Some(mtp) = &self.mtp else {
            return Ok((Vec::new(), Vec::new()));
        };
        let base_mtp_pos = self.mtp_pos;
        let room_target = self.max_seq.saturating_sub(self.pos + 1);
        let room_mtp = self.max_seq.saturating_sub(base_mtp_pos);
        let steps = num_drafts.min(mtp.max_snaps).min(room_target).min(room_mtp);
        if steps == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        // Write `anchor_token` into `mtp.draft_toks[0]`; each step `d` reads `draft_toks[d]` and
        // writes its argmax into `draft_toks[d + 1]` with zero host sync between steps!
        self.upload_u32s(&mtp.draft_toks, &[anchor_token])?;

        // Fast HIP Graph replay for multi-step drafting across all context lengths (dense <= topk or sparse > topk).
        let sparse_gt_topk = base_mtp_pos + steps > mtp_cfg.dsa.topk;
        let can_graph = !return_logits
            && !self.dev.timing()
            && (!sparse_gt_topk || (mtp_cfg.dsa.n_heads == 4 && mtp_cfg.dsa.head_dim == 128));
        if can_graph {
            self.upload_u32s(&self.scratch.d_mtp_pos, &[base_mtp_pos as u32])?;
            let need_capture = if sparse_gt_topk {
                self.graph_draft_sparse.as_ref().is_none_or(|(s, _)| *s != steps)
            } else {
                self.graph_draft.as_ref().is_none_or(|(s, _)| *s != steps)
            };
            if need_capture {
                let old = if sparse_gt_topk { self.graph_draft_sparse.take() } else { self.graph_draft.take() };
                if let Some((_, g)) = old {
                    let _ = self.dev.destroy_graph(g);
                }
                let mtp_ref = self.mtp.as_ref().expect("mtp checked above");
                let d_mtp_pos_ptr = self.scratch.d_mtp_pos.handle;
                self.dev.begin_capture().map_err(hip_err)?;
                let mut cap_res = Ok(());
                for d in 0..steps {
                    let in_tok_ptr = mtp_ref.draft_toks.handle + (d * 4) as u64;
                    let out_tok_ptr = mtp_ref.draft_toks.handle + ((d + 1) * 4) as u64;
                    let (in_h_ptr, out_h_ptr) = if d == 0 {
                        (mtp_ref.last_target_hidden.handle, mtp_ref.next_h_a.handle)
                    } else if d % 2 == 1 {
                        (mtp_ref.next_h_a.handle, mtp_ref.next_h_b.handle)
                    } else {
                        (mtp_ref.next_h_b.handle, mtp_ref.next_h_a.handle)
                    };
                    cap_res = self.enqueue_mtp_batch_inner(
                        mtp_ref,
                        0,
                        Some((d_mtp_pos_ptr, d as u32, sparse_gt_topk)),
                        in_tok_ptr,
                        in_h_ptr,
                        1,
                        out_h_ptr,
                        true,
                        true,
                    );
                    if cap_res.is_err() {
                        break;
                    }
                    cap_res = self.launch_argmax_fast(self.scratch.logits.handle, out_tok_ptr, 1);
                    if cap_res.is_err() {
                        break;
                    }
                }
                let captured = self.dev.end_capture().map_err(hip_err);
                cap_res?;
                if sparse_gt_topk {
                    self.graph_draft_sparse = Some((steps, captured?));
                } else {
                    self.graph_draft = Some((steps, captured?));
                }
            }
            let graph = if sparse_gt_topk {
                &self.graph_draft_sparse.as_ref().expect("captured above").1
            } else {
                &self.graph_draft.as_ref().expect("captured above").1
            };
            self.dev.launch_graph(graph).map_err(hip_err)?;
            let mtp_ref = self.mtp.as_ref().expect("mtp checked above");
            let mut raw_toks = vec![0u8; (steps + 1) * 4];
            self.dev.download(&mtp_ref.draft_toks, &mut raw_toks).map_err(core_err)?;
            let drafts: Vec<u32> = raw_toks[4..].as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
            self.mtp_slot0_synced = Some((self.pos, anchor_token));
            return Ok((drafts, Vec::new()));
        }

        let mut all_logits = if return_logits { Vec::with_capacity(steps) } else { Vec::new() };
        let use_draft_head = !return_logits;

        for d in 0..steps {
            let in_tok_ptr = mtp.draft_toks.handle + (d * 4) as u64;
            let out_tok_ptr = mtp.draft_toks.handle + ((d + 1) * 4) as u64;
            let (in_h_ptr, out_h_ptr) = if d == 0 {
                (mtp.last_target_hidden.handle, mtp.next_h_a.handle)
            } else if d % 2 == 1 {
                (mtp.next_h_a.handle, mtp.next_h_b.handle)
            } else {
                (mtp.next_h_b.handle, mtp.next_h_a.handle)
            };
            self.enqueue_mtp_batch_inner(
                mtp,
                base_mtp_pos + d,
                None,
                in_tok_ptr,
                in_h_ptr,
                1,
                out_h_ptr,
                true,
                use_draft_head,
            )?;

            self.launch_argmax_fast(self.scratch.logits.handle, out_tok_ptr, 1)?;

            if return_logits {
                let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
                self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
                let l: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
                all_logits.push(l);
            }
        }

        let mut raw_toks = vec![0u8; (steps + 1) * 4];
        self.dev.download(&mtp.draft_toks, &mut raw_toks).map_err(core_err)?;
        let drafts: Vec<u32> = raw_toks[4..].as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        // Step d=0 already populated MTP KV cache slot `base_mtp_pos` with `(anchor_token, last_target_hidden)`.
        self.mtp_slot0_synced = Some((self.pos, anchor_token));
        Ok((drafts, all_logits))
    }

    fn draft_mtp_adaptive(&mut self, anchor_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
        let Some(mtp_cfg) = self.cfg.mtp else {
            return Ok(Vec::new());
        };
        if max_drafts == 0 || self.pos == 0 {
            return Ok(Vec::new());
        }
        let max_snaps = self.mtp.as_ref().map_or(0, |m| m.max_snaps);
        let base_mtp_pos = self.mtp_pos;
        let room_target = self.max_seq.saturating_sub(self.pos + 1);
        let room_mtp = self.max_seq.saturating_sub(base_mtp_pos);
        let steps = max_drafts.min(max_snaps).min(room_target).min(room_mtp);
        if steps <= 1 {
            return Ok(self.draft_mtp(anchor_token, steps, false)?.0);
        }

        let mut drafts = Vec::with_capacity(steps);
        let mut cur_tok = anchor_token;
        for d in 0..steps {
            let step_pos = base_mtp_pos + d;
            let sparse_gt_topk = step_pos >= mtp_cfg.dsa.topk;
            let can_graph =
                !self.dev.timing() && (!sparse_gt_topk || (mtp_cfg.dsa.n_heads == 4 && mtp_cfg.dsa.head_dim == 128));
            let slot = if d == 0 {
                0usize
            } else if d % 2 == 1 {
                1usize
            } else {
                2usize
            };

            let mtp_draft_toks = self.mtp.as_ref().expect("mtp checked above").draft_toks.handle;
            // Pack `(next_tok, margin)` at offsets `4` and `8` inside `draft_toks` so a single
            // 12-byte D2H download fetches both values with one host-GPU sync per draft step.
            let mtp_draft_margin = mtp_draft_toks + 8;
            self.upload_u32s(&self.mtp.as_ref().expect("mtp").draft_toks, &[cur_tok])?;

            if can_graph {
                self.upload_u32s(&self.scratch.d_mtp_pos, &[step_pos as u32])?;
                let need_capture = if sparse_gt_topk {
                    self.graph_draft_step_sparse[slot].is_none()
                } else {
                    self.graph_draft_step[slot].is_none()
                };
                if need_capture {
                    let mtp_ref = self.mtp.as_ref().expect("mtp checked above");
                    let (in_h_ptr, out_h_ptr) = match slot {
                        0 => (mtp_ref.last_target_hidden.handle, mtp_ref.next_h_a.handle),
                        1 => (mtp_ref.next_h_a.handle, mtp_ref.next_h_b.handle),
                        _ => (mtp_ref.next_h_b.handle, mtp_ref.next_h_a.handle),
                    };
                    let d_mtp_pos_ptr = self.scratch.d_mtp_pos.handle;
                    self.dev.begin_capture().map_err(hip_err)?;
                    let r1 = self.enqueue_mtp_batch_inner(
                        mtp_ref,
                        0,
                        Some((d_mtp_pos_ptr, 0, sparse_gt_topk)),
                        mtp_draft_toks,
                        in_h_ptr,
                        1,
                        out_h_ptr,
                        true,
                        true,
                    );
                    let r2 = r1.and_then(|()| {
                        self.launch_argmax_top2(self.scratch.logits.handle, mtp_draft_toks + 4, mtp_draft_margin, 1)
                    });
                    let captured = self.dev.end_capture().map_err(hip_err);
                    r2?;
                    if sparse_gt_topk {
                        self.graph_draft_step_sparse[slot] = Some(captured?);
                    } else {
                        self.graph_draft_step[slot] = Some(captured?);
                    }
                }
                let graph = if sparse_gt_topk {
                    self.graph_draft_step_sparse[slot].as_ref().expect("captured above")
                } else {
                    self.graph_draft_step[slot].as_ref().expect("captured above")
                };
                self.dev.launch_graph(graph).map_err(hip_err)?;
            } else {
                let mtp_ref = self.mtp.as_ref().expect("mtp checked above");
                let (in_h_ptr, out_h_ptr) = match slot {
                    0 => (mtp_ref.last_target_hidden.handle, mtp_ref.next_h_a.handle),
                    1 => (mtp_ref.next_h_a.handle, mtp_ref.next_h_b.handle),
                    _ => (mtp_ref.next_h_b.handle, mtp_ref.next_h_a.handle),
                };
                self.enqueue_mtp_batch_inner(
                    mtp_ref,
                    step_pos,
                    None,
                    mtp_draft_toks,
                    in_h_ptr,
                    1,
                    out_h_ptr,
                    true,
                    true,
                )?;
                self.launch_argmax_top2(self.scratch.logits.handle, mtp_draft_toks + 4, mtp_draft_margin, 1)?;
            }

            let mtp_ref = self.mtp.as_ref().expect("mtp checked above");
            let mut raw = [0u8; 12];
            self.dev.download(&mtp_ref.draft_toks, &mut raw).map_err(core_err)?;
            let next_tok = u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]);
            let margin = f32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);

            drafts.push(next_tok);
            cur_tok = next_tok;

            // Confidence-gated early stop: stop drafting if top1 - top2 logit margin is too narrow
            // to justify another MTP step; push further (up to `steps`) when the draft is sharp.
            // Under Q8 target linears the base verify sweep is ~2x shorter, so the marginal cost of
            // activating ~10 fresh MXFP4 experts per extra draft token is proportionally larger and
            // a tighter margin ladder yields higher throughput across code, prose, and math.
            let min_margin = adaptive_mtp_min_margin(d, self.linear_quant);
            if margin < min_margin {
                break;
            }
        }
        self.mtp_slot0_synced = Some((self.pos, anchor_token));
        Ok(drafts)
    }

    fn verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        self.verify_batch_inner(tokens)?;
        let vocab = self.cfg.vocab_size;
        let mut bytes = vec![0u8; tokens.len() * vocab * 4];
        self.dev.download(&self.scratch.logits_verify, &mut bytes).map_err(core_err)?;
        let mut out = Vec::with_capacity(tokens.len());
        for b in 0..tokens.len() {
            let slice = &bytes[b * vocab * 4..(b + 1) * vocab * 4];
            out.push(slice.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect());
        }
        Ok(out)
    }

    fn verify_batch_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        self.verify_batch_greedy(tokens)
    }

    #[allow(clippy::type_complexity)]
    fn verify_batch_near(&mut self, tokens: &[u32], delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        self.verify_batch_inner(tokens)?;
        let nb = tokens.len();
        let vocab = self.cfg.vocab_size;
        self.dev.zero_async(&self.scratch.near_counts).map_err(core_err)?;
        {
            let mut lp = self.scratch.logits_verify.handle;
            let mut pv = self.scratch.argmax_part_v.handle;
            let mut op = self.scratch.near_pairs.handle;
            let mut oc = self.scratch.near_counts.handle;
            let mut b = nb as u32;
            let mut v = vocab as u32;
            let mut np = ARGMAX_PARTS;
            let mut dl = delta;
            let mut cap = NEAR_LOGITS_CAP as u32;
            let mut args = [
                ptr_arg(&mut lp),
                ptr_arg(&mut pv),
                ptr_arg(&mut op),
                ptr_arg(&mut oc),
                u32_arg(&mut b),
                u32_arg(&mut v),
                u32_arg(&mut np),
                f32_arg(&mut dl),
                u32_arg(&mut cap),
            ];
            // SAFETY: `logits_verify` holds `nb * vocab` f32s, `argmax_part_v` holds `nb * ARGMAX_PARTS` f32s,
            // `near_pairs` holds `nb * NEAR_LOGITS_CAP` uint2s, and `near_counts` holds `nb` u32s.
            unsafe { self.k.filter_near_logits.launch((64, b, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }
        let mut cnt_bytes = vec![0u8; nb * 4];
        self.dev.download(&self.scratch.near_counts, &mut cnt_bytes).map_err(core_err)?;
        let counts: Vec<u32> = cnt_bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();

        let mut rows = Vec::with_capacity(nb);
        for (b, &cnt_u32) in counts.iter().enumerate() {
            let cnt = cnt_u32 as usize;
            if cnt > 0 && cnt <= NEAR_LOGITS_CAP {
                let mut pair_bytes = vec![0u8; cnt * 8];
                self.dev
                    .download_at(&self.scratch.near_pairs, b * NEAR_LOGITS_CAP * 8, &mut pair_bytes)
                    .map_err(core_err)?;
                let mut row = Vec::with_capacity(cnt);
                for chunk in pair_bytes.as_chunks::<8>().0 {
                    let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let val = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    row.push((id, val));
                }
                rows.push(row);
            } else {
                // Rare overflow or non-finite row: download just this row from `logits_verify`
                // directly without re-running the target pass.
                let mut row_bytes = vec![0u8; vocab * 4];
                self.dev.download_at(&self.scratch.logits_verify, b * vocab * 4, &mut row_bytes).map_err(core_err)?;
                let scores: Vec<f32> = row_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
                let best = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if !best.is_finite() {
                    rows.push(vec![(0, best)]);
                } else {
                    let floor = best - delta - 1e-3;
                    let row =
                        scores.iter().enumerate().filter_map(|(i, &v)| (v >= floor).then_some((i as u32, v))).collect();
                    rows.push(row);
                }
            }
        }
        Ok(Some(rows))
    }

    fn step_argmax(&mut self, token: u32) -> Result<u32, ModelError> {
        self.step_greedy(token)
    }

    fn commit_verified(&mut self, accepted: usize) -> Result<(), ModelError> {
        let pending = self
            .pending_verify
            .take()
            .ok_or_else(|| ModelError::Format("commit_verified called without pending verify_batch".into()))?;
        let k = pending.tokens.len().saturating_sub(1);
        if accepted > k {
            return Err(ModelError::Format(format!("commit_verified({accepted}) exceeds drafted count {k}")));
        }
        let d = self.cfg.dim;
        if let Some(mtp) = &self.mtp {
            if accepted < k {
                for (slot, st) in self.gdp_states.iter().enumerate() {
                    st.copy_from_snapshot(self.dev, &mtp.gdp_snapshots[slot], accepted)?;
                }
            }
            self.dev
                .copy_dto_d(&mtp.last_target_hidden, 0, &mtp.verify_hiddens, accepted * d * 4, d * 4)
                .map_err(core_err)?;
        }
        self.pos = pending.start_pos + accepted + 1;

        let slot0_already_synced = self.mtp_slot0_synced.take() == Some((pending.start_pos, pending.tokens[0]));
        if let Some(mtp) = &self.mtp {
            let base_mtp_pos = pending.start_pos.saturating_sub(1);
            let skip_first = usize::from(pending.start_pos == 0 || slot0_already_synced);
            let mtp_write_start = base_mtp_pos + usize::from(slot0_already_synced && pending.start_pos > 0);
            let count = (accepted + 1).saturating_sub(skip_first);
            if count > 0 {
                self.upload_u32s(&self.scratch.token_ids, &pending.tokens[skip_first..=accepted])?;
                if skip_first == 0 {
                    // Slot 0 uses `prev_target_hidden_verify`; slots `1..count` use `verify_hiddens[0..count-1]`.
                    self.dev
                        .copy_dto_d(&mtp.prev_h_batch, 0, &mtp.prev_target_hidden_verify, 0, d * 4)
                        .map_err(core_err)?;
                    if count > 1 {
                        self.dev
                            .copy_dto_d(&mtp.prev_h_batch, d * 4, &mtp.verify_hiddens, 0, (count - 1) * d * 4)
                            .map_err(core_err)?;
                    }
                } else {
                    self.dev
                        .copy_dto_d(&mtp.prev_h_batch, 0, &mtp.verify_hiddens, 0, count * d * 4)
                        .map_err(core_err)?;
                }
                self.enqueue_mtp_batch(
                    mtp,
                    mtp_write_start,
                    self.scratch.token_ids.handle,
                    mtp.prev_h_batch.handle,
                    count,
                    0,
                    false,
                )?;
            }
            self.mtp_pos = base_mtp_pos + (accepted + 1).saturating_sub(usize::from(pending.start_pos == 0));
        }
        Ok(())
    }

    fn estimate_snapshot_bytes(&self) -> usize {
        let gdp: usize = self
            .gdp_states
            .iter()
            .map(|st| st.q_conv.bytes + st.k_conv.bytes + st.v_conv.bytes + st.recurrent.bytes)
            .sum();
        let dsa: usize = self.dsa_caches.iter().map(|c| c.estimate_bytes(self.pos)).sum();
        let mtp = self.mtp.as_ref().map_or(0, |m| {
            let caches: usize = m.caches.iter().map(|c| c.estimate_bytes(self.mtp_pos)).sum();
            m.last_target_hidden.bytes + caches
        });
        gdp + dsa + mtp
    }

    fn snapshot(&self) -> Result<NemoChonkSnapshot, ModelError> {
        if self.pending_verify.is_some() {
            return Err(ModelError::Format("cannot snapshot while verify_batch commit is pending".into()));
        }
        let mut gdp_states = Vec::with_capacity(self.gdp_states.len());
        for st in &self.gdp_states {
            gdp_states.push(NemoChonkGdpSnapshot {
                q_conv: download_f32_vec(self.dev, &st.q_conv, st.q_conv.bytes / 4)?,
                k_conv: download_f32_vec(self.dev, &st.k_conv, st.k_conv.bytes / 4)?,
                v_conv: download_f32_vec(self.dev, &st.v_conv, st.v_conv.bytes / 4)?,
                recurrent: download_f32_vec(self.dev, &st.recurrent, st.recurrent.bytes / 4)?,
            });
        }
        let mut dsa_caches = Vec::with_capacity(self.dsa_caches.len());
        for c in &self.dsa_caches {
            dsa_caches.push(c.snapshot(self.dev, self.pos)?);
        }
        let mtp = if let Some(m) = &self.mtp {
            let last_target_hidden = download_f32_vec(self.dev, &m.last_target_hidden, m.last_target_hidden.bytes / 4)?;
            let mut caches = Vec::with_capacity(m.caches.len());
            for c in &m.caches {
                caches.push(c.snapshot(self.dev, self.mtp_pos)?);
            }
            Some(NemoChonkMtpSnapshot { pos: self.mtp_pos, last_target_hidden, caches })
        } else {
            None
        };
        Ok(NemoChonkSnapshot { pos: self.pos, gdp_states, dsa_caches, mtp })
    }

    fn restore(&mut self, snap: &NemoChonkSnapshot) -> Result<(), ModelError> {
        if snap.pos > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "snapshot position {} exceeds cache of {}",
                snap.pos, self.max_seq
            )));
        }
        if snap.gdp_states.len() != self.gdp_states.len() {
            return Err(ModelError::Format(format!(
                "snapshot GDP layer count {} != {}",
                snap.gdp_states.len(),
                self.gdp_states.len()
            )));
        }
        if snap.dsa_caches.len() != self.dsa_caches.len() {
            return Err(ModelError::Format(format!(
                "snapshot DSA layer count {} != {}",
                snap.dsa_caches.len(),
                self.dsa_caches.len()
            )));
        }
        if snap.mtp.is_some() != self.mtp.is_some() {
            return Err(ModelError::Format("snapshot MTP presence does not match model".into()));
        }
        for (st, s) in self.gdp_states.iter().zip(&snap.gdp_states) {
            if st.q_conv.bytes != s.q_conv.len() * 4
                || st.k_conv.bytes != s.k_conv.len() * 4
                || st.v_conv.bytes != s.v_conv.len() * 4
                || st.recurrent.bytes != s.recurrent.len() * 4
            {
                return Err(ModelError::Format("snapshot GDP state shape mismatch".into()));
            }
        }
        for (c, s) in self.dsa_caches.iter().zip(&snap.dsa_caches) {
            c.validate_snapshot(s, snap.pos)?;
        }
        if let (Some(m), Some(ms)) = (&self.mtp, &snap.mtp) {
            if ms.pos > self.max_seq {
                return Err(ModelError::Capacity(format!(
                    "snapshot MTP position {} exceeds cache of {}",
                    ms.pos, self.max_seq
                )));
            }
            if ms.last_target_hidden.len() * 4 != m.last_target_hidden.bytes || ms.caches.len() != m.caches.len() {
                return Err(ModelError::Format("snapshot MTP state shape mismatch".into()));
            }
            for (c, s) in m.caches.iter().zip(&ms.caches) {
                c.validate_snapshot(s, ms.pos)?;
            }
        }

        self.pending_verify = None;
        self.mtp_slot0_synced = None;
        for (st, s) in self.gdp_states.iter().zip(&snap.gdp_states) {
            upload_f32_into(self.dev, &st.q_conv, &s.q_conv)?;
            upload_f32_into(self.dev, &st.k_conv, &s.k_conv)?;
            upload_f32_into(self.dev, &st.v_conv, &s.v_conv)?;
            upload_f32_into(self.dev, &st.recurrent, &s.recurrent)?;
        }
        for (c, s) in self.dsa_caches.iter().zip(&snap.dsa_caches) {
            c.restore(self.dev, s)?;
        }
        if let (Some(m), Some(ms)) = (&self.mtp, &snap.mtp) {
            upload_f32_into(self.dev, &m.last_target_hidden, &ms.last_target_hidden)?;
            for (c, s) in m.caches.iter().zip(&ms.caches) {
                c.restore(self.dev, s)?;
            }
            self.mtp_pos = ms.pos;
        } else {
            self.mtp_pos = 0;
        }
        self.pos = snap.pos;
        Ok(())
    }
}

/// Minimum top1 - top2 logit margin required to continue adaptive MTP drafting after step `step`.
///
/// Under `Q8` target linears the base verification sweep is roughly half as long as `Bf16`, so
/// activating ~10 additional routed MXFP4 experts per extra draft token carries a larger relative
/// verify penalty and calls for a tighter confidence gate.
fn adaptive_mtp_min_margin(step: usize, linear_quant: NemoChonkLinearQuant) -> f32 {
    match linear_quant {
        NemoChonkLinearQuant::Bf16 => match step {
            0 => 0.6,
            1 => 1.0,
            _ => 1.8,
        },
        NemoChonkLinearQuant::Q8 => match step {
            0 => 1.8,
            1 => 2.5,
            2 => 3.2,
            _ => 3.8,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::{adaptive_mtp_min_margin, NemoChonkLinearQuant};

    #[test]
    fn adaptive_mtp_min_margin_scales_for_q8_verify_cost() {
        let bf16 = [0, 1, 2, 3].map(|s| adaptive_mtp_min_margin(s, NemoChonkLinearQuant::Bf16));
        let q8 = [0, 1, 2, 3].map(|s| adaptive_mtp_min_margin(s, NemoChonkLinearQuant::Q8));
        assert_eq!(bf16, [0.6, 1.0, 1.8, 1.8]);
        assert_eq!(q8, [1.8, 2.5, 3.2, 3.8]);
        for i in 0..4 {
            assert!(q8[i] > bf16[i], "q8 margin at step {i} must exceed bf16");
        }
        assert!(q8.windows(2).all(|w| w[1] > w[0]));
    }
}

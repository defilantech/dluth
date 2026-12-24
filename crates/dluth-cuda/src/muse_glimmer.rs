//! Native CUDA (`sm_121a`) backend for Muse-Glimmer-1.5 dense NVFP4 / BF16 models.
//!
//! Keeps all text weights, BF16 sliding-window ring KV caches, BF16 global NoPE KV caches,
//! and activations resident on the GB10. Implements `dluth_model::muse_glimmer::MuseGlimmerOps`
//! so `MuseGlimmer<CudaMuseGlimmerOps>` shares the exact same high-level API as `MuseGlimmerCpu`.

use crate::device::CudaDevice;
use crate::module::{Kernel, Module};
use dluth_core::{Backend, Buffer};
use dluth_model::muse_glimmer::config::{validate_weights, MuseGlimmerConfig, MuseGlimmerWeightFormat};
use dluth_model::muse_glimmer::MuseGlimmerOps;
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;

/// Maximum tokens processed in one batched prefill pass through the layers.
const PREFILL_CHUNK: usize = 128;
const TILE_B: u32 = 8;
/// Minimum batch size where Tensor Core `mg_nvfp4_gemm_tc` beats warp-per-row `mg_nvfp4_gemm`.
const TC_MIN_BATCH: usize = 8;
const ARGMAX_BLOCKS: usize = 256;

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
    let buf = dev.alloc(bytes).map_err(failed)?;
    owned.push(buf);
    Ok(buf)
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
}

struct CudaLayer {
    input_norm: Buffer,
    post_attn_norm: Buffer,
    pre_ffn_norm: Buffer,
    post_ffn_norm: Buffer,
    q_proj: DevLinear,
    k_proj: DevLinear,
    v_proj: DevLinear,
    attn_gate_proj: DevLinear,
    o_proj: DevLinear,
    mlp_gate_proj: DevLinear,
    mlp_up_proj: DevLinear,
    mlp_down_proj: DevLinear,
    kv_cap: usize,
    window: usize,
    rope_theta: f32,
    k_ring: Buffer,
    v_ring: Buffer,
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
    nvfp4_gemv_b1: Kernel<'m>,
    nvfp4_gate_up_swiglu_b1: Kernel<'m>,
    nvfp4_gemm: Kernel<'m>,
    nvfp4_gemm_tc: Kernel<'m>,
    nvfp4_gate_up_swiglu: Kernel<'m>,
    silu_mul_inplace: Kernel<'m>,
    bf16_gemm: Kernel<'m>,
    bf16_gate_up_swiglu: Kernel<'m>,
    qk_norm_rope_kv_write: Kernel<'m>,
    attn_ring_gated: Kernel<'m>,
    lm_head_nvfp4_softcap: Kernel<'m>,
    lm_head_nvfp4_softcap_vec4: Kernel<'m>,
    lm_head_bf16_softcap: Kernel<'m>,
    argmax_stage1: Kernel<'m>,
    argmax_stage2: Kernel<'m>,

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
    delta_buf: Buffer,
    mlp_gated_buf: Buffer,
    mlp_up_buf: Buffer,
    logits_buf: Buffer,
    argmax_vals_buf: Buffer,
    argmax_ids_buf: Buffer,
    argmax_out_buf: Buffer,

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
        validate_weights(w, &cfg)?;

        let k = |name: &str| module.kernel(name).map_err(failed);
        let embed_nvfp4_norm = k("mg_embed_nvfp4_norm")?;
        let embed_bf16_norm = k("mg_embed_bf16_norm")?;
        let rmsnorm = k("mg_rmsnorm")?;
        let post_norm_res_pre_norm = k("mg_post_norm_res_pre_norm")?;
        let nvfp4_gemv_b1 = k("mg_nvfp4_gemv_b1")?;
        let nvfp4_gate_up_swiglu_b1 = k("mg_nvfp4_gate_up_swiglu_b1")?;
        let nvfp4_gemm = k("mg_nvfp4_gemm")?;
        let nvfp4_gemm_tc = k("mg_nvfp4_gemm_tc")?;
        let nvfp4_gate_up_swiglu = k("mg_nvfp4_gate_up_swiglu")?;
        let silu_mul_inplace = k("mg_silu_mul_inplace")?;
        let bf16_gemm = k("mg_bf16_gemm")?;
        let bf16_gate_up_swiglu = k("mg_bf16_gate_up_swiglu")?;
        let qk_norm_rope_kv_write = k("mg_qk_norm_rope_kv_write")?;
        let attn_ring_gated = k("mg_attn_ring_gated")?;
        let lm_head_nvfp4_softcap = k("mg_lm_head_nvfp4_softcap")?;
        let lm_head_nvfp4_softcap_vec4 = k("mg_lm_head_nvfp4_softcap_vec4")?;
        let lm_head_bf16_softcap = k("mg_lm_head_bf16_softcap")?;
        let argmax_stage1 = k("mg_argmax_stage1")?;
        let argmax_stage2 = k("mg_argmax_stage2")?;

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
                let kv_bytes = kv_cap
                    .checked_mul(kv_dim)
                    .and_then(|n| n.checked_mul(2))
                    .ok_or_else(|| ModelError::Capacity("KV cache byte size overflow".into()))?;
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
                    q_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.self_attn.q_proj"), fmt)?,
                    k_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.self_attn.k_proj"), fmt)?,
                    v_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.self_attn.v_proj"), fmt)?,
                    attn_gate_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.self_attn.gate_proj"), fmt)?,
                    o_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.self_attn.o_proj"), fmt)?,
                    mlp_gate_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.mlp.gate_proj"), fmt)?,
                    mlp_up_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.mlp.up_proj"), fmt)?,
                    mlp_down_proj: DevLinear::upload(dev, &mut owned, w, &format!("{p}.mlp.down_proj"), fmt)?,
                    kv_cap,
                    window,
                    rope_theta: cfg.layer_rope_theta[i],
                    k_ring: alloc_zeroed(dev, &mut owned, kv_bytes)?,
                    v_ring: alloc_zeroed(dev, &mut owned, kv_bytes)?,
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
            let delta_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * h * 4)?;
            let mlp_gated_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * inter * 4)?;
            let mlp_up_buf = alloc_zeroed(dev, &mut owned, PREFILL_CHUNK * inter * 4)?;
            let logits_buf = alloc_zeroed(dev, &mut owned, cfg.vocab_size * 4)?;
            let argmax_vals_buf = alloc_zeroed(dev, &mut owned, ARGMAX_BLOCKS * 4)?;
            let argmax_ids_buf = alloc_zeroed(dev, &mut owned, ARGMAX_BLOCKS * 4)?;
            let argmax_out_buf = alloc_zeroed(dev, &mut owned, 4)?;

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
                delta_buf,
                mlp_gated_buf,
                mlp_up_buf,
                logits_buf,
                argmax_vals_buf,
                argmax_ids_buf,
                argmax_out_buf,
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
            delta_buf,
            mlp_gated_buf,
            mlp_up_buf,
            logits_buf,
            argmax_vals_buf,
            argmax_ids_buf,
            argmax_out_buf,
        ) = match build {
            Ok(v) => v,
            Err(e) => {
                for buf in owned {
                    let _ = dev.free(buf);
                }
                return Err(e);
            }
        };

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
            nvfp4_gemv_b1,
            nvfp4_gate_up_swiglu_b1,
            nvfp4_gemm,
            nvfp4_gemm_tc,
            nvfp4_gate_up_swiglu,
            silu_mul_inplace,
            bf16_gemm,
            bf16_gate_up_swiglu,
            qk_norm_rope_kv_write,
            attn_ring_gated,
            lm_head_nvfp4_softcap,
            lm_head_nvfp4_softcap_vec4,
            lm_head_bf16_softcap,
            argmax_stage1,
            argmax_stage2,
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
            delta_buf,
            mlp_gated_buf,
            mlp_up_buf,
            logits_buf,
            argmax_vals_buf,
            argmax_ids_buf,
            argmax_out_buf,
            owned,
        })
    }

    /// Bytes of weights + KV caches uploaded on the GPU.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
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
            DevLinear::Nvfp4 { codes, scales, scale2 } if batch >= TC_MIN_BATCH => {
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
                unsafe { self.nvfp4_gemm_tc.launch((r.div_ceil(128), b.div_ceil(16), 1), (256, 1, 1), &mut args) }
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

        let mut th = self.tok_ids_buf.handle;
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
                // SAFETY: `codes`, `scales`, `tok_ids_buf`, and `out_handle` are valid device
                // buffers and every token id was bounds-checked against `vocab_size`.
                unsafe { self.embed_nvfp4_norm.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
            DevLinear::Bf16 { weight } => {
                let mut wh = weight.handle;
                let mut args =
                    [ptr(&mut wh), ptr(&mut th), ptr(&mut oh), num(&mut h), real(&mut eps), num(&mut norm_flag)];
                // SAFETY: `weight`, `tok_ids_buf`, and `out_handle` are valid device buffers and
                // every token id was bounds-checked against `vocab_size`.
                unsafe { self.embed_bf16_norm.launch(grid, (256, 1, 1), &mut args) }.map_err(failed)
            }
        }
    }

    /// Runs `batch` (`1..=PREFILL_CHUNK`) embeddings already resident in `self.x_buf` through all
    /// decoder layers at positions `self.cached .. self.cached + batch`, and optionally computes
    /// softcapped logits for the LAST token in the chunk.
    fn forward_chunk(&mut self, batch: usize, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        let start_pos = self.cached;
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

        for li in 0..n_layers {
            let layer = &self.layers[li];

            // 1. Q, K, V, and attention output gate projections.
            self.launch_linear(layer.q_proj, self.normed_buf.handle, self.q_buf.handle, q_dim, h, batch)?;
            self.launch_linear(layer.k_proj, self.normed_buf.handle, self.k_buf.handle, kv_dim, h, batch)?;
            self.launch_linear(layer.v_proj, self.normed_buf.handle, self.v_buf.handle, kv_dim, h, batch)?;
            self.launch_linear(
                layer.attn_gate_proj,
                self.normed_buf.handle,
                self.attn_gate_buf.handle,
                q_dim,
                h,
                batch,
            )?;

            // 2. Weightless QK RMSNorm + qk_scale + optional RoPE + BF16 ring KV write.
            {
                let mut qh = self.q_buf.handle;
                let mut kh = self.k_buf.handle;
                let mut vh = self.v_buf.handle;
                let mut krh = layer.k_ring.handle;
                let mut vrh = layer.v_ring.handle;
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
                ];
                // SAFETY: all Q/K/V and ring buffers are sized for `batch` and `kv_cap`; `head_dim <= 128`.
                unsafe { self.qk_norm_rope_kv_write.launch((n_heads + n_kv, b_u32, 1), (128, 1, 1), &mut args) }
                    .map_err(failed)?;
            }

            // 3. Causal GQA over ring KV + fused sigmoid attention output gating.
            {
                let mut qh = self.q_buf.handle;
                let mut krh = layer.k_ring.handle;
                let mut vrh = layer.v_ring.handle;
                let mut gh = self.attn_gate_buf.handle;
                let mut oh = self.attended_buf.handle;
                let mut kv_cap = layer.kv_cap as u32;
                let mut window = layer.window as u32;
                let mut args = [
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
                // SAFETY: all attention buffers are valid device allocations sized for `batch` and `kv_cap`.
                unsafe { self.attn_ring_gated.launch((n_heads, b_u32, 1), (128, 1, 1), &mut args) }.map_err(failed)?;
            }

            // 4. O projection.
            self.launch_linear(layer.o_proj, self.attended_buf.handle, self.delta_buf.handle, h, q_dim, batch)?;

            // 5. Fused post-attention centered RMSNorm + residual + pre-FFN centered RMSNorm.
            {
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
            }

            // 6. SwiGLU MLP (Tensor Core gate + up + silu_mul for prefill, fused B<=7 GEMV otherwise) and down projection.
            if batch >= TC_MIN_BATCH && self.cfg.weight_format == MuseGlimmerWeightFormat::ModelOptNvfp4 {
                self.launch_linear(
                    layer.mlp_gate_proj,
                    self.normed_buf.handle,
                    self.mlp_gated_buf.handle,
                    inter,
                    h,
                    batch,
                )?;
                self.launch_linear(layer.mlp_up_proj, self.normed_buf.handle, self.mlp_up_buf.handle, inter, h, batch)?;
                let mut gh = self.mlp_gated_buf.handle;
                let mut uh = self.mlp_up_buf.handle;
                let mut n = (batch * inter) as u32;
                let mut args = [ptr(&mut gh), ptr(&mut uh), num(&mut n)];
                // SAFETY: `mlp_gated_buf` and `mlp_up_buf` both hold `batch * inter` floats.
                unsafe { self.silu_mul_inplace.launch((n.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                    .map_err(failed)?;
            } else {
                self.launch_gate_up_swiglu(layer, self.normed_buf.handle, self.mlp_gated_buf.handle, batch)?;
            }
            self.launch_linear(layer.mlp_down_proj, self.mlp_gated_buf.handle, self.delta_buf.handle, h, inter, batch)?;

            // 7. Fused post-FFN centered RMSNorm + residual + next layer input_norm (or final plain norm).
            {
                let (next_norm, pre_centered_val) = if li + 1 < n_layers {
                    (self.layers[li + 1].input_norm.handle, 1u32)
                } else {
                    (self.final_norm.handle, 0u32)
                };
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
                unsafe { self.post_norm_res_pre_norm.launch((b_u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
            }
        }

        self.cached = start_pos + batch;

        if !want_logits {
            return Ok(None);
        }

        // LM head on the LAST token row (`normed_buf + (batch - 1) * hidden * 4`) + softcap.
        self.launch_lm_head(batch)?;
        let mut raw = vec![0u8; self.cfg.vocab_size * 4];
        self.dev.download(&self.logits_buf, &mut raw).map_err(failed)?;
        let logits: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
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
        let mut lh = self.logits_buf.handle;
        let mut bvh = self.argmax_vals_buf.handle;
        let mut bih = self.argmax_ids_buf.handle;
        let mut outh = self.argmax_out_buf.handle;
        let mut vocab = self.cfg.vocab_size as u32;
        let mut n_blocks = ARGMAX_BLOCKS as u32;
        let mut args1 = [ptr(&mut lh), ptr(&mut bvh), ptr(&mut bih), num(&mut vocab)];
        // SAFETY: `logits_buf`, `argmax_vals_buf`, and `argmax_ids_buf` are valid device allocations.
        unsafe { self.argmax_stage1.launch((n_blocks, 1, 1), (256, 1, 1), &mut args1) }.map_err(failed)?;
        let mut args2 = [ptr(&mut bvh), ptr(&mut bih), ptr(&mut outh), num(&mut n_blocks)];
        // SAFETY: `argmax_vals_buf`, `argmax_ids_buf`, and `argmax_out_buf` are valid device allocations.
        unsafe { self.argmax_stage2.launch((1, 1, 1), (256, 1, 1), &mut args2) }.map_err(failed)?;
        let mut bytes = [0u8; 4];
        self.dev.download(&self.argmax_out_buf, &mut bytes).map_err(failed)?;
        Ok(u32::from_le_bytes(bytes))
    }
}

impl Drop for CudaMuseGlimmerOps<'_> {
    fn drop(&mut self) {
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
    }

    fn can_truncate_to(&self, pos: usize) -> bool {
        if pos > self.cached {
            return false;
        }
        self.layers
            .iter()
            .all(|l| l.window == 0 || self.cached <= pos.saturating_sub(l.window).saturating_add(l.kv_cap))
    }

    fn truncate(&mut self, pos: usize) -> Result<(), ModelError> {
        if !self.can_truncate_to(pos) {
            return Err(ModelError::Capacity(format!(
                "cannot truncate Muse-Glimmer KV cache from {} to {pos}",
                self.cached
            )));
        }
        self.cached = pos;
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
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            self.launch_embed(&tokens[offset..offset + chunk_len], self.x_buf.handle, true)?;
            let _ = self.forward_chunk(chunk_len, false)?;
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
        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == tokens.len();
            self.launch_embed(&tokens[offset..offset + chunk_len], self.x_buf.handle, true)?;
            let maybe_logits = self.forward_chunk(chunk_len, is_last)?;
            if is_last {
                return Ok(maybe_logits.expect("last chunk returns logits"));
            }
            offset += chunk_len;
        }
        unreachable!("tokens is non-empty")
    }
}

//! CUDA perception encoder for Muse-Glimmer-1.5 (`model.vision_tower.*`, `vision_adapter.*`,
//! `vision_projection`, `perception_emb_norm`).
//!
//! Supports both unquantized BF16 checkpoints and ModelOpt `MIXED_PRECISION` checkpoints:
//! - MXFP8 (`F8_E4M3` + `U8` E8M0 block-32 scales) `attn.{q_proj,k_proj,v_proj,proj}` and `mlp.fc2`
//!   via `mg_vit_mxfp8_gemm_tc` (`m16n8k16` BF16 Tensor Core MMA with fused bias + residual add);
//! - W4A16 NVFP4 (`group_size = 16`) `mlp.fc1` via `mg_nvfp4_gemm_tc` (`m16n8k16` Tensor Core MMA);
//! - BF16 `patch_embedding`, `vision_adapter.{fc1,fc2}`, and `vision_projection` via `Bf16Tiles`
//!   (chunked when `cols % 16 == 0`) or `mg_bf16_gemm`;
//! - BF16 Tensor Core bidirectional FlashAttention (`mg_vit_attend_seg_tc_d96`) for `head_dim == 96`,
//!   falling back to `vision_attend_seg` for other `head_dim <= 128`.
//!
//! Verified against the CPU reference `dluth_model::muse_glimmer::CpuMuseGlimmerVision`.

use crate::bf16_tiles::Bf16Tiles;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::matmat::Bf16Matrix;
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, Backend, Buffer};
use dluth_kernels::vision::{vision_cu_seqlens, GridThw};
use dluth_model::muse_glimmer::{
    muse_glimmer_pixel_shuffle_index, muse_glimmer_pos_embed_interpolation, muse_glimmer_position_ids,
    muse_glimmer_window_index, validate_vision_weights, CpuMuseGlimmerVision, MuseGlimmerConfig,
    MuseGlimmerVisionConfig, MuseGlimmerVisionEncoder, MuseGlimmerVisionLayerKind, MuseGlimmerWeightFormat,
};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;

const MAX_HEAD_DIM: usize = 128;
const ATTN_BQ: usize = 8;
const MG_TILE_B: usize = 8;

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

enum DevVisLinear {
    Bf16 { weight: Buffer, bias: Option<Buffer> },
    Mxfp8 { weight: Buffer, scales: Buffer, bias: Buffer },
    Nvfp4 { codes: Buffer, scales: Buffer, scale2: f32, bias: Buffer },
}

impl DevVisLinear {
    fn free_all(&self, dev: &CudaDevice) {
        match *self {
            Self::Bf16 { weight, bias } => {
                let _ = dev.free(weight);
                if let Some(b) = bias {
                    let _ = dev.free(b);
                }
            }
            Self::Mxfp8 { weight, scales, bias } => {
                let _ = dev.free(weight);
                let _ = dev.free(scales);
                let _ = dev.free(bias);
            }
            Self::Nvfp4 { codes, scales, bias, .. } => {
                let _ = dev.free(codes);
                let _ = dev.free(scales);
                let _ = dev.free(bias);
            }
        }
    }
}

struct DevVisLayer {
    norm1_w: Buffer,
    norm1_b: Buffer,
    q_proj: DevVisLinear,
    k_proj: DevVisLinear,
    v_proj: DevVisLinear,
    o_proj: DevVisLinear,
    norm2_w: Buffer,
    norm2_b: Buffer,
    fc1: DevVisLinear,
    fc2: DevVisLinear,
}

impl DevVisLayer {
    fn free_all(&self, dev: &CudaDevice) {
        let _ = dev.free(self.norm1_w);
        let _ = dev.free(self.norm1_b);
        self.q_proj.free_all(dev);
        self.k_proj.free_all(dev);
        self.v_proj.free_all(dev);
        self.o_proj.free_all(dev);
        let _ = dev.free(self.norm2_w);
        let _ = dev.free(self.norm2_b);
        self.fc1.free_all(dev);
        self.fc2.free_all(dev);
    }
}

struct TempBufs<'m> {
    dev: &'m CudaDevice,
    bufs: Vec<Buffer>,
}

impl<'m> TempBufs<'m> {
    fn new(dev: &'m CudaDevice) -> Self {
        Self { dev, bufs: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize) -> Result<Buffer, ModelError> {
        let b = self.dev.alloc(bytes.max(4)).map_err(|e| ModelError::Capacity(e.to_string()))?;
        self.bufs.push(b);
        Ok(b)
    }

    fn upload_bytes(&mut self, data: &[u8]) -> Result<Buffer, ModelError> {
        let b = self.alloc(data.len())?;
        self.dev.upload(&b, data).map_err(failed)?;
        Ok(b)
    }

    fn upload_f32s(&mut self, data: &[f32]) -> Result<Buffer, ModelError> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.upload_bytes(&bytes)
    }

    fn upload_u32s(&mut self, data: &[u32]) -> Result<Buffer, ModelError> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for &v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.upload_bytes(&bytes)
    }
}

impl Drop for TempBufs<'_> {
    fn drop(&mut self) {
        let _ = self.dev.synchronize();
        for b in self.bufs.drain(..) {
            let _ = self.dev.free(b);
        }
    }
}

fn upload_raw(
    dev: &CudaDevice,
    w: &Weights,
    name: &str,
    owned: &mut Vec<Buffer>,
) -> Result<(Buffer, usize), ModelError> {
    let bytes = w.bytes(name)?;
    let buf = dev.alloc(bytes.len()).map_err(|e| ModelError::Capacity(e.to_string()))?;
    owned.push(buf);
    dev.upload(&buf, bytes).map_err(failed)?;
    Ok((buf, bytes.len()))
}

fn upload_f32_from_bf16(
    dev: &CudaDevice,
    w: &Weights,
    name: &str,
    owned: &mut Vec<Buffer>,
) -> Result<(Buffer, usize), ModelError> {
    let bytes = w.bytes(name)?;
    if !bytes.len().is_multiple_of(2) {
        return Err(ModelError::Format(format!("{name}: odd BF16 byte length {}", bytes.len())));
    }
    let mut f32_bytes = Vec::new();
    f32_bytes
        .try_reserve_exact(bytes.len() * 2)
        .map_err(|_| ModelError::Capacity(format!("out of host memory widening {name}")))?;
    for &pair in bytes.as_chunks::<2>().0 {
        f32_bytes.extend_from_slice(&bf16_to_f32(u16::from_le_bytes(pair)).to_le_bytes());
    }
    let buf = dev.alloc(f32_bytes.len()).map_err(|e| ModelError::Capacity(e.to_string()))?;
    owned.push(buf);
    dev.upload(&buf, &f32_bytes).map_err(failed)?;
    Ok((buf, f32_bytes.len()))
}

fn read_f32_scalar(w: &Weights, name: &str) -> Result<f32, ModelError> {
    let bytes = w.bytes(name)?;
    if bytes.len() != 4 {
        return Err(ModelError::Format(format!("{name}: expected 4 F32 bytes, got {}", bytes.len())));
    }
    Ok(f32::from_le_bytes(bytes.try_into().expect("checked 4 bytes")))
}

fn load_mxfp8_or_bf16(
    dev: &CudaDevice,
    w: &Weights,
    prefix: &str,
    fmt: MuseGlimmerWeightFormat,
    owned: &mut Vec<Buffer>,
    bytes_acc: &mut usize,
) -> Result<DevVisLinear, ModelError> {
    let (bias, nb) = upload_f32_from_bf16(dev, w, &format!("{prefix}.bias"), owned)?;
    *bytes_acc += nb;
    match fmt {
        MuseGlimmerWeightFormat::Bf16 => {
            let (weight, nw) = upload_raw(dev, w, &format!("{prefix}.weight"), owned)?;
            *bytes_acc += nw;
            Ok(DevVisLinear::Bf16 { weight, bias: Some(bias) })
        }
        MuseGlimmerWeightFormat::ModelOptNvfp4 => {
            let (weight, nw) = upload_raw(dev, w, &format!("{prefix}.weight"), owned)?;
            let (scales, ns) = upload_raw(dev, w, &format!("{prefix}.weight_scale_inv"), owned)?;
            *bytes_acc += nw + ns;
            Ok(DevVisLinear::Mxfp8 { weight, scales, bias })
        }
    }
}

fn load_nvfp4_or_bf16(
    dev: &CudaDevice,
    w: &Weights,
    prefix: &str,
    fmt: MuseGlimmerWeightFormat,
    owned: &mut Vec<Buffer>,
    bytes_acc: &mut usize,
) -> Result<DevVisLinear, ModelError> {
    let (bias, nb) = upload_f32_from_bf16(dev, w, &format!("{prefix}.bias"), owned)?;
    *bytes_acc += nb;
    match fmt {
        MuseGlimmerWeightFormat::Bf16 => {
            let (weight, nw) = upload_raw(dev, w, &format!("{prefix}.weight"), owned)?;
            *bytes_acc += nw;
            Ok(DevVisLinear::Bf16 { weight, bias: Some(bias) })
        }
        MuseGlimmerWeightFormat::ModelOptNvfp4 => {
            let (codes, nw) = upload_raw(dev, w, &format!("{prefix}.weight"), owned)?;
            let (scales, ns) = upload_raw(dev, w, &format!("{prefix}.weight_scale"), owned)?;
            let scale2 = read_f32_scalar(w, &format!("{prefix}.weight_scale_2"))?;
            *bytes_acc += nw + ns;
            Ok(DevVisLinear::Nvfp4 { codes, scales, scale2, bias })
        }
    }
}

/// Loaded CUDA Muse-Glimmer ViT-G/14 perception encoder.
pub struct CudaMuseGlimmerVision<'m> {
    dev: &'m CudaDevice,
    tiles: Bf16Tiles<'m>,
    bf16_gemm: Kernel<'m>,
    nvfp4_gemm_tc: Kernel<'m>,
    mxfp8_gemm_tc: Kernel<'m>,
    add_pos_embed: Kernel<'m>,
    layernorm: Kernel<'m>,
    permute_rows: Kernel<'m>,
    axial_rope_qk: Kernel<'m>,
    attend_seg: Kernel<'m>,
    attend_seg_tc_d96: Kernel<'m>,
    add_bias: Kernel<'m>,
    add_bias_residual: Kernel<'m>,
    bias_gelu_exact: Kernel<'m>,
    gelu_exact: Kernel<'m>,
    pixel_shuffle: Kernel<'m>,
    rmsnorm_plain: Kernel<'m>,

    cfg: MuseGlimmerVisionConfig,
    text_hidden_size: usize,
    text_rms_norm_eps: f32,
    patch_embed_w: Buffer,
    pos_embed: Buffer,
    ln_pre_w: Buffer,
    ln_pre_b: Buffer,
    layers: Vec<DevVisLayer>,
    ln_post_w: Buffer,
    ln_post_b: Buffer,
    adapter_fc1_w: Buffer,
    adapter_fc2_w: Buffer,
    vision_proj_w: Buffer,
    weight_bytes: usize,
}

impl Drop for CudaMuseGlimmerVision<'_> {
    fn drop(&mut self) {
        let _ = self.dev.synchronize();
        for l in &self.layers {
            l.free_all(self.dev);
        }
        for b in [
            self.patch_embed_w,
            self.pos_embed,
            self.ln_pre_w,
            self.ln_pre_b,
            self.ln_post_w,
            self.ln_post_b,
            self.adapter_fc1_w,
            self.adapter_fc2_w,
            self.vision_proj_w,
        ] {
            let _ = self.dev.free(b);
        }
    }
}

impl<'m> CudaMuseGlimmerVision<'m> {
    /// Validates and uploads the Muse-Glimmer vision tower, adapter, and projection weights to `dev`.
    pub fn load(
        dev: &'m CudaDevice,
        module: &'m Module<'m>,
        cfg: &MuseGlimmerConfig,
        weights: &Weights,
    ) -> Result<Self, ModelError> {
        let vis = cfg
            .vision
            .as_ref()
            .ok_or_else(|| ModelError::Unsupported("checkpoint has no vision_config".into()))?
            .clone();
        let head_dim = vis.head_dim();
        if head_dim > MAX_HEAD_DIM {
            return Err(ModelError::Unsupported(format!(
                "Muse-Glimmer vision head_dim {head_dim} exceeds CUDA kernel limit of {MAX_HEAD_DIM}"
            )));
        }
        validate_vision_weights(weights, cfg)?;

        let tiles = Bf16Tiles::new(dev, module).map_err(failed)?;
        let k = |name: &str| module.kernel(name).map_err(failed);
        let bf16_gemm = k("mg_bf16_gemm")?;
        let nvfp4_gemm_tc = k("mg_nvfp4_gemm_tc")?;
        let mxfp8_gemm_tc = k("mg_vit_mxfp8_gemm_tc")?;
        let add_pos_embed = k("mg_vit_add_pos_embed")?;
        let layernorm = k("vision_layernorm_f32")?;
        let permute_rows = k("mg_vit_permute_rows")?;
        let axial_rope_qk = k("mg_vit_axial_rope_qk")?;
        let attend_seg = k("vision_attend_seg")?;
        let attend_seg_tc_d96 = k("mg_vit_attend_seg_tc_d96")?;
        let add_bias = k("vision_add_bias")?;
        let add_bias_residual = k("vision_add_bias_residual")?;
        let bias_gelu_exact = k("vision_bias_gelu_exact")?;
        let gelu_exact = k("mg_vit_gelu_exact")?;
        let pixel_shuffle = k("mg_vit_pixel_shuffle")?;
        let rmsnorm_plain = k("mg_vit_rmsnorm_plain")?;

        let mut owned: Vec<Buffer> = Vec::new();
        let mut weight_bytes = 0usize;
        let load_res = (|| -> Result<_, ModelError> {
            let fmt = cfg.weight_format;
            let vt = "model.vision_tower";
            let (patch_embed_w, n) =
                upload_raw(dev, weights, &format!("{vt}.patch_embedder.patch_embedding.weight"), &mut owned)?;
            weight_bytes += n;
            let (pos_embed, n) = upload_f32_from_bf16(
                dev,
                weights,
                &format!("{vt}.patch_embedder.position_embedding_table.weight"),
                &mut owned,
            )?;
            weight_bytes += n;
            let (ln_pre_w, n) = upload_f32_from_bf16(dev, weights, &format!("{vt}.ln_pre.weight"), &mut owned)?;
            weight_bytes += n;
            let (ln_pre_b, n) = upload_f32_from_bf16(dev, weights, &format!("{vt}.ln_pre.bias"), &mut owned)?;
            weight_bytes += n;

            let mut layers = Vec::with_capacity(vis.num_hidden_layers);
            for i in 0..vis.num_hidden_layers {
                let p = format!("{vt}.layers.{i}");
                let (norm1_w, n1) = upload_f32_from_bf16(dev, weights, &format!("{p}.norm1.weight"), &mut owned)?;
                let (norm1_b, n2) = upload_f32_from_bf16(dev, weights, &format!("{p}.norm1.bias"), &mut owned)?;
                let (norm2_w, n3) = upload_f32_from_bf16(dev, weights, &format!("{p}.norm2.weight"), &mut owned)?;
                let (norm2_b, n4) = upload_f32_from_bf16(dev, weights, &format!("{p}.norm2.bias"), &mut owned)?;
                weight_bytes += n1 + n2 + n3 + n4;
                let q_proj =
                    load_mxfp8_or_bf16(dev, weights, &format!("{p}.attn.q_proj"), fmt, &mut owned, &mut weight_bytes)?;
                let k_proj =
                    load_mxfp8_or_bf16(dev, weights, &format!("{p}.attn.k_proj"), fmt, &mut owned, &mut weight_bytes)?;
                let v_proj =
                    load_mxfp8_or_bf16(dev, weights, &format!("{p}.attn.v_proj"), fmt, &mut owned, &mut weight_bytes)?;
                let o_proj =
                    load_mxfp8_or_bf16(dev, weights, &format!("{p}.attn.proj"), fmt, &mut owned, &mut weight_bytes)?;
                let fc1 =
                    load_nvfp4_or_bf16(dev, weights, &format!("{p}.mlp.fc1"), fmt, &mut owned, &mut weight_bytes)?;
                let fc2 =
                    load_mxfp8_or_bf16(dev, weights, &format!("{p}.mlp.fc2"), fmt, &mut owned, &mut weight_bytes)?;
                layers.push(DevVisLayer {
                    norm1_w,
                    norm1_b,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    norm2_w,
                    norm2_b,
                    fc1,
                    fc2,
                });
            }

            let (ln_post_w, n) = upload_f32_from_bf16(dev, weights, &format!("{vt}.ln_post.weight"), &mut owned)?;
            weight_bytes += n;
            let (ln_post_b, n) = upload_f32_from_bf16(dev, weights, &format!("{vt}.ln_post.bias"), &mut owned)?;
            weight_bytes += n;
            let (adapter_fc1_w, n) = upload_raw(dev, weights, "model.vision_adapter.fc1.weight", &mut owned)?;
            weight_bytes += n;
            let (adapter_fc2_w, n) = upload_raw(dev, weights, "model.vision_adapter.fc2.weight", &mut owned)?;
            weight_bytes += n;
            let (vision_proj_w, n) = upload_raw(dev, weights, "model.vision_projection.weight", &mut owned)?;
            weight_bytes += n;

            Ok((
                patch_embed_w,
                pos_embed,
                ln_pre_w,
                ln_pre_b,
                layers,
                ln_post_w,
                ln_post_b,
                adapter_fc1_w,
                adapter_fc2_w,
                vision_proj_w,
            ))
        })();

        let (
            patch_embed_w,
            pos_embed,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1_w,
            adapter_fc2_w,
            vision_proj_w,
        ) = match load_res {
            Ok(v) => v,
            Err(e) => {
                for b in owned {
                    let _ = dev.free(b);
                }
                return Err(e);
            }
        };

        Ok(Self {
            dev,
            tiles,
            bf16_gemm,
            nvfp4_gemm_tc,
            mxfp8_gemm_tc,
            add_pos_embed,
            layernorm,
            permute_rows,
            axial_rope_qk,
            attend_seg,
            attend_seg_tc_d96,
            add_bias,
            add_bias_residual,
            bias_gelu_exact,
            gelu_exact,
            pixel_shuffle,
            rmsnorm_plain,
            cfg: vis,
            text_hidden_size: cfg.hidden_size,
            text_rms_norm_eps: cfg.rms_norm_eps,
            patch_embed_w,
            pos_embed,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1_w,
            adapter_fc2_w,
            vision_proj_w,
            weight_bytes,
        })
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_bf16_linear(
        &self,
        w_buf: &Buffer,
        rows: usize,
        cols: usize,
        x_buf: &Buffer,
        n: usize,
        y_buf: &Buffer,
        packed_buf: &Buffer,
    ) -> Result<(), CudaError> {
        if Bf16Tiles::takes(cols) {
            let mat = Bf16Matrix { buffer: w_buf, offset: 0, rows, cols };
            let mut done = 0usize;
            while done < n {
                let chunk = (n - done).min(crate::bf16_tiles::MAX_VECTORS);
                let x_slice = Floats { buffer: x_buf, at: done * cols, len: chunk * cols };
                let y_slice = Floats { buffer: y_buf, at: done * rows, len: chunk * rows };
                self.tiles.pack(x_slice, cols, chunk, packed_buf)?;
                self.tiles.product_wide(mat, packed_buf, chunk, y_slice)?;
                done += chunk;
            }
            return Ok(());
        }
        let mut pw = w_buf.handle;
        let mut px = x_buf.handle;
        let mut py = y_buf.handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = n as u32;
        let mut args = [ptr(&mut pw), ptr(&mut px), ptr(&mut py), num(&mut r), num(&mut c), num(&mut b)];
        let grid = (r.div_ceil(8), b.div_ceil(MG_TILE_B as u32), 1);
        // SAFETY: `w_buf`, `x_buf`, and `y_buf` hold `(rows, cols)` BF16, `(n, cols)` F32, and `(n, rows)` F32.
        unsafe { self.bf16_gemm.launch(grid, (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_vis_linear(
        &self,
        lin: &DevVisLinear,
        rows: usize,
        cols: usize,
        x_buf: &Buffer,
        n: usize,
        y_buf: &Buffer,
        packed_buf: &Buffer,
        add_residual: bool,
        scratch_buf: &Buffer,
    ) -> Result<(), CudaError> {
        match lin {
            DevVisLinear::Mxfp8 { weight, scales, bias } => {
                let mut pw = weight.handle;
                let mut ps = scales.handle;
                let mut pb = bias.handle;
                let mut px = x_buf.handle;
                let mut py = y_buf.handle;
                let mut r = rows as u32;
                let mut c = cols as u32;
                let mut b = n as u32;
                let mut res = u32::from(add_residual);
                let mut args = [
                    ptr(&mut pw),
                    ptr(&mut ps),
                    ptr(&mut pb),
                    ptr(&mut px),
                    ptr(&mut py),
                    num(&mut r),
                    num(&mut c),
                    num(&mut b),
                    num(&mut res),
                ];
                let grid = (r.div_ceil(64), b.div_ceil(64), 1);
                // SAFETY: `weight`, `scales`, `bias`, `x_buf`, `y_buf` cover `(rows, cols, n)` with `cols % 32 == 0`.
                unsafe { self.mxfp8_gemm_tc.launch(grid, (256, 1, 1), &mut args) }
            }
            DevVisLinear::Nvfp4 { codes, scales, scale2, bias } => {
                let target = if add_residual { scratch_buf } else { y_buf };
                let mut pc = codes.handle;
                let mut ps = scales.handle;
                let mut s2 = *scale2;
                let mut px = x_buf.handle;
                let mut py = target.handle;
                let mut r = rows as u32;
                let mut c = cols as u32;
                let mut b = n as u32;
                let mut args = [
                    ptr(&mut pc),
                    ptr(&mut ps),
                    real(&mut s2),
                    ptr(&mut px),
                    ptr(&mut py),
                    num(&mut r),
                    num(&mut c),
                    num(&mut b),
                ];
                // SAFETY: `codes`, `scales`, `x_buf`, `target` cover `(rows, cols, n)` with `cols % 16 == 0`.
                unsafe { self.nvfp4_gemm_tc.launch((r.div_ceil(64), b.div_ceil(64), 1), (256, 1, 1), &mut args) }?;
                if add_residual {
                    self.launch_add_bias_residual(y_buf, scratch_buf, bias, n, rows)
                } else {
                    self.launch_unary_bias(&self.add_bias, y_buf, bias, n, rows)
                }
            }
            DevVisLinear::Bf16 { weight, bias } => {
                let target = if add_residual { scratch_buf } else { y_buf };
                self.launch_bf16_linear(weight, rows, cols, x_buf, n, target, packed_buf)?;
                if let Some(b_buf) = bias {
                    if add_residual {
                        self.launch_add_bias_residual(y_buf, scratch_buf, b_buf, n, rows)
                    } else {
                        self.launch_unary_bias(&self.add_bias, y_buf, b_buf, n, rows)
                    }
                } else {
                    Ok(())
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fc1_gelu(
        &self,
        fc1: &DevVisLinear,
        inter: usize,
        hidden: usize,
        x_buf: &Buffer,
        n: usize,
        y_buf: &Buffer,
        packed_buf: &Buffer,
    ) -> Result<(), CudaError> {
        match fc1 {
            DevVisLinear::Nvfp4 { codes, scales, scale2, bias } => {
                let mut pc = codes.handle;
                let mut ps = scales.handle;
                let mut s2 = *scale2;
                let mut px = x_buf.handle;
                let mut py = y_buf.handle;
                let mut r = inter as u32;
                let mut c = hidden as u32;
                let mut b = n as u32;
                let mut args = [
                    ptr(&mut pc),
                    ptr(&mut ps),
                    real(&mut s2),
                    ptr(&mut px),
                    ptr(&mut py),
                    num(&mut r),
                    num(&mut c),
                    num(&mut b),
                ];
                // SAFETY: `codes`, `scales`, `x_buf`, `y_buf` cover `(inter, hidden, n)` with `hidden % 16 == 0`.
                unsafe { self.nvfp4_gemm_tc.launch((r.div_ceil(64), b.div_ceil(64), 1), (256, 1, 1), &mut args) }?;
                self.launch_unary_bias(&self.bias_gelu_exact, y_buf, bias, n, inter)
            }
            DevVisLinear::Bf16 { weight, bias } => {
                self.launch_bf16_linear(weight, inter, hidden, x_buf, n, y_buf, packed_buf)?;
                if let Some(b_buf) = bias {
                    self.launch_unary_bias(&self.bias_gelu_exact, y_buf, b_buf, n, inter)
                } else {
                    self.launch_gelu_exact(y_buf, n * inter)
                }
            }
            DevVisLinear::Mxfp8 { .. } => unreachable!("mlp.fc1 is never MXFP8"),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_layernorm(
        &self,
        x: &Buffer,
        w: &Buffer,
        b: &Buffer,
        out: &Buffer,
        n_tokens: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let (mut px, mut pw, mut pb, mut po) = (x.handle, w.handle, b.handle, out.handle);
        let (mut n_u, mut d_u, mut e_f) = (n_tokens as u32, dim as u32, eps);
        let mut args =
            [ptr(&mut px), ptr(&mut pw), ptr(&mut pb), ptr(&mut po), num(&mut n_u), num(&mut d_u), real(&mut e_f)];
        // SAFETY: buffers match `vision_layernorm_f32` sizes `(n_tokens, dim)` and `(dim,)`.
        unsafe { self.layernorm.launch((n_tokens as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    fn launch_add_bias_residual(
        &self,
        residual: &Buffer,
        x: &Buffer,
        bias: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let (mut pr, mut px, mut pb) = (residual.handle, x.handle, bias.handle);
        let (mut r_u, mut c_u) = (rows as u32, cols as u32);
        let mut args = [ptr(&mut pr), ptr(&mut px), ptr(&mut pb), num(&mut r_u), num(&mut c_u)];
        let blocks = (rows * cols).div_ceil(256) as u32;
        // SAFETY: `residual` and `x` hold `rows * cols` floats; `bias` holds `cols` floats.
        unsafe { self.add_bias_residual.launch((blocks, 1, 1), (256, 1, 1), &mut args) }
    }

    fn launch_unary_bias(
        &self,
        kernel: &Kernel<'m>,
        x: &Buffer,
        bias: &Buffer,
        rows: usize,
        cols: usize,
    ) -> Result<(), CudaError> {
        let (mut px, mut pb) = (x.handle, bias.handle);
        let (mut r_u, mut c_u) = (rows as u32, cols as u32);
        let mut args = [ptr(&mut px), ptr(&mut pb), num(&mut r_u), num(&mut c_u)];
        let blocks = (rows * cols).div_ceil(256) as u32;
        // SAFETY: `x` holds `rows * cols` floats and `bias` holds `cols` floats.
        unsafe { kernel.launch((blocks, 1, 1), (256, 1, 1), &mut args) }
    }

    fn launch_gelu_exact(&self, x: &Buffer, n: usize) -> Result<(), CudaError> {
        let mut px = x.handle;
        let mut n_u = n as u32;
        let mut args = [ptr(&mut px), num(&mut n_u)];
        let blocks = n.div_ceil(256) as u32;
        // SAFETY: `x` holds `n` floats.
        unsafe { self.gelu_exact.launch((blocks, 1, 1), (256, 1, 1), &mut args) }
    }

    fn launch_permute_rows(
        &self,
        src: &Buffer,
        dst: &Buffer,
        index: &Buffer,
        n_rows: usize,
        dim: usize,
    ) -> Result<(), CudaError> {
        let (mut ps, mut pd, mut pi) = (src.handle, dst.handle, index.handle);
        let (mut r_u, mut d_u) = (n_rows as u32, dim as u32);
        let mut args = [ptr(&mut ps), ptr(&mut pd), ptr(&mut pi), num(&mut r_u), num(&mut d_u)];
        let blocks = (n_rows * dim).div_ceil(256) as u32;
        // SAFETY: `src` and `dst` hold `n_rows * dim` floats; `index` holds `n_rows` valid row indices `< n_rows`.
        unsafe { self.permute_rows.launch((blocks, 1, 1), (256, 1, 1), &mut args) }
    }
}

impl MuseGlimmerVisionEncoder for CudaMuseGlimmerVision<'_> {
    fn config(&self) -> &MuseGlimmerVisionConfig {
        &self.cfg
    }

    fn text_hidden_size(&self) -> usize {
        self.text_hidden_size
    }

    fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError> {
        let seq = CpuMuseGlimmerVision::validate_inputs(&self.cfg, patches, grids)?;
        let d = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.head_dim();
        let patch_dim = self.cfg.patch_input_dim();
        let merge = self.cfg.merge_size;
        let m2 = merge * merge;
        let n_merged = seq / m2;
        let out_h = self.cfg.out_hidden_size;
        let proj_h = self.cfg.projector_hidden_size;
        let text_h = self.text_hidden_size;
        let eps = self.cfg.layer_norm_eps;
        let theta = self.cfg.rope_theta;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Precompute geometry on host.
        let interp = muse_glimmer_pos_embed_interpolation(grids, self.cfg.pos_emb_height);
        let mut interp_idx = Vec::with_capacity(seq * 4);
        let mut interp_wts = Vec::with_capacity(seq * 4);
        for &(ids, wts) in &interp {
            for k in 0..4 {
                interp_idx.push(ids[k] as u32);
                interp_wts.push(wts[k]);
            }
        }
        let cu_full = vision_cu_seqlens(grids);
        let (win_idx, rev_idx, cu_window) = muse_glimmer_window_index(grids, self.cfg.pos_emb_height);
        let pos_ids = muse_glimmer_position_ids(grids, &win_idx);
        let pos_ids_flat: Vec<u32> = pos_ids.iter().flat_map(|&[p0, p1]| [p0 as u32, p1 as u32]).collect();
        let win_u32: Vec<u32> = win_idx.iter().map(|&i| i as u32).collect();
        let rev_u32: Vec<u32> = rev_idx.iter().map(|&i| i as u32).collect();
        let shuffle_u32: Vec<u32> = muse_glimmer_pixel_shuffle_index(grids, merge).iter().map(|&i| i as u32).collect();

        let mut tmp = TempBufs::new(self.dev);
        let patches_d = tmp.upload_f32s(patches)?;
        let interp_idx_d = tmp.upload_u32s(&interp_idx)?;
        let interp_wts_d = tmp.upload_f32s(&interp_wts)?;
        let win_idx_d = tmp.upload_u32s(&win_u32)?;
        let rev_idx_d = tmp.upload_u32s(&rev_u32)?;
        let pos_ids_d = tmp.upload_u32s(&pos_ids_flat)?;
        let shuffle_d = tmp.upload_u32s(&shuffle_u32)?;

        let hidden_d = tmp.alloc(seq * d * 4)?;
        let normed_d = tmp.alloc(seq * d * 4)?;
        let q_d = tmp.alloc(seq * d * 4)?;
        let k_d = tmp.alloc(seq * d * 4)?;
        let v_d = tmp.alloc(seq * d * 4)?;
        let attn_d = tmp.alloc(seq * d * 4)?;
        let scratch_d = tmp.alloc(seq * d * 4)?;
        let mlp_mid_d = tmp.alloc(seq * inter * 4)?;

        let shuffled_d = tmp.alloc(n_merged * out_h * 4)?;
        let adapter1_d = tmp.alloc(n_merged * proj_h * 4)?;
        let adapter2_d = tmp.alloc(n_merged * proj_h * 4)?;
        let out_d = tmp.alloc(n_merged * text_h * 4)?;

        let max_tile_cols = d.max(inter).max(out_h).max(proj_h);
        let max_tile_n = seq.max(n_merged).min(crate::bf16_tiles::MAX_VECTORS);
        let packed_d = tmp.alloc(Bf16Tiles::packed_bytes(max_tile_cols, max_tile_n))?;

        // 1. Patch embedding + 4-tap bilinear interpolated position embeddings.
        self.launch_bf16_linear(&self.patch_embed_w, d, patch_dim, &patches_d, seq, &hidden_d, &packed_d)
            .map_err(failed)?;
        {
            let (mut px, mut pp, mut pi, mut pw) =
                (hidden_d.handle, self.pos_embed.handle, interp_idx_d.handle, interp_wts_d.handle);
            let (mut np_u, mut h_u) = (seq as u32, d as u32);
            let mut args = [ptr(&mut px), ptr(&mut pp), ptr(&mut pi), ptr(&mut pw), num(&mut np_u), num(&mut h_u)];
            let blocks = (seq * d).div_ceil(256) as u32;
            // SAFETY: buffers match `mg_vit_add_pos_embed` dimensions; indices are `< pos_emb_height^2`.
            unsafe { self.add_pos_embed.launch((blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        // 2. ln_pre -> permute into window order.
        self.launch_layernorm(&hidden_d, &self.ln_pre_w, &self.ln_pre_b, &normed_d, seq, d, eps).map_err(failed)?;
        self.launch_permute_rows(&normed_d, &hidden_d, &win_idx_d, seq, d).map_err(failed)?;

        // 3. 50 pre-LN encoder layers.
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            self.launch_layernorm(&hidden_d, &layer.norm1_w, &layer.norm1_b, &normed_d, seq, d, eps).map_err(failed)?;
            self.launch_vis_linear(&layer.q_proj, d, d, &normed_d, seq, &q_d, &packed_d, false, &scratch_d)
                .map_err(failed)?;
            self.launch_vis_linear(&layer.k_proj, d, d, &normed_d, seq, &k_d, &packed_d, false, &scratch_d)
                .map_err(failed)?;
            self.launch_vis_linear(&layer.v_proj, d, d, &normed_d, seq, &v_d, &packed_d, false, &scratch_d)
                .map_err(failed)?;

            // Axial 2D RoPE on Q and K.
            {
                let (mut pq, mut pk, mut pp) = (q_d.handle, k_d.handle, pos_ids_d.handle);
                let (mut nt_u, mut nh_u, mut hd_u, mut th_f) = (seq as u32, heads as u32, head_dim as u32, theta);
                let mut args = [
                    ptr(&mut pq),
                    ptr(&mut pk),
                    ptr(&mut pp),
                    num(&mut nt_u),
                    num(&mut nh_u),
                    num(&mut hd_u),
                    real(&mut th_f),
                ];
                // SAFETY: `q_d` and `k_d` hold `seq * heads * head_dim` floats; `pos_ids_d` holds `seq * 2` u32s.
                unsafe { self.axial_rope_qk.launch((heads as u32, seq as u32, 1), (128, 1, 1), &mut args) }
                    .map_err(failed)?;
            }

            // Bidirectional attention over window or full frame segments.
            let cu = match self.cfg.layer_types[layer_idx] {
                MuseGlimmerVisionLayerKind::WindowAttention => &cu_window,
                MuseGlimmerVisionLayerKind::FullAttention => &cu_full,
            };
            for seg in cu.windows(2) {
                let (start, end) = (seg[0], seg[1]);
                let seg_len = end - start;
                if seg_len == 0 {
                    continue;
                }
                let (mut pq, mut pk, mut pv, mut pout) = (q_d.handle, k_d.handle, v_d.handle, attn_d.handle);
                let (mut s_u, mut e_u, mut nh_u, mut sc) = (start as u32, end as u32, heads as u32, scale);
                if head_dim == 96 {
                    let mut args = [
                        ptr(&mut pq),
                        ptr(&mut pk),
                        ptr(&mut pv),
                        ptr(&mut pout),
                        num(&mut s_u),
                        num(&mut e_u),
                        num(&mut nh_u),
                        real(&mut sc),
                    ];
                    let q_blocks = seg_len.div_ceil(128) as u32;
                    // SAFETY: `head_dim == 96`, `start < end <= seq`, and Q/K/V/out cover `seq * heads * 96` floats.
                    unsafe { self.attend_seg_tc_d96.launch((heads as u32, q_blocks, 1), (256, 1, 1), &mut args) }
                        .map_err(failed)?;
                } else {
                    let mut hd_u = head_dim as u32;
                    let mut args = [
                        ptr(&mut pq),
                        ptr(&mut pk),
                        ptr(&mut pv),
                        ptr(&mut pout),
                        num(&mut s_u),
                        num(&mut e_u),
                        num(&mut nh_u),
                        num(&mut hd_u),
                        real(&mut sc),
                    ];
                    let q_blocks = seg_len.div_ceil(ATTN_BQ) as u32;
                    // SAFETY: `head_dim <= MAX_HEAD_DIM`, `start < end <= seq`, Q/K/V/out cover `seq * heads * head_dim`.
                    unsafe {
                        self.attend_seg.launch((heads as u32, q_blocks, 1), ((ATTN_BQ * 32) as u32, 1, 1), &mut args)
                    }
                    .map_err(failed)?;
                }
            }

            // o_proj + bias + residual into hidden_d.
            self.launch_vis_linear(&layer.o_proj, d, d, &attn_d, seq, &hidden_d, &packed_d, true, &scratch_d)
                .map_err(failed)?;

            // norm2 -> fc1 + bias + exact GELU -> fc2 + bias + residual into hidden_d.
            self.launch_layernorm(&hidden_d, &layer.norm2_w, &layer.norm2_b, &normed_d, seq, d, eps).map_err(failed)?;
            self.launch_fc1_gelu(&layer.fc1, inter, d, &normed_d, seq, &mlp_mid_d, &packed_d).map_err(failed)?;
            self.launch_vis_linear(&layer.fc2, d, inter, &mlp_mid_d, seq, &hidden_d, &packed_d, true, &scratch_d)
                .map_err(failed)?;
        }

        // 4. Unpermute window order + ln_post.
        self.launch_permute_rows(&hidden_d, &scratch_d, &rev_idx_d, seq, d).map_err(failed)?;
        self.launch_layernorm(&scratch_d, &self.ln_post_w, &self.ln_post_b, &normed_d, seq, d, eps).map_err(failed)?;

        // 5. pixel_shuffle -> `(n_merged, d * m2)` channel-major `(D, m2)`.
        {
            let (mut ps, mut pd, mut pi) = (normed_d.handle, shuffled_d.handle, shuffle_d.handle);
            let (mut nm_u, mut m2_u, mut d_u) = (n_merged as u32, m2 as u32, d as u32);
            let mut args = [ptr(&mut ps), ptr(&mut pd), ptr(&mut pi), num(&mut nm_u), num(&mut m2_u), num(&mut d_u)];
            let blocks = (n_merged * out_h).div_ceil(256) as u32;
            // SAFETY: `normed_d` holds `seq * d`, `shuffled_d` holds `n_merged * d * m2`, `shuffle_d` holds `seq` indices `< seq`.
            unsafe { self.pixel_shuffle.launch((blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        // 6. vision_adapter: gelu(fc2(gelu(fc1(x)))), no bias.
        self.launch_bf16_linear(&self.adapter_fc1_w, proj_h, out_h, &shuffled_d, n_merged, &adapter1_d, &packed_d)
            .map_err(failed)?;
        self.launch_gelu_exact(&adapter1_d, n_merged * proj_h).map_err(failed)?;
        self.launch_bf16_linear(&self.adapter_fc2_w, proj_h, proj_h, &adapter1_d, n_merged, &adapter2_d, &packed_d)
            .map_err(failed)?;
        self.launch_gelu_exact(&adapter2_d, n_merged * proj_h).map_err(failed)?;

        // 7. vision_projection -> perception_emb_norm (weightless RMSNorm with text rms_norm_eps).
        self.launch_bf16_linear(&self.vision_proj_w, text_h, proj_h, &adapter2_d, n_merged, &out_d, &packed_d)
            .map_err(failed)?;
        {
            let mut po = out_d.handle;
            let (mut nt_u, mut d_u, mut eps_f) = (n_merged as u32, text_h as u32, self.text_rms_norm_eps);
            let mut args = [ptr(&mut po), num(&mut nt_u), num(&mut d_u), real(&mut eps_f)];
            // SAFETY: `out_d` holds `n_merged * text_h` floats.
            unsafe { self.rmsnorm_plain.launch((n_merged as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        self.dev.synchronize().map_err(failed)?;
        let mut raw = vec![0u8; n_merged * text_h * 4];
        self.dev.download(&out_d, &mut raw).map_err(failed)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }
}

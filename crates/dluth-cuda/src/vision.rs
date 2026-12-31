//! CUDA Vision Transformer for Qwen4 (`model.visual.*`).
//!
//! Keeps all seven linear projections in stored BF16 and multiplies them on tensor cores via
//! `Bf16Tiles` (`bf16_tiles_g128`), running LayerNorm, bilinear `pos_embed`, axial 2D RoPE,
//! tiled bidirectional attention, and GELU in `kernels/vision.cu`. Checked against the CPU
//! reference `dluth_model::qwen4::Qwen4Vision`.

use crate::bf16_tiles::Bf16Tiles;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::matmat::{Bf16Matrix, Matmat, MAX_BATCH as MATMAT_MAX_BATCH};
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, Backend, Buffer};
use dluth_kernels::vision::{pos_embed_interpolation, vision_cu_seqlens, vision_position_ids, GridThw};
use dluth_model::qwen4::config::{validate_vision_weights, Qwen4VisionConfig};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;

/// Maximum attention head dimension supported by `vision_attend_seg` (`VISION_ATTN_DIM_MAX`).
const MAX_HEAD_DIM: usize = 128;
/// Query warps per CTA in `vision_attend_seg` (`VISION_ATTN_BQ`).
const ATTN_BQ: usize = 8;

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

/// Estimates the device memory (in bytes) needed to hold `model.visual.*` weights.
pub fn estimate_vision_bytes(cfg: &Qwen4VisionConfig) -> Result<usize, ModelError> {
    let mul = |a: usize, b: usize| {
        a.checked_mul(b).ok_or_else(|| ModelError::Capacity("estimated vision device memory overflows".into()))
    };
    let add = |a: usize, b: usize| {
        a.checked_add(b).ok_or_else(|| ModelError::Capacity("estimated vision device memory overflows".into()))
    };
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let patch_dim = mul(mul(cfg.in_channels, cfg.temporal_patch_size)?, mul(cfg.patch_size, cfg.patch_size)?)?;
    let merged_h = mul(h, mul(cfg.spatial_merge_size, cfg.spatial_merge_size)?)?;

    // BF16 weights: patch_embed, per-block (qkv + proj + fc1 + fc2), merger (fc1 + fc2).
    let mut bf16_elems = mul(h, patch_dim)?;
    let block_bf16 = add(add(mul(mul(3, h)?, h)?, mul(h, h)?)?, add(mul(inter, h)?, mul(h, inter)?)?)?;
    bf16_elems = add(bf16_elems, mul(cfg.depth, block_bf16)?)?;
    bf16_elems = add(bf16_elems, add(mul(merged_h, merged_h)?, mul(cfg.out_hidden_size, merged_h)?)?)?;

    // F32 weights: pos_embed, biases, and LayerNorm params.
    let mut f32_elems = add(mul(cfg.num_position_embeddings, h)?, h)?;
    let block_f32 = add(add(mul(4, h)?, mul(4, h)?)?, add(inter, h)?)?;
    f32_elems = add(f32_elems, mul(cfg.depth, block_f32)?)?;
    f32_elems = add(f32_elems, add(mul(2, h)?, add(merged_h, cfg.out_hidden_size)?)?)?;

    add(mul(bf16_elems, 2)?, mul(f32_elems, 4)?)
}

/// Device buffers for one ViT block.
struct DeviceBlock {
    norm1_w: Buffer,
    norm1_b: Buffer,
    qkv_w: Buffer,
    qkv_b: Buffer,
    proj_w: Buffer,
    proj_b: Buffer,
    norm2_w: Buffer,
    norm2_b: Buffer,
    fc1_w: Buffer,
    fc1_b: Buffer,
    fc2_w: Buffer,
    fc2_b: Buffer,
}

impl DeviceBlock {
    fn free_all(&self, dev: &CudaDevice) {
        for b in [
            self.norm1_w,
            self.norm1_b,
            self.qkv_w,
            self.qkv_b,
            self.proj_w,
            self.proj_b,
            self.norm2_w,
            self.norm2_b,
            self.fc1_w,
            self.fc1_b,
            self.fc2_w,
            self.fc2_b,
        ] {
            let _ = dev.free(b);
        }
    }
}

/// RAII guard for temporary device buffers allocated during a single `encode` call.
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
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.upload_bytes(&bytes)
    }

    fn upload_u32s(&mut self, data: &[u32]) -> Result<Buffer, ModelError> {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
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

/// Loaded CUDA Qwen4 vision encoder.
pub struct CudaQwen4Vision<'m> {
    dev: &'m CudaDevice,
    tiles: Bf16Tiles<'m>,
    matmat: Matmat<'m>,
    add_bias_pos_embed: Kernel<'m>,
    layernorm: Kernel<'m>,
    qkv_bias_rope: Kernel<'m>,
    attend_seg: Kernel<'m>,
    attend_seg_tc_d72: Kernel<'m>,
    add_bias_residual: Kernel<'m>,
    add_bias: Kernel<'m>,
    bias_gelu_tanh: Kernel<'m>,
    bias_gelu_exact: Kernel<'m>,

    cfg: Qwen4VisionConfig,
    merger_mid_h: usize,
    patch_embed_w: Buffer,
    patch_embed_b: Buffer,
    pos_embed: Buffer,
    blocks: Vec<DeviceBlock>,
    merger_norm_w: Buffer,
    merger_norm_b: Buffer,
    merger_fc1_w: Buffer,
    merger_fc1_b: Buffer,
    merger_fc2_w: Buffer,
    merger_fc2_b: Buffer,
    weight_bytes: usize,
}

impl Drop for CudaQwen4Vision<'_> {
    fn drop(&mut self) {
        let _ = self.dev.synchronize();
        for blk in &self.blocks {
            blk.free_all(self.dev);
        }
        for b in [
            self.patch_embed_w,
            self.patch_embed_b,
            self.pos_embed,
            self.merger_norm_w,
            self.merger_norm_b,
            self.merger_fc1_w,
            self.merger_fc1_b,
            self.merger_fc2_w,
            self.merger_fc2_b,
        ] {
            let _ = self.dev.free(b);
        }
    }
}

fn upload_bf16(dev: &CudaDevice, w: &Weights, name: &str, owned: &mut Vec<Buffer>) -> Result<Buffer, ModelError> {
    let bytes = w.bytes(name)?;
    let buf = dev.alloc(bytes.len()).map_err(|e| ModelError::Capacity(e.to_string()))?;
    owned.push(buf);
    dev.upload(&buf, bytes).map_err(failed)?;
    Ok(buf)
}

fn upload_f32_from_bf16(
    dev: &CudaDevice,
    w: &Weights,
    name: &str,
    owned: &mut Vec<Buffer>,
) -> Result<Buffer, ModelError> {
    let bytes = w.bytes(name)?;
    if !bytes.len().is_multiple_of(2) {
        return Err(ModelError::Format(format!("{name}: odd BF16 byte length {}", bytes.len())));
    }
    let mut f32_bytes = Vec::new();
    f32_bytes
        .try_reserve_exact(bytes.len() * 2)
        .map_err(|_| ModelError::Capacity(format!("out of host memory widening vision tensor {name}")))?;
    for &pair in bytes.as_chunks::<2>().0 {
        f32_bytes.extend_from_slice(&bf16_to_f32(u16::from_le_bytes(pair)).to_le_bytes());
    }
    let buf = dev.alloc(f32_bytes.len()).map_err(|e| ModelError::Capacity(e.to_string()))?;
    owned.push(buf);
    dev.upload(&buf, &f32_bytes).map_err(failed)?;
    Ok(buf)
}

impl<'m> CudaQwen4Vision<'m> {
    /// Validates and uploads `model.visual.*` weights to `dev`.
    pub fn load(
        dev: &'m CudaDevice,
        module: &'m Module<'m>,
        cfg: Qwen4VisionConfig,
        weights: &Weights,
    ) -> Result<Self, ModelError> {
        let head_dim = cfg.hidden_size / cfg.num_heads;
        if head_dim > MAX_HEAD_DIM {
            return Err(ModelError::Unsupported(format!(
                "vision head_dim {head_dim} exceeds CUDA kernel limit of {MAX_HEAD_DIM}"
            )));
        }
        validate_vision_weights(&cfg, weights)?;
        let tiles = Bf16Tiles::new(dev, module).map_err(failed)?;
        let matmat = Matmat::new(dev, module).map_err(failed)?;
        let add_bias_pos_embed = module.kernel("vision_add_bias_pos_embed").map_err(failed)?;
        let layernorm = module.kernel("vision_layernorm_f32").map_err(failed)?;
        let qkv_bias_rope = module.kernel("vision_qkv_bias_rope").map_err(failed)?;
        let attend_seg = module.kernel("vision_attend_seg").map_err(failed)?;
        let attend_seg_tc_d72 = module.kernel("vision_attend_seg_tc_d72").map_err(failed)?;
        let add_bias_residual = module.kernel("vision_add_bias_residual").map_err(failed)?;
        let add_bias = module.kernel("vision_add_bias").map_err(failed)?;
        let bias_gelu_tanh = module.kernel("vision_bias_gelu_tanh").map_err(failed)?;
        let bias_gelu_exact = module.kernel("vision_bias_gelu_exact").map_err(failed)?;

        let mut owned = Vec::new();
        let loaded = (|| -> Result<Self, ModelError> {
            let vis = "model.visual";
            let patch_embed_w = upload_bf16(dev, weights, &format!("{vis}.patch_embed.proj.weight"), &mut owned)?;
            let patch_embed_b =
                upload_f32_from_bf16(dev, weights, &format!("{vis}.patch_embed.proj.bias"), &mut owned)?;
            let pos_embed = upload_f32_from_bf16(dev, weights, &format!("{vis}.pos_embed.weight"), &mut owned)?;

            let mut blocks = Vec::with_capacity(cfg.depth);
            for blk in 0..cfg.depth {
                let p = format!("{vis}.blocks.{blk}");
                blocks.push(DeviceBlock {
                    norm1_w: upload_f32_from_bf16(dev, weights, &format!("{p}.norm1.weight"), &mut owned)?,
                    norm1_b: upload_f32_from_bf16(dev, weights, &format!("{p}.norm1.bias"), &mut owned)?,
                    qkv_w: upload_bf16(dev, weights, &format!("{p}.attn.qkv.weight"), &mut owned)?,
                    qkv_b: upload_f32_from_bf16(dev, weights, &format!("{p}.attn.qkv.bias"), &mut owned)?,
                    proj_w: upload_bf16(dev, weights, &format!("{p}.attn.proj.weight"), &mut owned)?,
                    proj_b: upload_f32_from_bf16(dev, weights, &format!("{p}.attn.proj.bias"), &mut owned)?,
                    norm2_w: upload_f32_from_bf16(dev, weights, &format!("{p}.norm2.weight"), &mut owned)?,
                    norm2_b: upload_f32_from_bf16(dev, weights, &format!("{p}.norm2.bias"), &mut owned)?,
                    fc1_w: upload_bf16(dev, weights, &format!("{p}.mlp.linear_fc1.weight"), &mut owned)?,
                    fc1_b: upload_f32_from_bf16(dev, weights, &format!("{p}.mlp.linear_fc1.bias"), &mut owned)?,
                    fc2_w: upload_bf16(dev, weights, &format!("{p}.mlp.linear_fc2.weight"), &mut owned)?,
                    fc2_b: upload_f32_from_bf16(dev, weights, &format!("{p}.mlp.linear_fc2.bias"), &mut owned)?,
                });
            }

            let merger_norm_w = upload_f32_from_bf16(dev, weights, &format!("{vis}.merger.norm.weight"), &mut owned)?;
            let merger_norm_b = upload_f32_from_bf16(dev, weights, &format!("{vis}.merger.norm.bias"), &mut owned)?;
            let merger_fc1_w = upload_bf16(dev, weights, &format!("{vis}.merger.linear_fc1.weight"), &mut owned)?;
            let merger_fc1_b =
                upload_f32_from_bf16(dev, weights, &format!("{vis}.merger.linear_fc1.bias"), &mut owned)?;
            let merger_fc2_w = upload_bf16(dev, weights, &format!("{vis}.merger.linear_fc2.weight"), &mut owned)?;
            let merger_fc2_b =
                upload_f32_from_bf16(dev, weights, &format!("{vis}.merger.linear_fc2.bias"), &mut owned)?;

            dev.synchronize().map_err(failed)?;
            let weight_bytes: usize = owned.iter().map(|b| b.bytes).sum();
            let merger_mid_h = cfg.hidden_size * cfg.spatial_merge_size * cfg.spatial_merge_size;
            Ok(Self {
                dev,
                tiles,
                matmat,
                add_bias_pos_embed,
                layernorm,
                qkv_bias_rope,
                attend_seg,
                attend_seg_tc_d72,
                add_bias_residual,
                add_bias,
                bias_gelu_tanh,
                bias_gelu_exact,
                cfg,
                merger_mid_h,
                patch_embed_w,
                patch_embed_b,
                pos_embed,
                blocks,
                merger_norm_w,
                merger_norm_b,
                merger_fc1_w,
                merger_fc1_b,
                merger_fc2_w,
                merger_fc2_b,
                weight_bytes,
            })
        })();
        if loaded.is_err() {
            let _ = dev.synchronize();
            for b in owned {
                let _ = dev.free(b);
            }
        }
        loaded
    }

    /// Validates and uploads Ling-3.3-flash `model.visual.*` and `linear_proj.{0,2}.*` weights.
    ///
    /// Ling-3.3 uses the same 27-layer `qwen3_moe_vit` backbone as Qwen4 with
    /// `disable_merger_proj = true`, replacing `merger.linear_fc1/2` with `linear_proj.0`
    /// (`[text_hidden, merged_h]`) + exact GELU + `linear_proj.2` (`[text_hidden, text_hidden]`).
    pub fn load_ling3(
        dev: &'m CudaDevice,
        module: &'m Module<'m>,
        cfg: &dluth_model::ling3::Ling3Config,
        weights: &Weights,
    ) -> Result<Self, ModelError> {
        let Some(v) = cfg.vision else {
            return Err(ModelError::Unsupported("Ling-3.3 checkpoint has no vision_config".into()));
        };
        let head_dim = v.hidden_size / v.num_heads;
        if head_dim > MAX_HEAD_DIM {
            return Err(ModelError::Unsupported(format!(
                "vision head_dim {head_dim} exceeds CUDA kernel limit of {MAX_HEAD_DIM}"
            )));
        }
        dluth_model::ling3::validate_vision_weights(weights, cfg)?;
        let tiles = Bf16Tiles::new(dev, module).map_err(failed)?;
        let matmat = Matmat::new(dev, module).map_err(failed)?;
        let add_bias_pos_embed = module.kernel("vision_add_bias_pos_embed").map_err(failed)?;
        let layernorm = module.kernel("vision_layernorm_f32").map_err(failed)?;
        let qkv_bias_rope = module.kernel("vision_qkv_bias_rope").map_err(failed)?;
        let attend_seg = module.kernel("vision_attend_seg").map_err(failed)?;
        let attend_seg_tc_d72 = module.kernel("vision_attend_seg_tc_d72").map_err(failed)?;
        let add_bias_residual = module.kernel("vision_add_bias_residual").map_err(failed)?;
        let add_bias = module.kernel("vision_add_bias").map_err(failed)?;
        let bias_gelu_tanh = module.kernel("vision_bias_gelu_tanh").map_err(failed)?;
        let bias_gelu_exact = module.kernel("vision_bias_gelu_exact").map_err(failed)?;

        let qcfg = Qwen4VisionConfig {
            depth: v.depth,
            hidden_size: v.hidden_size,
            num_heads: v.num_heads,
            intermediate_size: v.intermediate_size,
            in_channels: v.in_channels,
            patch_size: v.patch_size,
            temporal_patch_size: v.temporal_patch_size,
            spatial_merge_size: v.spatial_merge_size,
            out_hidden_size: cfg.hidden_size,
            num_position_embeddings: v.num_position_embeddings,
            rope_theta: 10_000.0,
            image_token_id: cfg.image_token_id.unwrap_or(0),
            video_token_id: cfg.video_token_id.unwrap_or(0),
            vision_start_token_id: cfg.vision_start_token_id.unwrap_or(0),
            vision_end_token_id: cfg.vision_end_token_id.unwrap_or(0),
        };
        let merger_mid_h = cfg.hidden_size;

        let mut owned = Vec::new();
        let loaded = (|| -> Result<Self, ModelError> {
            let vis = "model.visual";
            let patch_embed_w = upload_bf16(dev, weights, &format!("{vis}.patch_embed.proj.weight"), &mut owned)?;
            let patch_embed_b =
                upload_f32_from_bf16(dev, weights, &format!("{vis}.patch_embed.proj.bias"), &mut owned)?;
            let pos_embed = upload_f32_from_bf16(dev, weights, &format!("{vis}.pos_embed.weight"), &mut owned)?;

            let mut blocks = Vec::with_capacity(v.depth);
            for blk in 0..v.depth {
                let p = format!("{vis}.blocks.{blk}");
                blocks.push(DeviceBlock {
                    norm1_w: upload_f32_from_bf16(dev, weights, &format!("{p}.norm1.weight"), &mut owned)?,
                    norm1_b: upload_f32_from_bf16(dev, weights, &format!("{p}.norm1.bias"), &mut owned)?,
                    qkv_w: upload_bf16(dev, weights, &format!("{p}.attn.qkv.weight"), &mut owned)?,
                    qkv_b: upload_f32_from_bf16(dev, weights, &format!("{p}.attn.qkv.bias"), &mut owned)?,
                    proj_w: upload_bf16(dev, weights, &format!("{p}.attn.proj.weight"), &mut owned)?,
                    proj_b: upload_f32_from_bf16(dev, weights, &format!("{p}.attn.proj.bias"), &mut owned)?,
                    norm2_w: upload_f32_from_bf16(dev, weights, &format!("{p}.norm2.weight"), &mut owned)?,
                    norm2_b: upload_f32_from_bf16(dev, weights, &format!("{p}.norm2.bias"), &mut owned)?,
                    fc1_w: upload_bf16(dev, weights, &format!("{p}.mlp.linear_fc1.weight"), &mut owned)?,
                    fc1_b: upload_f32_from_bf16(dev, weights, &format!("{p}.mlp.linear_fc1.bias"), &mut owned)?,
                    fc2_w: upload_bf16(dev, weights, &format!("{p}.mlp.linear_fc2.weight"), &mut owned)?,
                    fc2_b: upload_f32_from_bf16(dev, weights, &format!("{p}.mlp.linear_fc2.bias"), &mut owned)?,
                });
            }

            let merger_norm_w = upload_f32_from_bf16(dev, weights, &format!("{vis}.merger.norm.weight"), &mut owned)?;
            let merger_norm_b = upload_f32_from_bf16(dev, weights, &format!("{vis}.merger.norm.bias"), &mut owned)?;
            let merger_fc1_w = upload_bf16(dev, weights, "linear_proj.0.weight", &mut owned)?;
            let merger_fc1_b = upload_f32_from_bf16(dev, weights, "linear_proj.0.bias", &mut owned)?;
            let merger_fc2_w = upload_bf16(dev, weights, "linear_proj.2.weight", &mut owned)?;
            let merger_fc2_b = upload_f32_from_bf16(dev, weights, "linear_proj.2.bias", &mut owned)?;

            dev.synchronize().map_err(failed)?;
            let weight_bytes: usize = owned.iter().map(|b| b.bytes).sum();
            Ok(Self {
                dev,
                tiles,
                matmat,
                add_bias_pos_embed,
                layernorm,
                qkv_bias_rope,
                attend_seg,
                attend_seg_tc_d72,
                add_bias_residual,
                add_bias,
                bias_gelu_tanh,
                bias_gelu_exact,
                cfg: qcfg,
                merger_mid_h,
                patch_embed_w,
                patch_embed_b,
                pos_embed,
                blocks,
                merger_norm_w,
                merger_norm_b,
                merger_fc1_w,
                merger_fc1_b,
                merger_fc2_w,
                merger_fc2_b,
                weight_bytes,
            })
        })();
        if loaded.is_err() {
            let _ = dev.synchronize();
            for b in owned {
                let _ = dev.free(b);
            }
        }
        loaded
    }

    pub fn config(&self) -> Qwen4VisionConfig {
        self.cfg
    }

    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        w_buf: &Buffer,
        rows: usize,
        cols: usize,
        x_buf: &Buffer,
        n: usize,
        y_buf: &Buffer,
        packed_buf: &Buffer,
    ) -> Result<(), CudaError> {
        let mat = Bf16Matrix { buffer: w_buf, offset: 0, rows, cols };
        if Bf16Tiles::takes(cols) && n <= crate::bf16_tiles::MAX_VECTORS {
            self.tiles.pack(Floats::first(x_buf, n * cols), cols, n, packed_buf)?;
            self.tiles.product_wide(mat, packed_buf, n, Floats::first(y_buf, n * rows))
        } else {
            // Fallback for narrow/non-multiple-of-16 dimensions: chunked matmat_bf16.
            let segs = if cols >= 256 { 32 } else { 16 };
            let mut done = 0usize;
            while done < n {
                let b = (n - done).min(MATMAT_MAX_BATCH);
                if done == 0 {
                    self.matmat.bf16(mat, x_buf, b, y_buf, segs)?;
                } else {
                    // Copy slice into start of packed_buf (unused here) or launch via sub-buffers.
                    return Err(CudaError::Refused(format!(
                        "vision linear: cols {cols} is not a multiple of 16 for batch {n} > {MATMAT_MAX_BATCH}"
                    )));
                }
                done += b;
            }
            Ok(())
        }
    }

    /// Encodes packed visual patches into merged `[total_tokens, out_hidden_size]` embeddings.
    pub fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError> {
        if grids.is_empty() {
            return Err(ModelError::Format("vision encode requires at least one grid".into()));
        }
        let kcfg = self.cfg.kernel_config();
        let merge = self.cfg.spatial_merge_size;
        let mut seq = 0usize;
        for &g in grids {
            if g.t == 0 || g.h == 0 || g.w == 0 || !g.h.is_multiple_of(merge) || !g.w.is_multiple_of(merge) {
                return Err(ModelError::Format(format!(
                    "invalid vision grid (t={}, h={}, w={}) for spatial_merge_size {merge}",
                    g.t, g.h, g.w
                )));
            }
            let p =
                g.t.checked_mul(g.h)
                    .and_then(|v| v.checked_mul(g.w))
                    .ok_or_else(|| ModelError::Format("vision grid patch count overflows".into()))?;
            seq = seq.checked_add(p).ok_or_else(|| ModelError::Format("total vision patch count overflows".into()))?;
        }
        let patch_dim = kcfg.patch_dim();
        let expected = seq
            .checked_mul(patch_dim)
            .ok_or_else(|| ModelError::Format("vision patch float count overflows".into()))?;
        if patches.len() != expected {
            return Err(ModelError::Format(format!(
                "vision patches has {} floats, expected {expected} ({seq} patches x {patch_dim})",
                patches.len()
            )));
        }

        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let heads = self.cfg.num_heads;
        let head_dim = h / heads;
        let merge_unit = merge * merge;
        let merged_seq = seq / merge_unit;
        let merged_h = h * merge_unit;
        let out_h = self.cfg.out_hidden_size;

        // Precompute small index tables on host (4 indices + 4 weights + 2 pos coords per patch).
        let interp = pos_embed_interpolation(grids, kcfg.num_grid_per_side(), merge);
        let mut interp_idx = Vec::with_capacity(seq * 4);
        let mut interp_wts = Vec::with_capacity(seq * 4);
        for (idx, wts) in interp {
            for &id in &idx {
                interp_idx.push(id as u32);
            }
            interp_wts.extend_from_slice(&wts);
        }
        let pos_hw = vision_position_ids(grids, merge);
        let mut pos_u32 = Vec::with_capacity(seq * 2);
        for [r, c] in pos_hw {
            pos_u32.push(r as u32);
            pos_u32.push(c as u32);
        }
        let cu_seqlens = vision_cu_seqlens(grids);

        let mut tmp = TempBufs::new(self.dev);
        let patches_d = tmp.upload_f32s(patches)?;
        let interp_idx_d = tmp.upload_u32s(&interp_idx)?;
        let interp_wts_d = tmp.upload_f32s(&interp_wts)?;
        let pos_d = tmp.upload_u32s(&pos_u32)?;

        let max_packed = [
            Bf16Tiles::packed_bytes(patch_dim, seq),
            Bf16Tiles::packed_bytes(h, seq),
            Bf16Tiles::packed_bytes(inter, seq),
            Bf16Tiles::packed_bytes(merged_h, merged_seq),
            Bf16Tiles::packed_bytes(self.merger_mid_h, merged_seq),
        ]
        .into_iter()
        .max()
        .unwrap_or(64);
        let packed_d = tmp.alloc(max_packed)?;
        let hidden_d = tmp.alloc(seq * h * 4)?;
        let normed_d = tmp.alloc(seq * h * 4)?;
        let qkv_d = tmp.alloc(seq * 3 * h * 4)?;
        let q_d = tmp.alloc(seq * h * 4)?;
        let k_d = tmp.alloc(seq * h * 4)?;
        let v_d = tmp.alloc(seq * h * 4)?;
        let attn_d = tmp.alloc(seq * h * 4)?;
        let proj_d = tmp.alloc(seq * h * 4)?;
        let mlp_mid_d = tmp.alloc(seq * inter * 4)?;
        let merger_mid_d = tmp.alloc(merged_seq * self.merger_mid_h * 4)?;
        let out_d = tmp.alloc(merged_seq * out_h * 4)?;

        // 1. Patch embedding GEMM + bias + bilinear interpolated pos_embed.
        self.linear(&self.patch_embed_w, h, patch_dim, &patches_d, seq, &hidden_d, &packed_d).map_err(failed)?;
        {
            let (mut px, mut pb, mut pp, mut pi, mut pw) = (
                hidden_d.handle,
                self.patch_embed_b.handle,
                self.pos_embed.handle,
                interp_idx_d.handle,
                interp_wts_d.handle,
            );
            let (mut n_u, mut h_u) = (seq as u32, h as u32);
            let mut args =
                [ptr(&mut px), ptr(&mut pb), ptr(&mut pp), ptr(&mut pi), ptr(&mut pw), num(&mut n_u), num(&mut h_u)];
            let blocks = (seq * h).div_ceil(256) as u32;
            // SAFETY: arguments match vision_add_bias_pos_embed(float*, const float* x2,
            // const unsigned*, const float*, unsigned x2). All device buffers were sized for
            // `seq` patches and `h` hidden dims above, and every interp index is in `0..num_pos`.
            unsafe { self.add_bias_pos_embed.launch((blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)?;
        }

        let eps = kcfg.eps;
        let theta = self.cfg.rope_theta;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // 2. ViT blocks.
        for blk in &self.blocks {
            // LayerNorm 1.
            self.launch_layernorm(&hidden_d, &blk.norm1_w, &blk.norm1_b, &normed_d, seq, h, eps).map_err(failed)?;

            // QKV GEMM.
            self.linear(&blk.qkv_w, 3 * h, h, &normed_d, seq, &qkv_d, &packed_d).map_err(failed)?;

            // QKV bias + split + 2D axial RoPE.
            {
                let (mut pqkv, mut pb, mut ppos, mut pq, mut pk, mut pv) =
                    (qkv_d.handle, blk.qkv_b.handle, pos_d.handle, q_d.handle, k_d.handle, v_d.handle);
                let (mut n_u, mut nh_u, mut hd_u, mut th) = (seq as u32, heads as u32, head_dim as u32, theta);
                let mut args = [
                    ptr(&mut pqkv),
                    ptr(&mut pb),
                    ptr(&mut ppos),
                    ptr(&mut pq),
                    ptr(&mut pk),
                    ptr(&mut pv),
                    num(&mut n_u),
                    num(&mut nh_u),
                    num(&mut hd_u),
                    real(&mut th),
                ];
                // SAFETY: arguments match vision_qkv_bias_rope(const float* x2, const unsigned*,
                // float* x3, unsigned x3, float). Grid (heads, seq) covers every (head, token)
                // within the allocated `[seq, 3*h]` and `[seq, h]` buffers.
                unsafe { self.qkv_bias_rope.launch((heads as u32, seq as u32, 1), (128, 1, 1), &mut args) }
                    .map_err(failed)?;
            }

            // Packed bidirectional attention over each segment in `cu_seqlens`.
            for seg in cu_seqlens.windows(2) {
                let (start, end) = (seg[0], seg[1]);
                let seg_len = end - start;
                if seg_len == 0 {
                    continue;
                }
                let (mut pq, mut pk, mut pv, mut pout) = (q_d.handle, k_d.handle, v_d.handle, attn_d.handle);
                let (mut s_u, mut e_u, mut nh_u, mut hd_u, mut sc) =
                    (start as u32, end as u32, heads as u32, head_dim as u32, scale);
                if head_dim == 72 && seg_len >= 64 {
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
                    // SAFETY: arguments match vision_attend_seg_tc_d72(const float* x3, float*,
                    // unsigned x3, float). `head_dim == 72`, `start < end <= seq`, and Q/K/V/out
                    // each hold `seq * heads * 72` floats.
                    unsafe { self.attend_seg_tc_d72.launch((heads as u32, q_blocks, 1), (256, 1, 1), &mut args) }
                        .map_err(failed)?;
                } else {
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
                    // SAFETY: arguments match vision_attend_seg(const float* x3, float*, unsigned x4,
                    // float). `head_dim <= MAX_HEAD_DIM` was checked in `load`, `start < end <= seq`,
                    // and Q/K/V/out each hold `seq * heads * head_dim` floats.
                    unsafe {
                        self.attend_seg.launch((heads as u32, q_blocks, 1), ((ATTN_BQ * 32) as u32, 1, 1), &mut args)
                    }
                    .map_err(failed)?;
                }
            }

            // Attention output projection + bias + residual.
            self.linear(&blk.proj_w, h, h, &attn_d, seq, &proj_d, &packed_d).map_err(failed)?;
            self.launch_add_bias_residual(&hidden_d, &proj_d, &blk.proj_b, seq, h).map_err(failed)?;

            // LayerNorm 2 + MLP (fc1 -> bias + gelu_tanh -> fc2 -> bias + residual).
            self.launch_layernorm(&hidden_d, &blk.norm2_w, &blk.norm2_b, &normed_d, seq, h, eps).map_err(failed)?;
            self.linear(&blk.fc1_w, inter, h, &normed_d, seq, &mlp_mid_d, &packed_d).map_err(failed)?;
            self.launch_unary_bias(&self.bias_gelu_tanh, &mlp_mid_d, &blk.fc1_b, seq, inter).map_err(failed)?;
            self.linear(&blk.fc2_w, h, inter, &mlp_mid_d, seq, &proj_d, &packed_d).map_err(failed)?;
            self.launch_add_bias_residual(&hidden_d, &proj_d, &blk.fc2_b, seq, h).map_err(failed)?;
        }

        // 3. Patch merger: LayerNorm per patch, reinterpret `[seq, h]` as `[merged_seq, merged_h]`,
        // then fc1 -> bias + exact GELU -> fc2 -> bias.
        self.launch_layernorm(&hidden_d, &self.merger_norm_w, &self.merger_norm_b, &normed_d, seq, h, eps)
            .map_err(failed)?;
        self.linear(&self.merger_fc1_w, self.merger_mid_h, merged_h, &normed_d, merged_seq, &merger_mid_d, &packed_d)
            .map_err(failed)?;
        self.launch_unary_bias(&self.bias_gelu_exact, &merger_mid_d, &self.merger_fc1_b, merged_seq, self.merger_mid_h)
            .map_err(failed)?;
        self.linear(&self.merger_fc2_w, out_h, self.merger_mid_h, &merger_mid_d, merged_seq, &out_d, &packed_d)
            .map_err(failed)?;
        self.launch_unary_bias(&self.add_bias, &out_d, &self.merger_fc2_b, merged_seq, out_h).map_err(failed)?;

        // Download `[merged_seq, out_h]` floats back to host.
        self.dev.synchronize().map_err(failed)?;
        let out_floats = merged_seq * out_h;
        let mut raw = vec![0u8; out_floats * 4];
        self.dev.download(&out_d, &mut raw).map_err(failed)?;
        let out: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        Ok(out)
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
        // SAFETY: arguments match vision_layernorm_f32(const float* x3, float*, unsigned x2, float).
        // `x` and `out` hold `n_tokens * dim` floats; `w` and `b` hold `dim` floats.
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
        // SAFETY: arguments match vision_add_bias_residual(float*, const float* x2, unsigned x2).
        // `residual` and `x` hold `rows * cols` floats; `bias` holds `cols` floats.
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
        // SAFETY: arguments match vision_{add_bias,bias_gelu_tanh,bias_gelu_exact}(float*,
        // const float*, unsigned x2). `x` holds `rows * cols` floats and `bias` holds `cols` floats.
        unsafe { kernel.launch((blocks, 1, 1), (256, 1, 1), &mut args) }
    }
}

impl dluth_model::qwen4::VisionEncoder for CudaQwen4Vision<'_> {
    fn config(&self) -> Qwen4VisionConfig {
        CudaQwen4Vision::config(self)
    }

    fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError> {
        CudaQwen4Vision::encode(self, patches, grids)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CudaDevice;

    #[test]
    fn vision_attend_seg_tc_d72_matches_cpu_reference_with_partial_tiles() {
        let dev = CudaDevice::open(0).expect("open CUDA device");
        let module = Module::load_embedded(&dev).expect("load embedded cubin");
        let kernel = module.kernel("vision_attend_seg_tc_d72").expect("load tc d72 kernel");

        // Non-zero segment start (12) and length (140 = 128 + 12 = 4*32 + 12) exercise both
        // partial Q-block bounds and partial KV-tile masking across multiple heads.
        let total_tokens = 160usize;
        let seg_start = 12usize;
        let seg_end = 152usize;
        let num_heads = 4usize;
        let head_dim = 72usize;
        let stride = num_heads * head_dim;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        let n = total_tokens * stride;
        let q: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.031).sin()) * 0.7).collect();
        let k: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.047 + 0.5).cos()) * 0.7).collect();
        let v: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.019 - 0.3).sin()) * 0.9).collect();

        // Exact FP32 reference over [seg_start, seg_end).
        let mut cpu = vec![-99.0f32; n];
        let seg_len = seg_end - seg_start;
        let mut scores = vec![0.0f32; seg_len];
        for h in 0..num_heads {
            let hoff = h * head_dim;
            for qi in seg_start..seg_end {
                let qrow = &q[qi * stride + hoff..qi * stride + hoff + head_dim];
                let mut m = f32::NEG_INFINITY;
                for (j, ki) in (seg_start..seg_end).enumerate() {
                    let krow = &k[ki * stride + hoff..ki * stride + hoff + head_dim];
                    let s: f32 = qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f32>() * scale;
                    scores[j] = s;
                    m = m.max(s);
                }
                let mut denom = 0.0f32;
                for s in &mut scores {
                    *s = (*s - m).exp();
                    denom += *s;
                }
                let inv = 1.0f32 / denom;
                let dst = &mut cpu[qi * stride + hoff..qi * stride + hoff + head_dim];
                dst.fill(0.0);
                for (j, ki) in (seg_start..seg_end).enumerate() {
                    let w = scores[j] * inv;
                    let vrow = &v[ki * stride + hoff..ki * stride + hoff + head_dim];
                    for d in 0..head_dim {
                        dst[d] += w * vrow[d];
                    }
                }
            }
        }

        let mut tmp = TempBufs::new(&dev);
        let q_d = tmp.upload_f32s(&q).expect("upload q");
        let k_d = tmp.upload_f32s(&k).expect("upload k");
        let v_d = tmp.upload_f32s(&v).expect("upload v");
        let out_d = tmp.upload_f32s(&vec![-99.0f32; n]).expect("upload sentinel out");

        let (mut pq, mut pk, mut pv, mut pout) = (q_d.handle, k_d.handle, v_d.handle, out_d.handle);
        let (mut s_u, mut e_u, mut nh_u, mut sc) = (seg_start as u32, seg_end as u32, num_heads as u32, scale);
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
        // SAFETY: arguments match vision_attend_seg_tc_d72(const float* x3, float*, unsigned x3,
        // float). Buffers hold `total_tokens * num_heads * 72` floats and `seg_end <= total_tokens`.
        unsafe { kernel.launch((num_heads as u32, q_blocks, 1), (256, 1, 1), &mut args) }
            .expect("launch vision_attend_seg_tc_d72");
        dev.synchronize().expect("sync");

        let mut raw = vec![0u8; n * 4];
        dev.download(&out_d, &mut raw).expect("read out");
        let gpu: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();

        // Outside [seg_start, seg_end) must remain untouched.
        for tok in (0..seg_start).chain(seg_end..total_tokens) {
            for i in 0..stride {
                assert_eq!(gpu[tok * stride + i], -99.0, "out-of-segment write at tok {tok} idx {i}");
            }
        }
        let mut max_err = 0.0f32;
        for tok in seg_start..seg_end {
            for i in 0..stride {
                let idx = tok * stride + i;
                let err = (gpu[idx] - cpu[idx]).abs();
                max_err = max_err.max(err);
                assert!(
                    err <= 3e-3,
                    "tc_d72 mismatch at tok {tok} idx {i}: gpu {} vs cpu {} (err {err})",
                    gpu[idx],
                    cpu[idx]
                );
            }
        }
        eprintln!("vision_attend_seg_tc_d72 partial-tile max_err={max_err:.3e}");
    }
}

//! Blackwell `sm_121a` CUDA implementation of the DeepSeek-V4.1 32-layer ViT vision encoder
//! and 3x3 unfold Aligner. Checked against [`dluth_model::deepseek_v41::DeepseekV41Vision`].

use crate::device::CudaDevice;
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, Backend, Buffer};
use dluth_model::deepseek_v41::config::{validate_vision_weights, DeepseekV41Config, DeepseekV41VisionConfig};
use dluth_model::deepseek_v41::vision::{num_image_tokens, vision_cos_sin, DeepseekV41VisionEncoder};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;

const VISION_NORM_EPS: f32 = 1e-6;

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

fn alloc_upload_f32(dev: &CudaDevice, vals: &[f32]) -> Result<Buffer, ModelError> {
    alloc_upload(dev, f32_as_bytes(vals))
}

struct DevVisionBlock {
    norm1: Buffer,
    norm2: Buffer,
    wqkv_w: Buffer,
    wqkv_b: Buffer,
    wo_w: Buffer,
    wo_b: Buffer,
    mlp_w1: Buffer,
    mlp_w2: Buffer,
}

struct VisionKernels<'m> {
    rmsnorm: Kernel<'m>,
    bf16_linear: Kernel<'m>,
    bf16_linear_tc: Kernel<'m>,
    qkv_rope: Kernel<'m>,
    attn: Kernel<'m>,
    attn_tc_d64: Kernel<'m>,
    swiglu: Kernel<'m>,
    aligner_unfold: Kernel<'m>,
    gelu_exact_inplace: Kernel<'m>,
}

struct Guard<'d> {
    dev: &'d CudaDevice,
    bufs: Vec<Buffer>,
}

impl<'d> Guard<'d> {
    fn new(dev: &'d CudaDevice) -> Self {
        Self { dev, bufs: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize) -> Result<Buffer, ModelError> {
        let b = self.dev.alloc(bytes.max(4)).map_err(cuda_err)?;
        self.bufs.push(b);
        Ok(b)
    }

    fn upload_f32(&mut self, vals: &[f32]) -> Result<Buffer, ModelError> {
        let b = alloc_upload_f32(self.dev, vals)?;
        self.bufs.push(b);
        Ok(b)
    }
}

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        for b in self.bufs.drain(..) {
            let _ = self.dev.free(b);
        }
    }
}

/// GPU implementation of the DeepSeek-V4.1 ViT vision encoder + Aligner.
pub struct DeepseekV41VisionCuda<'d, 'm> {
    dev: &'d CudaDevice,
    k: VisionKernels<'m>,
    vcfg: DeepseekV41VisionConfig,
    llm_dim: usize,
    patch_w: Buffer,
    patch_b: Buffer,
    blocks: Vec<DevVisionBlock>,
    norm: Buffer,
    aligner_w1: Buffer,
    aligner_b1: Buffer,
    aligner_w2: Buffer,
    aligner_b2: Buffer,
    image_start: Vec<f32>,
    image_end: Vec<f32>,
    image_newline: Vec<f32>,
    weight_bytes: usize,
}

impl<'d, 'm> DeepseekV41VisionCuda<'d, 'm> {
    pub fn load(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        cfg: &DeepseekV41Config,
        weights: &Weights,
    ) -> Result<Self, ModelError> {
        let vcfg = cfg.vision.ok_or_else(|| ModelError::Format("config has no vision_config".into()))?;
        validate_vision_weights(weights, cfg)?;
        let hd = vcfg.hidden_size / vcfg.num_attention_heads;
        if hd > 128 {
            return Err(ModelError::Unsupported(format!("vision head_dim {hd} > 128")));
        }

        let fk = |name: &str| module.kernel(name).map_err(cuda_err);
        let k = VisionKernels {
            rmsnorm: fk("ds_rmsnorm")?,
            bf16_linear: fk("ds_vit_bf16_linear")?,
            bf16_linear_tc: fk("ds_vit_bf16_linear_tc")?,
            qkv_rope: fk("ds_vit_qkv_rope")?,
            attn: fk("ds_vit_attn")?,
            attn_tc_d64: fk("ds_vit_attn_tc_d64")?,
            swiglu: fk("ds_vit_swiglu")?,
            aligner_unfold: fk("ds_vit_aligner_unfold")?,
            gelu_exact_inplace: fk("ds_vit_gelu_exact_inplace")?,
        };

        let mut weight_bytes = 0usize;
        let mut up = |bytes: &[u8]| -> Result<Buffer, ModelError> {
            weight_bytes += bytes.len();
            alloc_upload(dev, bytes)
        };

        let mut blocks = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let p = format!("vision.blocks.{l}");
            blocks.push(DevVisionBlock {
                norm1: up(f32_as_bytes(&load_f32_vec(weights, &format!("{p}.norm1.weight"))?))?,
                norm2: up(f32_as_bytes(&load_f32_vec(weights, &format!("{p}.norm2.weight"))?))?,
                wqkv_w: up(weights.bytes(&format!("{p}.attn.wqkv.weight"))?)?,
                wqkv_b: up(f32_as_bytes(&load_f32_vec(weights, &format!("{p}.attn.wqkv.bias"))?))?,
                wo_w: up(weights.bytes(&format!("{p}.attn.wo.weight"))?)?,
                wo_b: up(f32_as_bytes(&load_f32_vec(weights, &format!("{p}.attn.wo.bias"))?))?,
                mlp_w1: up(weights.bytes(&format!("{p}.mlp.w1.weight"))?)?,
                mlp_w2: up(weights.bytes(&format!("{p}.mlp.w2.weight"))?)?,
            });
        }

        let patch_w = up(weights.bytes("vision.patch_embed.proj.weight")?)?;
        let patch_b = up(f32_as_bytes(&load_f32_vec(weights, "vision.patch_embed.proj.bias")?))?;
        let norm = up(f32_as_bytes(&load_f32_vec(weights, "vision.norm.weight")?))?;
        let aligner_w1 = up(weights.bytes("aligner.w1.weight")?)?;
        let aligner_b1 = up(f32_as_bytes(&load_f32_vec(weights, "aligner.w1.bias")?))?;
        let aligner_w2 = up(weights.bytes("aligner.w2.weight")?)?;
        let aligner_b2 = up(f32_as_bytes(&load_f32_vec(weights, "aligner.w2.bias")?))?;

        Ok(Self {
            dev,
            k,
            vcfg,
            llm_dim: cfg.hidden_size,
            patch_w,
            patch_b,
            blocks,
            norm,
            aligner_w1,
            aligner_b1,
            aligner_w2,
            aligner_b2,
            image_start: load_f32_vec(weights, "image_start")?,
            image_end: load_f32_vec(weights, "image_end")?,
            image_newline: load_f32_vec(weights, "image_newline")?,
            weight_bytes,
        })
    }

    pub fn config(&self) -> DeepseekV41VisionConfig {
        self.vcfg
    }

    /// Total device bytes occupied by the uploaded ViT and Aligner weights.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_linear(
        &self,
        weight: &Buffer,
        bias: Option<&Buffer>,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        n_tokens: usize,
        add_residual: bool,
    ) -> Result<(), ModelError> {
        let mut wptr = weight.handle;
        let mut bptr = bias.map_or(0u64, |b| b.handle);
        let mut xptr = x.handle;
        let mut optr = out.handle;
        let mut ru = rows as u32;
        let mut cu = cols as u32;
        let mut nu = n_tokens as u32;
        let mut res = u32::from(add_residual);
        let mut args: [*mut c_void; 8] = [
            &mut wptr as *mut _ as *mut c_void,
            &mut bptr as *mut _ as *mut c_void,
            &mut xptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut ru as *mut _ as *mut c_void,
            &mut cu as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut res as *mut _ as *mut c_void,
        ];
        // Use Blackwell BF16 Tensor Core GEMM for real ViT/Aligner shapes (`n_tokens >= 32` and
        // `cols >= 64`); keep scalar FP32-activation fallback for tiny test fixtures.
        if n_tokens >= 32 && cols >= 64 {
            // SAFETY: `weight` is `[rows, cols]` BF16, `x` is `[n_tokens, cols]` f32, `out` is `[n_tokens, rows]` f32.
            unsafe { self.k.bf16_linear_tc.launch((ru.div_ceil(64), nu.div_ceil(64), 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)
        } else {
            // SAFETY: `weight` is `[rows, cols]` BF16, `x` is `[n_tokens, cols]` f32, `out` is `[n_tokens, rows]` f32.
            unsafe { self.k.bf16_linear.launch((ru.div_ceil(32), nu.div_ceil(16), 1), (16, 16, 1), &mut args) }
                .map_err(cuda_err)
        }
    }

    fn launch_rmsnorm(
        &self,
        x: &Buffer,
        w: &Buffer,
        out: &Buffer,
        dim: usize,
        n_tokens: usize,
    ) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut wptr = w.handle;
        let mut optr = out.handle;
        let mut du = dim as u32;
        let mut eps = VISION_NORM_EPS;
        let mut args: [*mut c_void; 5] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut wptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut du as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: `x` and `out` hold `[n_tokens, dim]` f32; `w` holds `[dim]` f32.
        unsafe { self.k.rmsnorm.launch((n_tokens as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    /// Runs the 32-layer ViT + Aligner on GPU, returning `[n_llm_h * n_llm_w, llm_dim]` embeddings.
    pub fn encode_patches(&self, patches: &[f32], n_vit_h: usize, n_vit_w: usize) -> Result<Vec<f32>, ModelError> {
        let n = n_vit_h * n_vit_w;
        let patch_dim = 3 * self.vcfg.patch_size * self.vcfg.patch_size;
        if n == 0 || patches.len() != n * patch_dim {
            return Err(ModelError::Format(format!(
                "vision patches len {} != {} * {} * {}",
                patches.len(),
                n_vit_h,
                n_vit_w,
                patch_dim
            )));
        }

        let vd = self.vcfg.hidden_size;
        let nh = self.vcfg.num_attention_heads;
        let hd = vd / nh;
        let inter = self.vcfg.intermediate_size;
        let r = self.vcfg.downsample_ratio;
        let n_llm_h = n_vit_h.div_ceil(r);
        let n_llm_w = n_vit_w.div_ceil(r);
        let n_llm = n_llm_h * n_llm_w;
        let align_in_dim = vd * r * r;

        let (cos_h, sin_h) = vision_cos_sin(n_vit_h, n_vit_w, hd, self.vcfg.rope_theta);

        let mut g_out = Guard::new(self.dev);
        let d_norm = g_out.alloc(n * vd * 4)?;

        // Run PatchEmbed + 32 ViT blocks + final RMSNorm inside an inner Guard so the large
        // ViT scratch buffers are freed before allocating the Aligner buffers (cutting peak
        // transient VRAM on rank 0). `d_wide` is shared between `qkv` and `gate_up`.
        {
            let mut g_vit = Guard::new(self.dev);
            let d_patches = g_vit.upload_f32(patches)?;
            let d_cos = g_vit.upload_f32(&cos_h)?;
            let d_sin = g_vit.upload_f32(&sin_h)?;
            let d_x = g_vit.alloc(n * vd * 4)?;
            let d_wide = g_vit.alloc(n * (3 * vd).max(2 * inter) * 4)?;
            let d_q = g_vit.alloc(n * vd * 4)?;
            let d_k = g_vit.alloc(n * vd * 4)?;
            let d_v = g_vit.alloc(n * vd * 4)?;
            let d_attn_o = g_vit.alloc(n * vd * 4)?;
            let d_act = g_vit.alloc(n * inter * 4)?;

            // 1. PatchEmbed.
            self.launch_linear(&self.patch_w, Some(&self.patch_b), &d_patches, &d_x, vd, patch_dim, n, false)?;

            // 2. 32 ViT blocks.
            let scale = (hd as f32).powf(-0.5);
            for blk in &self.blocks {
                self.launch_rmsnorm(&d_x, &blk.norm1, &d_norm, vd, n)?;
                self.launch_linear(&blk.wqkv_w, Some(&blk.wqkv_b), &d_norm, &d_wide, 3 * vd, vd, n, false)?;
                {
                    let mut qkv_p = d_wide.handle;
                    let mut cos_p = d_cos.handle;
                    let mut sin_p = d_sin.handle;
                    let mut q_p = d_q.handle;
                    let mut k_p = d_k.handle;
                    let mut v_p = d_v.handle;
                    let mut nhu = nh as u32;
                    let mut hdu = hd as u32;
                    let mut args: [*mut c_void; 8] = [
                        &mut qkv_p as *mut _ as *mut c_void,
                        &mut cos_p as *mut _ as *mut c_void,
                        &mut sin_p as *mut _ as *mut c_void,
                        &mut q_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut nhu as *mut _ as *mut c_void,
                        &mut hdu as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `d_wide` holds at least `[n, 3*vd]`, `cos`/`sin` are `[n, hd/2]`, `q`/`k`/`v` are `[n, vd]`.
                    unsafe { self.k.qkv_rope.launch((nhu, n as u32, 1), ((hdu / 2).max(1), 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                }
                if hd == 64 {
                    let mut q_p = d_q.handle;
                    let mut k_p = d_k.handle;
                    let mut v_p = d_v.handle;
                    let mut o_p = d_attn_o.handle;
                    let mut nu = n as u32;
                    let mut nhu = nh as u32;
                    let mut sc = scale;
                    let mut args: [*mut c_void; 7] = [
                        &mut q_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut nu as *mut _ as *mut c_void,
                        &mut nhu as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `q`/`k`/`v`/`attn_o` hold `[n, num_heads * 64]` f32.
                    unsafe { self.k.attn_tc_d64.launch((nhu, nu.div_ceil(128), 1), (256, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                } else {
                    let mut q_p = d_q.handle;
                    let mut k_p = d_k.handle;
                    let mut v_p = d_v.handle;
                    let mut o_p = d_attn_o.handle;
                    let mut nu = n as u32;
                    let mut nhu = nh as u32;
                    let mut hdu = hd as u32;
                    let mut sc = scale;
                    let mut args: [*mut c_void; 8] = [
                        &mut q_p as *mut _ as *mut c_void,
                        &mut k_p as *mut _ as *mut c_void,
                        &mut v_p as *mut _ as *mut c_void,
                        &mut o_p as *mut _ as *mut c_void,
                        &mut nu as *mut _ as *mut c_void,
                        &mut nhu as *mut _ as *mut c_void,
                        &mut hdu as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `q`/`k`/`v`/`attn_o` hold `[n, vd]` with `hd <= 128`.
                    unsafe { self.k.attn.launch((nhu, nu, 1), (32, 1, 1), &mut args) }.map_err(cuda_err)?;
                }
                self.launch_linear(&blk.wo_w, Some(&blk.wo_b), &d_attn_o, &d_x, vd, vd, n, true)?;

                self.launch_rmsnorm(&d_x, &blk.norm2, &d_norm, vd, n)?;
                self.launch_linear(&blk.mlp_w1, None, &d_norm, &d_wide, 2 * inter, vd, n, false)?;
                {
                    let mut gu_p = d_wide.handle;
                    let mut a_p = d_act.handle;
                    let mut iu = inter as u32;
                    let mut args: [*mut c_void; 3] = [
                        &mut gu_p as *mut _ as *mut c_void,
                        &mut a_p as *mut _ as *mut c_void,
                        &mut iu as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `d_wide` holds at least `[n, 2*inter]`, `act` is `[n, inter]`.
                    unsafe { self.k.swiglu.launch((iu.div_ceil(256), n as u32, 1), (256, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                }
                self.launch_linear(&blk.mlp_w2, None, &d_act, &d_x, vd, inter, n, true)?;
            }

            // 3. Final vision RMSNorm into `d_norm` before dropping ViT scratch.
            self.launch_rmsnorm(&d_x, &self.norm, &d_norm, vd, n)?;
            self.dev.synchronize().map_err(cuda_err)?;
        }

        // 4. 3x3 unfold Aligner.
        let d_unfold = g_out.alloc(n_llm * align_in_dim * 4)?;
        let d_mid = g_out.alloc(n_llm * self.llm_dim * 4)?;
        let d_out = g_out.alloc(n_llm * self.llm_dim * 4)?;
        {
            let mut x_p = d_norm.handle;
            let mut o_p = d_unfold.handle;
            let mut nvh = n_vit_h as u32;
            let mut nvw = n_vit_w as u32;
            let mut nlw = n_llm_w as u32;
            let mut vdu = vd as u32;
            let mut ru = r as u32;
            let mut args: [*mut c_void; 7] = [
                &mut x_p as *mut _ as *mut c_void,
                &mut o_p as *mut _ as *mut c_void,
                &mut nvh as *mut _ as *mut c_void,
                &mut nvw as *mut _ as *mut c_void,
                &mut nlw as *mut _ as *mut c_void,
                &mut vdu as *mut _ as *mut c_void,
                &mut ru as *mut _ as *mut c_void,
            ];
            // SAFETY: `d_norm` is `[n_vit_h * n_vit_w, vd]`; `d_unfold` is `[n_llm, vd * r * r]`.
            unsafe {
                self.k.aligner_unfold.launch(
                    ((align_in_dim as u32).div_ceil(256), n_llm as u32, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            .map_err(cuda_err)?;
        }
        self.launch_linear(
            &self.aligner_w1,
            Some(&self.aligner_b1),
            &d_unfold,
            &d_mid,
            self.llm_dim,
            align_in_dim,
            n_llm,
            false,
        )?;
        {
            let mut mp = d_mid.handle;
            let mut tot = (n_llm * self.llm_dim) as u32;
            let mut args: [*mut c_void; 2] = [&mut mp as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void];
            // SAFETY: `d_mid` holds `n_llm * llm_dim` f32s.
            unsafe { self.k.gelu_exact_inplace.launch((tot.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(cuda_err)?;
        }
        self.launch_linear(
            &self.aligner_w2,
            Some(&self.aligner_b2),
            &d_mid,
            &d_out,
            self.llm_dim,
            self.llm_dim,
            n_llm,
            false,
        )?;

        let mut host = vec![0.0f32; n_llm * self.llm_dim];
        self.dev.download(&d_out, f32_as_bytes_mut(&mut host)).map_err(cuda_err)?;
        Ok(host)
    }

    /// Encodes `patches` on GPU into the full LLM token span including learned delimiters:
    /// `[image_start] + ([row_tokens, image_newline] * n_llm_h) + [image_end]`.
    pub fn encode_image_span(&self, patches: &[f32], n_vit_h: usize, n_vit_w: usize) -> Result<Vec<f32>, ModelError> {
        let aligned = self.encode_patches(patches, n_vit_h, n_vit_w)?;
        let r = self.vcfg.downsample_ratio;
        let n_llm_h = n_vit_h.div_ceil(r);
        let n_llm_w = n_vit_w.div_ceil(r);
        let total = num_image_tokens(n_llm_h, n_llm_w);
        let mut span = Vec::with_capacity(total * self.llm_dim);
        span.extend_from_slice(&self.image_start);
        for bh in 0..n_llm_h {
            let row_start = bh * n_llm_w * self.llm_dim;
            let row_end = (bh + 1) * n_llm_w * self.llm_dim;
            span.extend_from_slice(&aligned[row_start..row_end]);
            span.extend_from_slice(&self.image_newline);
        }
        span.extend_from_slice(&self.image_end);
        Ok(span)
    }
}

impl DeepseekV41VisionEncoder for DeepseekV41VisionCuda<'_, '_> {
    fn config(&self) -> DeepseekV41VisionConfig {
        DeepseekV41VisionCuda::config(self)
    }

    fn encode_image_span(&self, patches: &[f32], n_vit_h: usize, n_vit_w: usize) -> Result<Vec<f32>, ModelError> {
        DeepseekV41VisionCuda::encode_image_span(self, patches, n_vit_h, n_vit_w)
    }
}

impl Drop for DeepseekV41VisionCuda<'_, '_> {
    fn drop(&mut self) {
        for b in
            [self.patch_w, self.patch_b, self.norm, self.aligner_w1, self.aligner_b1, self.aligner_w2, self.aligner_b2]
        {
            let _ = self.dev.free(b);
        }
        for blk in self.blocks.drain(..) {
            for b in [blk.norm1, blk.norm2, blk.wqkv_w, blk.wqkv_b, blk.wo_w, blk.wo_b, blk.mlp_w1, blk.mlp_w2] {
                let _ = self.dev.free(b);
            }
        }
    }
}

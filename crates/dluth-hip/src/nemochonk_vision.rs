//! AMD Strix Halo (`gfx1151`) HIP implementation of `NemoChonkVisionEncoder` (30-layer
//! Pixtral ViT + spatial `PatchMerger` + `VisionLanguageAdapter`).

use crate::device::HipDevice;
use crate::error::HipError;
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, Backend, Buffer, CoreError, DType};
use dluth_model::nemochonk::{
    precompute_rope_2d, validate_vision_weights, NemoChonkConfig, NemoChonkVisionConfig, NemoChonkVisionEncoder,
    VISION_NORM_EPS,
};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;

fn hip_err(e: HipError) -> ModelError {
    ModelError::Device(e.to_string())
}

fn core_err(e: CoreError) -> ModelError {
    ModelError::Device(e.to_string())
}

fn ptr_arg(val: &mut u64) -> *mut c_void {
    val as *mut u64 as *mut c_void
}

fn u32_arg(val: &mut u32) -> *mut c_void {
    val as *mut u32 as *mut c_void
}

fn f32_arg(val: &mut f32) -> *mut c_void {
    val as *mut f32 as *mut c_void
}

struct OwnedBuf<'d> {
    dev: &'d HipDevice,
    buf: Option<Buffer>,
}

impl<'d> OwnedBuf<'d> {
    fn alloc(dev: &'d HipDevice, bytes: usize) -> Result<Self, ModelError> {
        let buf = dev.alloc(bytes).map_err(core_err)?;
        Ok(Self { dev, buf: Some(buf) })
    }

    fn upload_bytes(dev: &'d HipDevice, data: &[u8]) -> Result<Self, ModelError> {
        let owned = Self::alloc(dev, data.len())?;
        dev.upload(owned.buf(), data).map_err(core_err)?;
        Ok(owned)
    }

    fn upload_f32_slice(dev: &'d HipDevice, vals: &[f32]) -> Result<Self, ModelError> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Self::upload_bytes(dev, &bytes)
    }

    fn upload_f32_tensor(dev: &'d HipDevice, w: &Weights, name: &str) -> Result<Self, ModelError> {
        let info = w.info(name)?;
        let raw = w.bytes(name)?;
        match info.dtype {
            DType::F32 => Self::upload_bytes(dev, raw),
            DType::BF16 => {
                let vals: Vec<f32> =
                    raw.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect();
                Self::upload_f32_slice(dev, &vals)
            }
            other => Err(ModelError::Format(format!("{name}: unexpected dtype {other:?}"))),
        }
    }

    fn buf(&self) -> &Buffer {
        self.buf.as_ref().expect("buffer alive")
    }

    fn handle(&self) -> u64 {
        self.buf().handle
    }
}

impl Drop for OwnedBuf<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            let _ = self.dev.free(buf);
        }
    }
}

struct VisionLayerDev<'d> {
    attn_norm: OwnedBuf<'d>,
    wq: OwnedBuf<'d>,
    wk: OwnedBuf<'d>,
    wv: OwnedBuf<'d>,
    wo: OwnedBuf<'d>,
    ffn_norm: OwnedBuf<'d>,
    w1: OwnedBuf<'d>,
    w2: OwnedBuf<'d>,
    w3: OwnedBuf<'d>,
}

struct VisionKernels<'m> {
    matmul_bf16: Kernel<'m>,
    matmul_bf16_wmma: Kernel<'m>,
    f32_to_bf16: Kernel<'m>,
    rmsnorm_batch: Kernel<'m>,
    add_inplace: Kernel<'m>,
    rope_2d: Kernel<'m>,
    attn: Kernel<'m>,
    swiglu_mul: Kernel<'m>,
    gelu_tanh: Kernel<'m>,
    patch_merge: Kernel<'m>,
}

impl<'m> VisionKernels<'m> {
    fn load(module: &'m Module<'_>) -> Result<Self, ModelError> {
        Ok(Self {
            matmul_bf16: module.kernel("nemochonk_matmul_bf16").map_err(hip_err)?,
            matmul_bf16_wmma: module.kernel("nemochonk_matmul_bf16_wmma").map_err(hip_err)?,
            f32_to_bf16: module.kernel("nemochonk_f32_to_bf16").map_err(hip_err)?,
            rmsnorm_batch: module.kernel("nemochonk_rmsnorm_batch").map_err(hip_err)?,
            add_inplace: module.kernel("nemochonk_add_inplace").map_err(hip_err)?,
            rope_2d: module.kernel("nemochonk_vit_rope_2d").map_err(hip_err)?,
            attn: module.kernel("nemochonk_vit_attn").map_err(hip_err)?,
            swiglu_mul: module.kernel("nemochonk_vit_swiglu_mul").map_err(hip_err)?,
            gelu_tanh: module.kernel("nemochonk_vit_gelu_tanh").map_err(hip_err)?,
            patch_merge: module.kernel("nemochonk_vit_patch_merge").map_err(hip_err)?,
        })
    }
}

/// GPU implementation of `NemoChonkVisionEncoder` for AMD Strix Halo (`gfx1151`).
pub struct HipNemoChonkVision<'d, 'm> {
    dev: &'d HipDevice,
    k: VisionKernels<'m>,
    vcfg: NemoChonkVisionConfig,
    text_dim: usize,
    text_norm_eps: f32,
    patch_conv: OwnedBuf<'d>,
    ln_pre: OwnedBuf<'d>,
    layers: Vec<VisionLayerDev<'d>>,
    pre_mm_norm: OwnedBuf<'d>,
    merging_layer: OwnedBuf<'d>,
    adapter_w_in: OwnedBuf<'d>,
    adapter_w_out: OwnedBuf<'d>,
}

impl<'d, 'm> HipNemoChonkVision<'d, 'm> {
    /// Validates and uploads all vision encoder, patch merger, and adapter weights to `dev`.
    pub fn load(
        dev: &'d HipDevice,
        module: &'m Module<'d>,
        cfg: &NemoChonkConfig,
        weights: &Weights,
    ) -> Result<Self, ModelError> {
        validate_vision_weights(weights, cfg)?;
        let vcfg = cfg.vision.expect("validated vision config present");
        if vcfg.head_dim() > 256 {
            return Err(ModelError::Unsupported("HIP vision attention requires head_dim <= 256".into()));
        }
        let k = VisionKernels::load(module)?;
        let patch_conv = OwnedBuf::upload_bytes(dev, weights.bytes("vision_encoder.patch_conv.weight")?)?;
        let ln_pre = OwnedBuf::upload_f32_tensor(dev, weights, "vision_encoder.ln_pre.weight")?;
        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{l}");
            layers.push(VisionLayerDev {
                attn_norm: OwnedBuf::upload_f32_tensor(dev, weights, &format!("{p}.attention_norm.weight"))?,
                wq: OwnedBuf::upload_bytes(dev, weights.bytes(&format!("{p}.attention.wq.weight"))?)?,
                wk: OwnedBuf::upload_bytes(dev, weights.bytes(&format!("{p}.attention.wk.weight"))?)?,
                wv: OwnedBuf::upload_bytes(dev, weights.bytes(&format!("{p}.attention.wv.weight"))?)?,
                wo: OwnedBuf::upload_bytes(dev, weights.bytes(&format!("{p}.attention.wo.weight"))?)?,
                ffn_norm: OwnedBuf::upload_f32_tensor(dev, weights, &format!("{p}.ffn_norm.weight"))?,
                w1: OwnedBuf::upload_bytes(dev, weights.bytes(&format!("{p}.feed_forward.w1.weight"))?)?,
                w2: OwnedBuf::upload_bytes(dev, weights.bytes(&format!("{p}.feed_forward.w2.weight"))?)?,
                w3: OwnedBuf::upload_bytes(dev, weights.bytes(&format!("{p}.feed_forward.w3.weight"))?)?,
            });
            if (l + 1) % 6 == 0 {
                weights.advise_dontneed_all();
            }
        }
        let pre_mm_norm = OwnedBuf::upload_f32_tensor(dev, weights, "pre_mm_projector_norm.weight")?;
        let merging_layer = OwnedBuf::upload_bytes(dev, weights.bytes("patch_merger.merging_layer.weight")?)?;
        let adapter_w_in = OwnedBuf::upload_bytes(dev, weights.bytes("vision_language_adapter.w_in.weight")?)?;
        let adapter_w_out = OwnedBuf::upload_bytes(dev, weights.bytes("vision_language_adapter.w_out.weight")?)?;
        weights.advise_dontneed_all();
        dev.synchronize().map_err(core_err)?;

        Ok(Self {
            dev,
            k,
            vcfg,
            text_dim: cfg.dim,
            text_norm_eps: cfg.norm_eps,
            patch_conv,
            ln_pre,
            layers,
            pre_mm_norm,
            merging_layer,
            adapter_w_in,
            adapter_w_out,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_matmul(
        &self,
        weight: &OwnedBuf<'d>,
        x: &OwnedBuf<'d>,
        x_bf16: &OwnedBuf<'d>,
        out: &OwnedBuf<'d>,
        rows: usize,
        cols: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut w_p = weight.handle();
        let mut x_p = x.handle();
        let mut o_p = out.handle();
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let mut apply = 0u32;
        let mut clamp = 1.0f32;
        if batch >= 32 && cols.is_multiple_of(64) {
            let mut xb_p = x_bf16.handle();
            let mut n = (batch * cols) as u32;
            let units = if n.is_multiple_of(8) { n / 8 } else { n };
            let mut c_args = [ptr_arg(&mut x_p), ptr_arg(&mut xb_p), u32_arg(&mut n)];
            // SAFETY: `x` holds `batch * cols` f32s and `x_bf16` holds at least `batch * cols` u16s.
            unsafe { self.k.f32_to_bf16.launch((units.div_ceil(256), 1, 1), (256, 1, 1), &mut c_args) }
                .map_err(hip_err)?;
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
            // SAFETY: `cols % 64 == 0`, `weight[rows, cols]` BF16, `x_bf16[batch, cols]` BF16, `out[batch, rows]` f32.
            unsafe { self.k.matmul_bf16_wmma.launch((b.div_ceil(128), r.div_ceil(64), 1), (256, 1, 1), &mut args) }
                .map_err(hip_err)
        } else {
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
            // SAFETY: `weight[rows, cols]` BF16, `x[batch, cols]` f32, `out[batch, rows]` f32.
            unsafe { self.k.matmul_bf16.launch((r.div_ceil(4), b.div_ceil(4), 1), (128, 1, 1), &mut args) }
                .map_err(hip_err)
        }
    }

    fn launch_rmsnorm(
        &self,
        x: &OwnedBuf<'d>,
        norm_w: &OwnedBuf<'d>,
        out: &OwnedBuf<'d>,
        batch: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        let mut x_p = x.handle();
        let mut nw = norm_w.handle();
        let mut o_p = out.handle();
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
        // SAFETY: `x[batch, dim]`, `out[batch, dim]`, and `norm_w[dim]` are live device allocations.
        unsafe { self.k.rmsnorm_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_add_inplace(&self, dst: &OwnedBuf<'d>, a: &OwnedBuf<'d>, n: usize) -> Result<(), ModelError> {
        let mut d_p = dst.handle();
        let mut a_p = a.handle();
        let mut b_p = 0u64;
        let mut len = n as u32;
        let mut args = [ptr_arg(&mut d_p), ptr_arg(&mut a_p), ptr_arg(&mut b_p), u32_arg(&mut len)];
        // SAFETY: `dst` and `a` each hold at least `n` f32 elements.
        unsafe { self.k.add_inplace.launch((len.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }
}

impl NemoChonkVisionEncoder for HipNemoChonkVision<'_, '_> {
    fn vision_cfg(&self) -> NemoChonkVisionConfig {
        self.vcfg
    }

    fn text_dim(&self) -> usize {
        self.text_dim
    }

    fn encode(&self, patches: &[f32], grid_h: usize, grid_w: usize) -> Result<Vec<f32>, ModelError> {
        let v = &self.vcfg;
        let s = v.spatial_merge_size;
        if grid_h == 0 || grid_w == 0 || !grid_h.is_multiple_of(s) || !grid_w.is_multiple_of(s) {
            return Err(ModelError::Format(format!(
                "vision grid {grid_h}x{grid_w} must be positive and divisible by spatial_merge_size={s}"
            )));
        }
        let n_tok = grid_h * grid_w;
        let patch_flat = v.num_channels * v.patch_size * v.patch_size;
        if patches.len() != n_tok * patch_flat {
            return Err(ModelError::Format(format!(
                "vision patches length {} != {} * {patch_flat}",
                patches.len(),
                n_tok
            )));
        }

        let dv = v.hidden_size;
        let inter = v.intermediate_size;
        let n_heads = v.num_attention_heads;
        let hd = v.head_dim();
        let mh = grid_h / s;
        let mw = grid_w / s;
        let merged_n = mh * mw;
        let merged_dim = v.merged_dim();

        let patches_dev = OwnedBuf::upload_f32_slice(self.dev, patches)?;
        let rope_pairs = precompute_rope_2d(grid_h, grid_w, hd, v.rope_theta);
        let mut rope_flat = Vec::with_capacity(rope_pairs.len() * 2);
        for (c, sn) in rope_pairs {
            rope_flat.push(c);
            rope_flat.push(sn);
        }
        let rope_dev = OwnedBuf::upload_f32_slice(self.dev, &rope_flat)?;

        let x = OwnedBuf::alloc(self.dev, n_tok * dv * 4)?;
        let normed = OwnedBuf::alloc(self.dev, n_tok * dv * 4)?;
        let q = OwnedBuf::alloc(self.dev, n_tok * dv * 4)?;
        let k = OwnedBuf::alloc(self.dev, n_tok * dv * 4)?;
        let vv = OwnedBuf::alloc(self.dev, n_tok * dv * 4)?;
        let ctx = OwnedBuf::alloc(self.dev, n_tok * dv * 4)?;
        let gate = OwnedBuf::alloc(self.dev, n_tok * inter * 4)?;
        let up = OwnedBuf::alloc(self.dev, n_tok * inter * 4)?;
        let x_bf16 =
            OwnedBuf::alloc(self.dev, n_tok * dv.max(inter).max(patch_flat).max(merged_dim).max(self.text_dim) * 2)?;

        // 1. patch_conv + ln_pre
        self.launch_matmul(&self.patch_conv, &patches_dev, &x_bf16, &normed, dv, patch_flat, n_tok)?;
        self.launch_rmsnorm(&normed, &self.ln_pre, &x, n_tok, dv, VISION_NORM_EPS)?;

        // 2. 30 ViT layers
        for layer in &self.layers {
            self.launch_rmsnorm(&x, &layer.attn_norm, &normed, n_tok, dv, VISION_NORM_EPS)?;
            self.launch_matmul(&layer.wq, &normed, &x_bf16, &q, dv, dv, n_tok)?;
            self.launch_matmul(&layer.wk, &normed, &x_bf16, &k, dv, dv, n_tok)?;
            self.launch_matmul(&layer.wv, &normed, &x_bf16, &vv, dv, dv, n_tok)?;

            // 2D RoPE on Q and K
            {
                let mut qp = q.handle();
                let mut kp = k.handle();
                let mut rp = rope_dev.handle();
                let mut nt = n_tok as u32;
                let mut nh = n_heads as u32;
                let mut hdim = hd as u32;
                let mut args = [
                    ptr_arg(&mut qp),
                    ptr_arg(&mut kp),
                    ptr_arg(&mut rp),
                    u32_arg(&mut nt),
                    u32_arg(&mut nh),
                    u32_arg(&mut hdim),
                ];
                // SAFETY: `q`, `k` hold `n_tok * n_heads * head_dim` f32s; `rope_dev` holds `n_tok * (head_dim/2)` float2s.
                unsafe { self.k.rope_2d.launch((nt, nh, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
            }

            // Bidirectional full self-attention
            {
                let mut qp = q.handle();
                let mut kp = k.handle();
                let mut vp = vv.handle();
                let mut op = ctx.handle();
                let mut nt = n_tok as u32;
                let mut nh = n_heads as u32;
                let mut hdim = hd as u32;
                let mut args = [
                    ptr_arg(&mut qp),
                    ptr_arg(&mut kp),
                    ptr_arg(&mut vp),
                    ptr_arg(&mut op),
                    u32_arg(&mut nt),
                    u32_arg(&mut nh),
                    u32_arg(&mut hdim),
                ];
                // SAFETY: `q`, `k`, `v`, `ctx` hold `n_tok * n_heads * head_dim` f32s and `head_dim <= 256`.
                unsafe { self.k.attn.launch((nt, nh, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
            }

            self.launch_matmul(&layer.wo, &ctx, &x_bf16, &normed, dv, dv, n_tok)?;
            self.launch_add_inplace(&x, &normed, n_tok * dv)?;

            // SwiGLU FFN
            self.launch_rmsnorm(&x, &layer.ffn_norm, &normed, n_tok, dv, VISION_NORM_EPS)?;
            self.launch_matmul(&layer.w1, &normed, &x_bf16, &gate, inter, dv, n_tok)?;
            self.launch_matmul(&layer.w3, &normed, &x_bf16, &up, inter, dv, n_tok)?;
            {
                let mut gp = gate.handle();
                let mut up_p = up.handle();
                let mut op = gate.handle();
                let mut n = (n_tok * inter) as u32;
                let mut args = [ptr_arg(&mut gp), ptr_arg(&mut up_p), ptr_arg(&mut op), u32_arg(&mut n)];
                // SAFETY: `gate` and `up` hold `n_tok * inter` f32s.
                unsafe { self.k.swiglu_mul.launch((n.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                    .map_err(hip_err)?;
            }
            self.launch_matmul(&layer.w2, &gate, &x_bf16, &normed, dv, inter, n_tok)?;
            self.launch_add_inplace(&x, &normed, n_tok * dv)?;
        }

        // 3. pre_mm_projector_norm (uses text model's norm_eps)
        self.launch_rmsnorm(&x, &self.pre_mm_norm, &normed, n_tok, dv, self.text_norm_eps)?;

        // 4. PatchMerger unfold + linear
        let merged_in = OwnedBuf::alloc(self.dev, merged_n * merged_dim * 4)?;
        {
            let mut sp = normed.handle();
            let mut dp = merged_in.handle();
            let mut gh = grid_h as u32;
            let mut gw = grid_w as u32;
            let mut d_v = dv as u32;
            let mut mrg = s as u32;
            let mut args = [
                ptr_arg(&mut sp),
                ptr_arg(&mut dp),
                u32_arg(&mut gh),
                u32_arg(&mut gw),
                u32_arg(&mut d_v),
                u32_arg(&mut mrg),
            ];
            // SAFETY: `normed[grid_h * grid_w, dv]` and `merged_in[merged_n, dv * merge^2]` match grid dims.
            unsafe { self.k.patch_merge.launch((merged_n as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }
        let merged = OwnedBuf::alloc(self.dev, merged_n * dv * 4)?;
        self.launch_matmul(&self.merging_layer, &merged_in, &x_bf16, &merged, dv, merged_dim, merged_n)?;

        // 5. VisionLanguageAdapter (w_in -> gelu_tanh -> w_out)
        let adapter_mid = OwnedBuf::alloc(self.dev, merged_n * self.text_dim * 4)?;
        self.launch_matmul(&self.adapter_w_in, &merged, &x_bf16, &adapter_mid, self.text_dim, dv, merged_n)?;
        {
            let mut xp = adapter_mid.handle();
            let mut n = (merged_n * self.text_dim) as u32;
            let mut args = [ptr_arg(&mut xp), u32_arg(&mut n)];
            // SAFETY: `adapter_mid` holds `merged_n * text_dim` f32s.
            unsafe { self.k.gelu_tanh.launch((n.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }
        let out_dev = OwnedBuf::alloc(self.dev, merged_n * self.text_dim * 4)?;
        self.launch_matmul(
            &self.adapter_w_out,
            &adapter_mid,
            &x_bf16,
            &out_dev,
            self.text_dim,
            self.text_dim,
            merged_n,
        )?;

        let mut bytes = vec![0u8; merged_n * self.text_dim * 4];
        self.dev.download(out_dev.buf(), &mut bytes).map_err(core_err)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
    }
}

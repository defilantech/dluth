//! Pixtral 30-layer vision encoder, spatial `PatchMerger`, and `VisionLanguageAdapter`
//! for Mistral 5 Nano / NemoChonk.
//!
//! Architecture (matching `params.json` `vision_encoder` and upstream vLLM `pixtral.py` +
//! `MistralLarge5ForConditionalGeneration`):
//! - Non-overlapping `patch_conv` (`[hidden_size, 3, patch_size, patch_size]`, no bias);
//! - `ln_pre` RMSNorm (`eps = 1e-5`);
//! - `num_hidden_layers` (`30`) full bidirectional ViT blocks with RMSNorm (`eps = 1e-5`),
//!   2D complex RoPE (`freqs_h = outer(y, freqs[::2])`, `freqs_w = outer(x, freqs[1::2])`),
//!   and SwiGLU (`w2(silu(w1(x)) * w3(x))`);
//! - `pre_mm_projector_norm` RMSNorm (`eps = text_cfg.norm_eps`);
//! - `PatchMerger` (`unfold` channel-outer `spatial_merge_size x spatial_merge_size` layout
//!   followed by `patch_merger.merging_layer.weight`);
//! - `VisionLanguageAdapter` (`w_in` -> tanh-approximate GELU -> `w_out`, no bias).

use crate::error::ModelError;
use crate::nemochonk::config::{validate_vision_weights, NemoChonkConfig, NemoChonkVisionConfig};
use crate::weights::Weights;
use dluth_core::{bf16_to_f32, DType};
use dluth_kernels::cpu;
use image::imageops::FilterType;
use std::path::Path;

/// CLIP RGB normalization constants used by Mistral / Pixtral checkpoints.
#[allow(clippy::excessive_precision)]
pub const PIXTRAL_IMAGE_MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
#[allow(clippy::excessive_precision)]
pub const PIXTRAL_IMAGE_STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Default upper bound on decoded input image pixel area (`width * height`), matching `--max-image-pixels`.
pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 4_194_304;

/// RMSNorm epsilon inside the Pixtral ViT (`ln_pre`, `attention_norm`, `ffn_norm`).
pub const VISION_NORM_EPS: f32 = 1e-5;

/// Preprocessed image patches ready for `NemoChonkVisionEncoder::encode`.
#[derive(Clone, Debug)]
pub struct PreparedNemoChonkImage {
    pub grid_h: usize,
    pub grid_w: usize,
    pub merged_h: usize,
    pub merged_w: usize,
    /// Flattened `[grid_h * grid_w, 3 * patch_size * patch_size]` normalized f32 patches in CHW order.
    pub patches: Vec<f32>,
}

impl PreparedNemoChonkImage {
    pub fn num_merged_tokens(&self) -> usize {
        self.merged_h * self.merged_w
    }
}

/// Computes `(target_h, target_w)` for an image of size `(src_h, src_w)` under Pixtral's
/// `max_image_size` and `patch_size * spatial_merge_size` alignment rules.
pub fn target_image_dimensions(src_h: usize, src_w: usize, cfg: &NemoChonkVisionConfig) -> (usize, usize) {
    let block = cfg.patch_size * cfg.spatial_merge_size;
    let max_aligned = (cfg.max_image_size / block).max(1) * block;
    let max_side = src_h.max(src_w).max(1);
    let (scaled_h, scaled_w) = if max_side > max_aligned {
        let ratio = max_aligned as f64 / max_side as f64;
        (((src_h as f64 * ratio).round() as usize).max(1), ((src_w as f64 * ratio).round() as usize).max(1))
    } else {
        (src_h.max(1), src_w.max(1))
    };
    let round_block = |v: usize| -> usize { v.div_ceil(block).max(1) * block };
    (round_block(scaled_h).min(max_aligned), round_block(scaled_w).min(max_aligned))
}

/// Decodes raw image bytes (PNG/JPEG/WebP/GIF), checks pixel limits, resizes to a multiple of
/// `patch_size * spatial_merge_size`, normalizes with CLIP mean/std, and extracts CHW patches.
pub fn preprocess_image_bytes(
    bytes: &[u8],
    cfg: &NemoChonkVisionConfig,
    max_pixels: usize,
) -> Result<PreparedNemoChonkImage, ModelError> {
    let img = image::load_from_memory(bytes).map_err(|e| ModelError::Format(format!("invalid image data: {e}")))?;
    let (src_w, src_h) = (img.width() as usize, img.height() as usize);
    if src_w == 0 || src_h == 0 {
        return Err(ModelError::Format("image has zero width or height".into()));
    }
    let area = src_w.saturating_mul(src_h);
    if area > max_pixels {
        return Err(ModelError::Format(format!(
            "image pixel area {src_w}x{src_h} ({area}) exceeds --max-image-pixels ({max_pixels})"
        )));
    }
    let (target_h, target_w) = target_image_dimensions(src_h, src_w, cfg);
    let rgb = img.resize_exact(target_w as u32, target_h as u32, FilterType::CatmullRom).to_rgb8();

    let p = cfg.patch_size;
    let s = cfg.spatial_merge_size;
    let grid_h = target_h / p;
    let grid_w = target_w / p;
    let merged_h = grid_h / s;
    let merged_w = grid_w / s;
    let patch_flat = cfg.num_channels * p * p;
    let mut patches = vec![0.0f32; grid_h * grid_w * patch_flat];

    let raw = rgb.as_raw();
    for gy in 0..grid_h {
        for gx in 0..grid_w {
            let patch_base = (gy * grid_w + gx) * patch_flat;
            for c in 0..3usize {
                let mean = PIXTRAL_IMAGE_MEAN[c];
                let inv_std = 1.0 / PIXTRAL_IMAGE_STD[c];
                let ch_base = patch_base + c * p * p;
                for py in 0..p {
                    let y = gy * p + py;
                    for px in 0..p {
                        let x = gx * p + px;
                        let pix = raw[(y * target_w + x) * 3 + c] as f32 / 255.0;
                        patches[ch_base + py * p + px] = (pix - mean) * inv_std;
                    }
                }
            }
        }
    }
    Ok(PreparedNemoChonkImage { grid_h, grid_w, merged_h, merged_w, patches })
}

/// Reads an image file from disk and preprocesses it for NemoChonk vision encoding.
pub fn preprocess_image_file(
    path: &Path,
    cfg: &NemoChonkVisionConfig,
    max_pixels: usize,
) -> Result<PreparedNemoChonkImage, ModelError> {
    let bytes = std::fs::read(path).map_err(|e| ModelError::Io { path: path.to_path_buf(), source: e })?;
    preprocess_image_bytes(&bytes, cfg, max_pixels)
}

/// Backend contract for running the NemoChonk Pixtral vision encoder (CPU oracle or HIP GPU).
pub trait NemoChonkVisionEncoder {
    fn vision_cfg(&self) -> NemoChonkVisionConfig;
    fn text_dim(&self) -> usize;

    /// Encodes normalized patches `[grid_h * grid_w, 3 * patch_size * patch_size]` into merged
    /// text-space embeddings `[(grid_h / merge) * (grid_w / merge) * text_dim]`.
    fn encode(&self, patches: &[f32], grid_h: usize, grid_w: usize) -> Result<Vec<f32>, ModelError>;
}

fn load_f32_vec(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let info = w.info(name)?;
    let bytes = w.bytes(name)?;
    Ok(match info.dtype {
        DType::F32 => bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        DType::BF16 => bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect(),
        other => return Err(ModelError::Format(format!("{name}: unexpected dtype {other:?}"))),
    })
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

struct VisionLayerWeights<'a> {
    attn_norm: Vec<f32>,
    wq: &'a [u8],
    wk: &'a [u8],
    wv: &'a [u8],
    wo: &'a [u8],
    ffn_norm: Vec<f32>,
    w1: &'a [u8],
    w2: &'a [u8],
    w3: &'a [u8],
}

/// CPU reference implementation of the NemoChonk Pixtral vision encoder in `f32`.
pub struct CpuNemoChonkVision<'a> {
    vcfg: NemoChonkVisionConfig,
    text_dim: usize,
    text_norm_eps: f32,
    patch_conv: &'a [u8],
    ln_pre: Vec<f32>,
    layers: Vec<VisionLayerWeights<'a>>,
    pre_mm_norm: Vec<f32>,
    merging_layer: &'a [u8],
    adapter_w_in: &'a [u8],
    adapter_w_out: &'a [u8],
}

impl<'a> CpuNemoChonkVision<'a> {
    pub fn load(cfg: &NemoChonkConfig, weights: &'a Weights) -> Result<Self, ModelError> {
        validate_vision_weights(weights, cfg)?;
        let vcfg = cfg.vision.expect("validated vision config present");
        let mut layers = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let p = format!("vision_encoder.transformer.layers.{l}");
            layers.push(VisionLayerWeights {
                attn_norm: load_f32_vec(weights, &format!("{p}.attention_norm.weight"))?,
                wq: weights.bytes(&format!("{p}.attention.wq.weight"))?,
                wk: weights.bytes(&format!("{p}.attention.wk.weight"))?,
                wv: weights.bytes(&format!("{p}.attention.wv.weight"))?,
                wo: weights.bytes(&format!("{p}.attention.wo.weight"))?,
                ffn_norm: load_f32_vec(weights, &format!("{p}.ffn_norm.weight"))?,
                w1: weights.bytes(&format!("{p}.feed_forward.w1.weight"))?,
                w2: weights.bytes(&format!("{p}.feed_forward.w2.weight"))?,
                w3: weights.bytes(&format!("{p}.feed_forward.w3.weight"))?,
            });
        }
        Ok(Self {
            vcfg,
            text_dim: cfg.dim,
            text_norm_eps: cfg.norm_eps,
            patch_conv: weights.bytes("vision_encoder.patch_conv.weight")?,
            ln_pre: load_f32_vec(weights, "vision_encoder.ln_pre.weight")?,
            layers,
            pre_mm_norm: load_f32_vec(weights, "pre_mm_projector_norm.weight")?,
            merging_layer: weights.bytes("patch_merger.merging_layer.weight")?,
            adapter_w_in: weights.bytes("vision_language_adapter.w_in.weight")?,
            adapter_w_out: weights.bytes("vision_language_adapter.w_out.weight")?,
        })
    }
}

/// Computes 2D RoPE `(cos, sin)` pairs `[grid_h * grid_w, head_dim / 2]` matching Pixtral's
/// `precompute_freqs_cis_2d` (`freqs_h = outer(y, freqs[::2])`, `freqs_w = outer(x, freqs[1::2])`).
pub fn precompute_rope_2d(grid_h: usize, grid_w: usize, head_dim: usize, theta: f32) -> Vec<(f32, f32)> {
    let half = head_dim / 2;
    let freqs: Vec<f32> = (0..half).map(|i| 1.0 / theta.powf((2 * i) as f32 / head_dim as f32)).collect();
    let freqs_h: Vec<f32> = freqs.iter().step_by(2).copied().collect();
    let freqs_w: Vec<f32> = freqs.iter().skip(1).step_by(2).copied().collect();
    let mut out = Vec::with_capacity(grid_h * grid_w * half);
    for py in 0..grid_h {
        for px in 0..grid_w {
            for &fh in &freqs_h {
                let a = py as f32 * fh;
                out.push((a.cos(), a.sin()));
            }
            for &fw in &freqs_w {
                let a = px as f32 * fw;
                out.push((a.cos(), a.sin()));
            }
        }
    }
    out
}

impl NemoChonkVisionEncoder for CpuNemoChonkVision<'_> {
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
        let half = hd / 2;
        let scale = (hd as f32).powf(-0.5);

        // 1. patch_conv + ln_pre
        let mut x = vec![0.0f32; n_tok * dv];
        let mut tmp = vec![0.0f32; dv];
        for t in 0..n_tok {
            cpu::matvec_bf16(self.patch_conv, dv, patch_flat, &patches[t * patch_flat..(t + 1) * patch_flat], &mut tmp);
            cpu::rmsnorm(&tmp, &self.ln_pre, VISION_NORM_EPS, &mut x[t * dv..(t + 1) * dv]);
        }

        // Precompute 2D RoPE cos/sin table.
        let rope = precompute_rope_2d(grid_h, grid_w, hd, v.rope_theta);

        let mut normed = vec![0.0f32; n_tok * dv];
        let mut q = vec![0.0f32; n_tok * dv];
        let mut k = vec![0.0f32; n_tok * dv];
        let mut vv = vec![0.0f32; n_tok * dv];
        let mut ctx = vec![0.0f32; dv];
        let mut scores = vec![0.0f32; n_tok];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];

        for layer in &self.layers {
            for t in 0..n_tok {
                cpu::rmsnorm(
                    &x[t * dv..(t + 1) * dv],
                    &layer.attn_norm,
                    VISION_NORM_EPS,
                    &mut normed[t * dv..(t + 1) * dv],
                );
                let inp = &normed[t * dv..(t + 1) * dv];
                cpu::matvec_bf16(layer.wq, dv, dv, inp, &mut q[t * dv..(t + 1) * dv]);
                cpu::matvec_bf16(layer.wk, dv, dv, inp, &mut k[t * dv..(t + 1) * dv]);
                cpu::matvec_bf16(layer.wv, dv, dv, inp, &mut vv[t * dv..(t + 1) * dv]);

                // Apply 2D complex RoPE to Q and K in place.
                let cs = &rope[t * half..(t + 1) * half];
                for h_i in 0..n_heads {
                    let base = t * dv + h_i * hd;
                    for (pair, &(c, sn)) in cs.iter().enumerate() {
                        let q_re = q[base + 2 * pair];
                        let q_im = q[base + 2 * pair + 1];
                        q[base + 2 * pair] = q_re * c - q_im * sn;
                        q[base + 2 * pair + 1] = q_re * sn + q_im * c;

                        let k_re = k[base + 2 * pair];
                        let k_im = k[base + 2 * pair + 1];
                        k[base + 2 * pair] = k_re * c - k_im * sn;
                        k[base + 2 * pair + 1] = k_re * sn + k_im * c;
                    }
                }
            }

            // Full bidirectional multi-head self-attention + wo + residual.
            for tq in 0..n_tok {
                ctx.fill(0.0);
                for h_i in 0..n_heads {
                    let qh = &q[tq * dv + h_i * hd..tq * dv + (h_i + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for (tk, sc_dst) in scores.iter_mut().enumerate() {
                        let kh = &k[tk * dv + h_i * hd..tk * dv + (h_i + 1) * hd];
                        let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                        *sc_dst = dot;
                        if dot > max_s {
                            max_s = dot;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    let inv = 1.0 / sum_e;
                    let oh = &mut ctx[h_i * hd..(h_i + 1) * hd];
                    for (tk, &ev) in scores.iter().enumerate() {
                        let prob = ev * inv;
                        let vh = &vv[tk * dv + h_i * hd..tk * dv + (h_i + 1) * hd];
                        for (dst, &val) in oh.iter_mut().zip(vh) {
                            *dst += prob * val;
                        }
                    }
                }
                cpu::matvec_bf16(layer.wo, dv, dv, &ctx, &mut tmp);
                for (dst, &v_add) in x[tq * dv..(tq + 1) * dv].iter_mut().zip(&tmp) {
                    *dst += v_add;
                }
            }

            // SwiGLU FFN + residual.
            for t in 0..n_tok {
                cpu::rmsnorm(
                    &x[t * dv..(t + 1) * dv],
                    &layer.ffn_norm,
                    VISION_NORM_EPS,
                    &mut normed[t * dv..(t + 1) * dv],
                );
                let inp = &normed[t * dv..(t + 1) * dv];
                cpu::matvec_bf16(layer.w1, inter, dv, inp, &mut gate);
                cpu::matvec_bf16(layer.w3, inter, dv, inp, &mut up);
                for (g, &u) in gate.iter_mut().zip(&up) {
                    *g = silu(*g) * u;
                }
                cpu::matvec_bf16(layer.w2, dv, inter, &gate, &mut tmp);
                for (dst, &v_add) in x[t * dv..(t + 1) * dv].iter_mut().zip(&tmp) {
                    *dst += v_add;
                }
            }
        }

        // pre_mm_projector_norm (uses text model's norm_eps).
        for t in 0..n_tok {
            cpu::rmsnorm(
                &x[t * dv..(t + 1) * dv],
                &self.pre_mm_norm,
                self.text_norm_eps,
                &mut normed[t * dv..(t + 1) * dv],
            );
        }

        // PatchMerger: F.unfold([1, D, H, W], s, s) -> channel outer, (dy, dx) inner.
        let mh = grid_h / s;
        let mw = grid_w / s;
        let merged_n = mh * mw;
        let merged_in_dim = v.merged_dim();
        let mut patch_block = vec![0.0f32; merged_in_dim];
        let mut merged_vec = vec![0.0f32; dv];
        let mut adapter_mid = vec![0.0f32; self.text_dim];
        let mut out = vec![0.0f32; merged_n * self.text_dim];

        for by in 0..mh {
            for bx in 0..mw {
                let mut idx = 0usize;
                for c in 0..dv {
                    for dy in 0..s {
                        for dx in 0..s {
                            let tok_i = (by * s + dy) * grid_w + (bx * s + dx);
                            patch_block[idx] = normed[tok_i * dv + c];
                            idx += 1;
                        }
                    }
                }
                cpu::matvec_bf16(self.merging_layer, dv, merged_in_dim, &patch_block, &mut merged_vec);
                cpu::matvec_bf16(self.adapter_w_in, self.text_dim, dv, &merged_vec, &mut adapter_mid);
                for val in &mut adapter_mid {
                    *val = gelu_tanh(*val);
                }
                let out_i = by * mw + bx;
                cpu::matvec_bf16(
                    self.adapter_w_out,
                    self.text_dim,
                    self.text_dim,
                    &adapter_mid,
                    &mut out[out_i * self.text_dim..(out_i + 1) * self.text_dim],
                );
            }
        }
        Ok(out)
    }
}

//! DeepSeek-V4.1-Flash vision encoder (32-layer ViT with 2D RoPE + 3x3 unfold Aligner)
//! and pure-Rust image preprocessor matching `inference/vision.py` and `inference/image_processor.py`.

use crate::deepseek_v41::config::{validate_vision_weights, DeepseekV41Config, DeepseekV41VisionConfig};
use crate::error::ModelError;
use crate::qwen4::image::{MAX_DECODE_ALLOC_BYTES, MAX_DECODE_DIM, MAX_ENCODED_IMAGE_BYTES};
use crate::weights::Weights;
use dluth_core::{bf16_to_f32, f32_to_bf16, DType};
use dluth_kernels::{cpu, vision::gelu_exact};
use image::{imageops::FilterType, ImageReader, Limits, Rgb, RgbImage};
use std::io::Cursor;
use std::path::Path;

const VISION_NORM_EPS: f32 = 1e-6;

impl DeepseekV41VisionConfig {
    /// Returns a copy whose effective image grid area is capped by `cap` pixels
    /// (refused if `cap` is smaller than one downsampled visual cell `(patch_size * downsample_ratio)^2`).
    pub fn with_max_pixels(mut self, cap: usize) -> Result<Self, ModelError> {
        let cell = self.patch_size.saturating_mul(self.downsample_ratio);
        let min_unit = cell.saturating_mul(cell);
        if cap < min_unit {
            return Err(ModelError::Unsupported(format!(
                "max_image_pixels {cap} is smaller than one visual cell ({min_unit} pixels)"
            )));
        }
        let max_cells = cap / min_unit;
        // A grid with `h * w <= max_cells` takes `h * (w + 1) + 2` tokens (at most
        // `max_cells + isqrt(max_cells) + 2` for square grids, or at least 4 for 1x1).
        let max_tokens = max_cells.saturating_add(max_cells.isqrt()).saturating_add(2).max(4);
        self.max_image_tokens = self.max_image_tokens.min(max_tokens);
        self.min_pixels = self.min_pixels.min(cap);
        Ok(self)
    }
}

/// Vision encoder abstraction implemented by both the CPU reference [`DeepseekV41Vision`]
/// and the GPU `DeepseekV41VisionCuda`.
pub trait DeepseekV41VisionEncoder {
    fn config(&self) -> DeepseekV41VisionConfig;

    /// Encodes `[n_vit_h * n_vit_w, 3 * patch_size * patch_size]` patches into the full LLM
    /// token span including learned delimiters:
    /// `[image_start] + ([row_tokens, image_newline] * n_llm_h) + [image_end]`.
    fn encode_image_span(&self, patches: &[f32], n_vit_h: usize, n_vit_w: usize) -> Result<Vec<f32>, ModelError>;
}

/// Planned ViT patch grid and LLM token grid for one input image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImagePlan {
    pub n_vit_h: usize,
    pub n_vit_w: usize,
    pub n_llm_h: usize,
    pub n_llm_w: usize,
    pub best_height: usize,
    pub best_width: usize,
}

impl ImagePlan {
    /// Total LLM tokens occupied by this image span:
    /// `[IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]`.
    pub fn num_image_tokens(self) -> usize {
        num_image_tokens(self.n_llm_h, self.n_llm_w)
    }
}

/// Number of LLM tokens an `n_llm_h x n_llm_w` aligner grid occupies with delimiters.
pub fn num_image_tokens(n_llm_h: usize, n_llm_w: usize) -> usize {
    n_llm_h * (n_llm_w + 1) + 2
}

fn llm_grid(best_height: usize, best_width: usize, patch_size: usize, downsample_ratio: usize) -> (usize, usize) {
    ((best_height / patch_size).div_ceil(downsample_ratio), (best_width / patch_size).div_ceil(downsample_ratio))
}

fn solve_resize_ratio(
    height: usize,
    width: usize,
    patch_size: usize,
    downsample_ratio: usize,
    max_n_token: usize,
) -> (usize, usize) {
    let r = (height as f64) / (width as f64);
    let max_w_float = (((max_n_token - 2) as f64) / r + 0.25).sqrt() - 0.5;
    let max_h_float = max_w_float * r;
    let cell = patch_size * downsample_ratio;
    if max_w_float < 1.0 {
        return (((max_n_token - 2) / 2).max(1) * cell, cell);
    }
    if max_h_float < 1.0 {
        return (cell, max_n_token.saturating_sub(3).max(1) * cell);
    }
    let beta = ((max_w_float.floor() * (cell as f64)) / (width as f64))
        .min((max_h_float.floor() * (cell as f64)) / (height as f64));
    let p = patch_size as f64;
    let bh = ((((height as f64) * beta / p).floor() as usize).max(1)) * patch_size;
    let bw = ((((width as f64) * beta / p).floor() as usize).max(1)) * patch_size;
    (bh, bw)
}

/// Computes the target pixel size, ViT patch grid, and LLM token grid for an `(width, height)`
/// image, matching `plan_image_grid` in `inference/image_processor.py`.
pub fn plan_image_grid(width: usize, height: usize, cfg: &DeepseekV41VisionConfig) -> Result<ImagePlan, ModelError> {
    if width == 0 || height == 0 {
        return Err(ModelError::Format(format!("invalid image dimensions {width}x{height}")));
    }
    let p = cfg.patch_size;
    let r = cfg.downsample_ratio;
    let mut w = width;
    let mut h = height;
    if let Some(max_ratio) = cfg.max_wh_ratio {
        if w > h.saturating_mul(max_ratio) {
            w = h.saturating_mul(max_ratio);
        }
    }
    if w.saturating_mul(h) < cfg.min_pixels {
        let scale = ((cfg.min_pixels as f64) / ((w as f64) * (h as f64))).sqrt();
        w = ((w as f64) * scale) as usize;
        h = ((h as f64) * scale) as usize;
        w = w.max(1);
        h = h.max(1);
    }
    let mut best_width = w.div_ceil(p) * p;
    let mut best_height = h.div_ceil(p) * p;
    let (mut n_llm_h, mut n_llm_w) = llm_grid(best_height, best_width, p, r);
    if num_image_tokens(n_llm_h, n_llm_w) > cfg.max_image_tokens {
        let (sh, sw) = solve_resize_ratio(h, w, p, r, cfg.max_image_tokens);
        best_height = sh;
        best_width = sw;
        (n_llm_h, n_llm_w) = llm_grid(best_height, best_width, p, r);
    }
    Ok(ImagePlan { n_vit_h: best_height / p, n_vit_w: best_width / p, n_llm_h, n_llm_w, best_height, best_width })
}

/// Preprocessed image ready for the DeepSeek-V4.1 ViT encoder.
#[derive(Clone, Debug)]
pub struct PreparedImage {
    /// `[n_vit_h * n_vit_w, 3 * patch_size * patch_size]` normalized to `[-1, 1]` and BF16-rounded.
    pub patches: Vec<f32>,
    pub plan: ImagePlan,
}

/// Decodes encoded PNG/JPEG/WebP/GIF/BMP bytes into normalized ViT patches, enforcing
/// encoded size and pixel-dimension limits to prevent decompression bombs.
pub fn preprocess_image_bytes(bytes: &[u8], cfg: &DeepseekV41VisionConfig) -> Result<PreparedImage, ModelError> {
    if bytes.is_empty() {
        return Err(ModelError::Format("image payload is empty".into()));
    }
    if bytes.len() > MAX_ENCODED_IMAGE_BYTES {
        return Err(ModelError::Format(format!(
            "image payload is {} bytes, above the {} byte limit",
            bytes.len(),
            MAX_ENCODED_IMAGE_BYTES
        )));
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ModelError::Format(format!("image format detection: {e}")))?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIM);
    limits.max_image_height = Some(MAX_DECODE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    let dyn_img = reader.decode().map_err(|e| ModelError::Format(format!("image decode: {e}")))?;
    let rgb = dyn_img.to_rgb8();
    preprocess_rgb_image(&rgb, cfg)
}

/// Reads an image file from disk and preprocesses it into normalized ViT patches.
pub fn preprocess_image_file(path: &Path, cfg: &DeepseekV41VisionConfig) -> Result<PreparedImage, ModelError> {
    let meta = std::fs::metadata(path).map_err(|e| ModelError::Io { path: path.to_path_buf(), source: e })?;
    if meta.len() as usize > MAX_ENCODED_IMAGE_BYTES {
        return Err(ModelError::Format(format!(
            "{}: image is {} bytes, above the {} byte limit",
            path.display(),
            meta.len(),
            MAX_ENCODED_IMAGE_BYTES
        )));
    }
    let bytes = std::fs::read(path).map_err(|e| ModelError::Io { path: path.to_path_buf(), source: e })?;
    preprocess_image_bytes(&bytes, cfg)
}

/// Resizes/pads an RGB8 image and slices it into `[n_vit_h * n_vit_w, 3 * p * p]` patches,
/// matching `load_image` in `inference/image_processor.py`.
pub fn preprocess_rgb_image(img: &RgbImage, cfg: &DeepseekV41VisionConfig) -> Result<PreparedImage, ModelError> {
    let w = img.width() as usize;
    let h = img.height() as usize;
    let plan = plan_image_grid(w, h, cfg)?;
    let bw = plan.best_width as u32;
    let bh = plan.best_height as u32;

    let canvas: RgbImage = if cfg.max_wh_ratio.is_some_and(|mr| w >= mr * h) {
        image::imageops::resize(img, bw, bh, FilterType::CatmullRom)
    } else {
        // Aspect-preserving `PIL.ImageOps.pad(..., color=(127, 127, 127))`.
        let scale = ((bw as f64) / (w as f64)).min((bh as f64) / (h as f64));
        let new_w = (((w as f64) * scale).round() as u32).clamp(1, bw);
        let new_h = (((h as f64) * scale).round() as u32).clamp(1, bh);
        let resized = image::imageops::resize(img, new_w, new_h, FilterType::CatmullRom);
        let mut out = RgbImage::from_pixel(bw, bh, Rgb([127, 127, 127]));
        let ox = (bw - new_w) / 2;
        let oy = (bh - new_h) / 2;
        for y in 0..new_h {
            for x in 0..new_w {
                out.put_pixel(ox + x, oy + y, *resized.get_pixel(x, y));
            }
        }
        out
    };

    let p = cfg.patch_size;
    let patch_dim = 3 * p * p;
    let mut patches = vec![0.0f32; plan.n_vit_h * plan.n_vit_w * patch_dim];
    for ph in 0..plan.n_vit_h {
        for pw in 0..plan.n_vit_w {
            let dst = &mut patches[(ph * plan.n_vit_w + pw) * patch_dim..][..patch_dim];
            for c in 0..3 {
                for py in 0..p {
                    let sy = (ph * p + py) as u32;
                    for px in 0..p {
                        let sx = (pw * p + px) as u32;
                        let pix = canvas.get_pixel(sx, sy).0[c] as f32;
                        let norm = (pix / 255.0 - 0.5) / 0.5;
                        dst[c * (p * p) + py * p + px] = bf16_to_f32(f32_to_bf16(norm));
                    }
                }
            }
        }
    }

    Ok(PreparedImage { patches, plan })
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

/// Computes 2D vision RoPE `(cos, sin)` tables of shape `[n_h * n_w, head_dim / 2]`,
/// matching `get_vision_cos_sin` in `inference/vision.py:9-15`.
pub fn vision_cos_sin(n_h: usize, n_w: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let rope_dim = head_dim / 2;
    let half = rope_dim / 2;
    let mut inv_freq = Vec::with_capacity(half);
    for k in 0..half {
        inv_freq.push(1.0 / theta.powf((2 * k) as f32 / (rope_dim as f32)));
    }
    let n = n_h * n_w;
    let mut cos = Vec::with_capacity(n * rope_dim);
    let mut sin = Vec::with_capacity(n * rope_dim);
    for row in 0..n_h {
        let rf = row as f32;
        for col in 0..n_w {
            let cf = col as f32;
            for &f in &inv_freq {
                let a = rf * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
            for &f in &inv_freq {
                let a = cf * f;
                cos.push(a.cos());
                sin.push(a.sin());
            }
        }
    }
    (cos, sin)
}

fn apply_vision_rotary(x: &mut [f32], n_tokens: usize, n_heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for t in 0..n_tokens {
        let c = &cos[t * half..(t + 1) * half];
        let s = &sin[t * half..(t + 1) * half];
        for h in 0..n_heads {
            let base = (t * n_heads + h) * head_dim;
            for i in 0..half {
                let x1 = x[base + i];
                let x2 = x[base + half + i];
                x[base + i] = x1 * c[i] - x2 * s[i];
                x[base + half + i] = x2 * c[i] + x1 * s[i];
            }
        }
    }
}

struct VisionBlockWeights<'a> {
    norm1: Vec<f32>,
    norm2: Vec<f32>,
    wqkv_w: &'a [u8],
    wqkv_b: Vec<f32>,
    wo_w: &'a [u8],
    wo_b: Vec<f32>,
    mlp_w1: &'a [u8],
    mlp_w2: &'a [u8],
}

/// CPU reference implementation of the DeepSeek-V4.1 ViT vision encoder + 3x3 Aligner.
pub struct DeepseekV41Vision<'a> {
    vcfg: DeepseekV41VisionConfig,
    llm_dim: usize,
    patch_w: &'a [u8],
    patch_b: Vec<f32>,
    blocks: Vec<VisionBlockWeights<'a>>,
    norm: Vec<f32>,
    aligner_w1: &'a [u8],
    aligner_b1: Vec<f32>,
    aligner_w2: &'a [u8],
    aligner_b2: Vec<f32>,
    image_start: Vec<f32>,
    image_end: Vec<f32>,
    image_newline: Vec<f32>,
}

impl<'a> DeepseekV41Vision<'a> {
    pub fn load(cfg: &DeepseekV41Config, weights: &'a Weights) -> Result<Self, ModelError> {
        let vcfg = cfg.vision.ok_or_else(|| ModelError::Format("config has no vision_config".into()))?;
        validate_vision_weights(weights, cfg)?;
        let mut blocks = Vec::with_capacity(vcfg.num_hidden_layers);
        for l in 0..vcfg.num_hidden_layers {
            let p = format!("vision.blocks.{l}");
            blocks.push(VisionBlockWeights {
                norm1: load_f32_vec(weights, &format!("{p}.norm1.weight"))?,
                norm2: load_f32_vec(weights, &format!("{p}.norm2.weight"))?,
                wqkv_w: weights.bytes(&format!("{p}.attn.wqkv.weight"))?,
                wqkv_b: load_f32_vec(weights, &format!("{p}.attn.wqkv.bias"))?,
                wo_w: weights.bytes(&format!("{p}.attn.wo.weight"))?,
                wo_b: load_f32_vec(weights, &format!("{p}.attn.wo.bias"))?,
                mlp_w1: weights.bytes(&format!("{p}.mlp.w1.weight"))?,
                mlp_w2: weights.bytes(&format!("{p}.mlp.w2.weight"))?,
            });
        }
        Ok(Self {
            vcfg,
            llm_dim: cfg.hidden_size,
            patch_w: weights.bytes("vision.patch_embed.proj.weight")?,
            patch_b: load_f32_vec(weights, "vision.patch_embed.proj.bias")?,
            blocks,
            norm: load_f32_vec(weights, "vision.norm.weight")?,
            aligner_w1: weights.bytes("aligner.w1.weight")?,
            aligner_b1: load_f32_vec(weights, "aligner.w1.bias")?,
            aligner_w2: weights.bytes("aligner.w2.weight")?,
            aligner_b2: load_f32_vec(weights, "aligner.w2.bias")?,
            image_start: load_f32_vec(weights, "image_start")?,
            image_end: load_f32_vec(weights, "image_end")?,
            image_newline: load_f32_vec(weights, "image_newline")?,
        })
    }

    pub fn config(&self) -> DeepseekV41VisionConfig {
        self.vcfg
    }

    /// Runs the ViT backbone + final RMSNorm + 3x3 padded unfold Aligner on `[n_vit_h * n_vit_w, 3*p*p]`
    /// patches, returning `[n_llm_h * n_llm_w, llm_dim]` embeddings in row-major order.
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
        let scale = (hd as f32).powf(-0.5);

        // 1. Patch embedding linear projection + bias.
        let mut x = vec![0.0f32; n * vd];
        for t in 0..n {
            let pin = &patches[t * patch_dim..(t + 1) * patch_dim];
            let dst = &mut x[t * vd..(t + 1) * vd];
            cpu::matvec_bf16(self.patch_w, vd, patch_dim, pin, dst);
            for (v, &b) in dst.iter_mut().zip(&self.patch_b) {
                *v += b;
            }
        }

        let (cos, sin) = vision_cos_sin(n_vit_h, n_vit_w, hd, self.vcfg.rope_theta);

        let mut normed = vec![0.0f32; n * vd];
        let mut qkv_row = vec![0.0f32; 3 * vd];
        let mut q = vec![0.0f32; n * vd];
        let mut k = vec![0.0f32; n * vd];
        let mut v = vec![0.0f32; n * vd];
        let mut attn_o = vec![0.0f32; n * vd];
        let mut proj_row = vec![0.0f32; vd];
        let mut scores = vec![0.0f32; n];
        let mut gate_up = vec![0.0f32; 2 * inter];
        let mut act = vec![0.0f32; inter];

        for blk in &self.blocks {
            // Attention sub-block.
            for t in 0..n {
                cpu::rmsnorm(&x[t * vd..(t + 1) * vd], &blk.norm1, VISION_NORM_EPS, &mut normed[t * vd..(t + 1) * vd]);
                cpu::matvec_bf16(blk.wqkv_w, 3 * vd, vd, &normed[t * vd..(t + 1) * vd], &mut qkv_row);
                for (val, &b) in qkv_row.iter_mut().zip(&blk.wqkv_b) {
                    *val += b;
                }
                q[t * vd..(t + 1) * vd].copy_from_slice(&qkv_row[..vd]);
                k[t * vd..(t + 1) * vd].copy_from_slice(&qkv_row[vd..2 * vd]);
                v[t * vd..(t + 1) * vd].copy_from_slice(&qkv_row[2 * vd..3 * vd]);
            }
            apply_vision_rotary(&mut q, n, nh, hd, &cos, &sin);
            apply_vision_rotary(&mut k, n, nh, hd, &cos, &sin);

            // Full bidirectional scaled dot-product attention.
            for h_idx in 0..nh {
                for qi in 0..n {
                    let q_slice = &q[(qi * nh + h_idx) * hd..][..hd];
                    for (ki, sc) in scores.iter_mut().enumerate() {
                        let k_slice = &k[(ki * nh + h_idx) * hd..][..hd];
                        let dot: f32 = q_slice.iter().zip(k_slice).map(|(&a, &b)| a * b).sum();
                        *sc = dot * scale;
                    }
                    cpu::softmax_inplace(&mut scores);
                    let o_slice = &mut attn_o[(qi * nh + h_idx) * hd..][..hd];
                    o_slice.fill(0.0);
                    for (ki, &w_attn) in scores.iter().enumerate() {
                        let v_slice = &v[(ki * nh + h_idx) * hd..][..hd];
                        for (o_v, &vv) in o_slice.iter_mut().zip(v_slice) {
                            *o_v += w_attn * vv;
                        }
                    }
                }
            }
            for t in 0..n {
                cpu::matvec_bf16(blk.wo_w, vd, vd, &attn_o[t * vd..(t + 1) * vd], &mut proj_row);
                let dst = &mut x[t * vd..(t + 1) * vd];
                for ((dv, &pv), &bv) in dst.iter_mut().zip(&proj_row).zip(&blk.wo_b) {
                    *dv += pv + bv;
                }
            }

            // SwiGLU MLP sub-block (`w1` splits `[gate, up]`, no bias).
            for t in 0..n {
                cpu::rmsnorm(&x[t * vd..(t + 1) * vd], &blk.norm2, VISION_NORM_EPS, &mut normed[t * vd..(t + 1) * vd]);
                cpu::matvec_bf16(blk.mlp_w1, 2 * inter, vd, &normed[t * vd..(t + 1) * vd], &mut gate_up);
                for i in 0..inter {
                    let g = gate_up[i];
                    let u = gate_up[inter + i];
                    act[i] = (g / (1.0 + (-g).exp())) * u;
                }
                cpu::matvec_bf16(blk.mlp_w2, vd, inter, &act, &mut proj_row);
                let dst = &mut x[t * vd..(t + 1) * vd];
                for (dv, &pv) in dst.iter_mut().zip(&proj_row) {
                    *dv += pv;
                }
            }
        }

        // Final vision RMSNorm.
        for t in 0..n {
            cpu::rmsnorm(&x[t * vd..(t + 1) * vd], &self.norm, VISION_NORM_EPS, &mut normed[t * vd..(t + 1) * vd]);
        }

        // Aligner: zero-pad right/bottom to multiple of `downsample_ratio`, unfold in `(c, dr, dc)`
        // order (matching `F.unfold(x.permute(2, 0, 1).unsqueeze(0), r, stride=r)`), then w1 -> GELU -> w2.
        let r = self.vcfg.downsample_ratio;
        let n_llm_h = n_vit_h.div_ceil(r);
        let n_llm_w = n_vit_w.div_ceil(r);
        let align_in_dim = vd * r * r;
        let mut unfolded = vec![0.0f32; align_in_dim];
        let mut mid = vec![0.0f32; self.llm_dim];
        let mut out = vec![0.0f32; n_llm_h * n_llm_w * self.llm_dim];

        for bh in 0..n_llm_h {
            for bw in 0..n_llm_w {
                unfolded.fill(0.0);
                for dr in 0..r {
                    let ih = bh * r + dr;
                    if ih >= n_vit_h {
                        continue;
                    }
                    for dc in 0..r {
                        let iw = bw * r + dc;
                        if iw >= n_vit_w {
                            continue;
                        }
                        let src = &normed[(ih * n_vit_w + iw) * vd..][..vd];
                        for (c, &val) in src.iter().enumerate() {
                            unfolded[c * (r * r) + dr * r + dc] = val;
                        }
                    }
                }
                cpu::matvec_bf16(self.aligner_w1, self.llm_dim, align_in_dim, &unfolded, &mut mid);
                for (m, &b) in mid.iter_mut().zip(&self.aligner_b1) {
                    *m = gelu_exact(*m + b);
                }
                let dst = &mut out[(bh * n_llm_w + bw) * self.llm_dim..][..self.llm_dim];
                cpu::matvec_bf16(self.aligner_w2, self.llm_dim, self.llm_dim, &mid, dst);
                for (o, &b) in dst.iter_mut().zip(&self.aligner_b2) {
                    *o += b;
                }
            }
        }

        Ok(out)
    }

    /// Encodes `patches` into the full LLM token span including learned delimiters:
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

impl DeepseekV41VisionEncoder for DeepseekV41Vision<'_> {
    fn config(&self) -> DeepseekV41VisionConfig {
        DeepseekV41Vision::config(self)
    }

    fn encode_image_span(&self, patches: &[f32], n_vit_h: usize, n_vit_w: usize) -> Result<Vec<f32>, ModelError> {
        DeepseekV41Vision::encode_image_span(self, patches, n_vit_h, n_vit_w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn real_1214_vcfg() -> DeepseekV41VisionConfig {
        DeepseekV41VisionConfig {
            num_hidden_layers: 32,
            hidden_size: 1024,
            num_attention_heads: 16,
            intermediate_size: 2816,
            patch_size: 14,
            rope_theta: 10000.0,
            downsample_ratio: 3,
            max_image_tokens: 1024,
            min_pixels: 295936,
            max_wh_ratio: None,
        }
    }

    #[test]
    fn plan_image_grid_matches_published_constraints_across_aspect_ratios() {
        let cfg = real_1214_vcfg();
        // Small image upscales to >= min_pixels.
        let small = plan_image_grid(100, 100, &cfg).unwrap();
        assert!(small.best_width * small.best_height >= cfg.min_pixels);
        assert!(small.num_image_tokens() <= cfg.max_image_tokens);

        // Large 4K image shrinks into <= max_image_tokens = 1024 while staying divisible by patch_size=14.
        let large = plan_image_grid(3840, 2160, &cfg).unwrap();
        assert!(large.num_image_tokens() <= cfg.max_image_tokens);
        assert_eq!(large.best_width % 14, 0);
        assert_eq!(large.best_height % 14, 0);

        // Extreme panoramic & skyscraper ratios collapse cleanly without panicking.
        let wide = plan_image_grid(8000, 100, &cfg).unwrap();
        assert!(wide.num_image_tokens() <= cfg.max_image_tokens);
        let tall = plan_image_grid(100, 8000, &cfg).unwrap();
        assert!(tall.num_image_tokens() <= cfg.max_image_tokens);
    }

    #[test]
    fn preprocess_rgb_image_produces_expected_patch_shape_and_range() {
        let cfg = DeepseekV41VisionConfig {
            num_hidden_layers: 1,
            hidden_size: 32,
            num_attention_heads: 4,
            intermediate_size: 64,
            patch_size: 4,
            rope_theta: 10000.0,
            downsample_ratio: 2,
            max_image_tokens: 64,
            min_pixels: 16,
            max_wh_ratio: None,
        };
        let img = RgbImage::from_fn(12, 8, |x, y| Rgb([(x * 20) as u8, (y * 30) as u8, 128]));
        let prep = preprocess_rgb_image(&img, &cfg).unwrap();
        assert_eq!(prep.plan.n_vit_h, 2);
        assert_eq!(prep.plan.n_vit_w, 3);
        assert_eq!(prep.plan.n_llm_h, 1);
        assert_eq!(prep.plan.n_llm_w, 2);
        assert_eq!(prep.patches.len(), 2 * 3 * 3 * 4 * 4);
        assert!(prep.patches.iter().all(|&v| (-1.01..=1.01).contains(&v)));
    }

    #[test]
    fn with_max_pixels_caps_tokens_and_refuses_below_one_cell() {
        let cfg = real_1214_vcfg();
        // Default 4,194,304 keeps the checkpoint's 1,024-token cap unchanged.
        let default_capped = cfg.with_max_pixels(4_194_304).unwrap();
        assert_eq!(default_capped.max_image_tokens, 1024);

        // Smaller cap shrinks max_image_tokens and bounds resized image area.
        let small = cfg.with_max_pixels(262_144).unwrap();
        assert!(small.max_image_tokens < 200, "expected capped tokens < 200, got {}", small.max_image_tokens);
        let plan = plan_image_grid(3840, 2160, &small).unwrap();
        assert!(plan.num_image_tokens() <= small.max_image_tokens);
        assert!(
            plan.best_width * plan.best_height <= 262_144,
            "resized area {}x{} exceeded 262144",
            plan.best_width,
            plan.best_height
        );

        // Below one 42x42 visual cell (1764 pixels) must be refused.
        assert!(cfg.with_max_pixels(1763).is_err());
        assert!(cfg.with_max_pixels(1764).is_ok());
    }

    #[test]
    fn preprocess_image_bytes_rejects_empty_and_oversized_payloads() {
        let cfg = real_1214_vcfg();
        assert!(preprocess_image_bytes(&[], &cfg).is_err());
        let huge = vec![0u8; MAX_ENCODED_IMAGE_BYTES + 1];
        assert!(preprocess_image_bytes(&huge, &cfg).is_err());
    }
}

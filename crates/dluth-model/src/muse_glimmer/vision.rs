//! Muse-Glimmer-1.5 ViT-G/14 perception encoder, pure-Rust image/video preprocessing,
//! geometry precomputation, and CPU reference implementation.
//!
//! Matches `MuseGlimmerVisionModel` + `MuseGlimmerVisionAdapter` + `vision_projection` +
//! `perception_emb_norm` in `modeling_muse_glimmer.py`:
//! 1. `patch_embedding` (BF16 Linear, no bias) + 4-tap bilinear interpolated
//!    `position_embedding_table` (`align_corners=False`, `padding="zeros"`, `grid_thw[:, [0, 2, 1]]`);
//! 2. `ln_pre` (standard LayerNorm, `eps = 1e-5`);
//! 3. Window permutation (`spatial_merge_size = 1`, window side `pos_emb_height = 32` patches);
//! 4. 50 pre-LN encoder layers alternating `window_attention` (37) and `full_attention` (13) with
//!    axial 2D RoPE on `position_ids = [w + 1, h + 1]` and exact-`erf` GELU MLP;
//!    in `ModelOptNvfp4` checkpoints, `attn.{q_proj,k_proj,v_proj,proj}` and `mlp.fc2` are
//!    MXFP8 (`group_size = 32`) while `mlp.fc1` is W4A16 NVFP4 (`group_size = 16`);
//! 5. Unpermute -> `ln_post` -> `pixel_shuffle` (`2x2` spatial blocks folded channel-major `(D, 4)`);
//! 6. `vision_adapter` (`gelu(fc2(gelu(fc1(x))))`, BF16, no bias) -> `vision_projection` (BF16,
//!    no bias) -> weightless RMSNorm `perception_emb_norm` (`eps = text_config.rms_norm_eps`).

use crate::error::ModelError;
use crate::inkling::prompt::VideoSource;
use crate::muse_glimmer::config::{
    validate_vision_weights, MuseGlimmerConfig, MuseGlimmerVisionConfig, MuseGlimmerVisionLayerKind,
    MuseGlimmerWeightFormat,
};
use crate::qwen4::image::{decode_rgb_image, MAX_DECODE_DIM};
use crate::qwen4::video::{DEFAULT_FALLBACK_SOURCE_FPS, DEFAULT_MAX_VIDEO_FRAMES, MAX_ENCODED_VIDEO_BYTES};
use crate::weights::Weights;
use dluth_core::bf16_to_f32;
use dluth_kernels::{
    blockfloat, cpu,
    vision::{axial_2d_rope_inplace, gelu_exact, layernorm_into, vision_cu_seqlens, GridThw},
};
use serde::Deserialize;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum raw RGB24 bytes accepted from an `ffmpeg` subprocess (512 MiB).
const MAX_FFMPEG_RAW_BYTES: usize = 512 * 1024 * 1024;
/// Default maximum merged image tokens per image (`processor_config.json`: `4096`).
pub const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;
/// Default maximum merged vision tokens per video frame (`processor_config.json`: `256`).
pub const DEFAULT_MAX_VIDEO_FRAME_TOKENS: usize = 256;
/// Default video sampling rate in frames per second (`processor_config.json`: `2.0`).
pub const DEFAULT_VIDEO_FPS: f64 = 2.0;

/// Image preprocessing configuration loaded from `<dir>/processor_config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuseGlimmerImagePreprocessorConfig {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub max_image_tokens: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
}

impl MuseGlimmerImagePreprocessorConfig {
    pub fn default_for(vis: &MuseGlimmerVisionConfig) -> Self {
        Self {
            patch_size: vis.patch_size,
            temporal_patch_size: vis.patch_temporal,
            merge_size: vis.merge_size,
            max_image_tokens: DEFAULT_MAX_IMAGE_TOKENS,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
        }
    }

    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Caps `max_image_tokens` so resized images stay within `cap` total pixels.
    pub fn with_max_pixels(mut self, cap: usize) -> Result<Self, ModelError> {
        let unit = self.factor() * self.factor();
        if cap < unit {
            return Err(ModelError::Unsupported(format!(
                "max_image_pixels {cap} is smaller than one merged patch ({unit} pixels)"
            )));
        }
        self.max_image_tokens = self.max_image_tokens.min(cap / unit).max(1);
        Ok(self)
    }
}

/// Video preprocessing configuration loaded from `<dir>/processor_config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MuseGlimmerVideoPreprocessorConfig {
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub max_video_frame_tokens: usize,
    pub max_frames: usize,
    pub fps: f64,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
}

impl MuseGlimmerVideoPreprocessorConfig {
    pub fn default_for(vis: &MuseGlimmerVisionConfig) -> Self {
        Self {
            patch_size: vis.patch_size,
            temporal_patch_size: vis.patch_temporal,
            merge_size: vis.merge_size,
            max_video_frame_tokens: DEFAULT_MAX_VIDEO_FRAME_TOKENS,
            max_frames: DEFAULT_MAX_VIDEO_FRAMES.max(vis.patch_temporal),
            fps: DEFAULT_VIDEO_FPS,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
        }
    }

    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    pub fn with_max_frames(mut self, cap: usize) -> Result<Self, ModelError> {
        if cap < self.temporal_patch_size {
            return Err(ModelError::Unsupported(format!(
                "max_video_frames {cap} is smaller than temporal_patch_size {}",
                self.temporal_patch_size
            )));
        }
        self.max_frames = cap;
        Ok(self)
    }

    pub fn with_max_pixels(mut self, cap: usize) -> Result<Self, ModelError> {
        let unit = self.factor() * self.factor();
        if cap < unit {
            return Err(ModelError::Unsupported(format!(
                "max_image_pixels {cap} is smaller than one merged patch ({unit} pixels)"
            )));
        }
        self.max_video_frame_tokens = self.max_video_frame_tokens.min(cap / unit).max(1);
        Ok(self)
    }
}

#[derive(Deserialize)]
struct RawImageProc {
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    temporal_patch_size: Option<usize>,
    #[serde(default)]
    merge_size: Option<usize>,
    #[serde(default)]
    max_image_tokens: Option<usize>,
    #[serde(default)]
    image_mean: Option<Vec<f32>>,
    #[serde(default)]
    image_std: Option<Vec<f32>>,
    #[serde(default)]
    rescale_factor: Option<f32>,
    #[serde(default)]
    do_resize: Option<bool>,
    #[serde(default)]
    do_rescale: Option<bool>,
    #[serde(default)]
    do_normalize: Option<bool>,
    #[serde(default)]
    do_convert_rgb: Option<bool>,
}

#[derive(Deserialize)]
struct RawVideoProc {
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    temporal_patch_size: Option<usize>,
    #[serde(default)]
    merge_size: Option<usize>,
    #[serde(default)]
    max_video_frame_tokens: Option<usize>,
    #[serde(default)]
    num_frames: Option<usize>,
    #[serde(default)]
    fps: Option<f64>,
    #[serde(default)]
    image_mean: Option<Vec<f32>>,
    #[serde(default)]
    image_std: Option<Vec<f32>>,
    #[serde(default)]
    rescale_factor: Option<f32>,
}

#[derive(Deserialize)]
struct RawProcessorConfig {
    #[serde(default)]
    image_processor: Option<RawImageProc>,
    #[serde(default)]
    video_processor: Option<RawVideoProc>,
}

fn parse_rgb3(name: &str, vals: Option<Vec<f32>>, def: [f32; 3], positive: bool) -> Result<[f32; 3], ModelError> {
    let Some(v) = vals else { return Ok(def) };
    if v.len() != 3 || v.iter().any(|&x| !x.is_finite() || (positive && x <= 0.0)) {
        return Err(ModelError::Format(format!("processor_config.json: invalid {name}")));
    }
    Ok([v[0], v[1], v[2]])
}

/// Loads image and video preprocessing configurations from `<dir>/processor_config.json`
/// (falling back to defaults derived from `vis` when the file is absent, such as in tiny fixtures).
pub fn load_processor_configs(
    dir: &Path,
    vis: &MuseGlimmerVisionConfig,
) -> Result<(MuseGlimmerImagePreprocessorConfig, MuseGlimmerVideoPreprocessorConfig), ModelError> {
    let mut img = MuseGlimmerImagePreprocessorConfig::default_for(vis);
    let mut vid = MuseGlimmerVideoPreprocessorConfig::default_for(vis);
    let path = dir.join("processor_config.json");
    if !path.exists() {
        return Ok((img, vid));
    }
    let bytes = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    let raw: RawProcessorConfig =
        serde_json::from_slice(&bytes).map_err(|e| ModelError::Format(format!("processor_config.json: {e}")))?;

    if let Some(ip) = raw.image_processor {
        for (name, flag) in [
            ("do_resize", ip.do_resize),
            ("do_rescale", ip.do_rescale),
            ("do_normalize", ip.do_normalize),
            ("do_convert_rgb", ip.do_convert_rgb),
        ] {
            if flag == Some(false) {
                return Err(ModelError::Unsupported(format!(
                    "processor_config.json: image_processor.{name} is false, only true is supported"
                )));
            }
        }
        if ip.patch_size.is_some_and(|p| p != vis.patch_size) {
            return Err(ModelError::Unsupported("processor_config.json: image_processor.patch_size mismatch".into()));
        }
        if ip.temporal_patch_size.is_some_and(|t| t != vis.patch_temporal) {
            return Err(ModelError::Unsupported(
                "processor_config.json: image_processor.temporal_patch_size mismatch".into(),
            ));
        }
        if ip.merge_size.is_some_and(|m| m != vis.merge_size) {
            return Err(ModelError::Unsupported("processor_config.json: image_processor.merge_size mismatch".into()));
        }
        if let Some(max_tok) = ip.max_image_tokens {
            if max_tok == 0 {
                return Err(ModelError::Format("processor_config.json: max_image_tokens must be positive".into()));
            }
            img.max_image_tokens = max_tok;
        }
        img.image_mean = parse_rgb3("image_mean", ip.image_mean, img.image_mean, false)?;
        img.image_std = parse_rgb3("image_std", ip.image_std, img.image_std, true)?;
        if let Some(rf) = ip.rescale_factor {
            if !rf.is_finite() || rf <= 0.0 {
                return Err(ModelError::Format("processor_config.json: invalid rescale_factor".into()));
            }
            img.rescale_factor = rf;
        }
    }

    if let Some(vp) = raw.video_processor {
        if vp.patch_size.is_some_and(|p| p != vis.patch_size) {
            return Err(ModelError::Unsupported("processor_config.json: video_processor.patch_size mismatch".into()));
        }
        if vp.temporal_patch_size.is_some_and(|t| t != vis.patch_temporal) {
            return Err(ModelError::Unsupported(
                "processor_config.json: video_processor.temporal_patch_size mismatch".into(),
            ));
        }
        if vp.merge_size.is_some_and(|m| m != vis.merge_size) {
            return Err(ModelError::Unsupported("processor_config.json: video_processor.merge_size mismatch".into()));
        }
        if let Some(max_tok) = vp.max_video_frame_tokens {
            if max_tok == 0 {
                return Err(ModelError::Format(
                    "processor_config.json: max_video_frame_tokens must be positive".into(),
                ));
            }
            vid.max_video_frame_tokens = max_tok;
        }
        if let Some(n) = vp.num_frames {
            vid.max_frames = n.min(DEFAULT_MAX_VIDEO_FRAMES).max(vis.patch_temporal);
        }
        if let Some(fps) = vp.fps {
            if !fps.is_finite() || fps <= 0.0 {
                return Err(ModelError::Format("processor_config.json: video_processor.fps must be positive".into()));
            }
            vid.fps = fps;
        }
        vid.image_mean = parse_rgb3("video_processor.image_mean", vp.image_mean, vid.image_mean, false)?;
        vid.image_std = parse_rgb3("video_processor.image_std", vp.image_std, vid.image_std, true)?;
        if let Some(rf) = vp.rescale_factor {
            if !rf.is_finite() || rf <= 0.0 {
                return Err(ModelError::Format("processor_config.json: invalid video rescale_factor".into()));
            }
            vid.rescale_factor = rf;
        }
    }

    Ok((img, vid))
}

/// Aspect-ratio-preserving resize target `(resized_height, resized_width)` divisible by `factor`
/// (`patch_size * merge_size`) with merged token count `<= max_tokens`.
/// Matches `MuseGlimmerImageProcessor` / `MuseGlimmerVideoProcessor` `smart_resize`.
pub fn smart_resize_muse_glimmer(
    height: usize,
    width: usize,
    factor: usize,
    max_tokens: usize,
) -> Result<(usize, usize), ModelError> {
    if height == 0 || width == 0 {
        return Err(ModelError::Format(format!("image dimensions must be positive, got {width}x{height}")));
    }
    if factor == 0 || max_tokens == 0 {
        return Err(ModelError::Format(format!(
            "invalid smart_resize parameters: factor={factor}, max_tokens={max_tokens}"
        )));
    }
    let mut ideal_h = height as f64 / factor as f64;
    let mut ideal_w = width as f64 / factor as f64;
    let ratio = if ideal_h > 0.0 { ideal_w / ideal_h } else { 1.0 };
    if ideal_h * ideal_w > max_tokens as f64 {
        ideal_h = (max_tokens as f64 / ratio).sqrt();
        ideal_w = ideal_h * ratio;
    }
    let hs = [ideal_h.floor() as usize, ideal_h.ceil() as usize];
    let ws = [ideal_w.floor() as usize, ideal_w.ceil() as usize];
    let target_aspect = height as f64 / width as f64;

    let mut best: Option<(usize, usize, f64)> = None;
    for &ph in &hs {
        for &pw in &ws {
            if ph >= 1 && pw >= 1 && ph.saturating_mul(pw) <= max_tokens {
                let err = (ph as f64 / pw as f64 - target_aspect).abs();
                if best.is_none_or(|(_, _, b_err)| err < b_err) {
                    best = Some((ph, pw, err));
                }
            }
        }
    }
    let (ph, pw) = match best {
        Some((ph, pw, _)) => (ph, pw),
        None => ((ideal_h.round() as usize).max(1), (ideal_w.round() as usize).max(1)),
    };
    Ok((ph * factor, pw * factor))
}

#[inline]
fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-12 {
        1.0
    } else if ax < 3.0 {
        let px = std::f64::consts::PI * ax;
        let px3 = px / 3.0;
        (px.sin() / px) * (px3.sin() / px3)
    } else {
        0.0
    }
}

struct AxisFilter {
    start: usize,
    weights: Vec<f64>,
}

fn build_lanczos3_filter(src_len: usize, dst_len: usize) -> Vec<AxisFilter> {
    let scale = src_len as f64 / dst_len as f64;
    let filter_scale = scale.max(1.0);
    let support = 3.0 * filter_scale;
    let mut filters = Vec::with_capacity(dst_len);
    for dst in 0..dst_len {
        let center = (dst as f64 + 0.5) * scale;
        let left = (center - support).floor().max(0.0) as usize;
        let right = (center + support).ceil().min(src_len as f64) as usize;
        let mut weights = Vec::with_capacity(right.saturating_sub(left));
        let mut sum = 0.0f64;
        for src in left..right {
            let w = lanczos3((src as f64 + 0.5 - center) / filter_scale);
            weights.push(w);
            sum += w;
        }
        if sum != 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        }
        filters.push(AxisFilter { start: left, weights });
    }
    filters
}

/// Antialiased separable Lanczos3 RGB resampling matching PIL/torchvision `LANCZOS` (`antialias=True`).
/// Returns `[dst_h * dst_w * 3]` RGB floats clamped to `[0.0, 255.0]`.
pub fn resize_rgb_lanczos3(src: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<f32> {
    assert_eq!(src.len(), src_w * src_h * 3);
    if src_w == dst_w && src_h == dst_h {
        return src.iter().map(|&b| b as f32).collect();
    }
    let h_filters = build_lanczos3_filter(src_w, dst_w);
    let v_filters = build_lanczos3_filter(src_h, dst_h);

    let mut tmp = vec![0.0f64; src_h * dst_w * 3];
    for y in 0..src_h {
        let src_row = &src[y * src_w * 3..(y + 1) * src_w * 3];
        let dst_row = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
        for (x, flt) in h_filters.iter().enumerate() {
            let mut acc = [0.0f64; 3];
            for (k, &w) in flt.weights.iter().enumerate() {
                let off = (flt.start + k) * 3;
                acc[0] += src_row[off] as f64 * w;
                acc[1] += src_row[off + 1] as f64 * w;
                acc[2] += src_row[off + 2] as f64 * w;
            }
            let d = x * 3;
            dst_row[d] = acc[0];
            dst_row[d + 1] = acc[1];
            dst_row[d + 2] = acc[2];
        }
    }

    let mut out = vec![0.0f32; dst_h * dst_w * 3];
    for (y, flt) in v_filters.iter().enumerate() {
        let dst_row = &mut out[y * dst_w * 3..(y + 1) * dst_w * 3];
        for x in 0..dst_w {
            let mut acc = [0.0f64; 3];
            for (k, &w) in flt.weights.iter().enumerate() {
                let off = ((flt.start + k) * dst_w + x) * 3;
                acc[0] += tmp[off] * w;
                acc[1] += tmp[off + 1] * w;
                acc[2] += tmp[off + 2] * w;
            }
            let d = x * 3;
            dst_row[d] = acc[0].clamp(0.0, 255.0) as f32;
            dst_row[d + 1] = acc[1].clamp(0.0, 255.0) as f32;
            dst_row[d + 2] = acc[2].clamp(0.0, 255.0) as f32;
        }
    }
    out
}

/// Preprocessed image ready for `MuseGlimmerVisionEncoder::encode`.
#[derive(Clone, Debug)]
pub struct PreprocessedMuseGlimmerImage {
    pub patches: Vec<f32>,
    pub grid: GridThw,
    pub num_tokens: usize,
}

/// Packs normalized RGB frames `[t_frames][h * w * 3]` into flat Muse-Glimmer patches of shape
/// `[grid_t * grid_h * grid_w, temporal_patch_size * 3 * patch_size * patch_size]`.
///
/// Each patch is laid out `(dt, channel, py, px)` matching `MuseGlimmerImageProcessor.patchify`
/// and `MuseGlimmerVideoProcessor.patchify`.
#[allow(clippy::too_many_arguments)]
fn pack_frames_to_patches(
    frames: &[Vec<f32>],
    width: usize,
    height: usize,
    patch_size: usize,
    temporal_patch_size: usize,
    rescale_factor: f32,
    mean: [f32; 3],
    std: [f32; 3],
) -> Result<(Vec<f32>, GridThw), ModelError> {
    if frames.is_empty() {
        return Err(ModelError::Format("cannot patchify zero frames".into()));
    }
    if !height.is_multiple_of(patch_size) || !width.is_multiple_of(patch_size) {
        return Err(ModelError::Format(format!(
            "resized frame {width}x{height} is not divisible by patch_size {patch_size}"
        )));
    }
    let grid_h = height / patch_size;
    let grid_w = width / patch_size;
    let pad = (temporal_patch_size - (frames.len() % temporal_patch_size)) % temporal_patch_size;
    let total_frames = frames.len() + pad;
    let grid_t = total_frames / temporal_patch_size;
    let patch_dim = temporal_patch_size * 3 * patch_size * patch_size;
    let total_patches = grid_t * grid_h * grid_w;
    let mut patches = Vec::new();
    patches
        .try_reserve_exact(total_patches * patch_dim)
        .map_err(|_| ModelError::Capacity("out of memory allocating Muse-Glimmer vision patches".into()))?;

    let inv_std = [1.0 / std[0], 1.0 / std[1], 1.0 / std[2]];
    for gt in 0..grid_t {
        for gh in 0..grid_h {
            for gw in 0..grid_w {
                for dt in 0..temporal_patch_size {
                    let frame_idx = (gt * temporal_patch_size + dt).min(frames.len() - 1);
                    let frame = &frames[frame_idx];
                    for c in 0..3 {
                        for py in 0..patch_size {
                            let y = gh * patch_size + py;
                            for px in 0..patch_size {
                                let x = gw * patch_size + px;
                                let val = frame[(y * width + x) * 3 + c];
                                patches.push((val * rescale_factor - mean[c]) * inv_std[c]);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok((patches, GridThw { t: grid_t, h: grid_h, w: grid_w }))
}

/// Preprocesses raw RGB888 pixels `[height * width * 3]` into Muse-Glimmer patches.
pub fn preprocess_image_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &MuseGlimmerImagePreprocessorConfig,
) -> Result<PreprocessedMuseGlimmerImage, ModelError> {
    let (rh, rw) = smart_resize_muse_glimmer(height, width, cfg.factor(), cfg.max_image_tokens)?;
    let resized = resize_rgb_lanczos3(rgb, width, height, rw, rh);
    let (patches, grid) = pack_frames_to_patches(
        &[resized],
        rw,
        rh,
        cfg.patch_size,
        cfg.temporal_patch_size,
        cfg.rescale_factor,
        cfg.image_mean,
        cfg.image_std,
    )?;
    let num_tokens = (grid.t * grid.h * grid.w) / (cfg.merge_size * cfg.merge_size);
    Ok(PreprocessedMuseGlimmerImage { patches, grid, num_tokens })
}

/// Decodes and preprocesses encoded image bytes (PNG, JPEG, WebP, GIF, BMP).
pub fn preprocess_image_bytes(
    bytes: &[u8],
    cfg: &MuseGlimmerImagePreprocessorConfig,
) -> Result<PreprocessedMuseGlimmerImage, ModelError> {
    let (rgb, w, h) = decode_rgb_image(bytes)?;
    preprocess_image_rgb(&rgb, w, h, cfg)
}

/// Reads, decodes, and preprocesses an image file from disk.
pub fn preprocess_image_file(
    path: &Path,
    cfg: &MuseGlimmerImagePreprocessorConfig,
) -> Result<PreprocessedMuseGlimmerImage, ModelError> {
    let bytes = std::fs::read(path).map_err(|e| ModelError::io(path, e))?;
    preprocess_image_bytes(&bytes, cfg)
}

/// Preprocessed video clip ready for `MuseGlimmerVisionEncoder::encode`.
#[derive(Clone, Debug)]
pub struct PreprocessedMuseGlimmerVideo {
    pub patches: Vec<f32>,
    pub grid: GridThw,
    /// One timestamp in seconds per temporal group (`grid.t` entries).
    pub timestamps: Vec<f64>,
    pub tokens_per_group: usize,
}

fn sample_predecoded_indices(total_frames: usize, cfg: &MuseGlimmerVideoPreprocessorConfig) -> Vec<usize> {
    if total_frames == 0 {
        return Vec::new();
    }
    if total_frames <= cfg.max_frames {
        return (0..total_frames).collect();
    }
    let tp = cfg.temporal_patch_size.max(1);
    let n = (cfg.max_frames / tp * tp).max(tp).min(total_frames);
    if n <= 1 {
        return vec![0];
    }
    let last = (total_frames - 1) as f64;
    (0..n).map(|i| ((i as f64 * last) / (n - 1) as f64) as usize).collect()
}

fn preprocess_sampled_video_rgb(
    frames_rgb: &[&[u8]],
    width: usize,
    height: usize,
    indices: &[usize],
    source_fps: f64,
    cfg: &MuseGlimmerVideoPreprocessorConfig,
) -> Result<PreprocessedMuseGlimmerVideo, ModelError> {
    if frames_rgb.is_empty() {
        return Err(ModelError::Format("video has zero sampled frames".into()));
    }
    let (rh, rw) = smart_resize_muse_glimmer(height, width, cfg.factor(), cfg.max_video_frame_tokens)?;
    let mut resized = Vec::with_capacity(frames_rgb.len());
    for frame in frames_rgb {
        resized.push(resize_rgb_lanczos3(frame, width, height, rw, rh));
    }
    let (patches, grid) = pack_frames_to_patches(
        &resized,
        rw,
        rh,
        cfg.patch_size,
        cfg.temporal_patch_size,
        cfg.rescale_factor,
        cfg.image_mean,
        cfg.image_std,
    )?;
    let fps = if source_fps.is_finite() && source_fps > 0.0 { source_fps } else { DEFAULT_FALLBACK_SOURCE_FPS };
    let mut timestamps = Vec::with_capacity(grid.t);
    for g in 0..grid.t {
        let idx = (g * cfg.temporal_patch_size).min(indices.len().saturating_sub(1));
        let frame_num = indices.get(idx).copied().unwrap_or(0);
        timestamps.push(frame_num as f64 / fps);
    }
    let tokens_per_group = (grid.h * grid.w) / (cfg.merge_size * cfg.merge_size);
    Ok(PreprocessedMuseGlimmerVideo { patches, grid, timestamps, tokens_per_group })
}

/// Preprocesses an array of encoded image frames as a Muse-Glimmer video clip.
pub fn preprocess_video_frame_bytes(
    frame_bytes: &[&[u8]],
    source_fps: Option<f64>,
    cfg: &MuseGlimmerVideoPreprocessorConfig,
) -> Result<PreprocessedMuseGlimmerVideo, ModelError> {
    if frame_bytes.is_empty() {
        return Err(ModelError::Format("video frame list is empty".into()));
    }
    let fps = source_fps.unwrap_or(cfg.fps);
    let indices = sample_predecoded_indices(frame_bytes.len(), cfg);
    let mut decoded = Vec::with_capacity(indices.len());
    let mut expected_dims: Option<(usize, usize)> = None;
    for &idx in &indices {
        let (rgb, w, h) = decode_rgb_image(frame_bytes[idx])?;
        if let Some((ew, eh)) = expected_dims {
            if (w, h) != (ew, eh) {
                return Err(ModelError::Format(format!(
                    "video frame {idx} has dimensions {w}x{h}, expected {ew}x{eh}"
                )));
            }
        } else {
            expected_dims = Some((w, h));
        }
        decoded.push(rgb);
    }
    let (w, h) = expected_dims.expect("non-empty video");
    let refs: Vec<&[u8]> = decoded.iter().map(Vec::as_slice).collect();
    preprocess_sampled_video_rgb(&refs, w, h, &indices, fps, cfg)
}

#[derive(Deserialize)]
struct FfprobeStream {
    width: Option<usize>,
    height: Option<usize>,
    avg_frame_rate: Option<String>,
    r_frame_rate: Option<String>,
    nb_frames: Option<String>,
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    #[serde(default)]
    format: Option<FfprobeFormat>,
}

fn parse_rate(s: &str) -> Option<f64> {
    if let Some((num, den)) = s.split_once('/') {
        let n: f64 = num.parse().ok()?;
        let d: f64 = den.parse().ok()?;
        if d > 0.0 && n > 0.0 {
            let v = n / d;
            return v.is_finite().then_some(v);
        }
        None
    } else {
        let v: f64 = s.parse().ok()?;
        (v.is_finite() && v > 0.0).then_some(v)
    }
}

/// Decodes a video file (via bounded `ffmpeg`/`ffprobe` with `-nostdin`) or a directory of
/// sorted image frames in pure Rust.
pub fn preprocess_video_file(
    path: &Path,
    cfg: &MuseGlimmerVideoPreprocessorConfig,
) -> Result<PreprocessedMuseGlimmerVideo, ModelError> {
    if path.is_dir() {
        let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
            .map_err(|e| ModelError::io(path, e))?
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        entries.sort();
        if entries.is_empty() {
            return Err(ModelError::Format(format!("{}: frame directory is empty", path.display())));
        }
        let mut raw_frames = Vec::with_capacity(entries.len());
        for p in &entries {
            raw_frames.push(std::fs::read(p).map_err(|e| ModelError::io(p, e))?);
        }
        let refs: Vec<&[u8]> = raw_frames.iter().map(Vec::as_slice).collect();
        return preprocess_video_frame_bytes(&refs, Some(cfg.fps), cfg);
    }

    let meta = std::fs::metadata(path).map_err(|e| ModelError::io(path, e))?;
    if meta.len() == 0 {
        return Err(ModelError::Format(format!("{}: video file is empty", path.display())));
    }
    if meta.len() > MAX_ENCODED_VIDEO_BYTES as u64 {
        return Err(ModelError::Capacity(format!(
            "{}: video file is {} bytes, exceeding limit of {MAX_ENCODED_VIDEO_BYTES} bytes",
            path.display(),
            meta.len()
        )));
    }

    let out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,duration:format=duration",
            "-of",
            "json",
        ])
        .arg(path)
        .stdin(Stdio::null())
        .output()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                ModelError::Unsupported(
                    "decoding video containers requires `ffmpeg` and `ffprobe` on PATH (or pass image frames)".into(),
                )
            } else {
                ModelError::io(path, e)
            }
        })?;
    if !out.status.success() {
        return Err(ModelError::Format(format!("ffprobe failed: {}", String::from_utf8_lossy(&out.stderr).trim())));
    }
    let parsed: FfprobeOutput =
        serde_json::from_slice(&out.stdout).map_err(|e| ModelError::Format(format!("ffprobe JSON error: {e}")))?;
    let stream =
        parsed.streams.first().ok_or_else(|| ModelError::Format("video container has no video stream".into()))?;
    let width = stream.width.ok_or_else(|| ModelError::Format("ffprobe reported no width".into()))?;
    let height = stream.height.ok_or_else(|| ModelError::Format("ffprobe reported no height".into()))?;
    if width == 0 || height == 0 || width > MAX_DECODE_DIM as usize || height > MAX_DECODE_DIM as usize {
        return Err(ModelError::Format(format!("video dimensions {width}x{height} exceed decoder limits")));
    }
    let fps = stream
        .avg_frame_rate
        .as_deref()
        .and_then(parse_rate)
        .or_else(|| stream.r_frame_rate.as_deref().and_then(parse_rate))
        .unwrap_or(DEFAULT_FALLBACK_SOURCE_FPS);
    let duration = stream
        .duration
        .as_deref()
        .and_then(|s| s.parse::<f64>().ok())
        .or_else(|| parsed.format.as_ref().and_then(|f| f.duration.as_deref()).and_then(|s| s.parse::<f64>().ok()))
        .filter(|d| d.is_finite() && *d > 0.0);
    let total_frames = stream.nb_frames.as_deref().and_then(|s| s.parse::<usize>().ok()).filter(|&n| n > 0);

    let frame_bytes = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ModelError::Capacity("video frame byte size overflows".into()))?;
    let max_raw_bytes = cfg
        .max_frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| ModelError::Capacity("video buffer size overflows".into()))?;
    if max_raw_bytes > MAX_FFMPEG_RAW_BYTES {
        return Err(ModelError::Capacity("decoded video exceeds raw frame buffer cap".into()));
    }

    let est_duration =
        duration.or_else(|| total_frames.map(|n| n as f64 / fps)).unwrap_or(cfg.max_frames as f64 / cfg.fps);
    let mut sample_fps = cfg.fps.min(fps);
    if est_duration > 0.0 {
        sample_fps = sample_fps.min((cfg.max_frames as f64) / est_duration);
    }
    let sample_fps = sample_fps.max(1e-3);

    let mut child = Command::new("ffmpeg")
        .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
        .arg(path)
        .args([
            "-vf",
            &format!("fps={sample_fps:.6}"),
            "-frames:v",
            &cfg.max_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                ModelError::Unsupported(
                    "decoding video containers requires `ffmpeg` and `ffprobe` on PATH (or pass image frames)".into(),
                )
            } else {
                ModelError::io(path, e)
            }
        })?;

    let mut raw = Vec::new();
    let stdout = child.stdout.take().ok_or_else(|| ModelError::Format("ffmpeg stdout missing".into()))?;
    stdout.take((max_raw_bytes + 1) as u64).read_to_end(&mut raw).map_err(|e| ModelError::io(path, e))?;
    if raw.len() > max_raw_bytes {
        let _ = child.kill();
        let _ = child.wait();
        return Err(ModelError::Capacity("ffmpeg output exceeded bounded frame buffer".into()));
    }
    let status = child.wait().map_err(|e| ModelError::io(path, e))?;
    if !status.success() {
        let mut err_buf = String::new();
        if let Some(mut stderr) = child.stderr.take() {
            let _ = stderr.read_to_string(&mut err_buf);
        }
        return Err(ModelError::Format(format!("ffmpeg failed: {}", err_buf.trim())));
    }
    let n_frames = raw.len() / frame_bytes;
    if n_frames == 0 {
        return Err(ModelError::Format("ffmpeg decoded zero frames from video".into()));
    }
    let frames: Vec<&[u8]> = (0..n_frames).map(|i| &raw[i * frame_bytes..(i + 1) * frame_bytes]).collect();
    let indices: Vec<usize> = (0..n_frames).collect();
    preprocess_sampled_video_rgb(&frames, width, height, &indices, sample_fps, cfg)
}

struct TempFileGuard(PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Decodes and preprocesses a `VideoSource` (either inline frames or a video container payload).
pub fn preprocess_video_source(
    source: &VideoSource,
    cfg: &MuseGlimmerVideoPreprocessorConfig,
) -> Result<PreprocessedMuseGlimmerVideo, ModelError> {
    match source {
        VideoSource::Frames { frames, fps_bits } => {
            let refs: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
            let fps = fps_bits.map(f64::from_bits);
            preprocess_video_frame_bytes(&refs, fps, cfg)
        }
        VideoSource::Container { bytes, extension } => {
            if bytes.is_empty() {
                return Err(ModelError::Format("video container data is empty".into()));
            }
            if bytes.len() > MAX_ENCODED_VIDEO_BYTES {
                return Err(ModelError::Capacity(format!(
                    "encoded video is {} bytes, exceeding limit of {MAX_ENCODED_VIDEO_BYTES} bytes",
                    bytes.len()
                )));
            }
            static COUNTER: AtomicU64 = AtomicU64::new(0);
            let safe_ext: String = extension.chars().filter(|c| c.is_ascii_alphanumeric()).take(8).collect();
            let ext = if safe_ext.is_empty() { "mp4" } else { safe_ext.as_str() };
            let seq = COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!("dluth-mg-video-{}-{seq}.{ext}", std::process::id()));
            let guard = TempFileGuard(path);
            std::fs::write(&guard.0, bytes).map_err(|e| ModelError::io(&guard.0, e))?;
            preprocess_video_file(&guard.0, cfg)
        }
    }
}

// ---------------------------------------------------------------------------
// Shared ViT-G/14 geometry helpers (used by both CPU oracle and CUDA backend)
// ---------------------------------------------------------------------------

/// Two-tap bilinear interpolation along one axis with `align_corners = false` and
/// `padding = "zeros"` (matching `F.grid_sample(align_corners=False, padding_mode="zeros")`).
#[inline]
fn bilinear_axis_taps_unaligned_zeros(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let src = (index as f32 + 0.5) * (side as f32) / (size as f32) - 0.5;
    let fl = src.floor();
    let fl_i = fl as isize;
    let max_i = (side - 1) as isize;
    let mut taps = [0usize; 2];
    let mut weights = [0.0f32; 2];
    for k in 0..2isize {
        let raw = fl_i + k;
        taps[k as usize] = raw.clamp(0, max_i) as usize;
        let dist = (src - fl - k as f32).abs();
        let w = (1.0 - dist).max(0.0);
        weights[k as usize] = if raw >= 0 && raw <= max_i { w } else { 0.0 };
    }
    (taps, weights)
}

/// Computes per-patch 4-tap bilinear gather indices and weights into the `[side * side, hidden]`
/// `position_embedding_table`, matching `MuseGlimmerVisionPatchEmbedder`:
/// `get_vision_interpolation_indices_and_weights(grid_thw[:, [0, 2, 1]], side, mode="bilinear",
/// align_corners=False, spatial_merge_size=1, padding="zeros")`.
pub fn muse_glimmer_pos_embed_interpolation(grids: &[GridThw], side: usize) -> Vec<([usize; 4], [f32; 4])> {
    assert!(side > 0);
    let total: usize = grids.iter().map(|g| g.patches()).sum();
    let mut out = Vec::with_capacity(total);
    for &g in grids {
        // Swapped `(H', W') = (g.w, g.h)` matches `grid_thw[:, [0, 2, 1]]`!
        let h_swapped = g.w;
        let w_swapped = g.h;
        let frame_len = g.h * g.w;
        let mut frame = Vec::with_capacity(frame_len);
        for within in 0..frame_len {
            let row = within / w_swapped;
            let col = within % w_swapped;
            let (ht, hw) = bilinear_axis_taps_unaligned_zeros(row, h_swapped, side);
            let (wt, ww) = bilinear_axis_taps_unaligned_zeros(col, w_swapped, side);
            let idx = [ht[0] * side + wt[0], ht[0] * side + wt[1], ht[1] * side + wt[0], ht[1] * side + wt[1]];
            let wts = [hw[0] * ww[0], hw[0] * ww[1], hw[1] * ww[0], hw[1] * ww[1]];
            frame.push((idx, wts));
        }
        for _ in 0..g.t {
            out.extend_from_slice(&frame);
        }
    }
    out
}

/// Computes `(window_index, reverse_index, cu_window_seqlens)` matching
/// `get_vision_window_index(grid_thw, spatial_merge_size=1, window_size=pos_emb_height*patch_size, patch_size)`.
pub fn muse_glimmer_window_index(grids: &[GridThw], window_patches: usize) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    assert!(window_patches > 0);
    let total: usize = grids.iter().map(|g| g.patches()).sum();
    let mut window_index = Vec::with_capacity(total);
    let mut cu_window_seqlens = vec![0usize];
    let mut base_id = 0usize;

    for &g in grids {
        let num_wh = g.h.div_ceil(window_patches);
        let num_ww = g.w.div_ceil(window_patches);
        for t in 0..g.t {
            for wh in 0..num_wh {
                let r0 = wh * window_patches;
                let r1 = (r0 + window_patches).min(g.h);
                for ww in 0..num_ww {
                    let c0 = ww * window_patches;
                    let c1 = (c0 + window_patches).min(g.w);
                    let mut count = 0usize;
                    for r in r0..r1 {
                        for c in c0..c1 {
                            window_index.push(base_id + (t * g.h + r) * g.w + c);
                            count += 1;
                        }
                    }
                    if count > 0 {
                        let prev = *cu_window_seqlens.last().unwrap();
                        cu_window_seqlens.push(prev + count);
                    }
                }
            }
        }
        base_id += g.patches();
    }

    let mut reverse_index = vec![0usize; total];
    for (win_pos, &orig_pos) in window_index.iter().enumerate() {
        reverse_index[orig_pos] = win_pos;
    }
    (window_index, reverse_index, cu_window_seqlens)
}

/// Computes per-token 2D axial RoPE coordinates in window-permuted order:
/// `position_ids = (get_vision_position_ids(grid_thw, spatial_merge_size=1).flip(-1) + 1)[window_index]`
/// -> `[w + 1, h + 1]`.
pub fn muse_glimmer_position_ids(grids: &[GridThw], window_index: &[usize]) -> Vec<[usize; 2]> {
    let total: usize = grids.iter().map(|g| g.patches()).sum();
    let mut raster = Vec::with_capacity(total);
    for &g in grids {
        for _ in 0..g.t {
            for h in 0..g.h {
                for w in 0..g.w {
                    raster.push([w + 1, h + 1]);
                }
            }
        }
    }
    window_index.iter().map(|&idx| raster[idx]).collect()
}

/// Computes gather indices grouping each `merge_size x merge_size` spatial block into
/// `merge_size^2` consecutive rows, matching `get_vision_pixel_shuffle_index`.
pub fn muse_glimmer_pixel_shuffle_index(grids: &[GridThw], merge_size: usize) -> Vec<usize> {
    assert!(merge_size > 0);
    let total: usize = grids.iter().map(|g| g.patches()).sum();
    let mut indices = Vec::with_capacity(total);
    let mut offset = 0usize;
    for &g in grids {
        assert!(g.h.is_multiple_of(merge_size) && g.w.is_multiple_of(merge_size));
        let bh = g.h / merge_size;
        let bw = g.w / merge_size;
        for t in 0..g.t {
            let frame_off = offset + t * g.h * g.w;
            for r in 0..bh {
                for c in 0..bw {
                    for ir in 0..merge_size {
                        for ic in 0..merge_size {
                            let h = r * merge_size + ir;
                            let w = c * merge_size + ic;
                            indices.push(frame_off + h * g.w + w);
                        }
                    }
                }
            }
        }
        offset += g.patches();
    }
    indices
}

// ---------------------------------------------------------------------------
// Vision encoder trait & CPU reference implementation
// ---------------------------------------------------------------------------

/// Backend-agnostic Muse-Glimmer perception encoder (`CpuMuseGlimmerVision` or `CudaMuseGlimmerVision`).
pub trait MuseGlimmerVisionEncoder {
    fn config(&self) -> &MuseGlimmerVisionConfig;
    fn text_hidden_size(&self) -> usize;

    /// Encodes packed patches `[sum(t*h*w) * patch_input_dim]` into pre-normed LLM embeddings
    /// `[sum(t*h*w) / merge_size^2 * text_hidden_size]` (including `vision_adapter`,
    /// `vision_projection`, and weightless `perception_emb_norm`).
    fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError>;
}

enum VisionLinear {
    Bf16 { weight: Vec<u8>, bias: Option<Vec<f32>> },
    Mxfp8 { weight: Vec<u8>, scale_inv: Vec<u8>, bias: Vec<f32> },
    Nvfp4 { weight: Vec<u8>, scale: Vec<u8>, scale2: f32, bias: Vec<f32> },
}

impl VisionLinear {
    fn matvec_add_bias(&self, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        match self {
            Self::Bf16 { weight, bias } => {
                cpu::matvec_bf16(weight, rows, cols, x, out);
                if let Some(b) = bias {
                    for r in 0..rows {
                        out[r] += b[r];
                    }
                }
            }
            Self::Mxfp8 { weight, scale_inv, bias } => {
                blockfloat::matvec_mxfp8(weight, scale_inv, rows, cols, x, out);
                for r in 0..rows {
                    out[r] += bias[r];
                }
            }
            Self::Nvfp4 { weight, scale, scale2, bias } => {
                blockfloat::matvec_nvfp4(weight, scale, *scale2, rows, cols, x, out);
                for r in 0..rows {
                    out[r] += bias[r];
                }
            }
        }
    }
}

struct OwnedVisionLayer {
    norm1_w: Vec<f32>,
    norm1_b: Vec<f32>,
    q_proj: VisionLinear,
    k_proj: VisionLinear,
    v_proj: VisionLinear,
    o_proj: VisionLinear,
    norm2_w: Vec<f32>,
    norm2_b: Vec<f32>,
    fc1: VisionLinear,
    fc2: VisionLinear,
}

fn read_bytes_owned(w: &Weights, name: &str) -> Result<Vec<u8>, ModelError> {
    let bytes = w.bytes(name)?;
    let mut out = Vec::new();
    out.try_reserve_exact(bytes.len())
        .map_err(|_| ModelError::Capacity(format!("out of memory copying {name} ({} bytes)", bytes.len())))?;
    out.extend_from_slice(bytes);
    Ok(out)
}

fn widen_bf16_owned(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let bytes = w.bytes(name)?;
    if !bytes.len().is_multiple_of(2) {
        return Err(ModelError::Format(format!("{name}: odd BF16 byte length {}", bytes.len())));
    }
    let count = bytes.len() / 2;
    let mut out = Vec::new();
    out.try_reserve_exact(count)
        .map_err(|_| ModelError::Capacity(format!("out of memory widening {name} ({} bytes)", count * 4)))?;
    for &pair in bytes.as_chunks::<2>().0 {
        out.push(bf16_to_f32(u16::from_le_bytes(pair)));
    }
    Ok(out)
}

fn read_f32_scalar(w: &Weights, name: &str) -> Result<f32, ModelError> {
    let bytes = w.bytes(name)?;
    if bytes.len() != 4 {
        return Err(ModelError::Format(format!("{name}: expected 4 F32 bytes, got {}", bytes.len())));
    }
    Ok(f32::from_le_bytes(bytes.try_into().expect("checked 4 bytes")))
}

fn load_mxfp8_or_bf16(w: &Weights, prefix: &str, fmt: MuseGlimmerWeightFormat) -> Result<VisionLinear, ModelError> {
    let bias = widen_bf16_owned(w, &format!("{prefix}.bias"))?;
    match fmt {
        MuseGlimmerWeightFormat::Bf16 => {
            Ok(VisionLinear::Bf16 { weight: read_bytes_owned(w, &format!("{prefix}.weight"))?, bias: Some(bias) })
        }
        MuseGlimmerWeightFormat::ModelOptNvfp4 => Ok(VisionLinear::Mxfp8 {
            weight: read_bytes_owned(w, &format!("{prefix}.weight"))?,
            scale_inv: read_bytes_owned(w, &format!("{prefix}.weight_scale_inv"))?,
            bias,
        }),
    }
}

fn load_nvfp4_or_bf16(w: &Weights, prefix: &str, fmt: MuseGlimmerWeightFormat) -> Result<VisionLinear, ModelError> {
    let bias = widen_bf16_owned(w, &format!("{prefix}.bias"))?;
    match fmt {
        MuseGlimmerWeightFormat::Bf16 => {
            Ok(VisionLinear::Bf16 { weight: read_bytes_owned(w, &format!("{prefix}.weight"))?, bias: Some(bias) })
        }
        MuseGlimmerWeightFormat::ModelOptNvfp4 => Ok(VisionLinear::Nvfp4 {
            weight: read_bytes_owned(w, &format!("{prefix}.weight"))?,
            scale: read_bytes_owned(w, &format!("{prefix}.weight_scale"))?,
            scale2: read_f32_scalar(w, &format!("{prefix}.weight_scale_2"))?,
            bias,
        }),
    }
}

/// CPU reference implementation of Muse-Glimmer's 50-layer ViT-G/14 perception stack.
pub struct CpuMuseGlimmerVision {
    cfg: MuseGlimmerVisionConfig,
    text_hidden_size: usize,
    text_rms_norm_eps: f32,
    patch_embed_w: Vec<u8>,
    pos_embed_table: Vec<f32>,
    ln_pre_w: Vec<f32>,
    ln_pre_b: Vec<f32>,
    layers: Vec<OwnedVisionLayer>,
    ln_post_w: Vec<f32>,
    ln_post_b: Vec<f32>,
    adapter_fc1_w: Vec<u8>,
    adapter_fc2_w: Vec<u8>,
    vision_proj_w: Vec<u8>,
}

impl CpuMuseGlimmerVision {
    /// Validates and loads the Muse-Glimmer vision tower, adapter, and projection from `weights`.
    pub fn load(cfg: &MuseGlimmerConfig, weights: &Weights) -> Result<Self, ModelError> {
        let vis = cfg
            .vision
            .as_ref()
            .ok_or_else(|| ModelError::Unsupported("checkpoint has no vision_config".into()))?
            .clone();
        validate_vision_weights(weights, cfg)?;

        let fmt = cfg.weight_format;
        let vt = "model.vision_tower";
        let patch_embed_w = read_bytes_owned(weights, &format!("{vt}.patch_embedder.patch_embedding.weight"))?;
        let pos_embed_table =
            widen_bf16_owned(weights, &format!("{vt}.patch_embedder.position_embedding_table.weight"))?;
        let ln_pre_w = widen_bf16_owned(weights, &format!("{vt}.ln_pre.weight"))?;
        let ln_pre_b = widen_bf16_owned(weights, &format!("{vt}.ln_pre.bias"))?;

        let mut layers = Vec::with_capacity(vis.num_hidden_layers);
        for i in 0..vis.num_hidden_layers {
            let p = format!("{vt}.layers.{i}");
            layers.push(OwnedVisionLayer {
                norm1_w: widen_bf16_owned(weights, &format!("{p}.norm1.weight"))?,
                norm1_b: widen_bf16_owned(weights, &format!("{p}.norm1.bias"))?,
                q_proj: load_mxfp8_or_bf16(weights, &format!("{p}.attn.q_proj"), fmt)?,
                k_proj: load_mxfp8_or_bf16(weights, &format!("{p}.attn.k_proj"), fmt)?,
                v_proj: load_mxfp8_or_bf16(weights, &format!("{p}.attn.v_proj"), fmt)?,
                o_proj: load_mxfp8_or_bf16(weights, &format!("{p}.attn.proj"), fmt)?,
                norm2_w: widen_bf16_owned(weights, &format!("{p}.norm2.weight"))?,
                norm2_b: widen_bf16_owned(weights, &format!("{p}.norm2.bias"))?,
                fc1: load_nvfp4_or_bf16(weights, &format!("{p}.mlp.fc1"), fmt)?,
                fc2: load_mxfp8_or_bf16(weights, &format!("{p}.mlp.fc2"), fmt)?,
            });
        }

        let ln_post_w = widen_bf16_owned(weights, &format!("{vt}.ln_post.weight"))?;
        let ln_post_b = widen_bf16_owned(weights, &format!("{vt}.ln_post.bias"))?;
        let adapter_fc1_w = read_bytes_owned(weights, "model.vision_adapter.fc1.weight")?;
        let adapter_fc2_w = read_bytes_owned(weights, "model.vision_adapter.fc2.weight")?;
        let vision_proj_w = read_bytes_owned(weights, "model.vision_projection.weight")?;

        Ok(Self {
            cfg: vis,
            text_hidden_size: cfg.hidden_size,
            text_rms_norm_eps: cfg.rms_norm_eps,
            patch_embed_w,
            pos_embed_table,
            ln_pre_w,
            ln_pre_b,
            layers,
            ln_post_w,
            ln_post_b,
            adapter_fc1_w,
            adapter_fc2_w,
            vision_proj_w,
        })
    }

    /// Validates `grids` and `patches` lengths and returns total unmerged patch count.
    pub fn validate_inputs(
        vis: &MuseGlimmerVisionConfig,
        patches: &[f32],
        grids: &[GridThw],
    ) -> Result<usize, ModelError> {
        if grids.is_empty() {
            return Err(ModelError::Format("vision encode requires at least one grid".into()));
        }
        let merge = vis.merge_size;
        let mut total = 0usize;
        for &g in grids {
            if g.t == 0 || g.h == 0 || g.w == 0 || !g.h.is_multiple_of(merge) || !g.w.is_multiple_of(merge) {
                return Err(ModelError::Format(format!(
                    "invalid Muse-Glimmer vision grid (t={}, h={}, w={}) for merge_size {merge}",
                    g.t, g.h, g.w
                )));
            }
            let p =
                g.t.checked_mul(g.h)
                    .and_then(|v| v.checked_mul(g.w))
                    .ok_or_else(|| ModelError::Format("vision patch count overflows".into()))?;
            total =
                total.checked_add(p).ok_or_else(|| ModelError::Format("total vision patch count overflows".into()))?;
        }
        let expected = total
            .checked_mul(vis.patch_input_dim())
            .ok_or_else(|| ModelError::Format("vision patches length overflows".into()))?;
        if patches.len() != expected {
            return Err(ModelError::Format(format!(
                "vision patches has {} floats, expected {expected} ({total} x {})",
                patches.len(),
                vis.patch_input_dim()
            )));
        }
        Ok(total)
    }
}

impl MuseGlimmerVisionEncoder for CpuMuseGlimmerVision {
    fn config(&self) -> &MuseGlimmerVisionConfig {
        &self.cfg
    }

    fn text_hidden_size(&self) -> usize {
        self.text_hidden_size
    }

    fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError> {
        let seq = Self::validate_inputs(&self.cfg, patches, grids)?;
        let d = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let heads = self.cfg.num_attention_heads;
        let head_dim = self.cfg.head_dim();
        let patch_dim = self.cfg.patch_input_dim();
        let eps = self.cfg.layer_norm_eps;
        let theta = self.cfg.rope_theta;

        // 1. Patch embedding + 4-tap bilinear interpolated position embeddings.
        let mut hidden = vec![0.0f32; seq * d];
        for s in 0..seq {
            cpu::matvec_bf16(
                &self.patch_embed_w,
                d,
                patch_dim,
                &patches[s * patch_dim..(s + 1) * patch_dim],
                &mut hidden[s * d..(s + 1) * d],
            );
        }
        let interp = muse_glimmer_pos_embed_interpolation(grids, self.cfg.pos_emb_height);
        for (s, &(indices, weights)) in interp.iter().enumerate() {
            let dst = &mut hidden[s * d..(s + 1) * d];
            for tap in 0..4 {
                let wt = weights[tap];
                if wt == 0.0 {
                    continue;
                }
                let row = &self.pos_embed_table[indices[tap] * d..(indices[tap] + 1) * d];
                for c in 0..d {
                    dst[c] += wt * row[c];
                }
            }
        }

        // 2. ln_pre.
        let mut normed = vec![0.0f32; seq * d];
        for s in 0..seq {
            layernorm_into(
                &hidden[s * d..(s + 1) * d],
                &self.ln_pre_w,
                &self.ln_pre_b,
                eps,
                &mut normed[s * d..(s + 1) * d],
            );
        }

        // 3. Permute into window order and precompute axial 2D RoPE coordinates + cu_seqlens.
        let cu_full = vision_cu_seqlens(grids);
        let (window_index, reverse_index, cu_window) = muse_glimmer_window_index(grids, self.cfg.pos_emb_height);
        let pos_ids = muse_glimmer_position_ids(grids, &window_index);
        for (dst_s, &src_s) in window_index.iter().enumerate() {
            hidden[dst_s * d..(dst_s + 1) * d].copy_from_slice(&normed[src_s * d..(src_s + 1) * d]);
        }

        // 4. 50 pre-LN encoder layers.
        let mut q = vec![0.0f32; seq * d];
        let mut k = vec![0.0f32; seq * d];
        let mut v = vec![0.0f32; seq * d];
        let mut attn_out = vec![0.0f32; seq * d];
        let mut proj_out = vec![0.0f32; d];
        let mut mlp_mid = vec![0.0f32; inter];
        let mut scores = Vec::new();
        let scale = 1.0 / (head_dim as f32).sqrt();

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            // norm1 + Q/K/V projections + axial 2D RoPE.
            for s in 0..seq {
                let x_in = &hidden[s * d..(s + 1) * d];
                let x_n = &mut normed[s * d..(s + 1) * d];
                layernorm_into(x_in, &layer.norm1_w, &layer.norm1_b, eps, x_n);
                let q_row = &mut q[s * d..(s + 1) * d];
                let k_row = &mut k[s * d..(s + 1) * d];
                let v_row = &mut v[s * d..(s + 1) * d];
                layer.q_proj.matvec_add_bias(d, d, x_n, q_row);
                layer.k_proj.matvec_add_bias(d, d, x_n, k_row);
                layer.v_proj.matvec_add_bias(d, d, x_n, v_row);
                axial_2d_rope_inplace(q_row, heads, head_dim, pos_ids[s], theta);
                axial_2d_rope_inplace(k_row, heads, head_dim, pos_ids[s], theta);
            }

            // Bidirectional attention over window or full frame segments.
            let cu = match self.cfg.layer_types[layer_idx] {
                MuseGlimmerVisionLayerKind::WindowAttention => &cu_window,
                MuseGlimmerVisionLayerKind::FullAttention => &cu_full,
            };
            for seg in cu.windows(2) {
                let (start, end) = (seg[0], seg[1]);
                let seg_len = end - start;
                scores.resize(seg_len, 0.0);
                for qi in start..end {
                    for h in 0..heads {
                        let qh = &q[qi * d + h * head_dim..qi * d + (h + 1) * head_dim];
                        for (j, ki) in (start..end).enumerate() {
                            let kh = &k[ki * d + h * head_dim..ki * d + (h + 1) * head_dim];
                            let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                            scores[j] = dot * scale;
                        }
                        cpu::softmax_inplace(&mut scores);
                        let dst = &mut attn_out[qi * d + h * head_dim..qi * d + (h + 1) * head_dim];
                        dst.fill(0.0);
                        for (j, ki) in (start..end).enumerate() {
                            let wt = scores[j];
                            let vh = &v[ki * d + h * head_dim..ki * d + (h + 1) * head_dim];
                            for c in 0..head_dim {
                                dst[c] += wt * vh[c];
                            }
                        }
                    }
                }
            }

            // o_proj + residual, then norm2 + MLP (fc1 -> exact GELU -> fc2) + residual.
            for s in 0..seq {
                layer.o_proj.matvec_add_bias(d, d, &attn_out[s * d..(s + 1) * d], &mut proj_out);
                let row = &mut hidden[s * d..(s + 1) * d];
                for c in 0..d {
                    row[c] += proj_out[c];
                }
                let x_n = &mut normed[s * d..(s + 1) * d];
                layernorm_into(row, &layer.norm2_w, &layer.norm2_b, eps, x_n);
                layer.fc1.matvec_add_bias(inter, d, x_n, &mut mlp_mid);
                for v in &mut mlp_mid {
                    *v = gelu_exact(*v);
                }
                layer.fc2.matvec_add_bias(d, inter, &mlp_mid, &mut proj_out);
                for c in 0..d {
                    row[c] += proj_out[c];
                }
            }
        }

        // 5. Unpermute window order + ln_post.
        for (dst_s, &src_s) in reverse_index.iter().enumerate() {
            layernorm_into(
                &hidden[src_s * d..(src_s + 1) * d],
                &self.ln_post_w,
                &self.ln_post_b,
                eps,
                &mut normed[dst_s * d..(dst_s + 1) * d],
            );
        }

        // 6. pixel_shuffle: group each merge^2 spatial block and transpose `(m2, D) -> (D, m2)`.
        let merge = self.cfg.merge_size;
        let m2 = merge * merge;
        let n_merged = seq / m2;
        let out_h = self.cfg.out_hidden_size;
        let proj_h = self.cfg.projector_hidden_size;
        let text_h = self.text_hidden_size;
        let shuffle_index = muse_glimmer_pixel_shuffle_index(grids, merge);

        let mut shuffled = vec![0.0f32; out_h];
        let mut adapter1 = vec![0.0f32; proj_h];
        let mut adapter2 = vec![0.0f32; proj_h];
        let mut projected = vec![0.0f32; text_h];
        let mut out = vec![0.0f32; n_merged * text_h];

        for t in 0..n_merged {
            for s in 0..m2 {
                let patch_idx = shuffle_index[t * m2 + s];
                let src = &normed[patch_idx * d..(patch_idx + 1) * d];
                for c in 0..d {
                    shuffled[c * m2 + s] = src[c];
                }
            }
            // 7. vision_adapter: gelu(fc2(gelu(fc1(x)))), no bias.
            cpu::matvec_bf16(&self.adapter_fc1_w, proj_h, out_h, &shuffled, &mut adapter1);
            for v in &mut adapter1 {
                *v = gelu_exact(*v);
            }
            cpu::matvec_bf16(&self.adapter_fc2_w, proj_h, proj_h, &adapter1, &mut adapter2);
            for v in &mut adapter2 {
                *v = gelu_exact(*v);
            }
            // 8. vision_projection -> perception_emb_norm (weightless RMSNorm with text rms_norm_eps).
            cpu::matvec_bf16(&self.vision_proj_w, text_h, proj_h, &adapter2, &mut projected);
            cpu::rmsnorm_plain(&projected, self.text_rms_norm_eps, &mut out[t * text_h..(t + 1) * text_h]);
        }

        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::muse_glimmer::config::MuseGlimmerLayerKind;
    use crate::testutil::safetensors_bytes;
    use dluth_core::f32_to_bf16;
    use serde_json::{json, Map};
    use std::path::PathBuf;

    struct TestTensor {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn bf16_tensor(name: &str, shape: &[usize], vals: &[f32]) -> TestTensor {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        TestTensor { name: name.to_string(), dtype: "BF16", shape: shape.to_vec(), bytes }
    }

    fn f32_tensor(name: &str, shape: &[usize], vals: &[f32]) -> TestTensor {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        TestTensor { name: name.to_string(), dtype: "F32", shape: shape.to_vec(), bytes }
    }

    fn raw_tensor(name: &str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) -> TestTensor {
        TestTensor { name: name.to_string(), dtype, shape: shape.to_vec(), bytes }
    }

    fn write_safetensors(path: &Path, tensors: &[TestTensor]) {
        let mut header = Map::new();
        let mut data = Vec::new();
        for t in tensors {
            let start = data.len();
            data.extend_from_slice(&t.bytes);
            let end = data.len();
            header.insert(t.name.clone(), json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": [start, end] }));
        }
        let header_str = serde_json::to_string(&header).unwrap();
        std::fs::write(path, safetensors_bytes(&header_str, &data)).unwrap();
    }

    fn temp_dir(tag: &str) -> PathBuf {
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "dluth-mg-vis-{tag}-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn smart_resize_matches_reference_examples() {
        // 512x512 with factor 28, max_tokens 4096 -> 18*28 = 504x504.
        assert_eq!(smart_resize_muse_glimmer(512, 512, 28, 4096).unwrap(), (504, 504));
        // Tight token budget caps merged tokens <= max_tokens.
        let (rh, rw) = smart_resize_muse_glimmer(1080, 1920, 28, 256).unwrap();
        assert_eq!((rh % 28, rw % 28), (0, 0));
        assert!((rh / 28) * (rw / 28) <= 256);
        assert!(rw > rh);
        // Tiny image clamps to at least 1 merged patch (28x28).
        assert_eq!(smart_resize_muse_glimmer(5, 7, 28, 4096).unwrap(), (28, 28));
    }

    #[test]
    fn window_index_and_reverse_index_are_bijections() {
        let grids = [GridThw { t: 1, h: 6, w: 8 }, GridThw { t: 2, h: 4, w: 4 }];
        let (win, rev, cu) = muse_glimmer_window_index(&grids, 4);
        assert_eq!(win.len(), 6 * 8 + 2 * 4 * 4);
        assert_eq!(rev.len(), win.len());
        assert_eq!(*cu.first().unwrap(), 0);
        assert_eq!(*cu.last().unwrap(), win.len());
        for (i, &w) in win.iter().enumerate() {
            assert_eq!(rev[w], i);
        }
        // First image (6x8) with window=4 -> windows of sizes 4x4=16, 4x4=16, 2x4=8, 2x4=8.
        assert_eq!(&cu[..5], &[0, 16, 32, 40, 48]);
    }

    #[test]
    fn pos_embed_interpolation_matches_grid_sample_unaligned_zeros() {
        // Square 2x2 grid into 2x2 table: exact identity centers (src = 0.0 and 1.0).
        let interp = muse_glimmer_pos_embed_interpolation(&[GridThw { t: 1, h: 2, w: 2 }], 2);
        assert_eq!(interp.len(), 4);
        for (i, &(idx, wts)) in interp.iter().enumerate() {
            let sum: f32 = wts.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6);
            assert_eq!(idx[0], i);
            assert!((wts[0] - 1.0).abs() < 1e-6);
        }

        // Upsampling 4x4 from 2x2 table: corner patch has src = (0.5 * 2 / 4) - 0.5 = -0.25,
        // so the out-of-bounds tap (-1) is zeroed by padding="zeros" -> sum < 1.0.
        let up = muse_glimmer_pos_embed_interpolation(&[GridThw { t: 1, h: 4, w: 4 }], 2);
        let corner_sum: f32 = up[0].1.iter().sum();
        // Each axis has tap 0 with weight 0.75 (raw=-1 zeroed), so 2D corner weight = 0.75 * 0.75 = 0.5625.
        assert!((corner_sum - 0.5625).abs() < 1e-6, "got {corner_sum}");

        // Non-square (h=2, w=4) uses swapped (H'=4, W'=2) for flat index `within = 0..8`.
        let rect = muse_glimmer_pos_embed_interpolation(&[GridThw { t: 1, h: 2, w: 4 }], 2);
        assert_eq!(rect.len(), 8);
        // For within=1: row = 1 / 2 = 0 (out of 4, src=-0.25 -> w=0.75), col = 1 % 2 = 1 (out of 2, src=1.0 -> w=1.0).
        let w1_sum: f32 = rect[1].1.iter().sum();
        assert!((w1_sum - 0.75).abs() < 1e-6, "got {w1_sum}");
    }

    #[test]
    fn patchify_places_temporal_outer_to_channel() {
        // 2x2 patch_size=2, temporal=2, single 2x2 RGB image with distinct channels.
        let cfg = MuseGlimmerImagePreprocessorConfig {
            patch_size: 2,
            temporal_patch_size: 2,
            merge_size: 1,
            max_image_tokens: 16,
            image_mean: [0.0, 0.0, 0.0],
            image_std: [1.0, 1.0, 1.0],
            rescale_factor: 1.0,
        };
        // 4 pixels: (R=10, G=20, B=30) everywhere.
        let rgb = vec![10u8, 20, 30, 10, 20, 30, 10, 20, 30, 10, 20, 30];
        let prep = preprocess_image_rgb(&rgb, 2, 2, &cfg).unwrap();
        assert_eq!(prep.grid, GridThw { t: 1, h: 1, w: 1 });
        assert_eq!(prep.patches.len(), 2 * 3 * 4);
        // dt=0: 4 R's (10), 4 G's (20), 4 B's (30); dt=1: same copy.
        assert_eq!(&prep.patches[0..4], &[10.0; 4]);
        assert_eq!(&prep.patches[4..8], &[20.0; 4]);
        assert_eq!(&prep.patches[8..12], &[30.0; 4]);
        assert_eq!(&prep.patches[12..16], &[10.0; 4]);
        assert_eq!(&prep.patches[16..20], &[20.0; 4]);
        assert_eq!(&prep.patches[20..24], &[30.0; 4]);
    }

    #[test]
    fn synthetic_mixed_mxfp8_nvfp4_vit_forward_runs_and_norms_output() {
        let dir = temp_dir("mixed");
        let vis = MuseGlimmerVisionConfig {
            num_hidden_layers: 2,
            hidden_size: 32,
            intermediate_size: 64,
            num_attention_heads: 4,
            patch_size: 2,
            patch_temporal: 2,
            merge_size: 2,
            pos_emb_height: 2,
            pos_emb_width: 2,
            max_position_embeddings: 4,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            video_compression_ratio: 4,
            layer_types: vec![MuseGlimmerVisionLayerKind::WindowAttention, MuseGlimmerVisionLayerKind::FullAttention],
            out_hidden_size: 128,
            projector_hidden_size: 32,
        };
        let cfg = MuseGlimmerConfig {
            weight_format: MuseGlimmerWeightFormat::ModelOptNvfp4,
            bos_token_id: 1,
            eos_token_ids: vec![2],
            pad_token_id: 0,
            image_token_id: Some(10),
            video_token_id: Some(11),
            vocab_size: 32,
            hidden_size: 48,
            intermediate_size: 64,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: 16,
            max_position_embeddings: 64,
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-5,
            qk_scale_factor: 1.0,
            output_multiplier: 1.0,
            final_logit_softcapping: 20.0,
            rope_theta: 10_000.0,
            sliding_window: 16,
            layer_types: vec![MuseGlimmerLayerKind::FullAttention],
            layer_rope_theta: vec![0.0],
            vision: Some(vis.clone()),
        };

        let mut tensors = Vec::new();
        let make_bf16 = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
            (0..rows * cols)
                .map(|i| {
                    let v = (((i.wrapping_mul(31).wrapping_add(seed * 17)) % 23) as f32 - 11.0) * 0.04;
                    bf16_to_f32(f32_to_bf16(v))
                })
                .collect()
        };
        let vt = "model.vision_tower";
        tensors.push(bf16_tensor(
            &format!("{vt}.patch_embedder.patch_embedding.weight"),
            &[32, vis.patch_input_dim()],
            &make_bf16(32, vis.patch_input_dim(), 1),
        ));
        tensors.push(bf16_tensor(
            &format!("{vt}.patch_embedder.position_embedding_table.weight"),
            &[4, 32],
            &make_bf16(4, 32, 2),
        ));
        tensors.push(bf16_tensor(&format!("{vt}.ln_pre.weight"), &[32], &[1.0; 32]));
        tensors.push(bf16_tensor(&format!("{vt}.ln_pre.bias"), &[32], &[0.0; 32]));
        tensors.push(bf16_tensor(&format!("{vt}.ln_post.weight"), &[32], &[1.0; 32]));
        tensors.push(bf16_tensor(&format!("{vt}.ln_post.bias"), &[32], &[0.0; 32]));

        for i in 0..2 {
            let p = format!("{vt}.layers.{i}");
            tensors.push(bf16_tensor(&format!("{p}.norm1.weight"), &[32], &[1.0; 32]));
            tensors.push(bf16_tensor(&format!("{p}.norm1.bias"), &[32], &[0.0; 32]));
            tensors.push(bf16_tensor(&format!("{p}.norm2.weight"), &[32], &[1.0; 32]));
            tensors.push(bf16_tensor(&format!("{p}.norm2.bias"), &[32], &[0.0; 32]));
            for (k, name) in ["q_proj", "k_proj", "v_proj", "proj"].iter().enumerate() {
                let prefix = format!("{p}.attn.{name}");
                // E4M3 code 0x38 = +1.0, 0xB8 = -1.0; E8M0 124 = 2^-3 = 0.125.
                let w: Vec<u8> =
                    (0..32 * 32).map(|idx| if (idx + i + k).is_multiple_of(3) { 0x38 } else { 0xB0 }).collect();
                tensors.push(raw_tensor(&format!("{prefix}.weight"), "F8_E4M3", &[32, 32], w));
                tensors.push(raw_tensor(&format!("{prefix}.weight_scale_inv"), "U8", &[32, 1], vec![124u8; 32]));
                tensors.push(bf16_tensor(&format!("{prefix}.bias"), &[32], &make_bf16(32, 1, 10 + i * 4 + k)));
            }
            // mlp.fc1: W4A16_NVFP4 [64, 32]
            let fc1_codes: Vec<u8> =
                (0..64 * 16).map(|idx| ((idx * 7 + i) % 16) as u8 | ((((idx + 3) % 16) as u8) << 4)).collect();
            tensors.push(raw_tensor(&format!("{p}.mlp.fc1.weight"), "U8", &[64, 16], fc1_codes));
            tensors.push(raw_tensor(&format!("{p}.mlp.fc1.weight_scale"), "F8_E4M3", &[64, 2], vec![0x38u8; 128]));
            tensors.push(f32_tensor(&format!("{p}.mlp.fc1.weight_scale_2"), &[1], &[0.125]));
            tensors.push(bf16_tensor(&format!("{p}.mlp.fc1.bias"), &[64], &make_bf16(64, 1, 30 + i)));
            // mlp.fc2: MXFP8 [32, 64]
            let fc2_w: Vec<u8> =
                (0..32 * 64).map(|idx| if (idx + i).is_multiple_of(2) { 0x30 } else { 0xB0 }).collect();
            tensors.push(raw_tensor(&format!("{p}.mlp.fc2.weight"), "F8_E4M3", &[32, 64], fc2_w));
            tensors.push(raw_tensor(&format!("{p}.mlp.fc2.weight_scale_inv"), "U8", &[32, 2], vec![124u8; 64]));
            tensors.push(bf16_tensor(&format!("{p}.mlp.fc2.bias"), &[32], &make_bf16(32, 1, 40 + i)));
        }

        tensors.push(bf16_tensor("model.vision_adapter.fc1.weight", &[32, 128], &make_bf16(32, 128, 50)));
        tensors.push(bf16_tensor("model.vision_adapter.fc2.weight", &[32, 32], &make_bf16(32, 32, 51)));
        tensors.push(bf16_tensor("model.vision_projection.weight", &[48, 32], &make_bf16(48, 32, 52)));

        write_safetensors(&dir.join("model.safetensors"), &tensors);
        let weights = Weights::open_dir(&dir).unwrap();
        let encoder = CpuMuseGlimmerVision::load(&cfg, &weights).unwrap();

        // 4x4 patch grid -> 16 patches -> 4 merged tokens of dim 48.
        let patches: Vec<f32> = (0..16 * vis.patch_input_dim()).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();
        let out = encoder.encode(&patches, &[GridThw { t: 1, h: 4, w: 4 }]).unwrap();
        assert_eq!(out.len(), 4 * 48);
        assert!(out.iter().all(|v| v.is_finite()));
        // Every output row passed through weightless perception_emb_norm -> RMS ~= 1.0!
        for t in 0..4 {
            let row = &out[t * 48..(t + 1) * 48];
            let rms = (row.iter().map(|v| v * v).sum::<f32>() / 48.0).sqrt();
            assert!((rms - 1.0).abs() < 1e-3, "token {t} rms={rms}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pixel_shuffle_uses_channel_major_order_and_matches_exact_index() {
        // 2x2 grid with merge_size=2 -> 1 merged token; verify pixel_shuffle writes `(D, 4)`
        // (i.e. `shuffled[c * 4 + s]`), NOT `(4, D)`.
        let dir = temp_dir("shuffle");
        let vis = MuseGlimmerVisionConfig {
            num_hidden_layers: 1,
            hidden_size: 4,
            intermediate_size: 4,
            num_attention_heads: 1,
            patch_size: 1,
            patch_temporal: 1,
            merge_size: 2,
            pos_emb_height: 2,
            pos_emb_width: 2,
            max_position_embeddings: 4,
            layer_norm_eps: 1e-5,
            rope_theta: 10_000.0,
            video_compression_ratio: 1,
            layer_types: vec![MuseGlimmerVisionLayerKind::FullAttention],
            out_hidden_size: 16,
            projector_hidden_size: 16,
        };
        let cfg = MuseGlimmerConfig {
            weight_format: MuseGlimmerWeightFormat::Bf16,
            bos_token_id: 1,
            eos_token_ids: vec![2],
            pad_token_id: 0,
            image_token_id: Some(10),
            video_token_id: Some(11),
            vocab_size: 16,
            hidden_size: 16,
            intermediate_size: 16,
            num_hidden_layers: 1,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 4,
            max_position_embeddings: 32,
            rms_norm_eps: 1e-5,
            post_norm_eps: 1e-5,
            qk_scale_factor: 1.0,
            output_multiplier: 1.0,
            final_logit_softcapping: 20.0,
            rope_theta: 10_000.0,
            sliding_window: 16,
            layer_types: vec![MuseGlimmerLayerKind::FullAttention],
            layer_rope_theta: vec![0.0],
            vision: Some(vis.clone()),
        };

        // Zero attention/MLP weights so residual passes `ln_pre(patch_embed)` unchanged to `ln_post`
        // and `pixel_shuffle`, then identity adapter + projection so output reveals exact slot order!
        let mut eye16 = vec![0.0f32; 16 * 16];
        for i in 0..16 {
            eye16[i * 16 + i] = 1.0;
        }
        let vt = "model.vision_tower";
        let p0 = format!("{vt}.layers.0");
        let tensors = vec![
            // Patch embed: maps 3 RGB channels -> channels [0, 1, 2, 0].
            bf16_tensor(
                &format!("{vt}.patch_embedder.patch_embedding.weight"),
                &[4, 3],
                &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -1.0, -1.0, -1.0],
            ),
            bf16_tensor(&format!("{vt}.patch_embedder.position_embedding_table.weight"), &[4, 4], &[0.0; 16]),
            bf16_tensor(&format!("{vt}.ln_pre.weight"), &[4], &[1.0; 4]),
            bf16_tensor(&format!("{vt}.ln_pre.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{vt}.ln_post.weight"), &[4], &[1.0; 4]),
            bf16_tensor(&format!("{vt}.ln_post.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{p0}.norm1.weight"), &[4], &[1.0; 4]),
            bf16_tensor(&format!("{p0}.norm1.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{p0}.norm2.weight"), &[4], &[1.0; 4]),
            bf16_tensor(&format!("{p0}.norm2.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{p0}.attn.q_proj.weight"), &[4, 4], &[0.0; 16]),
            bf16_tensor(&format!("{p0}.attn.q_proj.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{p0}.attn.k_proj.weight"), &[4, 4], &[0.0; 16]),
            bf16_tensor(&format!("{p0}.attn.k_proj.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{p0}.attn.v_proj.weight"), &[4, 4], &[0.0; 16]),
            bf16_tensor(&format!("{p0}.attn.v_proj.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{p0}.attn.proj.weight"), &[4, 4], &[0.0; 16]),
            bf16_tensor(&format!("{p0}.attn.proj.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{p0}.mlp.fc1.weight"), &[4, 4], &[0.0; 16]),
            bf16_tensor(&format!("{p0}.mlp.fc1.bias"), &[4], &[0.0; 4]),
            bf16_tensor(&format!("{p0}.mlp.fc2.weight"), &[4, 4], &[0.0; 16]),
            bf16_tensor(&format!("{p0}.mlp.fc2.bias"), &[4], &[0.0; 4]),
            bf16_tensor("model.vision_adapter.fc1.weight", &[16, 16], &eye16),
            bf16_tensor("model.vision_adapter.fc2.weight", &[16, 16], &eye16),
            bf16_tensor("model.vision_projection.weight", &[16, 16], &eye16),
        ];
        write_safetensors(&dir.join("model.safetensors"), &tensors);
        let weights = Weights::open_dir(&dir).unwrap();
        let enc = CpuMuseGlimmerVision::load(&cfg, &weights).unwrap();

        // Asymmetric input so `(D=4, m2=4)` and `(m2=4, D=4)` put peaks at distinct indices:
        //   patch 0: ch2 high -> channel-major idx `2 * 4 + 0 = 8`  (spatial-major would put at `0 * 4 + 2 = 2`)
        //   patch 1: ch0 high -> channel-major idx `0 * 4 + 1 = 1`  (spatial-major would put at `1 * 4 + 0 = 4`)
        //   patch 2: ch1 high -> channel-major idx `1 * 4 + 2 = 6`  (spatial-major would put at `2 * 4 + 1 = 9`)
        let patches = vec![
            0.0, 0.0, 3.0, // patch 0: ch2 high
            3.0, 0.0, 0.0, // patch 1: ch0 high
            0.0, 3.0, 0.0, // patch 2: ch1 high
            0.0, 0.0, 0.0, // patch 3: zero
        ];
        let out = enc.encode(&patches, &[GridThw { t: 1, h: 2, w: 2 }]).unwrap();
        assert_eq!(out.len(), 16);
        assert!(out[8] > 1.0, "expected ch2/slot0 (idx 8) positive, got {:?}", out);
        assert!(out[1] > 1.0, "expected ch0/slot1 (idx 1) positive, got {:?}", out);
        assert!(out[6] > 1.0, "expected ch1/slot2 (idx 6) positive, got {:?}", out);
        assert!(out[2].abs() < 0.2 && out[4].abs() < 0.2, "wrong spatial-major shuffle order: {:?}", out);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

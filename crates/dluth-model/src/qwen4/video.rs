//! Video frame sampling, `smart_resize_video`, temporal patchification (`temporal_patch_size = 2`),
//! timestamp calculation, and bounded `ffmpeg`/`ffprobe` container decoding for Qwen4 vision models.
//!
//! Pure-Rust frame arrays (PNG/JPEG/WebP/GIF/BMP frames or frame directories) work with zero
//! external tools. Container files (`.mp4`, `.webm`, `.mov`, `.mkv`) decode through `ffmpeg` and
//! `ffprobe` with `-nostdin` and strict frame/pixel/byte caps.

use crate::error::ModelError;
use crate::qwen4::config::Qwen4VisionConfig;
use crate::qwen4::image::{decode_rgb_image, resize_rgb_bicubic, MAX_DECODE_DIM};
use dluth_kernels::vision::GridThw;
use serde::Deserialize;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

/// Default server/CLI cap on sampled video frames per clip.
pub const DEFAULT_MAX_VIDEO_FRAMES: usize = 64;
/// Minimum frames sampled by Qwen3VLVideoProcessor when a clip has at least that many frames.
pub const DEFAULT_MIN_VIDEO_FRAMES: usize = 4;
/// Default sampling rate in frames per second (`Qwen3VLVideoProcessor.fps = 2`).
pub const DEFAULT_VIDEO_FPS: f64 = 2.0;
/// Fallback source FPS when pre-sampled frames carry no FPS metadata (`processing_qwen4.py`).
pub const DEFAULT_FALLBACK_SOURCE_FPS: f64 = 24.0;
/// Default cap on total resized spatiotemporal pixels (`t_bar * h_bar * w_bar`).
pub const DEFAULT_MAX_VIDEO_PIXELS: usize = 16_777_216;
/// Maximum encoded video container byte length accepted from disk or memory (64 MiB).
pub const MAX_ENCODED_VIDEO_BYTES: usize = 64 * 1024 * 1024;
/// Maximum raw RGB24 bytes accepted from an `ffmpeg` subprocess (512 MiB).
const MAX_FFMPEG_RAW_BYTES: usize = 512 * 1024 * 1024;
/// Maximum aspect ratio accepted by Qwen `smart_resize`.
const MAX_ASPECT_RATIO: f64 = 200.0;

/// Video preprocessing parameters parsed from `video_preprocessor_config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4VideoPreprocessorConfig {
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
    pub min_frames: usize,
    pub max_frames: usize,
    pub target_fps: f64,
}

impl Qwen4VideoPreprocessorConfig {
    /// Default video preprocessing parameters for `vis` when `video_preprocessor_config.json`
    /// is absent (for example in tiny fixtures).
    pub fn default_for(vis: &Qwen4VisionConfig) -> Self {
        let factor = vis.patch_size * vis.spatial_merge_size;
        let min_unit = vis.temporal_patch_size * factor * factor;
        let min_pixels = min_unit.max(16);
        let max_pixels = DEFAULT_MAX_VIDEO_PIXELS.max(min_pixels);
        Self {
            min_pixels,
            max_pixels,
            patch_size: vis.patch_size,
            temporal_patch_size: vis.temporal_patch_size,
            merge_size: vis.spatial_merge_size,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
            min_frames: DEFAULT_MIN_VIDEO_FRAMES.max(vis.temporal_patch_size),
            max_frames: DEFAULT_MAX_VIDEO_FRAMES.max(vis.temporal_patch_size),
            target_fps: DEFAULT_VIDEO_FPS,
        }
    }

    /// Spatial resize factor (`patch_size * merge_size`).
    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Returns a copy with `max_frames` capped at `cap` (refused if `cap < temporal_patch_size`).
    pub fn with_max_frames(mut self, cap: usize) -> Result<Self, ModelError> {
        if cap < self.temporal_patch_size {
            return Err(ModelError::Unsupported(format!(
                "max_video_frames {cap} is smaller than temporal_patch_size {}",
                self.temporal_patch_size
            )));
        }
        self.max_frames = cap;
        if self.min_frames > self.max_frames {
            self.min_frames = self.max_frames;
        }
        Ok(self)
    }

    /// Returns a copy with `max_pixels` capped at `cap`.
    pub fn with_max_pixels(mut self, cap: usize) -> Result<Self, ModelError> {
        let min_unit = self.temporal_patch_size * self.factor() * self.factor();
        if cap < min_unit {
            return Err(ModelError::Unsupported(format!(
                "max_video_pixels {cap} is smaller than one temporal merged patch ({min_unit} pixels)"
            )));
        }
        self.max_pixels = self.max_pixels.min(cap);
        if self.min_pixels > self.max_pixels {
            self.min_pixels = self.max_pixels;
        }
        Ok(self)
    }
}

#[derive(Deserialize)]
struct RawSize {
    #[serde(default)]
    shortest_edge: Option<usize>,
    #[serde(default)]
    longest_edge: Option<usize>,
}

#[derive(Deserialize)]
struct RawVideoPreprocessorConfig {
    #[serde(default)]
    size: Option<RawSize>,
    #[serde(default)]
    min_pixels: Option<usize>,
    #[serde(default)]
    max_pixels: Option<usize>,
    #[serde(default)]
    patch_size: Option<usize>,
    #[serde(default)]
    temporal_patch_size: Option<usize>,
    #[serde(default)]
    merge_size: Option<usize>,
    #[serde(default)]
    image_mean: Option<Vec<f32>>,
    #[serde(default)]
    image_std: Option<Vec<f32>>,
    #[serde(default)]
    rescale_factor: Option<f32>,
    #[serde(default)]
    min_frames: Option<usize>,
    #[serde(default)]
    max_frames: Option<usize>,
    #[serde(default)]
    fps: Option<f64>,
}

/// Loads `<dir>/video_preprocessor_config.json` and validates it against `vis`.
/// Falls back to `default_for(vis)` when the file is absent.
pub fn load_video_preprocessor_config(
    dir: &Path,
    vis: &Qwen4VisionConfig,
) -> Result<Qwen4VideoPreprocessorConfig, ModelError> {
    let path = dir.join("video_preprocessor_config.json");
    if !path.exists() {
        return Ok(Qwen4VideoPreprocessorConfig::default_for(vis));
    }
    let text = std::fs::read_to_string(&path).map_err(|e| ModelError::io(&path, e))?;
    let raw: RawVideoPreprocessorConfig =
        serde_json::from_str(&text).map_err(|e| ModelError::Format(format!("video_preprocessor_config.json: {e}")))?;

    let def = Qwen4VideoPreprocessorConfig::default_for(vis);
    let patch_size = raw.patch_size.unwrap_or(vis.patch_size);
    let temporal_patch_size = raw.temporal_patch_size.unwrap_or(vis.temporal_patch_size);
    let merge_size = raw.merge_size.unwrap_or(vis.spatial_merge_size);
    if patch_size != vis.patch_size {
        return Err(ModelError::Format(format!(
            "video_preprocessor_config.json: patch_size {patch_size} != vision_config.patch_size {}",
            vis.patch_size
        )));
    }
    if temporal_patch_size != vis.temporal_patch_size {
        return Err(ModelError::Format(format!(
            "video_preprocessor_config.json: temporal_patch_size {temporal_patch_size} != vision_config.temporal_patch_size {}",
            vis.temporal_patch_size
        )));
    }
    if merge_size != vis.spatial_merge_size {
        return Err(ModelError::Format(format!(
            "video_preprocessor_config.json: merge_size {merge_size} != vision_config.spatial_merge_size {}",
            vis.spatial_merge_size
        )));
    }
    let parse_rgb3 = |v: Option<Vec<f32>>, fallback: [f32; 3], name: &str| -> Result<[f32; 3], ModelError> {
        let Some(v) = v else { return Ok(fallback) };
        if v.len() != 3 || v.iter().any(|x| !x.is_finite()) {
            return Err(ModelError::Format(format!("video_preprocessor_config.json: {name} must be 3 finite floats")));
        }
        Ok([v[0], v[1], v[2]])
    };
    let image_mean = parse_rgb3(raw.image_mean, def.image_mean, "image_mean")?;
    let image_std = parse_rgb3(raw.image_std, def.image_std, "image_std")?;
    if image_std.iter().any(|&s| s <= 0.0) {
        return Err(ModelError::Format("video_preprocessor_config.json: image_std must be positive".into()));
    }
    let rescale_factor = raw.rescale_factor.unwrap_or(def.rescale_factor);
    if !rescale_factor.is_finite() || rescale_factor <= 0.0 {
        return Err(ModelError::Format("video_preprocessor_config.json: rescale_factor must be positive".into()));
    }
    let min_pixels = raw.size.as_ref().and_then(|s| s.shortest_edge).or(raw.min_pixels).unwrap_or(def.min_pixels);
    let max_pixels = raw.size.as_ref().and_then(|s| s.longest_edge).or(raw.max_pixels).unwrap_or(def.max_pixels);
    if min_pixels == 0 || max_pixels < min_pixels {
        return Err(ModelError::Format(format!(
            "video_preprocessor_config.json: invalid pixel bounds min={min_pixels}, max={max_pixels}"
        )));
    }
    let min_frames = raw.min_frames.unwrap_or(def.min_frames).max(temporal_patch_size);
    let max_frames = raw.max_frames.unwrap_or(def.max_frames).min(DEFAULT_MAX_VIDEO_FRAMES).max(temporal_patch_size);
    let target_fps = raw.fps.unwrap_or(def.target_fps);
    if !target_fps.is_finite() || target_fps <= 0.0 {
        return Err(ModelError::Format("video_preprocessor_config.json: fps must be positive".into()));
    }
    Ok(Qwen4VideoPreprocessorConfig {
        min_pixels,
        max_pixels,
        patch_size,
        temporal_patch_size,
        merge_size,
        image_mean,
        image_std,
        rescale_factor,
        min_frames: min_frames.min(max_frames),
        max_frames,
        target_fps,
    })
}

/// Computes `(resized_height, resized_width)` divisible by `factor` so
/// `t_bar * h_bar * w_bar` lies in `[min_pixels, max_pixels]`. Matches
/// `Qwen3VLVideoProcessor` `smart_resize` bit-for-bit.
pub fn smart_resize_video(
    num_frames: usize,
    mut height: usize,
    mut width: usize,
    temporal_factor: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), ModelError> {
    if temporal_factor == 0 || num_frames < temporal_factor {
        return Err(ModelError::Format(format!(
            "video frame count {num_frames} must be at least temporal_factor {temporal_factor}"
        )));
    }
    if height == 0 || width == 0 {
        return Err(ModelError::Format(format!("video dimensions must be positive, got {width}x{height}")));
    }
    if factor == 0 || min_pixels == 0 || max_pixels < min_pixels {
        return Err(ModelError::Format(format!(
            "invalid smart_resize_video parameters: factor={factor}, min_pixels={min_pixels}, max_pixels={max_pixels}"
        )));
    }
    if height < factor || width < factor {
        let scale = (factor as f64 / height as f64).max(factor as f64 / width as f64);
        height = (height as f64 * scale) as usize;
        width = (width as f64 * scale) as usize;
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > MAX_ASPECT_RATIO {
        return Err(ModelError::Format(format!(
            "video aspect ratio {ratio:.1} exceeds maximum allowed ({MAX_ASPECT_RATIO:.0})"
        )));
    }
    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round_ties_even() as usize) * factor;
    let mut w_bar = ((width as f64 / f).round_ties_even() as usize) * factor;
    let t_bar = num_frames.div_ceil(temporal_factor) * temporal_factor;
    let total = t_bar.saturating_mul(h_bar).saturating_mul(w_bar);
    if total > max_pixels {
        let beta = ((t_bar as f64 * height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = factor.max((height as f64 / beta / f).floor() as usize * factor);
        w_bar = factor.max((width as f64 / beta / f).floor() as usize * factor);
    } else if total < min_pixels {
        let beta = (min_pixels as f64 / (t_bar as f64 * height as f64 * width as f64)).sqrt();
        h_bar = (height as f64 * beta / f).ceil() as usize * factor;
        w_bar = (width as f64 * beta / f).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

/// Uniformly samples frame indices from `0..total_frames` matching
/// `Qwen3VLVideoProcessor.sample_frames`.
pub fn sample_frame_indices(
    total_frames: usize,
    source_fps: f64,
    target_fps: f64,
    min_frames: usize,
    max_frames: usize,
) -> Result<Vec<usize>, ModelError> {
    if total_frames == 0 {
        return Err(ModelError::Format("video has zero frames".into()));
    }
    if !source_fps.is_finite() || source_fps <= 0.0 || !target_fps.is_finite() || target_fps <= 0.0 {
        return Err(ModelError::Format(format!("invalid video FPS: source={source_fps}, target={target_fps}")));
    }
    let raw = ((total_frames as f64 / source_fps) * target_fps) as usize;
    let count = raw.max(min_frames).min(max_frames).min(total_frames).max(1);
    if count == 1 {
        return Ok(vec![0]);
    }
    let last = (total_frames - 1) as f64;
    let denom = (count - 1) as f64;
    let mut indices = Vec::with_capacity(count);
    for i in 0..count {
        let idx = ((i as f64) * last / denom).round_ties_even() as usize;
        indices.push(idx.min(total_frames - 1));
    }
    Ok(indices)
}

/// Computes midpoint timestamps (in seconds) for each temporal patch group, matching
/// `Qwen4VLProcessor._calculate_timestamps`.
pub fn calculate_timestamps(
    frame_indices: &[usize],
    source_fps: f64,
    temporal_patch_size: usize,
) -> Result<Vec<f64>, ModelError> {
    if frame_indices.is_empty() || temporal_patch_size == 0 {
        return Err(ModelError::Format(
            "timestamps require at least one frame and positive temporal_patch_size".into(),
        ));
    }
    if !source_fps.is_finite() || source_fps <= 0.0 {
        return Err(ModelError::Format(format!("invalid video FPS {source_fps}")));
    }
    let mut padded = frame_indices.to_vec();
    let rem = padded.len() % temporal_patch_size;
    if rem != 0 {
        let last = *padded.last().expect("non-empty");
        padded.extend(std::iter::repeat_n(last, temporal_patch_size - rem));
    }
    let mut out = Vec::with_capacity(padded.len() / temporal_patch_size);
    for group in padded.chunks_exact(temporal_patch_size) {
        let t0 = group[0] as f64 / source_fps;
        let t1 = group[temporal_patch_size - 1] as f64 / source_fps;
        out.push((t0 + t1) * 0.5);
    }
    Ok(out)
}

/// Output of Qwen4 video preprocessing ready for `Qwen4Vision::encode` / `CudaQwen4Vision::encode`.
#[derive(Clone, Debug, PartialEq)]
pub struct PreprocessedVideo {
    /// Flattened `[grid.t * grid.h * grid.w, 3 * temporal_patch_size * patch_size^2]` patches.
    pub patches: Vec<f32>,
    /// Spatiotemporal grid `(t, h, w)`.
    pub grid: GridThw,
    /// Midpoint timestamp in seconds for each of the `grid.t` temporal groups.
    pub timestamps: Vec<f64>,
    /// Number of `<|video_pad|>` tokens emitted for each temporal group (`(h/m) * (w/m)`).
    pub tokens_per_group: usize,
    /// Total `<|video_pad|>` tokens across all groups (`grid.t * tokens_per_group`).
    pub num_tokens: usize,
}

/// Normalizes and patchifies resized RGB8 video frames into Qwen4's merge-grouped
/// spatiotemporal patch tensor, matching `Qwen3VLVideoProcessor.patchify` bit-for-bit.
///
/// Pads trailing frames by repeating the last frame when `frames.len()` is not a multiple
/// of `cfg.temporal_patch_size`.
pub fn patchify_video_rgb(
    frames: &[&[u8]],
    width: usize,
    height: usize,
    cfg: &Qwen4VideoPreprocessorConfig,
) -> Result<(Vec<f32>, GridThw), ModelError> {
    if frames.is_empty() {
        return Err(ModelError::Format("video patchify requires at least one frame".into()));
    }
    let expected = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ModelError::Capacity("resized video frame byte count overflows".into()))?;
    for (i, frame) in frames.iter().enumerate() {
        if frame.len() != expected {
            return Err(ModelError::Format(format!(
                "video frame {i} has {} bytes, expected {expected} for {width}x{height}x3",
                frame.len()
            )));
        }
    }
    let factor = cfg.factor();
    if height == 0 || width == 0 || !height.is_multiple_of(factor) || !width.is_multiple_of(factor) {
        return Err(ModelError::Format(format!(
            "video frame dimensions {width}x{height} must be positive multiples of {factor}"
        )));
    }

    let p = cfg.patch_size;
    let m = cfg.merge_size;
    let tp = cfg.temporal_patch_size;
    let padded_frames = frames.len().div_ceil(tp) * tp;
    let grid_t = padded_frames / tp;
    let grid_h = height / p;
    let grid_w = width / p;
    let blocks_h = grid_h / m;
    let blocks_w = grid_w / m;
    let num_patches = grid_t
        .checked_mul(grid_h)
        .and_then(|n| n.checked_mul(grid_w))
        .ok_or_else(|| ModelError::Capacity("video patch count overflows".into()))?;
    let patch_dim = 3 * tp * p * p;
    let total_floats = num_patches
        .checked_mul(patch_dim)
        .ok_or_else(|| ModelError::Capacity("video patch tensor size overflows".into()))?;
    let mut patches = Vec::new();
    patches
        .try_reserve_exact(total_floats)
        .map_err(|_| ModelError::Capacity(format!("out of memory allocating {} video patch floats", total_floats)))?;

    // Outer order: [grid_t, grid_h/m, grid_w/m, m_h, m_w]
    // Inner layout: [channel (3), temporal_patch_size, patch_h, patch_w]
    for gt in 0..grid_t {
        for bh in 0..blocks_h {
            for bw in 0..blocks_w {
                for mh in 0..m {
                    for mw in 0..m {
                        let y0 = (bh * m + mh) * p;
                        let x0 = (bw * m + mw) * p;
                        for c in 0..3 {
                            let mean = cfg.image_mean[c];
                            let inv_std = 1.0 / cfg.image_std[c];
                            let scale = cfg.rescale_factor;
                            for t_off in 0..tp {
                                let frame_idx = (gt * tp + t_off).min(frames.len() - 1);
                                let rgb = frames[frame_idx];
                                for py in 0..p {
                                    let row = (y0 + py) * width;
                                    for px in 0..p {
                                        let px_val = rgb[(row + x0 + px) * 3 + c] as f32;
                                        patches.push((px_val * scale - mean) * inv_std);
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Ok((patches, GridThw { t: grid_t, h: grid_h, w: grid_w }))
}

/// Resizes, normalizes, and patchifies pre-sampled RGB8 frames together with their original
/// `frame_indices` and `source_fps`.
pub fn preprocess_sampled_rgb_frames(
    frames: &[&[u8]],
    width: usize,
    height: usize,
    frame_indices: &[usize],
    source_fps: f64,
    cfg: &Qwen4VideoPreprocessorConfig,
) -> Result<PreprocessedVideo, ModelError> {
    if frames.is_empty() || frames.len() != frame_indices.len() {
        return Err(ModelError::Format(format!(
            "sampled frames ({}) and frame_indices ({}) must be non-empty and equal length",
            frames.len(),
            frame_indices.len()
        )));
    }
    if frames.len() > cfg.max_frames {
        return Err(ModelError::Capacity(format!(
            "video has {} frames, exceeding max_video_frames {}",
            frames.len(),
            cfg.max_frames
        )));
    }
    let effective_frames = frames.len().max(cfg.temporal_patch_size);
    let (dst_h, dst_w) = smart_resize_video(
        effective_frames,
        height,
        width,
        cfg.temporal_patch_size,
        cfg.factor(),
        cfg.min_pixels,
        cfg.max_pixels,
    )?;
    let mut resized_storage: Vec<Vec<u8>> = Vec::with_capacity(frames.len());
    for frame in frames {
        resized_storage.push(resize_rgb_bicubic(frame, width, height, dst_w, dst_h)?);
    }
    let resized_refs: Vec<&[u8]> = resized_storage.iter().map(Vec::as_slice).collect();
    let (patches, grid) = patchify_video_rgb(&resized_refs, dst_w, dst_h, cfg)?;
    let timestamps = calculate_timestamps(frame_indices, source_fps, cfg.temporal_patch_size)?;
    let tokens_per_group = (grid.h / cfg.merge_size) * (grid.w / cfg.merge_size);
    let num_tokens = grid.t * tokens_per_group;
    Ok(PreprocessedVideo { patches, grid, timestamps, tokens_per_group, num_tokens })
}

/// Pure-Rust preprocessing for a sequence of encoded image frames (PNG/JPEG/WebP/GIF/BMP).
/// Uniformly subsamples to at most `cfg.max_frames` when more frames are provided.
pub fn preprocess_video_frame_bytes(
    encoded_frames: &[&[u8]],
    fps: Option<f64>,
    cfg: &Qwen4VideoPreprocessorConfig,
) -> Result<PreprocessedVideo, ModelError> {
    if encoded_frames.is_empty() {
        return Err(ModelError::Format("video frame list is empty".into()));
    }
    let source_fps = fps.unwrap_or(DEFAULT_FALLBACK_SOURCE_FPS);
    if !source_fps.is_finite() || source_fps <= 0.0 {
        return Err(ModelError::Format(format!("invalid video fps {source_fps}")));
    }
    let indices: Vec<usize> = if encoded_frames.len() > cfg.max_frames {
        let last = (encoded_frames.len() - 1) as f64;
        let denom = (cfg.max_frames - 1).max(1) as f64;
        (0..cfg.max_frames).map(|i| ((i as f64) * last / denom).round_ties_even() as usize).collect()
    } else {
        (0..encoded_frames.len()).collect()
    };

    // Decode first frame to determine reference dimensions for `smart_resize_video`.
    let (first_rgb, w0, h0) = decode_rgb_image(encoded_frames[indices[0]])?;
    let effective_frames = indices.len().max(cfg.temporal_patch_size);
    let (dst_h, dst_w) = smart_resize_video(
        effective_frames,
        h0,
        w0,
        cfg.temporal_patch_size,
        cfg.factor(),
        cfg.min_pixels,
        cfg.max_pixels,
    )?;

    let mut resized_storage: Vec<Vec<u8>> = Vec::with_capacity(indices.len());
    resized_storage.push(resize_rgb_bicubic(&first_rgb, w0, h0, dst_w, dst_h)?);
    for &idx in &indices[1..] {
        let (rgb, w, h) = decode_rgb_image(encoded_frames[idx])?;
        resized_storage.push(resize_rgb_bicubic(&rgb, w, h, dst_w, dst_h)?);
    }
    let resized_refs: Vec<&[u8]> = resized_storage.iter().map(Vec::as_slice).collect();
    let (patches, grid) = patchify_video_rgb(&resized_refs, dst_w, dst_h, cfg)?;
    let timestamps = calculate_timestamps(&indices, source_fps, cfg.temporal_patch_size)?;
    let tokens_per_group = (grid.h / cfg.merge_size) * (grid.w / cfg.merge_size);
    let num_tokens = grid.t * tokens_per_group;
    Ok(PreprocessedVideo { patches, grid, timestamps, tokens_per_group, num_tokens })
}

#[derive(Deserialize)]
struct FfprobeOutput {
    #[serde(default)]
    streams: Vec<FfprobeStream>,
    #[serde(default)]
    format: Option<FfprobeFormat>,
}

#[derive(Deserialize)]
struct FfprobeStream {
    #[serde(default)]
    width: Option<usize>,
    #[serde(default)]
    height: Option<usize>,
    #[serde(default)]
    avg_frame_rate: Option<String>,
    #[serde(default)]
    r_frame_rate: Option<String>,
    #[serde(default)]
    nb_frames: Option<String>,
    #[serde(default)]
    duration: Option<String>,
}

#[derive(Deserialize)]
struct FfprobeFormat {
    #[serde(default)]
    duration: Option<String>,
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

struct ProbedVideo {
    width: usize,
    height: usize,
    fps: f64,
    duration: Option<f64>,
    total_frames: Option<usize>,
}

fn probe_video_ffprobe(path: &Path) -> Result<ProbedVideo, ModelError> {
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
                    "decoding video containers requires `ffmpeg` and `ffprobe` on PATH (or pass an array of image frames)"
                        .into(),
                )
            } else {
                ModelError::io(path, e)
            }
        })?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(ModelError::Format(format!("ffprobe failed: {}", err.trim())));
    }
    let parsed: FfprobeOutput =
        serde_json::from_slice(&out.stdout).map_err(|e| ModelError::Format(format!("ffprobe JSON error: {e}")))?;
    let Some(stream) = parsed.streams.first() else {
        return Err(ModelError::Format("video container contains no video stream".into()));
    };
    let width = stream.width.ok_or_else(|| ModelError::Format("ffprobe reported no video width".into()))?;
    let height = stream.height.ok_or_else(|| ModelError::Format("ffprobe reported no video height".into()))?;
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
    Ok(ProbedVideo { width, height, fps, duration, total_frames })
}

/// Decodes a video container file (`.mp4`, `.webm`, `.mov`, `.mkv`) via `ffmpeg` with `-nostdin`
/// and strict frame and byte limits, or decodes a directory of sorted image frames in pure Rust.
pub fn preprocess_video_file(path: &Path, cfg: &Qwen4VideoPreprocessorConfig) -> Result<PreprocessedVideo, ModelError> {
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
        return preprocess_video_frame_bytes(&refs, Some(cfg.target_fps), cfg);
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

    let probed = probe_video_ffprobe(path)?;
    let frame_bytes = probed
        .width
        .checked_mul(probed.height)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ModelError::Capacity("video frame byte size overflows".into()))?;
    let max_raw_bytes = cfg
        .max_frames
        .checked_mul(frame_bytes)
        .ok_or_else(|| ModelError::Capacity("video decoded buffer size overflows".into()))?;
    if max_raw_bytes > MAX_FFMPEG_RAW_BYTES {
        return Err(ModelError::Capacity(format!(
            "decoding up to {} frames at {}x{} would exceed raw decoder cap of {} MiB",
            cfg.max_frames,
            probed.width,
            probed.height,
            MAX_FFMPEG_RAW_BYTES / (1024 * 1024)
        )));
    }

    // Choose sampling FPS so long clips span their entire duration within `cfg.max_frames`,
    // while short clips sample at `cfg.target_fps` (and at least `cfg.min_frames` when possible).
    let est_duration = probed
        .duration
        .or_else(|| probed.total_frames.map(|n| n as f64 / probed.fps))
        .unwrap_or(cfg.max_frames as f64 / cfg.target_fps);
    let mut sample_fps = cfg.target_fps.min(probed.fps);
    if est_duration > 0.0 {
        let max_fps_for_cap = (cfg.max_frames as f64) / est_duration;
        if sample_fps > max_fps_for_cap {
            sample_fps = max_fps_for_cap;
        }
        let min_fps_for_floor = (cfg.min_frames as f64) / est_duration;
        if sample_fps < min_fps_for_floor {
            sample_fps = min_fps_for_floor.min(probed.fps);
        }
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
                    "decoding video containers requires `ffmpeg` and `ffprobe` on PATH (or pass an array of image frames)"
                        .into(),
                )
            } else {
                ModelError::io(path, e)
            }
        })?;

    let mut raw = Vec::new();
    let stdout = child.stdout.take().ok_or_else(|| ModelError::Format("ffmpeg stdout missing".into()))?;
    let cap_plus_one = max_raw_bytes.saturating_add(1) as u64;
    stdout.take(cap_plus_one).read_to_end(&mut raw).map_err(|e| ModelError::io(path, e))?;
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
    preprocess_sampled_rgb_frames(&frames, probed.width, probed.height, &indices, sample_fps, cfg)
}

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// Decodes an inline video container payload (for example from a `data:video/mp4;base64,...`
/// request) via a private temporary file that is removed on return, then runs `preprocess_video_file`.
pub fn preprocess_video_container_bytes(
    bytes: &[u8],
    extension: &str,
    cfg: &Qwen4VideoPreprocessorConfig,
) -> Result<PreprocessedVideo, ModelError> {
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
    let pid = std::process::id();
    let path = std::env::temp_dir().join(format!("dluth-video-{pid}-{seq}.{ext}"));
    let guard = TempFileGuard(path.clone());
    std::fs::write(&guard.0, bytes).map_err(|e| ModelError::io(&guard.0, e))?;
    preprocess_video_file(&guard.0, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen4::config::Qwen4VisionConfig;

    fn tiny_vis() -> Qwen4VisionConfig {
        Qwen4VisionConfig {
            depth: 2,
            hidden_size: 32,
            intermediate_size: 64,
            num_heads: 4,
            in_channels: 3,
            patch_size: 4,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 64,
            num_position_embeddings: 16,
            rope_theta: 10_000.0,
            image_token_id: 100,
            video_token_id: 101,
            vision_start_token_id: 102,
            vision_end_token_id: 103,
        }
    }

    #[test]
    fn smart_resize_video_matches_qwen3vl_bounds() {
        // 8 frames of 640x480 with factor=32, temporal=2, min=4096, max=25165824 -> stays 480x640.
        assert_eq!(smart_resize_video(8, 480, 640, 2, 32, 4096, 25_165_824).unwrap(), (480, 640));
        // Tight max_pixels forces downscale divisible by factor.
        let (h, w) = smart_resize_video(8, 480, 640, 2, 32, 4096, 8 * 128 * 128).unwrap();
        assert_eq!((h % 32, w % 32), (0, 0));
        assert!(8 * h * w <= 8 * 128 * 128);
        // Tiny input scales up to at least `factor`.
        let (h, w) = smart_resize_video(4, 10, 20, 2, 32, 4096, 25_165_824).unwrap();
        assert!(h >= 32 && w >= 32 && h % 32 == 0 && w % 32 == 0);
        // Fewer than temporal_factor frames is refused.
        assert!(smart_resize_video(1, 64, 64, 2, 32, 4096, 1_000_000).is_err());
    }

    #[test]
    fn sample_frame_indices_and_timestamps_match_qwen4_midpoint_formula() {
        // 48 frames at 24 fps (2.0 s) sampled at 2 fps -> 4 frames: indices [0, 16, 31, 47]
        let idx = sample_frame_indices(48, 24.0, 2.0, 4, 64).unwrap();
        assert_eq!(idx, [0, 16, 31, 47]);
        let ts = calculate_timestamps(&idx, 24.0, 2).unwrap();
        assert_eq!(ts.len(), 2);
        assert!((ts[0] - (0.0 + 16.0 / 24.0) * 0.5).abs() < 1e-12);
        assert!((ts[1] - (31.0 / 24.0 + 47.0 / 24.0) * 0.5).abs() < 1e-12);

        // Odd frame count pads by repeating the last index before taking pair midpoints.
        let ts_odd = calculate_timestamps(&[0, 10, 20], 10.0, 2).unwrap();
        assert_eq!(ts_odd, [0.5, 2.0]);
    }

    #[test]
    fn patchify_video_rgb_packs_distinct_temporal_frames_and_pads_odd_count() {
        let cfg = Qwen4VideoPreprocessorConfig::default_for(&tiny_vis());
        let (w, h) = (8usize, 8usize);
        let f0 = vec![0u8; w * h * 3]; // maps to -1.0
        let f1 = vec![255u8; w * h * 3]; // maps to +1.0
        let f2 = vec![127u8; w * h * 3];
        let (patches, grid) = patchify_video_rgb(&[&f0, &f1, &f2], w, h, &cfg).unwrap();
        // 3 frames -> padded to 4 -> grid_t = 2, grid_h = 2, grid_w = 2.
        assert_eq!(grid, GridThw { t: 2, h: 2, w: 2 });
        let patch_dim = 3 * 2 * 4 * 4;
        assert_eq!(patches.len(), 8 * patch_dim);
        // Group 0 patch 0 channel 0: first 16 values from f0 (-1.0), next 16 from f1 (+1.0).
        for i in 0..16 {
            assert!((patches[i] - (-1.0)).abs() < 1e-6);
            assert!((patches[16 + i] - 1.0).abs() < 1e-6);
        }
        // Group 1 patch 0 channel 0: both temporal halves come from repeated f2.
        let g1 = 4 * patch_dim;
        for i in 0..16 {
            assert!((patches[g1 + i] - patches[g1 + 16 + i]).abs() < 1e-6);
        }
    }
}

//! Pure-Rust image decoding and Qwen4 vision preprocessing: `smart_resize`,
//! antialiased bicubic resampling (matching PyTorch/PIL `BICUBIC` with `antialias=True`),
//! normalization, and 2x2 merge-grouped Conv3D patchification.

use crate::error::ModelError;
use crate::qwen4::config::Qwen4VisionConfig;
use dluth_kernels::vision::GridThw;
use image::{ImageReader, Limits};
use serde::Deserialize;
use std::io::Cursor;
use std::path::Path;

/// Maximum encoded image byte length accepted from disk or memory (32 MiB).
pub const MAX_ENCODED_IMAGE_BYTES: usize = 32 * 1024 * 1024;
/// Maximum decoded image dimension on either axis (prevents decompression bombs).
pub const MAX_DECODE_DIM: u32 = 16_384;
/// Maximum buffer allocation allowed inside the image decoder (256 MiB).
pub const MAX_DECODE_ALLOC_BYTES: u64 = 256 * 1024 * 1024;
/// Default maximum pixels when `preprocessor_config.json` is absent (~2048 x 2048).
pub const DEFAULT_MAX_IMAGE_PIXELS: usize = 4_194_304;
/// Maximum aspect ratio accepted by Qwen `smart_resize`.
const MAX_ASPECT_RATIO: f64 = 200.0;

/// Image preprocessing parameters parsed from `preprocessor_config.json`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen4ImagePreprocessorConfig {
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub merge_size: usize,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f32,
}

impl Qwen4ImagePreprocessorConfig {
    /// Default preprocessing parameters for a vision config when `preprocessor_config.json`
    /// is absent (for example in tiny test fixtures).
    pub fn default_for(vis: &Qwen4VisionConfig) -> Self {
        let factor = vis.patch_size * vis.spatial_merge_size;
        let min_pixels = (factor * factor).max(16);
        let max_pixels = DEFAULT_MAX_IMAGE_PIXELS.max(min_pixels);
        Self {
            min_pixels,
            max_pixels,
            patch_size: vis.patch_size,
            temporal_patch_size: vis.temporal_patch_size,
            merge_size: vis.spatial_merge_size,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
        }
    }

    /// Spatial resize factor (`patch_size * merge_size`).
    pub fn factor(&self) -> usize {
        self.patch_size * self.merge_size
    }

    /// Returns a copy with `max_pixels` capped at `cap` (refused if `cap < factor * factor`).
    pub fn with_max_pixels(mut self, cap: usize) -> Result<Self, ModelError> {
        let min_unit = self.factor() * self.factor();
        if cap < min_unit {
            return Err(ModelError::Unsupported(format!(
                "max_image_pixels {cap} is smaller than one merged patch ({min_unit} pixels)"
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
struct RawPreprocessorConfig {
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
    do_resize: Option<bool>,
    #[serde(default)]
    do_rescale: Option<bool>,
    #[serde(default)]
    do_normalize: Option<bool>,
    #[serde(default)]
    do_convert_rgb: Option<bool>,
}

/// Loads `<dir>/preprocessor_config.json` and validates it against `vis`.
/// When `preprocessor_config.json` does not exist, returns `default_for(vis)`.
pub fn load_image_preprocessor_config(
    dir: &Path,
    vis: &Qwen4VisionConfig,
) -> Result<Qwen4ImagePreprocessorConfig, ModelError> {
    let path = dir.join("preprocessor_config.json");
    if !path.exists() {
        return Ok(Qwen4ImagePreprocessorConfig::default_for(vis));
    }
    let bytes = std::fs::read(&path).map_err(|e| ModelError::io(&path, e))?;
    let raw: RawPreprocessorConfig =
        serde_json::from_slice(&bytes).map_err(|e| ModelError::Format(format!("preprocessor_config.json: {e}")))?;
    let refuse = |msg: String| ModelError::Unsupported(format!("preprocessor_config.json: {msg}"));

    for (name, flag) in [
        ("do_resize", raw.do_resize),
        ("do_rescale", raw.do_rescale),
        ("do_normalize", raw.do_normalize),
        ("do_convert_rgb", raw.do_convert_rgb),
    ] {
        if flag == Some(false) {
            return Err(refuse(format!("{name} is false, only true is supported")));
        }
    }

    let patch_size = raw.patch_size.unwrap_or(vis.patch_size);
    if patch_size != vis.patch_size {
        return Err(refuse(format!(
            "patch_size {patch_size} does not match vision_config.patch_size {}",
            vis.patch_size
        )));
    }
    let temporal_patch_size = raw.temporal_patch_size.unwrap_or(vis.temporal_patch_size);
    if temporal_patch_size != vis.temporal_patch_size {
        return Err(refuse(format!(
            "temporal_patch_size {temporal_patch_size} does not match vision_config.temporal_patch_size {}",
            vis.temporal_patch_size
        )));
    }
    let merge_size = raw.merge_size.unwrap_or(vis.spatial_merge_size);
    if merge_size != vis.spatial_merge_size {
        return Err(refuse(format!(
            "merge_size {merge_size} does not match vision_config.spatial_merge_size {}",
            vis.spatial_merge_size
        )));
    }

    let factor = patch_size * merge_size;
    let defaults = Qwen4ImagePreprocessorConfig::default_for(vis);
    let min_pixels = raw.min_pixels.or_else(|| raw.size.as_ref().and_then(|s| s.shortest_edge)).unwrap_or(65_536);
    let max_pixels = raw.max_pixels.or_else(|| raw.size.as_ref().and_then(|s| s.longest_edge)).unwrap_or(16_777_216);
    if min_pixels == 0 || max_pixels < min_pixels || max_pixels < factor * factor {
        return Err(refuse(format!(
            "invalid pixel bounds min_pixels={min_pixels}, max_pixels={max_pixels} for factor {factor}"
        )));
    }

    let parse_rgb =
        |name: &str, v: Option<Vec<f32>>, default: [f32; 3], positive: bool| -> Result<[f32; 3], ModelError> {
            let Some(vals) = v else { return Ok(default) };
            if vals.len() != 3 {
                return Err(refuse(format!("{name} must have 3 channels, got {}", vals.len())));
            }
            for &x in &vals {
                if !x.is_finite() || (positive && x <= 0.0) {
                    return Err(refuse(format!("{name} contains invalid value {x}")));
                }
            }
            Ok([vals[0], vals[1], vals[2]])
        };
    let image_mean = parse_rgb("image_mean", raw.image_mean, defaults.image_mean, false)?;
    let image_std = parse_rgb("image_std", raw.image_std, defaults.image_std, true)?;
    let rescale_factor = raw.rescale_factor.unwrap_or(defaults.rescale_factor);
    if !rescale_factor.is_finite() || rescale_factor <= 0.0 {
        return Err(refuse(format!("rescale_factor must be finite and positive, got {rescale_factor}")));
    }

    Ok(Qwen4ImagePreprocessorConfig {
        min_pixels,
        max_pixels,
        patch_size,
        temporal_patch_size,
        merge_size,
        image_mean,
        image_std,
        rescale_factor,
    })
}

/// Computes `(resized_height, resized_width)` divisible by `factor`, with total pixels in
/// `[min_pixels, max_pixels]`, preserving aspect ratio. Matches HuggingFace Qwen2VL/Qwen4
/// `smart_resize` bit-for-bit (including round-half-to-even).
pub fn smart_resize(
    height: usize,
    width: usize,
    factor: usize,
    min_pixels: usize,
    max_pixels: usize,
) -> Result<(usize, usize), ModelError> {
    if height == 0 || width == 0 {
        return Err(ModelError::Format(format!("image dimensions must be positive, got {width}x{height}")));
    }
    if factor == 0 || min_pixels == 0 || max_pixels < min_pixels || max_pixels < factor.saturating_mul(factor) {
        return Err(ModelError::Format(format!(
            "invalid smart_resize parameters: factor={factor}, min_pixels={min_pixels}, max_pixels={max_pixels}"
        )));
    }
    let ratio = height.max(width) as f64 / height.min(width) as f64;
    if ratio > MAX_ASPECT_RATIO {
        return Err(ModelError::Format(format!(
            "image aspect ratio {ratio:.1} exceeds maximum allowed ({MAX_ASPECT_RATIO:.0})"
        )));
    }
    let f = factor as f64;
    let mut h_bar = ((height as f64 / f).round_ties_even() as usize) * factor;
    let mut w_bar = ((width as f64 / f).round_ties_even() as usize) * factor;
    let area = h_bar.saturating_mul(w_bar);
    if area > max_pixels {
        let beta = ((height as f64 * width as f64) / max_pixels as f64).sqrt();
        h_bar = factor.max((height as f64 / beta / f).floor() as usize * factor);
        w_bar = factor.max((width as f64 / beta / f).floor() as usize * factor);
    } else if area < min_pixels {
        let beta = (min_pixels as f64 / (height as f64 * width as f64)).sqrt();
        h_bar = (height as f64 * beta / f).ceil() as usize * factor;
        w_bar = (width as f64 * beta / f).ceil() as usize * factor;
    }
    Ok((h_bar, w_bar))
}

#[inline]
fn keys_cubic(x: f64) -> f64 {
    let x = x.abs();
    const A: f64 = -0.5;
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

struct TapRow {
    xmin: usize,
    weights: Vec<f64>,
}

fn bicubic_1d_weights(src_len: usize, dst_len: usize) -> Vec<TapRow> {
    let scale = src_len as f64 / dst_len as f64;
    let support = if scale > 1.0 { 2.0 * scale } else { 2.0 };
    let invscale = if scale > 1.0 { 1.0 / scale } else { 1.0 };
    let mut rows = Vec::with_capacity(dst_len);
    for dst in 0..dst_len {
        let center = (dst as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5).floor() as isize).max(0) as usize;
        let xmax = ((center + support + 0.5).floor() as isize).min(src_len as isize) as usize;
        let mut weights = Vec::with_capacity(xmax.saturating_sub(xmin));
        let mut sum = 0.0f64;
        for k in xmin..xmax {
            let w = keys_cubic((k as f64 + 0.5 - center) * invscale);
            sum += w;
            weights.push(w);
        }
        if sum != 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        }
        rows.push(TapRow { xmin, weights });
    }
    rows
}

#[inline]
fn clamp_u8(v: f64) -> u8 {
    v.clamp(0.0, 255.0).round_ties_even() as u8
}

/// Resizes an interleaved RGB8 buffer (`[src_h, src_w, 3]`) to `[dst_h, dst_w, 3]` using
/// separable antialiased bicubic (`a = -0.5`, `align_corners = false`), matching PIL and
/// PyTorch `F.interpolate(..., mode="bicubic", align_corners=False, antialias=True)`.
pub fn resize_rgb_bicubic(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Result<Vec<u8>, ModelError> {
    let expected = src_h
        .checked_mul(src_w)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ModelError::Capacity("source image byte count overflows".into()))?;
    if rgb.len() != expected {
        return Err(ModelError::Format(format!(
            "RGB buffer has {} bytes, expected {expected} for {src_w}x{src_h}x3",
            rgb.len()
        )));
    }
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Err(ModelError::Format("resize dimensions must be positive".into()));
    }
    if src_w == dst_w && src_h == dst_h {
        let mut out = Vec::new();
        out.try_reserve_exact(rgb.len())
            .map_err(|_| ModelError::Capacity(format!("out of memory copying image ({} bytes)", rgb.len())))?;
        out.extend_from_slice(rgb);
        return Ok(out);
    }

    let tmp_len = src_h
        .checked_mul(dst_w)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ModelError::Capacity("intermediate resize buffer size overflows".into()))?;
    let mut tmp = Vec::new();
    tmp.try_reserve_exact(tmp_len)
        .map_err(|_| ModelError::Capacity(format!("out of memory allocating resize buffer ({tmp_len} bytes)")))?;
    tmp.resize(tmp_len, 0u8);

    // Pass 1: horizontal resample (src_h x src_w -> src_h x dst_w).
    let wx = bicubic_1d_weights(src_w, dst_w);
    for y in 0..src_h {
        let src_row = &rgb[y * src_w * 3..(y + 1) * src_w * 3];
        let dst_row = &mut tmp[y * dst_w * 3..(y + 1) * dst_w * 3];
        for (ox, tap) in wx.iter().enumerate() {
            let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
            for (i, &w) in tap.weights.iter().enumerate() {
                let p = (tap.xmin + i) * 3;
                r += src_row[p] as f64 * w;
                g += src_row[p + 1] as f64 * w;
                b += src_row[p + 2] as f64 * w;
            }
            dst_row[ox * 3] = clamp_u8(r);
            dst_row[ox * 3 + 1] = clamp_u8(g);
            dst_row[ox * 3 + 2] = clamp_u8(b);
        }
    }

    let out_len = dst_h
        .checked_mul(dst_w)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ModelError::Capacity("output resize buffer size overflows".into()))?;
    let mut out = Vec::new();
    out.try_reserve_exact(out_len)
        .map_err(|_| ModelError::Capacity(format!("out of memory allocating resized image ({out_len} bytes)")))?;
    out.resize(out_len, 0u8);

    // Pass 2: vertical resample (src_h x dst_w -> dst_h x dst_w).
    let wy = bicubic_1d_weights(src_h, dst_h);
    let row_stride = dst_w * 3;
    for (oy, tap) in wy.iter().enumerate() {
        let dst_row = &mut out[oy * row_stride..(oy + 1) * row_stride];
        for ox in 0..dst_w {
            let (mut r, mut g, mut b) = (0.0f64, 0.0f64, 0.0f64);
            let col = ox * 3;
            for (i, &w) in tap.weights.iter().enumerate() {
                let base = (tap.xmin + i) * row_stride + col;
                r += tmp[base] as f64 * w;
                g += tmp[base + 1] as f64 * w;
                b += tmp[base + 2] as f64 * w;
            }
            dst_row[col] = clamp_u8(r);
            dst_row[col + 1] = clamp_u8(g);
            dst_row[col + 2] = clamp_u8(b);
        }
    }
    Ok(out)
}

/// Preprocessed image ready for `Qwen4Vision::encode` and `Qwen4::feed_multimodal`.
#[derive(Clone, Debug)]
pub struct PreprocessedImage {
    /// Flattened `[grid.h * grid.w, 3 * temporal_patch_size * patch_size * patch_size]` patches
    /// in Qwen's 2x2 spatial-merge-grouped patch order.
    pub patches: Vec<f32>,
    /// `(1, grid_h, grid_w)` grid dimensions in unmerged patches.
    pub grid: GridThw,
    /// Number of merged visual tokens (`(grid.h / merge) * (grid.w / merge)`).
    pub num_tokens: usize,
}

/// Normalizes and patchifies an already-resized RGB8 buffer (`height` and `width` divisible
/// by `patch_size * merge_size`) into Qwen4's exact `[N_patches, C * T_p * P * P]` layout.
pub fn patchify_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &Qwen4ImagePreprocessorConfig,
) -> Result<PreprocessedImage, ModelError> {
    let expected = height
        .checked_mul(width)
        .and_then(|n| n.checked_mul(3))
        .ok_or_else(|| ModelError::Capacity("resized image byte count overflows".into()))?;
    if rgb.len() != expected {
        return Err(ModelError::Format(format!(
            "RGB buffer has {} bytes, expected {expected} for {width}x{height}x3",
            rgb.len()
        )));
    }
    let factor = cfg.factor();
    if height == 0 || width == 0 || !height.is_multiple_of(factor) || !width.is_multiple_of(factor) {
        return Err(ModelError::Format(format!(
            "image dimensions {width}x{height} must be positive multiples of {factor}"
        )));
    }
    let p = cfg.patch_size;
    let m = cfg.merge_size;
    let tp = cfg.temporal_patch_size;
    let grid_h = height / p;
    let grid_w = width / p;
    let blocks_h = grid_h / m;
    let blocks_w = grid_w / m;
    let num_patches = grid_h * grid_w;
    let patch_dim = 3 * tp * p * p;
    let total_floats =
        num_patches.checked_mul(patch_dim).ok_or_else(|| ModelError::Capacity("patch tensor size overflows".into()))?;
    let mut patches = Vec::new();
    patches
        .try_reserve_exact(total_floats)
        .map_err(|_| ModelError::Capacity(format!("out of memory allocating {} patch floats", total_floats)))?;

    // Outer order: [grid_h/m, grid_w/m, m_h, m_w]
    // Inner layout: [channel (3), temporal_patch_size, patch_h, patch_w]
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
                        // Compute one spatial patch plane and repeat it `tp` times along temporal axis.
                        let start = patches.len();
                        for py in 0..p {
                            let row = (y0 + py) * width;
                            for px in 0..p {
                                let px_val = rgb[(row + x0 + px) * 3 + c] as f32;
                                patches.push((px_val * scale - mean) * inv_std);
                            }
                        }
                        for _ in 1..tp {
                            patches.extend_from_within(start..start + p * p);
                        }
                    }
                }
            }
        }
    }

    let grid = GridThw { t: 1, h: grid_h, w: grid_w };
    let num_tokens = blocks_h * blocks_w;
    Ok(PreprocessedImage { patches, grid, num_tokens })
}

/// Runs `smart_resize` + bicubic resampling + normalization + patchification on raw RGB8 pixels.
pub fn preprocess_rgb(
    rgb: &[u8],
    width: usize,
    height: usize,
    cfg: &Qwen4ImagePreprocessorConfig,
) -> Result<PreprocessedImage, ModelError> {
    let (dst_h, dst_w) = smart_resize(height, width, cfg.factor(), cfg.min_pixels, cfg.max_pixels)?;
    let resized = resize_rgb_bicubic(rgb, width, height, dst_w, dst_h)?;
    patchify_rgb(&resized, dst_w, dst_h, cfg)
}

/// Decodes encoded image bytes (PNG, JPEG, WebP, GIF, BMP) into packed RGB8 pixels with
/// strict dimension and allocation limits.
pub(crate) fn decode_rgb_image(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), ModelError> {
    if bytes.is_empty() {
        return Err(ModelError::Format("image data is empty".into()));
    }
    if bytes.len() > MAX_ENCODED_IMAGE_BYTES {
        return Err(ModelError::Capacity(format!(
            "encoded image is {} bytes, exceeding limit of {MAX_ENCODED_IMAGE_BYTES} bytes",
            bytes.len()
        )));
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .map_err(|e| ModelError::Format(format!("cannot detect image format: {e}")))?;
    if reader.format().is_none() {
        return Err(ModelError::Format("unrecognized image format (expected PNG, JPEG, WebP, GIF or BMP)".into()));
    }
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DECODE_DIM);
    limits.max_image_height = Some(MAX_DECODE_DIM);
    limits.max_alloc = Some(MAX_DECODE_ALLOC_BYTES);
    reader.limits(limits);
    let img = reader.decode().map_err(|e| ModelError::Format(format!("failed to decode image: {e}")))?.into_rgb8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    Ok((img.into_raw(), w, h))
}

/// Decodes encoded image bytes (PNG, JPEG, WebP, GIF, BMP) with strict resource limits and
/// preprocesses them into Qwen4 patches.
pub fn preprocess_image_bytes(
    bytes: &[u8],
    cfg: &Qwen4ImagePreprocessorConfig,
) -> Result<PreprocessedImage, ModelError> {
    let (rgb, w, h) = decode_rgb_image(bytes)?;
    preprocess_rgb(&rgb, w, h, cfg)
}

/// Reads and preprocesses an image file from disk.
pub fn preprocess_image_file(path: &Path, cfg: &Qwen4ImagePreprocessorConfig) -> Result<PreprocessedImage, ModelError> {
    let meta = std::fs::metadata(path).map_err(|e| ModelError::io(path, e))?;
    if meta.len() > MAX_ENCODED_IMAGE_BYTES as u64 {
        return Err(ModelError::Capacity(format!(
            "{}: file is {} bytes, exceeding limit of {MAX_ENCODED_IMAGE_BYTES} bytes",
            path.display(),
            meta.len()
        )));
    }
    let bytes = std::fs::read(path).map_err(|e| ModelError::io(path, e))?;
    preprocess_image_bytes(&bytes, cfg).map_err(|e| match e {
        ModelError::Format(msg) => ModelError::Format(format!("{}: {msg}", path.display())),
        ModelError::Capacity(msg) => ModelError::Capacity(format!("{}: {msg}", path.display())),
        other => other,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_resize_enforces_factor_bounds_and_aspect_ratio() {
        // Real Qwen4 defaults: factor=32, min=65536, max=16777216.
        // 1920x1080 -> already in bounds, rounds to multiples of 32: 1088x1920.
        assert_eq!(smart_resize(1080, 1920, 32, 65_536, 16_777_216).unwrap(), (1088, 1920));
        // Tiny 16x16 upscaled to meet min_pixels=65536 -> 256x256.
        assert_eq!(smart_resize(16, 16, 32, 65_536, 16_777_216).unwrap(), (256, 256));
        // Oversized 6000x4000 capped to max_pixels=4_194_304 -> beta=sqrt(24e6/4194304)=2.392 -> 2496x1664.
        let (h, w) = smart_resize(4000, 6000, 32, 65_536, 4_194_304).unwrap();
        assert!(h % 32 == 0 && w % 32 == 0 && h * w <= 4_194_304, "got {h}x{w}");
        assert_eq!((h, w), (1664, 2496));
        // Round-half-to-even check: 48 / 32 = 1.5 -> rounds to 2 -> 64 (not 32).
        assert_eq!(smart_resize(48, 80, 32, 32 * 32, 16_777_216).unwrap(), (64, 64));
        // Extreme aspect ratio > 200 refused.
        assert!(matches!(smart_resize(10, 2001, 32, 65_536, 16_777_216), Err(ModelError::Format(_))));
        // Zero dimensions refused.
        assert!(matches!(smart_resize(0, 64, 32, 65_536, 16_777_216), Err(ModelError::Format(_))));
    }

    #[test]
    fn patchify_follows_merge_group_and_temporal_duplication_layout() {
        let cfg = Qwen4ImagePreprocessorConfig {
            min_pixels: 64,
            max_pixels: 4096,
            patch_size: 2,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
        };
        // 4x8 image -> grid_h=2, grid_w=4 -> 1x2 merge blocks -> 8 patches, 2 merged tokens.
        // Encode unique value per pixel so we verify exact patch order and channel layout.
        let (w, h) = (8usize, 4usize);
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let idx = (y * w + x) * 3;
                rgb[idx] = (y * 16 + x) as u8;
                rgb[idx + 1] = 128;
                rgb[idx + 2] = 255;
            }
        }
        let prep = patchify_rgb(&rgb, w, h, &cfg).unwrap();
        assert_eq!(prep.grid, GridThw { t: 1, h: 2, w: 4 });
        assert_eq!(prep.num_tokens, 2);
        let patch_dim = 3 * 2 * 2 * 2;
        assert_eq!(prep.patches.len(), 8 * patch_dim);
        // Patch 0: bh=0, bw=0, mh=0, mw=0 -> pixels (y=0..2, x=0..2)
        // Patch 1: bh=0, bw=0, mh=0, mw=1 -> pixels (y=0..2, x=2..4)
        // Patch 2: bh=0, bw=0, mh=1, mw=0 -> pixels (y=2..4, x=0..2)
        // Patch 4: bh=0, bw=1, mh=0, mw=0 -> pixels (y=0..2, x=4..6)
        let norm = |v: u8| (v as f32 / 255.0 - 0.5) / 0.5;
        // Patch 2, channel 0, tp=0 & tp=1, py=0, px=0 -> pixel (y=2, x=0) -> R = 32.
        let p2 = &prep.patches[2 * patch_dim..3 * patch_dim];
        assert!((p2[0] - norm(32)).abs() < 1e-6);
        assert!((p2[4] - norm(32)).abs() < 1e-6, "temporal_patch_size=2 must duplicate the patch plane");
        // Channel 2 (B=255 -> norm=1.0) starts at offset 2 * (2 * 4) = 16.
        assert!((p2[16] - 1.0).abs() < 1e-6);
        // Patch 4 (second merge block, top-left): pixel (y=0, x=4) -> R = 4.
        let p4 = &prep.patches[4 * patch_dim..5 * patch_dim];
        assert!((p4[0] - norm(4)).abs() < 1e-6);
    }

    #[test]
    fn decodes_in_memory_png_and_refuses_garbage_bytes() {
        let cfg = Qwen4ImagePreprocessorConfig {
            min_pixels: 64,
            max_pixels: 1024,
            patch_size: 4,
            temporal_patch_size: 2,
            merge_size: 2,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
        };
        let img = image::RgbImage::from_fn(10, 14, |x, y| image::Rgb([(x * 20) as u8, (y * 15) as u8, 128]));
        let mut png_bytes = Vec::new();
        img.write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png).unwrap();
        let prep = preprocess_image_bytes(&png_bytes, &cfg).unwrap();
        assert_eq!(prep.grid, GridThw { t: 1, h: 4, w: 2 });
        assert_eq!(prep.num_tokens, 2);

        // Garbage bytes refused.
        assert!(matches!(preprocess_image_bytes(b"not an image", &cfg), Err(ModelError::Format(_))));
        // Empty bytes refused.
        assert!(matches!(preprocess_image_bytes(&[], &cfg), Err(ModelError::Format(_))));
    }
}

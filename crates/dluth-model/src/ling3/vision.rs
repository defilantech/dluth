//! CPU reference implementation of the Ling-3.3-flash vision encoder (`model.visual.*` +
//! `linear_proj.{0,2}.*`), image/video preprocessor loader, and 3D interleaved video mRoPE.
//!
//! Ling-3.3-flash uses the 27-layer `qwen3_moe_vit` backbone (`disable_merger_proj = true`)
//! followed by a 2-layer BF16 `linear_proj` MLP (`[text_hidden, 4608] -> exact GELU ->
//! [text_hidden, text_hidden]`), sharing the core ViT reference in `dluth_kernels::vision`.

use crate::error::ModelError;
use crate::ling3::config::{validate_vision_weights, Ling3Config, Ling3VisionConfig};
use crate::qwen4::config::Qwen4VisionConfig;
use crate::qwen4::image::Qwen4ImagePreprocessorConfig;
use crate::qwen4::video::Qwen4VideoPreprocessorConfig;
use crate::qwen4::vision::VisionEncoder;
use crate::weights::Weights;
use dluth_core::bf16_to_f32;
use dluth_kernels::vision::{self, BlockWeights, GridThw};
use serde::Deserialize;
use std::path::Path;

/// 3D multimodal RoPE position `(temporal, height, width)` for one token.
pub type Ling3RopePos = [u32; 3];

struct OwnedBlock {
    norm1_weight: Vec<f32>,
    norm1_bias: Vec<f32>,
    qkv_weight: Vec<f32>,
    qkv_bias: Vec<f32>,
    proj_weight: Vec<f32>,
    proj_bias: Vec<f32>,
    norm2_weight: Vec<f32>,
    norm2_bias: Vec<f32>,
    fc1_weight: Vec<f32>,
    fc1_bias: Vec<f32>,
    fc2_weight: Vec<f32>,
    fc2_bias: Vec<f32>,
}

impl OwnedBlock {
    fn as_ref(&self) -> BlockWeights<'_> {
        BlockWeights {
            norm1_weight: &self.norm1_weight,
            norm1_bias: &self.norm1_bias,
            qkv_weight: &self.qkv_weight,
            qkv_bias: &self.qkv_bias,
            proj_weight: &self.proj_weight,
            proj_bias: &self.proj_bias,
            norm2_weight: &self.norm2_weight,
            norm2_bias: &self.norm2_bias,
            fc1_weight: &self.fc1_weight,
            fc1_bias: &self.fc1_bias,
            fc2_weight: &self.fc2_weight,
            fc2_bias: &self.fc2_bias,
        }
    }
}

/// Loaded CPU Ling-3.3 vision encoder (`model.visual.*` + `linear_proj.*`).
pub struct Ling3Vision {
    cfg: Ling3VisionConfig,
    qwen4_cfg: Qwen4VisionConfig,
    text_hidden_size: usize,
    patch_embed_weight: Vec<f32>,
    patch_embed_bias: Vec<f32>,
    pos_embed: Vec<f32>,
    blocks: Vec<OwnedBlock>,
    merger_norm_weight: Vec<f32>,
    merger_norm_bias: Vec<f32>,
    proj0_weight: Vec<f32>,
    proj0_bias: Vec<f32>,
    proj2_weight: Vec<f32>,
    proj2_bias: Vec<f32>,
}

fn widen_bf16(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let bytes = w.bytes(name)?;
    if !bytes.len().is_multiple_of(2) {
        return Err(ModelError::Format(format!("{name}: odd BF16 byte length {}", bytes.len())));
    }
    let count = bytes.len() / 2;
    let mut out = Vec::new();
    out.try_reserve_exact(count).map_err(|_| {
        ModelError::Capacity(format!("out of memory allocating vision tensor {name} ({} bytes)", count * 4))
    })?;
    for &pair in bytes.as_chunks::<2>().0 {
        out.push(bf16_to_f32(u16::from_le_bytes(pair)));
    }
    Ok(out)
}

impl Ling3Vision {
    /// Validates and loads `model.visual.*` and `linear_proj.{0,2}.*` BF16 tensors.
    pub fn load(cfg: &Ling3Config, weights: &Weights) -> Result<Self, ModelError> {
        let Some(v) = cfg.vision else {
            return Err(ModelError::Unsupported("Ling-3.3 checkpoint has no vision_config".into()));
        };
        validate_vision_weights(weights, cfg)?;
        let vis = "model.visual";
        let patch_embed_weight = widen_bf16(weights, &format!("{vis}.patch_embed.proj.weight"))?;
        let patch_embed_bias = widen_bf16(weights, &format!("{vis}.patch_embed.proj.bias"))?;
        let pos_embed = widen_bf16(weights, &format!("{vis}.pos_embed.weight"))?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(v.depth)
            .map_err(|_| ModelError::Capacity(format!("out of memory allocating {} vision blocks", v.depth)))?;
        for blk in 0..v.depth {
            let p = format!("{vis}.blocks.{blk}");
            blocks.push(OwnedBlock {
                norm1_weight: widen_bf16(weights, &format!("{p}.norm1.weight"))?,
                norm1_bias: widen_bf16(weights, &format!("{p}.norm1.bias"))?,
                qkv_weight: widen_bf16(weights, &format!("{p}.attn.qkv.weight"))?,
                qkv_bias: widen_bf16(weights, &format!("{p}.attn.qkv.bias"))?,
                proj_weight: widen_bf16(weights, &format!("{p}.attn.proj.weight"))?,
                proj_bias: widen_bf16(weights, &format!("{p}.attn.proj.bias"))?,
                norm2_weight: widen_bf16(weights, &format!("{p}.norm2.weight"))?,
                norm2_bias: widen_bf16(weights, &format!("{p}.norm2.bias"))?,
                fc1_weight: widen_bf16(weights, &format!("{p}.mlp.linear_fc1.weight"))?,
                fc1_bias: widen_bf16(weights, &format!("{p}.mlp.linear_fc1.bias"))?,
                fc2_weight: widen_bf16(weights, &format!("{p}.mlp.linear_fc2.weight"))?,
                fc2_bias: widen_bf16(weights, &format!("{p}.mlp.linear_fc2.bias"))?,
            });
        }
        let merger_norm_weight = widen_bf16(weights, &format!("{vis}.merger.norm.weight"))?;
        let merger_norm_bias = widen_bf16(weights, &format!("{vis}.merger.norm.bias"))?;
        let proj0_weight = widen_bf16(weights, "linear_proj.0.weight")?;
        let proj0_bias = widen_bf16(weights, "linear_proj.0.bias")?;
        let proj2_weight = widen_bf16(weights, "linear_proj.2.weight")?;
        let proj2_bias = widen_bf16(weights, "linear_proj.2.bias")?;

        let qwen4_cfg = Qwen4VisionConfig {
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
        Ok(Self {
            cfg: v,
            qwen4_cfg,
            text_hidden_size: cfg.hidden_size,
            patch_embed_weight,
            patch_embed_bias,
            pos_embed,
            blocks,
            merger_norm_weight,
            merger_norm_bias,
            proj0_weight,
            proj0_bias,
            proj2_weight,
            proj2_bias,
        })
    }

    pub fn config(&self) -> Ling3VisionConfig {
        self.cfg
    }

    pub fn text_hidden_size(&self) -> usize {
        self.text_hidden_size
    }

    /// Encodes packed visual patches into `[total_merged_tokens, text_hidden_size]` embeddings.
    pub fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError> {
        if grids.is_empty() {
            return Err(ModelError::Format("vision encode requires at least one grid".into()));
        }
        let kcfg = vision::Config {
            depth: self.cfg.depth,
            hidden_size: self.cfg.hidden_size,
            num_heads: self.cfg.num_heads,
            intermediate_size: self.cfg.intermediate_size,
            in_channels: self.cfg.in_channels,
            patch_size: self.cfg.patch_size,
            temporal_patch_size: self.cfg.temporal_patch_size,
            spatial_merge_size: self.cfg.spatial_merge_size,
            out_hidden_size: self.text_hidden_size,
            num_position_embeddings: self.cfg.num_position_embeddings,
            rope_theta: 10_000.0,
            eps: 1e-6,
        };
        let merge = self.cfg.spatial_merge_size;
        let mut total_patches = 0usize;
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
            total_patches = total_patches
                .checked_add(p)
                .ok_or_else(|| ModelError::Format("total vision patch count overflows".into()))?;
        }
        let expected = total_patches
            .checked_mul(kcfg.patch_dim())
            .ok_or_else(|| ModelError::Format("vision patch float count overflows".into()))?;
        if patches.len() != expected {
            return Err(ModelError::Format(format!(
                "vision patches has {} floats, expected {expected} ({total_patches} patches x {})",
                patches.len(),
                kcfg.patch_dim()
            )));
        }
        let block_refs: Vec<BlockWeights<'_>> = self.blocks.iter().map(OwnedBlock::as_ref).collect();
        let w = vision::Weights {
            patch_embed_weight: &self.patch_embed_weight,
            patch_embed_bias: &self.patch_embed_bias,
            pos_embed: &self.pos_embed,
            blocks: &block_refs,
            merger_norm_weight: &self.merger_norm_weight,
            merger_norm_bias: &self.merger_norm_bias,
            merger_fc1_weight: &self.proj0_weight,
            merger_fc1_bias: &self.proj0_bias,
            merger_fc2_weight: &self.proj2_weight,
            merger_fc2_bias: &self.proj2_bias,
        };
        Ok(vision::encode(&kcfg, &w, patches, grids))
    }
}

impl VisionEncoder for Ling3Vision {
    fn config(&self) -> Qwen4VisionConfig {
        self.qwen4_cfg
    }

    fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError> {
        Ling3Vision::encode(self, patches, grids)
    }
}

#[derive(Deserialize)]
struct RawBailingPreprocessor {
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
    image_mean: Option<[f32; 3]>,
    #[serde(default)]
    image_std: Option<[f32; 3]>,
}

const CLIP_MEAN: [f32; 3] = [0.481_454_66, 0.457_827_5, 0.408_210_73];
const CLIP_STD: [f32; 3] = [0.268_629_54, 0.261_302_6, 0.275_777_1];

/// Loads `preprocessor_config.json` (falling back to `vision_config` + CLIP defaults when absent)
/// into Dluth's pure-Rust image preprocessor config.
pub fn load_ling3_image_preprocessor(
    dir: &Path,
    vision: Ling3VisionConfig,
    max_image_pixels: usize,
) -> Result<Qwen4ImagePreprocessorConfig, ModelError> {
    let path = dir.join("preprocessor_config.json");
    let raw: RawBailingPreprocessor = if path.exists() {
        let bytes = std::fs::read(&path).map_err(|source| ModelError::Io { path: path.clone(), source })?;
        serde_json::from_slice(&bytes).map_err(|e| ModelError::Format(format!("preprocessor_config.json: {e}")))?
    } else {
        RawBailingPreprocessor {
            min_pixels: None,
            max_pixels: None,
            patch_size: None,
            temporal_patch_size: None,
            merge_size: None,
            image_mean: None,
            image_std: None,
        }
    };
    let patch_size = raw.patch_size.unwrap_or(vision.patch_size);
    let temporal_patch_size = raw.temporal_patch_size.unwrap_or(vision.temporal_patch_size);
    let merge_size = raw.merge_size.unwrap_or(vision.spatial_merge_size);
    if patch_size != vision.patch_size
        || temporal_patch_size != vision.temporal_patch_size
        || merge_size != vision.spatial_merge_size
    {
        return Err(ModelError::Format(format!(
            "preprocessor_config.json patch/merge ({patch_size}/{temporal_patch_size}/{merge_size}) does not match vision_config ({}/{}/{})",
            vision.patch_size, vision.temporal_patch_size, vision.spatial_merge_size
        )));
    }
    let min_pixels = raw.min_pixels.unwrap_or(4096);
    let max_pixels = raw.max_pixels.unwrap_or(4_194_304).min(max_image_pixels.max(min_pixels));
    Ok(Qwen4ImagePreprocessorConfig {
        patch_size,
        temporal_patch_size,
        merge_size,
        min_pixels,
        max_pixels,
        rescale_factor: 1.0 / 255.0,
        image_mean: raw.image_mean.unwrap_or(CLIP_MEAN),
        image_std: raw.image_std.unwrap_or(CLIP_STD),
    })
}

/// Builds a video preprocessor config from `preprocessor_config.json` + `vision_config`.
pub fn load_ling3_video_preprocessor(
    dir: &Path,
    vision: Ling3VisionConfig,
    max_image_pixels: usize,
    max_video_frames: usize,
) -> Result<Qwen4VideoPreprocessorConfig, ModelError> {
    let img = load_ling3_image_preprocessor(dir, vision, max_image_pixels)?;
    Ok(Qwen4VideoPreprocessorConfig {
        patch_size: img.patch_size,
        temporal_patch_size: img.temporal_patch_size,
        merge_size: img.merge_size,
        min_pixels: img.min_pixels,
        max_pixels: img.max_pixels.min(1_048_576),
        rescale_factor: img.rescale_factor,
        image_mean: img.image_mean,
        image_std: img.image_std,
        target_fps: 2.0,
        min_frames: 2,
        max_frames: max_video_frames.max(2),
    })
}

/// Computes the interleaved 3D video/image mRoPE `(cos, sin)` vectors of length `rotary_dim / 2`
/// matching `apply_video_rope` in `modeling_bailing_moe_v3_3.py`.
///
/// For `mrope_section = [s_t, s_h, s_w]` with `2 * (s_t + s_h + s_w) == rotary_dim`:
/// - Leading `hw_len = s_h + s_w` frequency pairs alternate `pos[1]` (height, even `f`) and
///   `pos[2]` (width, odd `f`).
/// - Trailing `s_t` frequency pairs use `pos[0]` (temporal).
///
/// When `pos[0] == pos[1] == pos[2] == p` (plain text), this is bit-identical to 1D RoPE.
pub fn ling3_mrope_cos_sin(
    pos: Ling3RopePos,
    rotary_dim: usize,
    mrope_section: [usize; 3],
    theta: f32,
) -> (Vec<f32>, Vec<f32>) {
    let half = rotary_dim / 2;
    let hw_len = mrope_section[1] + mrope_section[2];
    debug_assert_eq!(mrope_section[0] + hw_len, half);
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for f in 0..half {
        let p = if f < hw_len {
            if f % 2 == 0 {
                pos[1]
            } else {
                pos[2]
            }
        } else {
            pos[0]
        };
        let inv_freq = 1.0f32 / theta.powf((2 * f) as f32 / (rotary_dim as f32));
        let angle = (p as f32) * inv_freq;
        let (s, c) = angle.sin_cos();
        cos.push(c);
        sin.push(s);
    }
    (cos, sin)
}

/// Applies Ling-3.3 interleaved 3D video/image mRoPE (`apply_video_rope` in `modeling_bailing_moe_v3_3.py`)
/// to a single rotary vector `x[0..rotary_dim]` in place.
///
/// For `mrope_section = [s_t, s_h, s_w]` with `2 * (s_t + s_h + s_w) == rotary_dim`:
/// - Leading `hw_len = s_h + s_w` frequency pairs alternate `pos[1]` (height, even `f`) and
///   `pos[2]` (width, odd `f`).
/// - Trailing `s_t` frequency pairs use `pos[0]` (temporal).
///
/// When `pos[0] == pos[1] == pos[2] == p` (plain text), this is bit-identical to 1D interleaved RoPE.
pub fn apply_ling3_mrope_interleaved(x: &mut [f32], pos: Ling3RopePos, mrope_section: [usize; 3], theta: f32) {
    let (cos, sin) = ling3_mrope_cos_sin(pos, x.len(), mrope_section, theta);
    for f in 0..cos.len() {
        let x0 = x[2 * f];
        let x1 = x[2 * f + 1];
        x[2 * f] = x0 * cos[f] - x1 * sin[f];
        x[2 * f + 1] = x1 * cos[f] + x0 * sin[f];
    }
}

/// Computes 3D `(temporal, height, width)` mRoPE coordinates for every token in `tokens`,
/// starting from `start_rope_pos`, returning `(positions, next_rope_pos)`.
///
/// Matches `get_rope_index` in `modeling_bailing_moe_v3_3.py`:
/// - Image spans (`<|image_pad|>`) emit `(t, h, w)` coordinates in `(T, H/merge, W/merge)` order.
/// - Video spans (`<|video_pad|>`) with `use_interleaved_frame_timestamp = true` split each grid's
///   `T` frames into `T` separate `t = 1` visual segments.
pub fn compute_ling3_mrope_positions(
    tokens: &[u32],
    cfg: &Ling3Config,
    image_grids: &[GridThw],
    video_grids: &[GridThw],
    start_rope_pos: usize,
) -> Result<(Vec<Ling3RopePos>, usize), ModelError> {
    let merge = cfg.vision.map_or(2, |v| v.spatial_merge_size);
    let img_tok = cfg.image_token_id;
    let vid_tok = cfg.video_token_id;

    let mut expanded_vid_grids: Vec<GridThw> = Vec::new();
    for &g in video_grids {
        if cfg.use_interleaved_frame_timestamp {
            for _ in 0..g.t {
                expanded_vid_grids.push(GridThw { t: 1, h: g.h, w: g.w });
            }
        } else {
            expanded_vid_grids.push(g);
        }
    }

    let mut positions = Vec::with_capacity(tokens.len());
    let mut cur_pos = start_rope_pos;
    let mut img_idx = 0usize;
    let mut vid_idx = 0usize;
    let mut i = 0usize;

    while i < tokens.len() {
        let tok = tokens[i];
        if Some(tok) == img_tok {
            let g = *image_grids
                .get(img_idx)
                .ok_or_else(|| ModelError::Format(format!("unexpected image span #{img_idx} with no image grid")))?;
            img_idx += 1;
            let (lt, lh, lw) = (g.t, g.h / merge, g.w / merge);
            let span = lt * lh * lw;
            if i + span > tokens.len() || tokens[i..i + span].iter().any(|&t| Some(t) != img_tok) {
                return Err(ModelError::Format(format!(
                    "image span #{img_idx} expected {span} image pad tokens at offset {i}"
                )));
            }
            for tt in 0..lt {
                for hh in 0..lh {
                    for ww in 0..lw {
                        positions.push([(cur_pos + tt) as u32, (cur_pos + hh) as u32, (cur_pos + ww) as u32]);
                    }
                }
            }
            cur_pos += lt.max(lh).max(lw);
            i += span;
        } else if Some(tok) == vid_tok {
            let g = *expanded_vid_grids
                .get(vid_idx)
                .ok_or_else(|| ModelError::Format(format!("unexpected video span #{vid_idx} with no video grid")))?;
            vid_idx += 1;
            let (lt, lh, lw) = (g.t, g.h / merge, g.w / merge);
            let span = lt * lh * lw;
            if i + span > tokens.len() || tokens[i..i + span].iter().any(|&t| Some(t) != vid_tok) {
                return Err(ModelError::Format(format!(
                    "video span #{vid_idx} expected {span} video pad tokens at offset {i}"
                )));
            }
            for tt in 0..lt {
                for hh in 0..lh {
                    for ww in 0..lw {
                        positions.push([(cur_pos + tt) as u32, (cur_pos + hh) as u32, (cur_pos + ww) as u32]);
                    }
                }
            }
            cur_pos += lt.max(lh).max(lw);
            i += span;
        } else {
            positions.push([cur_pos as u32; 3]);
            cur_pos += 1;
            i += 1;
        }
    }

    if img_idx != image_grids.len() {
        return Err(ModelError::Format(format!("unused image grids: consumed {img_idx} of {}", image_grids.len())));
    }
    if vid_idx != expanded_vid_grids.len() {
        return Err(ModelError::Format(format!(
            "unused video grids: consumed {vid_idx} of {}",
            expanded_vid_grids.len()
        )));
    }
    Ok((positions, cur_pos))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ling3::load_config;
    use std::path::PathBuf;

    #[test]
    fn ling3_mrope_matches_1d_for_text_and_interleaves_hw_before_t_for_vision() {
        let mut x1 = vec![0.3, -0.5, 0.7, 0.2, -0.1, 0.9, -0.4, 0.6];
        let mut x2 = x1.clone();
        // Text token: pos = [5, 5, 5] must match plain 1D interleaved RoPE.
        apply_ling3_mrope_interleaved(&mut x1, [5, 5, 5], [1, 1, 2], 10_000.0);
        for f in 0..4 {
            let inv = 1.0f32 / 10_000.0f32.powf((2 * f) as f32 / 8.0);
            let (s, c) = (5.0f32 * inv).sin_cos();
            let (a, b) = (x2[2 * f], x2[2 * f + 1]);
            x2[2 * f] = a * c - b * s;
            x2[2 * f + 1] = b * c + a * s;
        }
        assert_eq!(x1, x2);

        // Vision token: [s_t=1, s_h=1, s_w=2] -> hw_len=3: f=0 uses H, f=1 uses W, f=2 uses H, f=3 uses T.
        let orig = vec![1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0];
        let mut y_h = orig.clone();
        apply_ling3_mrope_interleaved(&mut y_h, [0, 3, 0], [1, 1, 2], 10_000.0);
        assert!(y_h[1].abs() > 1e-2, "f=0 must rotate with H");
        assert!(y_h[3].abs() < 1e-7, "f=1 must ignore H");
        assert!(y_h[5].abs() > 1e-2, "f=2 must rotate with H");
        assert!(y_h[7].abs() < 1e-7, "f=3 must ignore H");

        let mut y_t = orig;
        apply_ling3_mrope_interleaved(&mut y_t, [7, 0, 0], [1, 1, 2], 10_000.0);
        assert!(y_t[1].abs() < 1e-7 && y_t[3].abs() < 1e-7 && y_t[5].abs() < 1e-7);
        assert!(y_t[7].abs() > 1e-3, "f=3 must rotate with T");
    }

    #[test]
    fn ling3_mrope_positions_assign_2d_image_and_interleaved_video_coords() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let mut cfg = load_config(&dir).unwrap();
        cfg.image_token_id = Some(260);
        cfg.video_token_id = Some(261);
        cfg.use_interleaved_frame_timestamp = true;
        // 2 text + 2x2 merged image (grid t=1, h=4, w=4) + 1 text + 2 interleaved 1x2 video frames (t=2, h=2, w=4) + 1 text
        let tokens = vec![10, 11, 260, 260, 260, 260, 12, 261, 261, 13, 261, 261, 14];
        let (pos, next) = compute_ling3_mrope_positions(
            &tokens,
            &cfg,
            &[GridThw { t: 1, h: 4, w: 4 }],
            &[GridThw { t: 2, h: 2, w: 4 }],
            0,
        )
        .unwrap();
        assert_eq!(pos[0], [0, 0, 0]);
        assert_eq!(pos[1], [1, 1, 1]);
        assert_eq!(&pos[2..6], &[[2, 2, 2], [2, 2, 3], [2, 3, 2], [2, 3, 3]]);
        assert_eq!(pos[6], [4, 4, 4]); // advanced by max(1, 2, 2) = 2
        assert_eq!(&pos[7..9], &[[5, 5, 5], [5, 5, 6]]); // frame 0 (1x2)
        assert_eq!(pos[9], [7, 7, 7]); // advanced by max(1, 1, 2) = 2
        assert_eq!(&pos[10..12], &[[8, 8, 8], [8, 8, 9]]); // frame 1 (1x2)
        assert_eq!(pos[12], [10, 10, 10]);
        assert_eq!(next, 11);
    }
}

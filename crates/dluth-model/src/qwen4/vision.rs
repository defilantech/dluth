//! CPU reference implementation of the Qwen4 Vision Transformer (`model.visual.*`).
//!
//! Loads BF16 `model.visual.*` tensors, widens them to `f32`, and delegates the forward pass
//! to `dluth_kernels::vision::encode`.

use crate::error::ModelError;
use crate::qwen4::config::{validate_vision_weights, Qwen4VisionConfig};
use crate::weights::Weights;
use dluth_core::bf16_to_f32;
use dluth_kernels::vision::{self, BlockWeights, GridThw};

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

/// Loaded CPU Qwen4 vision encoder.
pub struct Qwen4Vision {
    cfg: Qwen4VisionConfig,
    patch_embed_weight: Vec<f32>,
    patch_embed_bias: Vec<f32>,
    pos_embed: Vec<f32>,
    blocks: Vec<OwnedBlock>,
    merger_norm_weight: Vec<f32>,
    merger_norm_bias: Vec<f32>,
    merger_fc1_weight: Vec<f32>,
    merger_fc1_bias: Vec<f32>,
    merger_fc2_weight: Vec<f32>,
    merger_fc2_bias: Vec<f32>,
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

impl Qwen4Vision {
    /// Validates and loads `model.visual.*` BF16 tensors from `weights`.
    pub fn load(cfg: Qwen4VisionConfig, weights: &Weights) -> Result<Self, ModelError> {
        validate_vision_weights(&cfg, weights)?;
        let vis = "model.visual";
        let patch_embed_weight = widen_bf16(weights, &format!("{vis}.patch_embed.proj.weight"))?;
        let patch_embed_bias = widen_bf16(weights, &format!("{vis}.patch_embed.proj.bias"))?;
        let pos_embed = widen_bf16(weights, &format!("{vis}.pos_embed.weight"))?;
        let mut blocks = Vec::new();
        blocks
            .try_reserve_exact(cfg.depth)
            .map_err(|_| ModelError::Capacity(format!("out of memory allocating {} vision blocks", cfg.depth)))?;
        for blk in 0..cfg.depth {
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
        let merger_fc1_weight = widen_bf16(weights, &format!("{vis}.merger.linear_fc1.weight"))?;
        let merger_fc1_bias = widen_bf16(weights, &format!("{vis}.merger.linear_fc1.bias"))?;
        let merger_fc2_weight = widen_bf16(weights, &format!("{vis}.merger.linear_fc2.weight"))?;
        let merger_fc2_bias = widen_bf16(weights, &format!("{vis}.merger.linear_fc2.bias"))?;

        Ok(Self {
            cfg,
            patch_embed_weight,
            patch_embed_bias,
            pos_embed,
            blocks,
            merger_norm_weight,
            merger_norm_bias,
            merger_fc1_weight,
            merger_fc1_bias,
            merger_fc2_weight,
            merger_fc2_bias,
        })
    }

    pub fn config(&self) -> Qwen4VisionConfig {
        self.cfg
    }

    /// Encodes packed visual patches into merged `[total_tokens, out_hidden_size]` embeddings.
    pub fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError> {
        if grids.is_empty() {
            return Err(ModelError::Format("vision encode requires at least one grid".into()));
        }
        let kcfg = self.cfg.kernel_config();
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
            merger_fc1_weight: &self.merger_fc1_weight,
            merger_fc1_bias: &self.merger_fc1_bias,
            merger_fc2_weight: &self.merger_fc2_weight,
            merger_fc2_bias: &self.merger_fc2_bias,
        };
        Ok(vision::encode(&kcfg, &w, patches, grids))
    }
}

/// Vision encoder backend used by serving engines (`Qwen4Vision` on CPU, `CudaQwen4Vision` on CUDA).
pub trait VisionEncoder {
    /// Returns the vision model configuration.
    fn config(&self) -> Qwen4VisionConfig;
    /// Encodes packed visual patches into merged `[total_tokens, out_hidden_size]` embeddings.
    fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError>;
}

impl VisionEncoder for Qwen4Vision {
    fn config(&self) -> Qwen4VisionConfig {
        Qwen4Vision::config(self)
    }

    fn encode(&self, patches: &[f32], grids: &[GridThw]) -> Result<Vec<f32>, ModelError> {
        Qwen4Vision::encode(self, patches, grids)
    }
}

/// 3D mRoPE coordinates for a token slice, matching `Qwen4MoeModel::get_rope_index`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RopeIndex {
    /// One `[t, h, w]` coordinate per token.
    pub positions: Vec<[u32; 3]>,
    /// Largest coordinate across all three axes in `positions`.
    pub max_pos: u32,
    /// Total image placeholder tokens matched.
    pub image_tokens: usize,
    /// Total video placeholder tokens matched.
    pub video_tokens: usize,
}

fn validate_grid(g: GridThw, merge: usize, kind: &str) -> Result<(), ModelError> {
    if g.t == 0 || g.h == 0 || g.w == 0 || !g.h.is_multiple_of(merge) || !g.w.is_multiple_of(merge) {
        return Err(ModelError::Format(format!(
            "invalid {kind} grid (t={}, h={}, w={}) for spatial_merge_size {merge}",
            g.t, g.h, g.w
        )));
    }
    Ok(())
}

/// Computes 3D `[t, h, w]` mRoPE coordinates for `tokens`, starting at rope coordinate
/// `start_rope_pos`, matching `Qwen4MoeModel::get_rope_index`.
///
/// Video grids with `t > 1` are split into `t` single-frame grids `(1, h, w)` because Qwen4
/// separates temporal video frames with text timestamp markers.
pub fn compute_rope_index(
    tokens: &[u32],
    vis: &Qwen4VisionConfig,
    image_grids: &[GridThw],
    video_grids: &[GridThw],
    start_rope_pos: u32,
) -> Result<RopeIndex, ModelError> {
    if tokens.is_empty() {
        return Err(ModelError::Format("compute_rope_index requires at least one token".into()));
    }
    let merge = vis.spatial_merge_size;
    if merge == 0 {
        return Err(ModelError::Format("spatial_merge_size must be positive".into()));
    }
    for &g in image_grids {
        validate_grid(g, merge, "image")?;
    }
    let mut split_videos = Vec::new();
    for &g in video_grids {
        validate_grid(g, merge, "video")?;
        split_videos
            .try_reserve(g.t)
            .map_err(|_| ModelError::Capacity(format!("out of memory splitting video grid of {} frames", g.t)))?;
        for _ in 0..g.t {
            split_videos.push(GridThw { t: 1, h: g.h, w: g.w });
        }
    }

    let mut positions = Vec::new();
    positions
        .try_reserve_exact(tokens.len())
        .map_err(|_| ModelError::Capacity(format!("out of memory allocating {} mRoPE coordinates", tokens.len())))?;

    let modality_of = |tok: u32| -> u8 {
        if tok == vis.image_token_id {
            1
        } else if tok == vis.video_token_id {
            2
        } else {
            0
        }
    };

    let mut img_iter = image_grids.iter();
    let mut vid_iter = split_videos.iter();
    let mut current_pos: u64 = start_rope_pos as u64;
    let mut max_pos: u64 = 0;
    let mut image_tokens = 0usize;
    let mut video_tokens = 0usize;

    let mut idx = 0usize;
    while idx < tokens.len() {
        let modality = modality_of(tokens[idx]);
        let start = idx;
        while idx < tokens.len() && modality_of(tokens[idx]) == modality {
            idx += 1;
        }
        let run_len = idx - start;
        if modality == 0 {
            for offset in 0..run_len {
                let p = current_pos + offset as u64;
                let p32 = u32::try_from(p).map_err(|_| ModelError::Capacity("mRoPE position overflows u32".into()))?;
                positions.push([p32, p32, p32]);
                max_pos = max_pos.max(p);
            }
            current_pos += run_len as u64;
        } else {
            let (kind, grid) = if modality == 1 { ("image", img_iter.next()) } else { ("video", vid_iter.next()) };
            let Some(&g) = grid else {
                return Err(ModelError::Format(format!(
                    "prompt has more {kind} placeholder groups than grids provided"
                )));
            };
            let gt = g.t;
            let gh = g.h / merge;
            let gw = g.w / merge;
            let expected = gt
                .checked_mul(gh)
                .and_then(|v| v.checked_mul(gw))
                .ok_or_else(|| ModelError::Format(format!("{kind} grid token count overflows")))?;
            if run_len != expected {
                return Err(ModelError::Format(format!(
                    "{kind} placeholder run has {run_len} tokens, expected {expected} for grid (t={}, h={}, w={}) with merge {merge}",
                    g.t, g.h, g.w
                )));
            }
            for ti in 0..gt {
                let t_p = current_pos + ti as u64;
                let t32 =
                    u32::try_from(t_p).map_err(|_| ModelError::Capacity("mRoPE position overflows u32".into()))?;
                for hi in 0..gh {
                    let h_p = current_pos + hi as u64;
                    let h32 =
                        u32::try_from(h_p).map_err(|_| ModelError::Capacity("mRoPE position overflows u32".into()))?;
                    for wi in 0..gw {
                        let w_p = current_pos + wi as u64;
                        let w32 = u32::try_from(w_p)
                            .map_err(|_| ModelError::Capacity("mRoPE position overflows u32".into()))?;
                        positions.push([t32, h32, w32]);
                        max_pos = max_pos.max(t_p).max(h_p).max(w_p);
                    }
                }
            }
            current_pos += gh.max(gw) as u64;
            if modality == 1 {
                image_tokens += run_len;
            } else {
                video_tokens += run_len;
            }
        }
    }

    if img_iter.next().is_some() {
        return Err(ModelError::Format("unused image grids remain after matching prompt placeholders".into()));
    }
    if vid_iter.next().is_some() {
        return Err(ModelError::Format("unused video grids remain after matching prompt placeholders".into()));
    }

    Ok(RopeIndex { positions, max_pos: max_pos as u32, image_tokens, video_tokens })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_vis_cfg() -> Qwen4VisionConfig {
        Qwen4VisionConfig {
            depth: 2,
            hidden_size: 16,
            num_heads: 4,
            intermediate_size: 32,
            in_channels: 3,
            patch_size: 4,
            temporal_patch_size: 2,
            spatial_merge_size: 2,
            out_hidden_size: 32,
            num_position_embeddings: 16,
            rope_theta: 10_000.0,
            image_token_id: 256,
            video_token_id: 257,
            vision_start_token_id: 258,
            vision_end_token_id: 259,
        }
    }

    #[test]
    fn compute_rope_index_image_and_split_video() {
        let vis = test_vis_cfg();
        // Text (2) + <vs> (1) + 4 image tokens [1, 4, 4] + <ve> (1) +
        // <vs> (1) + 4 video tokens (frame 0) + <ve> (1) +
        // <vs> (1) + 4 video tokens (frame 1) + <ve> (1) + text (1)
        let vs = vis.vision_start_token_id;
        let ve = vis.vision_end_token_id;
        let im = vis.image_token_id;
        let vd = vis.video_token_id;
        let tokens = [10, 11, vs, im, im, im, im, ve, vs, vd, vd, vd, vd, ve, vs, vd, vd, vd, vd, ve, 12];
        let idx =
            compute_rope_index(&tokens, &vis, &[GridThw { t: 1, h: 4, w: 4 }], &[GridThw { t: 2, h: 4, w: 4 }], 0)
                .unwrap();
        assert_eq!(idx.image_tokens, 4);
        assert_eq!(idx.video_tokens, 8);
        // Text [0, 1, 2], image (4 tokens, advance +2 -> pos 3..5), text [5, 6],
        // video frame 0 (4 tokens, advance +2 -> pos 7..9), text [9, 10],
        // video frame 1 (4 tokens, advance +2 -> pos 11..13), text [13, 14].
        assert_eq!(idx.positions[0], [0, 0, 0]);
        assert_eq!(idx.positions[2], [2, 2, 2]);
        assert_eq!(&idx.positions[3..7], &[[3, 3, 3], [3, 3, 4], [3, 4, 3], [3, 4, 4]]);
        assert_eq!(idx.positions[7], [5, 5, 5]);
        assert_eq!(idx.positions[8], [6, 6, 6]);
        assert_eq!(&idx.positions[9..13], &[[7, 7, 7], [7, 7, 8], [7, 8, 7], [7, 8, 8]]);
        assert_eq!(idx.positions[13], [9, 9, 9]);
        assert_eq!(idx.positions[14], [10, 10, 10]);
        assert_eq!(&idx.positions[15..19], &[[11, 11, 11], [11, 11, 12], [11, 12, 11], [11, 12, 12]]);
        assert_eq!(idx.positions[19], [13, 13, 13]);
        assert_eq!(idx.positions[20], [14, 14, 14]);
        assert_eq!(idx.max_pos, 14);
        // delta = 14 + 1 - 21 = -6
        assert_eq!(idx.max_pos as i64 + 1 - tokens.len() as i64, -6);
    }

    #[test]
    fn compute_rope_index_refuses_mismatched_grids_and_placeholders() {
        let vis = test_vis_cfg();
        let im = vis.image_token_id;
        // Wrong placeholder count for grid (expects 4, got 3)
        let err = compute_rope_index(&[1, im, im, im, 2], &vis, &[GridThw { t: 1, h: 4, w: 4 }], &[], 0).unwrap_err();
        assert!(matches!(err, ModelError::Format(_)), "{err:?}");
        // Extra unused grid
        let err = compute_rope_index(&[1, 2], &vis, &[GridThw { t: 1, h: 4, w: 4 }], &[], 0).unwrap_err();
        assert!(matches!(err, ModelError::Format(_)), "{err:?}");
        // Missing grid for placeholder run
        let err = compute_rope_index(&[1, im, im, im, im, 2], &vis, &[], &[], 0).unwrap_err();
        assert!(matches!(err, ModelError::Format(_)), "{err:?}");
    }
}

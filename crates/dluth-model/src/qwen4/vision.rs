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

//! Qwen4 Vision Transformer (ViT) CPU reference kernels: Conv3D patch embedding (as a matrix
//! product), bilinear learned 2D position interpolation, axial 2D RoPE, packed bidirectional
//! multi-head attention over `cu_seqlens`, LayerNorm, GELU, and 2x2 spatial patch merging.
//!
//! Reference: `Qwen4MoeVisionModel` in `transformers/models/qwen4_moe/modeling_qwen4_moe.py`.

use crate::cpu::softmax_inplace;
use crate::hyperconn::matvec;
use std::f32::consts::FRAC_1_SQRT_2;

/// Shape and arithmetic parameters of a Qwen4 vision encoder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub depth: usize,
    pub hidden_size: usize,
    pub num_heads: usize,
    pub intermediate_size: usize,
    pub in_channels: usize,
    pub patch_size: usize,
    pub temporal_patch_size: usize,
    pub spatial_merge_size: usize,
    pub out_hidden_size: usize,
    pub num_position_embeddings: usize,
    pub rope_theta: f32,
    pub eps: f32,
}

impl Config {
    /// Width of one flattened input patch: `in_channels * temporal_patch_size * patch_size^2`.
    pub fn patch_dim(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Dimension of each vision attention head (`hidden_size / num_heads`).
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Side length of the square learned position-embedding grid (`sqrt(num_position_embeddings)`).
    pub fn num_grid_per_side(&self) -> usize {
        self.num_position_embeddings.isqrt()
    }

    /// Number of raw patches merged into one visual token (`spatial_merge_size^2`).
    pub fn spatial_merge_unit(&self) -> usize {
        self.spatial_merge_size * self.spatial_merge_size
    }
}

/// Patch grid shape `(T, H, W)` of one image (`t == 1`) or video (`t >= 1`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GridThw {
    pub t: usize,
    pub h: usize,
    pub w: usize,
}

impl GridThw {
    /// Total raw patches in this grid (`t * h * w`).
    pub fn patches(self) -> usize {
        self.t * self.h * self.w
    }
}

/// Weights of one Qwen4 ViT transformer block, widened to `f32`.
pub struct BlockWeights<'a> {
    /// `[hidden_size]`.
    pub norm1_weight: &'a [f32],
    /// `[hidden_size]`.
    pub norm1_bias: &'a [f32],
    /// `[3 * hidden_size, hidden_size]`.
    pub qkv_weight: &'a [f32],
    /// `[3 * hidden_size]`.
    pub qkv_bias: &'a [f32],
    /// `[hidden_size, hidden_size]`.
    pub proj_weight: &'a [f32],
    /// `[hidden_size]`.
    pub proj_bias: &'a [f32],
    /// `[hidden_size]`.
    pub norm2_weight: &'a [f32],
    /// `[hidden_size]`.
    pub norm2_bias: &'a [f32],
    /// `[intermediate_size, hidden_size]`.
    pub fc1_weight: &'a [f32],
    /// `[intermediate_size]`.
    pub fc1_bias: &'a [f32],
    /// `[hidden_size, intermediate_size]`.
    pub fc2_weight: &'a [f32],
    /// `[hidden_size]`.
    pub fc2_bias: &'a [f32],
}

/// Full weights of a Qwen4 vision encoder, widened to `f32`.
pub struct Weights<'a> {
    /// `[hidden_size, patch_dim]`.
    pub patch_embed_weight: &'a [f32],
    /// `[hidden_size]`.
    pub patch_embed_bias: &'a [f32],
    /// `[num_position_embeddings, hidden_size]`.
    pub pos_embed: &'a [f32],
    /// `depth` blocks in order.
    pub blocks: &'a [BlockWeights<'a>],
    /// `[hidden_size]` (applied before spatial merge; `use_postshuffle_norm = false`).
    pub merger_norm_weight: &'a [f32],
    /// `[hidden_size]`.
    pub merger_norm_bias: &'a [f32],
    /// `[merged_hidden, merged_hidden]` where `merged_hidden = hidden_size * spatial_merge_size^2`.
    pub merger_fc1_weight: &'a [f32],
    /// `[merged_hidden]`.
    pub merger_fc1_bias: &'a [f32],
    /// `[out_hidden_size, merged_hidden]`.
    pub merger_fc2_weight: &'a [f32],
    /// `[out_hidden_size]`.
    pub merger_fc2_bias: &'a [f32],
}

/// Standard LayerNorm: `(x - mean) / sqrt(var + eps) * weight + bias`.
pub fn layernorm_into(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    assert!(
        n > 0 && weight.len() == n && bias.len() == n && out.len() == n,
        "vision::layernorm: lengths x={n}, w={}, b={}, out={}",
        weight.len(),
        bias.len(),
        out.len()
    );
    let mean = x.iter().copied().sum::<f32>() / n as f32;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * weight[i] + bias[i];
    }
}

/// Tanh approximation to GELU, matching PyTorch `F.gelu(..., approximate="tanh")`.
#[inline]
pub fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * (x + 0.044_715 * x * x * x)).tanh())
}

/// Abramowitz & Stegun 7.1.26 error function approximation in f64 (max error < 1.5e-7).
#[inline]
fn erf_f32(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f64 } else { 1.0f64 };
    let ax = (x as f64).abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly =
        (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592) * t;
    (sign * (1.0 - poly * (-ax * ax).exp())) as f32
}

/// Exact GELU (`0.5 * x * (1 + erf(x / sqrt(2)))`), matching PyTorch `nn.GELU()` in the merger.
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf_f32(x * FRAC_1_SQRT_2))
}

/// Two-tap bilinear interpolation along one axis (`align_corners = true`, border clamp).
fn bilinear_axis_taps(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    let denom = size.saturating_sub(1).max(1) as f32;
    let src = (index as f32) * ((side - 1) as f32) / denom;
    let fl = src.floor();
    let fl_i = fl as isize;
    let max_i = (side - 1) as isize;
    let t0 = fl_i.clamp(0, max_i) as usize;
    let t1 = (fl_i + 1).clamp(0, max_i) as usize;
    let w0 = (1.0 - (src - fl).abs()).max(0.0);
    let w1 = (1.0 - (src - fl - 1.0).abs()).max(0.0);
    ([t0, t1], [w0, w1])
}

/// Computes per-patch 4-tap bilinear gather indices and weights into the flattened
/// `[side * side, hidden_size]` `pos_embed` table, ordered in `spatial_merge_size x spatial_merge_size`
/// blocks repeated across each grid's `t` temporal slices.
///
/// Reference: `get_vision_interpolation_indices_and_weights(..., mode="bilinear", align_corners=True)`.
pub fn pos_embed_interpolation(
    grids: &[GridThw],
    num_grid_per_side: usize,
    spatial_merge_size: usize,
) -> Vec<([usize; 4], [f32; 4])> {
    assert!(num_grid_per_side > 0 && spatial_merge_size > 0);
    let total: usize = grids.iter().map(|g| g.patches()).sum();
    let mut out = Vec::with_capacity(total);
    for &g in grids {
        assert!(
            g.t > 0
                && g.h > 0
                && g.w > 0
                && g.h.is_multiple_of(spatial_merge_size)
                && g.w.is_multiple_of(spatial_merge_size),
            "vision::pos_embed_interpolation: invalid grid {g:?} for merge {spatial_merge_size}"
        );
        let blocks_h = g.h / spatial_merge_size;
        let blocks_w = g.w / spatial_merge_size;
        let mut frame = Vec::with_capacity(g.h * g.w);
        for br in 0..blocks_h {
            for bc in 0..blocks_w {
                for ir in 0..spatial_merge_size {
                    for ic in 0..spatial_merge_size {
                        let row = br * spatial_merge_size + ir;
                        let col = bc * spatial_merge_size + ic;
                        let (ht, hw) = bilinear_axis_taps(row, g.h, num_grid_per_side);
                        let (wt, ww) = bilinear_axis_taps(col, g.w, num_grid_per_side);
                        let idx = [
                            ht[0] * num_grid_per_side + wt[0],
                            ht[0] * num_grid_per_side + wt[1],
                            ht[1] * num_grid_per_side + wt[0],
                            ht[1] * num_grid_per_side + wt[1],
                        ];
                        let wts = [hw[0] * ww[0], hw[0] * ww[1], hw[1] * ww[0], hw[1] * ww[1]];
                        frame.push((idx, wts));
                    }
                }
            }
        }
        for _ in 0..g.t {
            out.extend_from_slice(&frame);
        }
    }
    out
}

/// Computes per-patch 2D `(row, col)` coordinates in `spatial_merge_size`-block order, repeated
/// `t` times for each grid.
///
/// Reference: `get_vision_position_ids(..., include_temporal=False)`.
pub fn vision_position_ids(grids: &[GridThw], spatial_merge_size: usize) -> Vec<[usize; 2]> {
    assert!(spatial_merge_size > 0);
    let total: usize = grids.iter().map(|g| g.patches()).sum();
    let mut out = Vec::with_capacity(total);
    for &g in grids {
        assert!(
            g.t > 0
                && g.h > 0
                && g.w > 0
                && g.h.is_multiple_of(spatial_merge_size)
                && g.w.is_multiple_of(spatial_merge_size),
            "vision::vision_position_ids: invalid grid {g:?} for merge {spatial_merge_size}"
        );
        let blocks_h = g.h / spatial_merge_size;
        let blocks_w = g.w / spatial_merge_size;
        let mut frame = Vec::with_capacity(g.h * g.w);
        for br in 0..blocks_h {
            for bc in 0..blocks_w {
                for ir in 0..spatial_merge_size {
                    for ic in 0..spatial_merge_size {
                        frame.push([br * spatial_merge_size + ir, bc * spatial_merge_size + ic]);
                    }
                }
            }
        }
        for _ in 0..g.t {
            out.extend_from_slice(&frame);
        }
    }
    out
}

/// Computes cumulative sequence lengths for packed vision attention (`merge_temporal = false`):
/// each temporal frame (`h * w` patches) is its own attention segment.
///
/// Reference: `get_vision_cu_seqlens(grid_thw, merge_temporal=False)`.
pub fn vision_cu_seqlens(grids: &[GridThw]) -> Vec<usize> {
    let segments: usize = grids.iter().map(|g| g.t).sum();
    let mut cu = Vec::with_capacity(segments + 1);
    cu.push(0);
    let mut acc = 0usize;
    for &g in grids {
        let frame = g.h * g.w;
        for _ in 0..g.t {
            acc += frame;
            cu.push(acc);
        }
    }
    cu
}

/// Applies axial 2D RoPE to `heads` vectors of `head_dim` in place.
///
/// The first `head_dim / 4` frequency pairs rotate with `pos_hw[0]` (height) and the next
/// `head_dim / 4` pairs rotate with `pos_hw[1]` (width), paired against `j + head_dim / 2`.
/// Reference: `Qwen4MoeVisionRotaryEmbedding` + `apply_rotary_pos_emb_vision`.
pub fn axial_2d_rope_inplace(x: &mut [f32], heads: usize, head_dim: usize, pos_hw: [usize; 2], theta: f32) {
    assert!(
        heads > 0 && head_dim > 0 && head_dim.is_multiple_of(4) && x.len() == heads * head_dim,
        "vision::axial_2d_rope: len {} for {heads} heads of {head_dim}",
        x.len()
    );
    let half = head_dim / 2;
    let quarter = head_dim / 4;
    let spatial_dim = half as f32;
    for h in 0..heads {
        let v = &mut x[h * head_dim..(h + 1) * head_dim];
        for (axis, &coord) in pos_hw.iter().enumerate() {
            let pos = coord as f32;
            let base_j = axis * quarter;
            for k in 0..quarter {
                let freq = 1.0 / theta.powf((2 * k) as f32 / spatial_dim);
                let (s, c) = (pos * freq).sin_cos();
                let j = base_j + k;
                let a = v[j];
                let b = v[j + half];
                v[j] = a * c - b * s;
                v[j + half] = a * s + b * c;
            }
        }
    }
}

/// Packed bidirectional multi-head attention over `cu_seqlens`.
///
/// `qkv` is `[seq, 3 * hidden]` where each token's row holds `[Q(hidden), K(hidden), V(hidden)]`
/// with each part shaped `[heads, head_dim]`. Writes `[seq, hidden]` into `out`.
pub fn vision_attention(
    qkv: &[f32],
    cu_seqlens: &[usize],
    pos_hw: &[[usize; 2]],
    heads: usize,
    head_dim: usize,
    theta: f32,
    out: &mut [f32],
) {
    let hidden = heads * head_dim;
    let seq = pos_hw.len();
    assert!(
        qkv.len() == seq * 3 * hidden
            && out.len() == seq * hidden
            && cu_seqlens.first() == Some(&0)
            && cu_seqlens.last() == Some(&seq),
        "vision::vision_attention: shape mismatch seq={seq}, hidden={hidden}"
    );

    // Split Q, K, V and apply axial 2D RoPE to Q and K.
    let mut q = vec![0.0f32; seq * hidden];
    let mut k = vec![0.0f32; seq * hidden];
    let mut v = vec![0.0f32; seq * hidden];
    for s in 0..seq {
        let row = &qkv[s * 3 * hidden..(s + 1) * 3 * hidden];
        let q_dst = &mut q[s * hidden..(s + 1) * hidden];
        let k_dst = &mut k[s * hidden..(s + 1) * hidden];
        let v_dst = &mut v[s * hidden..(s + 1) * hidden];
        q_dst.copy_from_slice(&row[..hidden]);
        k_dst.copy_from_slice(&row[hidden..2 * hidden]);
        v_dst.copy_from_slice(&row[2 * hidden..]);
        axial_2d_rope_inplace(q_dst, heads, head_dim, pos_hw[s], theta);
        axial_2d_rope_inplace(k_dst, heads, head_dim, pos_hw[s], theta);
    }

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = Vec::new();
    for seg in cu_seqlens.windows(2) {
        let (start, end) = (seg[0], seg[1]);
        let seg_len = end - start;
        scores.resize(seg_len, 0.0);
        for qi in start..end {
            for h in 0..heads {
                let qh = &q[qi * hidden + h * head_dim..qi * hidden + (h + 1) * head_dim];
                for (j, ki) in (start..end).enumerate() {
                    let kh = &k[ki * hidden + h * head_dim..ki * hidden + (h + 1) * head_dim];
                    let dot: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum();
                    scores[j] = dot * scale;
                }
                softmax_inplace(&mut scores);
                let dst = &mut out[qi * hidden + h * head_dim..qi * hidden + (h + 1) * head_dim];
                dst.fill(0.0);
                for (j, ki) in (start..end).enumerate() {
                    let w = scores[j];
                    let vh = &v[ki * hidden + h * head_dim..ki * hidden + (h + 1) * head_dim];
                    for d in 0..head_dim {
                        dst[d] += w * vh[d];
                    }
                }
            }
        }
    }
}

fn linear_bias_batch(w: &[f32], bias: &[f32], x: &[f32], rows: usize, cols: usize, seq: usize, out: &mut [f32]) {
    for s in 0..seq {
        let dst = &mut out[s * rows..(s + 1) * rows];
        matvec(w, rows, cols, &x[s * cols..(s + 1) * cols], dst);
        for r in 0..rows {
            dst[r] += bias[r];
        }
    }
}

/// Encodes packed visual patches into merged LLM-dimension visual tokens.
///
/// `patches` has shape `[total_patches, cfg.patch_dim()]` laid out in spatial-merge-block order
/// matching `grids` (`total_patches == sum(t * h * w)`). Returns
/// `[total_patches / cfg.spatial_merge_unit(), cfg.out_hidden_size]`.
pub fn encode(cfg: &Config, w: &Weights, patches: &[f32], grids: &[GridThw]) -> Vec<f32> {
    let seq: usize = grids.iter().map(|g| g.patches()).sum();
    let patch_dim = cfg.patch_dim();
    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let merge_unit = cfg.spatial_merge_unit();
    let merged_h = h * merge_unit;
    assert!(seq > 0 && seq.is_multiple_of(merge_unit));
    assert_eq!(patches.len(), seq * patch_dim, "vision::encode: patches length mismatch");
    assert_eq!(w.blocks.len(), cfg.depth, "vision::encode: block count mismatch");

    // 1. Patch embedding + bilinear interpolated learned 2D position embeddings.
    let mut hidden = vec![0.0f32; seq * h];
    linear_bias_batch(w.patch_embed_weight, w.patch_embed_bias, patches, h, patch_dim, seq, &mut hidden);

    let interp = pos_embed_interpolation(grids, cfg.num_grid_per_side(), cfg.spatial_merge_size);
    for (s, &(indices, weights)) in interp.iter().enumerate() {
        let dst = &mut hidden[s * h..(s + 1) * h];
        for tap in 0..4 {
            let wt = weights[tap];
            let row = &w.pos_embed[indices[tap] * h..(indices[tap] + 1) * h];
            for d in 0..h {
                dst[d] += wt * row[d];
            }
        }
    }

    let pos_hw = vision_position_ids(grids, cfg.spatial_merge_size);
    let cu_seqlens = vision_cu_seqlens(grids);
    let head_dim = cfg.head_dim();

    let mut normed = vec![0.0f32; seq * h];
    let mut qkv = vec![0.0f32; seq * 3 * h];
    let mut attn_out = vec![0.0f32; seq * h];
    let mut proj_out = vec![0.0f32; seq * h];
    let mut mlp_mid = vec![0.0f32; seq * inter];

    // 2. ViT blocks.
    for blk in w.blocks {
        for s in 0..seq {
            layernorm_into(
                &hidden[s * h..(s + 1) * h],
                blk.norm1_weight,
                blk.norm1_bias,
                cfg.eps,
                &mut normed[s * h..(s + 1) * h],
            );
        }
        linear_bias_batch(blk.qkv_weight, blk.qkv_bias, &normed, 3 * h, h, seq, &mut qkv);
        vision_attention(&qkv, &cu_seqlens, &pos_hw, cfg.num_heads, head_dim, cfg.rope_theta, &mut attn_out);
        linear_bias_batch(blk.proj_weight, blk.proj_bias, &attn_out, h, h, seq, &mut proj_out);
        for i in 0..seq * h {
            hidden[i] += proj_out[i];
        }

        for s in 0..seq {
            layernorm_into(
                &hidden[s * h..(s + 1) * h],
                blk.norm2_weight,
                blk.norm2_bias,
                cfg.eps,
                &mut normed[s * h..(s + 1) * h],
            );
        }
        linear_bias_batch(blk.fc1_weight, blk.fc1_bias, &normed, inter, h, seq, &mut mlp_mid);
        for v in &mut mlp_mid {
            *v = gelu_pytorch_tanh(*v);
        }
        linear_bias_batch(blk.fc2_weight, blk.fc2_bias, &mlp_mid, h, inter, seq, &mut proj_out);
        for i in 0..seq * h {
            hidden[i] += proj_out[i];
        }
    }

    // 3. Patch merger: LayerNorm per patch, then reshape [seq / merge_unit, h * merge_unit] -> MLP.
    for s in 0..seq {
        layernorm_into(
            &hidden[s * h..(s + 1) * h],
            w.merger_norm_weight,
            w.merger_norm_bias,
            cfg.eps,
            &mut normed[s * h..(s + 1) * h],
        );
    }
    let merged_seq = seq / merge_unit;
    let merger_mid_dim = w.merger_fc1_bias.len();
    let mut merger_mid = vec![0.0f32; merged_seq * merger_mid_dim];
    linear_bias_batch(
        w.merger_fc1_weight,
        w.merger_fc1_bias,
        &normed,
        merger_mid_dim,
        merged_h,
        merged_seq,
        &mut merger_mid,
    );
    for v in &mut merger_mid {
        *v = gelu_exact(*v);
    }
    let mut out = vec![0.0f32; merged_seq * cfg.out_hidden_size];
    linear_bias_batch(
        w.merger_fc2_weight,
        w.merger_fc2_bias,
        &merger_mid,
        cfg.out_hidden_size,
        merger_mid_dim,
        merged_seq,
        &mut out,
    );
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layernorm_normalizes_mean_and_variance() {
        let x = [1.0, 2.0, 3.0, 4.0];
        let w = [1.0; 4];
        let b = [0.5; 4];
        let mut out = [0.0; 4];
        layernorm_into(&x, &w, &b, 1e-6, &mut out);
        // mean = 2.5, var = 1.25
        let inv = 1.0 / (1.25f32 + 1e-6).sqrt();
        for (i, &v) in x.iter().enumerate() {
            let want = (v - 2.5) * inv + 0.5;
            assert!((out[i] - want).abs() < 1e-6, "idx {i}: got {}, want {want}", out[i]);
        }
    }

    #[test]
    fn gelu_variants_match_known_values() {
        assert!((gelu_exact(0.0)).abs() < 1e-7);
        assert!((gelu_pytorch_tanh(0.0)).abs() < 1e-7);
        // PyTorch: F.gelu(tensor(1.0)) = 0.8413447, F.gelu(tensor(-1.0)) = -0.15865525
        assert!((gelu_exact(1.0) - 0.841_344_7).abs() < 1e-6);
        assert!((gelu_exact(-1.0) - (-0.158_655_26)).abs() < 1e-6);
        // PyTorch: F.gelu(tensor(1.0), approximate="tanh") = 0.8411920
        assert!((gelu_pytorch_tanh(1.0) - 0.841_192).abs() < 1e-6);
        assert!((gelu_pytorch_tanh(-1.0) - (-0.158_808)).abs() < 1e-6);
    }

    #[test]
    fn vision_positions_and_cu_seqlens_follow_merge_block_and_frame_order() {
        let grids = [GridThw { t: 1, h: 4, w: 4 }, GridThw { t: 2, h: 2, w: 4 }];
        let cu = vision_cu_seqlens(&grids);
        // First grid: 1 frame of 16; second grid: 2 frames of 8 each.
        assert_eq!(cu, vec![0, 16, 24, 32]);

        let pos = vision_position_ids(&grids, 2);
        assert_eq!(pos.len(), 32);
        // First 2x2 merge block of 4x4 image: (0,0), (0,1), (1,0), (1,1), then (0,2), (0,3), (1,2), (1,3).
        assert_eq!(&pos[0..8], &[[0, 0], [0, 1], [1, 0], [1, 1], [0, 2], [0, 3], [1, 2], [1, 3]]);
        // Second grid's two frames share identical spatial (row, col) coordinates.
        assert_eq!(&pos[16..24], &pos[24..32]);
    }

    #[test]
    fn bilinear_pos_embed_hits_exact_corners_when_align_corners_true() {
        let grids = [GridThw { t: 1, h: 2, w: 2 }];
        let interp = pos_embed_interpolation(&grids, 4, 2);
        assert_eq!(interp.len(), 4);
        // Corners of a 2x2 grid map exactly to corners of the 4x4 table: 0, 3, 12, 15.
        for (slot, want_corner) in [(0, 0usize), (1, 3), (2, 12), (3, 15)] {
            let (idx, wts) = interp[slot];
            let sum: f32 = wts.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6);
            let corner_weight: f32 = idx.iter().zip(wts).filter(|&(&i, _)| i == want_corner).map(|(_, w)| w).sum();
            assert!((corner_weight - 1.0).abs() < 1e-6, "slot {slot}: idx={idx:?} wts={wts:?}");
        }
    }

    #[test]
    fn axial_2d_rope_rotates_height_and_width_independently() {
        let mut a = vec![1.0, 2.0, 3.0, 4.0];
        let mut b = a.clone();
        // pos_h = 0, pos_w = 0 must be identity.
        axial_2d_rope_inplace(&mut a, 1, 4, [0, 0], 10_000.0);
        assert_eq!(a, b);
        // Changing only pos_h must change dims (0, 2) and leave width dims (1, 3) untouched.
        axial_2d_rope_inplace(&mut b, 1, 4, [3, 0], 10_000.0);
        assert!((b[0] - a[0]).abs() > 1e-3);
        assert!((b[1] - a[1]).abs() < 1e-6);
        assert!((b[3] - a[3]).abs() < 1e-6);
    }
}

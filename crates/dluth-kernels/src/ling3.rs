//! CPU reference kernels for Ling-3.3-flash (`bailing_moe_v3_vl` / `bailing_hybrid`).
//!
//! Every operation here is the numerical oracle for the `dluth-cuda` kernels:
//! - Block-wise 2D FP8 E4M3 (`weight_block_size: [br, bc]`, `F32` `weight_scale_inv`) matvec and
//!   FP8 -> NVFP4 (`block=16`, E4M3 scale + F32 tensor scale) / MXFP4 (`block=32`, UE8M0) quantizers;
//! - Kimi Delta Attention (KDA): depthwise causal `conv1d` + SiLU, L2-normalized Q/K (`eps=1e-6`),
//!   lower-bound per-channel decay gate `lower_bound * sigmoid(exp(A_log) * (f + dt_bias))`,
//!   Delta-rule recurrent state update, and `FusedRMSNormGated(activation="sigmoid")`;
//! - Compressed Sparse Attention (CSA): 4x softmax-weighted pooling indexer with `LayerNorm`,
//!   leading-channel interleaved RoPE, top-k complete block selection, absorbed MLA attention,
//!   and head-wise sigmoid output gating;
//! - Group-limited sigmoid MoE routing (`n_group=8`, `topk_group=4`, `expert_bias`, normalized *
//!   `routed_scaling_factor`) and per-layer clamped SwiGLU.

use crate::blockfloat::{MXFP4_BLOCK, NVFP4_BLOCK};
use dluth_core::{e4m3_to_f32, f32_to_e2m1, f32_to_e4m3, f32_to_ue8m0_ceil};

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Standard RMSNorm: `out[i] = x[i] / sqrt(mean(x^2) + eps) * w[i]`.
pub fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), out.len());
    let mean_sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for ((o, &v), &wi) in out.iter_mut().zip(x).zip(w) {
        *o = v * inv * wi;
    }
}

/// Standard LayerNorm: `out[i] = (x[i] - mean) / sqrt(var + eps) * w[i] + b[i]`.
pub fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), w.len());
    debug_assert_eq!(x.len(), b.len());
    debug_assert_eq!(x.len(), out.len());
    let n = x.len() as f32;
    let mean = x.iter().copied().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..x.len() {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// Block-wise 2D FP8 E4M3 matrix-vector product (`out[r] = sum_c dequant(w[r, c]) * x[c]`).
///
/// `w` is `[rows, cols]` row-major `F8E4M3` bytes, `scales` is `[ceil(rows/br), ceil(cols/bc)]`
/// row-major `F32` `weight_scale_inv` multipliers.
#[allow(clippy::too_many_arguments)]
pub fn matvec_fp8_block2d_f32(
    w: &[u8],
    scales: &[f32],
    x: &[f32],
    rows: usize,
    cols: usize,
    block_rows: usize,
    block_cols: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    let sc_cols = cols.div_ceil(block_cols);
    debug_assert_eq!(scales.len(), rows.div_ceil(block_rows) * sc_cols);

    for (r, out_r) in out.iter_mut().enumerate().take(rows) {
        let w_row = &w[r * cols..(r + 1) * cols];
        let s_row = &scales[(r / block_rows) * sc_cols..((r / block_rows) + 1) * sc_cols];
        let mut acc = 0.0f32;
        for (bc_idx, &sc) in s_row.iter().enumerate() {
            let c0 = bc_idx * block_cols;
            let c1 = (c0 + block_cols).min(cols);
            let mut blk = 0.0f32;
            for c in c0..c1 {
                blk += e4m3_to_f32(w_row[c]) * x[c];
            }
            acc += blk * sc;
        }
        *out_r = acc;
    }
}

/// Dequantizes a single row `r` of a 2D block-wise FP8 matrix into `out` (`len == cols`).
pub fn dequant_fp8_block2d_row(w_row: &[u8], s_row: &[f32], cols: usize, block_cols: usize, out: &mut [f32]) {
    debug_assert_eq!(w_row.len(), cols);
    debug_assert_eq!(out.len(), cols);
    for (bc_idx, &sc) in s_row.iter().enumerate() {
        let c0 = bc_idx * block_cols;
        let c1 = (c0 + block_cols).min(cols);
        for c in c0..c1 {
            out[c] = e4m3_to_f32(w_row[c]) * sc;
        }
    }
}

/// Quantizes a `[rows, cols]` F32 weight matrix into ModelOpt NVFP4 (`block=16`, E4M3 block scales
/// + single F32 tensor scale `factor`), returning `(codes, scales, factor)`.
///
/// `cols` must be a multiple of `16`. Matches Blackwell `sm_121a` `mxf4nvf4` layout: two E2M1
/// nibbles per byte (even col in low 4 bits), one E4M3 block scale per 16 weights.
pub fn quantize_f32_to_nvfp4(w: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>, f32) {
    assert!(cols.is_multiple_of(NVFP4_BLOCK), "NVFP4 cols ({cols}) must be a multiple of {NVFP4_BLOCK}");
    assert_eq!(w.len(), rows * cols);
    let global_amax = w.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    // Max representable value is `6.0 (E2M1 max) * 448.0 (E4M3 max) * factor`.
    let factor = if global_amax > 0.0 { global_amax / (6.0 * 448.0) } else { 1.0 };
    let inv_factor = 1.0 / factor;
    let blocks_per_row = cols / NVFP4_BLOCK;
    let mut codes = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * blocks_per_row];

    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let c_row = &mut codes[r * (cols / 2)..(r + 1) * (cols / 2)];
        let s_row = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            let blk = &row[b * NVFP4_BLOCK..(b + 1) * NVFP4_BLOCK];
            let b_amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let raw_s = (b_amax / 6.0) * inv_factor;
            let s_e4m3 = f32_to_e4m3(raw_s);
            s_row[b] = s_e4m3;
            let s_val = e4m3_to_f32(s_e4m3) * factor;
            let inv_s = if s_val > 0.0 { 1.0 / s_val } else { 0.0 };
            for p in 0..(NVFP4_BLOCK / 2) {
                let lo = f32_to_e2m1(blk[p * 2] * inv_s) & 0x0F;
                let hi = f32_to_e2m1(blk[p * 2 + 1] * inv_s) & 0x0F;
                c_row[b * (NVFP4_BLOCK / 2) + p] = lo | (hi << 4);
            }
        }
    }
    (codes, scales, factor)
}

/// Quantizes a `[rows, cols]` F32 weight matrix into OCP MXFP4 (`block=32`, UE8M0 power-of-two
/// scales), returning `(codes, scales)`. `cols` must be a multiple of `32`.
pub fn quantize_f32_to_mxfp4(w: &[f32], rows: usize, cols: usize) -> (Vec<u8>, Vec<u8>) {
    assert!(cols.is_multiple_of(MXFP4_BLOCK), "MXFP4 cols ({cols}) must be a multiple of {MXFP4_BLOCK}");
    assert_eq!(w.len(), rows * cols);
    let blocks_per_row = cols / MXFP4_BLOCK;
    let mut codes = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * blocks_per_row];

    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        let c_row = &mut codes[r * (cols / 2)..(r + 1) * (cols / 2)];
        let s_row = &mut scales[r * blocks_per_row..(r + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            let blk = &row[b * MXFP4_BLOCK..(b + 1) * MXFP4_BLOCK];
            let b_amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let raw_s = (b_amax / 6.0).max(1e-30);
            let s_u8 = f32_to_ue8m0_ceil(raw_s);
            s_row[b] = s_u8;
            let s_val = dluth_core::e8m0_to_f32(s_u8);
            let inv_s = if s_val > 0.0 { 1.0 / s_val } else { 0.0 };
            for p in 0..(MXFP4_BLOCK / 2) {
                let lo = f32_to_e2m1(blk[p * 2] * inv_s) & 0x0F;
                let hi = f32_to_e2m1(blk[p * 2 + 1] * inv_s) & 0x0F;
                c_row[b * (MXFP4_BLOCK / 2) + p] = lo | (hi << 4);
            }
        }
    }
    (codes, scales)
}

/// Depthwise causal 1D convolution step (`kernel_size` taps) followed by SiLU activation.
///
/// `state` has shape `[channels, kernel_size - 1]` storing the previous `k - 1` inputs (oldest at
/// slot 0, newest at slot `k - 2`). `weight` has shape `[channels, kernel_size]` (oldest tap at 0,
/// current input tap at `k - 1`). Updates `state` in place and writes `out`.
pub fn kda_conv1d_silu_step(
    x: &[f32],
    weight: &[f32],
    state: &mut [f32],
    channels: usize,
    kernel_size: usize,
    out: &mut [f32],
) {
    debug_assert!(kernel_size >= 1);
    let hist = kernel_size - 1;
    debug_assert_eq!(x.len(), channels);
    debug_assert_eq!(weight.len(), channels * kernel_size);
    debug_assert_eq!(state.len(), channels * hist);
    debug_assert_eq!(out.len(), channels);

    for c in 0..channels {
        let w = &weight[c * kernel_size..(c + 1) * kernel_size];
        let st = &mut state[c * hist..(c + 1) * hist];
        let mut acc = 0.0f32;
        for j in 0..hist {
            acc += st[j] * w[j];
        }
        acc += x[c] * w[hist];
        if hist > 0 {
            for j in 0..hist - 1 {
                st[j] = st[j + 1];
            }
            st[hist - 1] = x[c];
        }
        out[c] = silu(acc);
    }
}

/// Single-token Kimi Delta Attention (KDA) recurrent update + gated RMSNorm (`activation="sigmoid"`).
///
/// Matches `fla.ops.kda.fused_recurrent_kda` (`use_qk_l2norm_in_kernel=True`,
/// `use_gate_in_kernel=True`, `lower_bound=-5.0`, `scale = head_dim^-0.5`) followed by
/// `FusedRMSNormGated(head_dim, eps, activation="sigmoid")`.
///
/// - `q`, `k`, `v`, `f`, `g_out`: `[num_heads * head_dim]`
/// - `beta`: `[num_heads]` (already passed through `sigmoid`)
/// - `a_log`: `[num_heads]` (`F32`)
/// - `dt_bias`: `[num_heads * head_dim]` (`F32`)
/// - `o_norm_w`: `[head_dim]` (shared across heads)
/// - `state`: `[num_heads * head_dim * head_dim]` (`[H, K, V]` row-major `F32`)
#[allow(clippy::too_many_arguments)]
pub fn kda_recurrent_step(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    f: &[f32],
    beta: &[f32],
    g_out: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    o_norm_w: &[f32],
    state: &mut [f32],
    num_heads: usize,
    head_dim: usize,
    lower_bound: f32,
    rms_norm_eps: f32,
    out: &mut [f32],
) {
    let d = head_dim;
    let total = num_heads * d;
    debug_assert_eq!(q.len(), total);
    debug_assert_eq!(k.len(), total);
    debug_assert_eq!(v.len(), total);
    debug_assert_eq!(f.len(), total);
    debug_assert_eq!(g_out.len(), total);
    debug_assert_eq!(beta.len(), num_heads);
    debug_assert_eq!(a_log.len(), num_heads);
    debug_assert_eq!(dt_bias.len(), total);
    debug_assert_eq!(o_norm_w.len(), d);
    debug_assert_eq!(state.len(), num_heads * d * d);
    debug_assert_eq!(out.len(), total);

    let q_scale = (d as f32).powf(-0.5);
    let mut q_norm = vec![0.0f32; d];
    let mut k_norm = vec![0.0f32; d];
    let mut pred = vec![0.0f32; d];
    let mut o_raw = vec![0.0f32; d];
    let mut o_normed = vec![0.0f32; d];

    for h in 0..num_heads {
        let base = h * d;
        let qh = &q[base..base + d];
        let kh = &k[base..base + d];
        let vh = &v[base..base + d];
        let fh = &f[base..base + d];
        let bh = beta[h];
        let gh = &g_out[base..base + d];
        let dt_h = &dt_bias[base..base + d];
        let a_exp = a_log[h].exp();

        // L2-normalize q and k with eps = 1e-6 (matching fla fused_recurrent_kda).
        let q_inv = 1.0 / (qh.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt() * q_scale;
        let k_inv = 1.0 / (kh.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
        for i in 0..d {
            q_norm[i] = qh[i] * q_inv;
            k_norm[i] = kh[i] * k_inv;
        }

        let s = &mut state[h * d * d..(h + 1) * d * d];
        // 1. Decay each row i of S[K, V] by exp(lower_bound * sigmoid(exp(A_log[h]) * (f[i] + dt_bias[i]))).
        for i in 0..d {
            let gk = lower_bound * sigmoid(a_exp * (fh[i] + dt_h[i]));
            let dec = gk.exp();
            let row = &mut s[i * d..(i + 1) * d];
            for val in row.iter_mut() {
                *val *= dec;
            }
        }

        // 2. Delta rule: pred[j] = sum_i k[i] * S[i, j]; S[i, j] += beta * k[i] * (v[j] - pred[j]).
        pred.fill(0.0);
        for i in 0..d {
            let ki = k_norm[i];
            let row = &s[i * d..(i + 1) * d];
            for j in 0..d {
                pred[j] += ki * row[j];
            }
        }
        for i in 0..d {
            let bki = bh * k_norm[i];
            let row = &mut s[i * d..(i + 1) * d];
            for j in 0..d {
                row[j] += bki * (vh[j] - pred[j]);
            }
        }

        // 3. Output: o[j] = sum_i q[i] * S[i, j], then RMSNorm(o) * sigmoid(g_out).
        o_raw.fill(0.0);
        for i in 0..d {
            let qi = q_norm[i];
            let row = &s[i * d..(i + 1) * d];
            for j in 0..d {
                o_raw[j] += qi * row[j];
            }
        }
        rms_norm(&o_raw, o_norm_w, rms_norm_eps, &mut o_normed);
        let out_h = &mut out[base..base + d];
        for j in 0..d {
            out_h[j] = o_normed[j] * sigmoid(gh[j]);
        }
    }
}

/// Computes `(cos, sin)` tables of length `rotary_dim / 2` for 1D text position `pos`.
pub fn rope_cos_sin(pos: usize, rotary_dim: usize, rope_theta: f32) -> (Vec<f32>, Vec<f32>) {
    debug_assert!(rotary_dim.is_multiple_of(2));
    let half = rotary_dim / 2;
    let mut cos = Vec::with_capacity(half);
    let mut sin = Vec::with_capacity(half);
    for i in 0..half {
        let inv_freq = 1.0 / rope_theta.powf((2 * i) as f32 / rotary_dim as f32);
        let angle = (pos as f32) * inv_freq;
        cos.push(angle.cos());
        sin.push(angle.sin());
    }
    (cos, sin)
}

/// Applies adjacent-pair interleaved RoPE in place to `x[0..2*cos.len()]`.
///
/// Matches `apply_rotary_pos_emb_interleave` in `modeling_bailing_moe_v3_3.py`:
/// `(x_{2i}, x_{2i+1}) -> (x_{2i}*c - x_{2i+1}*s, x_{2i+1}*c + x_{2i}*s)`.
pub fn apply_rope_interleave_inplace(x: &mut [f32], cos: &[f32], sin: &[f32]) {
    let half = cos.len();
    debug_assert_eq!(sin.len(), half);
    debug_assert!(x.len() >= half * 2);
    for i in 0..half {
        let even = x[2 * i];
        let odd = x[2 * i + 1];
        let c = cos[i];
        let s = sin[i];
        x[2 * i] = even * c - odd * s;
        x[2 * i + 1] = odd * c + even * s;
    }
}

/// Pools one complete `ratio`-token CSA indexer block into a single `index_head_dim` rotated key.
///
/// Matches `BailingCSAIndexer._pool`:
/// 1. `logits[r, d] = wk_gate[r, d] + wk_gate_ape[r, d]`
/// 2. `w[r, d] = softmax_over_r(logits[:, d])`
/// 3. `pooled[d] = sum_r raw_wk[r, d] * w[r, d]`
/// 4. `normed = LayerNorm(pooled, k_norm_w, k_norm_b, eps)`
/// 5. Leading-`rotary_dim` interleaved RoPE using the block's first-token `(cos0, sin0)`.
#[allow(clippy::too_many_arguments)]
pub fn csa_indexer_pool_block(
    raw_wk: &[f32],
    raw_wk_gate: &[f32],
    wk_gate_ape: &[f32],
    k_norm_w: &[f32],
    k_norm_b: &[f32],
    cos0: &[f32],
    sin0: &[f32],
    ratio: usize,
    dim: usize,
    eps: f32,
    out_key: &mut [f32],
) {
    debug_assert_eq!(raw_wk.len(), ratio * dim);
    debug_assert_eq!(raw_wk_gate.len(), ratio * dim);
    debug_assert_eq!(wk_gate_ape.len(), ratio * dim);
    debug_assert_eq!(k_norm_w.len(), dim);
    debug_assert_eq!(k_norm_b.len(), dim);
    debug_assert_eq!(out_key.len(), dim);

    let mut pooled = vec![0.0f32; dim];
    for d in 0..dim {
        let mut max_l = f32::NEG_INFINITY;
        for r in 0..ratio {
            let l = raw_wk_gate[r * dim + d] + wk_gate_ape[r * dim + d];
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_e = 0.0f32;
        let mut acc = 0.0f32;
        for r in 0..ratio {
            let e = (raw_wk_gate[r * dim + d] + wk_gate_ape[r * dim + d] - max_l).exp();
            sum_e += e;
            acc += raw_wk[r * dim + d] * e;
        }
        pooled[d] = acc / sum_e;
    }

    layer_norm(&pooled, k_norm_w, k_norm_b, eps, out_key);
    apply_rope_interleave_inplace(out_key, cos0, sin0);
}

/// Computes the sorted list of causal token positions selected by `BailingCSAIndexer` for query
/// position `pos` (`total = pos + 1`).
///
/// When `total < (budget + 1) * ratio`, every causal token `0..=pos` is kept. Otherwise scores all
/// `complete_blocks = total / ratio` pooled blocks via `sum_h relu(dot(iq[h], k[b])) * iw[h]`,
/// selects top-`budget` blocks (breaking ties by smaller block index), and appends the trailing
/// incomplete block `complete_blocks * ratio..=pos`.
#[allow(clippy::too_many_arguments)]
pub fn csa_indexer_select_tokens(
    iq: &[f32],
    iw: &[f32],
    pooled_keys: &[f32],
    index_n_heads: usize,
    index_head_dim: usize,
    ratio: usize,
    budget: usize,
    pos: usize,
) -> Vec<usize> {
    let total = pos + 1;
    let complete_blocks = total / ratio;
    if total < (budget + 1) * ratio || complete_blocks <= budget {
        return (0..total).collect();
    }
    debug_assert_eq!(iq.len(), index_n_heads * index_head_dim);
    debug_assert_eq!(iw.len(), index_n_heads);
    debug_assert!(pooled_keys.len() >= complete_blocks * index_head_dim);

    let mut scores: Vec<(f32, usize)> = Vec::with_capacity(complete_blocks);
    for b in 0..complete_blocks {
        let kb = &pooled_keys[b * index_head_dim..(b + 1) * index_head_dim];
        let mut s = 0.0f32;
        for h in 0..index_n_heads {
            let qh = &iq[h * index_head_dim..(h + 1) * index_head_dim];
            let mut dot = 0.0f32;
            for d in 0..index_head_dim {
                dot += qh[d] * kb[d];
            }
            if dot > 0.0 {
                s += dot * iw[h];
            }
        }
        scores.push((s, b));
    }
    // Descending score, ascending block index on ties.
    scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let mut chosen_blocks: Vec<usize> = scores[..budget].iter().map(|&(_, b)| b).collect();
    chosen_blocks.sort_unstable();

    let mut tokens = Vec::with_capacity(budget * ratio + (total - complete_blocks * ratio));
    for b in chosen_blocks {
        let t0 = b * ratio;
        tokens.extend(t0..t0 + ratio);
    }
    tokens.extend(complete_blocks * ratio..total);
    tokens
}

/// Absorbed Multi-Head Latent Attention (CSA) over selected KV positions + head-wise sigmoid gate.
///
/// - `q_pass`: `[num_heads, qk_nope_head_dim]`, `q_rot`: `[num_heads, qk_rope_head_dim]` (rotated)
/// - `w_kc`: `[num_heads, qk_nope_head_dim, kv_lora_rank]`
/// - `w_vc`: `[num_heads, kv_lora_rank, v_head_dim]`
/// - `kv_cache`: `[>= max_tok+1, kv_lora_rank + qk_rope_head_dim]` (`[latent, k_rot]`)
/// - `g_head`: `[num_heads]` raw gate logits (passed through `sigmoid` per head)
/// - `selected`: causal token indices to attend over
/// - `out`: `[num_heads * v_head_dim]`
#[allow(clippy::too_many_arguments)]
pub fn csa_mla_attention(
    q_pass: &[f32],
    q_rot: &[f32],
    w_kc: &[f32],
    w_vc: &[f32],
    kv_cache: &[f32],
    g_head: &[f32],
    selected: &[usize],
    num_heads: usize,
    qk_nope_head_dim: usize,
    qk_rope_head_dim: usize,
    kv_lora_rank: usize,
    v_head_dim: usize,
    out: &mut [f32],
) {
    let kv_stride = kv_lora_rank + qk_rope_head_dim;
    let scale = ((qk_nope_head_dim + qk_rope_head_dim) as f32).powf(-0.5);
    debug_assert_eq!(q_pass.len(), num_heads * qk_nope_head_dim);
    debug_assert_eq!(q_rot.len(), num_heads * qk_rope_head_dim);
    debug_assert_eq!(w_kc.len(), num_heads * qk_nope_head_dim * kv_lora_rank);
    debug_assert_eq!(w_vc.len(), num_heads * kv_lora_rank * v_head_dim);
    debug_assert_eq!(g_head.len(), num_heads);
    debug_assert_eq!(out.len(), num_heads * v_head_dim);

    let mut q_abs = vec![0.0f32; kv_lora_rank];
    let mut logits = vec![0.0f32; selected.len()];
    let mut ctx = vec![0.0f32; kv_lora_rank];

    for h in 0..num_heads {
        // 1. Absorb w_kc: q_abs[r] = sum_d q_pass[h, d] * w_kc[h, d, r].
        q_abs.fill(0.0);
        let qp = &q_pass[h * qk_nope_head_dim..(h + 1) * qk_nope_head_dim];
        let wkc_h = &w_kc[h * qk_nope_head_dim * kv_lora_rank..(h + 1) * qk_nope_head_dim * kv_lora_rank];
        for d in 0..qk_nope_head_dim {
            let qd = qp[d];
            let row = &wkc_h[d * kv_lora_rank..(d + 1) * kv_lora_rank];
            for r in 0..kv_lora_rank {
                q_abs[r] += qd * row[r];
            }
        }
        let qr = &q_rot[h * qk_rope_head_dim..(h + 1) * qk_rope_head_dim];

        // 2. Attention logits over selected keys [latent(kv_lora_rank), k_rot(qk_rope_head_dim)].
        let mut max_l = f32::NEG_INFINITY;
        for (idx, &t) in selected.iter().enumerate() {
            let kt = &kv_cache[t * kv_stride..(t + 1) * kv_stride];
            let mut dot = 0.0f32;
            for r in 0..kv_lora_rank {
                dot += q_abs[r] * kt[r];
            }
            for r in 0..qk_rope_head_dim {
                dot += qr[r] * kt[kv_lora_rank + r];
            }
            let sc = dot * scale;
            logits[idx] = sc;
            if sc > max_l {
                max_l = sc;
            }
        }

        // 3. Softmax weighted sum over latent values.
        ctx.fill(0.0);
        let mut sum_e = 0.0f32;
        for (idx, &t) in selected.iter().enumerate() {
            let w = (logits[idx] - max_l).exp();
            sum_e += w;
            let kt = &kv_cache[t * kv_stride..t * kv_stride + kv_lora_rank];
            for r in 0..kv_lora_rank {
                ctx[r] += w * kt[r];
            }
        }
        let inv_sum = 1.0 / sum_e;
        for c in &mut ctx {
            *c *= inv_sum;
        }

        // 4. Absorb w_vc + head-wise sigmoid gate: out[h, d] = sigmoid(g_head[h]) * sum_r ctx[r] * w_vc[h, r, d].
        let gate = sigmoid(g_head[h]);
        let wvc_h = &w_vc[h * kv_lora_rank * v_head_dim..(h + 1) * kv_lora_rank * v_head_dim];
        let oh = &mut out[h * v_head_dim..(h + 1) * v_head_dim];
        oh.fill(0.0);
        for r in 0..kv_lora_rank {
            let cr = ctx[r] * gate;
            let row = &wvc_h[r * v_head_dim..(r + 1) * v_head_dim];
            for d in 0..v_head_dim {
                oh[d] += cr * row[d];
            }
        }
    }
}

/// Group-limited sigmoid MoE routing (`BailingMoeV3Gate`).
///
/// 1. `scores[e] = sigmoid(logits[e])`, `routing[e] = scores[e] + expert_bias[e]`
/// 2. Partition `num_experts` into `n_group` equal groups; score each group by the sum of its
///    top-2 `routing` values, keep the top `topk_group` groups.
/// 3. Select the top `top_k` experts among kept groups (descending `routing`, ascending index on tie).
/// 4. Gather un-biased `scores`, normalize `s / (sum(s) + 1e-20)`, multiply by `routed_scaling_factor`.
pub fn moe_group_limited_topk(
    logits: &[f32],
    expert_bias: &[f32],
    n_group: usize,
    topk_group: usize,
    top_k: usize,
    routed_scaling_factor: f32,
) -> Vec<(usize, f32)> {
    let n_exp = logits.len();
    debug_assert_eq!(expert_bias.len(), n_exp);
    debug_assert!(n_exp.is_multiple_of(n_group));
    let grp_size = n_exp / n_group;

    let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let routing: Vec<f32> = scores.iter().zip(expert_bias).map(|(&s, &b)| s + b).collect();

    let mut allowed = vec![true; n_exp];
    if n_group > 0 && topk_group > 0 && topk_group < n_group {
        let mut grp_scores: Vec<(f32, usize)> = Vec::with_capacity(n_group);
        for g in 0..n_group {
            let slice = &routing[g * grp_size..(g + 1) * grp_size];
            let (mut m1, mut m2) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
            for &v in slice {
                if v > m1 {
                    m2 = m1;
                    m1 = v;
                } else if v > m2 {
                    m2 = v;
                }
            }
            grp_scores.push((m1 + m2, g));
        }
        grp_scores.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        allowed.fill(false);
        for &(_, g) in &grp_scores[..topk_group] {
            allowed[g * grp_size..(g + 1) * grp_size].fill(true);
        }
    }

    let mut cand: Vec<(f32, usize)> =
        routing.iter().enumerate().map(|(e, &r)| (if allowed[e] { r } else { f32::NEG_INFINITY }, e)).collect();
    cand.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut chosen: Vec<(usize, f32)> = cand[..top_k].iter().map(|&(_, e)| (e, scores[e])).collect();
    if top_k > 1 {
        let sum: f32 = chosen.iter().map(|&(_, s)| s).sum();
        let inv = 1.0 / (sum + 1e-20);
        for (_, w) in &mut chosen {
            *w = *w * inv * routed_scaling_factor;
        }
    } else if let Some((_, w)) = chosen.first_mut() {
        *w *= routed_scaling_factor;
    }
    chosen
}

/// SwiGLU activation with optional Ling-3.3 clamp (`limit > 0.0`):
/// `gate = silu(g).min(limit)`, `up = u.clamp(-limit, limit)`, `out = gate * up`.
pub fn swiglu_clamped(gate: &[f32], up: &[f32], limit: f32, out: &mut [f32]) {
    debug_assert_eq!(gate.len(), up.len());
    debug_assert_eq!(gate.len(), out.len());
    if limit > 0.0 {
        for i in 0..gate.len() {
            let g = silu(gate[i]).min(limit);
            let u = up[i].clamp(-limit, limit);
            out[i] = g * u;
        }
    } else {
        for i in 0..gate.len() {
            out[i] = silu(gate[i]) * up[i];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blockfloat::{decode_mxfp4_row, decode_nvfp4_row, Mxfp4Row, Nvfp4Row};

    #[test]
    fn kda_recurrent_step_matches_lowerbound_gate_and_delta_rule() {
        let (h, d) = (2usize, 4usize);
        let q = [1.0, 0.5, -0.5, 0.25, 0.2, -0.4, 0.8, 0.1];
        let k = [0.5, -0.5, 0.5, 0.5, -0.3, 0.6, 0.1, 0.7];
        let v = [1.0, 2.0, -1.0, 0.5, -0.5, 1.5, 0.25, -0.75];
        let f = [0.2, -0.3, 0.5, 0.0, -1.0, 0.4, 0.8, -0.2];
        let beta = [0.7, 0.4];
        let g_out = [0.5, -0.5, 1.0, 0.0, 0.2, 0.3, -0.4, 0.6];
        let a_log = [0.1, -0.2];
        let dt_bias = [0.05; 8];
        let o_norm_w = [1.0, 1.1, 0.9, 1.2];
        let mut state = vec![0.1f32; h * d * d];
        let mut out = vec![0.0f32; h * d];

        kda_recurrent_step(
            &q, &k, &v, &f, &beta, &g_out, &a_log, &dt_bias, &o_norm_w, &mut state, h, d, -5.0, 1e-6, &mut out,
        );

        // Verify lower-bound gate range and non-zero delta-rule output independently for head 0.
        let mut s0 = [0.1f32; 16];
        let q0_inv = 1.0 / (q[..4].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt() * 0.5;
        let k0_inv = 1.0 / (k[..4].iter().map(|x| x * x).sum::<f32>() + 1e-6).sqrt();
        for i in 0..4 {
            let gk = -5.0 * sigmoid(a_log[0].exp() * (f[i] + dt_bias[i]));
            assert!(gk > -5.0 && gk < 0.0, "lowerbound gate must stay in (-5, 0), got {gk}");
            for j in 0..4 {
                s0[i * 4 + j] *= gk.exp();
            }
        }
        let mut pred = [0.0f32; 4];
        for i in 0..4 {
            for j in 0..4 {
                pred[j] += (k[i] * k0_inv) * s0[i * 4 + j];
            }
        }
        for i in 0..4 {
            for j in 0..4 {
                s0[i * 4 + j] += beta[0] * (k[i] * k0_inv) * (v[j] - pred[j]);
            }
        }
        let mut o0 = [0.0f32; 4];
        for i in 0..4 {
            for j in 0..4 {
                o0[j] += (q[i] * q0_inv) * s0[i * 4 + j];
            }
        }
        let mut o0_n = [0.0f32; 4];
        rms_norm(&o0, &o_norm_w, 1e-6, &mut o0_n);
        for j in 0..4 {
            let want = o0_n[j] * sigmoid(g_out[j]);
            assert!((out[j] - want).abs() < 1e-6, "head 0 out[{j}]: got {}, want {want}", out[j]);
        }
        for i in 0..16 {
            assert!((state[i] - s0[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn csa_indexer_pools_blocks_and_selects_top_complete_blocks_plus_tail() {
        let (inh, idim, ratio, budget) = (2usize, 4usize, 4usize, 2usize);
        // 14 tokens -> 3 complete blocks (0..4, 4..8, 8..12) + 2 trailing tokens (12, 13).
        // Make block 0 and block 2 have high dot products, block 1 negative.
        let pooled_keys = [
            1.0, 1.0, 1.0, 1.0, // block 0
            -2.0, -2.0, -2.0, -2.0, // block 1
            2.0, 2.0, 2.0, 2.0, // block 2
        ];
        let iq = [1.0, 1.0, 1.0, 1.0, 0.5, 0.5, 0.5, 0.5];
        let iw = [1.0, 1.0];
        let sel = csa_indexer_select_tokens(&iq, &iw, &pooled_keys, inh, idim, ratio, budget, 13);
        assert_eq!(sel, vec![0, 1, 2, 3, 8, 9, 10, 11, 12, 13]);

        // Short sequence (< (budget + 1) * ratio = 12) keeps all causal tokens.
        let sel_short = csa_indexer_select_tokens(&iq, &iw, &pooled_keys, inh, idim, ratio, budget, 10);
        assert_eq!(sel_short, (0..=10).collect::<Vec<_>>());
    }

    #[test]
    fn moe_group_limited_topk_respects_group_mask_and_unbiased_scaling() {
        // 4 experts in 2 groups of 2, topk_group=1, top_k=2.
        // Group 0 has high top-2 sum (0.9 + 0.8), group 1 has one extreme outlier (10.0) + one tiny (-10.0).
        // Group 0 sum of (sigmoid + bias) beats group 1 because group 1's second expert drags its top-2 sum down.
        let logits = [1.0, 1.0, 5.0, -5.0];
        let bias = [0.5, 0.5, 0.0, -0.5];
        let chosen = moe_group_limited_topk(&logits, &bias, 2, 1, 2, 2.5);
        assert_eq!(chosen.len(), 2);
        assert_eq!(chosen[0].0, 0);
        assert_eq!(chosen[1].0, 1);
        let sum_w: f32 = chosen.iter().map(|&(_, w)| w).sum();
        assert!((sum_w - 2.5).abs() < 1e-5, "normalized weights must sum to routed_scaling_factor=2.5, got {sum_w}");
    }

    #[test]
    fn swiglu_clamped_enforces_limit_on_gate_and_up() {
        let mut out = [0.0f32; 2];
        swiglu_clamped(&[50.0, -2.0], &[20.0, -20.0], 10.0, &mut out);
        assert!((out[0] - 100.0).abs() < 1e-5, "clamped positive gate*up should be 10*10=100, got {}", out[0]);
        let expected1 = silu(-2.0) * (-10.0);
        assert!((out[1] - expected1).abs() < 1e-5);
    }

    #[test]
    fn nvfp4_and_mxfp4_quantizers_round_trip_within_expected_error() {
        let (rows, cols) = (4usize, 64usize);
        let mut w = vec![0.0f32; rows * cols];
        for (i, v) in w.iter_mut().enumerate() {
            *v = ((i as f32 * 0.37).sin()) * 0.5;
        }
        let (nc, ns, nf) = quantize_f32_to_nvfp4(&w, rows, cols);
        let mut n_dec = vec![0.0f32; cols];
        let mut n_err = 0.0f32;
        for r in 0..rows {
            decode_nvfp4_row(
                Nvfp4Row {
                    codes: &nc[r * (cols / 2)..(r + 1) * (cols / 2)],
                    scales: &ns[r * (cols / 16)..(r + 1) * (cols / 16)],
                    factor: nf,
                },
                &mut n_dec,
            );
            for c in 0..cols {
                n_err = n_err.max((w[r * cols + c] - n_dec[c]).abs());
            }
        }
        assert!(n_err < 0.09, "NVFP4 max abs error too high: {n_err}");

        let (mc, ms) = quantize_f32_to_mxfp4(&w, rows, cols);
        let mut m_dec = vec![0.0f32; cols];
        let mut m_err = 0.0f32;
        for r in 0..rows {
            decode_mxfp4_row(
                Mxfp4Row {
                    codes: &mc[r * (cols / 2)..(r + 1) * (cols / 2)],
                    scales: &ms[r * (cols / 32)..(r + 1) * (cols / 32)],
                },
                &mut m_dec,
            );
            for c in 0..cols {
                m_err = m_err.max((w[r * cols + c] - m_dec[c]).abs());
            }
        }
        assert!(m_err < 0.15, "MXFP4 max abs error too high: {m_err}");
    }

    #[test]
    fn nvfp4_beats_mxfp4_dot_accuracy_on_heavy_tailed_weights() {
        use crate::blockfloat::{dot_mxfp4_row, dot_nvfp4_row};
        let (rows, cols) = (128usize, 128usize);
        let mut rng = 0xCAFE_BABE_1234_u64;
        let mut next = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5;
            // Cubed uniform gives realistic heavy-tailed weight magnitudes across blocks.
            u * u * u * 8.0
        };
        let w: Vec<f32> = (0..rows * cols).map(|_| next()).collect();
        let x: Vec<f32> = (0..cols).map(|_| next()).collect();

        let (nc, ns, nf) = quantize_f32_to_nvfp4(&w, rows, cols);
        let (mc, ms) = quantize_f32_to_mxfp4(&w, rows, cols);

        let mut exact_sq = 0.0f32;
        let mut nv_mse = 0.0f32;
        let mut mx_mse = 0.0f32;
        for r in 0..rows {
            let exact: f32 = w[r * cols..(r + 1) * cols].iter().zip(&x).map(|(a, b)| a * b).sum();
            exact_sq += exact * exact;
            let nv = dot_nvfp4_row(
                Nvfp4Row {
                    codes: &nc[r * (cols / 2)..(r + 1) * (cols / 2)],
                    scales: &ns[r * (cols / 16)..(r + 1) * (cols / 16)],
                    factor: nf,
                },
                &x,
            );
            let mx = dot_mxfp4_row(
                Mxfp4Row {
                    codes: &mc[r * (cols / 2)..(r + 1) * (cols / 2)],
                    scales: &ms[r * (cols / 32)..(r + 1) * (cols / 32)],
                },
                &x,
            );
            nv_mse += (exact - nv).powi(2);
            mx_mse += (exact - mx).powi(2);
        }
        let exact_rms = (exact_sq / rows as f32).sqrt();
        let nv_rel = (nv_mse / rows as f32).sqrt() / exact_rms;
        let mx_rel = (mx_mse / rows as f32).sqrt() / exact_rms;
        assert!(nv_rel < 0.12, "NVFP4 relative dot RMSE too large: {nv_rel} (mx={mx_rel}, exact_rms={exact_rms})");
        assert!(nv_rel < mx_rel, "NVFP4 rel RMSE ({nv_rel}) should beat MXFP4 ({mx_rel}) on heavy-tailed weights");
    }
}

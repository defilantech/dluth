//! DeepSeek-V4.1 manifold-constrained hyper-connections (mHC): `hc_mult` parallel residual
//! streams mixed by Sinkhorn-Knopp doubly stochastic matrices.
//!
//! Matches `Block::hc_mixes`, `hc_pre`, `hc_post`, and `hc_split_sinkhorn` in
//! `DeepSeek-V4.1-Flash-1214/inference/model.py` and `kernel.py`. Each sublayer derives the
//! `pre` mix consumed by the *next* sublayer (lagged mixing), while consuming the previous
//! sublayer's `pre` mix (starting from one-hot `[1, 0, ..., 0]` at layer 0).

use crate::cpu::sigmoid;
use crate::hyperconn::matvec;

/// Hyper-connection mixing coefficients for one token and one sublayer.
#[derive(Clone, Debug, PartialEq)]
pub struct Mix {
    /// `[hc_mult]` weights for the *next* sublayer's stream collapse.
    pub pre: Vec<f32>,
    /// `[hc_mult]` weights expanding this sublayer's output into each stream.
    pub post: Vec<f32>,
    /// `[hc_mult * hc_mult]` row-major doubly stochastic matrix mixing the residual streams.
    pub comb: Vec<f32>,
}

/// Initial `pre_mix` handed to layer 0's attention: one-hot on stream 0 (`[1, 0, ..., 0]`).
pub fn identity_pre_mix(hc_mult: usize) -> Vec<f32> {
    assert!(hc_mult > 0, "deepseek_hc::identity_pre_mix: hc_mult must be positive");
    let mut pre = vec![0.0f32; hc_mult];
    pre[0] = 1.0;
    pre
}

/// Splits raw projection `mixes` (`[(2 + hc) * hc]`) into `(pre, post, comb)`, applying
/// sigmoid/scale/base and `sinkhorn_iters` FP32 Sinkhorn-Knopp normalizations to `comb`.
///
/// Exact match to `hc_split_sinkhorn_kernel` in `inference/kernel.py`:
/// 1. `pre[j]  = sigmoid(mixes[j] * scale[0] + base[j]) + hc_eps`
/// 2. `post[j] = 2 * sigmoid(mixes[j + hc] * scale[1] + base[j + hc])`
/// 3. `comb` starts as row-wise `softmax(mixes[2*hc..] * scale[2] + base[2*hc..]) + hc_eps`,
///    followed by column normalization `comb / (col_sum + hc_eps)`, then `sinkhorn_iters - 1`
///    alternating row and column normalizations (`+ hc_eps`).
pub fn split_sinkhorn(
    mixes: &[f32],
    hc_scale: &[f32; 3],
    hc_base: &[f32],
    hc_mult: usize,
    sinkhorn_iters: usize,
    hc_eps: f32,
) -> Mix {
    let mix_hc = (2 + hc_mult) * hc_mult;
    assert!(
        hc_mult > 0 && sinkhorn_iters > 0 && mixes.len() == mix_hc && hc_base.len() == mix_hc,
        "deepseek_hc::split_sinkhorn: mixes {}, base {} for hc_mult {hc_mult}, iters {sinkhorn_iters}",
        mixes.len(),
        hc_base.len()
    );
    let mut pre = vec![0.0f32; hc_mult];
    for j in 0..hc_mult {
        pre[j] = sigmoid(mixes[j] * hc_scale[0] + hc_base[j]) + hc_eps;
    }
    let mut post = vec![0.0f32; hc_mult];
    for j in 0..hc_mult {
        post[j] = 2.0 * sigmoid(mixes[j + hc_mult] * hc_scale[1] + hc_base[j + hc_mult]);
    }
    let mut comb = vec![0.0f32; hc_mult * hc_mult];
    for j in 0..hc_mult {
        for k in 0..hc_mult {
            let idx = j * hc_mult + k + 2 * hc_mult;
            comb[j * hc_mult + k] = mixes[idx] * hc_scale[2] + hc_base[idx];
        }
    }

    // Iteration 0: row-wise softmax + eps, then column normalization.
    for j in 0..hc_mult {
        let row = &mut comb[j * hc_mult..(j + 1) * hc_mult];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - max).exp();
            sum += *v;
        }
        for v in row.iter_mut() {
            *v = *v / sum + hc_eps;
        }
    }
    let normalize_cols = |m: &mut [f32]| {
        for k in 0..hc_mult {
            let mut sum = 0.0f32;
            for j in 0..hc_mult {
                sum += m[j * hc_mult + k];
            }
            let denom = sum + hc_eps;
            for j in 0..hc_mult {
                m[j * hc_mult + k] /= denom;
            }
        }
    };
    let normalize_rows = |m: &mut [f32]| {
        for j in 0..hc_mult {
            let row = &mut m[j * hc_mult..(j + 1) * hc_mult];
            let sum: f32 = row.iter().sum();
            let denom = sum + hc_eps;
            for v in row.iter_mut() {
                *v /= denom;
            }
        }
    };

    normalize_cols(&mut comb);
    for _ in 1..sinkhorn_iters {
        normalize_rows(&mut comb);
        normalize_cols(&mut comb);
    }

    Mix { pre, post, comb }
}

/// Computes `(pre, post, comb)` from flattened streams `x` (`[hc_mult * hidden]`).
///
/// Normalizes over the whole flattened `hc_mult * hidden` vector (one RMS statistic per token),
/// projects by `hc_fn` (`[mix_hc, hc_mult * hidden]`), and applies [`split_sinkhorn`].
#[allow(clippy::too_many_arguments)]
pub fn hc_mixes(
    x: &[f32],
    hc_fn: &[f32],
    hc_scale: &[f32; 3],
    hc_base: &[f32],
    hc_mult: usize,
    hidden: usize,
    norm_eps: f32,
    sinkhorn_iters: usize,
    hc_eps: f32,
) -> Mix {
    let hc_dim = hc_mult * hidden;
    let mix_hc = (2 + hc_mult) * hc_mult;
    assert!(
        x.len() == hc_dim && hc_fn.len() == mix_hc * hc_dim && hc_base.len() == mix_hc,
        "deepseek_hc::hc_mixes: x {}, hc_fn {}, hc_base {} for {hc_mult} x {hidden}",
        x.len(),
        hc_fn.len(),
        hc_base.len()
    );
    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / hc_dim as f32;
    let rsqrt = 1.0 / (mean_sq + norm_eps).sqrt();
    let mut mixes = vec![0.0f32; mix_hc];
    matvec(hc_fn, mix_hc, hc_dim, x, &mut mixes);
    for v in &mut mixes {
        *v *= rsqrt;
    }
    split_sinkhorn(&mixes, hc_scale, hc_base, hc_mult, sinkhorn_iters, hc_eps)
}

/// Collapses `hc_mult` copies (`[hc_mult * hidden]`) into one `hidden` vector weighted by `pre_mix`.
pub fn hc_pre(x: &[f32], pre_mix: &[f32], hidden: usize, out: &mut [f32]) {
    let hc_mult = pre_mix.len();
    assert!(
        hc_mult > 0 && hidden > 0 && x.len() == hc_mult * hidden && out.len() == hidden,
        "deepseek_hc::hc_pre: x {}, pre_mix {}, out {} for hidden {hidden}",
        x.len(),
        hc_mult,
        out.len()
    );
    out.fill(0.0);
    for (s, &w) in pre_mix.iter().enumerate() {
        let src = &x[s * hidden..(s + 1) * hidden];
        for (o, &v) in out.iter_mut().zip(src) {
            *o += w * v;
        }
    }
}

/// Expands sublayer output `y` (`[hidden]`) into `hc_mult` copies weighted by `post`, adding
/// `comb^T @ residual` (summing `comb[src, dst] * residual[src]` over `src`, matching
/// `torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=2)` in `model.py:967`).
pub fn hc_post(y: &[f32], residual: &[f32], post: &[f32], comb: &[f32], hidden: usize, out: &mut [f32]) {
    let hc_mult = post.len();
    assert!(
        hc_mult > 0
            && hidden > 0
            && y.len() == hidden
            && residual.len() == hc_mult * hidden
            && comb.len() == hc_mult * hc_mult
            && out.len() == hc_mult * hidden,
        "deepseek_hc::hc_post: y {}, residual {}, post {}, comb {}, out {} for hidden {hidden}",
        y.len(),
        residual.len(),
        hc_mult,
        comb.len(),
        out.len()
    );
    for dst in 0..hc_mult {
        let p = post[dst];
        let dst_slice = &mut out[dst * hidden..(dst + 1) * hidden];
        for (o, &yv) in dst_slice.iter_mut().zip(y) {
            *o = p * yv;
        }
        for src in 0..hc_mult {
            // Note indexing: comb is [src, dst] because `model.py:967` sums over dim=2 (src)
            // of `comb[b, s, src, dst, 1] * residual[b, s, src, 1, d]`.
            let c = comb[src * hc_mult + dst];
            let src_slice = &residual[src * hidden..(src + 1) * hidden];
            for (o, &rv) in dst_slice.iter_mut().zip(src_slice) {
                *o += c * rv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinkhorn_produces_a_doubly_stochastic_matrix() {
        let mixes: Vec<f32> = (0..24).map(|i| (i as f32 * 0.37).sin() * 2.0).collect();
        let base: Vec<f32> = (0..24).map(|i| (i as f32 * 0.13).cos() * 0.5).collect();
        let scale = [0.8, 1.1, 1.5];
        let m = split_sinkhorn(&mixes, &scale, &base, 4, 20, 1e-6);
        assert_eq!(m.pre.len(), 4);
        assert_eq!(m.post.len(), 4);
        assert_eq!(m.comb.len(), 16);
        // Every entry is positive and every row and column sums to ~1.
        for &v in &m.comb {
            assert!(v > 0.0, "negative entry {v}");
        }
        for j in 0..4 {
            let row_sum: f32 = m.comb[j * 4..(j + 1) * 4].iter().sum();
            let col_sum: f32 = (0..4).map(|r| m.comb[r * 4 + j]).sum();
            assert!((row_sum - 1.0).abs() < 1e-4, "row {j} sum {row_sum}");
            assert!((col_sum - 1.0).abs() < 1e-4, "col {j} sum {col_sum}");
        }
    }

    #[test]
    fn hc_post_comb_uses_src_row_and_dst_col() {
        // 2 streams of width 2; non-symmetric comb [[0.2, 0.8], [0.7, 0.3]] so transposing fails.
        let y = [1.0, 2.0];
        let residual = [10.0, 20.0, 100.0, 200.0];
        let post = [0.5, 1.5];
        let comb = [0.2, 0.8, 0.7, 0.3];
        let mut out = [0.0; 4];
        hc_post(&y, &residual, &post, &comb, 2, &mut out);
        // dst 0: 0.5 * y + 0.2 * res[0] + 0.7 * res[1]
        assert!((out[0] - (0.5 * 1.0 + 0.2 * 10.0 + 0.7 * 100.0)).abs() < 1e-5);
        assert!((out[1] - (0.5 * 2.0 + 0.2 * 20.0 + 0.7 * 200.0)).abs() < 1e-5);
        // dst 1: 1.5 * y + 0.8 * res[0] + 0.3 * res[1]
        assert!((out[2] - (1.5 * 1.0 + 0.8 * 10.0 + 0.3 * 100.0)).abs() < 1e-5);
        assert!((out[3] - (1.5 * 2.0 + 0.8 * 20.0 + 0.3 * 200.0)).abs() < 1e-5);
    }

    #[test]
    fn identity_pre_mix_selects_stream_zero() {
        let pre = identity_pre_mix(4);
        assert_eq!(pre, [1.0, 0.0, 0.0, 0.0]);
        let x = [1.0, 2.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
        let mut out = [0.0; 2];
        hc_pre(&x, &pre, 2, &mut out);
        assert_eq!(out, [1.0, 2.0]);
    }
}

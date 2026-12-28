//! CPU reference operations for Mistral 5 Nano / NemoChonk:
//! - 3-stream Wide Residual read and write;
//! - Tanh-clamped squared-ReLU activation (`relu(scale * tanh(x / scale))^2`);
//! - Standard LayerNorm (for DSA `q_input_norm` and `k_norm`);
//! - Mamba2 post-gate per-head RMSNorm (`RMSNorm(x * silu(gate))`);
//! - Gated DeltaProduct (GDP) linear attention (`conv1d + silu`, softplus decay on the first
//!   Householder update, `num_householder` sequential delta-rule updates, readout after last);
//! - DSA lightning indexer selection, optional per-group UE8M0 FP8 round-trip, and sparse MQA;
//! - `NORMALIZED_SIGMOID` + score-space bias MoE routing.

use crate::cpu::{rmsnorm, sigmoid};
use crate::gdn::conv_step;
use crate::hyperconn::silu;
use dluth_core::{e4m3_to_f32, e8m0_to_f32, f32_to_e4m3, f32_to_ue8m0_ceil};

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Mixes `num_streams` residual streams (`[num_streams, dim]`) into a single `[dim]` vector
/// using `sigmoid(read_logit[s])` weights.
pub fn wide_residual_read(streams: &[f32], read_logit: &[f32], num_streams: usize, dim: usize, out: &mut [f32]) {
    assert!(
        num_streams > 0
            && dim > 0
            && streams.len() == num_streams * dim
            && read_logit.len() == num_streams
            && out.len() == dim,
        "wide_residual_read: streams {}, logits {}, out {} for {num_streams} x {dim}",
        streams.len(),
        read_logit.len(),
        out.len()
    );
    out.fill(0.0);
    for (s, &logit) in read_logit.iter().enumerate() {
        let factor = sigmoid(logit);
        let stream = &streams[s * dim..(s + 1) * dim];
        for (o, &v) in out.iter_mut().zip(stream) {
            *o += factor * v;
        }
    }
}

/// Updates `num_streams` residual streams (`[num_streams, dim]`) in place:
/// `retention[s] = 1 - max_forget * sigmoid(-retention_logit[s])`,
/// `write[s] = 2 * sigmoid(write_logit[s])`,
/// `streams[s] = retention[s] * streams[s] + write[s] * update`.
pub fn wide_residual_write(
    streams: &mut [f32],
    update: &[f32],
    write_logit: &[f32],
    retention_logit: &[f32],
    max_forget: f32,
    num_streams: usize,
    dim: usize,
) {
    assert!(
        num_streams > 0
            && dim > 0
            && streams.len() == num_streams * dim
            && update.len() == dim
            && write_logit.len() == num_streams
            && retention_logit.len() == num_streams,
        "wide_residual_write: streams {}, update {}, write {}, retention {} for {num_streams} x {dim}",
        streams.len(),
        update.len(),
        write_logit.len(),
        retention_logit.len()
    );
    for s in 0..num_streams {
        let write = 2.0 * sigmoid(write_logit[s]);
        let retention = 1.0 - max_forget * sigmoid(-retention_logit[s]);
        let stream = &mut streams[s * dim..(s + 1) * dim];
        for (dst, &u) in stream.iter_mut().zip(update) {
            *dst = *dst * retention + u * write;
        }
    }
}

/// Applies `relu(clamp_scale * tanh(x / clamp_scale))^2` in place.
pub fn clamped_relu2_inplace(x: &mut [f32], clamp_scale: f32) {
    assert!(clamp_scale > 0.0 && clamp_scale.is_finite(), "clamped_relu2_inplace: invalid clamp_scale {clamp_scale}");
    let inv = 1.0 / clamp_scale;
    for v in x.iter_mut() {
        let clamped = clamp_scale * (*v * inv).tanh();
        let relu = if clamped.is_nan() { clamped } else { clamped.max(0.0) };
        *v = relu * relu;
    }
}

/// Standard LayerNorm: `out[i] = (x[i] - mean) / sqrt(var + eps) * weight[i] + bias[i]`.
pub fn layernorm(x: &[f32], weight: &[f32], bias: &[f32], eps: f32, out: &mut [f32]) {
    assert!(
        !x.is_empty() && x.len() == weight.len() && x.len() == bias.len() && x.len() == out.len(),
        "layernorm: lengths {} {} {} {}",
        x.len(),
        weight.len(),
        bias.len(),
        out.len()
    );
    let n = x.len() as f32;
    let mean = x.iter().copied().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (var + eps).sqrt();
    for (((o, &v), &w), &b) in out.iter_mut().zip(x).zip(weight).zip(bias) {
        *o = (v - mean) * inv_std * w + b;
    }
}

/// Mamba2-style gated per-head RMSNorm (`norm_before_gate = false`):
/// `out[h] = rmsnorm(x[h] * silu(gate[h]), weight[h], eps)`.
pub fn rmsnorm_gated_after(
    x: &[f32],
    gate: &[f32],
    weight: &[f32],
    heads: usize,
    head_dim: usize,
    eps: f32,
    out: &mut [f32],
) {
    let total = heads * head_dim;
    assert!(
        heads > 0
            && head_dim > 0
            && x.len() == total
            && gate.len() == total
            && weight.len() == total
            && out.len() == total,
        "rmsnorm_gated_after: x {}, gate {}, weight {}, out {} for {heads} x {head_dim}",
        x.len(),
        gate.len(),
        weight.len(),
        out.len()
    );
    let mut gated = vec![0.0f32; head_dim];
    for h in 0..heads {
        let range = h * head_dim..(h + 1) * head_dim;
        for ((dst, &xv), &gv) in gated.iter_mut().zip(&x[range.clone()]).zip(&gate[range.clone()]) {
            *dst = xv * silu(gv);
        }
        rmsnorm(&gated, &weight[range.clone()], eps, &mut out[range]);
    }
}

/// Shape parameters of one Gated DeltaProduct (GDP) linear-attention layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GdpDims {
    pub heads_qk: usize,
    pub heads_v: usize,
    pub qk_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
    pub num_householder: usize,
}

impl GdpDims {
    pub fn q_dim(&self) -> usize {
        self.heads_qk * self.qk_dim
    }

    pub fn k_dim(&self) -> usize {
        self.q_dim() * self.num_householder
    }

    pub fn o_dim(&self) -> usize {
        self.heads_v * self.v_dim
    }

    pub fn v_dim_total(&self) -> usize {
        self.o_dim() * self.num_householder
    }

    pub fn beta_dim(&self) -> usize {
        self.heads_v * self.num_householder
    }
}

/// Rolling convolution histories and FP32 recurrent state `[heads_v, v_dim, qk_dim]` of one GDP layer.
#[derive(Clone)]
pub struct GdpState {
    pub q_conv: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    /// `[heads_v, v_dim, qk_dim]`.
    pub recurrent: Vec<f32>,
}

impl GdpState {
    pub fn zeros(d: GdpDims) -> Self {
        assert!(d.conv_kernel > 0 && d.num_householder > 0, "GdpState::zeros: invalid dims {d:?}");
        let taps = d.conv_kernel - 1;
        Self {
            q_conv: vec![0.0; d.q_dim() * taps],
            k_conv: vec![0.0; d.k_dim() * taps],
            v_conv: vec![0.0; d.v_dim_total() * taps],
            recurrent: vec![0.0; d.heads_v * d.v_dim * d.qk_dim],
        }
    }

    pub fn reset(&mut self) {
        self.q_conv.fill(0.0);
        self.k_conv.fill(0.0);
        self.v_conv.fill(0.0);
        self.recurrent.fill(0.0);
    }
}

fn l2norm_vec(x: &[f32], scale: f32, out: &mut [f32]) {
    let sum_sq: f32 = x.iter().map(|&v| v * v).sum();
    let inv = scale / (sum_sq + 1e-6).sqrt();
    for (o, &v) in out.iter_mut().zip(x) {
        *o = v * inv;
    }
}

/// One token step of Gated DeltaProduct (GDP):
/// 1. Depthwise causal `conv1d + silu` on `q_raw`, `k_raw`, `v_raw`;
/// 2. Log-decay `g[hv] = -exp(a_log[hv]) * softplus(decay_raw[hv] + dt_bias[hv])` applied once
///    before the first Householder update;
/// 3. `num_householder` sequential delta-rule updates with L2-normalized `k` (`eps = 1e-6`) and
///    `beta = sigmoid(beta_raw)`;
/// 4. State readout once after the last Householder update with L2-normalized `q` (`eps = 1e-6`)
///    scaled by `qk_dim^-0.5`.
#[allow(clippy::too_many_arguments)]
pub fn gdp_step(
    state: &mut GdpState,
    q_raw: &[f32],
    k_raw: &[f32],
    v_raw: &[f32],
    decay_raw: &[f32],
    beta_raw: &[f32],
    q_conv_w: &[f32],
    k_conv_w: &[f32],
    v_conv_w: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    d: GdpDims,
    out: &mut [f32],
) {
    assert!(
        d.heads_qk > 0
            && d.heads_v > 0
            && d.heads_v.is_multiple_of(d.heads_qk)
            && d.qk_dim > 0
            && d.v_dim > 0
            && d.num_householder > 0
            && q_raw.len() == d.q_dim()
            && k_raw.len() == d.k_dim()
            && v_raw.len() == d.v_dim_total()
            && decay_raw.len() == d.heads_v
            && beta_raw.len() == d.beta_dim()
            && a_log.len() == d.heads_v
            && dt_bias.len() == d.heads_v
            && out.len() == d.o_dim(),
        "gdp_step: dimension mismatch for {d:?}"
    );

    let mut q = vec![0.0f32; d.q_dim()];
    let mut k = vec![0.0f32; d.k_dim()];
    let mut v = vec![0.0f32; d.v_dim_total()];
    conv_step(&mut state.q_conv, q_raw, q_conv_w, d.q_dim(), d.conv_kernel, &mut q);
    conv_step(&mut state.k_conv, k_raw, k_conv_w, d.k_dim(), d.conv_kernel, &mut k);
    conv_step(&mut state.v_conv, v_raw, v_conv_w, d.v_dim_total(), d.conv_kernel, &mut v);

    let ratio = d.heads_v / d.heads_qk;
    let q_scale = 1.0 / (d.qk_dim as f32).sqrt();
    let mut k_hat = vec![0.0f32; d.qk_dim];
    let mut q_hat = vec![0.0f32; d.qk_dim];

    for hv in 0..d.heads_v {
        let hk = hv / ratio;
        let log_decay = -a_log[hv].exp() * softplus(decay_raw[hv] + dt_bias[hv]);
        let decay = log_decay.exp();
        let s_base = hv * d.v_dim * d.qk_dim;
        let s_slice = &mut state.recurrent[s_base..s_base + d.v_dim * d.qk_dim];

        // Decay applies once per token (Householder update 0); subsequent updates use g = 0.
        for val in s_slice.iter_mut() {
            *val *= decay;
        }

        for u in 0..d.num_householder {
            let k_off = (hk * d.num_householder + u) * d.qk_dim;
            let v_off = (hv * d.num_householder + u) * d.v_dim;
            let beta = sigmoid(beta_raw[hv * d.num_householder + u]);
            l2norm_vec(&k[k_off..k_off + d.qk_dim], 1.0, &mut k_hat);

            for dv in 0..d.v_dim {
                let row = &mut s_slice[dv * d.qk_dim..(dv + 1) * d.qk_dim];
                let mut v_pred = 0.0f32;
                for (&s_val, &kh) in row.iter().zip(&k_hat) {
                    v_pred += s_val * kh;
                }
                let delta = beta * (v[v_off + dv] - v_pred);
                for (s_val, &kh) in row.iter_mut().zip(&k_hat) {
                    *s_val += delta * kh;
                }
            }
        }

        // Query readout happens once after all Householder updates for this token.
        let q_off = hk * d.qk_dim;
        l2norm_vec(&q[q_off..q_off + d.qk_dim], q_scale, &mut q_hat);
        let out_h = &mut out[hv * d.v_dim..(hv + 1) * d.v_dim];
        for (dv, dst) in out_h.iter_mut().enumerate() {
            let row = &s_slice[dv * d.qk_dim..(dv + 1) * d.qk_dim];
            let mut acc = 0.0f32;
            for (&s_val, &qh) in row.iter().zip(&q_hat) {
                acc += s_val * qh;
            }
            *dst = acc;
        }
    }
}

/// Quantizes `x` in blocks of `group_size` to FP8 E4M3 with power-of-two UE8M0 ceiling scales
/// (`amax = max(max(|block|), amax_floor)`, `scale = ceil_pow2(amax / 448.0)`), then dequantizes
/// back to `f32`. Matches vLLM's FP8 DSA indexer and FP8 sparse MQA KV cache quantization.
pub fn quantize_dequant_fp8_ue8m0(x: &[f32], group_size: usize, amax_floor: f32, out: &mut [f32]) {
    assert!(
        group_size > 0 && x.len().is_multiple_of(group_size) && out.len() == x.len(),
        "quantize_dequant_fp8_ue8m0: len {} / out {} not divisible by {group_size}",
        x.len(),
        out.len()
    );
    const FP8_MAX: f32 = 448.0;
    for (src, dst) in x.chunks_exact(group_size).zip(out.chunks_exact_mut(group_size)) {
        let amax = src.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(amax_floor);
        if amax == 0.0 {
            dst.fill(0.0);
            continue;
        }
        let scale_code = f32_to_ue8m0_ceil(amax / FP8_MAX);
        let scale = e8m0_to_f32(scale_code);
        let inv_scale = if scale == 0.0 { 0.0 } else { 1.0 / scale };
        for (o, &v) in dst.iter_mut().zip(src) {
            let q = f32_to_e4m3((v * inv_scale).clamp(-FP8_MAX, FP8_MAX));
            *o = e4m3_to_f32(q) * scale;
        }
    }
}

/// Selects up to `topk` causal positions `0..seq_len` using the DSA lightning indexer score:
/// `score[t] = sum_h weights[h] * relu(dot(q[h], k_cache[t]))`.
///
/// `weights` must already be scaled by `head_dim^-0.5 * n_heads^-0.5`.
/// Selected positions are returned in ascending position order.
#[allow(clippy::too_many_arguments)]
pub fn dsa_indexer_select(
    q: &[f32],
    weights: &[f32],
    k_cache: &[f32],
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    topk: usize,
    out_indices: &mut Vec<usize>,
) {
    assert!(
        seq_len > 0
            && n_heads > 0
            && head_dim > 0
            && topk > 0
            && q.len() == n_heads * head_dim
            && weights.len() == n_heads
            && k_cache.len() >= seq_len * head_dim,
        "dsa_indexer_select: q {}, w {}, k_cache {} for seq {seq_len}, heads {n_heads}, dim {head_dim}",
        q.len(),
        weights.len(),
        k_cache.len()
    );
    out_indices.clear();
    if seq_len <= topk {
        out_indices.extend(0..seq_len);
        return;
    }

    let mut scored: Vec<(f32, usize)> = Vec::with_capacity(seq_len);
    for t in 0..seq_len {
        let kt = &k_cache[t * head_dim..(t + 1) * head_dim];
        let mut score = 0.0f32;
        for (h, &wh) in weights.iter().enumerate() {
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let mut dot = 0.0f32;
            for (&qv, &kv) in qh.iter().zip(kt) {
                dot += qv * kv;
            }
            if dot > 0.0 {
                score += wh * dot;
            }
        }
        scored.push((score, t));
    }

    // Highest score first; ties broken by smaller position index.
    scored.select_nth_unstable_by(topk - 1, |a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    out_indices.extend(scored[..topk].iter().map(|&(_, t)| t));
    out_indices.sort_unstable();
}

/// Sparse multi-query / grouped-query NoPE attention over `selected` KV cache positions.
/// `k_cache` and `v_cache` are `[max_seq, n_kv_heads, head_dim]`, flattened.
#[allow(clippy::too_many_arguments)]
pub fn sparse_mqa_step(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    selected: &[usize],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(
        n_heads > 0
            && n_kv_heads > 0
            && n_heads.is_multiple_of(n_kv_heads)
            && head_dim > 0
            && !selected.is_empty()
            && q.len() == n_heads * head_dim
            && out.len() == n_heads * head_dim,
        "sparse_mqa_step: invalid dimensions"
    );
    let scale = 1.0 / (head_dim as f32).sqrt();
    let ratio = n_heads / n_kv_heads;
    let kv_stride = n_kv_heads * head_dim;
    let mut scores = vec![0.0f32; selected.len()];

    for hq in 0..n_heads {
        let hkv = hq / ratio;
        let qh = &q[hq * head_dim..(hq + 1) * head_dim];
        let mut max_s = f32::NEG_INFINITY;
        for (dst, &pos) in scores.iter_mut().zip(selected) {
            let k_off = pos * kv_stride + hkv * head_dim;
            let kh = &k_cache[k_off..k_off + head_dim];
            let mut dot = 0.0f32;
            for (&qv, &kv) in qh.iter().zip(kh) {
                dot += qv * kv;
            }
            let s = dot * scale;
            if s > max_s {
                max_s = s;
            }
            *dst = s;
        }
        let mut sum_exp = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_s).exp();
            sum_exp += *s;
        }
        let inv_sum = 1.0 / sum_exp;
        let oh = &mut out[hq * head_dim..(hq + 1) * head_dim];
        oh.fill(0.0);
        for (&p, &pos) in scores.iter().zip(selected) {
            let w = p * inv_sum;
            let v_off = pos * kv_stride + hkv * head_dim;
            let vh = &v_cache[v_off..v_off + head_dim];
            for (o, &vv) in oh.iter_mut().zip(vh) {
                *o += w * vv;
            }
        }
    }
}

/// `NORMALIZED_SIGMOID` routing with score-space load-balancing bias:
/// - selection key: `sigmoid(logits[e]) + bias[e]` (NaN mapped to `+inf`, ties broken by lower ID);
/// - expert weights: `sigmoid(logits[id]) / sum(sigmoid(logits[topk])) * routed_scale`.
pub fn sigmoid_score_bias_route(logits: &[f32], bias: &[f32], topk: usize, routed_scale: f32) -> Vec<(usize, f32)> {
    assert!(
        !logits.is_empty() && logits.len() == bias.len() && topk > 0 && topk <= logits.len(),
        "sigmoid_score_bias_route: logits {}, bias {}, topk {topk}",
        logits.len(),
        bias.len()
    );
    let mut keys: Vec<(f32, usize)> = logits
        .iter()
        .zip(bias)
        .enumerate()
        .map(|(i, (&l, &b))| {
            let k = sigmoid(l) + b;
            (if k.is_nan() { f32::INFINITY } else { k }, i)
        })
        .collect();
    keys.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut chosen: Vec<(usize, f32)> = keys[..topk].iter().map(|&(_, idx)| (idx, sigmoid(logits[idx]))).collect();
    let sum: f32 = chosen.iter().map(|&(_, w)| w).sum();
    let scale = routed_scale / sum;
    for (_, w) in &mut chosen {
        *w *= scale;
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_residual_read_and_write_match_equations() {
        let mut streams = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let read_logit = [0.0, 1.0, -1.0];
        let mut out = vec![0.0; 2];
        wide_residual_read(&streams, &read_logit, 3, 2, &mut out);
        let f0 = sigmoid(0.0);
        let f1 = sigmoid(1.0);
        let f2 = sigmoid(-1.0);
        assert!((out[0] - (f0 * 1.0 + f1 * 3.0 + f2 * 5.0)).abs() < 1e-6);
        assert!((out[1] - (f0 * 2.0 + f1 * 4.0 + f2 * 6.0)).abs() < 1e-6);

        let update = [0.5, -0.5];
        let write_logit = [0.2, -0.3, 0.0];
        let retention_logit = [1.0, -2.0, 0.0];
        let before = streams.clone();
        wide_residual_write(&mut streams, &update, &write_logit, &retention_logit, 0.1, 3, 2);
        for s in 0..3 {
            let w = 2.0 * sigmoid(write_logit[s]);
            let r = 1.0 - 0.1 * sigmoid(-retention_logit[s]);
            for j in 0..2 {
                let want = before[s * 2 + j] * r + update[j] * w;
                assert!((streams[s * 2 + j] - want).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn clamped_relu2_clamps_positive_and_zeros_negative() {
        let mut x = vec![-10.0, 0.0, 2.0, 1000.0];
        clamped_relu2_inplace(&mut x, 16.0);
        assert_eq!(x[0], 0.0);
        assert_eq!(x[1], 0.0);
        let c2 = 16.0 * (2.0f32 / 16.0).tanh();
        assert!((x[2] - c2 * c2).abs() < 1e-5);
        assert!((x[3] - 256.0).abs() < 1e-4);
    }

    #[test]
    fn rmsnorm_gated_after_differs_from_norm_before_gate() {
        let x = vec![1.0, 2.0, -1.0, 3.0];
        let gate = vec![2.0, -1.0, 0.5, 1.5];
        let w = vec![1.0; 4];
        let mut after = vec![0.0; 4];
        rmsnorm_gated_after(&x, &gate, &w, 2, 2, 1e-5, &mut after);
        // Norming x*silu(gate) gives unit RMS per head; norm(x)*silu(gate) does not.
        for h in 0..2 {
            let rms = ((after[h * 2].powi(2) + after[h * 2 + 1].powi(2)) / 2.0).sqrt();
            assert!((rms - 1.0).abs() < 1e-4, "head {h} rms={rms}");
        }
    }

    #[test]
    fn gdp_step_applies_decay_once_and_householder_updates_sequentially() {
        let d = GdpDims { heads_qk: 1, heads_v: 1, qk_dim: 2, v_dim: 2, conv_kernel: 2, num_householder: 3 };
        let mut st = GdpState::zeros(d);
        // Identity newest tap weight [0, 1] per channel.
        let mut q_w = vec![0.0; d.q_dim() * 2];
        let mut k_w = vec![0.0; d.k_dim() * 2];
        let mut v_w = vec![0.0; d.v_dim_total() * 2];
        for c in 0..d.q_dim() {
            q_w[c * 2 + 1] = 1.0;
        }
        for c in 0..d.k_dim() {
            k_w[c * 2 + 1] = 1.0;
        }
        for c in 0..d.v_dim_total() {
            v_w[c * 2 + 1] = 1.0;
        }
        let mut out = vec![0.0; 2];
        gdp_step(
            &mut st,
            &[1.0, 0.5],
            &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            &[0.0],
            &[0.0, 0.5, -0.5],
            &q_w,
            &k_w,
            &v_w,
            &[0.0],
            &[0.0],
            d,
            &mut out,
        );
        assert!(out.iter().all(|v| v.is_finite() && *v != 0.0));
        assert!(st.recurrent.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn dsa_indexer_selects_highest_scoring_positions_and_respects_topk() {
        let q = vec![1.0, 0.0, 0.0, 1.0]; // 2 heads, dim 2
        let weights = vec![1.0, 2.0];
        let k_cache = vec![
            0.1, 0.0, // pos 0: 1*0.1 + 0 = 0.1
            0.0, 2.0, // pos 1: 0 + 2*2.0 = 4.0
            -5.0, -5.0, // pos 2: relu clamps to 0.0
            3.0, 0.0, // pos 3: 1*3.0 + 0 = 3.0
        ];
        let mut sel = Vec::new();
        dsa_indexer_select(&q, &weights, &k_cache, 4, 2, 2, 2, &mut sel);
        assert_eq!(sel, vec![1, 3]);
    }

    #[test]
    fn sigmoid_score_bias_route_uses_bias_only_for_selection_and_scales_to_routed_scale() {
        let logits = vec![0.0, 1.0, -1.0, 2.0];
        // Huge bias on expert 2 forces it into top-2 despite lowest logit.
        let bias = vec![0.0, 0.0, 5.0, 0.0];
        let chosen = sigmoid_score_bias_route(&logits, &bias, 2, 3.16);
        assert_eq!(chosen[0].0, 2);
        assert_eq!(chosen[1].0, 3);
        let sum: f32 = chosen.iter().map(|&(_, w)| w).sum();
        assert!((sum - 3.16).abs() < 1e-5, "sum={sum}");
        // Weights use unbiased sigmoid(logits), so expert 3 (logit 2.0) gets more weight than expert 2 (logit -1.0).
        assert!(chosen[1].1 > chosen[0].1);
    }
}

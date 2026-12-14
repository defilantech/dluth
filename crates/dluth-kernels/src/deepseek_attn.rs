//! DeepSeek-V4.1 attention reference kernels: YaRN interleaved RoPE (forward and inverse),
//! softmax-gated KV compressor, two-level sparse indexer with block candidate pre-filtering,
//! sink-normalized latent sparse attention, and grouped low-rank output projection.
//!
//! Matches `Attention`, `Compressor`, `Indexer`, `select_candidate_blocks`, `precompute_freqs_cis`,
//! `apply_rotary_emb`, and `sparse_attn` in `DeepSeek-V4.1-Flash-1214/inference/model.py` and `kernel.py`.

use crate::blockfloat::act_quant_fp8_ue8m0_inplace;
use crate::cpu::rmsnorm;
use crate::hyperconn::matvec;
use std::f32::consts::PI;

/// Computes inverse rotary frequencies (`[rope_dim / 2]`) with optional YaRN scaling.
///
/// Pass `original_seq_len == 0` to disable YaRN (used by pure sliding-window layers with
/// `compress_ratio == 0`). When `original_seq_len > 0`, applies DeepSeek-V4.1's linear-ramp
/// YaRN blend between `beta_fast` and `beta_slow`.
pub fn yarn_inv_freqs(
    rope_dim: usize,
    original_seq_len: usize,
    base: f32,
    factor: f32,
    beta_fast: f32,
    beta_slow: f32,
) -> Vec<f32> {
    assert!(rope_dim > 0 && rope_dim.is_multiple_of(2), "deepseek_attn::yarn_inv_freqs: rope_dim {rope_dim}");
    let half = rope_dim / 2;
    let mut freqs: Vec<f32> = (0..half).map(|i| 1.0 / base.powf((2 * i) as f32 / rope_dim as f32)).collect();
    if original_seq_len > 0 {
        let orig = original_seq_len as f32;
        let corrected_dim =
            |rotations: f32| (rope_dim as f32) * (orig / (rotations * 2.0 * PI)).ln() / (2.0 * base.ln());
        let low = corrected_dim(beta_fast).floor().max(0.0);
        let high = corrected_dim(beta_slow).ceil().min((rope_dim - 1) as f32);
        let span = (high - low).max(1e-3);
        for (i, freq) in freqs.iter_mut().enumerate() {
            let ramp = ((i as f32 - low) / span).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            *freq = (*freq / factor) * (1.0 - smooth) + *freq * smooth;
        }
    }
    freqs
}

/// Applies interleaved rotary embedding to the **trailing** `rope_dim` elements of each head
/// (`head_dim - rope_dim .. head_dim`), taking adjacent pairs `(v[2i], v[2i+1])` as complex numbers.
///
/// When `inverse` is true, conjugates the rotation (`freqs_cis.conj()`), matching
/// `apply_rotary_emb(o[..., -rd:], freqs_cis, True)` in `model.py:782`.
pub fn apply_interleaved_rope_inplace(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    rope_dim: usize,
    pos: usize,
    inv_freqs: &[f32],
    inverse: bool,
) {
    let half = rope_dim / 2;
    assert!(
        heads > 0
            && rope_dim <= head_dim
            && rope_dim.is_multiple_of(2)
            && inv_freqs.len() == half
            && x.len() == heads * head_dim,
        "deepseek_attn::apply_interleaved_rope_inplace: x {} for {heads} x {head_dim}, rope {rope_dim}, freqs {}",
        x.len(),
        inv_freqs.len()
    );
    let start = head_dim - rope_dim;
    let pos_f = pos as f32;
    for h in 0..heads {
        let tail = &mut x[h * head_dim + start..(h + 1) * head_dim];
        for (i, &freq) in inv_freqs.iter().enumerate() {
            let (s, c) = (pos_f * freq).sin_cos();
            let s = if inverse { -s } else { s };
            let a = tail[2 * i];
            let b = tail[2 * i + 1];
            tail[2 * i] = a * c - b * s;
            tail[2 * i + 1] = a * s + b * c;
        }
    }
}

/// Per-layer decode state for a `Compressor` with `compress_ratio > 1` (holds the trailing
/// incomplete group across tokens).
#[derive(Clone, Debug)]
pub struct CompressorState {
    pub ratio: usize,
    pub head_dim: usize,
    /// `[ratio * head_dim]` accumulated pre-norm KV vectors for the current group.
    pub kv_state: Vec<f32>,
    /// `[ratio * head_dim]` gate logits for the current group.
    pub score_state: Vec<f32>,
}

impl CompressorState {
    pub fn new(ratio: usize, head_dim: usize) -> Self {
        assert!(ratio >= 1 && head_dim > 0, "CompressorState: ratio {ratio}, head_dim {head_dim}");
        Self {
            ratio,
            head_dim,
            kv_state: vec![0.0; ratio * head_dim],
            score_state: vec![f32::NEG_INFINITY; ratio * head_dim],
        }
    }

    pub fn reset(&mut self) {
        self.kv_state.fill(0.0);
        self.score_state.fill(f32::NEG_INFINITY);
    }

    /// Feeds one token's projected `kv` and `score` (`[head_dim]` each) at sequence position `pos`.
    ///
    /// When the group completes (`(pos + 1) % ratio == 0`), pools the `ratio` tokens per channel
    /// via softmax over `score_state`, applies RMSNorm with `norm_weight` and `eps`, and returns
    /// the pre-RoPE compressed latent. Returns `None` while the group is still incomplete.
    pub fn push_token(
        &mut self,
        pos: usize,
        kv: &[f32],
        score: Option<&[f32]>,
        norm_weight: &[f32],
        eps: f32,
    ) -> Option<Vec<f32>> {
        assert_eq!(kv.len(), self.head_dim, "CompressorState::push_token: kv len");
        assert_eq!(norm_weight.len(), self.head_dim, "CompressorState::push_token: norm len");
        if self.ratio == 1 {
            let mut out = vec![0.0f32; self.head_dim];
            rmsnorm(kv, norm_weight, eps, &mut out);
            return Some(out);
        }
        let score = score.expect("CompressorState::push_token: score required when ratio > 1");
        assert_eq!(score.len(), self.head_dim, "CompressorState::push_token: score len");
        let slot = pos % self.ratio;
        let off = slot * self.head_dim;
        self.kv_state[off..off + self.head_dim].copy_from_slice(kv);
        self.score_state[off..off + self.head_dim].copy_from_slice(score);
        if !(pos + 1).is_multiple_of(self.ratio) {
            return None;
        }
        let mut pooled = vec![0.0f32; self.head_dim];
        for (d, slot) in pooled.iter_mut().enumerate() {
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..self.ratio {
                max_s = max_s.max(self.score_state[s * self.head_dim + d]);
            }
            let mut sum_exp = 0.0f32;
            let mut acc = 0.0f32;
            for s in 0..self.ratio {
                let e = (self.score_state[s * self.head_dim + d] - max_s).exp();
                sum_exp += e;
                acc += e * self.kv_state[s * self.head_dim + d];
            }
            *slot = acc / sum_exp;
        }
        let mut out = vec![0.0f32; self.head_dim];
        rmsnorm(&pooled, norm_weight, eps, &mut out);
        Some(out)
    }
}

/// Computes raw indexer scores for one query against `compress_len` compressed keys.
///
/// `q` is `[index_n_heads * index_head_dim]` (already RoPE'd and FP4-quantized), `index_k` is
/// `[compress_len * index_head_dim]` (already RoPE'd and FP4-quantized), and `weights` is
/// `[index_n_heads]` (`weights_proj(x) * index_head_dim^-0.5 * index_n_heads^-0.5`).
pub fn indexer_scores(
    q: &[f32],
    index_k: &[f32],
    weights: &[f32],
    index_n_heads: usize,
    index_head_dim: usize,
    compress_len: usize,
    out: &mut [f32],
) {
    assert!(
        q.len() == index_n_heads * index_head_dim
            && weights.len() == index_n_heads
            && index_k.len() >= compress_len * index_head_dim
            && out.len() == compress_len,
        "deepseek_attn::indexer_scores: shape mismatch"
    );
    for (t, score) in out.iter_mut().enumerate() {
        let k = &index_k[t * index_head_dim..(t + 1) * index_head_dim];
        let mut total = 0.0f32;
        for (h, &w) in weights.iter().enumerate() {
            let qh = &q[h * index_head_dim..(h + 1) * index_head_dim];
            let dot: f32 = qh.iter().zip(k).map(|(a, b)| a * b).sum();
            total += dot.max(0.0) * w;
        }
        *score = total;
    }
}

/// Level-one candidate block selection (`select_candidate_blocks` in `model.py:584-612`).
///
/// Groups `logits[..compress_len]` into blocks of `block_size` scored by block maximum, pins
/// the newest reachable block `(compress_len - 1) / block_size` to `+inf`, selects the top
/// `topk_blocks` blocks with score `> -inf`, and expands the selection back to a per-position
/// boolean mask of length `compress_len`.
pub fn select_candidate_blocks(
    logits: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    assert!(
        block_size > 0 && topk_blocks > 0 && logits.len() >= compress_len,
        "deepseek_attn::select_candidate_blocks: compress_len {compress_len}, topk {topk_blocks}, block {block_size}"
    );
    if compress_len == 0 {
        return Vec::new();
    }
    let num_blocks = compress_len.div_ceil(block_size);
    let mut block_scores = vec![f32::NEG_INFINITY; num_blocks];
    for (i, &v) in logits[..compress_len].iter().enumerate() {
        let b = i / block_size;
        if v > block_scores[b] {
            block_scores[b] = v;
        }
    }
    let last_block = (compress_len - 1) / block_size;
    block_scores[last_block] = f32::INFINITY;

    let mut order: Vec<usize> = (0..num_blocks).collect();
    order.sort_by(|&a, &b| block_scores[b].total_cmp(&block_scores[a]));
    order.truncate(topk_blocks.min(num_blocks));

    let mut keep_block = vec![false; num_blocks];
    for b in order {
        if block_scores[b] > f32::NEG_INFINITY {
            keep_block[b] = true;
        }
    }
    (0..compress_len).map(|i| keep_block[i / block_size]).collect()
}

/// Selects up to `topk` highest-scoring reachable compressed positions from `scores[..compress_len]`,
/// optionally restricted to `candidates`, sorts them in ascending position order, and shifts each
/// valid index by `offset`. Unreachable / filtered positions become `-1`.
pub fn select_topk_compressed(
    scores: &[f32],
    compress_len: usize,
    candidates: Option<&[bool]>,
    topk: usize,
    offset: usize,
) -> Vec<i32> {
    assert!(scores.len() >= compress_len, "deepseek_attn::select_topk_compressed: scores len");
    if let Some(mask) = candidates {
        assert!(mask.len() >= compress_len, "deepseek_attn::select_topk_compressed: mask len");
    }
    if compress_len == 0 || topk == 0 {
        return Vec::new();
    }
    let k = topk.min(compress_len);
    let eff = |i: usize| -> f32 {
        if candidates.is_some_and(|m| !m[i]) {
            f32::NEG_INFINITY
        } else {
            scores[i]
        }
    };
    let mut order: Vec<usize> = (0..compress_len).collect();
    order.sort_by(|&a, &b| eff(b).total_cmp(&eff(a)));
    order.truncate(k);
    order.sort_unstable();
    order.into_iter().map(|i| if eff(i) > f32::NEG_INFINITY { (i + offset) as i32 } else { -1 }).collect()
}

/// Sliding-window slot indices for one query at `pos` inside a ring buffer of `window_size` slots.
///
/// Returns `[window_size]` slot indices oldest-first during decode (or causal slots `0..=pos`
/// when `pos < window_size`), with `-1` for unfilled ring entries.
pub fn window_slot_indices(window_size: usize, pos: usize) -> Vec<i32> {
    assert!(window_size > 0, "deepseek_attn::window_slot_indices: window_size must be positive");
    let oldest = pos % window_size + 1;
    (oldest..window_size).chain(0..oldest).map(|slot| if slot <= pos { slot as i32 } else { -1 }).collect()
}

/// Sink-normalized sparse latent attention for one query token across `heads` query heads.
///
/// `q` is `[heads * head_dim]`, `kv` is `[total_slots * head_dim]` (sliding window followed by
/// compressed KV), `attn_sink` is `[heads]`, and `idxs` lists the slot indices to attend to
/// (`-1` entries are skipped). Matches `sparse_attn_kernel` in `inference/kernel.py:350-388`,
/// including the `-1e30` finite maximum bound so an all-`-1` row yields zeros rather than NaN.
#[allow(clippy::too_many_arguments)]
pub fn sparse_attn_token(
    q: &[f32],
    kv: &[f32],
    attn_sink: &[f32],
    idxs: &[i32],
    heads: usize,
    head_dim: usize,
    out: &mut [f32],
) {
    assert!(
        heads > 0
            && head_dim > 0
            && q.len() == heads * head_dim
            && attn_sink.len() == heads
            && out.len() == heads * head_dim
            && kv.len().is_multiple_of(head_dim),
        "deepseek_attn::sparse_attn_token: shape mismatch"
    );
    let total_slots = kv.len() / head_dim;
    let scale = (head_dim as f32).powf(-0.5);
    let mut logits = Vec::with_capacity(idxs.len());

    for h in 0..heads {
        let qh = &q[h * head_dim..(h + 1) * head_dim];
        let oh = &mut out[h * head_dim..(h + 1) * head_dim];
        oh.fill(0.0);
        logits.clear();

        let mut max_s = -1e30f32;
        for &idx in idxs {
            if idx < 0 {
                logits.push(f32::NEG_INFINITY);
                continue;
            }
            let slot = idx as usize;
            assert!(slot < total_slots, "deepseek_attn::sparse_attn_token: slot {slot} >= {total_slots}");
            let kv_row = &kv[slot * head_dim..(slot + 1) * head_dim];
            let s = qh.iter().zip(kv_row).map(|(a, b)| a * b).sum::<f32>() * scale;
            if s > max_s {
                max_s = s;
            }
            logits.push(s);
        }

        let mut sum_exp = (attn_sink[h] - max_s).exp();
        for (&idx, &s) in idxs.iter().zip(&logits) {
            if idx < 0 {
                continue;
            }
            let p = (s - max_s).exp();
            sum_exp += p;
            let kv_row = &kv[idx as usize * head_dim..(idx as usize + 1) * head_dim];
            for (o, &v) in oh.iter_mut().zip(kv_row) {
                *o += p * v;
            }
        }
        let inv = 1.0 / sum_exp;
        for o in oh.iter_mut() {
            *o *= inv;
        }
    }
}

/// Block-diagonal grouped output projection `wo_a` matching `model.py:786-789`.
///
/// Quantizes `o` (`[o_groups * group_in]`) in place with block-32 FP8 UE8M0, then multiplies
/// each group `g`'s slice `[group_in]` by `wo_a[g]` (`[o_lora_rank, group_in]`) into
/// `out[g * o_lora_rank .. (g + 1) * o_lora_rank]`.
pub fn grouped_wo_a(
    o: &mut [f32],
    wo_a_f32: &[f32],
    o_groups: usize,
    group_in: usize,
    o_lora_rank: usize,
    out: &mut [f32],
) {
    assert!(
        o_groups > 0
            && group_in > 0
            && o_lora_rank > 0
            && o.len() == o_groups * group_in
            && wo_a_f32.len() == o_groups * o_lora_rank * group_in
            && out.len() == o_groups * o_lora_rank,
        "deepseek_attn::grouped_wo_a: shape mismatch"
    );
    act_quant_fp8_ue8m0_inplace(o);
    let per_w = o_lora_rank * group_in;
    for g in 0..o_groups {
        matvec(
            &wo_a_f32[g * per_w..(g + 1) * per_w],
            o_lora_rank,
            group_in,
            &o[g * group_in..(g + 1) * group_in],
            &mut out[g * o_lora_rank..(g + 1) * o_lora_rank],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forward_and_inverse_interleaved_rope_cancel_exactly() {
        let freqs = yarn_inv_freqs(8, 65536, 160000.0, 16.0, 32.0, 1.0);
        let orig: Vec<f32> = (0..32).map(|i| (i as f32 * 0.27).sin()).collect();
        let mut x = orig.clone();
        apply_interleaved_rope_inplace(&mut x, 2, 16, 8, 42, &freqs, false);
        // Leading non-RoPE dimensions (0..8 of each head) are untouched.
        assert_eq!(&x[0..8], &orig[0..8]);
        assert_eq!(&x[16..24], &orig[16..24]);
        // Trailing RoPE dimensions actually rotated.
        assert_ne!(&x[8..16], &orig[8..16]);
        // Applying inverse RoPE at the same position restores the original vector.
        apply_interleaved_rope_inplace(&mut x, 2, 16, 8, 42, &freqs, true);
        for (a, b) in x.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-5, "{a} vs {b}");
        }
    }

    #[test]
    fn compressor_ratio_2_emits_only_on_complete_groups_with_softmax_pooling() {
        let mut st = CompressorState::new(2, 4);
        let w = [1.0f32; 4];
        assert!(st.push_token(0, &[1.0, 2.0, 3.0, 4.0], Some(&[0.0, 0.0, 0.0, 0.0]), &w, 1e-20).is_none());
        let out = st.push_token(1, &[5.0, 6.0, 7.0, 8.0], Some(&[0.0, 0.0, 0.0, 0.0]), &w, 1e-20).unwrap();
        // Equal scores -> average [3, 4, 5, 6], then RMSNorm.
        let avg = [3.0f32, 4.0, 5.0, 6.0];
        let mut want = [0.0f32; 4];
        rmsnorm(&avg, &w, 1e-20, &mut want);
        for (a, b) in out.iter().zip(&want) {
            assert!((a - b).abs() < 1e-6, "{a} vs {b}");
        }
    }

    #[test]
    fn candidate_blocks_pins_the_newest_partial_block_even_with_low_score() {
        // 10 positions -> 3 blocks of 4: [0..4], [4..8], [8..10] (last block has low score -10).
        let logits = [5.0, 1.0, 1.0, 1.0, 9.0, 1.0, 1.0, 1.0, -10.0, -10.0];
        let mask = select_candidate_blocks(&logits, 10, 2, 4);
        // Block 2 (positions 8..10) is pinned; block 1 (score 9) beats block 0 (score 5).
        assert_eq!(mask, [false, false, false, false, true, true, true, true, true, true]);
    }

    #[test]
    fn sparse_attn_sink_dilutes_weight_and_all_masked_row_returns_zero() {
        // 1 head, head_dim = 2, 1 slot [1, 0], q = [0, 0] -> dot = 0, exp(0) = 1.
        // With attn_sink = 0, sum_exp = 1 + exp(0) = 2 -> out = [0.5, 0.0].
        let mut out = [0.0f32; 2];
        sparse_attn_token(&[0.0, 0.0], &[1.0, 0.0], &[0.0], &[0], 1, 2, &mut out);
        assert!((out[0] - 0.5).abs() < 1e-6 && out[1].abs() < 1e-6, "{out:?}");

        // All-masked row returns zeros, not NaN.
        sparse_attn_token(&[1.0, 2.0], &[1.0, 0.0], &[0.0], &[-1, -1], 1, 2, &mut out);
        assert_eq!(out, [0.0, 0.0]);
    }
}

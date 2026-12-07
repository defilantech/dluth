//! CPU reference operations for the DFlash2 parallel block-diffusion drafter.
//!
//! Each primitive here is the plainest `f32` reference for one piece of a DFlash2 draft pass:
//! grouped dynamic causal convolutions around each sublayer, deterministic top-k candidate
//! extraction, and the low-rank predecessor-conditioned bilinear candidate selector. Every
//! CUDA kernel in `dluth-cuda` is checked against these functions.

use dluth_core::bf16_to_f32;

/// Grouped dynamic causal convolution across one draft block of `block_size` positions.
///
/// - `hidden`: `[block_size, hidden_size]`
/// - `delta`: `[block_size, kernel_size, num_groups]` dynamic group corrections for this side
/// - `base_kernel`: `[kernel_size, hidden_size]` static base taps for this side
/// - `out`: `[block_size, hidden_size]`
///
/// For each position `t`, group `g`, channel `c = g * group_size + i`:
/// `out[t, c] = sum_{tap=0..kernel_size, t >= tap} (base_kernel[tap, c] + delta[t, tap, g]) * hidden[t - tap, c]`.
#[allow(clippy::too_many_arguments)]
pub fn grouped_causal_conv(
    hidden: &[f32],
    delta: &[f32],
    base_kernel: &[f32],
    block_size: usize,
    hidden_size: usize,
    kernel_size: usize,
    group_size: usize,
    out: &mut [f32],
) {
    assert!(block_size > 0 && hidden_size > 0 && kernel_size > 0 && group_size > 0);
    assert!(hidden_size.is_multiple_of(group_size), "grouped_causal_conv: {hidden_size} not divisible by {group_size}");
    let num_groups = hidden_size / group_size;
    assert_eq!(hidden.len(), block_size * hidden_size, "grouped_causal_conv: hidden length");
    assert_eq!(delta.len(), block_size * kernel_size * num_groups, "grouped_causal_conv: delta length");
    assert_eq!(base_kernel.len(), kernel_size * hidden_size, "grouped_causal_conv: base_kernel length");
    assert_eq!(out.len(), block_size * hidden_size, "grouped_causal_conv: out length");

    for t in 0..block_size {
        for g in 0..num_groups {
            for i in 0..group_size {
                let c = g * group_size + i;
                let mut sum = 0.0f32;
                let taps = kernel_size.min(t + 1);
                for tap in 0..taps {
                    let coeff = base_kernel[tap * hidden_size + c] + delta[(t * kernel_size + tap) * num_groups + g];
                    sum += coeff * hidden[(t - tap) * hidden_size + c];
                }
                out[t * hidden_size + c] = sum;
            }
        }
    }
}

/// Extracts the top `k` `(token_id, logit)` pairs from `logits`, sorted descending by logit
/// with ties broken by the lower token index. Non-finite values sort after all finite values.
pub fn topk_candidates(logits: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    assert!(k > 0 && k <= logits.len(), "topk_candidates: k={k} outside 1..={}", logits.len());
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (idx, &val) in logits.iter().enumerate() {
        let id = idx as u32;
        if best.len() == k {
            let last = best[k - 1];
            if val < last.1 || (val == last.1 && id > last.0) || val.is_nan() {
                continue;
            }
        }
        let pos = best
            .iter()
            .position(|&(bid, bval)| {
                if bval.is_nan() {
                    !val.is_nan()
                } else if val.is_nan() {
                    false
                } else {
                    val > bval || (val == bval && id < bid)
                }
            })
            .unwrap_or(best.len());
        if pos < k {
            best.insert(pos, (id, val));
            if best.len() > k {
                best.pop();
            }
        }
    }
    let ids = best.iter().map(|&(id, _)| id).collect();
    let vals = best.iter().map(|&(_, v)| v).collect();
    (ids, vals)
}

/// One step of the low-rank bilinear candidate selector:
/// `score[c] = unary_logits[c] + sum_{r=0..rank} (pred_row[r] * h_proj[r]) * succ_rows[c, r]`.
///
/// Returns the selected candidate's token ID, breaking ties by lower candidate index.
pub fn candidate_selector_step(
    cand_ids: &[u32],
    unary_logits: &[f32],
    h_proj: &[f32],
    pred_row: &[f32],
    succ_rows: &[f32],
    rank: usize,
) -> u32 {
    let k = cand_ids.len();
    assert!(k > 0 && unary_logits.len() == k, "candidate_selector_step: k mismatch");
    assert!(rank > 0 && h_proj.len() == rank && pred_row.len() == rank, "candidate_selector_step: rank mismatch");
    assert_eq!(succ_rows.len(), k * rank, "candidate_selector_step: succ_rows mismatch");

    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    for c in 0..k {
        let succ = &succ_rows[c * rank..(c + 1) * rank];
        let mut transition = 0.0f32;
        for r in 0..rank {
            transition += (pred_row[r] * h_proj[r]) * succ[r];
        }
        let score = unary_logits[c] + transition;
        if score > best_score {
            best_score = score;
            best_idx = c;
        }
    }
    cand_ids[best_idx]
}

/// Walks the candidate lattice sequentially from `anchor` across `num_slots` proposal slots,
/// reading BF16 predecessor and successor codebooks (`[vocab, rank]`).
///
/// - `cand_ids`: `[num_slots, k]`
/// - `unary_logits`: `[num_slots, k]`
/// - `h_proj`: `[num_slots, rank]` (`hidden_projection @ hidden[slot]`)
/// - `pred_codebook`, `succ_codebook`: row-major BF16 `[vocab, rank]`
#[allow(clippy::too_many_arguments)]
pub fn candidate_selector_greedy_path(
    anchor: u32,
    cand_ids: &[u32],
    unary_logits: &[f32],
    h_proj: &[f32],
    pred_codebook: &[u8],
    succ_codebook: &[u8],
    num_slots: usize,
    k: usize,
    rank: usize,
    vocab: usize,
) -> Vec<u32> {
    assert_eq!(cand_ids.len(), num_slots * k);
    assert_eq!(unary_logits.len(), num_slots * k);
    assert_eq!(h_proj.len(), num_slots * rank);
    assert_eq!(pred_codebook.len(), vocab * rank * 2);
    assert_eq!(succ_codebook.len(), vocab * rank * 2);

    let read_row = |table: &[u8], id: u32, dst: &mut [f32]| {
        let base = (id as usize) * rank * 2;
        let row = &table[base..base + rank * 2];
        for (o, c) in dst.iter_mut().zip(row.as_chunks::<2>().0) {
            *o = bf16_to_f32(u16::from_le_bytes(*c));
        }
    };

    let mut pred_id = anchor;
    let mut pred_row = vec![0.0f32; rank];
    let mut succ_rows = vec![0.0f32; k * rank];
    let mut path = Vec::with_capacity(num_slots);
    for slot in 0..num_slots {
        read_row(pred_codebook, pred_id, &mut pred_row);
        let ids = &cand_ids[slot * k..(slot + 1) * k];
        for (c, &cid) in ids.iter().enumerate() {
            read_row(succ_codebook, cid, &mut succ_rows[c * rank..(c + 1) * rank]);
        }
        let chosen = candidate_selector_step(
            ids,
            &unary_logits[slot * k..(slot + 1) * k],
            &h_proj[slot * rank..(slot + 1) * rank],
            &pred_row,
            &succ_rows,
            rank,
        );
        path.push(chosen);
        pred_id = chosen;
    }
    path
}

#[cfg(test)]
mod tests {
    use super::*;
    use dluth_core::f32_to_bf16;

    #[test]
    fn grouped_causal_conv_identity_and_two_tap_causal() {
        let (block, hidden, kernel, group) = (4, 4, 2, 2);
        let num_groups = hidden / group;
        let x: Vec<f32> = (0..block * hidden).map(|i| (i as f32 + 1.0) * 0.25).collect();
        // Identity base kernel (tap 0 = 1, tap 1 = 0), zero delta -> exact copy.
        let mut base = vec![0.0f32; kernel * hidden];
        base[..hidden].fill(1.0);
        let delta_zero = vec![0.0f32; block * kernel * num_groups];
        let mut out = vec![0.0f32; block * hidden];
        grouped_causal_conv(&x, &delta_zero, &base, block, hidden, kernel, group, &mut out);
        assert_eq!(out, x);

        // Non-zero tap 1 + dynamic group delta: t=0 only sees tap 0; t>=1 mixes t and t-1.
        base[hidden..2 * hidden].fill(0.5);
        let mut delta = vec![0.0f32; block * kernel * num_groups];
        // For t=2, tap=1, group=1 -> delta = -0.25 (so coeff = 0.25 on channels 2, 3).
        delta[(2 * kernel + 1) * num_groups + 1] = -0.25;
        grouped_causal_conv(&x, &delta, &base, block, hidden, kernel, group, &mut out);
        // t=0: unchanged (tap 1 out of bounds).
        assert_eq!(&out[0..hidden], &x[0..hidden]);
        // t=1, c=0: 1.0 * x[1,0] + 0.5 * x[0,0]
        assert!((out[hidden] - (x[hidden] + 0.5 * x[0])).abs() < 1e-6);
        // t=2, c=2 (group 1): 1.0 * x[2,2] + (0.5 - 0.25) * x[1,2]
        assert!((out[2 * hidden + 2] - (x[2 * hidden + 2] + 0.25 * x[hidden + 2])).abs() < 1e-6);
    }

    #[test]
    fn topk_candidates_sorts_descending_and_breaks_ties_by_lower_index() {
        let logits = [1.0, 3.0, 2.0, 3.0, -1.0, 2.0];
        let (ids, vals) = topk_candidates(&logits, 4);
        assert_eq!(ids, vec![1, 3, 2, 5]);
        assert_eq!(vals, vec![3.0, 3.0, 2.0, 2.0]);
    }

    #[test]
    fn candidate_selector_transitions_override_unary_and_chain_predecessors() {
        let (vocab, rank, k, slots) = (5, 2, 2, 2);
        let encode = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect() };
        // Predecessor codebook: token 0 -> [1, 0], token 3 -> [0, 1], others 0.
        let mut pred_f = vec![0.0f32; vocab * rank];
        pred_f[0] = 1.0;
        pred_f[3 * rank + 1] = 1.0;
        // Successor codebook: token 3 -> [2, 0] (boosted after 0), token 4 -> [0, 3] (boosted after 3).
        let mut succ_f = vec![0.0f32; vocab * rank];
        succ_f[3 * rank] = 2.0;
        succ_f[4 * rank + 1] = 3.0;
        let pred_cb = encode(&pred_f);
        let succ_cb = encode(&succ_f);

        // Slot 0: cands [2, 3] with unary [1.5, 1.0]. Transition after anchor=0 adds +2.0 to cand 3 -> picks 3!
        // Slot 1: cands [1, 4] with unary [2.0, 1.0]. Transition after pred=3 adds +3.0 to cand 4 -> picks 4!
        let cand_ids = [2u32, 3, 1, 4];
        let unary = [1.5f32, 1.0, 2.0, 1.0];
        let h_proj = [1.0f32, 1.0, 1.0, 1.0];
        let path =
            candidate_selector_greedy_path(0, &cand_ids, &unary, &h_proj, &pred_cb, &succ_cb, slots, k, rank, vocab);
        assert_eq!(path, vec![3, 4]);

        // Zero successor codebook reverts strictly to unary argmax ([2, 1]).
        let zero_cb = vec![0u8; vocab * rank * 2];
        let unary_path =
            candidate_selector_greedy_path(0, &cand_ids, &unary, &h_proj, &pred_cb, &zero_cb, slots, k, rank, vocab);
        assert_eq!(unary_path, vec![2, 1]);
    }
}

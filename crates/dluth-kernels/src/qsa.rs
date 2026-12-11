//! Qwen sparse attention: partial interleaved mRoPE, a sigmoid output gate, and a block
//! indexer that keeps a token budget of complete blocks plus the trailing incomplete block.
//!
//! For text, all three mRoPE position coordinates are equal, so the frequency vector is
//! repeated and the first `rotary_dim` elements of each head are rotated. The selection is
//! causal by construction: a query at `t` may choose complete blocks that end before `t`,
//! and always keeps the trailing block that ends at `t`.

use crate::cpu::{sigmoid, softmax_inplace};
use crate::hyperconn::{grouped_rmsnorm_one_plus_w, matvec};

/// Shape numbers of one sparse-attention layer.
#[derive(Clone, Copy)]
pub struct Config {
    pub hidden: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `int(head_dim * partial_rotary_factor)`.
    pub rotary_dim: usize,
    pub theta: f32,
    pub indexer_heads: usize,
    pub indexer_head_dim: usize,
    pub budget: usize,
    pub compress_ratio: usize,
    pub eps: f32,
}

/// Applies partial mRoPE to `heads` vectors of `head_dim`, rotating the first `rotary_dim`.
///
/// The mRoPE layout for text repeats the frequency vector, so element `i` and element
/// `i + rotary_dim/2` share one frequency. The remaining elements are untouched.
pub fn partial_rope_inplace(x: &mut [f32], heads: usize, head_dim: usize, rotary_dim: usize, pos: usize, theta: f32) {
    assert!(
        heads > 0
            && head_dim > 0
            && rotary_dim <= head_dim
            && rotary_dim.is_multiple_of(2)
            && x.len() == heads * head_dim,
        "qsa::partial_rope: {} values for {heads} heads of {head_dim}, rotary {rotary_dim}",
        x.len()
    );
    let half = rotary_dim / 2;
    for h in 0..heads {
        let v = &mut x[h * head_dim..h * head_dim + rotary_dim];
        for i in 0..half {
            let frequency = 1.0 / theta.powf((2 * i) as f32 / rotary_dim as f32);
            let (s, c) = (pos as f32 * frequency).sin_cos();
            let a = v[i];
            let b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }
}

/// Applies 3D interleaved partial mRoPE (`mrope_interleaved = true`) using coordinate
/// `pos_thw = [t, h, w]` and `mrope_section = [sec_t, sec_h, sec_w]`.
///
/// Matches `Qwen4MoeTextRotaryEmbedding::recomposition_frequencies`: frequency index `i` in
/// `0..rotary_dim/2` picks `h` when `i % 3 == 1 && i < sec_h * 3`, `w` when
/// `i % 3 == 2 && i < sec_w * 3`, and `t` otherwise. Reduces bit-for-bit to
/// `partial_rope_inplace` when `pos_thw = [p, p, p]`.
pub fn partial_mrope_inplace(
    x: &mut [f32],
    heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    pos_thw: [u32; 3],
    mrope_section: [usize; 3],
    theta: f32,
) {
    let half = rotary_dim / 2;
    assert!(
        heads > 0
            && head_dim > 0
            && rotary_dim <= head_dim
            && rotary_dim.is_multiple_of(2)
            && mrope_section[0] + mrope_section[1] + mrope_section[2] == half
            && x.len() == heads * head_dim,
        "qsa::partial_mrope: {} values for {heads} heads of {head_dim}, rotary {rotary_dim}, section {mrope_section:?}",
        x.len()
    );
    let h_limit = mrope_section[1] * 3;
    let w_limit = mrope_section[2] * 3;
    for h in 0..heads {
        let v = &mut x[h * head_dim..h * head_dim + rotary_dim];
        for i in 0..half {
            let coord = if i % 3 == 1 && i < h_limit {
                pos_thw[1]
            } else if i % 3 == 2 && i < w_limit {
                pos_thw[2]
            } else {
                pos_thw[0]
            };
            let frequency = 1.0 / theta.powf((2 * i) as f32 / rotary_dim as f32);
            let (s, c) = (coord as f32 * frequency).sin_cos();
            let a = v[i];
            let b = v[i + half];
            v[i] = a * c - b * s;
            v[i + half] = a * s + b * c;
        }
    }
}

/// Selects the tokens one query attends to.
///
/// `scores` is `[blocks]`, where block `b` covers tokens `b*ratio..(b+1)*ratio`. The query at
/// `t` may choose complete blocks that end before it, up to `group_budget` of them, and
/// always keeps the trailing tokens `complete*ratio..=t`. Ties at the cutoff are broken by
/// the lower block index; the golden generator asserts the cutoff is strict.
pub fn select_for_query(t: usize, scores: &[f32], blocks: usize, ratio: usize, group_budget: usize) -> Vec<usize> {
    assert!(
        ratio > 0 && (blocks == 0 || scores.len() == blocks),
        "qsa::select_for_query: {} scores for {blocks} blocks",
        scores.len()
    );
    let complete = (t + 1) / ratio;
    let mut candidates: Vec<usize> = (0..complete.min(blocks)).collect();
    if blocks > 0 {
        candidates.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    }
    let take = group_budget.min(candidates.len());
    let mut tokens = Vec::new();
    for &b in &candidates[..take] {
        for i in 0..ratio {
            tokens.push(b * ratio + i);
        }
    }
    for p in complete * ratio..=t {
        tokens.push(p);
    }
    tokens.sort_unstable();
    tokens.dedup();
    tokens
}

/// Selects the tokens each query attends to.
///
/// `scores` is `[seq, blocks]`, where block `b` covers tokens `b*ratio..(b+1)*ratio`. A
/// query at `t` may choose complete blocks that end before it, up to `group_budget` of
/// them, and always keeps the trailing tokens `complete*ratio..=t`. Ties at the cutoff are
/// broken by the lower block index; the golden generator asserts the cutoff is strict.
pub fn select_tokens(
    scores: &[f32],
    seq: usize,
    blocks: usize,
    ratio: usize,
    group_budget: usize,
    out: &mut [Vec<usize>],
) {
    assert!(
        ratio > 0 && seq > 0 && out.len() == seq && (blocks == 0 || scores.len() == seq * blocks),
        "qsa::select_tokens: {} scores for {seq} queries and {blocks} blocks",
        scores.len()
    );
    for t in 0..seq {
        out[t] = if blocks == 0 {
            select_for_query(t, &[], 0, ratio, group_budget)
        } else {
            select_for_query(t, &scores[t * blocks..(t + 1) * blocks], blocks, ratio, group_budget)
        };
    }
}

/// The layer weights, widened to f32.
pub struct Weights<'a> {
    /// `[2*heads*head_dim, hidden]`.
    pub q_proj: &'a [f32],
    /// `[kv_heads*head_dim, hidden]`.
    pub k_proj: &'a [f32],
    pub v_proj: &'a [f32],
    /// `[hidden, heads*head_dim]`.
    pub o_proj: &'a [f32],
    /// `[head_dim]`.
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    /// `[(indexer_heads + 1) * indexer_head_dim, hidden]`.
    pub index_qk_proj: &'a [f32],
    /// `[indexer_head_dim]`.
    pub index_q_norm: &'a [f32],
    pub index_k_norm: &'a [f32],
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn per_head_norm(x: &mut [f32], weight: &[f32], heads: usize, dim: usize, eps: f32) {
    let mut normed = vec![0.0f32; x.len()];
    for h in 0..heads {
        grouped_rmsnorm_one_plus_w(&x[h * dim..(h + 1) * dim], weight, 1, dim, eps, &mut normed[h * dim..][..dim]);
    }
    x.copy_from_slice(&normed);
}

/// The indexer's normalized query rows and compressed block keys.
///
/// `q_idx` is `[seq, indexer_heads*indexer_head_dim]`; `block_k` is
/// `[(seq/compress_ratio), indexer_head_dim]`. The trailing partial block has no
/// row here; `select_tokens` keeps its tokens directly.
pub fn indexer_inputs(hidden: &[f32], seq: usize, c: &Config, w: &Weights) -> (Vec<f32>, Vec<f32>) {
    let idx_dim = c.indexer_head_dim;
    let idx_q_width = c.indexer_heads * idx_dim;
    let ratio = c.compress_ratio;
    assert!(
        seq > 0
            && c.indexer_heads > 0
            && idx_dim > 0
            && c.hidden > 0
            && ratio > 0
            && c.rotary_dim <= idx_dim
            && hidden.len() == seq * c.hidden
            && w.index_qk_proj.len() == (idx_q_width + idx_dim) * c.hidden
            && w.index_q_norm.len() == idx_dim
            && w.index_k_norm.len() == idx_dim,
        "qsa::indexer_inputs: hidden {}, index_qk {} for {seq} tokens",
        hidden.len(),
        w.index_qk_proj.len()
    );
    let blocks = seq / ratio;
    let mut qk_idx = vec![0.0f32; seq * (idx_q_width + idx_dim)];
    for t in 0..seq {
        let x = &hidden[t * c.hidden..(t + 1) * c.hidden];
        matvec(
            w.index_qk_proj,
            idx_q_width + idx_dim,
            c.hidden,
            x,
            &mut qk_idx[t * (idx_q_width + idx_dim)..][..idx_q_width + idx_dim],
        );
    }
    let mut q_idx = vec![0.0f32; seq * idx_q_width];
    let mut k_idx = vec![0.0f32; seq * idx_dim];
    for t in 0..seq {
        let row = &qk_idx[t * (idx_q_width + idx_dim)..(t + 1) * (idx_q_width + idx_dim)];
        q_idx[t * idx_q_width..(t + 1) * idx_q_width].copy_from_slice(&row[..idx_q_width]);
        k_idx[t * idx_dim..(t + 1) * idx_dim].copy_from_slice(&row[idx_q_width..]);
        per_head_norm(
            &mut q_idx[t * idx_q_width..(t + 1) * idx_q_width],
            w.index_q_norm,
            c.indexer_heads,
            idx_dim,
            c.eps,
        );
        partial_rope_inplace(
            &mut q_idx[t * idx_q_width..(t + 1) * idx_q_width],
            c.indexer_heads,
            idx_dim,
            c.rotary_dim,
            t,
            c.theta,
        );
    }
    let mut block_k = vec![0.0f32; blocks * idx_dim];
    for b in 0..blocks {
        for d in 0..idx_dim {
            let mut sum = 0.0f32;
            for p in b * ratio..(b + 1) * ratio {
                sum += k_idx[p * idx_dim + d];
            }
            block_k[b * idx_dim + d] = sum / ratio as f32;
        }
        per_head_norm(&mut block_k[b * idx_dim..(b + 1) * idx_dim], w.index_k_norm, 1, idx_dim, c.eps);
        partial_rope_inplace(
            &mut block_k[b * idx_dim..(b + 1) * idx_dim],
            1,
            idx_dim,
            c.rotary_dim,
            b * ratio,
            c.theta,
        );
    }
    (q_idx, block_k)
}

/// Relevance of each complete block to each query: the clamped head sums.
pub fn indexer_scores(
    q_idx: &[f32],
    block_k: &[f32],
    seq: usize,
    blocks: usize,
    ratio: usize,
    indexer_heads: usize,
    idx_dim: usize,
) -> Vec<f32> {
    assert!(
        seq > 0
            && ratio > 0
            && indexer_heads > 0
            && idx_dim > 0
            && q_idx.len() == seq * indexer_heads * idx_dim
            && block_k.len() == blocks * idx_dim,
        "qsa::indexer_scores: {} query values and {} block values for {seq} queries and {blocks} blocks",
        q_idx.len(),
        block_k.len()
    );
    let idx_q_width = indexer_heads * idx_dim;
    let mut scores = vec![0.0f32; seq * blocks];
    for t in 0..seq {
        let complete = (t + 1) / ratio;
        for b in 0..complete.min(blocks) {
            let mut sum = 0.0f32;
            for h in 0..indexer_heads {
                let value = dot(
                    &q_idx[t * idx_q_width + h * idx_dim..t * idx_q_width + (h + 1) * idx_dim],
                    &block_k[b * idx_dim..(b + 1) * idx_dim],
                );
                if value > 0.0 {
                    sum += value;
                }
            }
            scores[t * blocks + b] = sum / (idx_dim as f32).sqrt();
        }
    }
    scores
}

/// Runs the whole layer over a sequence.
pub fn attention(hidden: &[f32], seq: usize, c: &Config, w: &Weights, out: &mut [f32]) {
    let hd = c.head_dim;
    let q_width = c.heads * hd;
    let kv_width = c.kv_heads * hd;
    let idx_q_width = c.indexer_heads * c.indexer_head_dim;
    let idx_dim = c.indexer_head_dim;
    assert!(
        seq > 0
            && c.hidden > 0
            && c.heads > 0
            && c.kv_heads > 0
            && c.heads.is_multiple_of(c.kv_heads)
            && c.indexer_heads > 0
            && c.compress_ratio > 0
            && c.budget >= c.compress_ratio
            && c.budget.is_multiple_of(c.compress_ratio)
            && c.budget > 0
            && hd > 0
            && c.rotary_dim <= hd
            && c.rotary_dim <= idx_dim
            && hidden.len() == seq * c.hidden
            && out.len() == hidden.len()
            && w.q_proj.len() == 2 * q_width * c.hidden
            && w.k_proj.len() == kv_width * c.hidden
            && w.v_proj.len() == kv_width * c.hidden
            && w.o_proj.len() == c.hidden * q_width
            && w.q_norm.len() == hd
            && w.k_norm.len() == hd
            && w.index_qk_proj.len() == (idx_q_width + idx_dim) * c.hidden
            && w.index_q_norm.len() == idx_dim
            && w.index_k_norm.len() == idx_dim,
        "qsa::attention: hidden {}, out {}, q_proj {}, index_qk {} for {seq} tokens",
        hidden.len(),
        out.len(),
        w.q_proj.len(),
        w.index_qk_proj.len()
    );
    let mut qg = vec![0.0f32; seq * 2 * q_width];
    let mut q = vec![0.0f32; seq * q_width];
    let mut gate = vec![0.0f32; seq * q_width];
    let mut k = vec![0.0f32; seq * kv_width];
    let mut v = vec![0.0f32; seq * kv_width];
    for t in 0..seq {
        let x = &hidden[t * c.hidden..(t + 1) * c.hidden];
        matvec(w.q_proj, 2 * q_width, c.hidden, x, &mut qg[t * 2 * q_width..][..2 * q_width]);
        matvec(w.k_proj, kv_width, c.hidden, x, &mut k[t * kv_width..][..kv_width]);
        matvec(w.v_proj, kv_width, c.hidden, x, &mut v[t * kv_width..][..kv_width]);
        for h in 0..c.heads {
            let base = t * 2 * q_width + h * 2 * hd;
            q[t * q_width + h * hd..][..hd].copy_from_slice(&qg[base..base + hd]);
            gate[t * q_width + h * hd..][..hd].copy_from_slice(&qg[base + hd..base + 2 * hd]);
        }
    }
    for t in 0..seq {
        per_head_norm(&mut q[t * q_width..(t + 1) * q_width], w.q_norm, c.heads, hd, c.eps);
        per_head_norm(&mut k[t * kv_width..(t + 1) * kv_width], w.k_norm, c.kv_heads, hd, c.eps);
        partial_rope_inplace(&mut q[t * q_width..(t + 1) * q_width], c.heads, hd, c.rotary_dim, t, c.theta);
        partial_rope_inplace(&mut k[t * kv_width..(t + 1) * kv_width], c.kv_heads, hd, c.rotary_dim, t, c.theta);
    }

    let ratio = c.compress_ratio;
    let blocks = seq / ratio;
    let mut selected = vec![Vec::new(); seq];
    if seq <= c.budget {
        for (t, tokens) in selected.iter_mut().enumerate() {
            *tokens = (0..=t).collect();
        }
    } else {
        let (q_idx, block_k) = indexer_inputs(hidden, seq, c, w);
        let scores = indexer_scores(&q_idx, &block_k, seq, blocks, ratio, c.indexer_heads, idx_dim);
        select_tokens(&scores, seq, blocks, ratio, c.budget / ratio, &mut selected);
    }

    let group = c.heads / c.kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attended = vec![0.0f32; seq * q_width];
    for t in 0..seq {
        let tokens = &selected[t];
        assert!(!tokens.is_empty(), "qsa::attention: query {t} selected no tokens");
        let mut weights = vec![0.0f32; tokens.len()];
        for h in 0..c.heads {
            let kv_head = h / group;
            for (i, &p) in tokens.iter().enumerate() {
                let key = &k[p * kv_width + kv_head * hd..p * kv_width + (kv_head + 1) * hd];
                weights[i] = dot(&q[t * q_width + h * hd..t * q_width + (h + 1) * hd], key) * scale;
            }
            softmax_inplace(&mut weights);
            for d in 0..hd {
                let mut sum = 0.0f32;
                for (i, &p) in tokens.iter().enumerate() {
                    sum += weights[i] * v[p * kv_width + kv_head * hd + d];
                }
                attended[t * q_width + h * hd + d] = sum;
            }
        }
    }
    for t in 0..seq {
        for i in 0..q_width {
            attended[t * q_width + i] *= sigmoid(gate[t * q_width + i]);
        }
        matvec(
            w.o_proj,
            c.hidden,
            q_width,
            &attended[t * q_width..(t + 1) * q_width],
            &mut out[t * c.hidden..][..c.hidden],
        );
    }
}

/// What one full-attention layer remembers between tokens: the keys and values of the
/// tokens it can see, and the raw indexer keys the block keys are averaged from.
pub struct Decode {
    /// `[max_seq, kv_heads*head_dim]`, after the key norm and rotation.
    pub k: Vec<f32>,
    /// The same layout, not normalized.
    pub v: Vec<f32>,
    /// `[max_seq, indexer_head_dim]`, before the block mean, norm and rotation.
    pub idx_k: Vec<f32>,
    /// How many positions hold real keys.
    pub len: usize,
}

/// One token through a full-attention layer, appending its keys to `state`.
///
/// This is the decode form of `attention`: the same projections, norms, rotation, block
/// keys and selection, with the earlier tokens taken from `state` instead of the batch.
pub fn decode_step(state: &mut Decode, x: &[f32], pos: usize, c: &Config, w: &Weights, out: &mut [f32]) {
    decode_step_inner(state, x, pos, None, [0, 0, 0], c, w, out);
}

/// Like `decode_step`, rotating queries, keys, and QSA indexer block keys with 3D interleaved
/// mRoPE coordinates `pos_thw[0..=pos]` (`block b` uses `pos_thw[b * compress_ratio]`, matching
/// `Qwen4MoeTextQSAIndexer`'s group-start M-RoPE retention).
#[allow(clippy::too_many_arguments)]
pub fn decode_step_mrope(
    state: &mut Decode,
    x: &[f32],
    pos: usize,
    pos_thw: &[[u32; 3]],
    mrope_section: [usize; 3],
    c: &Config,
    w: &Weights,
    out: &mut [f32],
) {
    assert!(pos_thw.len() > pos, "qsa::decode_step_mrope: {} position entries for position {pos}", pos_thw.len());
    decode_step_inner(state, x, pos, Some(pos_thw), mrope_section, c, w, out);
}

#[allow(clippy::too_many_arguments)]
fn decode_step_inner(
    state: &mut Decode,
    x: &[f32],
    pos: usize,
    pos_thw: Option<&[[u32; 3]]>,
    mrope_section: [usize; 3],
    c: &Config,
    w: &Weights,
    out: &mut [f32],
) {
    let hd = c.head_dim;
    assert!(c.kv_heads > 0 && hd > 0, "qsa::decode_step: {} key heads of width {hd}", c.kv_heads);
    let q_width = c.heads * hd;
    let kv_width = c.kv_heads * hd;
    let idx_dim = c.indexer_head_dim;
    let idx_q_width = c.indexer_heads * idx_dim;
    let max_seq = state.k.len() / kv_width;
    assert!(
        c.hidden > 0
            && c.heads > 0
            && c.kv_heads > 0
            && c.heads.is_multiple_of(c.kv_heads)
            && c.indexer_heads > 0
            && c.compress_ratio > 0
            && c.budget >= c.compress_ratio
            && c.budget.is_multiple_of(c.compress_ratio)
            && hd > 0
            && c.rotary_dim <= hd
            && c.rotary_dim <= idx_dim
            && x.len() == c.hidden
            && out.len() == c.hidden
            && pos == state.len
            && pos < max_seq
            && state.v.len() == state.k.len()
            && state.idx_k.len() >= (pos + 1) * idx_dim
            && w.q_proj.len() == 2 * q_width * c.hidden
            && w.k_proj.len() == kv_width * c.hidden
            && w.v_proj.len() == kv_width * c.hidden
            && w.o_proj.len() == c.hidden * q_width
            && w.q_norm.len() == hd
            && w.k_norm.len() == hd
            && w.index_qk_proj.len() == (idx_q_width + idx_dim) * c.hidden
            && w.index_q_norm.len() == idx_dim
            && w.index_k_norm.len() == idx_dim,
        "qsa::decode_step: position {pos} of {max_seq}, {} state values for {} heads",
        state.k.len(),
        c.heads
    );

    let rotate = |buf: &mut [f32], heads: usize, dim: usize, p: usize| match pos_thw {
        Some(coords) => partial_mrope_inplace(buf, heads, dim, c.rotary_dim, coords[p], mrope_section, c.theta),
        None => partial_rope_inplace(buf, heads, dim, c.rotary_dim, p, c.theta),
    };

    let mut qg = vec![0.0f32; 2 * q_width];
    matvec(w.q_proj, 2 * q_width, c.hidden, x, &mut qg);
    let mut q = vec![0.0f32; q_width];
    let mut gate = vec![0.0f32; q_width];
    for h in 0..c.heads {
        q[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd..h * 2 * hd + hd]);
        gate[h * hd..(h + 1) * hd].copy_from_slice(&qg[h * 2 * hd + hd..(h + 1) * 2 * hd]);
    }
    per_head_norm(&mut q, w.q_norm, c.heads, hd, c.eps);
    rotate(&mut q, c.heads, hd, pos);

    let mut k = vec![0.0f32; kv_width];
    let mut v = vec![0.0f32; kv_width];
    matvec(w.k_proj, kv_width, c.hidden, x, &mut k);
    matvec(w.v_proj, kv_width, c.hidden, x, &mut v);
    per_head_norm(&mut k, w.k_norm, c.kv_heads, hd, c.eps);
    rotate(&mut k, c.kv_heads, hd, pos);
    state.k[pos * kv_width..(pos + 1) * kv_width].copy_from_slice(&k);
    state.v[pos * kv_width..(pos + 1) * kv_width].copy_from_slice(&v);

    let mut qk_idx = vec![0.0f32; idx_q_width + idx_dim];
    matvec(w.index_qk_proj, idx_q_width + idx_dim, c.hidden, x, &mut qk_idx);
    let mut q_idx = qk_idx[..idx_q_width].to_vec();
    let k_idx = &qk_idx[idx_q_width..];
    per_head_norm(&mut q_idx, w.index_q_norm, c.indexer_heads, idx_dim, c.eps);
    rotate(&mut q_idx, c.indexer_heads, idx_dim, pos);
    state.idx_k[pos * idx_dim..(pos + 1) * idx_dim].copy_from_slice(k_idx);

    let selected: Vec<usize> = if pos < c.budget {
        (0..=pos).collect()
    } else {
        let blocks = (pos + 1) / c.compress_ratio;
        let mut block_key = vec![0.0f32; idx_dim];
        let mut scores = vec![0.0f32; blocks];
        for (b, score) in scores.iter_mut().enumerate() {
            block_key.fill(0.0);
            for p in b * c.compress_ratio..(b + 1) * c.compress_ratio {
                for (k, k_value) in block_key.iter_mut().zip(&state.idx_k[p * idx_dim..(p + 1) * idx_dim]) {
                    *k += k_value;
                }
            }
            for k in &mut block_key {
                *k /= c.compress_ratio as f32;
            }
            per_head_norm(&mut block_key, w.index_k_norm, 1, idx_dim, c.eps);
            rotate(&mut block_key, 1, idx_dim, b * c.compress_ratio);
            let mut sum = 0.0f32;
            for h in 0..c.indexer_heads {
                let value = dot(&q_idx[h * idx_dim..(h + 1) * idx_dim], &block_key);
                if value > 0.0 {
                    sum += value;
                }
            }
            *score = sum / (idx_dim as f32).sqrt();
        }
        select_for_query(pos, &scores, blocks, c.compress_ratio, c.budget / c.compress_ratio)
    };
    assert!(!selected.is_empty(), "qsa::decode_step: position {pos} selected no tokens");

    let group = c.heads / c.kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut attended = vec![0.0f32; q_width];
    let mut weights = vec![0.0f32; selected.len()];
    for h in 0..c.heads {
        let kv_head = h / group;
        for (i, &p) in selected.iter().enumerate() {
            let key = &state.k[p * kv_width + kv_head * hd..p * kv_width + (kv_head + 1) * hd];
            weights[i] = dot(&q[h * hd..(h + 1) * hd], key) * scale;
        }
        softmax_inplace(&mut weights);
        for d in 0..hd {
            let mut sum = 0.0f32;
            for (i, &p) in selected.iter().enumerate() {
                sum += weights[i] * state.v[p * kv_width + kv_head * hd + d];
            }
            attended[h * hd + d] = sum;
        }
    }
    for i in 0..q_width {
        attended[i] *= sigmoid(gate[i]);
    }
    matvec(w.o_proj, c.hidden, q_width, &attended, out);
    state.len = pos + 1;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden;

    const C: Config = Config {
        hidden: 32,
        heads: 4,
        kv_heads: 2,
        head_dim: 16,
        rotary_dim: 4,
        theta: 10000.0,
        indexer_heads: 2,
        indexer_head_dim: 8,
        budget: 16,
        compress_ratio: 4,
        eps: 1e-6,
    };

    #[test]
    fn rope_leaves_non_rotary_dims() {
        let mut x: Vec<f32> = (0..4 * 16).map(|i| (i as f32 - 30.0) * 0.1).collect();
        let before = x.clone();
        partial_rope_inplace(&mut x, 4, 16, 4, 3, 10000.0);
        for h in 0..4 {
            assert_eq!(&x[h * 16 + 4..(h + 1) * 16], &before[h * 16 + 4..(h + 1) * 16], "head {h} non-rotary dims");
        }
    }

    #[test]
    fn rope_rotates_with_the_repeated_frequency() {
        let mut x = vec![0.0f32; 8];
        x[0] = 1.0;
        x[1] = 1.0;
        partial_rope_inplace(&mut x, 1, 8, 4, 3, 10000.0);
        let (s0, c0) = 3.0f32.sin_cos();
        let (s1, c1) = (3.0f32 / 100.0).sin_cos();
        assert!((x[0] - c0).abs() < 1e-6 && (x[2] - s0).abs() < 1e-6, "{x:?}");
        assert!((x[1] - c1).abs() < 1e-6 && (x[3] - s1).abs() < 1e-6, "{x:?}");
        assert_eq!(&x[4..], &[0.0; 4]);
    }

    #[allow(clippy::type_complexity)]
    fn weights(
        g: &serde_json::Value,
    ) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        (
            golden::f32s(&g["q_proj"]),
            golden::f32s(&g["k_proj"]),
            golden::f32s(&g["v_proj"]),
            golden::f32s(&g["o_proj"]),
            golden::f32s(&g["q_norm"]),
            golden::f32s(&g["k_norm"]),
            golden::f32s(&g["index_qk_proj"]),
            golden::f32s(&g["index_q_norm"]),
            golden::f32s(&g["index_k_norm"]),
        )
    }

    #[test]
    fn selection_matches_reference() {
        let g = &golden::doc()["qsa"];
        let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, index_qk_proj, index_q_norm, index_k_norm) = weights(g);
        let w = Weights {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &v_proj,
            o_proj: &o_proj,
            q_norm: &q_norm,
            k_norm: &k_norm,
            index_qk_proj: &index_qk_proj,
            index_q_norm: &index_q_norm,
            index_k_norm: &index_k_norm,
        };
        for case in g["cases"].as_array().expect("cases") {
            let seq = case["seq"].as_u64().expect("seq") as usize;
            let golden_blocks = case["blocks"].as_u64().expect("blocks") as usize;
            let blocks = seq / C.compress_ratio;
            assert!(
                golden_blocks == blocks || golden_blocks == blocks + 1,
                "seq {seq}: {golden_blocks} golden blocks, {blocks} complete blocks"
            );
            let input = golden::f32s(&case["input"]);
            let (q_idx, block_k) = indexer_inputs(&input, seq, &C, &w);
            let got_scores =
                indexer_scores(&q_idx, &block_k, seq, blocks, C.compress_ratio, C.indexer_heads, C.indexer_head_dim);
            let want_scores = golden::f32s(&case["scores"]);
            for t in 0..seq {
                let complete = (t + 1) / C.compress_ratio;
                for b in 0..blocks.min(complete) {
                    let got = got_scores[t * blocks + b];
                    let want = want_scores[t * golden_blocks + b];
                    assert!((got - want).abs() < 1e-5, "seq {seq}, query {t}, block {b}: {got} vs {want}");
                }
            }
            let mut got = vec![Vec::new(); seq];
            select_tokens(&got_scores, seq, blocks, C.compress_ratio, C.budget / C.compress_ratio, &mut got);
            for t in 0..seq {
                let mut want = golden::usizes(&case["selected"][t]);
                want.sort_unstable();
                want.dedup();
                assert_eq!(got[t], want, "seq {seq}, query {t}");
            }
        }
    }

    #[test]
    fn attention_matches_reference() {
        let g = &golden::doc()["qsa"];
        let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, index_qk_proj, index_q_norm, index_k_norm) = weights(g);
        let w = Weights {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &v_proj,
            o_proj: &o_proj,
            q_norm: &q_norm,
            k_norm: &k_norm,
            index_qk_proj: &index_qk_proj,
            index_q_norm: &index_q_norm,
            index_k_norm: &index_k_norm,
        };
        for case in g["cases"].as_array().expect("cases") {
            let seq = case["seq"].as_u64().expect("seq") as usize;
            let input = golden::f32s(&case["input"]);
            let want = golden::f32s(&case["output"]);
            let mut got = vec![0.0f32; seq * C.hidden];
            attention(&input, seq, &C, &w, &mut got);
            golden::close(&got, &want, 1e-5, &format!("qsa::attention seq {seq}"));
        }
    }

    #[test]
    #[should_panic(expected = "qsa::attention")]
    fn attention_refuses_a_budget_below_the_ratio() {
        let c = Config { budget: 3, ..C };
        let w = Weights {
            q_proj: &[],
            k_proj: &[],
            v_proj: &[],
            o_proj: &[],
            q_norm: &[],
            k_norm: &[],
            index_qk_proj: &[],
            index_q_norm: &[],
            index_k_norm: &[],
        };
        let mut out = vec![0.0f32; 4 * C.hidden];
        attention(&[0.0f32; 4 * C.hidden], 4, &c, &w, &mut out);
    }

    #[test]
    fn trailing_block_is_attended() {
        let g = &golden::doc()["qsa"];
        let case =
            g["cases"].as_array().expect("cases").iter().find(|c| c["seq"].as_u64() == Some(26)).expect("seq 26");
        let seq = 26;
        let blocks = case["blocks"].as_u64().expect("blocks") as usize;
        let scores = golden::f32s(&case["scores"]);
        let mut got = vec![Vec::new(); seq];
        select_tokens(&scores, seq, blocks, C.compress_ratio, C.budget / C.compress_ratio, &mut got);
        let last = &got[seq - 1];
        assert!(last.contains(&(seq - 1)), "the trailing token is attended: {last:?}");
        assert!(last.iter().all(|&p| p < seq), "no future token is attended: {last:?}");
    }

    #[test]
    fn selection_breaks_ties_by_lower_block_index() {
        let seq = 8 * C.compress_ratio;
        let blocks = 8;
        let group_budget = 4;
        let mut scores = vec![0.0f32; seq * blocks];
        let row = (seq - 1) * blocks;
        for (b, score) in [10.0f32, 9.0, 8.0, 5.0, 5.0, 4.0, 3.0, 2.0].iter().enumerate() {
            scores[row + b] = *score;
        }
        let mut got = vec![Vec::new(); seq];
        select_tokens(&scores, seq, blocks, C.compress_ratio, group_budget, &mut got);
        let kept = &got[seq - 1];
        assert!(kept.contains(&(3 * C.compress_ratio)), "the lower tied block is kept: {kept:?}");
        assert!(!kept.contains(&(4 * C.compress_ratio)), "the higher tied block is dropped: {kept:?}");
        for (b, score) in [10.0f32, 9.0, 5.0, 5.0, 4.0, 3.0, 2.0, 1.0].iter().enumerate() {
            scores[row + b] = *score;
        }
        let mut got = vec![Vec::new(); seq];
        select_tokens(&scores, seq, blocks, C.compress_ratio, group_budget, &mut got);
        let kept = &got[seq - 1];
        assert!(kept.contains(&(2 * C.compress_ratio)), "the first tied block is kept: {kept:?}");
        assert!(kept.contains(&(3 * C.compress_ratio)), "the second tied block is kept: {kept:?}");
    }

    #[test]
    fn decode_step_matches_attention() {
        let g = &golden::doc()["qsa"];
        let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, index_qk_proj, index_q_norm, index_k_norm) = weights(g);
        let w = Weights {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &v_proj,
            o_proj: &o_proj,
            q_norm: &q_norm,
            k_norm: &k_norm,
            index_qk_proj: &index_qk_proj,
            index_q_norm: &index_q_norm,
            index_k_norm: &index_k_norm,
        };
        for case in g["cases"].as_array().expect("cases") {
            let seq = case["seq"].as_u64().expect("seq") as usize;
            let input = golden::f32s(&case["input"]);
            let kv_width = C.kv_heads * C.head_dim;
            let mut state = Decode {
                k: vec![0.0f32; seq * kv_width],
                v: vec![0.0f32; seq * kv_width],
                idx_k: vec![0.0f32; seq * C.indexer_head_dim],
                len: 0,
            };
            let mut step_out = vec![0.0f32; C.hidden];
            for t in 0..seq {
                decode_step(&mut state, &input[t * C.hidden..(t + 1) * C.hidden], t, &C, &w, &mut step_out);
                let mut whole = vec![0.0f32; (t + 1) * C.hidden];
                attention(&input[..(t + 1) * C.hidden], t + 1, &C, &w, &mut whole);
                for i in 0..C.hidden {
                    let want = whole[t * C.hidden + i];
                    assert!(
                        (step_out[i] - want).abs() < 1e-5,
                        "seq {seq}, position {t}, value {i}: {} vs {want}",
                        step_out[i]
                    );
                }
            }
            assert_eq!(state.len, seq);
        }
    }

    #[test]
    fn mrope_matches_partial_rope_on_diagonal_positions() {
        let head_dim = 256;
        let rotary_dim = 64;
        let section = [11, 11, 10];
        let mut a: Vec<f32> = (0..2 * head_dim).map(|i| ((i as f32) * 0.13).sin()).collect();
        let mut b = a.clone();
        partial_rope_inplace(&mut a, 2, head_dim, rotary_dim, 37, 10_000_000.0);
        partial_mrope_inplace(&mut b, 2, head_dim, rotary_dim, [37, 37, 37], section, 10_000_000.0);
        assert_eq!(a, b);
    }

    #[test]
    fn mrope_interleaves_t_h_w_sections_and_preserves_tail() {
        // rotary_dim = 8 -> half = 4, section = [2, 1, 1]:
        // i=0 -> T, i=1 -> H (1 % 3 == 1 && 1 < 3), i=2 -> W (2 % 3 == 2 && 2 < 3), i=3 -> T.
        let mut x = vec![0.0f32; 16];
        for v in &mut x[..4] {
            *v = 1.0;
        }
        x[12] = 7.5;
        let pos = [3u32, 5, 9];
        let theta = 10_000.0f32;
        partial_mrope_inplace(&mut x, 1, 16, 8, pos, [2, 1, 1], theta);
        let expected_coords = [3.0f32, 5.0, 9.0, 3.0];
        for (i, &coord) in expected_coords.iter().enumerate() {
            let freq = 1.0 / theta.powf((2 * i) as f32 / 8.0);
            let (s, c) = (coord * freq).sin_cos();
            assert!((x[i] - c).abs() < 1e-6, "cos[{i}]: got {}, want {c}", x[i]);
            assert!((x[i + 4] - s).abs() < 1e-6, "sin[{i}]: got {}, want {s}", x[i + 4]);
        }
        assert_eq!(&x[8..12], &[0.0; 4]);
        assert_eq!(x[12], 7.5);
        assert_eq!(&x[13..16], &[0.0; 3]);
    }

    #[test]
    fn mrope_real_qwen4_section_layout_counts() {
        // Real Qwen4-35B-A3B: rotary_dim = 64 (half = 32), mrope_section = [11, 11, 10].
        // Verify exact axis assignment count: 11 T, 11 H, 10 W.
        // Pick distinct angles by setting only one axis nonzero at a time.
        let mut t_only = vec![0.0f32; 64];
        let mut h_only = vec![0.0f32; 64];
        let mut w_only = vec![0.0f32; 64];
        for i in 0..32 {
            t_only[i] = 1.0;
            h_only[i] = 1.0;
            w_only[i] = 1.0;
        }
        partial_mrope_inplace(&mut t_only, 1, 64, 64, [1, 0, 0], [11, 11, 10], 10_000.0);
        partial_mrope_inplace(&mut h_only, 1, 64, 64, [0, 1, 0], [11, 11, 10], 10_000.0);
        partial_mrope_inplace(&mut w_only, 1, 64, 64, [0, 0, 1], [11, 11, 10], 10_000.0);
        let moved = |v: &[f32]| (0..32).filter(|&i| v[i + 32].abs() > 1e-9).count();
        assert_eq!(moved(&t_only), 11);
        assert_eq!(moved(&h_only), 11);
        assert_eq!(moved(&w_only), 10);
        for i in 0..32 {
            let count = usize::from(t_only[i + 32].abs() > 1e-9)
                + usize::from(h_only[i + 32].abs() > 1e-9)
                + usize::from(w_only[i + 32].abs() > 1e-9);
            assert_eq!(count, 1, "frequency index {i} must belong to exactly one axis");
        }
    }

    #[test]
    fn decode_step_mrope_matches_decode_step_on_diagonal_and_differs_on_3d() {
        let g = &golden::doc()["qsa"];
        let (q_proj, k_proj, v_proj, o_proj, q_norm, k_norm, index_qk_proj, index_q_norm, index_k_norm) = weights(g);
        let w = Weights {
            q_proj: &q_proj,
            k_proj: &k_proj,
            v_proj: &v_proj,
            o_proj: &o_proj,
            q_norm: &q_norm,
            k_norm: &k_norm,
            index_qk_proj: &index_qk_proj,
            index_q_norm: &index_q_norm,
            index_k_norm: &index_k_norm,
        };
        let case =
            g["cases"].as_array().expect("cases").iter().find(|c| c["seq"].as_u64() == Some(20)).expect("seq 20");
        let seq = 20usize;
        let input = golden::f32s(&case["input"]);
        let kv_width = C.kv_heads * C.head_dim;
        let mut s_plain = Decode {
            k: vec![0.0f32; seq * kv_width],
            v: vec![0.0f32; seq * kv_width],
            idx_k: vec![0.0f32; seq * C.indexer_head_dim],
            len: 0,
        };
        let mut s_diag = Decode {
            k: vec![0.0f32; seq * kv_width],
            v: vec![0.0f32; seq * kv_width],
            idx_k: vec![0.0f32; seq * C.indexer_head_dim],
            len: 0,
        };
        let mut s_3d = Decode {
            k: vec![0.0f32; seq * kv_width],
            v: vec![0.0f32; seq * kv_width],
            idx_k: vec![0.0f32; seq * C.indexer_head_dim],
            len: 0,
        };
        let diag: Vec<[u32; 3]> = (0..seq).map(|p| [p as u32; 3]).collect();
        // Shift H by 100 per step so the slower i=1 rotary pair (freq 1/100) rotates by 1 rad/step.
        let non_diag: Vec<[u32; 3]> = (0..seq).map(|p| [p as u32, (p * 100) as u32, 0]).collect();
        let mut out_plain = vec![0.0f32; C.hidden];
        let mut out_diag = vec![0.0f32; C.hidden];
        let mut out_3d = vec![0.0f32; C.hidden];
        let mut max_diff_3d = 0.0f32;
        for t in 0..seq {
            let x = &input[t * C.hidden..(t + 1) * C.hidden];
            decode_step(&mut s_plain, x, t, &C, &w, &mut out_plain);
            decode_step_mrope(&mut s_diag, x, t, &diag, [1, 1, 0], &C, &w, &mut out_diag);
            decode_step_mrope(&mut s_3d, x, t, &non_diag, [1, 1, 0], &C, &w, &mut out_3d);
            assert_eq!(out_plain, out_diag, "diagonal mRoPE must be bit-identical to text RoPE at pos {t}");
            for (a, b) in out_plain.iter().zip(&out_3d) {
                max_diff_3d = max_diff_3d.max((a - b).abs());
            }
        }
        assert!(max_diff_3d > 1e-3, "3D non-diagonal mRoPE should materially change outputs (diff {max_diff_3d})");
    }
}

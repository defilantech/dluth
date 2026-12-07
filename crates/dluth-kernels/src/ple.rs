//! Per-layer n-gram embeddings: a hash of the last few token ids selects one row per head
//! from a sharded table, and the layer gates and convolves those rows.
//!
//! The hash is wrapping 64-bit arithmetic. Shift 0 is the current token; a shift whose
//! window crosses an end-of-sequence marker yields the marker, so a new segment cannot see
//! the tokens before it. The table is stored as `split_ngram_parts` row-major BF16 shards
//! and is never copied whole.

use crate::cpu::sigmoid;
use crate::hyperconn::{grouped_rmsnorm_one_plus_w, matvec, silu};

/// The n-gram hash inputs read from the checkpoint.
pub struct Ngram<'a> {
    pub size: usize,
    pub heads_per_ngram: usize,
    pub eos: u32,
    pub vocab_sizes: &'a [i64],
    pub offsets: &'a [i64],
    pub multipliers: &'a [i64],
}

impl Ngram<'_> {
    pub fn heads(&self) -> usize {
        assert!(self.size >= 1, "ple::heads: ngram size must be at least 1");
        (self.size - 1) * self.heads_per_ngram
    }
}

/// Row id per token and head: `tokens.len() * heads`, token-major.
pub fn rows(tokens: &[u32], n: &Ngram, out: &mut [usize]) {
    let heads = n.heads();
    assert!(
        n.size >= 1
            && n.heads_per_ngram > 0
            && n.multipliers.len() == n.size
            && n.vocab_sizes.len() == heads
            && n.offsets.len() == heads
            && out.len() == tokens.len() * heads,
        "ple::rows: {} outputs for {} tokens and {heads} heads, {} multipliers",
        out.len(),
        tokens.len(),
        n.multipliers.len()
    );
    assert!(n.vocab_sizes.iter().all(|&v| v > 0), "ple::rows: vocab sizes must be positive: {:?}", n.vocab_sizes);
    assert!(n.offsets.iter().all(|&o| o >= 0), "ple::rows: offsets must be non-negative: {:?}", n.offsets);
    if tokens.is_empty() {
        return;
    }
    let seq = tokens.len();
    let mut shifted = vec![n.eos; n.size * seq];
    for t in 0..seq {
        shifted[t] = tokens[t];
        for s in 1..n.size {
            // The reset starts after the marker: the marker itself still hashes its
            // predecessors, and the first token after it sees only the marker.
            let value = if t >= s && !tokens[t - s..t].contains(&n.eos) { tokens[t - s] } else { n.eos };
            shifted[s * seq + t] = value;
        }
    }
    for t in 0..seq {
        let mut head = 0;
        for ngram in 2..=n.size {
            let mut mixed = 0u64;
            for p in 0..ngram {
                mixed ^= (shifted[p * seq + t] as u64).wrapping_mul(n.multipliers[p] as u64);
            }
            for h in head..head + n.heads_per_ngram {
                out[t * heads + h] = (mixed as i64).rem_euclid(n.vocab_sizes[h]) as usize + n.offsets[h] as usize;
            }
            head += n.heads_per_ngram;
        }
    }
}

/// Reads one BF16 row per row id, across `shards` equal row-major shards.
pub fn gather(shards: &[&[u8]], rows_per_shard: usize, width: usize, ids: &[usize], out: &mut [f32]) {
    assert!(
        !shards.is_empty() && rows_per_shard > 0 && width > 0 && out.len() == ids.len() * width,
        "ple::gather: {} outputs for {} rows of width {width}",
        out.len(),
        ids.len()
    );
    for (slot, &row) in ids.iter().enumerate() {
        let shard = row / rows_per_shard;
        let local = row % rows_per_shard;
        assert!(
            shard < shards.len() && shards[shard].len() >= (local + 1) * width * 2,
            "ple::gather: row {row} is not in shard {shard}"
        );
        let bytes = &shards[shard][local * width * 2..(local + 1) * width * 2];
        for i in 0..width {
            let bits = u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]);
            out[slot * width + i] = dluth_core::bf16_to_f32(bits);
        }
    }
}

/// Reads one FP8-E4M3 row per row id across `shards` equal row-major shards and multiplies
/// every value by the table's scalar `scale`.
pub fn gather_fp8(shards: &[&[u8]], rows_per_shard: usize, width: usize, scale: f32, ids: &[usize], out: &mut [f32]) {
    assert!(
        !shards.is_empty() && rows_per_shard > 0 && width > 0 && out.len() == ids.len() * width,
        "ple::gather_fp8: {} outputs for {} rows of width {width}",
        out.len(),
        ids.len()
    );
    for (slot, &row) in ids.iter().enumerate() {
        let shard = row / rows_per_shard;
        let local = row % rows_per_shard;
        assert!(
            shard < shards.len() && shards[shard].len() >= (local + 1) * width,
            "ple::gather_fp8: row {row} is not in shard {shard}"
        );
        let bytes = &shards[shard][local * width..(local + 1) * width];
        for i in 0..width {
            out[slot * width + i] = dluth_core::e4m3_to_f32(bytes[i]) * scale;
        }
    }
}

/// Causal depthwise convolution over a whole sequence, with SiLU on the result.
///
/// `weight` is `[channels, kernel]`; tap `j` reads the token `(kernel - 1 - j) * dilation` steps back.
pub fn conv(input: &[f32], weight: &[f32], channels: usize, kernel: usize, dilation: usize, out: &mut [f32]) {
    assert!(
        channels > 0
            && kernel > 0
            && dilation > 0
            && !input.is_empty()
            && input.len().is_multiple_of(channels)
            && weight.len() == channels * kernel
            && out.len() == input.len(),
        "ple::conv: {} values, {} weights for {channels} channels and kernel {kernel}",
        input.len(),
        weight.len()
    );
    let seq = input.len() / channels;
    for t in 0..seq {
        for c in 0..channels {
            let mut sum = 0.0f32;
            for j in 0..kernel {
                let lag = (kernel - 1 - j) * dilation;
                if t >= lag {
                    sum += weight[c * kernel + j] * input[(t - lag) * channels + c];
                }
            }
            out[t * channels + c] = silu(sum);
        }
    }
}

/// One decode step of the same convolution, keeping the last `(kernel-1)*dilation` tokens.
///
/// `state` is `[channels, (kernel-1)*dilation]`, oldest first.
pub fn conv_step(
    state: &mut [f32],
    x: &[f32],
    weight: &[f32],
    channels: usize,
    kernel: usize,
    dilation: usize,
    out: &mut [f32],
) {
    let taps = (kernel - 1) * dilation;
    assert!(
        channels > 0
            && kernel > 0
            && dilation > 0
            && state.len() == channels * (kernel - 1) * dilation
            && x.len() == channels
            && weight.len() == channels * kernel
            && out.len() == channels,
        "ple::conv_step: state {}, x {}, weights {}, out {} for {channels} channels and kernel {kernel}",
        state.len(),
        x.len(),
        weight.len(),
        out.len()
    );
    for c in 0..channels {
        let mut sum = weight[c * kernel + kernel - 1] * x[c];
        for j in 0..kernel - 1 {
            sum += weight[c * kernel + j] * state[c * taps + j * dilation];
        }
        out[c] = silu(sum);
    }
    if taps > 0 {
        for c in 0..channels {
            state.copy_within(c * taps + 1..(c + 1) * taps, c * taps);
            state[(c + 1) * taps - 1] = x[c];
        }
    }
}

/// The weights of one PLE layer, widened to f32 except the sharded table.
pub struct Weights<'a> {
    /// `[hc*hidden, ple_dim]`.
    pub key_proj: &'a [f32],
    /// `[hidden, ple_dim]`.
    pub value_proj: &'a [f32],
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    /// `[hc*hidden, ple_conv_kernel_size]`.
    pub conv: &'a [f32],
}

/// Projects an already-gathered n-gram embedding, gates it against the streams, and
/// normalizes the gated result for the convolution.
#[allow(clippy::too_many_arguments)]
fn features_from_embedding(
    hidden: &[f32],
    embedding: &[f32],
    w: &Weights,
    hc: usize,
    hidden_size: usize,
    ple_dim: usize,
    eps: f32,
    gated: &mut [f32],
    gated_normed: &mut [f32],
) {
    let hc_hidden = hc * hidden_size;
    let mut key = vec![0.0f32; hc_hidden];
    let mut value = vec![0.0f32; hidden_size];
    matvec(w.key_proj, hc_hidden, ple_dim, embedding, &mut key);
    matvec(w.value_proj, hidden_size, ple_dim, embedding, &mut value);

    let mut key_normed = vec![0.0f32; hc_hidden];
    let mut query_normed = vec![0.0f32; hc_hidden];
    grouped_rmsnorm_one_plus_w(key.as_slice(), w.norm_key, hc, hidden_size, eps, &mut key_normed);
    grouped_rmsnorm_one_plus_w(hidden, w.norm_query, hc, hidden_size, eps, &mut query_normed);

    let scale = 1.0 / (hidden_size as f32).sqrt();
    for g in 0..hc {
        let mut gate = 0.0f32;
        for i in 0..hidden_size {
            gate += key_normed[g * hidden_size + i] * query_normed[g * hidden_size + i];
        }
        gate *= scale;
        let magnitude = gate.abs().max(1e-6).sqrt();
        let signed = if gate > 0.0 {
            magnitude
        } else if gate < 0.0 {
            -magnitude
        } else {
            0.0
        };
        let weight = sigmoid(signed);
        for i in 0..hidden_size {
            gated[g * hidden_size + i] = weight * value[i];
        }
    }
    grouped_rmsnorm_one_plus_w(gated, w.norm_conv, hc, hidden_size, eps, gated_normed);
}

/// The per-token part of a PLE layer, shared by `layer` and `step`: gather the n-gram rows,
/// project them to a key per stream and a shared value, gate the value by the normalized
/// stream and normalized key, then normalize the gated value.
#[allow(clippy::too_many_arguments)]
fn features(
    hidden: &[f32],
    ids: &[usize],
    shards: &[&[u8]],
    rows_per_shard: usize,
    w: &Weights,
    hc: usize,
    hidden_size: usize,
    ple_dim: usize,
    eps: f32,
    gated: &mut [f32],
    gated_normed: &mut [f32],
) {
    let heads = ids.len().max(1);
    let width = ple_dim / heads;
    let mut embedding = vec![0.0f32; ple_dim];
    gather(shards, rows_per_shard, width, ids, &mut embedding);
    features_from_embedding(hidden, &embedding, w, hc, hidden_size, ple_dim, eps, gated, gated_normed);
}

/// The PLE layer's contribution to the four-stream hidden state.
#[allow(clippy::too_many_arguments)]
pub fn layer(
    hidden: &[f32],
    tokens: &[u32],
    n: &Ngram,
    shards: &[&[u8]],
    rows_per_shard: usize,
    w: &Weights,
    hc: usize,
    hidden_size: usize,
    ple_dim: usize,
    kernel: usize,
    dilation: usize,
    eps: f32,
    out: &mut [f32],
) {
    let seq = tokens.len();
    let hc_hidden = hc * hidden_size;
    let heads = n.heads();
    assert!(
        seq > 0 && ple_dim > 0 && heads > 0 && ple_dim.is_multiple_of(heads),
        "ple::layer: {ple_dim} columns for {heads} heads"
    );
    assert!(
        hidden.len() == seq * hc_hidden
            && out.len() == seq * hc_hidden
            && w.key_proj.len() == hc_hidden * ple_dim
            && w.value_proj.len() == hidden_size * ple_dim
            && w.norm_key.len() == hc_hidden
            && w.norm_query.len() == hc_hidden
            && w.norm_conv.len() == hc_hidden
            && w.conv.len() == hc_hidden * kernel,
        "ple::layer: hidden {}, out {}, key {}, value {}, conv {} for {seq} tokens",
        hidden.len(),
        out.len(),
        w.key_proj.len(),
        w.value_proj.len(),
        w.conv.len()
    );
    let mut ids = vec![0usize; seq * heads];
    rows(tokens, n, &mut ids);
    let mut gated = vec![0.0f32; seq * hc_hidden];
    let mut gated_normed = vec![0.0f32; seq * hc_hidden];
    for t in 0..seq {
        features(
            &hidden[t * hc_hidden..(t + 1) * hc_hidden],
            &ids[t * heads..(t + 1) * heads],
            shards,
            rows_per_shard,
            w,
            hc,
            hidden_size,
            ple_dim,
            eps,
            &mut gated[t * hc_hidden..(t + 1) * hc_hidden],
            &mut gated_normed[t * hc_hidden..(t + 1) * hc_hidden],
        );
    }
    let mut convolved = vec![0.0f32; seq * hc_hidden];
    conv(&gated_normed, w.conv, hc_hidden, kernel, dilation, &mut convolved);
    for i in 0..seq * hc_hidden {
        out[i] = gated[i] + convolved[i];
    }
}

/// What a decode step remembers: the last `(kernel-1)*dilation` normalized gated values.
pub struct ConvState {
    /// `[hc*hidden, (kernel-1)*dilation]`, oldest first.
    pub state: Vec<f32>,
}

/// One decode step of a PLE layer: the same arithmetic as `layer`, over the `window` ending
/// at the current token, with the convolution reading and updating `conv`.
#[allow(clippy::too_many_arguments)]
pub fn step(
    hidden: &[f32],
    window: &[u32],
    n: &Ngram,
    shards: &[&[u8]],
    rows_per_shard: usize,
    w: &Weights,
    hc: usize,
    hidden_size: usize,
    ple_dim: usize,
    kernel: usize,
    dilation: usize,
    eps: f32,
    conv: &mut ConvState,
    out: &mut [f32],
) {
    let hc_hidden = hc * hidden_size;
    let heads = n.heads();
    assert!(
        !window.is_empty() && ple_dim > 0 && heads > 0 && ple_dim.is_multiple_of(heads),
        "ple::step: {ple_dim} columns for {heads} heads and {} tokens",
        window.len()
    );
    assert!(
        hidden.len() == hc_hidden
            && out.len() == hc_hidden
            && w.key_proj.len() == hc_hidden * ple_dim
            && w.value_proj.len() == hidden_size * ple_dim
            && w.norm_key.len() == hc_hidden
            && w.norm_query.len() == hc_hidden
            && w.norm_conv.len() == hc_hidden
            && w.conv.len() == hc_hidden * kernel
            && conv.state.len() == hc_hidden * (kernel - 1) * dilation,
        "ple::step: hidden {}, out {}, conv {}, weights for {hc} streams of {hidden_size}",
        hidden.len(),
        out.len(),
        conv.state.len()
    );
    assert!(window.len() <= n.size, "ple::step: a window of {} tokens for n-grams of {}", window.len(), n.size);
    let mut ids = vec![0usize; window.len() * heads];
    rows(window, n, &mut ids);
    let last = &ids[(window.len() - 1) * heads..];
    let mut gated = vec![0.0f32; hc_hidden];
    let mut gated_normed = vec![0.0f32; hc_hidden];
    features(hidden, last, shards, rows_per_shard, w, hc, hidden_size, ple_dim, eps, &mut gated, &mut gated_normed);
    let mut convolved = vec![0.0f32; hc_hidden];
    conv_step(&mut conv.state, &gated_normed, w.conv, hc_hidden, kernel, dilation, &mut convolved);
    for i in 0..hc_hidden {
        out[i] = gated[i] + convolved[i];
    }
}

/// One decode step of a PLE layer whose n-gram table is stored as FP8-E4M3 with a single
/// scalar `scale`.
#[allow(clippy::too_many_arguments)]
pub fn step_fp8(
    hidden: &[f32],
    window: &[u32],
    n: &Ngram,
    shards: &[&[u8]],
    rows_per_shard: usize,
    scale: f32,
    w: &Weights,
    hc: usize,
    hidden_size: usize,
    ple_dim: usize,
    kernel: usize,
    dilation: usize,
    eps: f32,
    conv: &mut ConvState,
    out: &mut [f32],
) {
    let hc_hidden = hc * hidden_size;
    let heads = n.heads();
    assert!(
        !window.is_empty() && ple_dim > 0 && heads > 0 && ple_dim.is_multiple_of(heads),
        "ple::step_fp8: {ple_dim} columns for {heads} heads and {} tokens",
        window.len()
    );
    assert!(
        hidden.len() == hc_hidden
            && out.len() == hc_hidden
            && w.key_proj.len() == hc_hidden * ple_dim
            && w.value_proj.len() == hidden_size * ple_dim
            && w.norm_key.len() == hc_hidden
            && w.norm_query.len() == hc_hidden
            && w.norm_conv.len() == hc_hidden
            && w.conv.len() == hc_hidden * kernel
            && conv.state.len() == hc_hidden * (kernel - 1) * dilation,
        "ple::step_fp8: hidden {}, out {}, conv {}, weights for {hc} streams of {hidden_size}",
        hidden.len(),
        out.len(),
        conv.state.len()
    );
    assert!(window.len() <= n.size, "ple::step_fp8: a window of {} tokens for n-grams of {}", window.len(), n.size);
    let mut ids = vec![0usize; window.len() * heads];
    rows(window, n, &mut ids);
    let last = &ids[(window.len() - 1) * heads..];
    let width = ple_dim / heads;
    let mut embedding = vec![0.0f32; ple_dim];
    gather_fp8(shards, rows_per_shard, width, scale, last, &mut embedding);
    let mut gated = vec![0.0f32; hc_hidden];
    let mut gated_normed = vec![0.0f32; hc_hidden];
    features_from_embedding(hidden, &embedding, w, hc, hidden_size, ple_dim, eps, &mut gated, &mut gated_normed);
    let mut convolved = vec![0.0f32; hc_hidden];
    conv_step(&mut conv.state, &gated_normed, w.conv, hc_hidden, kernel, dilation, &mut convolved);
    for i in 0..hc_hidden {
        out[i] = gated[i] + convolved[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden;

    const SEQ: usize = 26;
    const HC: usize = 4;
    const HIDDEN: usize = 32;
    const PLE_DIM: usize = 16;
    const HEADS: usize = 8;
    const ROWS_PER_SHARD: usize = 232;

    fn golden_ngram() -> (Ngram<'static>, Vec<&'static [u8]>) {
        use std::sync::OnceLock;
        static VOCAB: OnceLock<Vec<i64>> = OnceLock::new();
        static OFFSETS: OnceLock<Vec<i64>> = OnceLock::new();
        static MULT: OnceLock<Vec<i64>> = OnceLock::new();
        static SHARDS: OnceLock<Vec<Vec<u8>>> = OnceLock::new();
        let g = &golden::doc()["ple"];
        let vocab = VOCAB.get_or_init(|| golden::i64s(&g["vocab_sizes"]));
        let offsets = OFFSETS.get_or_init(|| golden::i64s(&g["offsets"]));
        let mult = MULT.get_or_init(|| golden::i64s(&g["multipliers"]));
        let shards = SHARDS.get_or_init(|| {
            let table = g["shards"].as_array().expect("shards");
            table
                .iter()
                .map(|s| golden::f32s(s).iter().flat_map(|v| dluth_core::f32_to_bf16(*v).to_le_bytes()).collect())
                .collect()
        });
        let n = Ngram { size: 3, heads_per_ngram: 4, eos: 1, vocab_sizes: vocab, offsets, multipliers: mult };
        (n, shards.iter().map(|s| s.as_slice()).collect())
    }

    #[test]
    fn rows_match_reference() {
        let g = &golden::doc()["ple"];
        let (n, _) = golden_ngram();
        let tokens = golden::u32s(&g["tokens"]);
        let want = golden::usizes(&g["rows"]);
        let mut got = vec![0usize; tokens.len() * HEADS];
        rows(&tokens, &n, &mut got);
        assert_eq!(got, want);
    }

    #[test]
    fn rows_reset_at_eos() {
        let g = &golden::doc()["ple"];
        let (n, _) = golden_ngram();
        let mut tokens = golden::u32s(&g["tokens"]);
        let mut before = vec![0usize; tokens.len() * HEADS];
        rows(&tokens, &n, &mut before);
        tokens[6] = 40;
        let mut after = vec![0usize; tokens.len() * HEADS];
        rows(&tokens, &n, &mut after);
        assert_ne!(before[6 * HEADS..7 * HEADS], after[6 * HEADS..7 * HEADS], "position 6 sees the changed token");
        assert_ne!(
            before[7 * HEADS..8 * HEADS],
            after[7 * HEADS..8 * HEADS],
            "the EOS token still hashes its predecessors"
        );
        for t in 8..=10 {
            assert_eq!(
                before[t * HEADS..(t + 1) * HEADS],
                after[t * HEADS..(t + 1) * HEADS],
                "position {t} starts a new segment"
            );
        }
    }

    #[test]
    #[should_panic(expected = "vocab sizes must be positive")]
    fn rows_refuse_a_zero_vocab() {
        let n =
            Ngram { size: 3, heads_per_ngram: 4, eos: 1, vocab_sizes: &[0; 8], offsets: &[0; 8], multipliers: &[1; 3] };
        let mut out = [0usize; 8];
        rows(&[1], &n, &mut out);
    }

    #[test]
    #[should_panic(expected = "ngram size")]
    fn rows_refuse_a_zero_size() {
        let n = Ngram { size: 0, heads_per_ngram: 4, eos: 1, vocab_sizes: &[], offsets: &[], multipliers: &[] };
        let mut out = [];
        rows(&[1], &n, &mut out);
    }

    #[test]
    #[should_panic(expected = "ple::conv")]
    fn conv_refuses_zero_channels() {
        let mut out = [0.0f32; 1];
        conv(&[1.0], &[], 0, 1, 1, &mut out);
    }

    #[test]
    fn gather_reads_across_shards() {
        let g = &golden::doc()["ple"];
        let (_, shards) = golden_ngram();
        let ids = golden::usizes(&g["rows"]);
        let want = golden::f32s(&g["embedding"]);
        let mut got = vec![0.0f32; ids.len() * 2];
        gather(&shards, ROWS_PER_SHARD, 2, &ids, &mut got);
        golden::close(&got, &want, 1e-6, "ple::gather");
    }

    #[test]
    fn conv_uses_ngram_dilation() {
        let weight = [1.0f32, 2.0];
        let input = [1.0f32, 0.0, 0.0, 2.0, 0.0, 0.0];
        let mut out = [0.0f32; 6];
        conv(&input, &weight, 1, 2, 3, &mut out);
        let silu = |x: f32| x * sigmoid(x);
        assert!((out[3] - silu(5.0)).abs() < 1e-6, "oldest tap at distance 3, current tap at 0: {out:?}");
        assert!((out[1] - silu(0.0)).abs() < 1e-6, "no tap at distance 1: {out:?}");
    }

    #[test]
    fn conv_step_matches_the_full_convolution() {
        let channels = 3;
        let weight: Vec<f32> = (0..channels * 3).map(|i| (i as f32 - 2.0) * 0.15).collect();
        let input: Vec<f32> = (0..7 * channels).map(|i| (i as f32 - 5.0) * 0.1).collect();
        let mut full = vec![0.0f32; 7 * channels];
        conv(&input, &weight, channels, 3, 2, &mut full);
        let mut state = vec![0.0f32; channels * (3 - 1) * 2];
        let mut step = vec![0.0f32; channels];
        for t in 0..7 {
            conv_step(&mut state, &input[t * channels..(t + 1) * channels], &weight, channels, 3, 2, &mut step);
            for c in 0..channels {
                assert!((step[c] - full[t * channels + c]).abs() < 1e-6, "step {t} channel {c}");
            }
        }
    }

    #[test]
    fn layer_matches_reference() {
        let g = &golden::doc()["ple"];
        let (n, shards) = golden_ngram();
        let tokens = golden::u32s(&g["tokens"]);
        let hidden = golden::f32s(&g["hidden"]);
        let key_proj = golden::f32s(&g["key_proj"]);
        let value_proj = golden::f32s(&g["value_proj"]);
        let norm_key = golden::f32s(&g["norm_key"]);
        let norm_query = golden::f32s(&g["norm_query"]);
        let norm_conv = golden::f32s(&g["norm_conv"]);
        let conv_weight = golden::f32s(&g["conv"]);
        let w = Weights {
            key_proj: &key_proj,
            value_proj: &value_proj,
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv: &conv_weight,
        };
        let want = golden::f32s(&g["output"]);
        let mut got = vec![0.0f32; SEQ * HC * HIDDEN];
        layer(&hidden, &tokens, &n, &shards, ROWS_PER_SHARD, &w, HC, HIDDEN, PLE_DIM, 4, 3, 1e-6, &mut got);
        golden::close(&got, &want, 1e-5, "ple::layer");
    }

    #[test]
    fn step_matches_layer() {
        let g = &golden::doc()["ple"];
        let (n, shards) = golden_ngram();
        let tokens = golden::u32s(&g["tokens"]);
        let hidden = golden::f32s(&g["hidden"]);
        let key_proj = golden::f32s(&g["key_proj"]);
        let value_proj = golden::f32s(&g["value_proj"]);
        let norm_key = golden::f32s(&g["norm_key"]);
        let norm_query = golden::f32s(&g["norm_query"]);
        let norm_conv = golden::f32s(&g["norm_conv"]);
        let conv_weight = golden::f32s(&g["conv"]);
        let w = Weights {
            key_proj: &key_proj,
            value_proj: &value_proj,
            norm_key: &norm_key,
            norm_query: &norm_query,
            norm_conv: &norm_conv,
            conv: &conv_weight,
        };
        let want = golden::f32s(&g["output"]);
        let mut conv = ConvState { state: vec![0.0f32; HC * HIDDEN * (4 - 1) * 3] };
        let mut got = vec![0.0f32; SEQ * HC * HIDDEN];
        for t in 0..SEQ {
            let start = t.saturating_sub(n.size - 1);
            step(
                &hidden[t * HC * HIDDEN..(t + 1) * HC * HIDDEN],
                &tokens[start..=t],
                &n,
                &shards,
                ROWS_PER_SHARD,
                &w,
                HC,
                HIDDEN,
                PLE_DIM,
                4,
                3,
                1e-6,
                &mut conv,
                &mut got[t * HC * HIDDEN..(t + 1) * HC * HIDDEN],
            );
        }
        golden::close(&got, &want, 1e-5, "ple::step");
    }

    #[test]
    fn gather_fp8_scales_e4m3_across_shards() {
        // Two shards of 2 rows x 2 columns: 0x38 = 1.0, 0x40 = 2.0, 0xB8 = -1.0, 0x30 = 0.5.
        let shard0 = [0x38u8, 0x40, 0xB8, 0x30];
        let shard1 = [0x44u8, 0xC4, 0x00, 0x48]; // 3.0, -3.0, 0.0, 4.0
        let shards: [&[u8]; 2] = [&shard0, &shard1];
        let mut out = [0.0f32; 6];
        gather_fp8(&shards, 2, 2, 0.25, &[0, 2, 3], &mut out);
        let want = [0.25, 0.5, 0.75, -0.75, 0.0, 1.0];
        for (i, (&a, &b)) in out.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-7, "index {i}: {a} vs {b}");
        }
    }
}

//! DeepSeek-V4.1 Engram conditional memory: deterministic prime bucket layout, NumPy-compatible
//! PCG64 hash multipliers, n-gram rolling XOR hashing with dead-token (image) barriers, MXFP8
//! table row gather, and signed-sqrt gated stream injection.
//!
//! Matches `EngramLayout`, `compute_hash_multipliers`, and `NgramHashState` in
//! `DeepSeek-V4.1-Flash-1214/inference/engram.py` and `Engram::forward` in `inference/model.py`.

use crate::blockfloat::{self, Mxfp8Row};
use crate::cpu::sigmoid;
use std::collections::HashSet;

/// Sentinel stored in the compressed-token cache for positions that cannot join an n-gram
/// (image spans).
pub const DEAD_TOKEN: i64 = -1;

/// Exact modular exponentiation `(base^exp) % modulus` for `u64` via `u128` intermediates.
fn mod_pow(mut base: u64, mut exp: u64, modulus: u64) -> u64 {
    let mut acc = 1u128;
    let m = modulus as u128;
    let mut b = (base % modulus) as u128;
    while exp > 0 {
        if exp & 1 == 1 {
            acc = (acc * b) % m;
        }
        b = (b * b) % m;
        exp >>= 1;
    }
    base = acc as u64;
    base
}

/// Deterministic Miller-Rabin primality test for all 64-bit unsigned integers.
pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let d = (n - 1) >> (n - 1).trailing_zeros();
    let s = (n - 1).trailing_zeros();
    // Deterministic witness set for all u64 (Jim Sinclair, 2011).
    for a in [2u64, 325, 9375, 28178, 450775, 9780504, 1795265022] {
        if a.is_multiple_of(n) {
            continue;
        }
        let mut x = mod_pow(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = ((x as u128 * x as u128) % n as u128) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

/// Smallest prime strictly greater than `start` that is not in `seen`.
fn find_next_prime(start: u64, seen: &HashSet<u64>) -> u64 {
    let mut c = start + 1;
    while !is_prime(c) || seen.contains(&c) {
        c += 1;
    }
    c
}

/// NumPy `SeedSequence` (4-word 32-bit pool) + `PCG64` (`pcg_setseq_128_xsl_rr_64`), matching
/// `np.random.default_rng(seed)` bit-for-bit so Engram hash multipliers match `engram.py`.
struct NumpyPcg64 {
    state: u128,
    inc: u128,
}

impl NumpyPcg64 {
    fn from_seed(seed: u64) -> Self {
        const INIT_A: u32 = 0x43b0_d7e5;
        const MULT_A: u32 = 0x931e_8875;
        const INIT_B: u32 = 0x8b51_f9dd;
        const MULT_B: u32 = 0x58f3_8ded;
        const MIX_MULT_L: u32 = 0xca01_f9dd;
        const MIX_MULT_R: u32 = 0x4973_f715;
        const XSHIFT: u32 = 16;

        let mix = |x: u32, y: u32| -> u32 {
            let r = MIX_MULT_L.wrapping_mul(x).wrapping_sub(MIX_MULT_R.wrapping_mul(y));
            r ^ (r >> XSHIFT)
        };
        let mut hash_const = INIT_A;
        let mut hashmix = |value: u32| -> u32 {
            let mut v = value ^ hash_const;
            hash_const = hash_const.wrapping_mul(MULT_A);
            v = v.wrapping_mul(hash_const);
            v ^ (v >> XSHIFT)
        };

        let entropy: Vec<u32> =
            if seed > u32::MAX as u64 { vec![seed as u32, (seed >> 32) as u32] } else { vec![seed as u32] };

        let mut pool = [0u32; 4];
        for (i, slot) in pool.iter_mut().enumerate() {
            let e = entropy.get(i).copied().unwrap_or(0);
            *slot = hashmix(e);
        }
        for i_src in 0..4 {
            for i_dst in 0..4 {
                if i_src != i_dst {
                    pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]));
                }
            }
        }
        for &e in entropy.iter().skip(4) {
            for slot in &mut pool {
                *slot = mix(*slot, hashmix(e));
            }
        }

        // SeedSequence.generate_state(4, dtype=uint64) -> 8 uint32 words.
        let mut gen_const = INIT_B;
        let mut words = [0u32; 8];
        for (i, out) in words.iter_mut().enumerate() {
            let mut v = pool[i % 4] ^ gen_const;
            gen_const = gen_const.wrapping_mul(MULT_B);
            v = v.wrapping_mul(gen_const);
            *out = v ^ (v >> XSHIFT);
        }
        let u64_at = |k: usize| (words[k] as u64) | ((words[k + 1] as u64) << 32);
        // NumPy PCG64 unpacks big-endian 128-bit state/inc from the 2-element uint64 pairs.
        let initstate = ((u64_at(0) as u128) << 64) | (u64_at(2) as u128);
        let initseq = ((u64_at(4) as u128) << 64) | (u64_at(6) as u128);

        let mut rng = Self { state: 0, inc: (initseq << 1) | 1 };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    #[inline]
    fn step(&mut self) {
        const MULT: u128 = (2_549_297_995_355_413_924u128 << 64) | 4_865_540_595_714_422_341u128;
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.step();
        let x = ((self.state >> 64) as u64) ^ (self.state as u64);
        x.rotate_right((self.state >> 122) as u32)
    }

    /// NumPy `random_bounded_uint64(off=0, rng=high-1)` (Lemire's method).
    fn bounded_u64(&mut self, high: u64) -> u64 {
        assert!(high > 0, "NumpyPcg64::bounded_u64: high must be positive");
        let rng = high - 1;
        if rng == 0 {
            return 0;
        }
        let range = rng as u128 + 1;
        let mut m = (self.next_u64() as u128) * range;
        let mut leftover = m as u64;
        if leftover < high {
            let threshold = 0u64.wrapping_sub(high) % high;
            while leftover < threshold {
                m = (self.next_u64() as u128) * range;
                leftover = m as u64;
            }
        }
        (m >> 64) as u64
    }
}

/// Computes the exact odd `i64` hash multipliers per `(engram_layer, lookback)` matching
/// `compute_hash_multipliers` in `inference/engram.py`.
pub fn compute_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: usize,
) -> Vec<Vec<i64>> {
    assert!(
        max_ngram_size >= 2 && compressed_vocab_size > 0,
        "deepseek_engram::compute_hash_multipliers: invalid args"
    );
    let bound = ((i64::MAX as u64 / compressed_vocab_size as u64) / 2).max(1);
    layer_ids
        .iter()
        .map(|&layer_id| {
            let mut rng = NumpyPcg64::from_seed(10_007u64 * layer_id as u64);
            (0..max_ngram_size).map(|_| (rng.bounded_u64(bound) * 2 + 1) as i64).collect()
        })
        .collect()
}

/// Disjoint prime bucket layout for all Engram layers (`EngramLayout` in `inference/engram.py`).
#[derive(Clone, Debug)]
pub struct EngramLayout {
    pub layer_ids: Vec<usize>,
    pub max_ngram_size: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    /// `[layer_idx][col]` prime modulus, where `col = (ngram - 2) * n_heads + head`.
    pub primes: Vec<Vec<i64>>,
    /// `[layer_idx][col]` cumulative row offset inside that layer's embedding table.
    pub offsets: Vec<Vec<i64>>,
    /// `[layer_idx]` total rows implied by the prime buckets (matches `engram_num_embeddings`).
    pub total_rows: Vec<usize>,
    /// `[layer_idx][shift]` odd hash multipliers.
    pub multipliers: Vec<Vec<i64>>,
}

impl EngramLayout {
    pub fn build(
        layer_ids: &[usize],
        max_ngram_size: usize,
        n_heads: usize,
        head_dim: usize,
        engram_vocab_size: usize,
        compressed_vocab_size: usize,
    ) -> Self {
        assert!(
            max_ngram_size >= 2 && n_heads > 0 && head_dim > 0 && engram_vocab_size > 1,
            "EngramLayout::build: invalid dimensions"
        );
        let mut seen = HashSet::new();
        let mut primes = Vec::with_capacity(layer_ids.len());
        let mut offsets = Vec::with_capacity(layer_ids.len());
        let mut total_rows = Vec::with_capacity(layer_ids.len());
        for _ in layer_ids {
            let mut layer_primes = Vec::with_capacity((max_ngram_size - 1) * n_heads);
            for _ in 0..(max_ngram_size - 1) {
                let mut current = (engram_vocab_size - 1) as u64;
                for _ in 0..n_heads {
                    current = find_next_prime(current, &seen);
                    seen.insert(current);
                    layer_primes.push(current as i64);
                }
            }
            let mut layer_offsets = Vec::with_capacity(layer_primes.len());
            let mut sum = 0i64;
            for &p in &layer_primes {
                layer_offsets.push(sum);
                sum += p;
            }
            total_rows.push(sum as usize);
            primes.push(layer_primes);
            offsets.push(layer_offsets);
        }
        let multipliers = compute_hash_multipliers(layer_ids, max_ngram_size, compressed_vocab_size);
        Self {
            layer_ids: layer_ids.to_vec(),
            max_ngram_size,
            n_heads,
            head_dim,
            primes,
            offsets,
            total_rows,
            multipliers,
        }
    }

    pub fn n_hash_cols(&self) -> usize {
        (self.max_ngram_size - 1) * self.n_heads
    }

    /// Computes hash row indices (`[layer_idx][n_hash_cols]`) for position `pos` given the
    /// compressed token history `history[0..=pos]` (where dead/image positions hold [`DEAD_TOKEN`]).
    ///
    /// Matches `NgramHashState::forward` in `inference/engram.py:169-184`.
    pub fn hash_at(&self, history: &[i64], pos: usize, pad_compressed_id: i64) -> Vec<Vec<usize>> {
        assert!(pos < history.len(), "EngramLayout::hash_at: pos {pos} >= history len {}", history.len());
        let mut tokens = vec![pad_compressed_id; self.max_ngram_size];
        let mut blocked = false;
        for (shift, slot) in tokens.iter_mut().enumerate() {
            if pos < shift {
                blocked = true;
            } else {
                let src = history[pos - shift];
                if src == DEAD_TOKEN {
                    blocked = true;
                }
                if !blocked {
                    *slot = src;
                }
            }
        }

        let mut all_layers = Vec::with_capacity(self.layer_ids.len());
        for li in 0..self.layer_ids.len() {
            let mult = &self.multipliers[li];
            let primes = &self.primes[li];
            let offsets = &self.offsets[li];
            let mut rolling = tokens[0] * mult[0];
            let mut ids = Vec::with_capacity(self.n_hash_cols());
            for ngram_idx in 0..(self.max_ngram_size - 1) {
                rolling ^= tokens[ngram_idx + 1] * mult[ngram_idx + 1];
                let base = ngram_idx * self.n_heads;
                for h in 0..self.n_heads {
                    let col = base + h;
                    let bucket = rolling.rem_euclid(primes[col]);
                    ids.push((bucket + offsets[col]) as usize);
                }
            }
            all_layers.push(ids);
        }
        all_layers
    }
}

/// Gathers `ids.len()` rows of width `head_dim` from an MXFP8 Engram embedding table
/// (`values`: `[rows, head_dim]` `F8_E4M3`, `scales`: `[rows, head_dim / 32]` `F8_E8M0`).
pub fn gather_mxfp8_rows(values: &[u8], scales: &[u8], head_dim: usize, ids: &[usize], out: &mut [f32]) {
    assert!(
        head_dim > 0 && head_dim.is_multiple_of(blockfloat::MXFP8_BLOCK) && out.len() == ids.len() * head_dim,
        "deepseek_engram::gather_mxfp8_rows: shape mismatch"
    );
    let scale_cols = head_dim / blockfloat::MXFP8_BLOCK;
    for (slot, &row) in ids.iter().enumerate() {
        let v = &values[row * head_dim..(row + 1) * head_dim];
        let s = &scales[row * scale_cols..(row + 1) * scale_cols];
        blockfloat::decode_mxfp8_row(
            Mxfp8Row { values: v, scales: s },
            &mut out[slot * head_dim..(slot + 1) * head_dim],
        );
    }
}

/// Applies DeepSeek-V4.1's gated Engram injection to `hc_mult` parallel residual streams
/// (`Engram::forward` in `inference/model.py:350-365`).
///
/// - `x` and `out`: `[hc_mult * hidden]`
/// - `kv`: `[(hc_mult + 1) * hidden]` (first `hc_mult * hidden` is `key`, last `hidden` is `value`)
/// - `q_weight`, `k_weight`: `[hc_mult * hidden]`
/// - `active`: when `false` (image token), gate is forced to 0 and `out == x`.
#[allow(clippy::too_many_arguments)]
pub fn inject(
    x: &[f32],
    kv: &[f32],
    q_weight: &[f32],
    k_weight: &[f32],
    hc_mult: usize,
    hidden: usize,
    eps: f32,
    active: bool,
    out: &mut [f32],
) {
    let hc_dim = hc_mult * hidden;
    assert!(
        hc_mult > 0
            && hidden > 0
            && x.len() == hc_dim
            && kv.len() == hc_dim + hidden
            && q_weight.len() == hc_dim
            && k_weight.len() == hc_dim
            && out.len() == hc_dim,
        "deepseek_engram::inject: shape mismatch"
    );
    if !active {
        out.copy_from_slice(x);
        return;
    }
    let key = &kv[..hc_dim];
    let value = &kv[hc_dim..];
    let inv_sqrt_d = (hidden as f32).powf(-0.5);
    const CLAMP_MIN: f32 = 1e-6;

    for s in 0..hc_mult {
        let off = s * hidden;
        let hs = &x[off..off + hidden];
        let ks = &key[off..off + hidden];
        let qs = &q_weight[off..off + hidden];
        let kws = &k_weight[off..off + hidden];

        let h_ms = hs.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
        let k_ms = ks.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
        let rstd = (h_ms + eps).sqrt().recip() * (k_ms + eps).sqrt().recip();
        let dot: f32 =
            hs.iter().zip(ks).zip(qs.iter().zip(kws)).map(|((&h, &k), (&qw, &kw))| h * (qw * kw) * k).sum::<f32>()
                * rstd
                * inv_sqrt_d;
        let signed_sqrt = dot.abs().max(CLAMP_MIN).sqrt().copysign(dot);
        let gate = sigmoid(signed_sqrt);

        let dst = &mut out[off..off + hidden];
        for ((o, &h), &v) in dst.iter_mut().zip(hs).zip(value) {
            *o = h + gate * v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_multipliers_match_numpy_default_rng_bit_for_bit() {
        // Recorded directly from DeepSeek-V4.1-Flash-1214/inference/engram.py using NumPy default_rng.
        let real = compute_hash_multipliers(&[1, 14], 4, 99_092);
        assert_eq!(real[0], [76_632_096_046_245, 4_839_876_093_313, 35_959_672_319_349, 73_987_337_458_391]);
        assert_eq!(real[1], [67_716_810_739_261, 51_510_806_800_915, 30_921_347_202_721, 82_619_226_485_591]);

        let tiny = compute_hash_multipliers(&[1], 3, 32);
        assert_eq!(tiny[0], [237_300_864_419_207_287, 14_987_281_307_456_977, 111_353_620_295_905_115]);
    }

    #[test]
    fn prime_layout_matches_published_1214_engram_table_sizes() {
        let layout = EngramLayout::build(&[1, 14], 4, 8, 256, 16_000_000, 99_092);
        // Exact `engram_num_embeddings` from DeepSeek-V4.1-Flash-1214/config.json!
        assert_eq!(layout.total_rows, [384_006_168, 384_016_682]);
    }

    #[test]
    fn dead_token_blocks_ngram_lookback_and_inactive_inject_is_identity() {
        let layout = EngramLayout::build(&[1], 3, 2, 32, 16, 32);
        let pad = 2i64;
        // Position 2 sees [7, 5, pad] when pos 0 is DEAD; same as [7, 5, pad] at start of sequence.
        let a = layout.hash_at(&[DEAD_TOKEN, 5, 7], 2, pad);
        let b = layout.hash_at(&[5, 7], 1, pad);
        assert_eq!(a, b);

        // Inactive (image) token passes streams through unchanged.
        let x = [1.0, 2.0, 3.0, 4.0];
        let kv = [0.5, -0.5, 0.25, 0.75, 10.0, 20.0];
        let w = [1.0; 4];
        let mut out = [0.0; 4];
        inject(&x, &kv, &w, &w, 2, 2, 1e-20, false, &mut out);
        assert_eq!(out, x);
        // Active token changes streams.
        inject(&x, &kv, &w, &w, 2, 2, 1e-20, true, &mut out);
        assert_ne!(out, x);
    }
}

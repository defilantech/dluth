//! Choosing a token from the scores of a position: the highest, or a draw.

/// How a token is chosen. With a temperature of 0 the highest score wins; otherwise a
/// token is drawn with probability proportional to `exp(score / temperature)`, keeping at
/// most `top_k` highest-scoring tokens when `top_k > 0`, and then the smallest set of most
/// likely remaining tokens whose probabilities add up to `top_p`. When `presence_penalty`
/// is non-zero, every token already emitted in this generation has its score reduced by
/// `presence_penalty` before selection.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sampling {
    pub temperature: f32,
    pub top_p: f32,
    /// Maximum number of highest-scoring tokens kept before `top_p` filtering (`0` disables).
    pub top_k: usize,
    /// Subtracts this penalty from the score of any token already emitted in this generation
    /// (`0.0` disables). Positive values discourage repetition.
    pub presence_penalty: f32,
    pub seed: u64,
}

impl Sampling {
    /// Always the highest score.
    pub fn greedy() -> Self {
        Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 0 }
    }
}

/// Presence-penalty state passed to device-side top-`k` extraction and penalty-aware drafting.
///
/// For a single row (`batch == 1`), every token whose bit is set in `seen_bits` has `penalty`
/// subtracted before ranking. For a speculative verify batch of `tokens[0..batch]`, row `0` uses
/// `seen_bits` directly (the anchor `tokens[0]` was already recorded) and row `i > 0` advances
/// through accepted draft tokens `tokens[1..=i]`, clearing the base set whenever
/// `reset_on == Some(tok)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PresencePenalty<'a> {
    pub penalty: f32,
    /// Packed little-endian bitset (`u64` words; bit `id & 63` of word `id >> 6`).
    pub seen_bits: &'a [u64],
    /// Optional boundary token id (e.g. `</think>`) whose emission clears the seen set.
    pub reset_on: Option<u32>,
}

impl PresencePenalty<'_> {
    /// Whether `id` is set in the base `seen_bits` bitset.
    #[inline]
    pub fn is_seen(&self, id: usize) -> bool {
        let word = id >> 6;
        self.seen_bits.get(word).is_some_and(|w| (w & (1u64 << (id & 63))) != 0)
    }

    /// Whether `id` is penalized on a verify row after accepting `draft_prefix` (`tokens[1..=row]`).
    #[inline]
    pub fn row_is_seen(&self, draft_prefix: &[u32], id: usize) -> bool {
        let mut use_base = true;
        let mut after_reset = 0usize;
        if let Some(reset) = self.reset_on {
            for (j, &tok) in draft_prefix.iter().enumerate() {
                if tok == reset {
                    use_base = false;
                    after_reset = j + 1;
                }
            }
        }
        if use_base && self.is_seen(id) {
            return true;
        }
        let target = id as u32;
        draft_prefix[after_reset..].contains(&target)
    }
}

/// Draws tokens. The same seed and the same scores give the same tokens.
pub struct Sampler {
    temperature: f32,
    top_p: f32,
    top_k: usize,
    presence_penalty: f32,
    seen_bits: Vec<u64>,
    /// Optional token id (e.g. `</think>`) whose emission clears `seen_bits` so tokens
    /// produced in an earlier channel do not penalize the following channel.
    reset_seen_on: Option<u32>,
    state: u64,
}

/// A token whose score is this far (in units of the temperature) below the best has less
/// than a billionth of its probability and is never drawn.
const REACH: f32 = 21.0;

impl Sampler {
    /// Values outside their ranges are taken as the nearest allowed one: a temperature
    /// below 0 or not a number as 0, a `top_p` outside (0, 1] or not a number as 1, and a
    /// non-finite `presence_penalty` as 0.
    pub fn new(sampling: Sampling) -> Self {
        let temperature =
            if sampling.temperature > 0.0 && sampling.temperature.is_finite() { sampling.temperature } else { 0.0 };
        let top_p = if sampling.top_p > 0.0 && sampling.top_p <= 1.0 { sampling.top_p } else { 1.0 };
        let presence_penalty = if sampling.presence_penalty.is_finite() { sampling.presence_penalty } else { 0.0 };
        Sampler {
            temperature,
            top_p,
            top_k: sampling.top_k,
            presence_penalty,
            seen_bits: Vec::new(),
            reset_seen_on: None,
            state: sampling.seed,
        }
    }

    /// Clears the recorded presence-penalty token set (for example, after forcing `</think>`).
    pub fn clear_seen(&mut self) {
        self.seen_bits.clear();
    }

    /// Configures a boundary token id whose emission clears the presence-penalty token set.
    pub fn reset_seen_on(&mut self, token: Option<u32>) {
        self.reset_seen_on = token;
    }

    /// Whether every choice is simply the highest unpenalized score.
    pub fn is_greedy(&self) -> bool {
        self.temperature == 0.0 && self.presence_penalty == 0.0
    }

    /// The configured `top_k` cap (`0` when disabled).
    pub fn top_k(&self) -> usize {
        self.top_k
    }

    /// The smallest number of top-scoring `(token_id, logit)` pairs needed to reproduce
    /// `pick` without applying `presence_penalty` on the device: `Some(1)` when greedy,
    /// `Some(top_k)` when `top_k > 0`, or `None` when full-vocabulary logits are required
    /// (including whenever `presence_penalty != 0`).
    pub fn effective_top_k(&self) -> Option<usize> {
        if self.presence_penalty != 0.0 {
            return None;
        }
        if self.is_greedy() {
            Some(1)
        } else if self.top_k > 0 {
            Some(self.top_k)
        } else {
            None
        }
    }

    /// The smallest number of top-scoring `(token_id, adjusted_score)` pairs needed to
    /// reproduce `pick` once `presence_penalty` has already been applied before ranking:
    /// `Some(1)` when `temperature == 0.0`, `Some(top_k)` when `top_k > 0`, or `None` when
    /// full-vocabulary logits are required.
    pub fn penalized_top_k(&self) -> Option<usize> {
        if self.temperature == 0.0 {
            Some(1)
        } else if self.top_k > 0 {
            Some(self.top_k)
        } else {
            None
        }
    }

    /// Active presence-penalty state for device-side top-`k` extraction and drafting, or `None`
    /// when `presence_penalty == 0.0`.
    pub fn presence_penalty_state(&self) -> Option<PresencePenalty<'_>> {
        (self.presence_penalty != 0.0).then_some(PresencePenalty {
            penalty: self.presence_penalty,
            seen_bits: &self.seen_bits,
            reset_on: self.reset_seen_on,
        })
    }

    #[inline]
    fn is_seen(&self, id: usize) -> bool {
        let word = id >> 6;
        self.seen_bits.get(word).is_some_and(|w| (w & (1u64 << (id & 63))) != 0)
    }

    #[inline]
    fn record(&mut self, id: u32) {
        if self.presence_penalty == 0.0 {
            return;
        }
        if self.reset_seen_on == Some(id) {
            self.seen_bits.clear();
            return;
        }
        let idx = id as usize;
        let word = idx >> 6;
        if word >= self.seen_bits.len() {
            self.seen_bits.resize(word + 1, 0);
        }
        self.seen_bits[word] |= 1u64 << (idx & 63);
    }

    /// A number in [0, 1), the next of a fixed sequence for the seed (the splitmix64
    /// generator: Steele, Lea and Flood, "Fast splittable pseudorandom number generators",
    /// 2014).
    fn uniform(&mut self) -> f64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick_near(&mut self, mut near: Vec<(u32, f64)>) -> u32 {
        // Most likely first; equal weights by token id, so the order does not depend on
        // anything but the scores.
        near.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.top_k > 0 {
            near.truncate(self.top_k);
        }
        let total: f64 = near.iter().map(|(_, w)| w).sum();
        if self.top_p < 1.0 {
            let mut kept = 0.0;
            let mut count = 0;
            for (_, w) in &near {
                kept += w;
                count += 1;
                if kept >= self.top_p as f64 * total {
                    break;
                }
            }
            near.truncate(count);
        }
        let total: f64 = near.iter().map(|(_, w)| w).sum();
        let mut left = self.uniform() * total;
        for (token, w) in &near {
            if left < *w {
                return *token;
            }
            left -= w;
        }
        // Rounding left a sliver past the last weight.
        near[near.len() - 1].0
    }

    /// True when `pick` reduces to deterministic lowest-id argmax with no presence penalty.
    pub fn is_greedy_no_penalty(&self) -> bool {
        self.temperature == 0.0 && self.presence_penalty == 0.0
    }

    /// The token chosen from `scores` (one per token, not empty). Ties for the highest
    /// score go to the lowest token id, as in greedy generation everywhere else.
    pub fn pick(&mut self, scores: &[f32]) -> u32 {
        if self.presence_penalty != 0.0 && !self.seen_bits.is_empty() {
            let penalty = self.presence_penalty;
            let mut best = 0;
            let mut best_score = if self.is_seen(0) { scores[0] - penalty } else { scores[0] };
            for (i, &v) in scores.iter().enumerate().skip(1) {
                let s = if self.is_seen(i) { v - penalty } else { v };
                if s > best_score {
                    best = i;
                    best_score = s;
                }
            }
            if self.temperature == 0.0 || !best_score.is_finite() {
                let chosen = best as u32;
                self.record(chosen);
                return chosen;
            }
            let floor = best_score - REACH * self.temperature;
            let near: Vec<(u32, f64)> = scores
                .iter()
                .enumerate()
                .filter_map(|(i, &v)| {
                    let s = if self.is_seen(i) { v - penalty } else { v };
                    (s >= floor).then(|| (i as u32, (((s - best_score) / self.temperature) as f64).exp()))
                })
                .collect();
            let chosen = self.pick_near(near);
            self.record(chosen);
            return chosen;
        }
        let mut best = 0;
        for (i, v) in scores.iter().enumerate() {
            if *v > scores[best] {
                best = i;
            }
        }
        // A best score that is not a finite number leaves nothing to weigh the others
        // against: the choice is then the one greedy makes.
        if self.temperature == 0.0 || !scores[best].is_finite() {
            let chosen = best as u32;
            self.record(chosen);
            return chosen;
        }
        // Only tokens within reach of the best can be drawn: a few hundred of a vocabulary
        // of hundreds of thousands, so sorting them is cheap.
        let floor = scores[best] - REACH * self.temperature;
        let near: Vec<(u32, f64)> = scores
            .iter()
            .enumerate()
            .filter(|(_, s)| **s >= floor)
            .map(|(i, s)| (i as u32, (((s - scores[best]) / self.temperature) as f64).exp()))
            .collect();
        let chosen = self.pick_near(near);
        self.record(chosen);
        chosen
    }

    /// Draws from pre-extracted top-`k` `(token_id, logit)` pairs (ordered descending by
    /// logit with ties broken by lowest token id). Matches `pick` on the full vocabulary
    /// whenever `candidates` holds at least `effective_top_k()` top entries.
    pub fn pick_from_top(&mut self, candidates: &[(u32, f32)]) -> u32 {
        if candidates.is_empty() {
            return 0;
        }
        let penalty = self.presence_penalty;
        let adj = |id: u32, s: f32| -> f32 {
            if penalty != 0.0 && self.is_seen(id as usize) {
                s - penalty
            } else {
                s
            }
        };
        let mut best = 0;
        let mut best_score = adj(candidates[0].0, candidates[0].1);
        for (i, &(id, v)) in candidates.iter().enumerate().skip(1) {
            let s = adj(id, v);
            let bid = candidates[best].0;
            if s > best_score || (s == best_score && id < bid) {
                best = i;
                best_score = s;
            }
        }
        let best_id = candidates[best].0;
        if self.temperature == 0.0 || !best_score.is_finite() {
            self.record(best_id);
            return best_id;
        }
        let floor = best_score - REACH * self.temperature;
        let near: Vec<(u32, f64)> = candidates
            .iter()
            .filter_map(|&(id, v)| {
                let s = adj(id, v);
                (s >= floor).then(|| (id, (((s - best_score) / self.temperature) as f64).exp()))
            })
            .collect();
        let chosen = self.pick_near(near);
        self.record(chosen);
        chosen
    }

    /// Draws from pre-extracted top-`k` `(token_id, adjusted_score)` pairs where
    /// `presence_penalty` has already been subtracted before ranking (ordered descending by
    /// adjusted score with ties broken by lowest token id). Matches `pick` on the full
    /// vocabulary whenever `candidates` holds at least `penalized_top_k()` entries.
    pub fn pick_from_adjusted_top(&mut self, candidates: &[(u32, f32)]) -> u32 {
        if candidates.is_empty() {
            return 0;
        }
        let mut best = 0;
        let mut best_score = candidates[0].1;
        for (i, &(id, s)) in candidates.iter().enumerate().skip(1) {
            let bid = candidates[best].0;
            if s > best_score || (s == best_score && id < bid) {
                best = i;
                best_score = s;
            }
        }
        let best_id = candidates[best].0;
        if self.temperature == 0.0 || !best_score.is_finite() {
            self.record(best_id);
            return best_id;
        }
        let floor = best_score - REACH * self.temperature;
        let near: Vec<(u32, f64)> = candidates
            .iter()
            .filter(|&&(_, s)| s >= floor)
            .map(|&(id, s)| (id, (((s - best_score) / self.temperature) as f64).exp()))
            .collect();
        let chosen = self.pick_near(near);
        self.record(chosen);
        chosen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scores() -> Vec<f32> {
        // Probabilities at temperature 1: 0.5, 0.25, 0.125, 0.125 for tokens 3, 0, 1, 2.
        let p = [0.25f32, 0.125, 0.125, 0.5];
        p.iter().map(|p| p.ln() + 7.0).collect()
    }

    fn draws(sampling: Sampling, n: usize) -> [usize; 4] {
        let mut sampler = Sampler::new(sampling);
        let mut counts = [0; 4];
        for _ in 0..n {
            counts[sampler.pick(&scores()) as usize] += 1;
        }
        counts
    }

    #[test]
    fn temperature_zero_is_the_highest_score_and_ties_go_to_the_lowest_id() {
        let mut greedy = Sampler::new(Sampling::greedy());
        assert!(greedy.is_greedy());
        assert_eq!(greedy.effective_top_k(), Some(1));
        assert_eq!(greedy.pick(&scores()), 3);
        assert_eq!(greedy.pick(&[1.0, 5.0, 5.0, 2.0]), 1);
        // Out-of-range settings fall back to greedy and to no cut.
        for t in [-1.0, f32::NAN] {
            assert!(Sampler::new(Sampling { temperature: t, top_p: 7.0, top_k: 0, presence_penalty: 0.0, seed: 1 })
                .is_greedy());
        }
    }

    #[test]
    fn draws_follow_the_probabilities() {
        let counts =
            draws(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 42 }, 40_000);
        // Expected 10000, 5000, 5000, 20000; three standard deviations are under 300.
        for (got, want) in counts.iter().zip([10_000.0f64, 5_000.0, 5_000.0, 20_000.0]) {
            assert!((*got as f64 - want).abs() < 300.0, "{counts:?}");
        }
        // A lower temperature sharpens: at 0.5 the probabilities are squared and renormalized
        // (16, 4, 1, 1 parts of 22 for tokens 3, 0, 1, 2).
        let counts =
            draws(Sampling { temperature: 0.5, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 42 }, 22_000);
        assert!(
            (counts[3] as f64 - 16_000.0).abs() < 250.0 && (counts[1] as f64 - 1_000.0).abs() < 120.0,
            "{counts:?}"
        );
    }

    #[test]
    fn top_p_keeps_the_smallest_set_of_most_likely_tokens() {
        // 0.5 is reached by token 3 alone; 0.6 needs token 0 too; 0.8 a third (the lower id
        // of the two equal ones).
        assert_eq!(
            draws(Sampling { temperature: 1.0, top_p: 0.5, top_k: 0, presence_penalty: 0.0, seed: 7 }, 500),
            [0, 0, 0, 500]
        );
        let counts = draws(Sampling { temperature: 1.0, top_p: 0.6, top_k: 0, presence_penalty: 0.0, seed: 7 }, 3_000);
        assert!(counts[1] == 0 && counts[2] == 0 && (counts[0] as f64 - 1_000.0).abs() < 100.0, "{counts:?}");
        let counts = draws(Sampling { temperature: 1.0, top_p: 0.8, top_k: 0, presence_penalty: 0.0, seed: 7 }, 3_000);
        assert!(counts[1] > 200 && counts[2] == 0, "{counts:?}");
    }

    #[test]
    fn top_k_truncates_before_top_p_and_breaks_ties_by_lowest_id() {
        // top_k = 1 always picks token 3.
        assert_eq!(
            draws(Sampling { temperature: 1.0, top_p: 1.0, top_k: 1, presence_penalty: 0.0, seed: 7 }, 500),
            [0, 0, 0, 500]
        );
        // top_k = 2 keeps only tokens 3 (0.5) and 0 (0.25) -> 2:1 ratio.
        let counts = draws(Sampling { temperature: 1.0, top_p: 1.0, top_k: 2, presence_penalty: 0.0, seed: 7 }, 3_000);
        assert!(counts[1] == 0 && counts[2] == 0 && (counts[0] as f64 - 1_000.0).abs() < 100.0, "{counts:?}");
        // top_k = 3 breaks the tie between tokens 1 and 2 in favor of token 1.
        let counts = draws(Sampling { temperature: 1.0, top_p: 1.0, top_k: 3, presence_penalty: 0.0, seed: 7 }, 3_000);
        assert!(counts[1] > 200 && counts[2] == 0, "{counts:?}");
        // top_k truncates before top_p: with top_k = 2 (masses 0.5, 0.25; total 0.75),
        // top_p = 0.65 sees 0.5 / 0.75 = 0.667 >= 0.65 so only token 3 is kept.
        assert_eq!(
            draws(Sampling { temperature: 1.0, top_p: 0.65, top_k: 2, presence_penalty: 0.0, seed: 7 }, 500),
            [0, 0, 0, 500]
        );
    }

    #[test]
    fn presence_penalty_penalizes_emitted_tokens_once_and_disables_device_topk() {
        // Greedy with presence_penalty = 2.0 on [1.0, 2.5, 2.0, 0.0]:
        // step 1: 1 (2.5); step 2: 2 (2.0 > 0.5); step 3: 0 (1.0 > 0.5);
        // step 4: 1 again (0.5 > 0.0 for both 2 and 3, and -1.0 for 0); presence, not frequency.
        let logits = [1.0f32, 2.5, 2.0, 0.0];
        let mut greedy =
            Sampler::new(Sampling { temperature: 0.0, top_p: 1.0, top_k: 2, presence_penalty: 2.0, seed: 0 });
        assert_eq!(greedy.effective_top_k(), None, "non-zero presence_penalty needs full-vocab logits");
        let seq: Vec<u32> = (0..5).map(|_| greedy.pick(&logits)).collect();
        assert_eq!(seq, vec![1, 2, 0, 1, 1]);

        // Stochastic with top_k = 1 and high presence_penalty: token 1 wins first, then drops
        // below token 2 so token 2 must be chosen next.
        let mut stoch =
            Sampler::new(Sampling { temperature: 1.0, top_p: 0.95, top_k: 1, presence_penalty: 5.0, seed: 7 });
        assert_eq!(stoch.effective_top_k(), None);
        assert_eq!(stoch.pick(&logits), 1);
        assert_eq!(stoch.pick(&logits), 2);
        assert_eq!(stoch.pick(&logits), 0);
        assert_eq!(stoch.pick(&logits), 3);

        // Large token ids beyond the first 64-bit word work too.
        let mut big = vec![0.0f32; 200];
        big[150] = 3.0;
        big[151] = 2.0;
        let mut s = Sampler::new(Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 2.0, seed: 0 });
        assert_eq!(s.pick(&big), 150);
        assert_eq!(s.pick(&big), 151);

        // `reset_seen_on` clears seen tokens when the boundary token is emitted so tokens from
        // an earlier channel (like `<think>`) no longer penalize the next channel.
        let mut scoped =
            Sampler::new(Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 2.0, seed: 0 });
        scoped.reset_seen_on(Some(3));
        assert_eq!(scoped.pick(&[1.0, 2.5, 2.0, 0.0]), 1);
        assert_eq!(scoped.pick(&[1.0, 2.5, 2.0, 0.0]), 2);
        // Emitting boundary token 3 clears the seen set, so token 1 wins again on the next step.
        assert_eq!(scoped.pick(&[0.0, 0.0, 0.0, 5.0]), 3);
        assert_eq!(scoped.pick(&[1.0, 2.5, 2.0, 0.0]), 1);
    }

    #[test]
    fn pick_from_top_matches_full_pick_bit_for_bit() {
        let mut logits = vec![-10.0f32; 256];
        for (i, v) in logits.iter_mut().enumerate() {
            *v = ((i * 37 + 11) % 97) as f32 * 0.15 - 3.0;
        }
        // Tie at the top and tie at the k boundary.
        logits[42] = 12.5;
        logits[99] = 12.5;
        let top_pairs = |k: usize| -> Vec<(u32, f32)> {
            let mut all: Vec<(u32, f32)> = logits.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            all.truncate(k);
            all
        };
        for sampling in [
            Sampling::greedy(),
            Sampling { temperature: 1.0, top_p: 1.0, top_k: 1, presence_penalty: 0.0, seed: 11 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 0.0, seed: 17 },
            Sampling { temperature: 0.7, top_p: 0.8, top_k: 8, presence_penalty: 0.0, seed: 23 },
            Sampling { temperature: 1.3, top_p: 1.0, top_k: 32, presence_penalty: 0.0, seed: 31 },
        ] {
            let k = sampling.top_k.max(1);
            let pairs = top_pairs(k);
            let mut full = Sampler::new(sampling);
            let mut top = Sampler::new(sampling);
            assert_eq!(full.effective_top_k(), Some(k));
            for step in 0..128 {
                assert_eq!(top.pick_from_top(&pairs), full.pick(&logits), "mismatch at step {step} for {sampling:?}");
            }
        }
        assert_eq!(
            Sampler::new(Sampling { temperature: 1.0, top_p: 0.95, top_k: 0, presence_penalty: 0.0, seed: 1 })
                .effective_top_k(),
            None
        );
    }

    #[test]
    fn pick_from_adjusted_top_matches_full_pick_with_presence_penalty_and_reset() {
        let logits: Vec<f32> = (0..128)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(2_654_435_761) >> 16) as f32 / 65536.0;
                (x * 8.0) - 4.0
            })
            .collect();
        let extract_adjusted = |scores: &[f32], k: usize, presence: Option<PresencePenalty<'_>>| {
            let mut pairs: Vec<(u32, f32)> = scores
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let s = match presence {
                        Some(p) if p.is_seen(i) => v - p.penalty,
                        _ => v,
                    };
                    (i as u32, s)
                })
                .collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            pairs.truncate(k);
            pairs
        };

        for sampling in [
            Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 1.5, seed: 0 },
            Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: -0.8, seed: 0 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 0.7, seed: 17 },
            Sampling { temperature: 0.7, top_p: 0.8, top_k: 8, presence_penalty: 1.5, seed: 23 },
            Sampling { temperature: 1.1, top_p: 0.9, top_k: 5, presence_penalty: -0.5, seed: 31 },
        ] {
            let k = if sampling.temperature == 0.0 { 1 } else { sampling.top_k };
            let mut full = Sampler::new(sampling);
            let mut top = Sampler::new(sampling);
            // Pick one token that actually gets drawn to exercise mid-stream reset_seen_on.
            full.reset_seen_on(Some(5));
            top.reset_seen_on(Some(5));
            assert_eq!(full.penalized_top_k(), Some(k));
            for step in 0..64 {
                let pairs = extract_adjusted(&logits, k, top.presence_penalty_state());
                assert_eq!(
                    top.pick_from_adjusted_top(&pairs),
                    full.pick(&logits),
                    "mismatch at step {step} for {sampling:?}"
                );
            }
        }
        assert_eq!(
            Sampler::new(Sampling { temperature: 1.0, top_p: 0.95, top_k: 0, presence_penalty: 0.7, seed: 1 })
                .penalized_top_k(),
            None
        );

        // Verify speculative row seen-set evolution across draft tokens and a mid-batch reset.
        let base_bits = [1u64 << 3];
        let p = PresencePenalty { penalty: 1.0, seen_bits: &base_bits, reset_on: Some(9) };
        assert!(p.row_is_seen(&[], 3));
        assert!(!p.row_is_seen(&[], 7));
        assert!(p.row_is_seen(&[7], 3));
        assert!(p.row_is_seen(&[7], 7));
        // Reset on token 9 clears both base bit 3 and earlier draft token 7.
        assert!(!p.row_is_seen(&[7, 9], 3));
        assert!(!p.row_is_seen(&[7, 9], 7));
        assert!(!p.row_is_seen(&[7, 9], 9));
        // Tokens after the reset are penalized on subsequent rows.
        assert!(!p.row_is_seen(&[7, 9, 12], 3));
        assert!(p.row_is_seen(&[7, 9, 12], 12));
    }

    #[test]
    fn the_same_seed_gives_the_same_draws_and_another_seed_others() {
        let run = |seed| {
            let mut s = Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed });
            (0..64).map(|_| s.pick(&scores())).collect::<Vec<_>>()
        };
        assert_eq!(run(5), run(5));
        assert_ne!(run(5), run(6));
    }

    #[test]
    fn scores_that_are_not_numbers_do_not_stop_a_draw() {
        let mut s = Sampler::new(Sampling { temperature: 1.0, top_p: 0.9, top_k: 0, presence_penalty: 0.0, seed: 3 });
        // The first score is what "best" starts from; nothing compares with it.
        assert_eq!(s.pick(&[f32::NAN, 1.0, 2.0]), 0);
        assert_eq!(s.pick(&[f32::NAN; 4]), 0);
        // Elsewhere, such a score is simply never drawn.
        for _ in 0..200 {
            assert_ne!(s.pick(&[1.0, f32::NAN, 1.5]), 1);
        }
        assert_eq!(s.pick(&[f32::NEG_INFINITY, f32::NEG_INFINITY]), 0);
        assert_eq!(Sampler::new(Sampling::greedy()).pick(&[f32::NAN, 3.0]), 0);
    }

    #[test]
    fn a_far_less_likely_token_is_never_drawn_and_one_token_is_always_it() {
        let mut s = Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 3 });
        for _ in 0..2_000 {
            assert_eq!(s.pick(&[0.0, 40.0, -5.0]), 1);
        }
        assert_eq!(s.pick(&[2.5]), 0);
    }
}

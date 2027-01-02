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

/// Advances a splitmix64 PRNG state and returns a uniform `f64` in `[0, 1)`.
///
/// Matches `Sampler`'s internal generator bit for bit so distributed speculative draft and
/// verify ranks share identical deterministic draws from one seed.
#[inline]
pub fn splitmix64_next(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z >> 11) as f64 / (1u64 << 53) as f64
}

/// Computes `(max_logit, sum_exp)` over `logits` at `temperature > 0` in `f64`.
pub fn softmax_stats(logits: &[f32], temperature: f32) -> (f32, f64) {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_logit.is_finite() || logits.is_empty() {
        return (max_logit, 0.0);
    }
    let inv_t = 1.0 / (temperature as f64);
    let sum_exp: f64 = logits.iter().map(|&v| (((v - max_logit) as f64) * inv_t).exp()).sum();
    (max_logit, sum_exp)
}

/// Draws a token from the full softmax `softmax(logits / temperature)` using uniform `u in [0, 1)`.
///
/// Returns `(chosen_id, prob_of_chosen, max_logit, sum_exp)`.
pub fn sample_softmax_token(logits: &[f32], temperature: f32, u: f64) -> (u32, f64, f32, f64) {
    if logits.is_empty() {
        return (0, 0.0, f32::NEG_INFINITY, 0.0);
    }
    let (max_logit, sum_exp) = softmax_stats(logits, temperature);
    if !max_logit.is_finite() || sum_exp <= 0.0 {
        return (0, 1.0, max_logit, 1.0);
    }
    let inv_t = 1.0 / (temperature as f64);
    let target = u.clamp(0.0, 1.0 - f64::EPSILON) * sum_exp;
    let mut cum = 0.0f64;
    let mut last_idx = logits.len() - 1;
    let mut last_w = 0.0f64;
    for (i, &v) in logits.iter().enumerate() {
        let w = (((v - max_logit) as f64) * inv_t).exp();
        if w > 0.0 {
            last_idx = i;
            last_w = w;
        }
        cum += w;
        if cum > target {
            return (i as u32, w / sum_exp, max_logit, sum_exp);
        }
    }
    (last_idx as u32, last_w / sum_exp, max_logit, sum_exp)
}

/// Draws a token from the exact speculative residual distribution `norm(max(0, p(v) - q(v)))`
/// using uniform `u in [0, 1)`. Falls back to sampling `p` when the residual mass is zero.
#[allow(clippy::too_many_arguments)]
pub fn sample_residual_token(
    p_logits: &[f32],
    p_max: f32,
    p_sum: f64,
    q_logits: &[f32],
    q_max: f32,
    q_sum: f64,
    temperature: f32,
    u: f64,
) -> u32 {
    debug_assert_eq!(p_logits.len(), q_logits.len());
    if p_logits.is_empty() || p_sum <= 0.0 || q_sum <= 0.0 {
        return sample_softmax_token(p_logits, temperature, u).0;
    }
    let inv_t = 1.0 / (temperature as f64);
    let p_inv = 1.0 / p_sum;
    let q_inv = 1.0 / q_sum;
    let mut total = 0.0f64;
    for (&pl, &ql) in p_logits.iter().zip(q_logits) {
        let p = (((pl - p_max) as f64) * inv_t).exp() * p_inv;
        let q = (((ql - q_max) as f64) * inv_t).exp() * q_inv;
        let diff = p - q;
        if diff > 0.0 {
            total += diff;
        }
    }
    if total <= 0.0 {
        return sample_softmax_token(p_logits, temperature, u).0;
    }
    let target = u.clamp(0.0, 1.0 - f64::EPSILON) * total;
    let mut cum = 0.0f64;
    let mut last_pos = 0usize;
    for (i, (&pl, &ql)) in p_logits.iter().zip(q_logits).enumerate() {
        let p = (((pl - p_max) as f64) * inv_t).exp() * p_inv;
        let q = (((ql - q_max) as f64) * inv_t).exp() * q_inv;
        let diff = p - q;
        if diff > 0.0 {
            last_pos = i;
            cum += diff;
            if cum > target {
                return i as u32;
            }
        }
    }
    last_pos as u32
}

/// Deterministic Gumbel(0, 1) draw `-ln(-ln(u))` from `(seed, token_id)` using exact 23-bit
/// open-interval uniform `u in [2^-24, 1 - 2^-24]` in `f32` (always finite, identical on CPU and GPU).
#[inline]
pub fn gumbel_noise_f32(seed: u64, token_id: u32) -> f32 {
    let mut z = (seed ^ (token_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let u = (((z >> 41) as f32) + 0.5f32) * (1.0f32 / 8_388_608.0f32);
    -(-u.ln()).ln()
}

/// Draws a token from the full softmax `softmax(logits / temperature)` using the exact Gumbel-Max
/// trick (`argmax_v (logits[v] / temperature + Gumbel(0, 1)_v)`), matching the 1-round distributed
/// GPU kernel bit for bit. Returns `(chosen_id, prob_of_chosen, max_logit, sum_exp)`.
pub fn sample_softmax_gumbel(logits: &[f32], temperature: f32, seed: u64) -> (u32, f64, f32, f64) {
    if logits.is_empty() {
        return (0, 0.0, f32::NEG_INFINITY, 0.0);
    }
    let (max_logit, sum_exp) = softmax_stats(logits, temperature);
    if !max_logit.is_finite() || sum_exp <= 0.0 {
        return (0, 1.0, max_logit, 1.0);
    }
    let inv_t_f32 = 1.0f32 / temperature;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_id = 0u32;
    let mut has_any = false;
    for (i, &v) in logits.iter().enumerate() {
        if v.is_nan() {
            continue;
        }
        let s = v * inv_t_f32 + gumbel_noise_f32(seed, i as u32);
        if !has_any || s > best_score {
            best_score = s;
            best_id = i as u32;
            has_any = true;
        }
    }
    let prob = (((logits[best_id as usize] - max_logit) as f64) / (temperature as f64)).exp() / sum_exp;
    (best_id, prob, max_logit, sum_exp)
}

/// Draws a token from the exact speculative residual distribution `norm(max(0, p(v) - q(v)))`
/// using the Gumbel-Max trick (`argmax_{p(v)>q(v)} (ln(p(v) - q(v)) + Gumbel(0, 1)_v)`), matching
/// the 1-round distributed GPU residual kernel. Falls back to `fallback_tok` when residual mass is 0.
#[allow(clippy::too_many_arguments)]
pub fn sample_residual_gumbel(
    p_logits: &[f32],
    p_max: f32,
    p_sum: f64,
    q_logits: &[f32],
    q_max: f32,
    q_sum: f64,
    temperature: f32,
    seed: u64,
    fallback_tok: u32,
) -> u32 {
    debug_assert_eq!(p_logits.len(), q_logits.len());
    if p_logits.is_empty() || p_sum <= 0.0 || q_sum <= 0.0 {
        return fallback_tok;
    }
    let inv_t = 1.0 / (temperature as f64);
    let p_inv = 1.0 / p_sum;
    let q_inv = 1.0 / q_sum;
    let mut best_score = -1e38f32;
    let mut best_id = fallback_tok;
    let mut has_any = false;
    for (i, (&pl, &ql)) in p_logits.iter().zip(q_logits).enumerate() {
        let p = (((pl - p_max) as f64) * inv_t).exp() * p_inv;
        let q = (((ql - q_max) as f64) * inv_t).exp() * q_inv;
        let diff = p - q;
        if diff > 0.0 {
            let s = (diff as f32).ln() + gumbel_noise_f32(seed, i as u32);
            if !has_any || s > best_score {
                best_score = s;
                best_id = i as u32;
                has_any = true;
            }
        }
    }
    if has_any {
        best_id
    } else {
        fallback_tok
    }
}

/// Draws tokens. The same seed and the same scores give the same tokens.
pub struct Sampler {
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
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
            min_p: 0.0,
            presence_penalty,
            seen_bits: Vec::new(),
            reset_seen_on: None,
            state: sampling.seed,
        }
    }

    /// Sets the `min_p` relative probability threshold (`0.0` disables; values in `(0.0, 1.0]`
    /// drop any token whose probability is below `min_p * max_prob` while always preserving
    /// the highest-scoring token).
    pub fn with_min_p(mut self, min_p: f32) -> Self {
        self.min_p = if min_p.is_finite() { min_p.clamp(0.0, 1.0) } else { 0.0 };
        self
    }

    /// Configured `min_p` threshold (`0.0` when disabled).
    pub fn min_p(&self) -> f32 {
        self.min_p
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
        splitmix64_next(&mut self.state)
    }

    /// Advances the internal RNG state and returns a deterministic 64-bit seed for one
    /// device-side speculative draft/verify cycle.
    pub fn next_seed(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Effective temperature (`0.0` when greedy).
    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    /// Logit reach window `REACH * temperature` when `pick_from_top` matches `pick` bit-for-bit
    /// on any unordered superset of tokens with `logit >= max_logit - delta` (positive temperature
    /// and zero presence penalty), or `None` when full logits or greedy argmax should be used.
    pub fn near_reach_delta(&self) -> Option<f32> {
        (self.temperature > 0.0 && self.presence_penalty == 0.0).then_some(REACH * self.temperature)
    }

    /// True when sampling draws from the unfiltered softmax (`temperature > 0`, `top_p == 1`,
    /// `top_k == 0`, `min_p == 0`, and `presence_penalty == 0`), eligible for distributed GPU
    /// rejection sampling.
    pub fn is_unfiltered_sampled(&self) -> bool {
        self.temperature > 0.0
            && self.top_p == 1.0
            && self.top_k == 0
            && self.min_p == 0.0
            && self.presence_penalty == 0.0
    }

    fn pick_near(&mut self, mut near: Vec<(u32, f64)>) -> u32 {
        // Most likely first; equal weights by token id, so the order does not depend on
        // anything but the scores.
        near.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        if self.top_k > 0 {
            near.truncate(self.top_k);
        }
        if self.min_p > 0.0 && near.len() > 1 {
            let threshold = self.min_p as f64 * near[0].1;
            let keep = near.iter().take_while(|(_, w)| *w >= threshold).count().max(1);
            near.truncate(keep);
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
    fn near_reach_delta_unordered_candidates_match_full_pick_bit_for_bit() {
        let logits: Vec<f32> = (0..256)
            .map(|i| {
                let x = ((i as u32).wrapping_mul(2_654_435_761) >> 16) as f32 / 65536.0;
                (x * 30.0) - 25.0
            })
            .collect();
        let best = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sampling = Sampling { temperature: 0.7, top_p: 0.95, top_k: 0, presence_penalty: 0.0, seed: 99 };
        let mut full = Sampler::new(sampling);
        let mut near = Sampler::new(sampling);
        let delta = near.near_reach_delta().expect("positive temp without presence penalty");
        // Reverse order to prove unordered GPU candidate extraction matches full `pick` bit-for-bit.
        let mut pairs: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v >= best - delta - 1e-3).then_some((i as u32, v)))
            .collect();
        pairs.reverse();
        for step in 0..128 {
            assert_eq!(near.pick_from_top(&pairs), full.pick(&logits), "mismatch at step {step}");
        }
        assert_eq!(
            Sampler::new(Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 1 })
                .near_reach_delta(),
            None
        );
        assert_eq!(
            Sampler::new(Sampling { temperature: 0.7, top_p: 0.95, top_k: 0, presence_penalty: 0.5, seed: 1 })
                .near_reach_delta(),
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

    #[test]
    fn speculative_rejection_sampling_preserves_exact_target_distribution() {
        // Target p = [0.25, 0.125, 0.125, 0.5]; deliberately skewed draft q = [0.4, 0.3, 0.1, 0.2].
        let p_logits = scores();
        let q_probs = [0.4f32, 0.3, 0.1, 0.2];
        let q_logits: Vec<f32> = q_probs.iter().map(|p| p.ln() - 3.0).collect();
        let temp = 1.0f32;
        let (p_max, p_sum) = softmax_stats(&p_logits, temp);
        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let n = 60_000usize;
        let mut counts = [0usize; 4];
        let mut accepted = 0usize;
        for _ in 0..n {
            let u_draft = splitmix64_next(&mut rng);
            let (d, q_prob, q_max, q_sum) = sample_softmax_token(&q_logits, temp, u_draft);
            let p_prob = (((p_logits[d as usize] - p_max) as f64) / (temp as f64)).exp() / p_sum;
            let u_acc = splitmix64_next(&mut rng);
            let chosen = if u_acc * q_prob <= p_prob {
                accepted += 1;
                d
            } else {
                let u_res = splitmix64_next(&mut rng);
                sample_residual_token(&p_logits, p_max, p_sum, &q_logits, q_max, q_sum, temp, u_res)
            };
            counts[chosen as usize] += 1;
        }
        // Expected marginal counts match target p = [0.25, 0.125, 0.125, 0.5] within 3.5 sigma.
        for (got, want) in counts.iter().zip([15_000.0f64, 7_500.0, 7_500.0, 30_000.0]) {
            assert!((*got as f64 - want).abs() < 400.0, "counts={counts:?} want={want}");
        }
        // Theoretical acceptance sum_i min(p_i, q_i) = 0.25 + 0.125 + 0.10 + 0.20 = 0.675.
        let acc_rate = accepted as f64 / n as f64;
        assert!((acc_rate - 0.675).abs() < 0.015, "acc_rate={acc_rate}");
    }

    #[test]
    fn gumbel_speculative_rejection_sampling_preserves_exact_target_distribution() {
        let p_logits = scores();
        let q_probs = [0.4f32, 0.3, 0.1, 0.2];
        let q_logits: Vec<f32> = q_probs.iter().map(|p| p.ln() - 3.0).collect();
        let temp = 1.0f32;
        let (p_max, p_sum) = softmax_stats(&p_logits, temp);
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        let n = 60_000usize;
        let mut counts = [0usize; 4];
        let mut accepted = 0usize;
        for step in 0..n as u64 {
            let draft_seed = 0xA11C_E001u64.wrapping_add(step.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            let (d, q_prob, q_max, q_sum) = sample_softmax_gumbel(&q_logits, temp, draft_seed);
            let p_prob = (((p_logits[d as usize] - p_max) as f64) / (temp as f64)).exp() / p_sum;
            let u_acc = splitmix64_next(&mut rng);
            let chosen = if u_acc * q_prob <= p_prob {
                accepted += 1;
                d
            } else {
                let res_seed = 0xBEEF_0002u64.wrapping_add(step.wrapping_mul(0xA076_1D64_78BD_642F));
                let fb = sample_softmax_gumbel(&p_logits, temp, res_seed ^ 0x5555).0;
                sample_residual_gumbel(&p_logits, p_max, p_sum, &q_logits, q_max, q_sum, temp, res_seed, fb)
            };
            counts[chosen as usize] += 1;
        }
        for (got, want) in counts.iter().zip([15_000.0f64, 7_500.0, 7_500.0, 30_000.0]) {
            assert!((*got as f64 - want).abs() < 400.0, "counts={counts:?} want={want}");
        }
        let acc_rate = accepted as f64 / n as f64;
        assert!((acc_rate - 0.675).abs() < 0.015, "acc_rate={acc_rate}");
    }

    #[test]
    fn min_p_filters_below_threshold_preserves_argmax_and_disables_unfiltered_fast_path() {
        // Probabilities at temperature=1.0: [0.25, 0.125, 0.125, 0.50] (max_prob = 0.50 -> token 3).
        let logits = scores();
        // min_p = 0.30 -> threshold = 0.15 -> keeps only tokens 3 (0.50) and 0 (0.25).
        let mut s = Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 7 })
            .with_min_p(0.30);
        assert!(!s.is_unfiltered_sampled(), "min_p > 0 must disable unfiltered GPU fast path");
        let mut seen = [0usize; 4];
        for _ in 0..400 {
            seen[s.pick(&logits) as usize] += 1;
        }
        assert!(seen[3] > 0 && seen[0] > 0, "expected both kept tokens to be drawn: {seen:?}");
        assert_eq!((seen[1], seen[2]), (0, 0), "tokens below min_p * max_prob must never be drawn: {seen:?}");

        // min_p = 1.0 always preserves the argmax token (token 3).
        let mut strict =
            Sampler::new(Sampling { temperature: 1.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, seed: 11 })
                .with_min_p(1.0);
        for _ in 0..50 {
            assert_eq!(strict.pick(&logits), 3);
        }

        // Interaction with top_k and top_p: top_k=2 keeps {3, 0}, min_p=0.6 keeps only {3} (0.25 < 0.30).
        let mut combo =
            Sampler::new(Sampling { temperature: 1.0, top_p: 0.99, top_k: 2, presence_penalty: 0.0, seed: 19 })
                .with_min_p(0.60);
        for _ in 0..50 {
            assert_eq!(combo.pick(&logits), 3);
        }
    }
}

//! Choosing experts: a mixture-of-experts layer scores every expert for a token and runs
//! only the few with the highest scores.

use crate::cpu::sigmoid;

/// Chooses `k` experts for one token.
///
/// Each expert's score is the sigmoid of its entry in `logits`. The `k` experts with the
/// highest score plus `bias` are chosen; on a tie the lower index wins. The bias takes part
/// in the choice only. The weights are the chosen experts' scores divided by their sum and
/// multiplied by `route_scale`.
///
/// Returns (expert, weight) pairs in ascending expert order.
pub fn choose(logits: &[f32], bias: &[f32], k: usize, route_scale: f32) -> Vec<(usize, f32)> {
    assert!(
        logits.len() == bias.len() && k >= 1 && k <= logits.len(),
        "router::choose: {} logits, {} biases, choosing {k}",
        logits.len(),
        bias.len()
    );
    let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l)).collect();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    // Highest biased score first. The sort is stable, so equal scores keep index order.
    order.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
    order.truncate(k);
    order.sort_unstable();
    let total: f32 = order.iter().map(|&e| scores[e]).sum();
    order.into_iter().map(|e| (e, scores[e] / (total + 1e-20) * route_scale)).collect()
}

/// Chooses `k` experts for one token with Qwen4's rule: a softmax over every expert, the
/// `k` highest probabilities, renormalized to sum to one. There is no bias and no scale.
///
/// Returns (expert, weight) pairs in ascending expert order.
pub fn softmax_topk(logits: &[f32], k: usize) -> Vec<(usize, f32)> {
    assert!(
        k >= 1 && k <= logits.len() && !logits.is_empty(),
        "router::softmax_topk: {} logits, choosing {k}",
        logits.len()
    );
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut probabilities: Vec<f32> = logits.iter().map(|&l| (l - max).exp()).collect();
    let total: f32 = probabilities.iter().sum();
    for p in &mut probabilities {
        *p /= total;
    }
    let mut order: Vec<usize> = (0..probabilities.len()).collect();
    // Highest first. The sort is stable, so equal probabilities keep index order.
    order.sort_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]));
    order.truncate(k);
    order.sort_unstable();
    let chosen: f32 = order.iter().map(|&e| probabilities[e]).sum();
    order.into_iter().map(|e| (e, probabilities[e] / chosen)).collect()
}

/// Chooses `k` experts using DeepSeek-V4.1's `sqrtsoftplus` + `noaux_tc` bias rule.
///
/// Each expert's raw score is `sqrt(softplus(logit))` (matching PyTorch's `F.softplus` with
/// threshold 20). The `k` experts with the highest `score + bias` are chosen (lower index wins
/// ties); the bias affects selection only. Weights come from the unbiased scores, optionally
/// renormalized by `sum + 1e-20` when `norm_topk_prob && k > 1`, then scaled by `route_scale`.
///
/// Returns `(expert, weight)` pairs in ascending expert order.
pub fn choose_sqrtsoftplus(
    logits: &[f32],
    bias: &[f32],
    k: usize,
    norm_topk_prob: bool,
    route_scale: f32,
) -> Vec<(usize, f32)> {
    assert!(
        logits.len() == bias.len() && k >= 1 && k <= logits.len(),
        "router::choose_sqrtsoftplus: {} logits, {} biases, choosing {k}",
        logits.len(),
        bias.len()
    );
    let scores: Vec<f32> = logits
        .iter()
        .map(|&l| {
            let sp = if l > 20.0 { l } else { (1.0 + l.exp()).ln() };
            sp.sqrt()
        })
        .collect();
    let mut order: Vec<usize> = (0..scores.len()).collect();
    order.sort_by(|&a, &b| (scores[b] + bias[b]).total_cmp(&(scores[a] + bias[a])));
    order.truncate(k);
    order.sort_unstable();
    let denom = if norm_topk_prob && k > 1 { order.iter().map(|&e| scores[e]).sum::<f32>() + 1e-20 } else { 1.0 };
    order.into_iter().map(|e| (e, scores[e] / denom * route_scale)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    #[test]
    fn picks_the_top_scores_and_scales_weights_to_the_route_scale() {
        // Scores are sigmoids of 0, 2, -1, 1. Top two: experts 1 and 3.
        let chosen = choose(&[0.0, 2.0, -1.0, 1.0], &[0.0; 4], 2, 8.0);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [1, 3]);
        let total = sig(2.0) + sig(1.0);
        assert!((chosen[0].1 - sig(2.0) / total * 8.0).abs() < 1e-6, "{chosen:?}");
        assert!((chosen[1].1 - sig(1.0) / total * 8.0).abs() < 1e-6, "{chosen:?}");
        assert!((chosen[0].1 + chosen[1].1 - 8.0).abs() < 1e-5);
    }

    #[test]
    fn the_bias_changes_who_is_chosen_but_not_the_weights() {
        // Without the bias experts 1 and 3 win. A bias of 1 lifts expert 2 above both.
        let chosen = choose(&[0.0, 2.0, -1.0, 1.0], &[0.0, 0.0, 1.0, 0.0], 2, 1.0);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [1, 2]);
        let total = sig(2.0) + sig(-1.0);
        assert!((chosen[0].1 - sig(2.0) / total).abs() < 1e-6, "{chosen:?}");
        assert!((chosen[1].1 - sig(-1.0) / total).abs() < 1e-6, "{chosen:?}");
    }

    #[test]
    fn equal_scores_go_to_the_lower_index_and_results_are_in_expert_order() {
        let chosen = choose(&[1.0, 1.0, 1.0, 1.0], &[0.0; 4], 2, 2.0);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 1]);
        // Expert order, not score order.
        let chosen = choose(&[0.0, 3.0, 5.0, 1.0], &[0.0; 4], 3, 1.0);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [1, 2, 3]);
    }

    #[test]
    fn all_experts_can_be_chosen() {
        let chosen = choose(&[0.5, -0.5], &[0.0; 2], 2, 1.0);
        assert_eq!(chosen.len(), 2);
        assert!((chosen[0].1 + chosen[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "router::choose")]
    fn more_experts_than_exist_is_a_bug() {
        choose(&[0.0, 1.0], &[0.0; 2], 3, 1.0);
    }

    #[test]
    fn softmax_topk_renormalizes_the_chosen_weights() {
        // Softmax of [0, 2, -1, 1]: the top two are experts 1 and 3.
        let chosen = softmax_topk(&[0.0, 2.0, -1.0, 1.0], 2);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [1, 3]);
        let e2 = 2.0f32.exp();
        let e1 = 1.0f32.exp();
        let total = 1.0 + e2 + (-1.0f32).exp() + e1;
        let want = [e2 / total, e1 / total];
        let sum = want[0] + want[1];
        assert!((chosen[0].1 - want[0] / sum).abs() < 1e-6, "{chosen:?}");
        assert!((chosen[1].1 - want[1] / sum).abs() < 1e-6, "{chosen:?}");
        assert!((chosen[0].1 + chosen[1].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_topk_of_all_experts_keeps_every_expert() {
        let chosen = softmax_topk(&[0.5, -0.5, 1.5], 3);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 1, 2]);
        assert!((chosen.iter().map(|c| c.1).sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_topk_ties_go_to_the_lower_index() {
        let chosen = softmax_topk(&[0.0, 0.0, 0.0, 0.0], 2);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 1]);
        assert!((chosen[0].1 - 0.5).abs() < 1e-6 && (chosen[1].1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn softmax_topk_survives_large_logits() {
        // The shift by the maximum keeps the exponentials finite. The two smallest entries
        // underflow to zero together, so the tie goes to the lower index.
        let chosen = softmax_topk(&[1000.0, -1000.0, 0.0], 2);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 1]);
        assert!(chosen.iter().all(|c| c.1.is_finite()));
        assert!((chosen[0].1 - 1.0).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "router::softmax_topk")]
    fn softmax_topk_refuses_more_experts_than_exist() {
        softmax_topk(&[0.0, 1.0], 3);
    }

    #[test]
    fn sqrtsoftplus_router_biases_selection_only_and_scales_by_route_scale() {
        let logits = [-2.0f32, 0.0, 2.0, 25.0];
        let sp = |x: f32| if x > 20.0 { x } else { (1.0 + x.exp()).ln() }.sqrt();
        // Bias lifts expert 0 above expert 2, while expert 3 still wins.
        let bias = [10.0, 0.0, 0.0, 0.0];
        let chosen = choose_sqrtsoftplus(&logits, &bias, 2, true, 1.5);
        assert_eq!(chosen.iter().map(|c| c.0).collect::<Vec<_>>(), [0, 3]);
        let s0 = sp(-2.0);
        let s3 = sp(25.0);
        let denom = s0 + s3 + 1e-20;
        assert!((chosen[0].1 - s0 / denom * 1.5).abs() < 1e-6);
        assert!((chosen[1].1 - s3 / denom * 1.5).abs() < 1e-6);
    }
}

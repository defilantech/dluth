//! The mixture-of-experts step of a Qwen4 layer: the router picks `top_k` experts, each
//! multiplies the token by its gate/up pair and its down matrix in BF16, and a shared expert
//! is added with a sigmoid gate.
//!
//! The weights stay in their stored BF16 bytes; every product is `cpu::matvec_bf16`.

use crate::cpu;

/// Shape numbers of one MoE layer.
#[derive(Clone, Copy)]
pub struct Dims {
    pub hidden: usize,
    pub experts: usize,
    pub intermediate: usize,
    pub shared_intermediate: usize,
}

/// The layer's weights, as the stored BF16 bytes.
pub struct Weights<'a> {
    /// `[experts, hidden]`.
    pub gate: &'a [u8],
    /// `[experts, 2 * intermediate, hidden]`.
    pub gate_up: &'a [u8],
    /// `[experts, hidden, intermediate]`.
    pub down: &'a [u8],
    /// `[shared_intermediate, hidden]`.
    pub shared_gate: &'a [u8],
    pub shared_up: &'a [u8],
    /// `[hidden, shared_intermediate]`.
    pub shared_down: &'a [u8],
    /// `[hidden]`.
    pub shared_expert_gate: &'a [u8],
}

impl Weights<'_> {
    /// The byte range of one routed expert's gate and up rows.
    fn gate_up_of(&self, expert: usize, d: Dims) -> &[u8] {
        let per = 2 * d.intermediate * d.hidden * 2;
        &self.gate_up[expert * per..(expert + 1) * per]
    }

    /// The byte range of one routed expert's down rows.
    fn down_of(&self, expert: usize, d: Dims) -> &[u8] {
        let per = d.hidden * d.intermediate * 2;
        &self.down[expert * per..(expert + 1) * per]
    }
}

/// The experts a token uses: a softmax over every expert, the `top_k` highest, renormalized
/// to sum to one. Pairs come back in ascending expert order.
pub fn route(x: &[f32], w: &Weights, d: Dims, top_k: usize) -> Vec<(usize, f32)> {
    let mut logits = vec![0.0f32; d.experts];
    cpu::matvec_bf16(w.gate, d.experts, d.hidden, x, &mut logits);
    crate::router::softmax_topk(&logits, top_k)
}

/// The whole expert step for one token: the routed experts' weighted outputs plus the shared
/// expert's, which is scaled by `sigmoid(shared_expert_gate . x)`.
pub fn step(x: &[f32], w: &Weights, d: Dims, top_k: usize) -> Vec<f32> {
    step_with_routing(x, w, d, &route(x, w, d, top_k))
}

/// The same step with the router's choice given, so a caller that routes somewhere else can
/// compare against this assembly.
pub fn step_with_routing(x: &[f32], w: &Weights, d: Dims, chosen: &[(usize, f32)]) -> Vec<f32> {
    assert!(
        chosen.iter().all(|&(expert, _)| expert < d.experts),
        "moe::step_with_routing: an expert outside the layer"
    );
    let mut out = vec![0.0f32; d.hidden];
    let mut gate_up = vec![0.0f32; 2 * d.intermediate];
    let mut gated = vec![0.0f32; d.intermediate];
    let mut down = vec![0.0f32; d.hidden];
    for &(expert, weight) in chosen {
        cpu::matvec_bf16(w.gate_up_of(expert, d), 2 * d.intermediate, d.hidden, x, &mut gate_up);
        cpu::silu_mul(&gate_up[..d.intermediate], &gate_up[d.intermediate..], &mut gated);
        cpu::matvec_bf16(w.down_of(expert, d), d.hidden, d.intermediate, &gated, &mut down);
        for j in 0..d.hidden {
            out[j] += weight * down[j];
        }
    }

    let mut shared_gate = vec![0.0f32; d.shared_intermediate];
    let mut shared_up = vec![0.0f32; d.shared_intermediate];
    let mut shared_gated = vec![0.0f32; d.shared_intermediate];
    let mut shared_down = vec![0.0f32; d.hidden];
    cpu::matvec_bf16(w.shared_gate, d.shared_intermediate, d.hidden, x, &mut shared_gate);
    cpu::matvec_bf16(w.shared_up, d.shared_intermediate, d.hidden, x, &mut shared_up);
    cpu::silu_mul(&shared_gate, &shared_up, &mut shared_gated);
    cpu::matvec_bf16(w.shared_down, d.hidden, d.shared_intermediate, &shared_gated, &mut shared_down);
    let mut scale = [0.0f32; 1];
    cpu::matvec_bf16(w.shared_expert_gate, 1, d.hidden, x, &mut scale);
    let scale = cpu::sigmoid(scale[0]);
    for j in 0..d.hidden {
        out[j] += scale * shared_down[j];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use dluth_core::f32_to_bf16;

    /// Two experts of one value per intermediate row, with every weight an exact small
    /// integer, so the expected values below are the only rounding in play.
    fn fixture() -> (Dims, Vec<u8>) {
        let d = Dims { hidden: 2, experts: 2, intermediate: 1, shared_intermediate: 1 };
        let bf16 = |v: f32| f32_to_bf16(v).to_le_bytes();
        let mut bytes = Vec::new();
        // gate: [2 experts, hidden 2]; expert 0 wins the router.
        for v in [1.0, 0.0, 0.0, 0.0] {
            bytes.extend_from_slice(&bf16(v));
        }
        // gate_up: [2 experts, 2 rows, hidden 2]; expert 0 has gate [1,0] and up [0,1],
        // expert 1 has [1,1] and [1,1].
        for v in [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0] {
            bytes.extend_from_slice(&bf16(v));
        }
        // down: [2 experts, hidden 2, 1]; expert 0 has rows [2] and [3], expert 1 [1] and [1].
        for v in [2.0, 3.0, 1.0, 1.0] {
            bytes.extend_from_slice(&bf16(v));
        }
        // shared gate [1,0], up [0,1], down [2,3], expert gate [1,0].
        for v in [1.0, 0.0, 0.0, 1.0, 2.0, 3.0, 1.0, 0.0] {
            bytes.extend_from_slice(&bf16(v));
        }
        (d, bytes)
    }

    #[test]
    fn route_and_step_on_a_hand_computed_fixture() {
        let (d, bytes) = fixture();
        let at = |start: usize, len: usize| &bytes[start * 2..(start + len) * 2];
        // Layout of the bytes above, in values: gate 0..4, gate_up 4..12, down 12..16,
        // shared 16..24.
        let w = Weights {
            gate: at(0, 4),
            gate_up: at(4, 8),
            down: at(12, 4),
            shared_gate: at(16, 2),
            shared_up: at(18, 2),
            shared_down: at(20, 2),
            shared_expert_gate: at(22, 2),
        };
        let x = [1.0f32, 2.0];
        assert_eq!(route(&x, &w, d, 1), vec![(0, 1.0)]);
        let got = step(&x, &w, d, 1);
        // gate = 1, up = 2, silu(1) * 2 = 2 / (1 + e^-1); the routed and shared rows are both
        // 2 and 3 times that, and the shared expert's sigmoid is e / (1 + e) = 1 / (1 + e^-1).
        let s = 1.0f32 / (1.0 + (-1.0f32).exp());
        let g = 2.0 * s;
        let want = [2.0 * g + s * 2.0 * g, 3.0 * g + s * 3.0 * g];
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 1e-6 * (1.0 + b.abs()), "index {i}: {a} expected {b}");
        }

        // Both experts: the routed sum uses each expert's own rows and the router's two
        // renormalized weights.
        let pairs = route(&x, &w, d, 2);
        assert_eq!(pairs.iter().map(|p| p.0).collect::<Vec<_>>(), vec![0, 1]);
        assert!((pairs[0].1 - s).abs() < 1e-6 && (pairs[1].1 - (1.0 - s)).abs() < 1e-6, "{pairs:?}");
        let got = step(&x, &w, d, 2);
        // Expert 1's gate and up are both 3, so its gated row is 3 * silu(3); its down rows are
        // both 1. The shared expert is unchanged.
        let g1 = 3.0 / (1.0 + (-3.0f32).exp()) * 3.0;
        let (w0, w1) = (s, 1.0 - s);
        let want = [w0 * 2.0 * g + w1 * g1 + s * 2.0 * g, w0 * 3.0 * g + w1 * g1 + s * 3.0 * g];
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((a - b).abs() <= 1e-6 * (1.0 + b.abs()), "two experts, index {i}: {a} expected {b}");
        }
    }

    #[test]
    #[should_panic(expected = "an expert outside the layer")]
    fn step_refuses_an_expert_outside_the_layer() {
        let (d, bytes) = fixture();
        let at = |start: usize, len: usize| &bytes[start * 2..(start + len) * 2];
        let w = Weights {
            gate: at(0, 4),
            gate_up: at(4, 8),
            down: at(12, 4),
            shared_gate: at(16, 2),
            shared_up: at(18, 2),
            shared_down: at(20, 2),
            shared_expert_gate: at(22, 2),
        };
        let _ = step_with_routing(&[1.0, 2.0], &w, d, &[(2, 1.0)]);
    }
}

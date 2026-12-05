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

//! The mixture-of-experts step of a Qwen4 layer: the router picks `top_k` experts, each
//! multiplies the token by its gate/up pair and its down matrix in BF16, and a shared expert
//! is added with a sigmoid gate.
//!
//! The weights stay in their stored BF16 bytes; every product is `cpu::matvec_bf16`.

use crate::blockfloat;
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

/// One routed expert stored in ModelOpt NVFP4: unfused `gate_proj`, `up_proj`, and
/// `down_proj`, each with packed 4-bit E2M1 codes (`U8`), block-16 `F8_E4M3` scales,
/// and a per-tensor `f32` `weight_scale_2` multiplier.
#[derive(Clone, Copy)]
pub struct Nvfp4Expert<'a> {
    /// `[intermediate, hidden / 2]` U8.
    pub gate_codes: &'a [u8],
    /// `[intermediate, hidden / 16]` F8_E4M3.
    pub gate_scales: &'a [u8],
    pub gate_scale2: f32,
    /// `[intermediate, hidden / 2]` U8.
    pub up_codes: &'a [u8],
    /// `[intermediate, hidden / 16]` F8_E4M3.
    pub up_scales: &'a [u8],
    pub up_scale2: f32,
    /// `[hidden, intermediate / 2]` U8.
    pub down_codes: &'a [u8],
    /// `[hidden, intermediate / 16]` F8_E4M3.
    pub down_scales: &'a [u8],
    pub down_scale2: f32,
}

/// A Qwen4 MoE layer with ModelOpt NVFP4 routed experts and BF16 router + shared expert.
pub struct Nvfp4Weights<'a> {
    /// `[experts, hidden]` BF16.
    pub gate: &'a [u8],
    pub experts: &'a [Nvfp4Expert<'a>],
    /// `[shared_intermediate, hidden]` BF16.
    pub shared_gate: &'a [u8],
    pub shared_up: &'a [u8],
    /// `[hidden, shared_intermediate]` BF16.
    pub shared_down: &'a [u8],
    /// `[hidden]` BF16.
    pub shared_expert_gate: &'a [u8],
}

/// The whole expert step for one token with NVFP4 routed experts and BF16 shared expert.
pub fn step_nvfp4(x: &[f32], w: &Nvfp4Weights, d: Dims, top_k: usize) -> Vec<f32> {
    let mut logits = vec![0.0f32; d.experts];
    cpu::matvec_bf16(w.gate, d.experts, d.hidden, x, &mut logits);
    let chosen = crate::router::softmax_topk(&logits, top_k);
    step_nvfp4_with_routing(x, w, d, &chosen)
}

/// The NVFP4 expert step with the router's choice given.
pub fn step_nvfp4_with_routing(x: &[f32], w: &Nvfp4Weights, d: Dims, chosen: &[(usize, f32)]) -> Vec<f32> {
    assert!(
        w.experts.len() == d.experts && chosen.iter().all(|&(expert, _)| expert < d.experts),
        "moe::step_nvfp4_with_routing: an expert outside the layer"
    );
    let mut out = vec![0.0f32; d.hidden];
    let mut gate = vec![0.0f32; d.intermediate];
    let mut up = vec![0.0f32; d.intermediate];
    let mut gated = vec![0.0f32; d.intermediate];
    let mut down = vec![0.0f32; d.hidden];
    for &(expert, weight) in chosen {
        let e = &w.experts[expert];
        blockfloat::matvec_nvfp4(e.gate_codes, e.gate_scales, e.gate_scale2, d.intermediate, d.hidden, x, &mut gate);
        blockfloat::matvec_nvfp4(e.up_codes, e.up_scales, e.up_scale2, d.intermediate, d.hidden, x, &mut up);
        cpu::silu_mul(&gate, &up, &mut gated);
        blockfloat::matvec_nvfp4(
            e.down_codes,
            e.down_scales,
            e.down_scale2,
            d.hidden,
            d.intermediate,
            &gated,
            &mut down,
        );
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

/// Clamped SwiGLU matching DeepSeek-V4.1's `Expert::forward`:
/// `up` is clamped to `[-limit, limit]`, `gate` is clamped to `<= limit`, then `silu(gate) * up`.
/// When `limit == 0.0`, no clamping is applied.
pub fn silu_mul_clamped(gate: &[f32], up: &[f32], limit: f32, out: &mut [f32]) {
    assert!(
        gate.len() == up.len() && gate.len() == out.len() && limit >= 0.0,
        "moe::silu_mul_clamped: gate {}, up {}, out {}, limit {limit}",
        gate.len(),
        up.len(),
        out.len()
    );
    if limit == 0.0 {
        cpu::silu_mul(gate, up, out);
        return;
    }
    for ((&g, &u), o) in gate.iter().zip(up).zip(out.iter_mut()) {
        let g = g.min(limit);
        let u = u.clamp(-limit, limit);
        *o = g * cpu::sigmoid(g) * u;
    }
}

/// One DeepSeek-V4.1 routed expert stored in MXFP4 (`I8` packed E2M1 + `F8_E8M0` block-32).
#[derive(Clone, Copy)]
pub struct DeepseekMxfp4Expert<'a> {
    /// `[intermediate, hidden / 2]` packed E2M1.
    pub w1_codes: &'a [u8],
    /// `[intermediate, hidden / 32]` UE8M0.
    pub w1_scales: &'a [u8],
    /// `[hidden, intermediate / 2]` packed E2M1.
    pub w2_codes: &'a [u8],
    /// `[hidden, intermediate / 32]` UE8M0.
    pub w2_scales: &'a [u8],
    /// `[intermediate, hidden / 2]` packed E2M1.
    pub w3_codes: &'a [u8],
    /// `[intermediate, hidden / 32]` UE8M0.
    pub w3_scales: &'a [u8],
}

/// One DeepSeek-V4.1 2D `[32, 32]` block-scaled FP8 linear matrix.
#[derive(Clone, Copy)]
pub struct Fp8Block2dWeight<'a> {
    pub values: &'a [u8],
    pub scales: &'a [u8],
}

/// DeepSeek-V4.1 MoE layer with MXFP4 routed experts and 2D `[32, 32]` FP8 shared expert.
///
/// `expert_offset` lets a rank hold only a slice `[expert_offset .. expert_offset + experts.len())`
/// of the routed experts (for `EP=3` sharding); pass `0` with all experts for single-rank execution.
pub struct DeepseekMxfp4Weights<'a> {
    pub expert_offset: usize,
    pub experts: &'a [DeepseekMxfp4Expert<'a>],
    pub shared_w1: Fp8Block2dWeight<'a>,
    pub shared_w2: Fp8Block2dWeight<'a>,
    pub shared_w3: Fp8Block2dWeight<'a>,
}

/// Executes a DeepSeek-V4.1 quantized MoE layer for one token given pre-selected `(expert, weight)`
/// pairs. Computes the local rank's routed experts plus the shared expert (which can also be
/// TP-sharded by passing the local `shared_intermediate` width).
pub fn deepseek_step_mxfp4_with_routing(
    x: &[f32],
    w: &DeepseekMxfp4Weights,
    hidden: usize,
    intermediate: usize,
    shared_intermediate: usize,
    swiglu_limit: f32,
    chosen: &[(usize, f32)],
) -> Vec<f32> {
    assert_eq!(x.len(), hidden, "deepseek_step_mxfp4: x len {} != hidden {hidden}", x.len());
    let mut out = vec![0.0f32; hidden];
    let mut gate = vec![0.0f32; intermediate];
    let mut up = vec![0.0f32; intermediate];
    let mut gated = vec![0.0f32; intermediate];
    let mut down = vec![0.0f32; hidden];

    let end = w.expert_offset + w.experts.len();
    for &(expert, weight) in chosen {
        if expert < w.expert_offset || expert >= end {
            continue;
        }
        let e = &w.experts[expert - w.expert_offset];
        blockfloat::matvec_mxfp4_quant_act(e.w1_codes, e.w1_scales, intermediate, hidden, x, &mut gate);
        blockfloat::matvec_mxfp4_quant_act(e.w3_codes, e.w3_scales, intermediate, hidden, x, &mut up);
        silu_mul_clamped(&gate, &up, swiglu_limit, &mut gated);
        for v in &mut gated {
            *v *= weight;
        }
        blockfloat::matvec_mxfp4_quant_act(e.w2_codes, e.w2_scales, hidden, intermediate, &gated, &mut down);
        for (o, &d) in out.iter_mut().zip(&down) {
            *o += d;
        }
    }

    let mut s_gate = vec![0.0f32; shared_intermediate];
    let mut s_up = vec![0.0f32; shared_intermediate];
    let mut s_gated = vec![0.0f32; shared_intermediate];
    let mut s_down = vec![0.0f32; hidden];
    blockfloat::matvec_fp8_block2d(w.shared_w1.values, w.shared_w1.scales, shared_intermediate, hidden, x, &mut s_gate);
    blockfloat::matvec_fp8_block2d(w.shared_w3.values, w.shared_w3.scales, shared_intermediate, hidden, x, &mut s_up);
    silu_mul_clamped(&s_gate, &s_up, swiglu_limit, &mut s_gated);
    blockfloat::matvec_fp8_block2d(
        w.shared_w2.values,
        w.shared_w2.scales,
        hidden,
        shared_intermediate,
        &s_gated,
        &mut s_down,
    );
    for (o, &d) in out.iter_mut().zip(&s_down) {
        *o += d;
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

    #[test]
    fn step_nvfp4_applies_block_and_global_scales() {
        // 16-wide hidden and intermediate so every row is one NVFP4 block of 16.
        // E2M1 code 2 = +1.0 -> packed byte 0x22 = [1.0, 1.0]; E4M3 scale 0x38 = 1.0, 0x40 = 2.0.
        let d = Dims { hidden: 16, experts: 2, intermediate: 16, shared_intermediate: 16 };
        let bf16_zeros = vec![0u8; 16 * 16 * 2];
        let bf16_vec_zero = vec![0u8; 16 * 2];
        let mut router = vec![0u8; 2 * 16 * 2];
        // Expert 0 scores +1.0, expert 1 scores 0.0 -> top_k=1 selects expert 0 with weight 1.0.
        router[0..2].copy_from_slice(&f32_to_bf16(1.0).to_le_bytes());

        let codes = vec![0x22u8; 16 * 8]; // all 1.0
        let scales_one = vec![0x38u8; 16]; // 1.0
        let scales_two = vec![0x40u8; 16]; // 2.0
        let expert0 = Nvfp4Expert {
            gate_codes: &codes,
            gate_scales: &scales_one,
            gate_scale2: 0.125, // gate_row . x = 16 * 0.125 = 2.0
            up_codes: &codes,
            up_scales: &scales_two,
            up_scale2: 0.25, // up_row . x = 16 * 2.0 * 0.25 = 8.0
            down_codes: &codes,
            down_scales: &scales_one,
            down_scale2: 0.5, // down_row . gated = 16 * g * 0.5 = 8 * g
        };
        let expert1 = Nvfp4Expert {
            gate_codes: &codes,
            gate_scales: &scales_one,
            gate_scale2: 10.0,
            up_codes: &codes,
            up_scales: &scales_one,
            up_scale2: 10.0,
            down_codes: &codes,
            down_scales: &scales_one,
            down_scale2: 10.0,
        };
        let experts = [expert0, expert1];
        let w = Nvfp4Weights {
            gate: &router,
            experts: &experts,
            shared_gate: &bf16_zeros,
            shared_up: &bf16_zeros,
            shared_down: &bf16_zeros,
            shared_expert_gate: &bf16_vec_zero,
        };
        let x = [1.0f32; 16];
        let got = step_nvfp4(&x, &w, d, 1);
        let g = (2.0 / (1.0 + (-2.0f32).exp())) * 8.0;
        let want = 8.0 * g;
        for (i, &v) in got.iter().enumerate() {
            assert!((v - want).abs() < 1e-4, "index {i}: {v} vs {want}");
        }
    }

    #[test]
    fn silu_mul_clamped_caps_gate_above_and_up_on_both_sides() {
        // gate = -20 is NOT clamped from below; gate = 20 clamps to 10.
        // up = -20 clamps to -10; up = 20 clamps to 10.
        let gate = [-20.0f32, 20.0, 2.0];
        let up = [-20.0f32, 20.0, -5.0];
        let mut out = [0.0f32; 3];
        silu_mul_clamped(&gate, &up, 10.0, &mut out);
        let silu = |v: f32| v / (1.0 + (-v).exp());
        assert!((out[0] - silu(-20.0) * (-10.0)).abs() < 1e-6);
        assert!((out[1] - silu(10.0) * 10.0).abs() < 1e-5);
        assert!((out[2] - silu(2.0) * (-5.0)).abs() < 1e-6);
    }
}

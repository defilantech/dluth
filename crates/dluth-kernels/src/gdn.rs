//! Gated DeltaNet: a depthwise causal convolution, then a delta-rule recurrent state.
//!
//! The state is `[value_heads, key_dim, value_dim]`. Value head `h` reads key head
//! `h / (value_heads / key_heads)`. The decay is `exp(-exp(A_log) * softplus(a + dt_bias))`,
//! and the gated normalization applies the stored weight directly, then `sigmoid(z)`.

use crate::cpu::sigmoid;
use crate::hyperconn::{matvec, silu};

/// Shape numbers of one Gated DeltaNet layer.
#[derive(Clone, Copy)]
pub struct Dims {
    pub hidden: usize,
    pub heads_k: usize,
    pub heads_v: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub kernel: usize,
}

impl Dims {
    pub fn conv_dim(&self) -> usize {
        2 * self.heads_k * self.k_dim + self.heads_v * self.v_dim
    }

    pub fn value_dim(&self) -> usize {
        self.heads_v * self.v_dim
    }
}

/// The rolling decode state: the convolution history and the recurrent state.
pub struct State {
    /// `[conv_dim, kernel-1]`, oldest first.
    pub conv: Vec<f32>,
    /// `[heads_v, k_dim, v_dim]`.
    pub recurrent: Vec<f32>,
}

impl State {
    pub fn zeros(d: Dims) -> Self {
        assert!(d.kernel > 0, "gdn::State::zeros: kernel must be positive");
        State { conv: vec![0.0; d.conv_dim() * (d.kernel - 1)], recurrent: vec![0.0; d.heads_v * d.k_dim * d.v_dim] }
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// Causal depthwise convolution, SiLU on the result, with the rolling history updated.
///
/// `history` is `[channels, kernel-1]`, oldest first.
pub fn conv_step(history: &mut [f32], x: &[f32], weight: &[f32], channels: usize, kernel: usize, out: &mut [f32]) {
    assert!(
        channels > 0
            && kernel > 0
            && history.len() == channels * (kernel - 1)
            && x.len() == channels
            && weight.len() == channels * kernel
            && out.len() == channels,
        "gdn::conv_step: history {}, x {}, weights {}, out {} for {channels} channels and kernel {kernel}",
        history.len(),
        x.len(),
        weight.len(),
        out.len()
    );
    let taps = kernel - 1;
    for c in 0..channels {
        let mut sum = weight[c * kernel + kernel - 1] * x[c];
        for j in 0..kernel - 1 {
            sum += weight[c * kernel + j] * history[c * taps + j];
        }
        out[c] = silu(sum);
    }
    if taps > 0 {
        for c in 0..channels {
            history.copy_within(c * taps + 1..(c + 1) * taps, c * taps);
            history[(c + 1) * taps - 1] = x[c];
        }
    }
}

fn l2norm_heads(x: &[f32], heads: usize, dim: usize, scale: f32, out: &mut [f32]) {
    assert!(x.len() == heads * dim && out.len() == x.len(), "gdn::l2norm: {} values for {heads} heads", x.len());
    for h in 0..heads {
        let sum = x[h * dim..(h + 1) * dim].iter().map(|v| v * v).sum::<f32>();
        let inv = 1.0 / (sum + 1e-6).sqrt() * scale;
        for i in 0..dim {
            out[h * dim + i] = x[h * dim + i] * inv;
        }
    }
}

/// One token's recurrent update. `state` is `[heads_v, k_dim, v_dim]`, updated in place.
#[allow(clippy::too_many_arguments)]
pub fn step(
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    a: &[f32],
    b: &[f32],
    a_log: &[f32],
    dt_bias: &[f32],
    d: Dims,
    out: &mut [f32],
) {
    assert!(
        d.heads_k > 0
            && d.heads_v > 0
            && d.k_dim > 0
            && d.v_dim > 0
            && d.heads_v.is_multiple_of(d.heads_k)
            && q.len() == d.heads_k * d.k_dim
            && k.len() == q.len()
            && v.len() == d.heads_v * d.v_dim
            && a.len() == d.heads_v
            && b.len() == d.heads_v
            && a_log.len() == d.heads_v
            && dt_bias.len() == d.heads_v
            && state.len() == d.heads_v * d.k_dim * d.v_dim
            && out.len() == v.len(),
        "gdn::step: q {}, k {}, v {}, state {} for {} value and {} key heads",
        q.len(),
        k.len(),
        v.len(),
        state.len(),
        d.heads_v,
        d.heads_k
    );
    let ratio = d.heads_v / d.heads_k;
    let mut qn = vec![0.0f32; q.len()];
    let mut kn = vec![0.0f32; k.len()];
    l2norm_heads(q, d.heads_k, d.k_dim, 1.0 / (d.k_dim as f32).sqrt(), &mut qn);
    l2norm_heads(k, d.heads_k, d.k_dim, 1.0, &mut kn);
    let mut delta = vec![0.0f32; d.v_dim];
    for h in 0..d.heads_v {
        let key_head = h / ratio;
        let decay = (-a_log[h].exp() * softplus(a[h] + dt_bias[h])).exp();
        let beta = sigmoid(b[h]);
        let base = h * d.k_dim * d.v_dim;
        for kk in 0..d.k_dim {
            for dv in 0..d.v_dim {
                state[base + kk * d.v_dim + dv] *= decay;
            }
        }
        for dv in 0..d.v_dim {
            let mut memory = 0.0f32;
            for kk in 0..d.k_dim {
                memory += state[base + kk * d.v_dim + dv] * kn[key_head * d.k_dim + kk];
            }
            delta[dv] = (v[h * d.v_dim + dv] - memory) * beta;
        }
        for kk in 0..d.k_dim {
            let kk_value = kn[key_head * d.k_dim + kk];
            for dv in 0..d.v_dim {
                state[base + kk * d.v_dim + dv] += kk_value * delta[dv];
            }
        }
        for dv in 0..d.v_dim {
            let mut value = 0.0f32;
            for kk in 0..d.k_dim {
                value += state[base + kk * d.v_dim + dv] * qn[key_head * d.k_dim + kk];
            }
            out[h * d.v_dim + dv] = value;
        }
    }
}

/// The gated RMS normalization: root-mean-square over each value head, the stored weight,
/// then `sigmoid(gate)`.
pub fn gated_norm(x: &[f32], gate: &[f32], weight: &[f32], heads: usize, v_dim: usize, eps: f32, out: &mut [f32]) {
    assert!(
        heads > 0
            && v_dim > 0
            && x.len() == heads * v_dim
            && gate.len() == x.len()
            && weight.len() == v_dim
            && out.len() == x.len(),
        "gdn::gated_norm: x {}, gate {}, weight {}, out {}",
        x.len(),
        gate.len(),
        weight.len(),
        out.len()
    );
    for h in 0..heads {
        let mean_square = x[h * v_dim..(h + 1) * v_dim].iter().map(|v| v * v).sum::<f32>() / v_dim as f32;
        let inv = 1.0 / (mean_square + eps).sqrt();
        for i in 0..v_dim {
            out[h * v_dim + i] = x[h * v_dim + i] * inv * weight[i] * sigmoid(gate[h * v_dim + i]);
        }
    }
}

/// The layer weights, widened to f32.
pub struct Weights<'a> {
    /// `[conv_dim, hidden]`.
    pub in_qkv: &'a [f32],
    /// `[value_dim, hidden]`.
    pub in_z: &'a [f32],
    /// `[heads_v, hidden]`.
    pub in_b: &'a [f32],
    pub in_a: &'a [f32],
    /// `[conv_dim, kernel]`.
    pub conv: &'a [f32],
    /// `[heads_v]`.
    pub a_log: &'a [f32],
    pub dt_bias: &'a [f32],
    /// `[v_dim]`.
    pub norm: &'a [f32],
    /// `[hidden, value_dim]`.
    pub out_proj: &'a [f32],
}

/// Runs the layer over a sequence starting from `state` (zero for a fresh prefill).
#[allow(clippy::too_many_arguments)]
pub fn layer(hidden: &[f32], seq: usize, w: &Weights, d: Dims, eps: f32, state: &mut State, out: &mut [f32]) {
    let conv_dim = d.conv_dim();
    let value_dim = d.value_dim();
    assert!(
        seq > 0
            && d.kernel > 0
            && hidden.len() == seq * d.hidden
            && out.len() == hidden.len()
            && w.in_qkv.len() == conv_dim * d.hidden
            && w.in_z.len() == value_dim * d.hidden
            && w.in_b.len() == d.heads_v * d.hidden
            && w.in_a.len() == d.heads_v * d.hidden
            && w.conv.len() == conv_dim * d.kernel
            && w.a_log.len() == d.heads_v
            && w.dt_bias.len() == d.heads_v
            && w.norm.len() == d.v_dim
            && w.out_proj.len() == d.hidden * value_dim
            && state.conv.len() == conv_dim * (d.kernel - 1)
            && state.recurrent.len() == d.heads_v * d.k_dim * d.v_dim,
        "gdn::layer: hidden {}, out {}, state {} for {seq} tokens",
        hidden.len(),
        out.len(),
        state.recurrent.len()
    );
    let mut qkv = vec![0.0f32; seq * conv_dim];
    let mut z = vec![0.0f32; seq * value_dim];
    let mut b = vec![0.0f32; seq * d.heads_v];
    let mut a = vec![0.0f32; seq * d.heads_v];
    for t in 0..seq {
        let x = &hidden[t * d.hidden..(t + 1) * d.hidden];
        matvec(w.in_qkv, conv_dim, d.hidden, x, &mut qkv[t * conv_dim..][..conv_dim]);
        matvec(w.in_z, value_dim, d.hidden, x, &mut z[t * value_dim..][..value_dim]);
        matvec(w.in_b, d.heads_v, d.hidden, x, &mut b[t * d.heads_v..][..d.heads_v]);
        matvec(w.in_a, d.heads_v, d.hidden, x, &mut a[t * d.heads_v..][..d.heads_v]);
    }
    let mut mixed = vec![0.0f32; seq * conv_dim];
    for t in 0..seq {
        conv_step(
            &mut state.conv,
            &qkv[t * conv_dim..(t + 1) * conv_dim],
            w.conv,
            conv_dim,
            d.kernel,
            &mut mixed[t * conv_dim..][..conv_dim],
        );
    }
    let mut core = vec![0.0f32; seq * value_dim];
    let key_width = d.heads_k * d.k_dim;
    for t in 0..seq {
        let row = &mixed[t * conv_dim..(t + 1) * conv_dim];
        step(
            &mut state.recurrent,
            &row[..key_width],
            &row[key_width..2 * key_width],
            &row[2 * key_width..],
            &a[t * d.heads_v..(t + 1) * d.heads_v],
            &b[t * d.heads_v..(t + 1) * d.heads_v],
            w.a_log,
            w.dt_bias,
            d,
            &mut core[t * value_dim..][..value_dim],
        );
    }
    let mut normed = vec![0.0f32; seq * value_dim];
    for t in 0..seq {
        gated_norm(
            &core[t * value_dim..(t + 1) * value_dim],
            &z[t * value_dim..(t + 1) * value_dim],
            w.norm,
            d.heads_v,
            d.v_dim,
            eps,
            &mut normed[t * value_dim..][..value_dim],
        );
    }
    for t in 0..seq {
        matvec(
            w.out_proj,
            d.hidden,
            value_dim,
            &normed[t * value_dim..(t + 1) * value_dim],
            &mut out[t * d.hidden..][..d.hidden],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden;

    const D: Dims = Dims { hidden: 32, heads_k: 2, heads_v: 4, k_dim: 8, v_dim: 8, kernel: 4 };
    const SEQ: usize = 26;

    #[test]
    fn conv_step_matches_the_full_convolution() {
        let weight = [0.5f32, -0.25, 0.75];
        let input: Vec<f32> = (0..7).map(|i| (i as f32 - 3.0) * 0.2).collect();
        let mut full = [0.0f32; 7];
        // The full convolution is the same loop with a replayed history.
        for t in 0..7 {
            let mut sum = 0.0f32;
            for (j, &w) in weight.iter().enumerate() {
                let lag = 2 - j;
                if t >= lag {
                    sum += w * input[t - lag];
                }
            }
            full[t] = silu(sum);
        }
        let mut state = vec![0.0f32; 2];
        let mut step_out = vec![0.0f32; 1];
        for t in 0..7 {
            conv_step(&mut state, &input[t..t + 1], &weight, 1, 3, &mut step_out);
            assert!((step_out[0] - full[t]).abs() < 1e-6, "step {t}");
        }
    }

    #[test]
    fn value_heads_expand() {
        let d = Dims { hidden: 1, heads_k: 2, heads_v: 4, k_dim: 2, v_dim: 1, kernel: 1 };
        let mut state = vec![0.0f32; 8];
        // Key head 0 reads dimension 0; key head 1 reads dimension 1.
        let q = [1.0f32, 1.0, 1.0, -1.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [1.0f32, 2.0, 3.0, 4.0];
        let a = [0.0f32; 4];
        let b = [40.0f32; 4];
        let a_log = [-70.0f32; 4];
        let dt = [0.0f32; 4];
        let mut out = [0.0f32; 4];
        step(&mut state, &q, &k, &v, &a, &b, &a_log, &dt, d, &mut out);
        // q is scaled by 1/sqrt(2), then normalized: [0.5, 0.5] and [0.5, -0.5].
        let want = [0.5f32, 1.0, -1.5, -2.0];
        for (i, want) in want.iter().enumerate() {
            assert!((out[i] - want).abs() < 1e-5, "head {i}: {} expected {want}", out[i]);
        }
    }

    #[test]
    fn gated_norm_uses_sigmoid_gate() {
        let x = [1.0f32];
        let weight = [2.5f32];
        let mut out = [0.0f32; 1];
        gated_norm(&x, &[0.0], &weight, 1, 1, 0.0, &mut out);
        assert!((out[0] - 1.25).abs() < 1e-6, "{out:?}");
        gated_norm(&x, &[40.0], &weight, 1, 1, 0.0, &mut out);
        assert!((out[0] - 2.5).abs() < 1e-6, "{out:?}");
    }

    #[test]
    fn decay_stays_in_the_unit_interval() {
        let d = Dims { hidden: 1, heads_k: 1, heads_v: 1, k_dim: 1, v_dim: 1, kernel: 1 };
        for (a_value, dt, a_log, decay) in [
            (-30.0f32, 30.0f32, 0.0f32, 0.5f32),
            (30.0, -30.0, 0.0, 0.5),
            (50.0, 0.0, 0.0, (-50.0f32).exp()),
            (100.0, 0.0, -100.0, 1.0),
            (-50.0, 0.0, 0.0, 1.0),
        ] {
            // v is zero and b is negative, so the state shows decay * (1 - sigmoid(b)).
            let mut state = vec![1.0f32; 1];
            let mut out = [0.0f32; 1];
            step(&mut state, &[1.0], &[1.0], &[0.0], &[a_value], &[-2.0], &[a_log], &[dt], d, &mut out);
            let want = decay * (1.0 - sigmoid(-2.0));
            assert!(
                (state[0] - want).abs() < 1e-5,
                "decay for a {a_value} dt {dt} a_log {a_log}: {} expected {want}",
                state[0]
            );
            assert!(out[0].is_finite(), "a {a_value} dt {dt} a_log {a_log}");
        }
    }

    #[test]
    #[should_panic(expected = "kernel must be positive")]
    fn state_refuses_zero_kernel() {
        let _ = State::zeros(Dims { hidden: 1, heads_k: 1, heads_v: 1, k_dim: 1, v_dim: 1, kernel: 0 });
    }

    #[test]
    fn layer_matches_reference() {
        let g = &golden::doc()["gdn"];
        let in_qkv = golden::f32s(&g["in_qkv"]);
        let in_z = golden::f32s(&g["in_z"]);
        let in_b = golden::f32s(&g["in_b"]);
        let in_a = golden::f32s(&g["in_a"]);
        let conv = golden::f32s(&g["conv"]);
        let a_log = golden::f32s(&g["a_log"]);
        let dt_bias = golden::f32s(&g["dt_bias"]);
        let norm = golden::f32s(&g["norm"]);
        let out_proj = golden::f32s(&g["out_proj"]);
        let w = Weights {
            in_qkv: &in_qkv,
            in_z: &in_z,
            in_b: &in_b,
            in_a: &in_a,
            conv: &conv,
            a_log: &a_log,
            dt_bias: &dt_bias,
            norm: &norm,
            out_proj: &out_proj,
        };
        let input = golden::f32s(&g["input"]);
        let want = golden::f32s(&g["output"]);
        let mut state = State::zeros(D);
        let mut got = vec![0.0f32; SEQ * D.hidden];
        layer(&input, SEQ, &w, D, 1e-6, &mut state, &mut got);
        golden::close(&got, &want, 1e-5, "gdn::layer");
    }

    #[test]
    fn step_matches_reference() {
        let one = Dims { hidden: 1, heads_k: 1, heads_v: 1, k_dim: 2, v_dim: 1, kernel: 1 };
        let mut direct_state = vec![0.0f32; 2];
        let mut direct_out = [0.0f32; 1];
        step(
            &mut direct_state,
            &[1.0, 1.0],
            &[3.0, 0.0],
            &[2.0],
            &[0.0],
            &[40.0],
            &[0.0],
            &[0.0],
            one,
            &mut direct_out,
        );
        assert!((direct_out[0] - 1.0).abs() < 1e-5, "direct step: {}", direct_out[0]);
        let g = &golden::doc()["gdn"];
        let in_qkv = golden::f32s(&g["in_qkv"]);
        let in_z = golden::f32s(&g["in_z"]);
        let in_b = golden::f32s(&g["in_b"]);
        let in_a = golden::f32s(&g["in_a"]);
        let conv = golden::f32s(&g["conv"]);
        let a_log = golden::f32s(&g["a_log"]);
        let dt_bias = golden::f32s(&g["dt_bias"]);
        let norm = golden::f32s(&g["norm"]);
        let out_proj = golden::f32s(&g["out_proj"]);
        let w = Weights {
            in_qkv: &in_qkv,
            in_z: &in_z,
            in_b: &in_b,
            in_a: &in_a,
            conv: &conv,
            a_log: &a_log,
            dt_bias: &dt_bias,
            norm: &norm,
            out_proj: &out_proj,
        };
        let input = golden::f32s(&g["input"]);
        let want = golden::f32s(&g["output"]);
        let mut state = State::zeros(D);
        let mut got = vec![0.0f32; SEQ * D.hidden];
        layer(&input, SEQ, &w, D, 1e-6, &mut state, &mut got);
        let mut incremental_state = State::zeros(D);
        let mut incremental = vec![0.0f32; SEQ * D.hidden];
        for t in 0..SEQ {
            layer(
                &input[t * D.hidden..(t + 1) * D.hidden],
                1,
                &w,
                D,
                1e-6,
                &mut incremental_state,
                &mut incremental[t * D.hidden..(t + 1) * D.hidden],
            );
        }
        golden::close(&incremental, &want, 1e-5, "gdn::step incremental");
        let last = (SEQ - 1) * D.hidden;
        golden::close(&got[last..last + D.hidden], &want[last..last + D.hidden], 1e-5, "gdn::step");
    }
}

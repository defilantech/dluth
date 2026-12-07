//! Four-stream hyper-connections: the residual stream is `hc_count` copies of the hidden
//! state, mixed into each sublayer's input and updated from its output.
//!
//! The normalization is a root-mean-square over each `hidden`-wide group, scaled by
//! `1 + weight`. The sublayer input is a mean over the streams of a per-element gate, and
//! the sublayer output is written back into every stream with its own weight.

use crate::cpu::sigmoid;

/// `out[r] = sum_c w[r, c] * x[c]`, with `w` row-major.
pub(crate) fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert!(
        rows > 0 && cols > 0 && w.len() == rows * cols && x.len() == cols && out.len() == rows,
        "matvec: {} weights for {rows} x {cols}, x {}, out {}",
        w.len(),
        x.len(),
        out.len()
    );
    for (r, o) in out.iter_mut().enumerate() {
        *o = w[r * cols..(r + 1) * cols].iter().zip(x).map(|(a, b)| a * b).sum();
    }
}

/// Normalizes each `width`-wide group to root-mean-square 1 and scales it by `1 + weight`.
pub(crate) fn grouped_rmsnorm_one_plus_w(
    x: &[f32],
    weight: &[f32],
    groups: usize,
    width: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert!(
        groups > 0 && width > 0 && x.len() == groups * width && weight.len() == x.len() && out.len() == x.len(),
        "grouped_rmsnorm: {} values, {} weights in {groups} groups of {width}",
        x.len(),
        weight.len()
    );
    for g in 0..groups {
        let xg = &x[g * width..(g + 1) * width];
        let wg = &weight[g * width..(g + 1) * width];
        let mean_square = xg.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let scale = 1.0 / (mean_square + eps).sqrt();
        for i in 0..width {
            out[g * width + i] = xg[i] * scale * (1.0 + wg[i]);
        }
    }
}

/// The gated activation inside the reference's linear layers: `x * sigmoid(x)`.
pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Stream geometry: `hc` copies of a `hidden`-wide state, mixed through a `lowrank` bottleneck.
#[derive(Clone, Copy)]
pub struct Dims {
    pub hc: usize,
    pub hidden: usize,
    pub lowrank: usize,
}

/// Fuses the next token's embedding and the previous position's `hc` streams into the
/// initial `hc` streams of a Qwen4 Multi-Token Prediction (MTP) layer.
///
/// Both inputs are normalized with `1 + weight` RMSNorm (`embed` as 1 group of `hidden`,
/// `streams` as `hc` groups of `hidden`), projected by `fc_embed` and `fc_hidden`
/// (`[hidden, hidden]` each), and summed so each stream `g` receives
/// `fc_hidden @ norm(streams[g]) + fc_embed @ norm(embed)`.
#[allow(clippy::too_many_arguments)]
pub fn mtp_fuse(
    streams: &[f32],
    embed: &[f32],
    norm_hidden: &[f32],
    norm_embed: &[f32],
    fc_hidden: &[f32],
    fc_embed: &[f32],
    hc: usize,
    hidden: usize,
    eps: f32,
    out: &mut [f32],
) {
    assert!(
        hc > 0
            && hidden > 0
            && streams.len() == hc * hidden
            && embed.len() == hidden
            && norm_hidden.len() == hc * hidden
            && norm_embed.len() == hidden
            && fc_hidden.len() == hidden * hidden
            && fc_embed.len() == hidden * hidden
            && out.len() == hc * hidden,
        "hyperconn::mtp_fuse: streams {}, embed {}, out {} for {hc} streams of {hidden}",
        streams.len(),
        embed.len(),
        out.len()
    );
    let mut e_norm = vec![0.0f32; hidden];
    grouped_rmsnorm_one_plus_w(embed, norm_embed, 1, hidden, eps, &mut e_norm);
    let mut e_proj = vec![0.0f32; hidden];
    matvec(fc_embed, hidden, hidden, &e_norm, &mut e_proj);

    let mut h_norm = vec![0.0f32; hc * hidden];
    grouped_rmsnorm_one_plus_w(streams, norm_hidden, hc, hidden, eps, &mut h_norm);
    for g in 0..hc {
        let dst = &mut out[g * hidden..(g + 1) * hidden];
        matvec(fc_hidden, hidden, hidden, &h_norm[g * hidden..(g + 1) * hidden], dst);
        for (d, &e) in dst.iter_mut().zip(&e_proj) {
            *d += e;
        }
    }
}

/// Copies the token embedding into every stream: stream `s` holds the same `hidden` values.
pub fn init_streams(embedding: &[f32], hc: usize, out: &mut [f32]) {
    assert!(
        hc > 0 && !embedding.is_empty() && out.len() == hc * embedding.len(),
        "init_streams: {} values for {hc} streams of {}",
        out.len(),
        embedding.len()
    );
    for slot in out.chunks_exact_mut(embedding.len()) {
        slot.copy_from_slice(embedding);
    }
}

/// Normalizes the streams, computes the per-element mixing gate, and averages the streams.
///
/// `down` is `[lowrank, hc*hidden]`, `up` is `[hc*hidden, lowrank]`, and `out` is `hidden`.
#[allow(clippy::too_many_arguments)]
pub fn mix(
    hyper: &[f32],
    norm_weight: &[f32],
    down: &[f32],
    up: &[f32],
    d: Dims,
    eps: f32,
    normed: &mut [f32],
    out: &mut [f32],
) {
    let hc_hidden = d.hc * d.hidden;
    assert!(
        hyper.len() == hc_hidden
            && d.lowrank > 0
            && down.len() == d.lowrank * hc_hidden
            && up.len() == hc_hidden * d.lowrank
            && out.len() == d.hidden,
        "mix: hyper {}, down {}, up {}, out {} for {} streams of {}",
        hyper.len(),
        down.len(),
        up.len(),
        out.len(),
        d.hc,
        d.hidden
    );
    grouped_rmsnorm_one_plus_w(hyper, norm_weight, d.hc, d.hidden, eps, normed);
    let mut low = vec![0.0f32; d.lowrank];
    matvec(down, d.lowrank, hc_hidden, normed, &mut low);
    for v in &mut low {
        *v = silu(*v / d.hc as f32);
    }
    let mut weights = vec![0.0f32; hc_hidden];
    matvec(up, hc_hidden, d.lowrank, &low, &mut weights);
    for v in &mut weights {
        *v = sigmoid(*v);
    }
    out.fill(0.0);
    for g in 0..d.hc {
        for i in 0..d.hidden {
            out[i] += weights[g * d.hidden + i] * normed[g * d.hidden + i];
        }
    }
    let inv = 1.0 / d.hc as f32;
    for v in out.iter_mut() {
        *v *= inv;
    }
}

/// Adds a sublayer output `y` back into every stream: `out[g] = hyper[g] + y * injection[g]`.
///
/// The injection weight is `2 * sigmoid(block(normed) / hc)`.
#[allow(clippy::too_many_arguments)]
pub fn inject(
    hyper: &[f32],
    y: &[f32],
    norm_weight: &[f32],
    block: &[f32],
    d: Dims,
    eps: f32,
    normed: &mut [f32],
    out: &mut [f32],
) {
    let hc_hidden = d.hc * d.hidden;
    assert!(
        hyper.len() == hc_hidden && y.len() == d.hidden && block.len() == d.hc * hc_hidden && out.len() == hc_hidden,
        "inject: hyper {}, y {}, block {}, out {} for {} streams of {}",
        hyper.len(),
        y.len(),
        block.len(),
        out.len(),
        d.hc,
        d.hidden
    );
    grouped_rmsnorm_one_plus_w(hyper, norm_weight, d.hc, d.hidden, eps, normed);
    let mut logits = vec![0.0f32; d.hc];
    matvec(block, d.hc, hc_hidden, normed, &mut logits);
    for g in 0..d.hc {
        let weight = 2.0 * sigmoid(logits[g] / d.hc as f32);
        for i in 0..d.hidden {
            out[g * d.hidden + i] = hyper[g * d.hidden + i] + y[i] * weight;
        }
    }
}

/// Collapses the streams with the final mixer, which has no injection path.
#[allow(clippy::too_many_arguments)]
pub fn final_mix(
    hyper: &[f32],
    norm_weight: &[f32],
    down: &[f32],
    up: &[f32],
    d: Dims,
    eps: f32,
    normed: &mut [f32],
    out: &mut [f32],
) {
    mix(hyper, norm_weight, down, up, d, eps, normed, out);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden;

    const D: Dims = Dims { hc: 4, hidden: 32, lowrank: 8 };
    const SEQ: usize = 26;

    #[test]
    fn init_streams_repeats_the_embedding() {
        let mut out = [0.0f32; 6];
        init_streams(&[1.0, 2.0], 3, &mut out);
        assert_eq!(out, [1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    }

    #[test]
    fn grouped_norm_uses_one_plus_weight() {
        let x = [3.0f32, 4.0, 3.0, 4.0];
        let mut out = [0.0f32; 4];
        grouped_rmsnorm_one_plus_w(&x, &[0.0, 0.0, 0.0, 0.0], 2, 2, 0.0, &mut out);
        let rms = 12.5f32.sqrt();
        assert!((out[0] - 3.0 / rms).abs() < 1e-6 && (out[1] - 4.0 / rms).abs() < 1e-6, "{out:?}");
        grouped_rmsnorm_one_plus_w(&x, &[1.0, 1.0, 1.0, 1.0], 2, 2, 0.0, &mut out);
        assert!((out[0] - 6.0 / rms).abs() < 1e-6 && (out[1] - 8.0 / rms).abs() < 1e-6, "{out:?}");
        grouped_rmsnorm_one_plus_w(&x, &[0.0, 0.5, 1.0, 2.0], 2, 2, 0.0, &mut out);
        assert!((out[0] - 3.0 / rms).abs() < 1e-6 && (out[1] - 6.0 / rms).abs() < 1e-6, "{out:?}");
        assert!((out[2] - 6.0 / rms).abs() < 1e-6 && (out[3] - 12.0 / rms).abs() < 1e-6, "{out:?}");
    }

    fn token(all: &[f32], t: usize, width: usize) -> &[f32] {
        &all[t * width..(t + 1) * width]
    }

    #[test]
    fn mix_matches_reference() {
        let g = &golden::doc()["hyperconn"];
        let norm = golden::f32s(&g["hc_norm"]);
        let down = golden::f32s(&g["down"]);
        let up = golden::f32s(&g["up"]);
        let hyper = golden::f32s(&g["hyper"]);
        let want = golden::f32s(&g["mixed"]);
        let mut normed = vec![0.0; D.hc * D.hidden];
        let mut got = vec![0.0; SEQ * D.hidden];
        for t in 0..SEQ {
            mix(
                token(&hyper, t, D.hc * D.hidden),
                &norm,
                &down,
                &up,
                D,
                1e-6,
                &mut normed,
                &mut got[t * D.hidden..][..D.hidden],
            );
        }
        golden::close(&got, &want, 1e-5, "hyperconn::mix");
    }

    #[test]
    fn inject_matches_reference() {
        let g = &golden::doc()["hyperconn"];
        let norm = golden::f32s(&g["hc_norm"]);
        let block = golden::f32s(&g["block"]);
        let hyper = golden::f32s(&g["hyper"]);
        let y = golden::f32s(&g["y"]);
        let want = golden::f32s(&g["injected"]);
        let mut normed = vec![0.0; D.hc * D.hidden];
        let mut got = vec![0.0; SEQ * D.hc * D.hidden];
        for t in 0..SEQ {
            inject(
                token(&hyper, t, D.hc * D.hidden),
                token(&y, t, D.hidden),
                &norm,
                &block,
                D,
                1e-6,
                &mut normed,
                &mut got[t * D.hc * D.hidden..][..D.hc * D.hidden],
            );
        }
        golden::close(&got, &want, 1e-5, "hyperconn::inject");
    }

    #[test]
    fn final_mix_matches_reference() {
        let g = &golden::doc()["hyperconn"];
        let norm = golden::f32s(&g["mixer_norm"]);
        let down = golden::f32s(&g["mixer_down"]);
        let up = golden::f32s(&g["mixer_up"]);
        let hyper = golden::f32s(&g["hyper"]);
        let want = golden::f32s(&g["final"]);
        let mut normed = vec![0.0; D.hc * D.hidden];
        let mut got = vec![0.0; SEQ * D.hidden];
        for t in 0..SEQ {
            final_mix(
                token(&hyper, t, D.hc * D.hidden),
                &norm,
                &down,
                &up,
                D,
                1e-6,
                &mut normed,
                &mut got[t * D.hidden..][..D.hidden],
            );
        }
        golden::close(&got, &want, 1e-5, "hyperconn::final_mix");
    }

    #[test]
    fn zero_output_leaves_the_streams_alone() {
        let g = &golden::doc()["hyperconn"];
        let norm = golden::f32s(&g["hc_norm"]);
        let block = golden::f32s(&g["block"]);
        let hyper = &golden::f32s(&g["hyper"])[..D.hc * D.hidden];
        let y = vec![0.0; D.hidden];
        let mut normed = vec![0.0; D.hc * D.hidden];
        let mut got = vec![0.0; D.hc * D.hidden];
        inject(hyper, &y, &norm, &block, D, 1e-6, &mut normed, &mut got);
        assert_eq!(got, hyper.to_vec());
    }

    #[test]
    fn mtp_fuse_applies_one_plus_w_norm_and_broadcasts_embed() {
        let (hc, h, eps) = (2, 2, 1e-6f32);
        let streams = [3.0, 4.0, 0.0, 2.0];
        let embed = [1.0, -1.0];
        let norm_h = [0.5, -0.5, 1.0, 0.0];
        let norm_e = [0.25, 0.75];
        // Identity fc_hidden, 2*I fc_embed so both norms and the broadcast sum are directly visible.
        let fc_h = [1.0, 0.0, 0.0, 1.0];
        let fc_e = [2.0, 0.0, 0.0, 2.0];
        let mut got = [0.0; 4];
        mtp_fuse(&streams, &embed, &norm_h, &norm_e, &fc_h, &fc_e, hc, h, eps, &mut got);

        let inv_e = 1.0 / (1.0f32 + eps).sqrt();
        let ep = [2.0 * (1.0 * inv_e * 1.25), 2.0 * (-inv_e * 1.75)];
        let inv_h0 = 1.0 / (12.5f32 + eps).sqrt();
        let inv_h1 = 1.0 / (2.0f32 + eps).sqrt();
        let want = [
            3.0 * inv_h0 * 1.5 + ep[0],
            4.0 * inv_h0 * 0.5 + ep[1],
            0.0 * inv_h1 * 2.0 + ep[0],
            2.0 * inv_h1 * 1.0 + ep[1],
        ];
        golden::close(&got, &want, 1e-5, "hyperconn::mtp_fuse");
    }
}

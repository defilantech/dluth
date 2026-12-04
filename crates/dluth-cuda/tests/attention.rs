//! The attention sublayer's operations on the GPU against the CPU reference functions.
//! GPU tests; they need an NVIDIA GPU of the architecture the kernels were built for.

use dluth_core::{Backend, Buffer};
use dluth_cuda::attention::{
    piece_stride, Attention, Heads, History, Late, Pieces, Relative, Shorts, MAX_BATCH, MAX_CONV_BATCH,
};
use dluth_cuda::floats::Floats;
use dluth_cuda::{CudaDevice, CudaError, Module};
use dluth_kernels::{cpu, sconv, sinkattn};

struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * size).collect()
    }
}

fn put(dev: &CudaDevice, buf: &Buffer, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    dev.upload(buf, &bytes).unwrap();
}

fn upload(dev: &CudaDevice, values: &[f32]) -> Buffer {
    let buf = dev.alloc(values.len().max(1) * 4).unwrap();
    put(dev, &buf, values);
    buf
}

fn download(dev: &CudaDevice, buf: &Buffer, n: usize) -> Vec<f32> {
    dev.synchronize().unwrap();
    let mut bytes = vec![0u8; n * 4];
    dev.download(buf, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// The first `n` 16-bit elements of `buf`, as the floats each one holds.
fn download_shorts(dev: &CudaDevice, buf: &Buffer, n: usize) -> Vec<f32> {
    dev.synchronize().unwrap();
    let mut bytes = vec![0u8; n * 2];
    dev.download(buf, &mut bytes).unwrap();
    bytes.as_chunks::<2>().0.iter().map(|c| dluth_core::f16_to_f32(u16::from_le_bytes(*c))).collect()
}

/// Every element within `ulps` roundings of the reference, relative to `size` (the sum of
/// the sizes of the terms that made it, or the value itself for a product of factors).
fn close(what: &str, got: &[f32], want: &[f32], size: impl Fn(usize) -> f32, ulps: f32) {
    assert_eq!(got.len(), want.len(), "{what}");
    for i in 0..got.len() {
        let bound = ulps * f32::EPSILON * size(i).max(f32::MIN_POSITIVE);
        assert!((got[i] - want[i]).abs() <= bound, "{what}: element {i}: {} vs {} (bound {bound})", got[i], want[i]);
    }
}

fn kernels(dev: &CudaDevice) -> (Module<'_>,) {
    (Module::load_embedded(dev).unwrap(),)
}

#[test]
fn scaling_clipping_and_the_late_factor_match_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let mut rng = Lcg(1);
    // Real head shapes (24 heads of 128; 24 of 16) and an odd one. Vectors of very different
    // lengths, so that some are over the clip and some under; one all zeros. Batches of one
    // and of several positions; the several straddle the position where the late factor
    // stops being 1 (a floor of 16: positions 13, 14 and 15 are before it).
    for (heads, dim, clip) in [(24, 128, 22.63f32), (24, 16, 8.0), (5, 3, 1.0)] {
        for (batch, pos) in [(1usize, 40usize), (5, 13), (MAX_BATCH, 0)] {
            let mut x: Vec<f32> = Vec::new();
            for v in 0..batch * heads {
                let size = [0.0, 0.01, 1.0, 5.0, 40.0][v % 5];
                x.extend(rng.vec(dim, size));
            }
            let scale = rng.vec(heads * dim, 1.5);
            for (with_scale, late) in [(true, Late { pos, floor: 16.0, alpha: 0.1 }), (false, Late::none())] {
                let (dx, ds) = (upload(&dev, &x), upload(&dev, &scale));
                let s = with_scale.then(|| Floats::first(&ds, heads * dim));
                at.head_scale_clip(Floats::first(&dx, batch * heads * dim), s, heads, dim, clip, late).unwrap();
                let got = download(&dev, &dx, batch * heads * dim);
                let mut want = x.clone();
                let (mut clipped, mut left_alone, mut factors) = (false, false, Vec::new());
                for (b, position) in want.chunks_exact_mut(heads * dim).enumerate() {
                    if with_scale {
                        position.iter_mut().zip(&scale).for_each(|(v, s)| *v *= s);
                    }
                    let factor = cpu::log_scale(late.pos + b, late.floor, late.alpha);
                    factors.push(factor);
                    for head in position.chunks_exact_mut(dim) {
                        cpu::l2_clip_inplace(head, clip);
                        let length = head.iter().map(|v| v * v).sum::<f32>().sqrt();
                        clipped |= (length - clip).abs() < 1e-3 * clip;
                        left_alone |= length > 0.0 && length < 0.5 * clip;
                        head.iter_mut().for_each(|v| *v *= factor);
                    }
                }
                // A product of up to four factors: one from a sum of squares that the device
                // may round differently in its last bits, one from a logarithm computed on
                // the device.
                close("head_scale_clip", &got, &want, |i| want[i].abs(), 16.0);
                assert!(clipped && left_alone, "the case should clip some heads and leave some alone");
                if with_scale && batch == 5 {
                    assert!(factors[..3].iter().all(|f| *f == 1.0) && factors[3] > 1.0 && factors[4] > factors[3]);
                }
                dev.free(dx).unwrap();
                dev.free(ds).unwrap();
            }
        }
    }
}

#[test]
fn value_normalization_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let mut rng = Lcg(2);
    for (heads, dim) in [(8, 128), (3, 5), (1, 1)] {
        let mut x = rng.vec(heads * dim, 3.0);
        x[..dim].fill(0.0); // a head of zeros: only eps keeps it finite
        let (dx, dout) = (upload(&dev, &x), dev.alloc(heads * dim * 4).unwrap());
        at.head_rmsnorm_plain(Floats::first(&dx, heads * dim), Floats::first(&dout, heads * dim), heads, dim, 1e-6)
            .unwrap();
        let got = download(&dev, &dout, heads * dim);
        let mut want = vec![0.0f32; heads * dim];
        for (o, head) in want.chunks_exact_mut(dim).zip(x.chunks_exact(dim)) {
            cpu::rmsnorm_plain(head, 1e-6, o);
        }
        close("head_rmsnorm_plain", &got, &want, |i| want[i].abs(), 8.0);
        assert!(got[..dim].iter().all(|v| *v == 0.0));
    }
}

/// Slides the CPU reference's memory of recent tokens forward by one, oldest first.
fn remember(recent: &mut [f32], current: &[f32]) {
    let n = current.len();
    if recent.len() >= n {
        recent.copy_within(n.., 0);
        let at = recent.len() - n;
        recent[at..].copy_from_slice(current);
    }
}

#[test]
fn both_short_convolutions_match_the_cpu_token_after_token() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let mut rng = Lcg(3);
    // One tap (no memory at all), two, and the model's four; channels not a multiple of
    // anything. The tokens come in batches of every kind: single tokens, batches shorter
    // than the memory, as long as it, longer, and the most a launch takes.
    let batches = [1usize, 1, 3, 2, 1, 5, MAX_BATCH, 1, 4, 2];
    for (channels, n, heads) in [(36, 4, 4), (10, 2, 5), (7, 1, 7), (1024, 4, 8)] {
        let fixed_taps = rng.vec(channels * n, 0.7);
        let most = MAX_BATCH * channels;
        let (d_taps, d_cur, d_out) =
            (upload(&dev, &fixed_taps), dev.alloc(most * 4).unwrap(), dev.alloc(most * 4).unwrap());
        let d_token_taps = dev.alloc(MAX_BATCH * heads * n * 4).unwrap();
        // Two rings, one per kernel, never zeroed: a ring's old contents must not leak into
        // the first tokens of a sequence.
        let junk = vec![99.0f32; (n - 1).max(1) * channels];
        let (ring_fixed, ring_dynamic) = (upload(&dev, &junk), upload(&dev, &junk));
        let ring = |b| Floats::first(b, (n - 1) * channels);
        let (mut recent_fixed, mut recent_dynamic) =
            (vec![0.0f32; (n - 1) * channels], vec![0.0f32; (n - 1) * channels]);
        let mut pos = 0;
        for batch in batches {
            let current = rng.vec(batch * channels, 2.0);
            let token_taps = rng.vec(batch * heads * n, 0.5);
            put(&dev, &d_cur, &current);
            put(&dev, &d_token_taps, &token_taps);
            let cur = Floats::first(&d_cur, batch * channels);
            let out = Floats::first(&d_out, batch * channels);

            at.sconv_fixed(cur, ring(&ring_fixed), Floats::first(&d_taps, channels * n), out, n, pos, batch).unwrap();
            if batch > 1 {
                at.ring_store(cur, ring(&ring_fixed), n, pos, batch).unwrap();
            }
            let got_fixed = download(&dev, &d_out, batch * channels);
            at.sconv_dynamic(
                cur,
                ring(&ring_dynamic),
                Floats::first(&d_taps, channels * n),
                Floats::first(&d_token_taps, batch * heads * n),
                out,
                n,
                heads,
                pos,
                batch,
            )
            .unwrap();
            if batch > 1 {
                at.ring_store(cur, ring(&ring_dynamic), n, pos, batch).unwrap();
            }
            let got_dynamic = download(&dev, &d_out, batch * channels);

            // The reference takes the same tokens one after another.
            for b in 0..batch {
                let token = &current[b * channels..(b + 1) * channels];
                let mut want = vec![0.0f32; channels];
                sconv::fixed(&recent_fixed, token, &fixed_taps, &mut want);
                // n + 1 terms added in the reference's order; the device may fuse each
                // multiply into its add. The terms are of size about 1.
                let what = format!("{n} taps, token {} (a batch of {batch})", pos + b);
                close(
                    &format!("sconv_fixed, {what}"),
                    &got_fixed[b * channels..(b + 1) * channels],
                    &want,
                    |_| 8.0,
                    4.0,
                );
                remember(&mut recent_fixed, token);
                let taps = &token_taps[b * heads * n..(b + 1) * heads * n];
                sconv::dynamic(&recent_dynamic, token, &fixed_taps, taps, heads, &mut want);
                close(
                    &format!("sconv_dynamic, {what}"),
                    &got_dynamic[b * channels..(b + 1) * channels],
                    &want,
                    |_| 8.0,
                    4.0,
                );
                remember(&mut recent_dynamic, token);
            }
            pos += batch;
        }
    }
}

/// A convolution given a whole sweep at once, as a wide sweep of a prompt gives it: more
/// positions than one batch takes, with the ring the model has (`taps - 1 + MAX_BATCH`
/// slots). The tokens of a batch read the ones before them in the same call; the ones before
/// the call come from the ring, which keeps the newest slots. Compared with the CPU
/// reference token after token, across calls.
#[test]
fn a_convolution_over_a_whole_sweep_matches_the_cpu_token_after_token() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let mut rng = Lcg(17);
    let (channels, n, heads) = (36, 4, 4);
    let largest = MAX_CONV_BATCH;
    let slots = n - 1 + MAX_BATCH;
    let fixed_taps = rng.vec(channels * n, 0.7);
    let (d_taps, d_cur, d_out) = (
        upload(&dev, &fixed_taps),
        dev.alloc(largest * channels * 4).unwrap(),
        dev.alloc(largest * channels * 4).unwrap(),
    );
    let d_token_taps = dev.alloc(largest * heads * n * 4).unwrap();
    let junk = vec![99.0f32; slots * channels];
    let (ring_fixed, ring_dynamic) = (upload(&dev, &junk), upload(&dev, &junk));
    let ring = |b| Floats::first(b, slots * channels);
    let (mut recent_fixed, mut recent_dynamic) = (vec![0.0f32; (n - 1) * channels], vec![0.0f32; (n - 1) * channels]);
    let mut pos = 0;
    for batch in [40usize, 3, 1, 16, 40, MAX_CONV_BATCH, 1] {
        let current = rng.vec(batch * channels, 2.0);
        let token_taps = rng.vec(batch * heads * n, 0.5);
        put(&dev, &d_cur, &current);
        put(&dev, &d_token_taps, &token_taps);
        let cur = Floats::first(&d_cur, batch * channels);
        let out = Floats::first(&d_out, batch * channels);
        at.sconv_fixed(cur, ring(&ring_fixed), Floats::first(&d_taps, channels * n), out, n, pos, batch).unwrap();
        if batch > 1 {
            at.ring_store(cur, ring(&ring_fixed), n, pos, batch).unwrap();
        }
        let got_fixed = download(&dev, &d_out, batch * channels);
        at.sconv_dynamic(
            cur,
            ring(&ring_dynamic),
            Floats::first(&d_taps, channels * n),
            Floats::first(&d_token_taps, batch * heads * n),
            out,
            n,
            heads,
            pos,
            batch,
        )
        .unwrap();
        if batch > 1 {
            at.ring_store(cur, ring(&ring_dynamic), n, pos, batch).unwrap();
        }
        let got_dynamic = download(&dev, &d_out, batch * channels);
        for b in 0..batch {
            let token = &current[b * channels..(b + 1) * channels];
            let mut want = vec![0.0f32; channels];
            sconv::fixed(&recent_fixed, token, &fixed_taps, &mut want);
            let what = format!("token {} of a sweep of {batch}", pos + b);
            close(&format!("sconv_fixed, {what}"), &got_fixed[b * channels..(b + 1) * channels], &want, |_| 8.0, 4.0);
            remember(&mut recent_fixed, token);
            let taps = &token_taps[b * heads * n..(b + 1) * heads * n];
            sconv::dynamic(&recent_dynamic, token, &fixed_taps, taps, heads, &mut want);
            close(
                &format!("sconv_dynamic, {what}"),
                &got_dynamic[b * channels..(b + 1) * channels],
                &want,
                |_| 8.0,
                4.0,
            );
            remember(&mut recent_dynamic, token);
        }
        pos += batch;
    }
}

/// A ring with a batch more slots than a convolution reads: each sweep feeds a few true
/// tokens followed by wrong ones, and the next sweep starts after the true ones, as if the
/// wrong ones had never been fed. Every true token's output must match the CPU fed the true
/// tokens alone.
#[test]
fn spare_slots_let_a_convolution_take_tokens_back() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let mut rng = Lcg(11);
    let (channels, n, heads) = (36, 4, 4);
    let slots = n - 1 + MAX_BATCH;
    let fixed_taps = rng.vec(channels * n, 0.7);
    let most = MAX_BATCH * channels;
    let (d_taps, d_cur, d_out) =
        (upload(&dev, &fixed_taps), dev.alloc(most * 4).unwrap(), dev.alloc(most * 4).unwrap());
    let d_token_taps = dev.alloc(MAX_BATCH * heads * n * 4).unwrap();
    let junk = vec![99.0f32; slots * channels];
    let (ring_fixed, ring_dynamic) = (upload(&dev, &junk), upload(&dev, &junk));
    let ring = |b| Floats::first(b, slots * channels);
    let (mut recent_fixed, mut recent_dynamic) = (vec![0.0f32; (n - 1) * channels], vec![0.0f32; (n - 1) * channels]);
    // (true tokens, wrong tokens after them) per sweep.
    let sweeps =
        [(1usize, 3usize), (1, MAX_BATCH - 1), (4, 1), (2, 0), (1, 1), (3, 7), (1, 0), (5, 11), (MAX_BATCH, 0)];
    let mut pos = 0;
    for round in 0..4 {
        for (right, wrong) in sweeps {
            let batch = right + wrong;
            // The wrong tokens are large, so that one leaking into a later output shows.
            let mut current = rng.vec(right * channels, 2.0);
            current.extend(rng.vec(wrong * channels, 50.0));
            let token_taps = rng.vec(batch * heads * n, 0.5);
            put(&dev, &d_cur, &current);
            put(&dev, &d_token_taps, &token_taps);
            let cur = Floats::first(&d_cur, batch * channels);
            let out = Floats::first(&d_out, batch * channels);
            at.sconv_fixed(cur, ring(&ring_fixed), Floats::first(&d_taps, channels * n), out, n, pos, batch).unwrap();
            if batch > 1 {
                at.ring_store(cur, ring(&ring_fixed), n, pos, batch).unwrap();
            }
            let got_fixed = download(&dev, &d_out, batch * channels);
            at.sconv_dynamic(
                cur,
                ring(&ring_dynamic),
                Floats::first(&d_taps, channels * n),
                Floats::first(&d_token_taps, batch * heads * n),
                out,
                n,
                heads,
                pos,
                batch,
            )
            .unwrap();
            if batch > 1 {
                at.ring_store(cur, ring(&ring_dynamic), n, pos, batch).unwrap();
            }
            let got_dynamic = download(&dev, &d_out, batch * channels);
            for b in 0..right {
                let token = &current[b * channels..(b + 1) * channels];
                let mut want = vec![0.0f32; channels];
                sconv::fixed(&recent_fixed, token, &fixed_taps, &mut want);
                let what = format!("round {round}, token {} ({right} true, {wrong} wrong)", pos + b);
                close(
                    &format!("sconv_fixed, {what}"),
                    &got_fixed[b * channels..(b + 1) * channels],
                    &want,
                    |_| 8.0,
                    4.0,
                );
                remember(&mut recent_fixed, token);
                let taps = &token_taps[b * heads * n..(b + 1) * heads * n];
                sconv::dynamic(&recent_dynamic, token, &fixed_taps, taps, heads, &mut want);
                close(
                    &format!("sconv_dynamic, {what}"),
                    &got_dynamic[b * channels..(b + 1) * channels],
                    &want,
                    |_| 8.0,
                    4.0,
                );
                remember(&mut recent_dynamic, token);
            }
            // The wrong tokens are dropped by going on from where the true ones ended.
            pos += right;
        }
    }
}

/// Runs `tokens` tokens through attention with a history of `cap` rows (`history` is the
/// rows and the window) on the device, in
/// batches of the sizes in `batches` (taken in turn), and compares every output with
/// `sinkattn::attend` over the tokens a window of `window` shows that token. With `tiles` the
/// scores and the weighted sums are the tensor cores' kernels, otherwise the ordinary ones.
#[allow(clippy::too_many_arguments)]
/// The FP16 nearest to a float, as the kernel takes it: ties to even, and a value past the
/// largest FP16 taken as the largest.
fn f16_near(x: f32) -> f32 {
    if x.is_nan() {
        return f32::NAN;
    }
    dluth_core::f16_to_f32(dluth_core::f32_to_f16(x.clamp(-65504.0, 65504.0)))
}

/// What the fused kernel's operands hold: a float as the two FP16 values that add up to it,
/// the nearest and the nearest to what it left over.
fn to_pieces(values: &[f32]) -> Vec<f32> {
    values
        .iter()
        .map(|&x| {
            let hi = f16_near(x);
            hi + f16_near(x - hi)
        })
        .collect()
}

/// Four planes of `cap` tokens of `kv_heads` heads of `stride` shorts: the two pieces of a
/// history's keys, then the two of its values.
fn planes(dev: &CudaDevice, dim: usize, kv_heads: usize, cap: usize) -> (Buffer, Buffer, Buffer, Buffer, usize) {
    let stride = piece_stride(dim);
    let n = cap * kv_heads * stride;
    let alloc = |n: usize| dev.alloc(n.max(1) * 2).unwrap();
    (alloc(n), alloc(n), alloc(n), alloc(n), stride)
}

/// The `Pieces` a history's planes hold, after `split_rows` has written them.
fn pieces(planes: &(Buffer, Buffer, Buffer, Buffer, usize), kv_heads: usize, cap: usize) -> Pieces<'_> {
    let (k_hi, k_lo, v_hi, v_lo, stride) = planes;
    let n = cap * kv_heads * stride;
    Pieces {
        k_hi: Shorts::first(k_hi, n),
        k_lo: Shorts::first(k_lo, n),
        v_hi: Shorts::first(v_hi, n),
        v_lo: Shorts::first(v_lo, n),
        stride: *stride,
    }
}

/// The first `len` shorts of a buffer, with the buffer's own lifetime.
fn shorts(b: &Buffer, len: usize) -> Shorts<'_> {
    Shorts::first(b, len)
}

/// The pieces of a whole history, split from the history's own float rows at their rows.
fn split_history(
    at: &Attention,
    planes: &(Buffer, Buffer, Buffer, Buffer, usize),
    keys: Floats,
    values: Floats,
    dim: usize,
    kv_heads: usize,
    cap: usize,
) {
    let stride = planes.4;
    let n = cap * kv_heads * stride;
    at.split_rows(keys, shorts(&planes.0, n), shorts(&planes.1, n), dim, kv_heads, stride, cap, 0, cap).unwrap();
    at.split_rows(values, shorts(&planes.2, n), shorts(&planes.3, n), dim, kv_heads, stride, cap, 0, cap).unwrap();
}

#[allow(clippy::too_many_arguments)]
fn attend_case(
    dev: &CudaDevice,
    at: &Attention,
    shape: Heads,
    relative: (usize, usize),
    history: (usize, Option<usize>),
    tokens: usize,
    batches: &[usize],
    tiles: bool,
) {
    let (rel_dim, reach) = relative;
    let (cap, window) = history;
    let Heads { heads, kv_heads, dim } = shape;
    let width = kv_heads * dim;
    let mut rng = Lcg((heads * 131 + cap * 7 + reach) as u64);
    let table = rng.vec(rel_dim * reach, 0.8);
    let d_table = upload(dev, &table);
    // Histories full of something else: a row not yet written must never be read.
    let (d_keys, d_values) = (upload(dev, &vec![7.0f32; cap * width]), upload(dev, &vec![7.0f32; cap * width]));
    let bmax = *batches.iter().max().expect("at least one batch");
    let alloc = |floats: usize| dev.alloc(floats.max(1) * 4).unwrap();
    let (d_new_keys, d_new_values) = (alloc(bmax * width), alloc(bmax * width));
    let (d_q, d_rel, d_sinks, d_out) =
        (alloc(bmax * heads * dim), alloc(bmax * heads * rel_dim), alloc(bmax * heads), alloc(bmax * heads * dim));
    // One run per query per head, at most its window and one more, for the widest batch.
    let d_weights = alloc(bmax * heads * (cap + 1));
    // The table is the same for every call of the case, and the fused kernel rounds it once.
    let rtable = if tiles { to_pieces(&table) } else { table.clone() };
    let planes = planes(dev, dim, kv_heads, cap);
    let (mut all_keys, mut all_values): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
    let (mut pos, mut turn) = (0, 0);
    while pos < tokens {
        let batch = batches[turn % batches.len()].min(tokens - pos);
        turn += 1;
        let (keys, values) = (rng.vec(batch * width, 1.0), rng.vec(batch * width, 2.0));
        let q = rng.vec(batch * heads * dim, 1.5);
        let (rel, sinks) = (rng.vec(batch * heads * rel_dim, 1.0), rng.vec(batch * heads, 3.0));
        put(dev, &d_new_keys, &keys);
        put(dev, &d_new_values, &values);
        put(dev, &d_q, &q);
        put(dev, &d_rel, &rel);
        put(dev, &d_sinks, &sinks);
        all_keys.extend_from_slice(&keys);
        all_values.extend_from_slice(&values);
        let (keys_at, values_at) = (Floats::first(&d_keys, cap * width), Floats::first(&d_values, cap * width));
        // The batch's keys and values go to rows pos % cap onwards, as the model does it.
        at.store_rows(Floats::first(&d_new_keys, batch * width), keys_at, width, cap, pos, batch).unwrap();
        at.store_rows(Floats::first(&d_new_values, batch * width), values_at, width, cap, pos, batch).unwrap();
        // The fused path streams the same rows as two FP16 pieces, split once for the batch.
        if tiles {
            let stride = planes.4;
            let n = cap * kv_heads * stride;
            at.split_rows(
                Floats::first(&d_new_keys, batch * width),
                shorts(&planes.0, n),
                shorts(&planes.1, n),
                dim,
                kv_heads,
                stride,
                cap,
                pos,
                batch,
            )
            .unwrap();
            at.split_rows(
                Floats::first(&d_new_values, batch * width),
                shorts(&planes.2, n),
                shorts(&planes.3, n),
                dim,
                kv_heads,
                stride,
                cap,
                pos,
                batch,
            )
            .unwrap();
        }
        let history =
            History { keys: keys_at, values: values_at, cap, pieces: tiles.then(|| pieces(&planes, kv_heads, cap)) };
        let scratch = heads * Attention::attend_scratch(pos, window, batch);

        let out = Floats::first(&d_out, batch * heads * dim);
        let relative = Relative {
            rel: Floats::first(&d_rel, batch * heads * rel_dim),
            table: Floats::first(&d_table, rel_dim * reach),
            rel_dim,
            reach,
        };
        let (sinks_at, weights) = (Floats::first(&d_sinks, batch * heads), Floats::first(&d_weights, scratch));
        let q_at = Floats::first(&d_q, batch * heads * dim);
        if tiles {
            at.attend_tiles(shape, q_at, history, relative, sinks_at, out, pos, window, batch).unwrap();
        } else {
            at.attend(shape, q_at, history, relative, sinks_at, weights, out, pos, window, batch).unwrap();
        }
        let got = download(dev, &d_out, batch * heads * dim);

        // The fused kernel takes each operand as two FP16 pieces. The reference gets the
        // same values, so what is left between them is the order of the additions and the
        // rounding of each weight the sums are made of.
        let (rq, rrel) = if tiles { (to_pieces(&q), to_pieces(&rel)) } else { (q, rel) };
        for b in 0..batch {
            // The reference: the tokens this one sees, oldest first, and each head's bias by
            // distance. A later token of the batch is not among them.
            let at_pos = pos + b;
            let seen = window.map_or(at_pos + 1, |w| (at_pos + 1).min(w));
            let first = at_pos + 1 - seen;
            let raw_keys = &all_keys[first * width..(at_pos + 1) * width];
            let raw_values = &all_values[first * width..(at_pos + 1) * width];
            let (hkeys, hvalues) = if tiles {
                (to_pieces(raw_keys), to_pieces(raw_values))
            } else {
                (raw_keys.to_vec(), raw_values.to_vec())
            };
            let near = seen.min(reach);
            let mut bias = vec![0.0f32; heads * seen];
            let mut profile = vec![0.0f32; near];
            let my_rel = &rrel[b * heads * rel_dim..(b + 1) * heads * rel_dim];
            for (head, row) in my_rel.chunks_exact(rel_dim).zip(bias.chunks_exact_mut(seen)) {
                sinkattn::distance_profile(head, &rtable, reach, &mut profile);
                for (distance, &p) in profile.iter().enumerate() {
                    row[seen - 1 - distance] = p;
                }
            }
            let mut want = vec![0.0f32; heads * dim];
            sinkattn::attend(
                sinkattn::Query {
                    q: &rq[b * heads * dim..(b + 1) * heads * dim],
                    keys: &hkeys,
                    values: &hvalues,
                    bias: &bias,
                    sinks: &sinks[b * heads..(b + 1) * heads],
                    heads,
                    kv_heads,
                    head_dim: dim,
                    positions: seen,
                },
                &mut want,
            );
            // Weights sum to at most 1 and values are below 2 in size. The softmax's sum is
            // added in a different order on the device, which moves every weight by a few
            // roundings of 1; the scores feeding it are sums of `dim` products of size about
            // 1, and the relative-position term is `rel_dim` more. The fused path takes each
            // operand as two FP16 pieces, which count to about 22 bits, so what is left
            // beyond the order of the additions is under a few of those roundings of the
            // largest term.
            let order = 64.0 * (dim as f32) * f32::EPSILON;
            let bound = if tiles { order + 8.0 * 2f32.powi(-22) } else { order };
            for i in 0..want.len() {
                let g = got[b * heads * dim + i];
                assert!(
                    (g - want[i]).abs() <= bound,
                    "{heads} heads, cap {cap}, window {window:?}, reach {reach}, token {at_pos} of a batch of {batch}: element {i}: {g} vs {} (bound {bound})",
                    want[i]
                );
            }
        }
        pos += batch;
    }
}

#[test]
fn attention_matches_the_cpu_with_and_without_a_window() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let shape = Heads { heads: 6, kv_heads: 2, dim: 8 };
    let mixed = [1usize, 3, 1, MAX_BATCH, 2, 5];
    // Every case twice: the kernels that take the inputs as they are, and the fused kernel
    // for the whole sweep, at the bounds their operand rounding allows. Only the fused path
    // takes more than sixteen queries at once, so its wider cases are below.
    for tiles in [false, true] {
        // A layer that sees everything: the history is as long as the sequence. Reach shorter
        // than the sequence, so far tokens get no relative-position term; and longer. One token
        // at a time, and in batches.
        for batches in [&[1usize][..], &mixed[..]] {
            attend_case(&dev, &at, shape, (4, 5), (32, None), 20, batches, tiles);
            attend_case(&dev, &at, shape, (4, 40), (20, None), 20, batches, tiles);
        }
        // A layer with a window of 7 and exactly 7 rows: one token at a time, the history wraps
        // around three times over.
        attend_case(&dev, &at, shape, (4, 7), (7, Some(7)), 23, &[1], tiles);
        // The same window in batches of up to 4 needs 3 more rows; the batches wrap around the
        // end of the history, and the first token of each still sees rows the batch did not take.
        attend_case(&dev, &at, shape, (4, 7), (10, Some(7)), 41, &[4, 1, 3, 4, 2], tiles);
        attend_case(&dev, &at, shape, (4, 7), (7 + MAX_BATCH - 1, Some(7)), 80, &[MAX_BATCH, 5, MAX_BATCH], tiles);
        // One head, one position of history: every token sees only itself.
        attend_case(&dev, &at, Heads { heads: 1, kv_heads: 1, dim: 4 }, (2, 3), (1, Some(1)), 4, &[1], tiles);
        // The real shape of a head, at a few hundred tokens, in batches.
        attend_case(
            &dev,
            &at,
            Heads { heads: 24, kv_heads: 8, dim: 128 },
            (16, 1024),
            (300, None),
            300,
            &[MAX_BATCH, 1, 7, 8],
            tiles,
        );
        // A head of two tiles with four columns in the last: only the trailing tile is partial.
        attend_case(
            &dev,
            &at,
            Heads { heads: 4, kv_heads: 2, dim: 20 },
            (4, 6),
            (23, Some(8)),
            30,
            &[3, MAX_BATCH, 1],
            tiles,
        );
    }
    // Sweeps wider than one launch used to take, against the same reference: a sweep of 17
    // and then the rest; one past the first tile of queries; a window whose history is
    // `window + batch - 1`; a reach longer than the view; a relative-position vector wider
    // than one tile of 16 rows; and a head whose columns are not a whole tile.
    {
        let tiles = true;
        attend_case(
            &dev,
            &at,
            Heads { heads: 24, kv_heads: 8, dim: 128 },
            (16, 1024),
            (300, None),
            300,
            &[40, 120],
            tiles,
        );
        attend_case(&dev, &at, shape, (4, 5), (48, None), 20, &[17, 64], tiles);
        attend_case(&dev, &at, shape, (4, 5), (7 + 64 - 1, Some(7)), 40, &[65], tiles);
        attend_case(&dev, &at, shape, (4, 7), (8 + 64 - 1, Some(8)), 45, &[64, 1, 9], tiles);
        attend_case(&dev, &at, shape, (4, 1024), (8 + 64 - 1, Some(8)), 45, &[64], tiles);
        attend_case(&dev, &at, shape, (17, 5), (48, None), 20, &[17], tiles);
        attend_case(
            &dev,
            &at,
            Heads { heads: 4, kv_heads: 2, dim: 20 },
            (4, 6),
            (8 + 40 - 1, Some(8)),
            30,
            &[40],
            tiles,
        );
        // The widest batch the device takes, in one sweep.
        attend_case(
            &dev,
            &at,
            Heads { heads: 2, kv_heads: 1, dim: 8 },
            (4, 5),
            (MAX_CONV_BATCH, None),
            1024,
            &[MAX_CONV_BATCH],
            tiles,
        );
    }
}

/// A call that `attend` makes, with one thing wrong at a time: the two paths must refuse
/// the wrong inputs, and the sweep must take the wide batches it exists for.
#[test]
fn the_tiled_attention_refuses_what_the_ordinary_one_refuses() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let heads = Heads { heads: 6, kv_heads: 2, dim: 8 };
    let (cap, width) = (32, 2 * 8);
    let (d_keys, d_values) = (upload(&dev, &vec![0.0f32; cap * width]), upload(&dev, &vec![0.0f32; cap * width]));
    let (d_q, d_rel) =
        (upload(&dev, &vec![0.0f32; MAX_CONV_BATCH * 6 * 8]), upload(&dev, &vec![0.0f32; MAX_CONV_BATCH * 6 * 4]));
    let (d_table, d_sinks) = (upload(&dev, &[0.0f32; 4 * 5]), upload(&dev, &vec![0.0f32; MAX_CONV_BATCH * 6]));
    // Only the ordinary path writes the weights, and only it is held to sixteen queries.
    let d_weights = upload(&dev, &vec![0.0f32; MAX_BATCH * 6 * (cap + 1)]);
    let d_out = upload(&dev, &vec![0.0f32; MAX_CONV_BATCH * 6 * 8]);
    let p = planes(&dev, 8, 2, cap);
    split_history(&at, &p, Floats::first(&d_keys, cap * width), Floats::first(&d_values, cap * width), 8, 2, cap);
    let call = |h: Heads, pos: usize, window: Option<usize>, batch: usize, rel_dim: usize, tiles: bool| {
        let shape = h;
        let history = History {
            keys: Floats::first(&d_keys, cap * width),
            values: Floats::first(&d_values, cap * width),
            cap,
            pieces: Some(pieces(&p, 2, cap)),
        };
        let relative = Relative {
            rel: Floats::first(&d_rel, batch * h.heads * rel_dim),
            table: Floats::first(&d_table, rel_dim * 5),
            rel_dim,
            reach: 5,
        };
        let (sinks, out) = (Floats::first(&d_sinks, batch * h.heads), Floats::first(&d_out, batch * h.heads * h.dim));
        let q = Floats::first(&d_q, batch * h.heads * h.dim);
        if tiles {
            at.attend_tiles(shape, q, history, relative, sinks, out, pos, window, batch)
        } else {
            let scratch = h.heads * Attention::attend_scratch(pos, window, batch);
            at.attend(shape, q, history, relative, sinks, Floats::first(&d_weights, scratch), out, pos, window, batch)
        }
    };
    // (shape, position, window, batch, relative columns, what is wrong, whether the sweep
    // refuses it too)
    type Call = (Heads, usize, Option<usize>, usize, usize, &'static str, bool);
    let bad: [Call; 7] = [
        (heads, 0, None, 0, 4, "a batch of 0", true),
        (heads, 0, None, MAX_CONV_BATCH + 1, 4, "a batch of 1,025", true),
        (heads, 0, Some(0), 1, 4, "a window of 0", true),
        (Heads { heads: 3, kv_heads: 2, dim: 8 }, 0, None, 1, 4, "3 heads over 2", true),
        (heads, cap, None, 1, 4, "a position past the history", true),
        (heads, 0, None, 1, 0, "a relative table of no columns", true),
        // The sweep is what a batch of more than sixteen exists for: the ordinary path
        // refuses it, and the sweep takes it.
        (heads, 0, None, MAX_BATCH + 1, 4, "a batch of 17", false),
    ];
    for (h, pos, window, batch, rel_dim, what, sweep) in bad {
        assert!(call(h, pos, window, batch, rel_dim, false).is_err(), "{what} taken");
        if sweep {
            assert!(call(h, pos, window, batch, rel_dim, true).is_err(), "{what} taken by the sweep");
        } else {
            let r = call(h, pos, window, batch, rel_dim, true);
            assert!(r.is_ok(), "{what} refused by the sweep: {r:?}");
        }
    }
    // And a batch of one at the first position of a long history is taken.
    assert!(call(heads, 0, Some(4), 1, 4, false).is_ok());
    assert!(call(heads, 0, Some(4), 1, 4, true).is_ok());
    dev.synchronize().unwrap();
}

/// The fused kernel takes a head of `FLASH_DIM` columns and a relative-position vector of
/// `FLASH_REL` elements; past either it refuses rather than truncating. `ops.rs` tests that
/// `wide` keeps such a model off the sweep path altogether.
#[test]
fn a_head_or_a_relative_vector_wider_than_the_fused_kernel_takes_is_refused() {
    use dluth_cuda::attention::{FLASH_DIM, FLASH_REL};
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let try_both = |dim: usize, rel_dim: usize| {
        let (heads, batch, cap) = (1usize, 2usize, 32usize);
        let width = dim;
        let d_keys = upload(&dev, &vec![0.0f32; cap * width]);
        let d_values = upload(&dev, &vec![0.0f32; cap * width]);
        let d_q = upload(&dev, &vec![0.0f32; batch * heads * dim]);
        let d_rel = upload(&dev, &vec![0.0f32; batch * heads * rel_dim]);
        let d_table = upload(&dev, &vec![0.0f32; rel_dim * 5]);
        let d_sinks = upload(&dev, &vec![0.0f32; batch * heads]);
        let d_out = upload(&dev, &vec![0.0f32; batch * heads * dim]);
        let p = planes(&dev, dim, 1, cap);
        split_history(&at, &p, Floats::first(&d_keys, cap * width), Floats::first(&d_values, cap * width), dim, 1, cap);
        at.attend_tiles(
            Heads { heads, kv_heads: 1, dim },
            Floats::first(&d_q, batch * heads * dim),
            History {
                keys: Floats::first(&d_keys, cap * width),
                values: Floats::first(&d_values, cap * width),
                cap,
                pieces: Some(pieces(&p, 1, cap)),
            },
            Relative {
                rel: Floats::first(&d_rel, batch * heads * rel_dim),
                table: Floats::first(&d_table, rel_dim * 5),
                rel_dim,
                reach: 5,
            },
            Floats::first(&d_sinks, batch * heads),
            Floats::first(&d_out, batch * heads * dim),
            0,
            None,
            batch,
        )
    };
    // At the limits it is taken.
    assert!(try_both(FLASH_DIM, FLASH_REL).is_ok());
    let e = try_both(FLASH_DIM + 1, 4).unwrap_err();
    assert!(matches!(e, CudaError::Refused(_)) && e.to_string().contains("at most 128"), "{e}");
    let e = try_both(8, FLASH_REL + 1).unwrap_err();
    assert!(matches!(e, CudaError::Refused(_)) && e.to_string().contains("at most 32"), "{e}");
}

/// The pieces the fused kernel streams must start each run on a 16-byte boundary and keep a
/// stride a 32-bit row index holds: either is refused before a launch.
#[test]
fn a_piece_run_the_copies_cannot_take_is_refused() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let (heads, kv_heads, dim, cap, batch) = (1usize, 1usize, 8usize, 4usize, 1usize);
    let width = kv_heads * dim;
    let n = cap * kv_heads * piece_stride(dim);
    let d_q = upload(&dev, &vec![0.0f32; batch * heads * dim]);
    let d_keys = upload(&dev, &vec![0.0f32; cap * width]);
    let d_values = upload(&dev, &vec![0.0f32; cap * width]);
    let d_rel = upload(&dev, &vec![0.0f32; batch * heads]);
    let d_table = upload(&dev, &[0.0f32]);
    let d_sinks = upload(&dev, &vec![0.0f32; batch * heads]);
    let d_out = upload(&dev, &vec![0.0f32; batch * heads * dim]);
    // Each piece in a buffer of its own, so nothing but what this test sets can make two
    // runs touch; a buffer has one short more than the run so `at: 1` is inside it.
    let plane = || dev.alloc((n + 1) * 2).unwrap();
    let (k_hi, k_lo, v_hi, v_lo) = (plane(), plane(), plane(), plane());
    let take = |pieces: Pieces| {
        at.attend_tiles(
            Heads { heads, kv_heads, dim },
            Floats::first(&d_q, batch * heads * dim),
            History {
                keys: Floats::first(&d_keys, cap * width),
                values: Floats::first(&d_values, cap * width),
                cap,
                pieces: Some(pieces),
            },
            Relative {
                rel: Floats::first(&d_rel, batch * heads),
                table: Floats::first(&d_table, 1),
                rel_dim: 1,
                reach: 1,
            },
            Floats::first(&d_sinks, batch * heads),
            Floats::first(&d_out, batch * heads * dim),
            0,
            None,
            batch,
        )
    };
    let good = Pieces {
        k_hi: Shorts { buffer: &k_hi, at: 0, len: n },
        k_lo: Shorts { buffer: &k_lo, at: 0, len: n },
        v_hi: Shorts { buffer: &v_hi, at: 0, len: n },
        v_lo: Shorts { buffer: &v_lo, at: 0, len: n },
        stride: piece_stride(dim),
    };
    if let Err(e) = take(good) {
        panic!("a run on a 16-byte boundary was refused: {e}");
    }
    // One short into its buffer is two bytes: not the start of a 16-byte chunk.
    let misaligned = Pieces { k_hi: Shorts { buffer: &k_hi, at: 1, len: n }, ..good };
    let e = take(misaligned).unwrap_err();
    assert!(matches!(e, CudaError::Refused(_)) && e.to_string().contains("16-byte"), "{e}");
    // A stride past 1 << 23 is past what the kernel's 32-bit row index holds.
    let wide = Pieces { stride: (1 << 23) + 8, ..good };
    let e = take(wide).unwrap_err();
    assert!(matches!(e, CudaError::Refused(_)) && e.to_string().contains("piece stride"), "{e}");
}

/// A tile whose scores are far above every earlier tile's forces the online softmax to
/// rescale the sums it has already made: without the rescale the early tiles keep a weight
/// the new maximum has taken away.
#[test]
fn a_late_tile_that_raises_the_maximum_rescales_the_sums() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let (heads, kv_heads, dim, cap, batch) = (1usize, 1usize, 4usize, 64usize, 40usize);
    let width = kv_heads * dim;
    // Every query is the same: one in the first column. Keys below 32 score -5 and the rest
    // +20, so a query past 32 meets a tile that raises its maximum by 25.
    let q = [1.0f32, 0.0, 0.0, 0.0].repeat(batch);
    let mut keys = vec![0.0f32; batch * width];
    let mut values = vec![0.0f32; batch * width];
    for j in 0..batch {
        keys[j * width] = if j < 32 { -10.0 } else { 40.0 };
        values[j * width] = 1.0 + j as f32;
    }
    let (d_new_keys, d_new_values) = (upload(&dev, &keys), upload(&dev, &values));
    let d_keys = upload(&dev, &vec![0.0f32; cap * width]);
    let d_values = upload(&dev, &vec![0.0f32; cap * width]);
    at.store_rows(Floats::first(&d_new_keys, batch * width), Floats::first(&d_keys, cap * width), width, cap, 0, batch)
        .unwrap();
    at.store_rows(
        Floats::first(&d_new_values, batch * width),
        Floats::first(&d_values, cap * width),
        width,
        cap,
        0,
        batch,
    )
    .unwrap();
    let d_q = upload(&dev, &q);
    let d_rel = upload(&dev, &vec![0.0f32; batch]);
    let d_table = upload(&dev, &[0.0f32]);
    let d_sinks = upload(&dev, &vec![-1e30f32; batch]);
    let d_out = upload(&dev, &vec![0.0f32; batch * heads * dim]);
    let p = planes(&dev, dim, kv_heads, cap);
    split_history(
        &at,
        &p,
        Floats::first(&d_keys, cap * width),
        Floats::first(&d_values, cap * width),
        dim,
        kv_heads,
        cap,
    );
    let history = History {
        keys: Floats::first(&d_keys, cap * width),
        values: Floats::first(&d_values, cap * width),
        cap,
        pieces: Some(pieces(&p, 1, cap)),
    };
    let relative =
        Relative { rel: Floats::first(&d_rel, batch), table: Floats::first(&d_table, 1), rel_dim: 1, reach: 1 };
    at.attend_tiles(
        Heads { heads, kv_heads, dim },
        Floats::first(&d_q, batch * heads * dim),
        history,
        relative,
        Floats::first(&d_sinks, batch),
        Floats::first(&d_out, batch * heads * dim),
        0,
        None,
        batch,
    )
    .unwrap();
    let got = download(&dev, &d_out, batch * heads * dim);
    let (rq, rkeys, rvalues) = (to_pieces(&q), to_pieces(&keys), to_pieces(&values));
    let mut want = vec![0.0f32; heads * dim];
    for b in 0..batch {
        sinkattn::attend(
            sinkattn::Query {
                q: &rq[b * dim..(b + 1) * dim],
                keys: &rkeys[..(b + 1) * width],
                values: &rvalues[..(b + 1) * width],
                bias: &vec![0.0f32; b + 1],
                sinks: &[-1e30f32],
                heads,
                kv_heads,
                head_dim: dim,
                positions: b + 1,
            },
            &mut want,
        );
        let bound = 64.0 * (dim as f32) * f32::EPSILON + 8.0 * 2f32.powi(-22);
        for i in 0..want.len() {
            let g = got[b * dim + i];
            assert!((g - want[i]).abs() <= bound, "query {b}, element {i}: {g} vs {} (bound {bound})", want[i]);
        }
    }
}

/// A key is masked where the query's view does not reach it, and a query's first tiles can be
/// masked throughout. A sink of `-INFINITY` leaves such a tile with no maximum at all: it must
/// add nothing, rather than a weight of one per masked key.
#[test]
fn a_masked_tile_behind_a_sink_of_minus_infinity_adds_nothing() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    // A window of 8 with a batch of 41: every query from the 24th on meets a whole tile of
    // 16 keys older than its view before it meets its own.
    let (heads, kv_heads, dim, cap, batch) = (1usize, 1usize, 4usize, 64usize, 41usize);
    let width = kv_heads * dim;
    let q = [1.0f32, 0.0, 0.0, 0.0].repeat(batch);
    let keys = vec![0.0f32; batch * width];
    let mut values = vec![0.0f32; batch * width];
    for j in 0..batch {
        values[j * width] = 1.0 + 0.01 * j as f32;
    }
    let (d_new_keys, d_new_values) = (upload(&dev, &keys), upload(&dev, &values));
    let d_keys = upload(&dev, &vec![0.0f32; cap * width]);
    let d_values = upload(&dev, &vec![0.0f32; cap * width]);
    let keys_at = Floats::first(&d_keys, cap * width);
    let values_at = Floats::first(&d_values, cap * width);
    at.store_rows(Floats::first(&d_new_keys, batch * width), keys_at, width, cap, 0, batch).unwrap();
    at.store_rows(Floats::first(&d_new_values, batch * width), values_at, width, cap, 0, batch).unwrap();
    let d_q = upload(&dev, &q);
    let d_rel = upload(&dev, &vec![0.0f32; batch * heads]);
    let d_table = upload(&dev, &[0.0f32]);
    let d_sinks = upload(&dev, &vec![f32::NEG_INFINITY; batch * heads]);
    let d_out = upload(&dev, &vec![0.0f32; batch * heads * dim]);
    let p = planes(&dev, dim, kv_heads, cap);
    let n = cap * kv_heads * piece_stride(dim);
    // The rows of the batch, from the start of the history's buffers: `split_rows` takes
    // `batch` rows, not the whole history.
    let (key_rows, value_rows) = (Floats::first(&d_keys, batch * width), Floats::first(&d_values, batch * width));
    at.split_rows(key_rows, shorts(&p.0, n), shorts(&p.1, n), dim, kv_heads, piece_stride(dim), cap, 0, batch).unwrap();
    at.split_rows(value_rows, shorts(&p.2, n), shorts(&p.3, n), dim, kv_heads, piece_stride(dim), cap, 0, batch)
        .unwrap();
    at.attend_tiles(
        Heads { heads, kv_heads, dim },
        Floats::first(&d_q, batch * heads * dim),
        History { keys: keys_at, values: values_at, cap, pieces: Some(pieces(&p, kv_heads, cap)) },
        Relative { rel: Floats::first(&d_rel, batch * heads), table: Floats::first(&d_table, 1), rel_dim: 1, reach: 1 },
        Floats::first(&d_sinks, batch * heads),
        Floats::first(&d_out, batch * heads * dim),
        0,
        Some(8),
        batch,
    )
    .unwrap();
    let got = download(&dev, &d_out, batch * heads * dim);
    let (rq, rkeys, rvalues) = (to_pieces(&q), to_pieces(&keys), to_pieces(&values));
    let mut want = vec![0.0f32; heads * dim];
    for b in 0..batch {
        let seen = (b + 1).min(8);
        let first = b + 1 - seen;
        sinkattn::attend(
            sinkattn::Query {
                q: &rq[b * dim..(b + 1) * dim],
                keys: &rkeys[first * width..(b + 1) * width],
                values: &rvalues[first * width..(b + 1) * width],
                bias: &vec![0.0f32; seen],
                sinks: &[f32::NEG_INFINITY],
                heads,
                kv_heads,
                head_dim: dim,
                positions: seen,
            },
            &mut want,
        );
        let bound = 64.0 * (dim as f32) * f32::EPSILON + 8.0 * 2f32.powi(-22);
        for i in 0..want.len() {
            let g = got[b * dim + i];
            assert!((g - want[i]).abs() <= bound, "query {b}, element {i}: {g} vs {} (bound {bound})", want[i]);
        }
    }
}

/// A sink that is not a number is a number the softmax cannot take: it stays one, as it does
/// in the kernel that takes the inputs as they are and in the reference.
#[test]
fn a_sink_that_is_not_a_number_stays_one() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let (heads, kv_heads, dim, cap, batch) = (1usize, 1usize, 4usize, 4usize, 2usize);
    let width = kv_heads * dim;
    let d_keys = upload(&dev, &vec![0.5f32; cap * width]);
    let d_values = upload(&dev, &vec![1.0f32; cap * width]);
    let d_q = upload(&dev, &vec![1.0f32; batch * heads * dim]);
    let d_rel = upload(&dev, &vec![0.0f32; batch * heads]);
    let d_table = upload(&dev, &[0.0f32]);
    let d_sinks = upload(&dev, &vec![f32::NAN; batch * heads]);
    let d_out = upload(&dev, &vec![0.0f32; batch * heads * dim]);
    let p = planes(&dev, dim, kv_heads, cap);
    split_history(
        &at,
        &p,
        Floats::first(&d_keys, cap * width),
        Floats::first(&d_values, cap * width),
        dim,
        kv_heads,
        cap,
    );
    at.attend_tiles(
        Heads { heads, kv_heads, dim },
        Floats::first(&d_q, batch * heads * dim),
        History {
            keys: Floats::first(&d_keys, cap * width),
            values: Floats::first(&d_values, cap * width),
            cap,
            pieces: Some(pieces(&p, kv_heads, cap)),
        },
        Relative { rel: Floats::first(&d_rel, batch * heads), table: Floats::first(&d_table, 1), rel_dim: 1, reach: 1 },
        Floats::first(&d_sinks, batch * heads),
        Floats::first(&d_out, batch * heads * dim),
        0,
        None,
        batch,
    )
    .unwrap();
    let got = download(&dev, &d_out, batch * heads * dim);
    assert!(got.iter().all(|v| v.is_nan()), "a sink that is not a number gave {got:?}");
}

#[test]
fn softmax_over_runs_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let mut rng = Lcg(9);
    for (runs, count) in [(1, 2), (3, 17), (5, 700)] {
        let x = rng.vec(runs * count, 6.0);
        let dx = upload(&dev, &x);
        at.softmax_runs(Floats::first(&dx, runs * count), runs, count).unwrap();
        let got = download(&dev, &dx, runs * count);
        let mut want = x.clone();
        want.chunks_exact_mut(count).for_each(cpu::softmax_inplace);
        // The sum is added in another order: a few roundings of 1 on every weight.
        close("softmax_runs", &got, &want, |_| 1.0, 16.0);
    }
}

#[test]
fn the_output_gate_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let mut rng = Lcg(5);
    let n = 3073;
    let (x, gate) = (rng.vec(n, 4.0), rng.vec(n, 30.0));
    let (dx, dg) = (upload(&dev, &x), upload(&dev, &gate));
    at.sigmoid_mul(Floats::first(&dx, n), Floats::first(&dg, n)).unwrap();
    let got = download(&dev, &dx, n);
    let want: Vec<f32> = x.iter().zip(&gate).map(|(x, g)| x * cpu::sigmoid(*g)).collect();
    close("sigmoid_mul", &got, &want, |i| want[i].abs(), 8.0);
}

/// A convolution and `ring_store` take a whole sweep of the model's widest size, and not one
/// token more: the batch limit is `MAX_CONV_BATCH`, and the ring's slots are what the model
/// allocates for it.
#[test]
fn a_convolution_takes_a_whole_sweep_and_no_more() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let largest = MAX_CONV_BATCH;
    let f = Floats::first;
    let (d_in, d_out) = (dev.alloc((largest + 1) * 4).unwrap(), dev.alloc((largest + 1) * 4).unwrap());
    let (d_ring, d_taps) = (dev.alloc(4 * 4).unwrap(), dev.alloc(4 * 4).unwrap());
    // One channel, four taps: a ring of four slots is enough for a batch of any size.
    let run = |batch| at.sconv_fixed(f(&d_in, batch), f(&d_ring, 4), f(&d_taps, 4), f(&d_out, batch), 4, 0, batch);
    run(largest).unwrap();
    assert!(matches!(run(largest + 1), Err(CudaError::Refused(_))), "a batch past the widest sweep was taken");
    let store = |batch| at.ring_store(f(&d_in, batch), f(&d_ring, 4), 4, 0, batch);
    store(largest).unwrap();
    assert!(matches!(store(largest + 1), Err(CudaError::Refused(_))), "a batch past the widest sweep was stored");
    dev.synchronize().unwrap();
}

#[test]
fn requests_that_would_leave_the_buffers_are_refused() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    let a = dev.alloc(64 * 4).unwrap();
    let b = dev.alloc(64 * 4).unwrap();
    let c = dev.alloc(1024 * 4).unwrap();
    let f = Floats::first;
    let refused = |what: &str, r: Result<(), CudaError>| {
        assert!(matches!(r, Err(CudaError::Refused(_))), "{what} was not refused")
    };

    refused("more heads than the buffer holds", at.head_scale_clip(f(&a, 80), None, 10, 8, 1.0, Late::none()));
    refused(
        "a run that starts past its buffer",
        at.head_scale_clip(Floats { buffer: &a, at: 60, len: 8 }, None, 1, 8, 1.0, Late::none()),
    );
    refused("a clip of zero", at.head_scale_clip(f(&a, 64), None, 8, 8, 0.0, Late::none()));
    refused("a clip that is not a number", at.head_scale_clip(f(&a, 64), None, 8, 8, f32::NAN, Late::none()));
    refused("a scale that is the vectors", at.head_scale_clip(f(&a, 64), Some(f(&a, 64)), 8, 8, 1.0, Late::none()));
    refused("normalizing in place", at.head_rmsnorm_plain(f(&a, 64), f(&a, 64), 8, 8, 1e-6));
    refused("a negative eps", at.head_rmsnorm_plain(f(&a, 64), f(&b, 64), 8, 8, -1.0));

    refused("a ring too short for the taps", at.sconv_fixed(f(&a, 16), f(&b, 32), f(&c, 64), f(&c, 16), 4, 0, 1));
    refused(
        "taps too few",
        at.sconv_fixed(f(&a, 16), f(&b, 48), f(&c, 48), Floats { buffer: &c, at: 100, len: 16 }, 4, 0, 1),
    );
    refused("the output over the token", at.sconv_fixed(f(&a, 16), f(&b, 48), f(&c, 64), f(&a, 16), 4, 0, 1));
    refused(
        "no taps",
        at.sconv_fixed(f(&a, 16), f(&b, 48), f(&c, 64), Floats { buffer: &c, at: 100, len: 16 }, 0, 0, 1),
    );
    refused("taps that are the ring", at.sconv_fixed(f(&a, 16), f(&c, 48), f(&c, 64), f(&b, 16), 4, 0, 1));
    refused(
        "heads that do not divide the channels",
        at.sconv_dynamic(
            f(&a, 16),
            f(&b, 48),
            f(&c, 64),
            Floats { buffer: &c, at: 64, len: 12 },
            Floats { buffer: &c, at: 100, len: 16 },
            4,
            3,
            0,
            1,
        ),
    );

    let shape = Heads { heads: 4, kv_heads: 2, dim: 4 };
    let history = |cap| History { keys: f(&a, cap * 8), values: f(&b, cap * 8), cap, pieces: None };
    let relative = Relative {
        rel: Floats { buffer: &c, at: 0, len: 8 },
        table: Floats { buffer: &c, at: 8, len: 6 },
        rel_dim: 2,
        reach: 3,
    };
    let (q, sinks, out) = (
        Floats { buffer: &c, at: 16, len: 16 },
        Floats { buffer: &c, at: 32, len: 4 },
        Floats { buffer: &c, at: 40, len: 16 },
    );
    let weights = |seen: usize| Floats { buffer: &c, at: 64, len: 4 * (seen + 1) };
    at.attend(shape, q, history(8), relative, sinks, weights(3), out, 2, None, 1).unwrap();
    dev.synchronize().unwrap();
    let attend = |history, weights, out, pos, window, batch| {
        at.attend(shape, q, history, relative, sinks, weights, out, pos, window, batch)
    };
    refused("a position the history has no row for", attend(history(8), weights(9), out, 20, None, 1));
    refused("a batch the history has no rows for", attend(history(8), weights(9), out, 7, None, 2));
    refused("a window of no tokens", attend(history(8), weights(3), out, 2, Some(0), 1));
    refused("no tokens", attend(history(8), weights(3), out, 2, None, 0));
    refused("more tokens than a launch takes", attend(history(8), weights(3), out, 2, None, MAX_BATCH + 1));
    refused("a history larger than its buffers", attend(history(9), weights(3), out, 2, None, 1));
    refused("scratch too small", attend(history(8), weights(2), out, 2, None, 1));
    refused("the output over the query", attend(history(8), weights(3), q, 2, None, 1));
    refused(
        "heads that the key-value heads do not divide",
        at.attend(Heads { heads: 3, kv_heads: 2, dim: 4 }, q, history(8), relative, sinks, weights(3), out, 2, None, 1),
    );
    refused("more rows stored than the history has", at.store_rows(f(&c, 72), f(&a, 64), 8, 8, 0, 9));
    refused("rows stored from inside the history", at.store_rows(f(&a, 8), f(&a, 64), 8, 8, 0, 1));
    refused("rows the buffer does not hold", at.store_rows(f(&b, 64), f(&a, 64), 8, 8, 0, 9));
    refused("a ring that is not whole tokens", at.sconv_fixed(f(&a, 16), f(&b, 50), f(&c, 64), f(&c, 16), 4, 0, 1));
    refused("a ring that is the tokens", at.ring_store(f(&a, 32), f(&a, 48), 4, 0, 2));
    refused("tokens the batch does not divide", at.ring_store(f(&a, 33), f(&b, 48), 4, 0, 2));
    refused("a softmax over a run of one", at.softmax_runs(f(&a, 4), 4, 1));
    refused("a gate that is the values", at.sigmoid_mul(f(&a, 64), f(&a, 64)));
    refused("a gate shorter than the values", at.sigmoid_mul(f(&a, 64), f(&b, 60)));
}

/// The fused kernel's resources, as the compiler reports them: nothing spilled to local
/// memory, and static shared memory inside the 48 KiB a block may ask for without opting
/// in. Read from `ptxas` rather than from the driver, which would need a binding the crate
/// does not carry.
#[test]
fn the_fused_kernel_fits_its_shared_memory_and_spills_nothing() {
    let cuda = std::env::var("CUDA_HOME").unwrap_or_else(|_| "/usr/local/cuda".into());
    let nvcc = format!("{cuda}/bin/nvcc");
    let source = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("kernels/attention_tiles.cu");
    let cubin = std::env::temp_dir().join(format!("attn-flash-{}.cubin", std::process::id()));
    let (major, minor) = dluth_cuda::BUILT_FOR;
    let report = std::process::Command::new(&nvcc)
        .args(["-cubin", "-O3", "-Xptxas=-v", &format!("-arch=sm_{major}{minor}"), "-o"])
        .arg(&cubin)
        .arg(&source)
        .output()
        .unwrap_or_else(|e| panic!("could not run {nvcc}: {e}. Set CUDA_HOME to the CUDA toolkit directory."));
    let log = String::from_utf8_lossy(&report.stderr);
    // The assertions below panic: clear the cubin first so a failure leaves nothing behind.
    let ok = report.status.success();
    let _ = std::fs::remove_file(&cubin);
    assert!(ok, "nvcc failed:\n{log}");
    // What ptxas says about this kernel, from its own entry-function line to the next one.
    let started = log
        .find("Compiling entry function 'attn_flash_mma'")
        .unwrap_or_else(|| panic!("ptxas did not compile attn_flash_mma:\n{log}"));
    let after = &log[started + 1..];
    let end = after.find("Compiling entry function '").map_or(log.len(), |i| started + 1 + i);
    let mine = &log[started..end];
    assert!(mine.contains("0 bytes stack frame"), "the fused kernel keeps a stack frame:\n{mine}");
    assert!(
        mine.contains("0 bytes spill stores") && mine.contains("0 bytes spill loads"),
        "the fused kernel spills to local memory:\n{mine}"
    );
    let smem = mine
        .split("bytes smem")
        .next()
        .and_then(|before| before.trim_end().rsplit(", ").next())
        .and_then(|count| count.parse::<usize>().ok())
        .unwrap_or_else(|| panic!("ptxas did not report the shared memory:\n{mine}"));
    assert!(smem > 0 && smem <= 48 * 1024, "the fused kernel asks for {smem} bytes of static shared memory");
}

/// The split kernel's pieces add back to the float rows it read, at the rows given, with
/// each head's padding columns left zero. The rows wrap around the end of the history.
#[test]
fn the_two_piece_split_adds_back_to_the_float_rows() {
    let dev = CudaDevice::open(0).expect("GPU");
    let (module,) = kernels(&dev);
    let at = Attention::new(&dev, &module).unwrap();
    // A head narrower than the padded row, so the padding and each head's own row tell apart.
    let (dim, kv_heads, cap, batch, pos) = (6usize, 2usize, 6usize, 4usize, 5usize);
    let stride = piece_stride(dim);
    let floats = |r: usize, h: usize, d: usize| ((r * 97 + h * 31 + d * 7) % 61) as f32 / 13.0 - 2.0;
    let rows = |r: usize, h: usize, d: usize| floats(r, h, d);
    let input: Vec<f32> =
        (0..batch * kv_heads * dim).map(|i| rows(i / (kv_heads * dim), (i / dim) % kv_heads, i % dim)).collect();
    let d_input = upload(&dev, &input);
    let p = planes(&dev, dim, kv_heads, cap);
    let n = cap * kv_heads * stride;
    at.split_rows(
        Floats::first(&d_input, input.len()),
        shorts(&p.0, n),
        shorts(&p.1, n),
        dim,
        kv_heads,
        stride,
        cap,
        pos,
        batch,
    )
    .unwrap();
    let (hi, lo) = (download_shorts(&dev, &p.0, n), download_shorts(&dev, &p.1, n));
    for token in 0..batch {
        let row = (pos + token) % cap;
        for head in 0..kv_heads {
            let base = (row * kv_heads + head) * stride;
            for d in 0..stride {
                let x = if d < dim { rows(token, head, d) } else { 0.0 };
                let want = f16_near(x) + f16_near(x - f16_near(x));
                let got = hi[base + d] + lo[base + d];
                assert!((got - want).abs() <= 1e-6, "token {token}, head {head}, column {d}: {got} vs {want}");
            }
        }
    }
}

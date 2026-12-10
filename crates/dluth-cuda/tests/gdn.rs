//! Gated DeltaNet on the GPU against `dluth_kernels::gdn`: the convolution, the recurrent
//! state stepped through chunks of positions, and the gated normalization.
//! GPU tests; they need an NVIDIA GPU of the architecture the kernels were built for.

use dluth_core::{Backend, Buffer};
use dluth_cuda::floats::Floats;
use dluth_cuda::gdn::{Dims, Gdn, MAX_CHUNK};
use dluth_cuda::{CudaDevice, CudaError, Module};
use dluth_kernels::gdn;

struct Lcg(u64);
impl Lcg {
    fn vec(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * size
            })
            .collect()
    }
}

fn upload(dev: &CudaDevice, values: &[f32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = dev.alloc(bytes.len()).unwrap();
    dev.upload(&buf, &bytes).unwrap();
    buf
}

fn download(dev: &CudaDevice, buf: &Buffer, n: usize) -> Vec<f32> {
    dev.synchronize().unwrap();
    let mut bytes = vec![0u8; n * 4];
    dev.download(buf, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn slice(buffer: &Buffer, at: usize, len: usize) -> Floats<'_> {
    Floats { buffer, at, len }
}

/// What the test writes into the floats after the output, so a write past the end shows.
const SENTINEL: f32 = 7.25;
const TAIL: usize = 8;

/// A buffer for `floats` outputs with `TAIL` sentinel floats after them.
fn sentinel(dev: &CudaDevice, floats: usize) -> Buffer {
    let bytes: Vec<u8> = vec![SENTINEL; floats + TAIL].iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = dev.alloc(bytes.len()).unwrap();
    dev.upload(&buf, &bytes).unwrap();
    buf
}

fn tail_is_intact(dev: &CudaDevice, buf: &Buffer, floats: usize, what: &str) {
    let all = download(dev, buf, floats + TAIL);
    assert_eq!(&all[floats..], &[SENTINEL; TAIL], "{what} wrote past its output");
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {} values, expected {}", got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * 1.0f32.max(b.abs()), "{what}: index {i} is {a}, expected {b} (tolerance {tol})");
    }
}

const TINY: Dims = Dims { hidden: 32, heads_k: 2, heads_v: 4, k_dim: 8, v_dim: 8, kernel: 4 };
const REAL: Dims = Dims { hidden: 2048, heads_k: 16, heads_v: 32, k_dim: 128, v_dim: 128, kernel: 4 };
// Key and value widths differ, so a swap of the two would not cancel out.
const ASYM: Dims = Dims { hidden: 32, heads_k: 2, heads_v: 4, k_dim: 16, v_dim: 8, kernel: 4 };
const SEQ: usize = 64;

/// Everything both sides read, for one shape.
struct Case {
    d: Dims,
    x: Vec<f32>,
    weight: Vec<f32>,
    a: Vec<f32>,
    b: Vec<f32>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    z: Vec<f32>,
    norm: Vec<f32>,
}

impl Case {
    fn new(d: Dims, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let conv_dim = d.conv_dim();
        let value_dim = d.value_dim();
        Case {
            d,
            x: rng.vec(SEQ * conv_dim, 1.0),
            weight: rng.vec(conv_dim * d.kernel, 0.5),
            a: rng.vec(SEQ * d.heads_v, 2.0),
            b: rng.vec(SEQ * d.heads_v, 2.0),
            a_log: rng.vec(d.heads_v, 0.3),
            dt_bias: rng.vec(d.heads_v, 0.2),
            z: rng.vec(SEQ * value_dim, 1.0),
            norm: rng.vec(d.v_dim, 0.8),
        }
    }
}

/// The reference: `gdn::conv_step`, then `gdn::step`, then `gdn::gated_norm`, token after
/// token.
fn reference(c: &Case) -> Vec<f32> {
    let d = c.d;
    let (conv_dim, value_dim, key_width) = (d.conv_dim(), d.value_dim(), d.heads_k * d.k_dim);
    let mut state = gdn::State::zeros(d);
    let mut out = vec![0.0f32; SEQ * value_dim];
    let (mut mixed, mut core, mut normed) = (vec![0.0f32; conv_dim], vec![0.0f32; value_dim], vec![0.0f32; value_dim]);
    for t in 0..SEQ {
        gdn::conv_step(
            &mut state.conv,
            &c.x[t * conv_dim..(t + 1) * conv_dim],
            &c.weight,
            conv_dim,
            d.kernel,
            &mut mixed,
        );
        gdn::step(
            &mut state.recurrent,
            &mixed[..key_width],
            &mixed[key_width..2 * key_width],
            &mixed[2 * key_width..],
            &c.a[t * d.heads_v..(t + 1) * d.heads_v],
            &c.b[t * d.heads_v..(t + 1) * d.heads_v],
            &c.a_log,
            &c.dt_bias,
            d,
            &mut core,
        );
        gdn::gated_norm(
            &core,
            &c.z[t * value_dim..(t + 1) * value_dim],
            &c.norm,
            d.heads_v,
            d.v_dim,
            1e-6,
            &mut normed,
        );
        out[t * value_dim..(t + 1) * value_dim].copy_from_slice(&normed);
    }
    out
}

/// The whole layer on the device, chunk by chunk. Returns the outputs and the final
/// recurrent state.
fn device(dev: &CudaDevice, kernels: &Gdn, c: &Case, chunk: usize) -> (Vec<f32>, Vec<f32>) {
    let d = c.d;
    let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
    let state = kernels.zeros(d).unwrap();
    let (dx, dw, da, db, dal, ddt, dz, dn) = (
        upload(dev, &c.x),
        upload(dev, &c.weight),
        upload(dev, &c.a),
        upload(dev, &c.b),
        upload(dev, &c.a_log),
        upload(dev, &c.dt_bias),
        upload(dev, &c.z),
        upload(dev, &c.norm),
    );
    let dmixed = dev.alloc(SEQ * conv_dim * 4).unwrap();
    let dcore = dev.alloc(SEQ * value_dim * 4).unwrap();
    let dout = sentinel(dev, SEQ * value_dim);
    let mut pos = 0u64;
    for t in (0..SEQ).step_by(chunk) {
        let len = (SEQ - t).min(chunk);
        kernels
            .conv(
                &state,
                slice(&dx, t * conv_dim, len * conv_dim),
                Floats::first(&dw, conv_dim * d.kernel),
                slice(&dmixed, t * conv_dim, len * conv_dim),
                d,
                pos,
                len,
            )
            .unwrap();
        kernels
            .recurrent(
                &state,
                slice(&dmixed, t * conv_dim, len * conv_dim),
                slice(&da, t * d.heads_v, len * d.heads_v),
                slice(&db, t * d.heads_v, len * d.heads_v),
                Floats::first(&dal, d.heads_v),
                Floats::first(&ddt, d.heads_v),
                slice(&dcore, t * value_dim, len * value_dim),
                d,
            )
            .unwrap();
        kernels
            .gated_norm(
                slice(&dcore, t * value_dim, len * value_dim),
                slice(&dz, t * value_dim, len * value_dim),
                Floats::first(&dn, d.v_dim),
                slice(&dout, t * value_dim, len * value_dim),
                d.heads_v,
                d.v_dim,
                1e-6,
            )
            .unwrap();
        pos += len as u64;
    }
    let out = download(dev, &dout, SEQ * value_dim);
    tail_is_intact(dev, &dout, SEQ * value_dim, "gdn decode");
    let state_values = download(dev, &state.recurrent, d.heads_v * d.k_dim * d.v_dim);
    kernels.free(state).unwrap();
    for b in [dx, dw, da, db, dal, ddt, dz, dn, dmixed, dcore, dout] {
        dev.free(b).unwrap();
    }
    (out, state_values)
}

fn run_conv(dev: &CudaDevice, kernels: &Gdn, d: Dims, x: &[f32], weight: &[f32], chunk: usize) -> Vec<f32> {
    let conv_dim = d.conv_dim();
    let (dx, dw) = (upload(dev, x), upload(dev, weight));
    let dout = sentinel(dev, SEQ * conv_dim);
    let state = kernels.zeros(d).unwrap();
    let mut pos = 0u64;
    for t in (0..SEQ).step_by(chunk) {
        let len = (SEQ - t).min(chunk);
        kernels
            .conv(
                &state,
                slice(&dx, t * conv_dim, len * conv_dim),
                Floats::first(&dw, conv_dim * d.kernel),
                slice(&dout, t * conv_dim, len * conv_dim),
                d,
                pos,
                len,
            )
            .unwrap();
        pos += len as u64;
    }
    let got = download(dev, &dout, SEQ * conv_dim);
    tail_is_intact(dev, &dout, SEQ * conv_dim, "gdn::conv_step");
    kernels.free(state).unwrap();
    dev.free(dx).unwrap();
    dev.free(dw).unwrap();
    dev.free(dout).unwrap();
    got
}

#[test]
fn conv_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    for (case, d) in [Case::new(TINY, 11), Case::new(REAL, 12)].iter().zip([TINY, REAL]) {
        let conv_dim = d.conv_dim();
        let mut want = vec![0.0f32; SEQ * conv_dim];
        let mut history = vec![0.0f32; conv_dim * (d.kernel - 1)];
        for t in 0..SEQ {
            gdn::conv_step(
                &mut history,
                &case.x[t * conv_dim..(t + 1) * conv_dim],
                &case.weight,
                conv_dim,
                d.kernel,
                &mut want[t * conv_dim..(t + 1) * conv_dim],
            );
        }
        // SEQ is longer than the ring, so the wraps happen and the position arithmetic is
        // exercised. Chunks of 5 and 32 cover a partial and a whole ring.
        for chunk in [5, 32] {
            let got = run_conv(&dev, &kernels, d, &case.x, &case.weight, chunk);
            close(&got, &want, 1e-4, &format!("gdn::conv_step in chunks of {chunk}"));
        }
        let single = run_conv(&dev, &kernels, d, &case.x, &case.weight, 1);
        let chunked = run_conv(&dev, &kernels, d, &case.x, &case.weight, 32);
        for (i, (a, b)) in single.iter().zip(&chunked).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "conv output {i}: {a} one at a time, {b} in a chunk");
        }
    }
}

#[test]
fn decode_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    for case in [Case::new(TINY, 21), Case::new(ASYM, 23), Case::new(REAL, 22)] {
        let want = reference(&case);
        for chunk in [1, 5, 16, 32] {
            let (got, _) = device(&dev, &kernels, &case, chunk);
            close(&got, &want, 1e-4, &format!("gdn decode in chunks of {chunk}"));
        }
    }
}

#[test]
fn chunks_match_single_steps() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    for case in [Case::new(TINY, 31), Case::new(REAL, 32)] {
        let (single, single_state) = device(&dev, &kernels, &case, 1);
        for chunk in [5, 16, 32] {
            let (got, state) = device(&dev, &kernels, &case, chunk);
            for (i, (a, b)) in got.iter().zip(&single).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "chunk {chunk}, output {i}: {a} vs {b}");
            }
            for (i, (a, b)) in state.iter().zip(&single_state).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "chunk {chunk}, state {i}: {a} vs {b}");
            }
        }
    }
}

#[test]
fn reset_reproduces_step_zero() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    let d = TINY;
    let case = Case::new(d, 41);
    let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
    let state = kernels.zeros(d).unwrap();
    let dx = upload(&dev, &case.x);
    let dw = upload(&dev, &case.weight);
    let da = upload(&dev, &case.a);
    let db = upload(&dev, &case.b);
    let dal = upload(&dev, &case.a_log);
    let ddt = upload(&dev, &case.dt_bias);
    let dmixed = dev.alloc(conv_dim * 4).unwrap();
    let dcore = dev.alloc(value_dim * 4).unwrap();
    let run = |t: usize| {
        kernels
            .conv(
                &state,
                slice(&dx, t * conv_dim, conv_dim),
                Floats::first(&dw, conv_dim * d.kernel),
                Floats::first(&dmixed, conv_dim),
                d,
                t as u64,
                1,
            )
            .unwrap();
        kernels
            .recurrent(
                &state,
                Floats::first(&dmixed, conv_dim),
                slice(&da, t * d.heads_v, d.heads_v),
                slice(&db, t * d.heads_v, d.heads_v),
                Floats::first(&dal, d.heads_v),
                Floats::first(&ddt, d.heads_v),
                Floats::first(&dcore, value_dim),
                d,
            )
            .unwrap();
        download(&dev, &dcore, value_dim)
    };
    let first = run(0);
    // A few more steps, then back to a fresh sequence.
    for t in 1..4 {
        let _ = run(t);
    }
    kernels.reset(&state, d).unwrap();
    let again = run(0);
    for (i, (a, b)) in first.iter().zip(&again).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "step zero, element {i}: {a} vs {b}");
    }
    kernels.free(state).unwrap();
    for b in [dx, dw, da, db, dal, ddt, dmixed, dcore] {
        dev.free(b).unwrap();
    }
}

#[test]
fn gated_norm_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    let mut rng = Lcg(51);
    for d in [TINY, REAL] {
        let (value_dim, batch) = (d.value_dim(), 3);
        let x = rng.vec(batch * value_dim, 2.0);
        let gate = rng.vec(batch * value_dim, 3.0);
        let weight = rng.vec(d.v_dim, 0.7);
        let (dx, dg, dw, dout) =
            (upload(&dev, &x), upload(&dev, &gate), upload(&dev, &weight), sentinel(&dev, batch * value_dim));
        kernels
            .gated_norm(
                Floats::first(&dx, batch * value_dim),
                Floats::first(&dg, batch * value_dim),
                Floats::first(&dw, d.v_dim),
                Floats::first(&dout, batch * value_dim),
                d.heads_v,
                d.v_dim,
                1e-6,
            )
            .unwrap();
        let got = download(&dev, &dout, batch * value_dim);
        tail_is_intact(&dev, &dout, batch * value_dim, "gdn::gated_norm");
        let mut want = vec![0.0f32; batch * value_dim];
        for t in 0..batch {
            let row = t * value_dim..(t + 1) * value_dim;
            let mut one = vec![0.0f32; value_dim];
            gdn::gated_norm(&x[row.clone()], &gate[row.clone()], &weight, d.heads_v, d.v_dim, 1e-6, &mut one);
            want[row].copy_from_slice(&one);
        }
        close(&got, &want, 1e-4, "gdn::gated_norm");
        for b in [dx, dg, dw, dout] {
            dev.free(b).unwrap();
        }
    }
}

#[test]
fn refuses_bad_shapes() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    let d = TINY;
    let conv_dim = d.conv_dim();
    let state = kernels.zeros(d).unwrap();
    let half = Dims { heads_v: 2, ..d };
    let half_state = kernels.zeros(half).unwrap();
    let (a, b, out) = (
        dev.alloc(conv_dim * (SEQ + 8) * 4).unwrap(),
        dev.alloc(conv_dim * d.kernel * 4).unwrap(),
        sentinel(&dev, conv_dim),
    );
    let f = Floats::first;
    let refused = |what: &str, names: &str, r: Result<(), CudaError>| match r {
        Err(CudaError::Refused(message)) => {
            assert!(message.contains(names), "{what} was refused for the wrong reason: {message}")
        }
        other => panic!("{what} was not refused: {other:?}"),
    };
    let conv = |x: Floats, weight: Floats, out: Floats, batch: usize| kernels.conv(&state, x, weight, out, d, 0, batch);
    refused("no positions", "positions", conv(f(&a, conv_dim), f(&b, conv_dim * d.kernel), f(&out, conv_dim), 0));
    refused(
        "more positions than a launch takes",
        "positions",
        conv(
            f(&a, (MAX_CHUNK + 1) * conv_dim),
            f(&b, conv_dim * d.kernel),
            f(&out, (MAX_CHUNK + 1) * conv_dim),
            MAX_CHUNK + 1,
        ),
    );
    refused(
        "an input shorter than the batch",
        "needed",
        conv(f(&a, conv_dim), f(&b, conv_dim * d.kernel), f(&out, 2 * conv_dim), 2),
    );
    refused(
        "an output over the input",
        "overlaps",
        conv(f(&a, conv_dim), f(&b, conv_dim * d.kernel), f(&a, conv_dim), 1),
    );
    refused(
        "a weight matrix of the wrong size",
        "needed",
        kernels.conv(&state, f(&a, conv_dim), f(&b, 3), f(&out, conv_dim), d, 0, 1),
    );
    refused(
        "a weight over the output",
        "overlaps",
        kernels.conv(&state, f(&a, conv_dim), f(&b, conv_dim * d.kernel), f(&b, conv_dim), d, 0, 1),
    );
    refused(
        "a ring over the output",
        "overlaps",
        kernels.conv(
            &state,
            f(&a, conv_dim),
            f(&b, conv_dim * d.kernel),
            Floats::first(&state.conv, conv_dim),
            d,
            0,
            1,
        ),
    );
    refused(
        "a recurrent step with no positions",
        "0 floats",
        kernels.recurrent(&state, f(&a, 0), f(&a, 0), f(&a, 0), f(&b, 0), f(&b, 0), f(&out, 0), d),
    );

    let odd = Dims { heads_k: 3, heads_v: 4, ..d };
    refused(
        "value heads that do not divide",
        "heads",
        kernels.recurrent(
            &state,
            f(&a, odd.conv_dim()),
            f(&a, 4),
            f(&a, 4),
            f(&b, 4),
            f(&b, 4),
            f(&out, odd.value_dim()),
            odd,
        ),
    );
    let wide = Dims { k_dim: 129, v_dim: 8, ..d };
    refused(
        "a key dimension past the tile",
        "heads",
        kernels.recurrent(
            &state,
            f(&a, wide.conv_dim()),
            f(&a, 4),
            f(&a, 4),
            f(&b, 4),
            f(&b, 4),
            f(&out, wide.value_dim()),
            wide,
        ),
    );
    refused(
        "a state too small for the layer",
        "needed",
        kernels.recurrent(
            &half_state,
            f(&a, conv_dim),
            f(&a, d.heads_v),
            f(&a, d.heads_v),
            f(&b, d.heads_v),
            f(&b, d.heads_v),
            f(&out, d.value_dim()),
            d,
        ),
    );
    refused(
        "an output over the state",
        "state overlaps",
        kernels.recurrent(
            &state,
            f(&a, conv_dim),
            f(&a, d.heads_v),
            f(&a, d.heads_v),
            f(&b, d.heads_v),
            f(&b, d.heads_v),
            Floats::first(&state.recurrent, d.value_dim()),
            d,
        ),
    );
    refused(
        "an output over the mixed input",
        "overlaps",
        kernels.recurrent(
            &state,
            f(&a, conv_dim),
            f(&a, d.heads_v),
            f(&a, d.heads_v),
            f(&b, d.heads_v),
            f(&b, d.heads_v),
            f(&a, d.value_dim()),
            d,
        ),
    );

    refused(
        "a norm of the wrong width",
        "needed",
        kernels.gated_norm(
            f(&a, conv_dim),
            f(&a, conv_dim),
            f(&b, d.v_dim - 1),
            f(&out, conv_dim),
            d.heads_v,
            d.v_dim,
            1e-6,
        ),
    );
    refused(
        "a vector the heads do not divide",
        "heads",
        kernels.gated_norm(
            f(&a, conv_dim + 1),
            f(&a, conv_dim + 1),
            f(&b, d.v_dim),
            f(&out, conv_dim + 1),
            d.heads_v,
            d.v_dim,
            1e-6,
        ),
    );
    refused(
        "an output over the input",
        "overlaps",
        kernels.gated_norm(f(&a, conv_dim), f(&a, conv_dim), f(&b, d.v_dim), f(&a, conv_dim), d.heads_v, d.v_dim, 1e-6),
    );

    refused(
        "a state of no kernel",
        "kernel",
        kernels.zeros(Dims { kernel: 0, ..d }).map(|s| {
            kernels.free(s).unwrap();
        }),
    );
    refused("resetting into a state of no kernel", "kernel", kernels.reset(&state, Dims { kernel: 0, ..d }));
    refused("resetting into a state of another layer", "needed", kernels.reset(&state, REAL));

    kernels.free(state).unwrap();
    kernels.free(half_state).unwrap();
    for buffer in [a, b, out] {
        dev.free(buffer).unwrap();
    }
}

#[test]
fn chunked_wy_matches_sequential_across_shapes_and_lengths() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();

    let mid_tc = Dims { hidden: 64, heads_k: 2, heads_v: 4, k_dim: 64, v_dim: 64, kernel: 4 };
    let shapes = [("tiny", TINY), ("asym", ASYM), ("mid_tc", mid_tc), ("real", REAL)];
    let lengths = [64usize, 65, 128, 256, 512, 1024];

    for (name, d) in shapes {
        let conv_dim = d.conv_dim();
        let value_dim = d.value_dim();
        let state_elems = d.heads_v * d.k_dim * d.v_dim;
        for &len in &lengths {
            for &warm_prefix in &[0usize, 17usize] {
                let total = warm_prefix + len;
                let mut rng = Lcg((len as u64) * 31 + warm_prefix as u64 + d.k_dim as u64);
                let mixed = rng.vec(total * conv_dim, 0.8);
                let a = rng.vec(total * d.heads_v, 1.5);
                let b = rng.vec(total * d.heads_v, 1.5);
                let a_log = rng.vec(d.heads_v, 0.3);
                let dt_bias = rng.vec(d.heads_v, 0.2);

                let (dm, da, db, dal, ddt) = (
                    upload(&dev, &mixed),
                    upload(&dev, &a),
                    upload(&dev, &b),
                    upload(&dev, &a_log),
                    upload(&dev, &dt_bias),
                );
                let state_seq = kernels.zeros(d).unwrap();
                let state_wy = kernels.zeros(d).unwrap();
                let out_seq = sentinel(&dev, total * value_dim);
                let out_wy = sentinel(&dev, total * value_dim);

                // Warm both states identically with `warm_prefix` tokens when testing non-zero state.
                if warm_prefix > 0 {
                    for st in [&state_seq, &state_wy] {
                        let dst = if std::ptr::eq(st, &state_seq) { &out_seq } else { &out_wy };
                        kernels
                            .recurrent(
                                st,
                                slice(&dm, 0, warm_prefix * conv_dim),
                                slice(&da, 0, warm_prefix * d.heads_v),
                                slice(&db, 0, warm_prefix * d.heads_v),
                                Floats::first(&dal, d.heads_v),
                                Floats::first(&ddt, d.heads_v),
                                slice(dst, 0, warm_prefix * value_dim),
                                d,
                            )
                            .unwrap();
                    }
                }

                // Reference: sequential `recurrent` in steps of MAX_CHUNK.
                let mut done = 0usize;
                while done < len {
                    let step = (len - done).min(MAX_CHUNK);
                    let pos = warm_prefix + done;
                    kernels
                        .recurrent(
                            &state_seq,
                            slice(&dm, pos * conv_dim, step * conv_dim),
                            slice(&da, pos * d.heads_v, step * d.heads_v),
                            slice(&db, pos * d.heads_v, step * d.heads_v),
                            Floats::first(&dal, d.heads_v),
                            Floats::first(&ddt, d.heads_v),
                            slice(&out_seq, pos * value_dim, step * value_dim),
                            d,
                        )
                        .unwrap();
                    done += step;
                }

                // Candidate: parallel WY `recurrent_chunked`.
                kernels
                    .recurrent_chunked(
                        &state_wy,
                        slice(&dm, warm_prefix * conv_dim, len * conv_dim),
                        slice(&da, warm_prefix * d.heads_v, len * d.heads_v),
                        slice(&db, warm_prefix * d.heads_v, len * d.heads_v),
                        Floats::first(&dal, d.heads_v),
                        Floats::first(&ddt, d.heads_v),
                        slice(&out_wy, warm_prefix * value_dim, len * value_dim),
                        d,
                    )
                    .unwrap();

                let want_out = download(&dev, &out_seq, total * value_dim);
                let got_out = download(&dev, &out_wy, total * value_dim);
                tail_is_intact(&dev, &out_wy, total * value_dim, "gdn::recurrent_chunked");
                let want_state = download(&dev, &state_seq.recurrent, state_elems);
                let got_state = download(&dev, &state_wy.recurrent, state_elems);

                let tag = format!("{name} len={len} warm={warm_prefix}");
                close(
                    &got_out[warm_prefix * value_dim..],
                    &want_out[warm_prefix * value_dim..],
                    1e-3,
                    &format!("{tag} output"),
                );
                close(&got_state, &want_state, 1e-3, &format!("{tag} final state"));

                kernels.free(state_seq).unwrap();
                kernels.free(state_wy).unwrap();
                for buf in [dm, da, db, dal, ddt, out_seq, out_wy] {
                    dev.free(buf).unwrap();
                }
            }
        }
    }
}

#[test]
fn gdn_snapshot_and_restore_reproduces_continuation() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    let c = Case::new(TINY, 99);
    let d = c.d;
    let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
    let state = kernels.zeros(d).unwrap();
    let (dx, dw, da, db, dal, ddt) = (
        upload(&dev, &c.x),
        upload(&dev, &c.weight),
        upload(&dev, &c.a),
        upload(&dev, &c.b),
        upload(&dev, &c.a_log),
        upload(&dev, &c.dt_bias),
    );
    let dmixed = dev.alloc(SEQ * conv_dim * 4).unwrap();
    let dcore1 = dev.alloc(SEQ * value_dim * 4).unwrap();
    let dcore2 = dev.alloc(SEQ * value_dim * 4).unwrap();

    // Advance 25 tokens, snapshot, then advance 39 more tokens.
    let split = 25usize;
    let rest = SEQ - split;
    kernels
        .conv_long(
            &state,
            slice(&dx, 0, split * conv_dim),
            Floats::first(&dw, conv_dim * d.kernel),
            slice(&dmixed, 0, split * conv_dim),
            d,
            0,
            split,
        )
        .unwrap();
    kernels
        .recurrent_chunked(
            &state,
            slice(&dmixed, 0, split * conv_dim),
            slice(&da, 0, split * d.heads_v),
            slice(&db, 0, split * d.heads_v),
            Floats::first(&dal, d.heads_v),
            Floats::first(&ddt, d.heads_v),
            slice(&dcore1, 0, split * value_dim),
            d,
        )
        .unwrap();
    let (snap_conv, snap_rec) = kernels.snapshot(&state, d).unwrap();

    kernels
        .conv_long(
            &state,
            slice(&dx, split * conv_dim, rest * conv_dim),
            Floats::first(&dw, conv_dim * d.kernel),
            slice(&dmixed, split * conv_dim, rest * conv_dim),
            d,
            split as u64,
            rest,
        )
        .unwrap();
    kernels
        .recurrent_chunked(
            &state,
            slice(&dmixed, split * conv_dim, rest * conv_dim),
            slice(&da, split * d.heads_v, rest * d.heads_v),
            slice(&db, split * d.heads_v, rest * d.heads_v),
            Floats::first(&dal, d.heads_v),
            Floats::first(&ddt, d.heads_v),
            slice(&dcore1, split * value_dim, rest * value_dim),
            d,
        )
        .unwrap();
    let want = download(&dev, &dcore1, SEQ * value_dim);

    // Restore snapshot and replay tokens 25..64.
    kernels.restore(&state, d, &snap_conv, &snap_rec).unwrap();
    kernels
        .conv_long(
            &state,
            slice(&dx, split * conv_dim, rest * conv_dim),
            Floats::first(&dw, conv_dim * d.kernel),
            slice(&dmixed, split * conv_dim, rest * conv_dim),
            d,
            split as u64,
            rest,
        )
        .unwrap();
    kernels
        .recurrent_chunked(
            &state,
            slice(&dmixed, split * conv_dim, rest * conv_dim),
            slice(&da, split * d.heads_v, rest * d.heads_v),
            slice(&db, split * d.heads_v, rest * d.heads_v),
            Floats::first(&dal, d.heads_v),
            Floats::first(&ddt, d.heads_v),
            slice(&dcore2, split * value_dim, rest * value_dim),
            d,
        )
        .unwrap();
    let got = download(&dev, &dcore2, SEQ * value_dim);
    assert_eq!(&got[split * value_dim..], &want[split * value_dim..], "restored GDN state must match bit-for-bit");

    kernels.free(state).unwrap();
    for buf in [dx, dw, da, db, dal, ddt, dmixed, dcore1, dcore2] {
        dev.free(buf).unwrap();
    }
}

#[test]
fn fused_recurrent_gated_norm_and_dpos_conv_match_cpu_with_checkpoints() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    let d = TINY;
    let case = Case::new(d, 77);
    let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
    let batch = 3usize;
    let total_rows = conv_dim + value_dim + 2 * d.heads_v;

    // Pack `[qkv, z, b, a]` per token with stride `total_rows`, mirroring `gdn_step_verify`.
    let mut rng = Lcg(777);
    let z = rng.vec(batch * value_dim, 1.0);
    let norm_w = rng.vec(d.v_dim, 0.5);
    let mut packed = vec![0.0f32; batch * total_rows];
    for t in 0..batch {
        let base = t * total_rows;
        packed[base..base + conv_dim].copy_from_slice(&case.x[t * conv_dim..(t + 1) * conv_dim]);
        packed[base + conv_dim..base + conv_dim + value_dim].copy_from_slice(&z[t * value_dim..(t + 1) * value_dim]);
        packed[base + conv_dim + value_dim..base + conv_dim + value_dim + d.heads_v]
            .copy_from_slice(&case.b[t * d.heads_v..(t + 1) * d.heads_v]);
        packed[base + conv_dim + value_dim + d.heads_v..base + total_rows]
            .copy_from_slice(&case.a[t * d.heads_v..(t + 1) * d.heads_v]);
    }

    let state = kernels.zeros(d).unwrap();
    let state_elems = d.heads_v * d.k_dim * d.v_dim;
    let ckpt0 = dev.alloc(state_elems * 4).unwrap();
    let ckpt1 = dev.alloc(state_elems * 4).unwrap();
    let dpos = dev.alloc(8).unwrap();
    dev.upload(&dpos, &0u64.to_le_bytes()).unwrap();
    let dpacked = upload(&dev, &packed);
    let dw = upload(&dev, &case.weight);
    let dal = upload(&dev, &case.a_log);
    let ddt = upload(&dev, &case.dt_bias);
    let dnorm = upload(&dev, &norm_w);
    let dmixed = dev.alloc(batch * conv_dim * 4).unwrap();
    let dout = dev.alloc(batch * value_dim * 4).unwrap();

    for t in 0..batch {
        kernels
            .conv_dpos(
                &state,
                slice(&dpacked, t * total_rows, conv_dim),
                Floats::first(&dw, conv_dim * d.kernel),
                slice(&dmixed, t * conv_dim, conv_dim),
                d,
                &dpos,
                t as u32,
                1,
            )
            .unwrap();
    }
    let ab_span = (batch - 1) * total_rows + d.heads_v;
    let z_span = (batch - 1) * total_rows + value_dim;
    kernels
        .recurrent_gated_norm(
            &state,
            Floats::first(&dmixed, batch * conv_dim),
            slice(&dpacked, conv_dim + value_dim + d.heads_v, ab_span),
            slice(&dpacked, conv_dim + value_dim, ab_span),
            slice(&dpacked, conv_dim, z_span),
            total_rows,
            total_rows,
            Floats::first(&dal, d.heads_v),
            Floats::first(&ddt, d.heads_v),
            Floats::first(&dnorm, d.v_dim),
            &[ckpt0, ckpt1],
            Floats::first(&dout, batch * value_dim),
            d,
            1e-6,
        )
        .unwrap();

    let got_out = download(&dev, &dout, batch * value_dim);
    let got_ckpt0 = download(&dev, &ckpt0, state_elems);
    let got_ckpt1 = download(&dev, &ckpt1, state_elems);
    let got_final = download(&dev, &state.recurrent, state_elems);

    // CPU reference step-by-step, recording the exact state after t=0, t=1, t=2.
    let mut cpu_conv = vec![0.0f32; conv_dim * (d.kernel - 1)];
    let mut cpu_rec = vec![0.0f32; state_elems];
    let mut want_out = vec![0.0f32; batch * value_dim];
    let mut want_states = Vec::new();
    let key_width = d.heads_k * d.k_dim;
    for t in 0..batch {
        let mut mixed = vec![0.0f32; conv_dim];
        gdn::conv_step(
            &mut cpu_conv,
            &case.x[t * conv_dim..(t + 1) * conv_dim],
            &case.weight,
            conv_dim,
            d.kernel,
            &mut mixed,
        );
        let mut core = vec![0.0f32; value_dim];
        gdn::step(
            &mut cpu_rec,
            &mixed[..key_width],
            &mixed[key_width..2 * key_width],
            &mixed[2 * key_width..],
            &case.a[t * d.heads_v..(t + 1) * d.heads_v],
            &case.b[t * d.heads_v..(t + 1) * d.heads_v],
            &case.a_log,
            &case.dt_bias,
            d,
            &mut core,
        );
        want_states.push(cpu_rec.clone());
        gdn::gated_norm(
            &core,
            &z[t * value_dim..(t + 1) * value_dim],
            &norm_w,
            d.heads_v,
            d.v_dim,
            1e-6,
            &mut want_out[t * value_dim..(t + 1) * value_dim],
        );
    }
    close(&got_out, &want_out, 1e-4, "gdn_recurrent_gated_norm out");
    close(&got_ckpt0, &want_states[0], 1e-4, "gdn_recurrent_gated_norm ckpt0");
    close(&got_ckpt1, &want_states[1], 1e-4, "gdn_recurrent_gated_norm ckpt1");
    close(&got_final, &want_states[2], 1e-4, "gdn_recurrent_gated_norm final state");

    kernels.free(state).unwrap();
    for buf in [ckpt0, ckpt1, dpos, dpacked, dw, dal, ddt, dnorm, dmixed, dout] {
        dev.free(buf).unwrap();
    }
    assert_eq!(dev.live_buffers(), 0);
}

#[test]
fn split_in_and_long_conv_match_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();
    let scalar_dims = Dims { hidden: 24, heads_k: 1, heads_v: 2, k_dim: 6, v_dim: 6, kernel: 4 };
    let vec4_dims = Dims { hidden: 64, heads_k: 2, heads_v: 4, k_dim: 16, v_dim: 32, kernel: 4 };
    for (d, long_len) in [(TINY, 96usize), (scalar_dims, 96usize), (vec4_dims, 260usize)] {
        let (conv_dim, value_dim, heads_v) = (d.conv_dim(), d.value_dim(), d.heads_v);
        let total_rows = conv_dim + value_dim + 2 * heads_v;
        // Long batch > MAX_CHUNK (32) (and > 128 for the tiled wide conv path) plus a trailing
        // continuation so ring writeback in both gdn_conv_strided and gdn_conv_ring_store is checked.
        let tail_len = 3usize;
        let total_len = long_len + tail_len;

        let mut rng = Lcg(2026 ^ (conv_dim as u64));
        let combined = rng.vec(total_len * total_rows, 1.0);
        let weight = rng.vec(conv_dim * d.kernel, 0.4);
        let d_combined = upload(&dev, &combined);
        let d_qkv = sentinel(&dev, long_len * conv_dim);
        let d_z = sentinel(&dev, long_len * value_dim);
        let d_b = sentinel(&dev, long_len * heads_v);
        let d_a = sentinel(&dev, long_len * heads_v);

        kernels
            .split_in(
                Floats::first(&d_combined, long_len * total_rows),
                Floats::first(&d_qkv, long_len * conv_dim),
                Floats::first(&d_z, long_len * value_dim),
                Floats::first(&d_b, long_len * heads_v),
                Floats::first(&d_a, long_len * heads_v),
                d,
                long_len,
            )
            .unwrap();
        let got_qkv = download(&dev, &d_qkv, long_len * conv_dim);
        let got_z = download(&dev, &d_z, long_len * value_dim);
        let got_b = download(&dev, &d_b, long_len * heads_v);
        let got_a = download(&dev, &d_a, long_len * heads_v);
        tail_is_intact(&dev, &d_qkv, long_len * conv_dim, "gdn::split_in qkv");
        tail_is_intact(&dev, &d_z, long_len * value_dim, "gdn::split_in z");
        tail_is_intact(&dev, &d_b, long_len * heads_v, "gdn::split_in b");
        tail_is_intact(&dev, &d_a, long_len * heads_v, "gdn::split_in a");

        for t in 0..long_len {
            let base = t * total_rows;
            assert_eq!(&got_qkv[t * conv_dim..(t + 1) * conv_dim], &combined[base..base + conv_dim]);
            assert_eq!(
                &got_z[t * value_dim..(t + 1) * value_dim],
                &combined[base + conv_dim..base + conv_dim + value_dim]
            );
            assert_eq!(
                &got_b[t * heads_v..(t + 1) * heads_v],
                &combined[base + conv_dim + value_dim..base + conv_dim + value_dim + heads_v]
            );
            assert_eq!(
                &got_a[t * heads_v..(t + 1) * heads_v],
                &combined[base + conv_dim + value_dim + heads_v..base + total_rows]
            );
        }

        let mut all_qkv = vec![0.0f32; total_len * conv_dim];
        for t in 0..total_len {
            let base = t * total_rows;
            all_qkv[t * conv_dim..(t + 1) * conv_dim].copy_from_slice(&combined[base..base + conv_dim]);
        }
        let d_all_qkv = upload(&dev, &all_qkv);
        let d_w = upload(&dev, &weight);
        let d_out = sentinel(&dev, total_len * conv_dim);
        let state = kernels.zeros(d).unwrap();
        kernels
            .conv_long(
                &state,
                Floats::first(&d_all_qkv, long_len * conv_dim),
                Floats::first(&d_w, conv_dim * d.kernel),
                Floats::first(&d_out, long_len * conv_dim),
                d,
                0,
                long_len,
            )
            .unwrap();
        for step in 0..tail_len {
            let pos = long_len + step;
            kernels
                .conv(
                    &state,
                    slice(&d_all_qkv, pos * conv_dim, conv_dim),
                    Floats::first(&d_w, conv_dim * d.kernel),
                    slice(&d_out, pos * conv_dim, conv_dim),
                    d,
                    pos as u64,
                    1,
                )
                .unwrap();
        }
        let got_conv = download(&dev, &d_out, total_len * conv_dim);
        tail_is_intact(&dev, &d_out, total_len * conv_dim, "gdn::conv_long");

        let mut want_conv = vec![0.0f32; total_len * conv_dim];
        let mut history = vec![0.0f32; conv_dim * (d.kernel - 1)];
        for t in 0..total_len {
            gdn::conv_step(
                &mut history,
                &all_qkv[t * conv_dim..(t + 1) * conv_dim],
                &weight,
                conv_dim,
                d.kernel,
                &mut want_conv[t * conv_dim..(t + 1) * conv_dim],
            );
        }
        close(&got_conv, &want_conv, 1e-4, "gdn::conv_long + continuation");

        kernels.free(state).unwrap();
        for buf in [d_combined, d_qkv, d_z, d_b, d_a, d_all_qkv, d_w, d_out] {
            dev.free(buf).unwrap();
        }
    }
    assert_eq!(dev.live_buffers(), 0);
}

#[test]
fn recurrent_verify_and_commit_replay_match_cpu_for_all_keep_counts() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Gdn::new(&dev, &module).unwrap();

    // Exercise both the scalar path (`v_dim = 6`, non-multiple-of-4) and the 128-dim `float4`
    // fast path (`v_dim = 128`, matching Qwen4-35B-A3B).
    let cases = [
        ("scalar_tiny", TINY, 4usize, 701u64),
        ("vec4_128", Dims { hidden: 32, heads_k: 2, heads_v: 4, k_dim: 128, v_dim: 128, kernel: 4 }, 4usize, 907u64),
    ];

    for (label, d, batch, seed) in cases {
        let mut rng = Lcg(seed);
        let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
        let state_elems = d.heads_v * d.k_dim * d.v_dim;
        let total_rows = conv_dim + value_dim + 2 * d.heads_v;

        let init_state = rng.vec(state_elems, 0.25);
        let x = rng.vec(batch * conv_dim, 0.5);
        let weight = rng.vec(conv_dim * d.kernel, 0.3);
        let a = rng.vec(batch * d.heads_v, 0.4);
        let b = rng.vec(batch * d.heads_v, 0.4);
        let a_log = rng.vec(d.heads_v, 0.2);
        let dt_bias = rng.vec(d.heads_v, 0.2);
        let z = rng.vec(batch * value_dim, 0.6);
        let norm_w = rng.vec(d.v_dim, 0.5);

        let mut packed = vec![0.0f32; batch * total_rows];
        for t in 0..batch {
            let base = t * total_rows;
            packed[base..base + conv_dim].copy_from_slice(&x[t * conv_dim..(t + 1) * conv_dim]);
            packed[base + conv_dim..base + conv_dim + value_dim]
                .copy_from_slice(&z[t * value_dim..(t + 1) * value_dim]);
            packed[base + conv_dim + value_dim..base + conv_dim + value_dim + d.heads_v]
                .copy_from_slice(&b[t * d.heads_v..(t + 1) * d.heads_v]);
            packed[base + conv_dim + value_dim + d.heads_v..base + total_rows]
                .copy_from_slice(&a[t * d.heads_v..(t + 1) * d.heads_v]);
        }

        // CPU reference starting from `init_state`, recording exact state after every step.
        let mut cpu_conv = vec![0.0f32; conv_dim * (d.kernel - 1)];
        let mut cpu_rec = init_state.clone();
        let mut want_out = vec![0.0f32; batch * value_dim];
        let mut want_states = Vec::with_capacity(batch);
        let key_width = d.heads_k * d.k_dim;
        for t in 0..batch {
            let mut mixed = vec![0.0f32; conv_dim];
            gdn::conv_step(
                &mut cpu_conv,
                &x[t * conv_dim..(t + 1) * conv_dim],
                &weight,
                conv_dim,
                d.kernel,
                &mut mixed,
            );
            let mut core = vec![0.0f32; value_dim];
            gdn::step(
                &mut cpu_rec,
                &mixed[..key_width],
                &mixed[key_width..2 * key_width],
                &mixed[2 * key_width..],
                &a[t * d.heads_v..(t + 1) * d.heads_v],
                &b[t * d.heads_v..(t + 1) * d.heads_v],
                &a_log,
                &dt_bias,
                d,
                &mut core,
            );
            want_states.push(cpu_rec.clone());
            gdn::gated_norm(
                &core,
                &z[t * value_dim..(t + 1) * value_dim],
                &norm_w,
                d.heads_v,
                d.v_dim,
                1e-6,
                &mut want_out[t * value_dim..(t + 1) * value_dim],
            );
        }

        let state = kernels.zeros(d).unwrap();
        let init_bytes: Vec<u8> = init_state.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&state.recurrent, &init_bytes).unwrap();
        let replay = kernels.alloc_verify_replay(d, batch).unwrap();
        let dpacked = upload(&dev, &packed);
        let dw = upload(&dev, &weight);
        let dal = upload(&dev, &a_log);
        let ddt = upload(&dev, &dt_bias);
        let dnorm = upload(&dev, &norm_w);
        let dmixed = dev.alloc(batch * conv_dim * 4).unwrap();
        let dout = sentinel(&dev, batch * value_dim);

        let qkv_span = (batch - 1) * total_rows + conv_dim;
        kernels
            .conv_strided(
                &state,
                slice(&dpacked, 0, qkv_span),
                total_rows,
                Floats::first(&dw, conv_dim * d.kernel),
                Floats::first(&dmixed, batch * conv_dim),
                d,
                0,
                batch,
                None,
            )
            .unwrap();
        let ab_span = (batch - 1) * total_rows + d.heads_v;
        let z_span = (batch - 1) * total_rows + value_dim;
        kernels
            .recurrent_verify_replay(
                &state,
                Floats::first(&dmixed, batch * conv_dim),
                slice(&dpacked, conv_dim + value_dim + d.heads_v, ab_span),
                slice(&dpacked, conv_dim + value_dim, ab_span),
                slice(&dpacked, conv_dim, z_span),
                total_rows,
                total_rows,
                Floats::first(&dal, d.heads_v),
                Floats::first(&ddt, d.heads_v),
                Floats::first(&dnorm, d.v_dim),
                &replay,
                Floats::first(&dout, batch * value_dim),
                d,
                1e-6,
            )
            .unwrap();

        let got_out = download(&dev, &dout, batch * value_dim);
        tail_is_intact(&dev, &dout, batch * value_dim, &format!("{label} verify_replay out"));
        close(&got_out, &want_out, 1e-4, &format!("{label} verify_replay out"));

        // `recurrent_verify_replay` must leave `state.recurrent` untouched at the pre-verify state.
        let untouched = download(&dev, &state.recurrent, state_elems);
        assert_eq!(untouched, init_state, "{label}: verify_replay mutated live recurrent state");

        // Replaying `keep = 1..=batch` from `init_state` must match every CPU intermediate state.
        for keep in 1..=batch {
            dev.upload(&state.recurrent, &init_bytes).unwrap();
            kernels.recurrent_commit_replay(&state, &replay, d, keep).unwrap();
            let got_state = download(&dev, &state.recurrent, state_elems);
            close(&got_state, &want_states[keep - 1], 1e-4, &format!("{label} commit_replay keep={keep}"));
        }

        kernels.free_verify_replay(replay).unwrap();
        kernels.free(state).unwrap();
        for buf in [dpacked, dw, dal, ddt, dnorm, dmixed, dout] {
            dev.free(buf).unwrap();
        }
    }
    assert_eq!(dev.live_buffers(), 0);
}

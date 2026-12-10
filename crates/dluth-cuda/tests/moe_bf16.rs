//! The BF16 mixture-of-experts step on the GPU against `dluth_kernels::moe`: the routed
//! experts' gate/up rows and SiLU, their down rows weighted into the output, and the shared
//! expert.
//! GPU tests; they need an NVIDIA GPU of the architecture the kernels were built for.

use dluth_core::{f32_to_bf16, Backend, Buffer};
use dluth_cuda::floats::Floats;
use dluth_cuda::matmat::Bf16Matrix;
use dluth_cuda::moe_bf16::{Dims, Moe, Stacked, Weights};
use dluth_cuda::{CudaDevice, CudaError, Module};
use dluth_kernels::moe;

struct Lcg(u64);
impl Lcg {
    fn next(&mut self, size: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * size
    }

    fn vec(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n).map(|_| self.next(size)).collect()
    }

    /// `n` BF16 values, little endian, as the checkpoint stores them.
    fn bf16(&mut self, n: usize, size: f32) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(n * 2);
        for _ in 0..n {
            bytes.extend_from_slice(&f32_to_bf16(self.next(size)).to_le_bytes());
        }
        bytes
    }
}

fn upload_bytes(dev: &CudaDevice, bytes: &[u8]) -> Buffer {
    let buf = dev.alloc(bytes.len()).unwrap();
    dev.upload(&buf, bytes).unwrap();
    buf
}

fn upload(dev: &CudaDevice, values: &[f32]) -> Buffer {
    upload_bytes(dev, &values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
}

fn download(dev: &CudaDevice, buf: &Buffer, n: usize) -> Vec<f32> {
    dev.synchronize().unwrap();
    let mut bytes = vec![0u8; n * 4];
    dev.download(buf, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn matrix(buffer: &Buffer, rows: usize, cols: usize) -> Bf16Matrix<'_> {
    Bf16Matrix { buffer, offset: 0, rows, cols }
}

/// What the test writes into the floats after the output, so a write past the end shows.
const SENTINEL: f32 = 7.25;
const TAIL: usize = 8;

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

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) -> f32 {
    assert_eq!(got.len(), want.len(), "{what}: {} values, expected {}", got.len(), want.len());
    let mut worst = 0.0f32;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let room = tol * 1.0f32.max(b.abs());
        let off = (a - b).abs();
        worst = worst.max(off / 1.0f32.max(b.abs()));
        assert!(off <= room, "{what}: index {i} is {a}, expected {b} (tolerance {tol})");
    }
    worst
}

const TINY: Dims = Dims { hidden: 32, experts: 8, intermediate: 16, shared_intermediate: 16 };
const REAL: Dims = Dims { hidden: 2048, experts: 256, intermediate: 512, shared_intermediate: 512 };
// The shared expert is wider than the routed one, so a swap of the two would not cancel.
const ASYM: Dims = Dims { hidden: 32, experts: 8, intermediate: 16, shared_intermediate: 24 };
const TINY_K: usize = 2;
const REAL_K: usize = 8;

/// The layer's weights, in the stored BF16 bytes.
struct Parts {
    dims: Dims,
    gate: Vec<u8>,
    gate_up: Vec<u8>,
    down: Vec<u8>,
    shared_gate: Vec<u8>,
    shared_up: Vec<u8>,
    shared_down: Vec<u8>,
    shared_expert_gate: Vec<u8>,
}

impl Parts {
    fn new(d: Dims, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let (h, e, i, si) = (d.hidden, d.experts, d.intermediate, d.shared_intermediate);
        Parts {
            dims: d,
            gate: rng.bf16(e * h, 0.05),
            gate_up: rng.bf16(e * 2 * i * h, 0.05),
            down: rng.bf16(e * h * i, 0.05),
            shared_gate: rng.bf16(si * h, 0.05),
            shared_up: rng.bf16(si * h, 0.05),
            shared_down: rng.bf16(h * si, 0.05),
            shared_expert_gate: rng.bf16(h, 0.05),
        }
    }

    /// The same bytes as the reference reads them.
    fn reference(&self) -> moe::Weights<'_> {
        moe::Weights {
            gate: &self.gate,
            gate_up: &self.gate_up,
            down: &self.down,
            shared_gate: &self.shared_gate,
            shared_up: &self.shared_up,
            shared_down: &self.shared_down,
            shared_expert_gate: &self.shared_expert_gate,
        }
    }

    fn top_k(&self) -> usize {
        if self.dims.experts == TINY.experts {
            TINY_K
        } else {
            REAL_K
        }
    }
}

/// The device copy of one fixture, and the device buffers it borrows.
struct OnDevice {
    gate: Buffer,
    gate_up: Buffer,
    down: Buffer,
    shared_gate: Buffer,
    shared_up: Buffer,
    shared_down: Buffer,
    shared_expert_gate: Buffer,
}

impl OnDevice {
    fn new(dev: &CudaDevice, p: &Parts) -> Self {
        OnDevice {
            gate: upload_bytes(dev, &p.gate),
            gate_up: upload_bytes(dev, &p.gate_up),
            down: upload_bytes(dev, &p.down),
            shared_gate: upload_bytes(dev, &p.shared_gate),
            shared_up: upload_bytes(dev, &p.shared_up),
            shared_down: upload_bytes(dev, &p.shared_down),
            shared_expert_gate: upload_bytes(dev, &p.shared_expert_gate),
        }
    }

    fn weights(&self, d: Dims) -> Weights<'_> {
        Weights {
            dims: d,
            gate: matrix(&self.gate, d.experts, d.hidden),
            gate_up: Stacked {
                buffer: &self.gate_up,
                at: 0,
                experts: d.experts,
                rows: 2 * d.intermediate,
                cols: d.hidden,
            },
            down: Stacked { buffer: &self.down, at: 0, experts: d.experts, rows: d.hidden, cols: d.intermediate },
            shared_gate: matrix(&self.shared_gate, d.shared_intermediate, d.hidden),
            shared_up: matrix(&self.shared_up, d.shared_intermediate, d.hidden),
            shared_down: matrix(&self.shared_down, d.hidden, d.shared_intermediate),
            shared_expert_gate: matrix(&self.shared_expert_gate, 1, d.hidden),
        }
    }

    fn free(self, dev: &CudaDevice) {
        for b in [
            self.gate,
            self.gate_up,
            self.down,
            self.shared_gate,
            self.shared_up,
            self.shared_down,
            self.shared_expert_gate,
        ] {
            dev.free(b).unwrap();
        }
    }
}

fn route_tokens(p: &Parts, x: &[f32], n: usize) -> Vec<Vec<(u32, f32)>> {
    let w = p.reference();
    let (h, k) = (p.dims.hidden, p.top_k());
    (0..n)
        .map(|t| moe::route(&x[t * h..(t + 1) * h], &w, p.dims, k).into_iter().map(|(e, v)| (e as u32, v)).collect())
        .collect()
}

fn want_tokens(p: &Parts, x: &[f32], n: usize) -> Vec<f32> {
    let w = p.reference();
    let (h, k) = (p.dims.hidden, p.top_k());
    let mut out = vec![0.0f32; n * h];
    for t in 0..n {
        out[t * h..(t + 1) * h].copy_from_slice(&moe::step(&x[t * h..(t + 1) * h], &w, p.dims, k));
    }
    out
}

fn want_with(p: &Parts, x: &[f32], chosen: &[Vec<(u32, f32)>]) -> Vec<f32> {
    let w = p.reference();
    let h = p.dims.hidden;
    let mut out = vec![0.0f32; chosen.len() * h];
    for (t, list) in chosen.iter().enumerate() {
        let list: Vec<(usize, f32)> = list.iter().map(|&(e, v)| (e as usize, v)).collect();
        let row = moe::step_with_routing(&x[t * h..(t + 1) * h], &w, p.dims, &list);
        out[t * h..(t + 1) * h].copy_from_slice(&row);
    }
    out
}

#[test]
fn decode_matches_the_reference() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Moe::new(&dev, &module).unwrap();
    for p in [Parts::new(TINY, 61), Parts::new(ASYM, 63), Parts::new(REAL, 62)] {
        let d = p.dims;
        let device = OnDevice::new(&dev, &p);
        let w = device.weights(d);
        let mut rng = Lcg(600);
        let x = rng.vec(d.hidden, 1.0);
        let chosen = route_tokens(&p, &x, 1);
        let (dx, dout) = (upload(&dev, &x), sentinel(&dev, d.hidden));
        kernels.decode(&w, Floats::first(&dx, d.hidden), &chosen[0], Floats::first(&dout, d.hidden)).unwrap();
        let got = download(&dev, &dout, d.hidden);
        tail_is_intact(&dev, &dout, d.hidden, "moe::decode");
        let want = want_tokens(&p, &x, 1);
        let worst = close(&got, &want, 5e-4, "moe::decode");
        println!("decode {}: worst relative difference {worst}", d.hidden);
        assert!(worst <= 1e-4, "moe::decode: worst relative difference {worst} is past 1e-4");
        // The router picked more than one expert, or this compares nothing.
        assert!(chosen[0].len() > 1);
        dev.free(dx).unwrap();
        dev.free(dout).unwrap();
        device.free(&dev);
    }
}

#[test]
fn grouped_prefill_matches_the_reference() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Moe::new(&dev, &module).unwrap();
    for p in [Parts::new(TINY, 71), Parts::new(REAL, 72)] {
        let d = p.dims;
        let device = OnDevice::new(&dev, &p);
        let w = device.weights(d);
        let mut rng = Lcg(700);
        for n in [4, 16, 64] {
            let x = rng.vec(n * d.hidden, 1.0);
            let chosen = route_tokens(&p, &x, n);
            let (dx, dout) = (upload(&dev, &x), sentinel(&dev, n * d.hidden));
            kernels.prefill(&w, Floats::first(&dx, n * d.hidden), &chosen, Floats::first(&dout, n * d.hidden)).unwrap();
            let got = download(&dev, &dout, n * d.hidden);
            tail_is_intact(&dev, &dout, n * d.hidden, "moe::prefill");
            let want = want_tokens(&p, &x, n);
            let worst = close(&got, &want, 5e-4, &format!("moe::prefill for {n} tokens"));
            println!("prefill {}: {n} tokens, worst relative difference {worst}", d.hidden);
            assert!(worst <= 1e-4, "moe::prefill: worst relative difference {worst} is past 1e-4");
            dev.free(dx).unwrap();
            dev.free(dout).unwrap();
        }
        device.free(&dev);
    }
}

/// The expert choices the issue names: every token on one expert, and disjoint experts.
/// Both paths must still agree with the reference.
#[test]
fn expert_choices_match_the_reference() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Moe::new(&dev, &module).unwrap();
    let p = Parts::new(TINY, 81);
    let d = p.dims;
    let device = OnDevice::new(&dev, &p);
    let w = device.weights(d);
    let mut rng = Lcg(800);
    let n = 8;
    let x = rng.vec(n * d.hidden, 1.0);
    let same = vec![vec![(3u32, 0.4), (6u32, 0.6)]; n];
    let disjoint: Vec<Vec<(u32, f32)>> = (0..n).map(|t| vec![(t as u32 % d.experts as u32, 1.0)]).collect();
    for (what, chosen) in [("one expert", same), ("disjoint experts", disjoint)] {
        let (dx, dout) = (upload(&dev, &x), sentinel(&dev, n * d.hidden));
        kernels.prefill(&w, Floats::first(&dx, n * d.hidden), &chosen, Floats::first(&dout, n * d.hidden)).unwrap();
        let got = download(&dev, &dout, n * d.hidden);
        tail_is_intact(&dev, &dout, n * d.hidden, what);
        let want = want_with(&p, &x, &chosen);
        let worst = close(&got, &want, 5e-4, what);
        println!("prefill {what}: worst relative difference {worst}");
        assert!(worst <= 1e-4, "{what}: worst relative difference {worst} is past 1e-4");
        dev.free(dx).unwrap();
        dev.free(dout).unwrap();
    }
    device.free(&dev);
}

/// The shared expert's sigmoid gate at its two ends: nearly closed and nearly open. The
/// shared path still has to agree with the reference, and it must not vanish.
#[test]
fn shared_gate_matches_the_reference() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Moe::new(&dev, &module).unwrap();
    let d = TINY;
    let n = 4;
    let mut rng = Lcg(900);
    let mut x = rng.vec(n * d.hidden, 1.0);
    // The gate reads one column, which every token holds positive, so its sign decides the
    // sigmoid for every token instead of depending on that token's mean.
    for t in 0..n {
        x[t * d.hidden] = 1.0;
    }
    let mut ends = Vec::new();
    for (what, value) in [("closed", -1.0e4f32), ("open", 1.0e4f32)] {
        let mut p = Parts::new(d, 91);
        let mut gate = vec![0.0f32; d.hidden];
        gate[0] = value;
        p.shared_expert_gate = gate.iter().flat_map(|v| f32_to_bf16(*v).to_le_bytes()).collect();
        let device = OnDevice::new(&dev, &p);
        let w = device.weights(d);
        let chosen = route_tokens(&p, &x, n);
        let (dx, dout) = (upload(&dev, &x), sentinel(&dev, n * d.hidden));
        kernels.prefill(&w, Floats::first(&dx, n * d.hidden), &chosen, Floats::first(&dout, n * d.hidden)).unwrap();
        let got = download(&dev, &dout, n * d.hidden);
        tail_is_intact(&dev, &dout, n * d.hidden, &format!("shared gate {what}"));
        let want = want_tokens(&p, &x, n);
        let worst = close(&got, &want, 5e-4, &format!("shared gate {what}"));
        println!("shared gate {what}: worst relative difference {worst}");
        assert!(worst <= 1e-4, "shared gate {what}: worst relative difference {worst} is past 1e-4");
        dev.free(dx).unwrap();
        dev.free(dout).unwrap();
        device.free(&dev);
        ends.push((what, got));
    }
    let (closed, open) = (ends[0].1.clone(), ends[1].1.clone());
    let gap = closed.iter().zip(&open).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(gap > 1e-3, "the shared expert's gate changed nothing: {gap} between closed and open");
}

#[test]
fn refuses_bad_shapes() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Moe::new(&dev, &module).unwrap();
    let p = Parts::new(TINY, 101);
    let d = p.dims;
    let device = OnDevice::new(&dev, &p);
    let good = device.weights(d);
    let (a, b) = (dev.alloc(4 * d.hidden * 4).unwrap(), dev.alloc(4 * d.hidden * 4).unwrap());
    let f = Floats::first;
    let refused = |what: &str, r: Result<(), CudaError>| {
        assert!(matches!(r, Err(CudaError::Refused(_))), "{what} was not refused")
    };
    let chosen = vec![vec![(0u32, 1.0)]];
    refused(
        "an input shorter than the hidden state",
        kernels.prefill(&good, f(&a, d.hidden - 1), &chosen, f(&b, d.hidden)),
    );
    refused("no tokens", kernels.prefill(&good, f(&a, 0), &[], f(&b, 0)));
    refused("a token with no expert", kernels.prefill(&good, f(&a, d.hidden), &[vec![]], f(&b, d.hidden)));
    refused(
        "an expert outside the layer",
        kernels.prefill(&good, f(&a, d.hidden), &[vec![(d.experts as u32, 1.0)]], f(&b, d.hidden)),
    );
    refused("an output over the input", kernels.prefill(&good, f(&a, d.hidden), &chosen, f(&a, d.hidden)));
    refused(
        "a token naming one expert twice",
        kernels.prefill(&good, f(&a, d.hidden), &[vec![(0, 1.0), (0, 0.5)]], f(&b, d.hidden)),
    );
    refused(
        "an output over a shared weight",
        kernels.prefill(&good, f(&a, d.hidden), &chosen, f(&device.shared_down, d.hidden)),
    );
    refused("no chosen experts", kernels.decode(&good, f(&a, d.hidden), &[], f(&b, d.hidden)));
    refused(
        "more experts than the layer has",
        kernels.decode(&good, f(&a, d.hidden), &vec![(0, 1.0); d.experts + 1], f(&b, d.hidden)),
    );
    refused(
        "an expert outside the layer",
        kernels.decode(&good, f(&a, d.hidden), &[(d.experts as u32, 1.0)], f(&b, d.hidden)),
    );
    refused(
        "an output over a shared weight",
        kernels.decode(&good, f(&a, d.hidden), &[(0, 1.0)], f(&device.shared_up, d.hidden)),
    );
    refused(
        "a token naming one expert twice",
        kernels.decode(&good, f(&a, d.hidden), &[(0, 1.0), (0, 0.5)], f(&b, d.hidden)),
    );

    let mut wrong =
        Stacked { buffer: &device.gate_up, at: 0, experts: d.experts, rows: 2 * d.intermediate + 1, cols: d.hidden };
    let mut w = device.weights(d);
    w.gate_up = wrong;
    refused(
        "a gate and up tensor of the wrong shape",
        kernels.decode(&w, f(&a, d.hidden), &[(0, 1.0)], f(&b, d.hidden)),
    );
    wrong = Stacked { buffer: &device.down, at: 1, experts: d.experts, rows: d.hidden, cols: d.intermediate };
    let mut w = device.weights(d);
    w.down = wrong;
    refused("an expert stack at an odd byte", kernels.decode(&w, f(&a, d.hidden), &[(0, 1.0)], f(&b, d.hidden)));
    let mut w = device.weights(d);
    w.shared_down =
        Bf16Matrix { buffer: &device.shared_down, offset: 0, rows: d.hidden, cols: d.shared_intermediate - 1 };
    let probe = sentinel(&dev, d.hidden);
    refused(
        "a shared matrix of the wrong shape",
        kernels.decode(&w, f(&a, d.hidden), &[(0, 1.0)], f(&probe, d.hidden)),
    );
    let untouched = download(&dev, &probe, d.hidden + TAIL);
    assert_eq!(untouched, vec![SENTINEL; d.hidden + TAIL], "a refused decode wrote into its output");
    dev.free(probe).unwrap();

    device.free(&dev);
    dev.free(a).unwrap();
    dev.free(b).unwrap();
}

#[test]
fn fused_shared_batch_matches_cpu_for_single_and_multi_token() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let kernels = Moe::new(&dev, &module).unwrap();
    let shapes = [
        (Dims { hidden: 256, experts: 4, intermediate: 64, shared_intermediate: 64 }, [1usize, 3, 8]),
        // Exercises the 64-thread `moe_shared_gate_up_silu` wave-tail path and `moe_shared_down_add_r2`.
        (Dims { hidden: 512, experts: 2, intermediate: 64, shared_intermediate: 256 }, [1usize, 3, 8]),
    ];
    for (shape_idx, (dims, batches)) in shapes.into_iter().enumerate() {
        let p = Parts::new(dims, 99 + shape_idx as u64 * 17);
        let device = OnDevice::new(&dev, &p);
        let w = device.weights(dims);
        let mut rng = Lcg(990 + shape_idx as u64 * 31);
        for batch in batches {
            let x = rng.vec(batch * dims.hidden, 1.0);
            let init = rng.vec(batch * dims.hidden, 0.5);
            let dx = upload(&dev, &x);
            let dout = sentinel(&dev, batch * dims.hidden);
            let init_raw: Vec<u8> = init.iter().flat_map(|v| v.to_le_bytes()).collect();
            dev.upload(&dout, &init_raw).unwrap();
            let dgate = dev.alloc(batch * dims.shared_intermediate * 4).unwrap();
            let dscale = dev.alloc(batch * 4).unwrap();

            kernels
                .shared_batch(
                    dims,
                    w.shared_gate,
                    w.shared_up,
                    w.shared_down,
                    w.shared_expert_gate,
                    Floats::first(&dx, batch * dims.hidden),
                    &dgate,
                    &dscale,
                    Floats::first(&dout, batch * dims.hidden),
                    batch,
                )
                .unwrap();
            let got = download(&dev, &dout, batch * dims.hidden);
            tail_is_intact(&dev, &dout, batch * dims.hidden, "moe_bf16::shared_batch");

            let mut want = init.clone();
            let si = dims.shared_intermediate;
            let h = dims.hidden;
            let bf16_row = |bytes: &[u8], row: usize, cols: usize, xv: &[f32]| -> f32 {
                let start = row * cols * 2;
                (0..cols)
                    .map(|c| {
                        let bits = u16::from_le_bytes([bytes[start + 2 * c], bytes[start + 2 * c + 1]]);
                        dluth_core::bf16_to_f32(bits) * xv[c]
                    })
                    .sum()
            };
            for t in 0..batch {
                let xt = &x[t * h..(t + 1) * h];
                let s_logit = bf16_row(&p.shared_expert_gate, 0, h, xt);
                let s = 1.0 / (1.0 + (-s_logit).exp());
                let mut gated = vec![0.0f32; si];
                for (r, slot) in gated.iter_mut().enumerate().take(si) {
                    let g = bf16_row(&p.shared_gate, r, h, xt);
                    let u = bf16_row(&p.shared_up, r, h, xt);
                    *slot = (g / (1.0 + (-g).exp())) * u;
                }
                for r in 0..h {
                    want[t * h + r] += s * bf16_row(&p.shared_down, r, si, &gated);
                }
            }
            let worst = close(&got, &want, 5e-4, &format!("moe_bf16::shared_batch h={h} si={si} batch={batch}"));
            assert!(worst <= 2e-4, "moe_bf16::shared_batch h={h} si={si} batch={batch}: worst {worst}");
            for b in [dx, dout, dgate, dscale] {
                dev.free(b).unwrap();
            }
        }
        device.free(&dev);
    }
    assert_eq!(dev.live_buffers(), 0);
}

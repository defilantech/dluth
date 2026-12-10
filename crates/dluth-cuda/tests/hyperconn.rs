//! Four-stream hyper-connections on the GPU against `dluth_kernels::hyperconn`.
//! GPU tests; they need an NVIDIA GPU of the architecture the kernels were built for.

use dluth_core::{Backend, Buffer};
use dluth_cuda::floats::Floats;
use dluth_cuda::hyperconn::Hyper;
use dluth_cuda::{CudaDevice, CudaError, Module};
use dluth_kernels::hyperconn;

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

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {} values, expected {}", got.len(), want.len());
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        assert!((a - b).abs() <= tol * 1.0f32.max(b.abs()), "{what}: index {i} is {a}, expected {b} (tolerance {tol})");
    }
}

/// One cell of the matrix: the shapes and the buffers both sides read.
struct Case {
    hyper: Vec<f32>,
    norm: Vec<f32>,
    down: Vec<f32>,
    up: Vec<f32>,
    block: Vec<f32>,
    y: Vec<f32>,
    mixer_norm: Vec<f32>,
    mixer_down: Vec<f32>,
    mixer_up: Vec<f32>,
}

fn case(hc: usize, hidden: usize, lowrank: usize, batch: usize, seed: u64) -> Case {
    let mut rng = Lcg(seed);
    Case {
        hyper: rng.vec(batch * hc * hidden, 1.0),
        norm: rng.vec(hc * hidden, 0.5),
        down: rng.vec(lowrank * hc * hidden, 0.02),
        up: rng.vec(hc * hidden * lowrank, 0.05),
        block: rng.vec(hc * hc * hidden, 0.02),
        y: rng.vec(batch * hidden, 1.0),
        mixer_norm: rng.vec(hc * hidden, 0.5),
        mixer_down: rng.vec(lowrank * hc * hidden, 0.02),
        mixer_up: rng.vec(hc * hidden * lowrank, 0.05),
    }
}

// The issue's four cells, plus a second stream count so an `hc == 4` hardcode would not
// survive.
const CELLS: [(usize, usize, usize, usize); 5] =
    [(4, 32, 8, 1), (4, 32, 8, 17), (2, 32, 8, 3), (4, 2048, 256, 1), (4, 2048, 256, 64)];

#[test]
fn mix_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let hyper = Hyper::new(&dev, &module).unwrap();
    for (cell, (hc, hidden, lowrank, batch)) in CELLS.iter().copied().enumerate() {
        let c = case(hc, hidden, lowrank, batch, 100 + cell as u64);
        let d = hyperconn::Dims { hc, hidden, lowrank };
        let d_hyper = upload(&dev, &c.hyper);
        let d_norm = upload(&dev, &c.norm);
        let d_down = upload(&dev, &c.down);
        let d_up = upload(&dev, &c.up);
        let d_out = sentinel(&dev, batch * hidden);
        hyper
            .mix(
                Floats::first(&d_hyper, batch * hc * hidden),
                Floats::first(&d_norm, hc * hidden),
                Floats::first(&d_down, lowrank * hc * hidden),
                Floats::first(&d_up, hc * hidden * lowrank),
                Floats::first(&d_out, batch * hidden),
                hc,
                hidden,
                lowrank,
                batch,
                1e-6,
            )
            .unwrap();
        let got = download(&dev, &d_out, batch * hidden);
        let mut want = vec![0.0f32; batch * hidden];
        let mut normed = vec![0.0f32; hc * hidden];
        for t in 0..batch {
            hyperconn::mix(
                &c.hyper[t * hc * hidden..(t + 1) * hc * hidden],
                &c.norm,
                &c.down,
                &c.up,
                d,
                1e-6,
                &mut normed,
                &mut want[t * hidden..(t + 1) * hidden],
            );
        }
        close(&got, &want, 1e-4, "hyperconn::mix");
        tail_is_intact(&dev, &d_out, batch * hidden, "hyperconn::mix");
        dev.free(d_hyper).unwrap();
        dev.free(d_norm).unwrap();
        dev.free(d_down).unwrap();
        dev.free(d_up).unwrap();
        dev.free(d_out).unwrap();
    }
}

#[test]
fn inject_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let hyper = Hyper::new(&dev, &module).unwrap();
    for (cell, (hc, hidden, lowrank, batch)) in CELLS.iter().copied().enumerate() {
        let c = case(hc, hidden, lowrank, batch, 200 + cell as u64);
        let d = hyperconn::Dims { hc, hidden, lowrank };
        let d_hyper = upload(&dev, &c.hyper);
        let d_y = upload(&dev, &c.y);
        let d_norm = upload(&dev, &c.norm);
        let d_block = upload(&dev, &c.block);
        let d_out = sentinel(&dev, batch * hc * hidden);
        hyper
            .inject(
                Floats::first(&d_hyper, batch * hc * hidden),
                Floats::first(&d_y, batch * hidden),
                Floats::first(&d_norm, hc * hidden),
                Floats::first(&d_block, hc * hc * hidden),
                Floats::first(&d_out, batch * hc * hidden),
                hc,
                hidden,
                batch,
                1e-6,
            )
            .unwrap();
        let got = download(&dev, &d_out, batch * hc * hidden);
        let mut want = vec![0.0f32; batch * hc * hidden];
        let mut normed = vec![0.0f32; hc * hidden];
        for t in 0..batch {
            hyperconn::inject(
                &c.hyper[t * hc * hidden..(t + 1) * hc * hidden],
                &c.y[t * hidden..(t + 1) * hidden],
                &c.norm,
                &c.block,
                d,
                1e-6,
                &mut normed,
                &mut want[t * hc * hidden..(t + 1) * hc * hidden],
            );
        }
        close(&got, &want, 1e-4, "hyperconn::inject");
        tail_is_intact(&dev, &d_out, batch * hc * hidden, "hyperconn::inject");
        dev.free(d_hyper).unwrap();
        dev.free(d_y).unwrap();
        dev.free(d_norm).unwrap();
        dev.free(d_block).unwrap();
        dev.free(d_out).unwrap();
    }
}

#[test]
fn final_mix_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let hyper = Hyper::new(&dev, &module).unwrap();
    for (cell, (hc, hidden, lowrank, batch)) in CELLS.iter().copied().enumerate() {
        let c = case(hc, hidden, lowrank, batch, 300 + cell as u64);
        let d = hyperconn::Dims { hc, hidden, lowrank };
        let d_hyper = upload(&dev, &c.hyper);
        let d_norm = upload(&dev, &c.mixer_norm);
        let d_down = upload(&dev, &c.mixer_down);
        let d_up = upload(&dev, &c.mixer_up);
        let d_out = sentinel(&dev, batch * hidden);
        hyper
            .final_mix(
                Floats::first(&d_hyper, batch * hc * hidden),
                Floats::first(&d_norm, hc * hidden),
                Floats::first(&d_down, lowrank * hc * hidden),
                Floats::first(&d_up, hc * hidden * lowrank),
                Floats::first(&d_out, batch * hidden),
                hc,
                hidden,
                lowrank,
                batch,
                1e-6,
            )
            .unwrap();
        let got = download(&dev, &d_out, batch * hidden);
        let mut want = vec![0.0f32; batch * hidden];
        let mut normed = vec![0.0f32; hc * hidden];
        for t in 0..batch {
            hyperconn::final_mix(
                &c.hyper[t * hc * hidden..(t + 1) * hc * hidden],
                &c.mixer_norm,
                &c.mixer_down,
                &c.mixer_up,
                d,
                1e-6,
                &mut normed,
                &mut want[t * hidden..(t + 1) * hidden],
            );
        }
        close(&got, &want, 1e-4, "hyperconn::final_mix");
        tail_is_intact(&dev, &d_out, batch * hidden, "hyperconn::final_mix");
        dev.free(d_hyper).unwrap();
        dev.free(d_norm).unwrap();
        dev.free(d_down).unwrap();
        dev.free(d_up).unwrap();
        dev.free(d_out).unwrap();
    }
}

#[test]
fn init_streams_repeats_the_embedding() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let hyper = Hyper::new(&dev, &module).unwrap();
    let mut rng = Lcg(400);
    let (hc, hidden, batch) = (4, 32, 3);
    let embedding = rng.vec(batch * hidden, 1.0);
    let d_embedding = upload(&dev, &embedding);
    let d_out = sentinel(&dev, batch * hc * hidden);
    hyper
        .init_streams(
            Floats::first(&d_embedding, batch * hidden),
            Floats::first(&d_out, batch * hc * hidden),
            hc,
            batch,
        )
        .unwrap();
    let got = download(&dev, &d_out, batch * hc * hidden);
    tail_is_intact(&dev, &d_out, batch * hc * hidden, "hc_init_streams");
    let mut want = vec![0.0f32; batch * hc * hidden];
    for t in 0..batch {
        hyperconn::init_streams(
            &embedding[t * hidden..(t + 1) * hidden],
            hc,
            &mut want[t * hc * hidden..(t + 1) * hc * hidden],
        );
    }
    assert_eq!(got, want);
    dev.free(d_embedding).unwrap();
    dev.free(d_out).unwrap();
}

#[test]
fn refuses_bad_shapes_and_overlap() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let hyper = Hyper::new(&dev, &module).unwrap();
    let (a, b, c) = (dev.alloc(64 * 4).unwrap(), dev.alloc(64 * 4).unwrap(), dev.alloc(256 * 4).unwrap());
    let f = Floats::first;
    let refused = |what: &str, names: &str, r: Result<(), CudaError>| match r {
        Err(CudaError::Refused(message)) => {
            assert!(message.contains(names), "{what} was refused with {message}, not by {names}")
        }
        _ => panic!("{what} was not refused"),
    };
    refused(
        "an output over the streams",
        "hyperconn::mix",
        hyper.mix(f(&a, 8), f(&b, 8), f(&b, 16), f(&b, 16), Floats { buffer: &a, at: 0, len: 2 }, 4, 2, 2, 1, 1e-6),
    );
    refused(
        "a down matrix too short",
        "hyperconn::mix",
        hyper.mix(f(&a, 8), f(&b, 8), f(&b, 15), f(&b, 16), f(&c, 2), 4, 2, 2, 1, 1e-6),
    );
    refused(
        "an output over the down matrix",
        "hyperconn::mix",
        hyper.mix(f(&a, 8), f(&b, 8), f(&b, 16), f(&b, 16), f(&b, 2), 4, 2, 2, 1, 1e-6),
    );
    refused(
        "no low rank",
        "hyperconn::mix",
        hyper.mix(f(&a, 8), f(&b, 8), f(&b, 16), f(&b, 16), f(&c, 2), 4, 2, 0, 1, 1e-6),
    );
    refused(
        "a negative eps",
        "hc_group_norm",
        hyper.mix(f(&a, 8), f(&b, 8), f(&b, 16), f(&b, 16), f(&c, 2), 4, 2, 2, 1, -1.0),
    );
    refused(
        "an output over the streams",
        "hyperconn::inject",
        hyper.inject(f(&a, 8), f(&b, 2), f(&b, 8), f(&b, 32), f(&a, 8), 4, 2, 1, 1e-6),
    );
    refused(
        "a block of the wrong shape",
        "hyperconn::inject",
        hyper.inject(f(&a, 8), f(&b, 2), f(&b, 8), f(&b, 31), f(&c, 8), 4, 2, 1, 1e-6),
    );
    refused("an output the streams do not divide", "hc_init_streams", hyper.init_streams(f(&a, 5), f(&c, 21), 4, 1));
    refused("an output over the embedding", "hc_init_streams", hyper.init_streams(f(&a, 4), f(&a, 16), 4, 1));
    dev.free(a).unwrap();
    dev.free(b).unwrap();
    dev.free(c).unwrap();
}

#[test]
fn fused_bf16_down_block_and_up_sigmoid_mean_match_cpu() {
    use dluth_core::{bf16_to_f32, f32_to_bf16};
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let hyper = Hyper::new(&dev, &module).unwrap();
    // Covers both the Qwen4 4-way MLP fast path (hc=4, lowrank=256, segs=32) and multi-token
    // weight reuse (batch=3) with and without trailing block-inject rows.
    for (hc, hidden, lowrank, batch, with_block) in
        [(4, 256, 256, 1, true), (4, 256, 256, 3, true), (4, 64, 64, 2, false)]
    {
        let mut rng = Lcg(900 + batch as u64 * 17 + hidden as u64);
        let hc_hidden = hc * hidden;
        let normed = rng.vec(batch * hc_hidden, 1.0);
        let quantize = |v: &[f32]| -> (Vec<f32>, Vec<u8>) {
            let q: Vec<f32> = v.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
            let raw: Vec<u8> = q.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
            (q, raw)
        };
        let (down_q, down_raw) = quantize(&rng.vec(lowrank * hc_hidden, 0.2));
        let (block_q, block_raw) = quantize(&rng.vec(hc * hc_hidden, 0.2));
        let (up_q, up_raw) = quantize(&rng.vec(hc_hidden * lowrank, 0.2));
        let mut db_raw = down_raw;
        if with_block {
            db_raw.extend_from_slice(&block_raw);
        }
        let d_db = dev.alloc(db_raw.len()).unwrap();
        dev.upload(&d_db, &db_raw).unwrap();
        let d_up = dev.alloc(up_raw.len()).unwrap();
        dev.upload(&d_up, &up_raw).unwrap();
        let d_normed = upload(&dev, &normed);
        let d_low = sentinel(&dev, batch * lowrank);
        let d_logits = if with_block { Some(sentinel(&dev, batch * hc)) } else { None };
        let d_out = sentinel(&dev, batch * hidden);

        hyper
            .down_block_silu_bf16(
                &d_db,
                Floats::first(&d_normed, batch * hc_hidden),
                Floats::first(&d_low, batch * lowrank),
                d_logits.as_ref().map(|b| Floats::first(b, batch * hc)),
                lowrank,
                if with_block { hc } else { 0 },
                hc_hidden,
                hc,
                batch,
            )
            .unwrap();
        hyper
            .up_sigmoid_mean_bf16(
                &d_up,
                Floats::first(&d_low, batch * lowrank),
                Floats::first(&d_normed, batch * hc_hidden),
                Floats::first(&d_out, batch * hidden),
                hc,
                hidden,
                lowrank,
                batch,
            )
            .unwrap();

        let got_low = download(&dev, &d_low, batch * lowrank);
        let got_out = download(&dev, &d_out, batch * hidden);
        tail_is_intact(&dev, &d_low, batch * lowrank, "hc_down_block_silu_bf16");
        tail_is_intact(&dev, &d_out, batch * hidden, "hc_up_sigmoid_mean_bf16");

        let mut want_low = vec![0.0f32; batch * lowrank];
        let mut want_logits = vec![0.0f32; batch * hc];
        let mut want_out = vec![0.0f32; batch * hidden];
        for b in 0..batch {
            let nb = &normed[b * hc_hidden..(b + 1) * hc_hidden];
            for r in 0..lowrank {
                let s: f32 = (0..hc_hidden).map(|c| down_q[r * hc_hidden + c] * nb[c]).sum();
                let v = s / hc as f32;
                want_low[b * lowrank + r] = v / (1.0 + (-v).exp());
            }
            if with_block {
                for g in 0..hc {
                    want_logits[b * hc + g] = (0..hc_hidden).map(|c| block_q[g * hc_hidden + c] * nb[c]).sum();
                }
            }
            for i in 0..hidden {
                let mut acc = 0.0f32;
                for g in 0..hc {
                    let row = g * hidden + i;
                    let dot: f32 = (0..lowrank).map(|r| up_q[row * lowrank + r] * want_low[b * lowrank + r]).sum();
                    let w = 1.0 / (1.0 + (-dot).exp());
                    acc += w * nb[row];
                }
                want_out[b * hidden + i] = acc / hc as f32;
            }
        }
        close(&got_low, &want_low, 1e-3, "hc_down_block_silu_bf16 low");
        close(&got_out, &want_out, 1e-3, "hc_up_sigmoid_mean_bf16 out");
        if let Some(ref dl) = d_logits {
            let got_logits = download(&dev, dl, batch * hc);
            tail_is_intact(&dev, dl, batch * hc, "hc_down_block_silu_bf16 logits");
            close(&got_logits, &want_logits, 1e-3, "hc_down_block_silu_bf16 logits");
        }
        for b in [d_db, d_up, d_normed, d_low, d_out].into_iter().chain(d_logits) {
            dev.free(b).unwrap();
        }
    }
    assert_eq!(dev.live_buffers(), 0);
}

#[test]
fn split_down_block_silu_matches_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let hyper = Hyper::new(&dev, &module).unwrap();
    let mut rng = Lcg(1337);
    let (hc, lowrank, batch) = (4, 64, 5);
    let block_rows = hc;
    let total_rows = lowrank + block_rows;
    let combined = rng.vec(batch * total_rows, 2.0);
    let d_combined = upload(&dev, &combined);
    let d_low = sentinel(&dev, batch * lowrank);
    let d_logits = sentinel(&dev, batch * block_rows);

    hyper
        .split_down_block_silu(
            Floats::first(&d_combined, batch * total_rows),
            Floats::first(&d_low, batch * lowrank),
            Floats::first(&d_logits, batch * block_rows),
            lowrank,
            block_rows,
            hc,
            batch,
        )
        .unwrap();

    let got_low = download(&dev, &d_low, batch * lowrank);
    let got_logits = download(&dev, &d_logits, batch * block_rows);
    tail_is_intact(&dev, &d_low, batch * lowrank, "hc_split_down_block_silu low");
    tail_is_intact(&dev, &d_logits, batch * block_rows, "hc_split_down_block_silu logits");

    let mut want_low = vec![0.0f32; batch * lowrank];
    let mut want_logits = vec![0.0f32; batch * block_rows];
    for b in 0..batch {
        let row = &combined[b * total_rows..(b + 1) * total_rows];
        for r in 0..lowrank {
            let v = row[r] / hc as f32;
            want_low[b * lowrank + r] = v / (1.0 + (-v).exp());
        }
        want_logits[b * block_rows..(b + 1) * block_rows].copy_from_slice(&row[lowrank..total_rows]);
    }
    close(&got_low, &want_low, 1e-5, "hc_split_down_block_silu low");
    close(&got_logits, &want_logits, 1e-6, "hc_split_down_block_silu logits");

    for b in [d_combined, d_low, d_logits] {
        dev.free(b).unwrap();
    }
    assert_eq!(dev.live_buffers(), 0);
}

#[test]
fn up_sigmoid_mean_bf16_wide_matches_cpu() {
    use dluth_core::{bf16_to_f32, f32_to_bf16};

    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let hyper = Hyper::new(&dev, &module).unwrap();

    // Cover non-multiple-of-32 lowrank (16, 48), non-multiple-of-64 hidden (16, 48),
    // non-power-of-two/varied hc (2, 4), unaligned batches (17, 65, 130), and real Qwen4 shape.
    let shapes: [(usize, usize, usize, usize); 4] =
        [(2, 16, 16, 17), (4, 48, 48, 65), (4, 128, 32, 130), (4, 2048, 256, 70)];

    for (idx, (hc, hidden, lowrank, batch)) in shapes.into_iter().enumerate() {
        let mut rng = Lcg(2026 + idx as u64);
        let hc_hidden = hc * hidden;
        let low = rng.vec(batch * lowrank, 1.5);
        let normed = rng.vec(batch * hc_hidden, 1.0);
        let up_f = rng.vec(hc_hidden * lowrank, 0.2);
        let up_q: Vec<f32> = up_f.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect();
        let up_raw: Vec<u8> = up_q.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();

        let d_up = dev.alloc(up_raw.len()).unwrap();
        dev.upload(&d_up, &up_raw).unwrap();
        let d_low = upload(&dev, &low);
        let d_normed = upload(&dev, &normed);
        let d_out = sentinel(&dev, batch * hidden);

        dev.time_kernels(true);
        hyper
            .up_sigmoid_mean_bf16_wide(
                &d_up,
                Floats::first(&d_low, batch * lowrank),
                Floats::first(&d_normed, batch * hc_hidden),
                Floats::first(&d_out, batch * hidden),
                hc,
                hidden,
                lowrank,
                batch,
            )
            .unwrap();
        let times = dev.kernel_times();
        dev.time_kernels(false);
        assert!(
            times.keys().any(|(k, _)| k == "hc_up_sigmoid_mean_bf16_wide"),
            "expected hc_up_sigmoid_mean_bf16_wide to launch"
        );

        let got = download(&dev, &d_out, batch * hidden);
        tail_is_intact(&dev, &d_out, batch * hidden, "hc_up_sigmoid_mean_bf16_wide");

        let mut want = vec![0.0f32; batch * hidden];
        for b in 0..batch {
            let lb = &low[b * lowrank..(b + 1) * lowrank];
            let nb = &normed[b * hc_hidden..(b + 1) * hc_hidden];
            for i in 0..hidden {
                let mut acc = 0.0f32;
                for g in 0..hc {
                    let row = g * hidden + i;
                    let dot: f32 = (0..lowrank).map(|k| up_q[row * lowrank + k] * lb[k]).sum();
                    let w = 1.0 / (1.0 + (-dot).exp());
                    acc += w * nb[row];
                }
                want[b * hidden + i] = acc / hc as f32;
            }
        }
        close(
            &got,
            &want,
            1e-4,
            &format!("hc_up_sigmoid_mean_bf16_wide hc={hc} hidden={hidden} lowrank={lowrank} batch={batch}"),
        );

        for b in [d_up, d_low, d_normed, d_out] {
            dev.free(b).unwrap();
        }
    }
    assert_eq!(dev.live_buffers(), 0);
}

//! Sweeps of more positions than one launch takes (`WideOps`), on the device. A wide sweep
//! must compute what the same positions compute sixteen at a time: the expert step and
//! attention's projections for a sweep are done for the whole sweep on the tensor cores, and
//! the result differs from part after part only in the last bits.

use dluth_cuda::ops::CudaOps;
use dluth_cuda::wide::{WideOps, MAX_SWEEP};
use dluth_cuda::{CudaDevice, Module};
use dluth_model::inkling::{load_config, Inkling, Layer, Ops};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

fn tiny() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling")
}

fn tokens(count: usize) -> Vec<u32> {
    (0..count).map(|p| ((p * 37 + 11) % 256) as u32).collect()
}

/// Per kernel name and grid size: the time and the number of launches, as `CudaDevice` gathers
/// them. `KernelTimes` itself is not reachable from here, because the crate keeps `device`
/// private and exports only the device.
type KernelTimes = std::collections::HashMap<(String, u32), (std::time::Duration, usize)>;

/// The device, one test at a time: a probe times every launch and waits for the whole context,
/// so it takes the write lock for its read, and every other test shares it.
static GPU: RwLock<()> = RwLock::new(());

/// The model's own bar: four times what the reference differs from itself by, as the golden
/// tests hold it, and no tighter than the 0.02 a wide sweep's two-piece projections are
/// measured to need (this file's wide-sweep test prints its worst differences, and the real
/// model's prints its own in `inkling_golden_cuda`).
fn tolerance() -> f32 {
    let golden: serde_json::Value =
        serde_json::from_slice(&std::fs::read(tiny().join("golden.json")).unwrap()).unwrap();
    (4.0 * golden["reference_self_difference"].as_f64().unwrap() as f32).max(0.02)
}

/// One position's scores as log-probabilities.
fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = x.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
    x.iter().map(|v| v - max - log_sum).collect()
}

/// The five most likely tokens' log-probabilities against sixteen at a time: the most likely
/// within `tol`, and the five within five times that, the 0.02 top-1 and 0.1 for the five a wide
/// sweep is allowed once `tol` is floored at 0.02. The same most likely token unless the second
/// is nearly tied with it. Returns the largest difference of the most likely and of the five.
fn close_scores(got: &[f32], want: &[f32], tol: f32, what: &str) -> (f32, f32) {
    let (a, b) = (log_softmax(got), log_softmax(want));
    assert_eq!(a.len(), b.len(), "{what}");
    let mut order: Vec<usize> = (0..b.len()).collect();
    order.sort_by(|&i, &j| b[j].total_cmp(&b[i]));
    let worst = order[..5].iter().map(|&i| (a[i] - b[i]).abs()).fold(0.0f32, f32::max);
    let nearest = (a[order[0]] - b[order[0]]).abs();
    assert!(nearest < tol, "{what}: the most likely token {}, {} vs {}", order[0], a[order[0]], b[order[0]]);
    assert!(worst < 5.0 * tol, "{what}: the five most likely differ by up to {worst}");
    let top = (0..a.len()).max_by(|&i, &j| a[i].total_cmp(&a[j])).unwrap();
    assert!(top == order[0] || b[order[0]] - b[order[1]] < tol, "{what}: {top} vs {}", order[0]);
    (nearest, worst)
}

#[test]
fn a_wide_sweep_scores_close_to_what_sixteen_positions_at_a_time_score() {
    let _shared = GPU.read().unwrap_or_else(|poisoned| poisoned.into_inner());
    let dir = tiny();
    let tol = tolerance();
    let cfg = load_config(&dir).unwrap();
    let (vocab, passes) = (cfg.vocab_out, cfg.layer_passes());
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let mut plain =
        Inkling::with_ops(load_config(&dir).unwrap(), &weights, 64, CudaOps::new(&dev, &module).unwrap()).unwrap();
    let wide_ops = WideOps::new(CudaOps::new(&dev, &module).unwrap());
    let stats = wide_ops.stats();
    let mut wide = Inkling::with_ops(load_config(&dir).unwrap(), &weights, 64, wide_ops).unwrap();
    let text = tokens(60);
    // 40 positions in one sweep (16, 16 and 8), then 3, then 17 (16 and 1).
    let mut pos = 0;
    let (mut near, mut worst) = (0.0f32, 0.0f32);
    for sweep in [40, 3, 17] {
        let (before, waits) = (stats.borrow().attn_tiles, stats.borrow().waits);
        let (scores, values) = (stats.borrow().attn_score_tiles, stats.borrow().attn_value_tiles);
        let calls = stats.borrow().attn_tiled_calls;
        let got = wide.forward_tokens(&text[pos..pos + sweep], pos).unwrap();
        let parts = sweep.div_ceil(16);
        // The projections of a sweep of more than sixteen positions are one product for the
        // whole sweep, on the tensor cores; a sweep of sixteen or fewer keeps the kernels that
        // take the inputs as they are. Attention runs once in each of the model's layer
        // applications.
        let tiled = if sweep > 16 { sweep } else { 0 };
        assert_eq!(stats.borrow().attn_tiles - before, tiled * passes, "a sweep of {sweep} from position {pos}");
        // The scores and the weighted sums of a part go to the tensor cores' kernels in every
        // part of a sweep of more than one part; a sweep of one part keeps the ordinary ones.
        assert_eq!(stats.borrow().attn_score_tiles - scores, tiled * passes, "the scores of a sweep of {sweep}");
        assert_eq!(stats.borrow().attn_value_tiles - values, tiled * passes, "the values of a sweep of {sweep}");
        // The whole sweep goes to the fused kernel once in each layer application; a sweep of
        // one part keeps the kernels that take the inputs as they are.
        assert_eq!(
            stats.borrow().attn_tiled_calls - calls,
            if sweep > 16 { passes as u64 } else { 0 },
            "the tiled calls of a sweep of {sweep} from position {pos}"
        );
        // And nothing extra was read back to the host for it: each part waits once for its
        // embeddings, once in each layer application for the router's scores, and once for
        // the scores, part after part.
        assert_eq!(stats.borrow().waits - waits, parts * (passes + 2), "a sweep of {sweep} from position {pos}");
        let (mut want, mut at) = (Vec::new(), pos);
        for part in text[pos..pos + sweep].chunks(16) {
            want.extend(plain.forward_tokens(part, at).unwrap());
            at += part.len();
        }
        assert_eq!(got.len(), want.len());
        for i in 0..sweep {
            let what = format!("a sweep of {sweep} from position {pos}, position {}", pos + i);
            let (nearest, five) =
                close_scores(&got[i * vocab..(i + 1) * vocab], &want[i * vocab..(i + 1) * vocab], tol, &what);
            near = near.max(nearest);
            worst = worst.max(five);
        }
        pos += sweep;
    }
    eprintln!(
        "wide sweeps: largest log-probability difference from sixteen at a time: {near} of the most likely (bar {tol}), {worst} of the five (bar 5 times {tol})"
    );
}

#[test]
fn a_prompt_read_in_wide_sweeps_gives_the_same_text() {
    let _shared = GPU.read().unwrap_or_else(|poisoned| poisoned.into_inner());
    let dir = tiny();
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let mut plain =
        Inkling::with_ops(load_config(&dir).unwrap(), &weights, 96, CudaOps::new(&dev, &module).unwrap()).unwrap();
    let wide_ops = WideOps::new(CudaOps::new(&dev, &module).unwrap());
    let mut wide = Inkling::with_ops(load_config(&dir).unwrap(), &weights, 96, wide_ops).unwrap();
    let prompt = tokens(45);
    let want = plain.generate_greedy(&prompt, 30, u32::MAX).unwrap();
    for sweep in [45, 40, 17, 1] {
        wide.set_prompt_batch(sweep).unwrap();
        assert_eq!(wide.generate_greedy(&prompt, 30, u32::MAX).unwrap(), want, "sweeps of {sweep}");
    }
}

#[test]
fn only_the_last_sixteen_positions_part_of_a_sweep_can_be_taken_back() {
    let _shared = GPU.read().unwrap_or_else(|poisoned| poisoned.into_inner());
    let dir = tiny();
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let mut plain =
        Inkling::with_ops(load_config(&dir).unwrap(), &weights, 64, CudaOps::new(&dev, &module).unwrap()).unwrap();
    let wide_ops = WideOps::new(CudaOps::new(&dev, &module).unwrap());
    let mut wide = Inkling::with_ops(load_config(&dir).unwrap(), &weights, 64, wide_ops).unwrap();
    let text = tokens(40);
    // 37 positions are 16, 16 and 5: the last part keeps its first and gives back up to 4.
    wide.feed(&text[..37], 0).unwrap();
    let e = wide.undo(5).unwrap_err();
    assert!(matches!(e, ModelError::Capacity(_)), "{e}");
    wide.feed(&text[..37], 0).unwrap();
    wide.undo(4).unwrap();
    // The model is then as if 33 positions had been fed: the next ones score the same.
    plain.feed(&text[..16], 0).unwrap();
    plain.feed(&text[16..32], 16).unwrap();
    plain.feed(&text[32..33], 32).unwrap();
    let (got, want) =
        (wide.forward_tokens(&text[33..40], 33).unwrap(), plain.forward_tokens(&text[33..40], 33).unwrap());
    // Within the model's own bar: a sweep of 37 with projections on the tensor cores agrees
    // with the same positions sixteen at a time to the last bits or close to them.
    let (vocab, tol) = (plain.config().vocab_out, tolerance());
    for (i, (a, b)) in got.chunks_exact(vocab).zip(want.chunks_exact(vocab)).enumerate() {
        let what = format!("the scores at position {} after taking back 4 of a sweep of 37", 33 + i);
        close_scores(a, b, tol, &what);
    }
}

#[test]
fn a_sweep_of_too_many_positions_is_refused() {
    let _shared = GPU.read().unwrap_or_else(|poisoned| poisoned.into_inner());
    let dir = tiny();
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let wide_ops = WideOps::new(CudaOps::new(&dev, &module).unwrap());
    let room = MAX_SWEEP + 8;
    let mut wide = Inkling::with_ops(load_config(&dir).unwrap(), &weights, room, wide_ops).unwrap();
    let e = wide.feed(&tokens(MAX_SWEEP + 1), 0).unwrap_err();
    assert!(matches!(e, ModelError::Capacity(_)), "{e}");
    // And the model goes on as if it had not been asked.
    wide.feed(&tokens(20), 0).unwrap();
}

/// The times of every kernel in one read of 4,096 positions in sweeps of 1,024, the real model,
/// each kernel on its own, with the device to itself for the whole read. `None` when the model
/// directory is not named in `DLUTH_INKLING2_MINI`.
fn times_of_a_wide_read() -> Option<KernelTimes> {
    let dir = PathBuf::from(std::env::var("DLUTH_INKLING2_MINI").ok()?);
    // The model, the device and the guard live and drop together: the weights are gone before
    // another test takes the device.
    let _alone = GPU.write().unwrap_or_else(|poisoned| poisoned.into_inner());
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = WideOps::new(CudaOps::new(&dev, &module).unwrap());
    let mut model = Inkling::with_ops(load_config(&dir).unwrap(), &weights, 4096, ops).unwrap();
    // Token identities do not move this work: the same ids in every run keep it comparable.
    let text = tokens(4096);
    dev.time_kernels(true);
    for (i, chunk) in text.chunks(1024).enumerate() {
        model.feed(chunk, i * 1024).unwrap();
    }
    let times = dev.kernel_times();
    dev.time_kernels(false);
    Some(times)
}

/// The attention stage of a long prompt, every kernel timed on its own: on the base tree the
/// values, scores and softmax kernels of each part, here the fused kernel of each sweep, over
/// 4,096 positions in sweeps of 1,024. The bar belongs to the fused kernel, so the base tree
/// prints its stage and asserts nothing.
#[test]
fn times_the_attention_stage() {
    let Some(times) = times_of_a_wide_read() else {
        eprintln!("skip: DLUTH_INKLING2_MINI not set");
        return;
    };
    let mut stage = 0.0f64;
    let mut fused = false;
    let mut rows: Vec<(String, u32, f64, usize)> = Vec::new();
    for ((name, blocks), (time, calls)) in &times {
        if !name.contains("attn") {
            continue;
        }
        let ms = time.as_secs_f64() * 1000.0;
        stage += ms;
        fused |= name.contains("flash");
        rows.push((name.clone(), *blocks, ms, *calls));
    }
    rows.sort_by(|a, b| b.2.total_cmp(&a.2));
    for (name, blocks, ms, calls) in &rows {
        eprintln!("{name} in {blocks} blocks: {ms:.0} ms over {calls} launches");
    }
    eprintln!("the attention stage over 4,096 positions: {stage:.0} ms");
    // The issue's eight times is 471 ms; the plan's floor is three times, 1,257 ms.
    if fused {
        assert!(stage <= 1250.0, "the attention stage took {stage:.0} ms, past the 1,250 ms the plan needs");
    }
}

/// The projection stage of a long prompt, every kernel timed on its own: the packing of each
/// distinct input and the block-tiled products that read it, over 4,096 positions in sweeps of
/// 1,024. It prints its stage and asserts nothing but that both kernels were timed; the bar
/// belongs to the shape the stage is given next.
#[test]
fn times_the_projection_stage() {
    let Some(times) = times_of_a_wide_read() else {
        eprintln!("skip: DLUTH_INKLING2_MINI not set");
        return;
    };
    let mut stage = 0.0f64;
    let mut rows: Vec<(String, u32, f64, usize)> = Vec::new();
    for ((name, blocks), (time, calls)) in &times {
        if name != "bf16_pack" && name != "bf16_tiles" {
            continue;
        }
        let ms = time.as_secs_f64() * 1000.0;
        stage += ms;
        rows.push((name.clone(), *blocks, ms, *calls));
    }
    rows.sort_by(|a, b| b.2.total_cmp(&a.2));
    for (name, blocks, ms, calls) in &rows {
        eprintln!("{name} in {blocks} blocks: {ms:.0} ms over {calls} launches");
    }
    eprintln!("the projection stage over 4,096 positions: {stage:.0} ms");
    // A filter that finds one of the two and not the other would print a stage that reads as
    // fast. Both names are required, so a kernel renamed by the shape's change fails here.
    for name in ["bf16_pack", "bf16_tiles"] {
        assert!(rows.iter().any(|r| r.0 == name), "{name} was not timed");
    }
}

/// A sweep that fails after the operations have been given it leaves the pass where it was:
/// `undo` still measures the last part of the last sweep that succeeded.
#[test]
fn a_sweep_that_fails_leaves_the_pass_where_it_was() {
    let _shared = GPU.read().unwrap_or_else(|poisoned| poisoned.into_inner());
    let dir = tiny();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let mut ops = WideOps::new(CudaOps::new(&dev, &module).unwrap());
    let mut pass = ops.new_pass(&cfg, false, 64).unwrap();
    let table = vec![0u8; cfg.vocab * cfg.hidden * 2];
    let norm = vec![1.0f32; cfg.hidden];
    let x = ops.embed(&cfg, &table, &norm, &tokens(20)).unwrap();
    assert_eq!(x.parts().len(), 2, "20 positions are two parts");
    // The empty layer holds no weights, so the projections refuse the sweep after it has
    // been taken: nothing was committed, and one token cannot be taken back from it.
    assert!(ops.attention(&cfg, &Layer::empty(), &mut pass, [&x, &x, &x], 0).is_err(), "the empty layer was taken");
    assert!(matches!(ops.undo(&mut pass, 1), Err(ModelError::Capacity(_))), "a failed sweep widened undo");
}

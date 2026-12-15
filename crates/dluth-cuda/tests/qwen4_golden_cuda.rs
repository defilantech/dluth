//! The Qwen4 forward pass with every operation on the GPU, against the same recorded runs
//! of the reference implementation the CPU model is checked with, and the PLE table reader
//! against the mapping it replaces.
//! GPU tests; they need an NVIDIA GPU of the architecture the kernels were built for.

#[path = "../../dluth-model/tests/common/mod.rs"]
mod common;

use dluth_core::{bf16_to_f32, e2m1_to_f32, e4m3_to_f32, Backend, DType};
use dluth_cuda::floats::Floats;
use dluth_cuda::moe_nvfp4::MoeNvfp4;
use dluth_cuda::ple_io::{PleIo, PleMode, PleOpts};
use dluth_cuda::qwen4::{estimate_device_bytes, lm_tensor_names, CudaQwen4Ops};
use dluth_cuda::{CudaDevice, Module};
use dluth_model::qwen4::model::Mixer;
use dluth_model::qwen4::{load_config, Qwen4, Qwen4Config, Qwen4Cpu, Qwen4Ops, Qwen4WeightFormat};
use dluth_model::weights::Weights;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4")
}

fn golden() -> Value {
    serde_json::from_str(include_str!("../../../tests/fixtures/tiny-qwen4/golden.json")).unwrap()
}

fn open() -> (Weights, Qwen4Config) {
    let dir = fixture();
    (Weights::open_dir(&dir).unwrap(), load_config(&dir).unwrap())
}

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = x.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
    x.iter().map(|v| v - max - log_sum).collect()
}

fn argmax(x: &[f32]) -> u32 {
    (0..x.len()).max_by(|&a, &b| x[a].total_cmp(&x[b])).unwrap() as u32
}

/// The recorded top five candidates' log-probabilities, and the reference's own top choice.
fn recorded_top5(scores: &[f32], recorded: &Value, tol: f32, what: &str) {
    let ours = log_softmax(scores);
    let ids: Vec<u32> = serde_json::from_value(recorded["ids"].clone()).unwrap();
    let logprobs: Vec<f32> = serde_json::from_value(recorded["logprobs"].clone()).unwrap();
    for (&id, &lp) in ids.iter().zip(&logprobs) {
        let diff = (ours[id as usize] - lp).abs();
        assert!(diff < tol, "{what}: token {id}: log-probability {} vs reference {lp}", ours[id as usize]);
    }
    assert_eq!(argmax(scores), ids[0], "{what}: chose a different token");
}

/// The GPU's scores against the CPU oracle's, at #90 Decision 2 as amended by the
/// maintainer: the same most likely token within 0.02 (with a different top allowed only
/// where the oracle's own two candidates are closer than that) and all five of the oracle's
/// top ranks within 0.25. On Qwen4-35B-A3B, a 2e-5 BF16 KV-cache difference can cross a 1e-5
/// rank-8/9 router tie in an early MoE layer (measured at layer 7, position 32: expert 159
/// at 0.05124 vs expert 198 at 0.05123), moving the oracle's five most likely by 0.1857
/// while keeping top-1 at 0.00802.
fn close_scores(a: &[f32], b: &[f32], what: &str) -> f32 {
    assert_eq!(a.len(), b.len(), "{what}: {} against {} scores", a.len(), b.len());
    let (a, b) = (log_softmax(a), log_softmax(b));
    let mut order: Vec<usize> = (0..b.len()).collect();
    order.sort_by(|&i, &j| b[j].total_cmp(&b[i]));
    let mut worst = 0.0f32;
    for &i in &order[..5] {
        worst = worst.max((a[i] - b[i]).abs());
    }
    assert!(worst < 0.25, "{what}: the five most likely differ by {worst}");
    let top = argmax(&a);
    let lead = (a[order[0]] - b[order[0]]).abs();
    assert!(lead < 0.02, "{what}: the most likely token differs by {lead}");
    assert!(
        top == order[0] as u32 || b[order[0]] - b[order[1]] < 0.02,
        "{what}: chose {top} where the oracle chose {}",
        order[0]
    );
    worst
}

fn widen(weights: &Weights, name: &str) -> Vec<f32> {
    weights
        .bytes(name)
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| dluth_core::bf16_to_f32(u16::from_le_bytes(*c)))
        .collect()
}

fn mixer(weights: &Weights, prefix: &str, with_block: bool) -> Mixer {
    Mixer {
        norm: widen(weights, &format!("{prefix}.hc_norm.weight")),
        down: widen(weights, &format!("{prefix}.input_mix_weight_down.weight")),
        up: widen(weights, &format!("{prefix}.input_mix_weight_up.weight")),
        block: if with_block { widen(weights, &format!("{prefix}.block_inject_weight.weight")) } else { Vec::new() },
    }
}

/// A directory under the system's temporary one, removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("dluth-ple-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Writes one safetensors file holding `tensors`, each `(name, rows, row values)`, in BF16.
fn write_safetensors(path: &Path, tensors: &[(String, usize, Vec<i16>)]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, rows, values) in tensors {
        let start = data.len();
        for value in values {
            data.extend_from_slice(&dluth_core::f32_to_bf16(*value as f32).to_le_bytes());
        }
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": "BF16", "shape": [rows, values.len() / rows], "data_offsets": [start, data.len()]}),
        );
    }
    let text = Value::Object(header).to_string();
    let mut out = (text.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(text.as_bytes());
    out.extend_from_slice(&data);
    std::fs::write(path, out).unwrap();
}

/// A four-shard PLE table spread over two shard files, with the index that names them.
/// Shard `s` holds rows `[3s, 3s + 3)` of two BF16 values each, so ids 0..11 cover both
/// files and both ends of every shard.
fn sharded_ple_dir(name: &str, layer: usize) -> Scratch {
    let dir = Scratch::new(name);
    let tensor =
        |s: usize| format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
    let rows = |s: usize| -> Vec<i16> { (0..3).flat_map(|r| [(s * 3 + r) as i16, -((s * 3 + r) as i16)]).collect() };
    write_safetensors(&dir.0.join("model-a.safetensors"), &[(tensor(0), 3, rows(0)), (tensor(1), 3, rows(1))]);
    write_safetensors(&dir.0.join("model-b.safetensors"), &[(tensor(2), 3, rows(2)), (tensor(3), 3, rows(3))]);
    let mut map = serde_json::Map::new();
    for s in 0..4 {
        let file = if s < 2 { "model-a.safetensors" } else { "model-b.safetensors" };
        map.insert(tensor(s), Value::String(file.to_string()));
    }
    std::fs::write(dir.0.join("model.safetensors.index.json"), serde_json::json!({"weight_map": map}).to_string())
        .unwrap();
    dir
}

/// The same rows read through the mapping the model already holds.
fn mapped_rows(weights: &Weights, layer: usize, ids: &[usize], width: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(ids.len() * width);
    for &id in ids {
        let shard = id / 3;
        let row = id % 3;
        let name =
            format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{shard}.weight");
        let bytes = weights.bytes(&name).unwrap();
        let at = row * width * 2;
        for c in bytes[at..at + width * 2].as_chunks::<2>().0 {
            out.push(dluth_core::bf16_to_f32(u16::from_le_bytes(*c)));
        }
    }
    out
}

#[test]
fn ple_pread_gather_matches_mmap_slice() {
    let dir = sharded_ple_dir("pread", 1);
    let (_, cfg) = open();
    let weights = Weights::open_dir(&dir.0).unwrap();
    let opts = PleOpts { mode: PleMode::Positional, ..PleOpts::default() };
    let mut io = PleIo::open(&dir.0, &cfg, 1, opts).unwrap();
    assert_eq!((io.mode(), io.width(), io.rows_per_shard()), (PleMode::Positional, 2, 3));
    let ids = [0usize, 2, 3, 5, 8, 11];
    for batch in [&ids[..1], &ids[..3], &ids[..]] {
        let mut got = vec![0f32; batch.len() * 2];
        io.gather(batch, &mut got).unwrap();
        assert_eq!(got, mapped_rows(&weights, 1, batch, 2), "ids {batch:?} through positional reads");
        let mut through_slices = vec![0f32; batch.len() * 2];
        let shards: Vec<&[u8]> = (0..4)
            .map(|s| {
                weights
                    .bytes(&format!("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s}.weight"))
                    .unwrap()
            })
            .collect();
        dluth_kernels::ple::gather(&shards, 3, 2, batch, &mut through_slices);
        assert_eq!(got, through_slices, "ids {batch:?} through the reference gather");
    }
    // Three gathers of 1, 3 and 6 rows, four bytes each.
    assert_eq!(io.read_bytes(), (1 + 3 + ids.len()) as u64 * 2 * 2);
}

#[test]
fn ple_io_falls_back_to_the_mmap_slice_below_the_cap() {
    let (_, cfg) = open();
    let mut io = PleIo::open(&fixture(), &cfg, 1, PleOpts::default()).unwrap();
    assert_eq!(io.mode(), PleMode::Mapped, "the tiny fixture's table is under the cap");
    assert_eq!(io.open_files(), 0, "a mapped table holds no descriptor");
    let mut out = [0f32; 2];
    assert!(io.gather(&[0], &mut out).is_err(), "a mapped table is read through its slices");
}

#[test]
fn ple_io_refuses_a_row_outside_the_table() {
    let dir = sharded_ple_dir("outside", 1);
    let (_, cfg) = open();
    let mut io = PleIo::open(&dir.0, &cfg, 1, PleOpts { mode: PleMode::Positional, ..PleOpts::default() }).unwrap();
    let mut out = [0f32; 2];
    let e = io.gather(&[12], &mut out).unwrap_err();
    assert!(e.to_string().contains("outside the table of 12"), "{e}");
}

#[test]
fn ple_io_refuses_a_layer_without_ple() {
    let (_, cfg) = open();
    let e = PleIo::open(&fixture(), &cfg, 0, PleOpts::default()).err().expect("layer 0 has no table");
    assert!(e.to_string().contains("no PLE table"), "{e}");
}

#[test]
fn ple_io_advises_after_the_configured_pages() {
    let dir = sharded_ple_dir("advise", 1);
    let (_, cfg) = open();
    let opts = PleOpts { mode: PleMode::Positional, advise_every: 1, mapped_below: 0 };
    let mut io = PleIo::open(&dir.0, &cfg, 1, opts).unwrap();
    assert_eq!(io.open_files(), 2, "both shard files are open for positional reads");
    let mut out = [0f32; 4];
    io.gather(&[0, 1], &mut out).unwrap();
    assert_eq!(io.read_bytes(), 8);
    let advised = io.advise_if_due().unwrap();
    let expected = if cfg!(target_os = "linux") { 2 } else { 0 };
    assert_eq!(advised, expected, "one advice per shard file");
    assert_eq!(io.advices(), expected);
    assert_eq!(io.read_bytes(), 0, "the counter starts again after an advice");
    assert_eq!(io.page_bytes(), 0, "and so does the faulted-page count");
    assert_eq!(io.advise_if_due().unwrap(), 0, "nothing has been read since");
}

#[test]
fn ple_io_advises_nothing_below_the_configured_pages() {
    let dir = sharded_ple_dir("advise-gap", 1);
    let (_, cfg) = open();
    let below = PleOpts { mode: PleMode::Positional, advise_every: u64::MAX, mapped_below: 0 };
    let mut io = PleIo::open(&dir.0, &cfg, 1, below).unwrap();
    let mut out = [0f32; 4];
    io.gather(&[0, 1], &mut out).unwrap();
    assert_eq!(io.advise_if_due().unwrap(), 0, "nothing is due under the threshold");
    assert!(io.page_bytes() > 0, "nothing was due, so the count stands");
    // Two rows of four bytes fault a page each, whatever their size suggests.
    let page = io.page_size();
    assert!(io.page_bytes() >= 2 * page, "{} bytes for two rows", io.page_bytes());
    // The counters can only be cleared by crossing the threshold, and clearing them is what
    // the advice does whether or not the kernel supports it. Counted in payload bytes, the
    // same two rows are eight, so a threshold set from `page_bytes()` is unreachable for them.
    let charged = io.page_bytes();
    // One page more must not clear them: this pins the boundary itself, where a threshold of
    // `u64::MAX` only pins that nothing is due far above it.
    let above = PleOpts { mode: PleMode::Positional, advise_every: charged + 1, mapped_below: 0 };
    let mut io = PleIo::open(&dir.0, &cfg, 1, above).unwrap();
    io.gather(&[0, 1], &mut out).unwrap();
    assert_eq!(io.advise_if_due().unwrap(), 0, "one short of the threshold is not due");
    assert_eq!(io.page_bytes(), charged, "and the count stands");
    let at_the_edge = PleOpts { mode: PleMode::Positional, advise_every: charged, mapped_below: 0 };
    let mut io = PleIo::open(&dir.0, &cfg, 1, at_the_edge).unwrap();
    io.gather(&[0, 1], &mut out).unwrap();
    assert_eq!(io.page_bytes(), charged, "the same reads charge the same pages");
    let advised = io.advise_if_due().unwrap();
    let expected = if cfg!(target_os = "linux") { 2 } else { 0 };
    assert_eq!(advised, expected, "one advice per shard file");
    assert_eq!(io.page_bytes(), 0, "the threshold was reached, so the count starts again");
    assert_eq!(io.read_bytes(), 0, "and so does the payload count");
}

fn check_tiny_golden(tol: f32, label: &str) {
    let golden = golden();
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut model = Qwen4::with_ops(cfg, &weights, 64, ops).unwrap();
    let case = &golden["model"]["cases"][0];
    let report = common::check_case(&mut |token, pos| model.forward_token(token, pos).unwrap(), case, tol);
    eprintln!("{label} {}: {report:?}", case["prompt"]);
    assert_eq!(report.tokens_checked, 8, "tie at {:?}", report.tie_at);
    assert_eq!(report.tie_at, None);
}

#[test]
fn tiny_qwen4_gpu_matches_cpu_golden() {
    check_tiny_golden(0.005, "golden");
}

#[test]
fn tiny_qwen4_gpu_matches_cpu_tightly() {
    // Mutants 324 (5.89e-4) and 325 (3.33e-4) target this test; base is 3.34e-6, so 1e-4
    // sits between them and loosening it to 0.005 silently un-kills both.
    check_tiny_golden(1e-4, "golden tight");
}

#[test]
fn tiny_qwen4_batched_feed_matches_token_by_token() {
    let golden = golden();
    let case = &golden["model"]["cases"][0];
    let prompt: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
    let want: Vec<u32> = serde_json::from_value(case["generated_ids"].clone()).unwrap();
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let mut scores_seen: Option<Vec<f32>> = None;
    for width in [1usize, 7, 16, 28] {
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut model = Qwen4::with_ops(cfg.clone(), &weights, 64, ops).unwrap();
        for (i, chunk) in prompt.chunks(width).enumerate() {
            model.feed(chunk, i * width).unwrap();
        }
        assert_eq!(model.next_position(), prompt.len());
        let mut scores = model.next_scores().unwrap();
        if let Some(previous) = &scores_seen {
            // Sweeps wider than MATMAT_MAX_BATCH (16) use Bf16Tiles tensor cores (two-BF16
            // input packing), so log-probs agree tightly rather than bit-for-bit.
            let prev_lp = log_softmax(previous);
            let cur_lp = log_softmax(&scores);
            let mut order: Vec<usize> = (0..prev_lp.len()).collect();
            order.sort_by(|&a, &b| prev_lp[b].total_cmp(&prev_lp[a]));
            for &id in &order[..5] {
                let diff = (cur_lp[id] - prev_lp[id]).abs();
                assert!(diff < 0.005, "sweeps of {width} token {id}: log-prob diff {diff}");
            }
            assert_eq!(argmax(&scores), argmax(previous), "sweeps of {width}: argmax mismatch");
        }
        scores_seen.get_or_insert_with(|| scores.clone());
        let mut generated = Vec::new();
        for step in 0..want.len() {
            let next = argmax(&scores);
            recorded_top5(&scores, &case["top5"][step], 0.005, &format!("sweeps of {width}, step {step}"));
            generated.push(next);
            if next == cfg.eos_token_id || step + 1 == want.len() {
                break;
            }
            scores = model.forward_token(next, prompt.len() + step).unwrap();
        }
        assert_eq!(generated, want, "sweeps of {width}");
    }
}

#[test]
fn one_token_makes_only_the_allowed_round_trips() {
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let stats = ops.stats();
    let mut model = Qwen4::with_ops(cfg.clone(), &weights, 64, ops).unwrap();
    // The first token also copies every `f32` parameter the layers keep; the second finds
    // them all on the device.
    model.forward_token(3, 0).unwrap();
    let before = *stats.borrow();
    model.forward_token(5, 1).unwrap();
    let after = *stats.borrow();
    // One embedding row and one PLE row. Router selection stays on the device.
    assert_eq!(after.copies_in - before.copies_in, 2, "copies in");
    // Only the vocabulary's scores at `lm_head` come back to the host.
    assert_eq!(after.copies_out - before.copies_out, 1, "copies out");
    assert_eq!(after.waits - before.waits, 1, "waits");
    assert!(after.matmat > before.matmat, "the token's products run on Matmat");
}

#[test]
fn weights_are_uploaded_once() {
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let expected: usize = lm_tensor_names(&cfg).iter().map(|name| weights.bytes(name).unwrap().len()).sum();
    let mut ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    assert_eq!(ops.eager_bytes(), expected, "the manifest's stored weights are on the device before a token");
    assert_eq!(ops.weight_bytes(), expected, "and nothing else");
    let table = weights.bytes("model.language_model.embed_tokens.weight").unwrap();
    let streams = ops.embed(table, 3, &cfg).unwrap();
    let layer = mixer(&weights, "model.language_model.layers.0.attn_hyper_connection", true);
    let _ = ops.hc_mix(&cfg, &layer, &streams).unwrap();
    let after_first = ops.weight_bytes();
    assert!(after_first > expected, "the mixer's parameters are copied when first used");
    for _ in 0..3 {
        let _ = ops.hc_mix(&cfg, &layer, &streams).unwrap();
        assert_eq!(ops.weight_bytes(), after_first, "a weight handed over again is not copied again");
    }
}

#[test]
fn second_sequence_matches_the_first() {
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut model = Qwen4::with_ops(cfg.clone(), &weights, 64, ops).unwrap();
    // Twenty tokens: past the tiny model's indexer budget of 16, so the sparse query path
    // has written cache state that the reset must clear.
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 3) % cfg.vocab_size as u32).collect();
    let mut first = Vec::new();
    for (pos, &token) in tokens.iter().enumerate() {
        first = model.forward_token(token, pos).unwrap();
    }
    let mut second = Vec::new();
    for (pos, &token) in tokens.iter().enumerate() {
        second = model.forward_token(token, pos).unwrap();
    }
    assert_eq!(first, second, "reset must clear the GDN, QSA and PLE state");
}

#[test]
fn a_dropped_model_gives_every_device_buffer_back() {
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let before = dev.live_buffers();
    {
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut model = Qwen4::with_ops(cfg.clone(), &weights, 64, ops).unwrap();
        for pos in 0..12 {
            model.forward_token(((pos * 7 + 1) % cfg.vocab_size) as u32, pos).unwrap();
        }
        assert!(dev.live_buffers() > before + 50, "the model should be holding buffers while it lives");
    }
    assert_eq!(dev.live_buffers(), before);
}

#[test]
fn a_pass_and_a_vector_outliving_the_operations_are_still_given_back() {
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let before = dev.live_buffers();
    let (held, pass, inside);
    {
        let mut ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let table = weights.bytes("model.language_model.embed_tokens.weight").unwrap();
        held = ops.embed(table, 3, &cfg).unwrap();
        // Layer 1 carries the PLE table, so its pass owns a convolution history as well.
        pass = Qwen4Ops::new_pass(&mut ops, &cfg, 1, 64).unwrap();
        inside = dev.live_buffers();
    }
    let after = dev.live_buffers();
    assert!(inside > after, "the operations' weights and the pass's state went with them");
    assert!(after > before, "only the vector's buffer is left");
    // Dropping the vector after the operations are gone must still give its buffer back.
    drop(held);
    let _ = pass;
    assert_eq!(dev.live_buffers(), before, "every buffer came back after the operations were gone");
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B and a GB10"]
fn real_qwen4_gpu_matches_recorded_greedy() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qwen4-35b-a3b-greedy.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
    assert_eq!(golden["reference_dtype"], "bfloat16");
    // The recording is BF16 and disagrees with itself by this much on the chosen token; four
    // times that, never below 0.005, is the bar (the same one the CPU model is held to).
    let noise = golden["reference_self_check"]["top1"].as_f64().unwrap() as f32;
    assert!(noise > 0.0 && noise <= 0.25, "the reference's self-difference of {noise} proves nothing");
    let tol = 0.005f32.max(4.0 * noise);
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let case = &golden["cases"][0];
    let prompt: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
    let want: Vec<u32> = serde_json::from_value(case["generated_ids"].clone()).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut model = Qwen4::with_ops(cfg, &weights, prompt.len() + want.len(), ops).unwrap();
    model.feed(&prompt, 0).unwrap();
    let mut pos = prompt.len();
    let mut logits = model.next_scores().unwrap();
    let mut worst = 0.0f32;
    for (step, &expected) in want.iter().enumerate() {
        let recorded_id: u32 = serde_json::from_value(case["top5"][step]["ids"][0].clone()).unwrap();
        assert_eq!(recorded_id, expected, "the fixture is inconsistent at step {step}");
        let recorded: f32 = serde_json::from_value(case["top5"][step]["logprobs"][0].clone()).unwrap();
        assert_eq!(argmax(&logits), expected, "step {step} chose a different token");
        let diff = (log_softmax(&logits)[expected as usize] - recorded).abs();
        assert!(diff < tol, "step {step}: log-probability differs from the recording by {diff} (bar {tol})");
        worst = worst.max(diff);
        if step + 1 < want.len() {
            logits = model.forward_token(expected, pos).unwrap();
            pos += 1;
        }
    }
    eprintln!("{} recorded tokens matched within {worst} (bar {tol})", want.len());
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B and a GB10"]
fn real_qwen4_gpu_decodes_what_the_cpu_decodes() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qwen4-35b-a3b-greedy.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
    let cfg = load_config(&dir).unwrap();
    let case = &golden["cases"][0];
    let prompt: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
    let recorded: Vec<u32> = serde_json::from_value(case["generated_ids"].clone()).unwrap();
    let wanted = 3.min(recorded.len());
    let room = prompt.len() + wanted;
    // The CPU model widens the whole checkpoint to `f32` while the operations hold the stored
    // BF16 weights on the device; both at once would not fit the pool. So the CPU's scores are
    // kept and its model dropped before the device is asked for its own, and the checkpoint is
    // mapped twice rather than once: a mapping the CPU pass read through would keep its pages
    // resident for the GPU pass, where dropping the mapping gives them back.
    let cpu_scores = {
        let cpu_weights = Weights::open_dir(&dir).unwrap();
        let mut cpu = Qwen4Cpu::new(cfg.clone(), &cpu_weights, room).unwrap();
        cpu.feed(&prompt, 0).unwrap();
        let mut scores = vec![cpu.next_scores().unwrap()];
        for (pos, &token) in (prompt.len()..).zip(recorded.iter().take(wanted)) {
            cpu.feed(&[token], pos).unwrap();
            scores.push(cpu.next_scores().unwrap());
        }
        scores
    };
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut gpu = Qwen4::with_ops(cfg.clone(), &weights, room, ops).unwrap();
    gpu.feed(&prompt, 0).unwrap();
    let mut worst = close_scores(&gpu.next_scores().unwrap(), &cpu_scores[0], "after the prompt");
    for (pos, (step, &token)) in (prompt.len()..).zip(recorded.iter().take(wanted).enumerate()) {
        gpu.feed(&[token], pos).unwrap();
        worst = worst.max(close_scores(
            &gpu.next_scores().unwrap(),
            &cpu_scores[step + 1],
            &format!("after generated token {step}"),
        ));
    }
    eprintln!("the GPU stays within {worst} of the CPU model over the recorded prompt");
}

fn mem_available_kb() -> Option<u64> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            return rest.split_whitespace().next()?.parse().ok();
        }
    }
    None
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B and a GB10"]
fn real_qwen4_32k_context_fits_and_decodes_on_gb10() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    // 16 GiB of headroom: well inside the GB10's usable pool whatever else runs on it.
    let floor_kb = 16 * 1024 * 1024;
    let base = dev.live_buffers();
    for context in [8192usize, 32768] {
        let available = mem_available_kb().expect("/proc/meminfo MemAvailable");
        assert!(available > floor_kb, "only {available} kB free before the {context}-token run");
        let room = context + 16;
        assert!(
            room <= cfg.max_position_embeddings,
            "a {context}-token run needs a cache of {room}, past the model's limit of {}",
            cfg.max_position_embeddings
        );
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut model = Qwen4::with_ops(cfg.clone(), &weights, room, ops).unwrap();
        let prompt: Vec<u32> = (0..context).map(|i| ((i * 37 + 11) % cfg.vocab_size) as u32).collect();
        // The prefill advances one token at a time, so both contexts together are 40,960
        // tokens at decode speed. Expect tens of minutes on the GB10, not seconds.
        let started = std::time::Instant::now();
        model.feed(&prompt, 0).unwrap();
        let prefill = started.elapsed();
        let mut scores = model.next_scores().unwrap();
        let mut generated = 0;
        let started = std::time::Instant::now();
        for step in 0..16 {
            assert!(scores.iter().all(|v| v.is_finite()), "a score was not finite");
            let next = argmax(&scores);
            generated += 1;
            if next == cfg.eos_token_id || step + 1 == 16 {
                break;
            }
            scores = model.forward_token(next, context + step).unwrap();
        }
        let decode = started.elapsed();
        let available = mem_available_kb().expect("/proc/meminfo MemAvailable");
        assert!(available > floor_kb, "only {available} kB free after {context} tokens");
        eprintln!(
            "context {context}: {:.1} s to read, {generated} tokens in {:.2} s, {available} kB free",
            prefill.as_secs_f64(),
            decode.as_secs_f64()
        );
        drop(model);
        assert_eq!(dev.live_buffers(), base, "a {context}-token model gave every buffer back");
    }
}

// Env-gated rather than #[ignore]d so mutant 323's `# test-weights:` can run it by name.
#[test]
fn real_ple_gather_matches_mapped_slice() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qwen4-35b-a3b-greedy.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let case = &golden["cases"][0];
    let mut tokens: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
    let recorded: Vec<u32> = serde_json::from_value(case["generated_ids"].clone()).unwrap();
    tokens.extend(recorded.iter().take(3));
    let i64s = |bytes: &[u8]| -> Vec<i64> {
        let (chunks, rem) = bytes.as_chunks::<8>();
        assert!(rem.is_empty(), "i64 metadata length {} is not a multiple of 8", bytes.len());
        chunks.iter().map(|c| i64::from_le_bytes(*c)).collect()
    };
    let heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
    assert!(
        cfg.ple_embed_dim.is_multiple_of(heads),
        "ple_embed_dim {} must divide by {heads} heads",
        cfg.ple_embed_dim
    );
    let width = cfg.ple_embed_dim / heads;
    assert!(!cfg.ple_layers.is_empty(), "the real checkpoint must have at least one PLE layer");
    for &layer in &cfg.ple_layers {
        let p = format!("model.language_model.layers.{layer}.ple.ple_embedding");
        let shard0 = weights.info(&format!("{p}.ngram_embedding.shard_0.weight")).unwrap();
        assert_eq!(shard0.shape.len(), 2, "layer {layer} shard_0 shape {:?}", shard0.shape);
        assert_eq!(shard0.shape[1], width, "layer {layer} shard_0 width {} vs {width}", shard0.shape[1]);
        let rows_per_shard = shard0.shape[0];
        let mut io = PleIo::open(&dir, &cfg, layer, PleOpts::default()).unwrap();
        assert_eq!(io.mode(), PleMode::Positional, "real PLE layer {layer} must open positional");
        assert_eq!(
            (io.width(), io.rows_per_shard()),
            (width, rows_per_shard),
            "layer {layer}: PleIo geometry disagrees with checkpoint metadata"
        );
        let multipliers = i64s(weights.bytes(&format!("{p}.layer_multipliers")).unwrap());
        let offsets = i64s(weights.bytes(&format!("{p}.ngram_heads_offsets")).unwrap());
        let vocab_sizes = i64s(weights.bytes(&format!("{p}.ngram_heads_vocab_sizes")).unwrap());
        let shards: Vec<&[u8]> = (0..cfg.split_ngram_parts)
            .map(|s| weights.bytes(&format!("{p}.ngram_embedding.shard_{s}.weight")).unwrap())
            .collect();
        let ngram = dluth_kernels::ple::Ngram {
            size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos_token_id,
            vocab_sizes: &vocab_sizes,
            offsets: &offsets,
            multipliers: &multipliers,
        };
        let mut window = Vec::with_capacity(cfg.ngram_size);
        let mut via_io = vec![0f32; cfg.ple_embed_dim];
        let mut via_mmap = vec![0f32; cfg.ple_embed_dim];
        let mut rows_touched = std::collections::BTreeSet::new();
        let mut shards_touched = std::collections::BTreeSet::new();
        let mut max_row = 0usize;
        for (pos, &tok) in tokens.iter().enumerate() {
            if window.len() == cfg.ngram_size {
                window.remove(0);
            }
            window.push(tok);
            let mut ids = vec![0usize; window.len() * heads];
            dluth_kernels::ple::rows(&window, &ngram, &mut ids);
            let last = &ids[(window.len() - 1) * heads..];
            for &id in last {
                rows_touched.insert(id);
                shards_touched.insert(id / rows_per_shard);
                max_row = max_row.max(id);
            }
            io.gather(last, &mut via_io).unwrap();
            dluth_kernels::ple::gather(&shards, rows_per_shard, width, last, &mut via_mmap);
            assert!(
                via_io.iter().zip(&via_mmap).all(|(a, b)| a.to_bits() == b.to_bits()),
                "layer {layer} pos {pos}: positional gather differs from mmap"
            );
        }
        assert_eq!(
            io.read_bytes(),
            (tokens.len() * cfg.ple_embed_dim * 2) as u64,
            "layer {layer}: positional read byte total"
        );
        eprintln!(
            "layer {layer}: {} positions matched mmap bit-for-bit ({} distinct rows, {}/{} shards, max row {max_row})",
            tokens.len(),
            rows_touched.len(),
            shards_touched.len(),
            cfg.split_ngram_parts
        );
    }
}

#[test]
fn device_memory_estimate_covers_tiny_qwen4_and_scales_with_context() {
    let (_, cfg) = open();
    let small = estimate_device_bytes(&cfg, 64).unwrap();
    let large = estimate_device_bytes(&cfg, 4096).unwrap();
    assert!(large > small, "larger context must estimate more KV bytes: {small} vs {large}");
    let dev = CudaDevice::open(0).expect("GPU");
    let (free, total) = dev.memory_info().unwrap();
    assert!(total > 0 && free <= total, "free={free}, total={total}");
    assert!(small < free, "tiny-qwen4 estimate {small} should fit in {free}");
}

fn dtype_str(d: DType) -> &'static str {
    match d {
        DType::F32 => "F32",
        DType::BF16 => "BF16",
        DType::I64 => "I64",
        DType::I32 => "I32",
        DType::I8 => "I8",
        DType::U8 => "U8",
        DType::F8E4M3 => "F8_E4M3",
        DType::F8E8M0 => "F8_E8M0",
        DType::F16 => "F16",
    }
}

type TensorRecord = (String, &'static str, Vec<usize>, Vec<u8>);

fn write_typed_safetensors(path: &Path, tensors: &[TensorRecord]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for (name, dtype, shape, bytes) in tensors {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(name.clone(), json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }));
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut file = Vec::with_capacity(8 + header_bytes.len() + data.len());
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&header_bytes);
    file.extend_from_slice(&data);
    std::fs::write(path, file).unwrap();
}

fn nearest_e4m3(target: f32, positive_only: bool) -> u8 {
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for b in 0..=255u8 {
        let v = e4m3_to_f32(b);
        if !v.is_finite() || (positive_only && v <= 0.0) {
            continue;
        }
        let err = (v - target).abs();
        if err < best_err {
            best_err = err;
            best = b;
        }
    }
    best
}

fn nearest_e2m1(target: f32) -> u8 {
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0..16u8 {
        let err = (e2m1_to_f32(code) - target).abs();
        if err < best_err {
            best_err = err;
            best = code;
        }
    }
    best
}

fn quantize_nvfp4(values: &[f32], rows: usize, cols: usize, scale2: f32) -> (Vec<u8>, Vec<u8>) {
    let blocks = cols / 16;
    let mut codes = Vec::with_capacity(rows * (cols / 2));
    let mut scales = Vec::with_capacity(rows * blocks);
    for r in 0..rows {
        let row = &values[r * cols..(r + 1) * cols];
        for b in 0..blocks {
            let block = &row[b * 16..(b + 1) * 16];
            let amax = block.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
            let want_scale = if amax == 0.0 { 0.0625 } else { (amax / (6.0 * scale2)).clamp(0.0625, 448.0) };
            let scale_byte = nearest_e4m3(want_scale, true);
            let eff = e4m3_to_f32(scale_byte) * scale2;
            scales.push(scale_byte);
            for pair in 0..8 {
                let lo = nearest_e2m1(block[2 * pair] / eff);
                let hi = nearest_e2m1(block[2 * pair + 1] / eff);
                codes.push(lo | (hi << 4));
            }
        }
    }
    (codes, scales)
}

/// Synthesizes a ModelOpt NVFP4 + FP8-PLE tiny-qwen4 checkpoint in a temporary directory.
fn build_tiny_nvfp4(tag: &str) -> Scratch {
    let src = fixture();
    let cfg = load_config(&src).unwrap();
    let weights = Weights::open_dir(&src).unwrap();
    let dir = Scratch::new(tag);
    std::fs::copy(src.join("config.json"), dir.0.join("config.json")).unwrap();

    let mut q_layers = serde_json::Map::new();
    for i in 0..cfg.num_hidden_layers {
        q_layers.insert(
            format!("model.language_model.layers.{i}.mlp.experts"),
            json!({ "quant_algo": "NVFP4", "group_size": 16 }),
        );
    }
    for &i in &cfg.ple_layers {
        q_layers.insert(
            format!("model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding"),
            json!({ "quant_algo": "FP8" }),
        );
    }
    std::fs::write(
        dir.0.join("hf_quant_config.json"),
        serde_json::to_vec_pretty(&json!({
            "producer": { "name": "modelopt", "version": "0.48.0" },
            "quantization": {
                "quant_algo": "MIXED_PRECISION",
                "kv_cache_quant_algo": null,
                "quantized_layers": Value::Object(q_layers)
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let mut tensors: Vec<TensorRecord> = Vec::new();
    let mut replaced: BTreeMap<String, bool> = BTreeMap::new();
    let h = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let ple_scale: f32 = 0.015625;

    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.language_model.layers.{i}.mlp.experts");
        let gu_name = format!("{p}.gate_up_proj");
        let dn_name = format!("{p}.down_proj");
        replaced.insert(gu_name.clone(), true);
        replaced.insert(dn_name.clone(), true);
        let gu_f32: Vec<f32> = weights
            .bytes(&gu_name)
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_to_f32(u16::from_le_bytes(*c)) * 12.0)
            .collect();
        let dn_f32: Vec<f32> = weights
            .bytes(&dn_name)
            .unwrap()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| bf16_to_f32(u16::from_le_bytes(*c)) * 12.0)
            .collect();
        for e in 0..cfg.num_experts {
            let scale2 = 0.125 + 0.0625 * ((e + i) % 4) as f32;
            let base = e * (2 * inter) * h;
            let (gc, gs) = quantize_nvfp4(&gu_f32[base..base + inter * h], inter, h, scale2);
            let (uc, us) = quantize_nvfp4(&gu_f32[base + inter * h..base + 2 * inter * h], inter, h, scale2);
            let (dc, ds) = quantize_nvfp4(&dn_f32[e * h * inter..(e + 1) * h * inter], h, inter, scale2);
            let ep = format!("{p}.{e}");
            tensors.push((format!("{ep}.gate_proj.weight"), "U8", vec![inter, h / 2], gc));
            tensors.push((format!("{ep}.gate_proj.weight_scale"), "F8_E4M3", vec![inter, h / 16], gs));
            tensors.push((format!("{ep}.gate_proj.weight_scale_2"), "F32", vec![], scale2.to_le_bytes().to_vec()));
            tensors.push((format!("{ep}.up_proj.weight"), "U8", vec![inter, h / 2], uc));
            tensors.push((format!("{ep}.up_proj.weight_scale"), "F8_E4M3", vec![inter, h / 16], us));
            tensors.push((format!("{ep}.up_proj.weight_scale_2"), "F32", vec![], scale2.to_le_bytes().to_vec()));
            tensors.push((format!("{ep}.down_proj.weight"), "U8", vec![h, inter / 2], dc));
            tensors.push((format!("{ep}.down_proj.weight_scale"), "F8_E4M3", vec![h, inter / 16], ds));
            tensors.push((format!("{ep}.down_proj.weight_scale_2"), "F32", vec![], scale2.to_le_bytes().to_vec()));
        }
    }

    for &layer in &cfg.ple_layers {
        let emb = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
        for s in 0..cfg.split_ngram_parts {
            let name = format!("{emb}.shard_{s}.weight");
            replaced.insert(name.clone(), true);
            let info = weights.info(&name).unwrap();
            let fp8: Vec<u8> = weights
                .bytes(&name)
                .unwrap()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| nearest_e4m3(bf16_to_f32(u16::from_le_bytes(*c)) / ple_scale, false))
                .collect();
            tensors.push((name, "F8_E4M3", info.shape.clone(), fp8));
        }
        tensors.push((format!("{emb}.weight_scale"), "F32", vec![1], ple_scale.to_le_bytes().to_vec()));
    }

    for name in weights.names() {
        if replaced.contains_key(name) {
            continue;
        }
        let info = weights.info(name).unwrap();
        tensors.push((
            name.to_string(),
            dtype_str(info.dtype),
            info.shape.clone(),
            weights.bytes(name).unwrap().to_vec(),
        ));
    }

    write_typed_safetensors(&dir.0.join("model.safetensors"), &tensors);
    dir
}

#[test]
fn router_softmax_topk_matches_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let nvfp4 = MoeNvfp4::new(&dev, &module).unwrap();

    let cases: Vec<(Vec<f32>, usize)> = vec![
        // Tie-breaking: three tied maxima with top_k = 2 must pick the two lowest indices [1, 2].
        (vec![1.0, 2.0, 2.0, 2.0, 0.5, -1.0, 0.0, 1.5], 2),
        // Large offset logits (tests max-shift stability).
        (vec![100.0, 102.5, 99.0, 101.0, 102.0, 98.0, 100.5, 97.0], 2),
        // Real Qwen4-35B-A3B shape: 256 experts, top 8.
        ((0..256).map(|i| ((i as f32 * 0.37).sin() * 4.0) - ((i % 13) as f32 * 0.15)).collect(), 8),
    ];

    for (case_idx, (logits, top_k)) in cases.iter().enumerate() {
        let expected = dluth_kernels::router::softmax_topk(logits, *top_k);
        let logits_bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let d_logits = dev.alloc(logits_bytes.len()).unwrap();
        let d_tokens = dev.alloc(top_k * 4).unwrap();
        let d_ids = dev.alloc(top_k * 4).unwrap();
        let d_weights = dev.alloc(top_k * 4).unwrap();
        dev.upload(&d_logits, &logits_bytes).unwrap();
        nvfp4
            .route_topk(Floats::first(&d_logits, logits.len()), &d_tokens, &d_ids, &d_weights, logits.len(), *top_k)
            .unwrap();
        dev.synchronize().unwrap();
        let mut t_bytes = vec![0u8; top_k * 4];
        let mut i_bytes = vec![0u8; top_k * 4];
        let mut w_bytes = vec![0u8; top_k * 4];
        dev.download(&d_tokens, &mut t_bytes).unwrap();
        dev.download(&d_ids, &mut i_bytes).unwrap();
        dev.download(&d_weights, &mut w_bytes).unwrap();
        for b in [d_logits, d_tokens, d_ids, d_weights] {
            dev.free(b).unwrap();
        }
        let tokens: Vec<u32> = t_bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let ids: Vec<u32> = i_bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        let weights: Vec<f32> = w_bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        assert!(tokens.iter().all(|&t| t == 0), "case {case_idx}: tokens must be 0");
        assert_eq!(ids.len(), expected.len());
        for (slot, (&(exp_id, exp_w), (&got_id, &got_w))) in expected.iter().zip(ids.iter().zip(&weights)).enumerate() {
            assert_eq!(got_id as usize, exp_id, "case {case_idx} slot {slot}: expert id mismatch");
            assert!((got_w - exp_w).abs() < 1e-6, "case {case_idx} slot {slot}: weight {got_w} vs expected {exp_w}");
        }
    }
}

#[test]
fn nvfp4_mma_prefill_matches_decode_across_shapes_and_counts() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let nvfp4 = MoeNvfp4::new(&dev, &module).unwrap();

    fn next(rng: &mut u64) -> u64 {
        *rng ^= *rng << 13;
        *rng ^= *rng >> 7;
        *rng ^= *rng << 17;
        *rng
    }
    let rand_bytes = |rng: &mut u64, n: usize| -> Vec<u8> { (0..n).map(|_| next(rng) as u8).collect() };
    let rand_scales =
        |rng: &mut u64, n: usize| -> Vec<u8> { (0..n).map(|_| 0x18u8 + ((next(rng) as u8) % 0x41)).collect() };
    let rand_s2 = |rng: &mut u64, n: usize| -> Vec<f32> {
        (0..n).map(|_| 0.01f32 + ((next(rng) % 1000) as f32) * 1e-4).collect()
    };
    let upload = |bytes: &[u8]| {
        let b = dev.alloc(bytes.len()).unwrap();
        dev.upload(&b, bytes).unwrap();
        b
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    for (hidden, intermediate, experts, top_k, batches) in [
        (64usize, 64usize, 4usize, 2usize, &[1usize, 7, 8, 9, 16, 17, 25][..]),
        (256, 128, 6, 2, &[1, 7, 8, 9, 16, 17, 25]),
        // Exercises `cols > 512` (CTA quantizer) + `cols <= 512` (`w32` quantizer),
        // the `count > 32` second epilogue half (`batch = 33`), and `count > 64` multi-job split (`batch = 65`).
        (768, 128, 2, 2, &[33, 65]),
    ] {
        let dims = dluth_kernels::moe::Dims { hidden, experts, intermediate, shared_intermediate: 0 };
        let mut rng = 0x9e37_79b9_7f4a_7c15u64 ^ ((hidden as u64) << 16) ^ (intermediate as u64);
        let gu_codes = experts * intermediate * (hidden / 2);
        let gu_scales = experts * intermediate * (hidden / 16);
        let dn_codes = experts * hidden * (intermediate / 2);
        let dn_scales = experts * hidden * (intermediate / 16);

        let layer = dluth_cuda::moe_nvfp4::PackedLayer {
            gate_codes: upload(&rand_bytes(&mut rng, gu_codes)),
            gate_scales: upload(&rand_scales(&mut rng, gu_scales)),
            gate_scale2: upload(&f32_bytes(&rand_s2(&mut rng, experts))),
            up_codes: upload(&rand_bytes(&mut rng, gu_codes)),
            up_scales: upload(&rand_scales(&mut rng, gu_scales)),
            up_scale2: upload(&f32_bytes(&rand_s2(&mut rng, experts))),
            down_codes: upload(&rand_bytes(&mut rng, dn_codes)),
            down_scales: upload(&rand_scales(&mut rng, dn_scales)),
            down_scale2: upload(&f32_bytes(&rand_s2(&mut rng, experts))),
        };

        for &batch in batches {
            let mut x_host = vec![0.0f32; batch * hidden];
            for (i, v) in x_host.iter_mut().enumerate() {
                let raw = ((next(&mut rng) % 2001) as f32 / 1000.0) - 1.0;
                *v = raw * 2.0;
                if i < 16 {
                    *v = 0.0;
                } else if i == 17 {
                    *v = 200.0;
                }
            }
            let mut chosen: Vec<Vec<(u32, f32)>> = Vec::with_capacity(batch);
            for t in 0..batch {
                let e0 = (t % experts) as u32;
                let e1 = ((t + 1) % experts) as u32;
                let (a, b) = if e0 < e1 { (e0, e1) } else { (e1, e0) };
                chosen.push(vec![(a, 0.6), (b, 0.4)]);
            }

            let d_x = upload(&f32_bytes(&x_host));
            let d_out = dev.alloc(batch * hidden * 4).unwrap();
            nvfp4
                .prefill_routed(
                    dims,
                    &layer,
                    Floats::first(&d_x, batch * hidden),
                    &chosen,
                    Floats::first(&d_out, batch * hidden),
                )
                .unwrap();
            dev.synchronize().unwrap();
            let mut got_bytes = vec![0u8; batch * hidden * 4];
            dev.download(&d_out, &mut got_bytes).unwrap();
            let got: Vec<f32> = got_bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();

            let d_ids = dev.alloc(top_k * 4).unwrap();
            let d_ws = dev.alloc(top_k * 4).unwrap();
            let d_gated = dev.alloc(top_k * intermediate * 4).unwrap();
            let d_ref_out = dev.alloc(hidden * 4).unwrap();
            let mut worst_rel = 0.0f32;
            let mut worst_tok = 0usize;
            for t in 0..batch {
                let ids_b: Vec<u8> = chosen[t].iter().flat_map(|&(e, _)| e.to_le_bytes()).collect();
                let ws_b: Vec<u8> = chosen[t].iter().flat_map(|&(_, w)| w.to_le_bytes()).collect();
                dev.upload(&d_ids, &ids_b).unwrap();
                dev.upload(&d_ws, &ws_b).unwrap();
                nvfp4
                    .decode_routed(
                        dims,
                        &layer,
                        Floats { buffer: &d_x, at: t * hidden, len: hidden },
                        &d_ids,
                        &d_ws,
                        &d_gated,
                        top_k,
                        Floats::first(&d_ref_out, hidden),
                    )
                    .unwrap();
                dev.synchronize().unwrap();
                let mut ref_b = vec![0u8; hidden * 4];
                dev.download(&d_ref_out, &mut ref_b).unwrap();
                let want: Vec<f32> = ref_b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                let scale = want.iter().map(|v| v.abs()).fold(1.0f32, f32::max);
                for r in 0..hidden {
                    let rel = (got[t * hidden + r] - want[r]).abs() / scale;
                    if rel > worst_rel {
                        worst_rel = rel;
                        worst_tok = t;
                    }
                }
            }
            eprintln!("nvfp4 MMA ({hidden}x{intermediate}) batch={batch:2}: worst rel diff = {worst_rel:.6} (tok {worst_tok})");
            assert!(
                worst_rel < 8e-3,
                "({hidden}x{intermediate}) batch={batch}: worst rel diff {worst_rel} at tok {worst_tok}"
            );
            for b in [d_x, d_out, d_ids, d_ws, d_gated, d_ref_out] {
                dev.free(b).unwrap();
            }
        }
        for b in layer.buffers() {
            dev.free(b).unwrap();
        }
    }
}

#[test]
fn nvfp4_prefill_routed_device_matches_host_prefill() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let nvfp4 = MoeNvfp4::new(&dev, &module).unwrap();
    let upload = |bytes: &[u8]| {
        let buf = dev.alloc(bytes.len()).unwrap();
        dev.upload(&buf, bytes).unwrap();
        buf
    };
    let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let mut rng: u64 = 0x55aa_1234_9876_fedc;
    fn next_u64(rng: &mut u64) -> u64 {
        *rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *rng
    }
    fn next_f32(rng: &mut u64) -> f32 {
        (((next_u64(rng) >> 33) as i32) as f32) / ((1i64 << 31) as f32)
    }

    let (experts, hidden, intermediate, top_k) = (16usize, 128usize, 64usize, 4usize);
    let dims = dluth_kernels::moe::Dims { hidden, experts, intermediate, shared_intermediate: 0 };
    let gu_codes = experts * intermediate * (hidden / 2);
    let gu_scales = experts * intermediate * (hidden / 16);
    let dn_codes = experts * hidden * (intermediate / 2);
    let dn_scales = experts * hidden * (intermediate / 16);
    let rand_bytes = |rng: &mut u64, n: usize| -> Vec<u8> { (0..n).map(|_| next_u64(rng) as u8).collect() };
    let rand_scales =
        |rng: &mut u64, n: usize| -> Vec<u8> { (0..n).map(|_| 0x18u8 + ((next_u64(rng) as u8) % 0x41)).collect() };
    let rand_s2 = |rng: &mut u64, n: usize| -> Vec<f32> {
        (0..n).map(|_| 0.01f32 + ((next_u64(rng) % 1000) as f32) * 1e-4).collect()
    };

    let layer = dluth_cuda::moe_nvfp4::PackedLayer {
        gate_codes: upload(&rand_bytes(&mut rng, gu_codes)),
        gate_scales: upload(&rand_scales(&mut rng, gu_scales)),
        gate_scale2: upload(&f32_bytes(&rand_s2(&mut rng, experts))),
        up_codes: upload(&rand_bytes(&mut rng, gu_codes)),
        up_scales: upload(&rand_scales(&mut rng, gu_scales)),
        up_scale2: upload(&f32_bytes(&rand_s2(&mut rng, experts))),
        down_codes: upload(&rand_bytes(&mut rng, dn_codes)),
        down_scales: upload(&rand_scales(&mut rng, dn_scales)),
        down_scale2: upload(&f32_bytes(&rand_s2(&mut rng, experts))),
    };

    // Run growing batch sizes (including > 2048 total slots) to verify scratch growth and
    // the expanded 8,192-slot device MMA job builder.
    for batch in [5usize, 19usize, 520usize] {
        let x_host: Vec<f32> = (0..batch * hidden).map(|_| next_f32(&mut rng) * 0.8).collect();
        let logits_host: Vec<f32> = (0..batch * experts).map(|_| next_f32(&mut rng) * 3.0).collect();

        // CPU reference top-k softmax to drive the host-planned `prefill_routed` path.
        let mut chosen: Vec<Vec<(u32, f32)>> = Vec::with_capacity(batch);
        for t in 0..batch {
            let row = &logits_host[t * experts..(t + 1) * experts];
            let max_v = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = row.iter().map(|&v| (v - max_v).exp()).collect();
            let sum: f32 = exps.iter().sum();
            let mut pairs: Vec<(u32, f32)> = exps.iter().enumerate().map(|(e, &v)| (e as u32, v / sum)).collect();
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            pairs.truncate(top_k);
            let wsum: f32 = pairs.iter().map(|p| p.1).sum();
            for p in &mut pairs {
                p.1 /= wsum;
            }
            chosen.push(pairs);
        }

        let d_x = upload(&f32_bytes(&x_host));
        let d_logits = upload(&f32_bytes(&logits_host));
        let d_want = dev.alloc(batch * hidden * 4).unwrap();
        let d_got = dev.alloc(batch * hidden * 4).unwrap();

        nvfp4
            .prefill_routed(
                dims,
                &layer,
                Floats::first(&d_x, batch * hidden),
                &chosen,
                Floats::first(&d_want, batch * hidden),
            )
            .unwrap();
        nvfp4
            .prefill_routed_device(
                dims,
                &layer,
                Floats::first(&d_x, batch * hidden),
                Floats::first(&d_logits, batch * experts),
                top_k,
                batch,
                Floats::first(&d_got, batch * hidden),
            )
            .unwrap();
        dev.synchronize().unwrap();

        let mut want_b = vec![0u8; batch * hidden * 4];
        let mut got_b = vec![0u8; batch * hidden * 4];
        dev.download(&d_want, &mut want_b).unwrap();
        dev.download(&d_got, &mut got_b).unwrap();
        let want: Vec<f32> = want_b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let got: Vec<f32> = got_b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        let max_diff = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "batch={batch}: prefill_routed_device differed from prefill_routed by {max_diff}");

        for b in [d_x, d_logits, d_want, d_got] {
            dev.free(b).unwrap();
        }
    }
    for b in layer.buffers() {
        dev.free(b).unwrap();
    }
    drop(nvfp4);
    assert_eq!(dev.live_buffers(), 0);
}

#[test]
fn tiny_qwen4_nvfp4_gpu_matches_cpu() {
    let dir = build_tiny_nvfp4("gpu-parity");
    let cfg = load_config(&dir.0).unwrap();
    assert_eq!(cfg.weight_format, Qwen4WeightFormat::ModelOptNvfp4);
    let (_, bf16_cfg) = open();
    assert!(
        estimate_device_bytes(&cfg, 64).unwrap() < estimate_device_bytes(&bf16_cfg, 64).unwrap(),
        "NVFP4 estimate must be smaller than BF16"
    );

    let weights = Weights::open_dir(&dir.0).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir.0).unwrap();
    let stats = ops.stats();
    assert!(ops.eager_bytes() > 0 && ops.weight_bytes() == ops.eager_bytes());

    let mut gpu = Qwen4::with_ops(cfg.clone(), &weights, 64, ops).unwrap();
    let mut cpu = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();

    // 20 tokens crosses dense (<= 16) and sparse (> 16) attention.
    let mut last_gpu = Vec::new();
    for pos in 0..20 {
        let token = ((pos * 7 + 3) % cfg.vocab_size) as u32;
        let before = *stats.borrow();
        let g = gpu.forward_token(token, pos).unwrap();
        let after = *stats.borrow();
        let c = cpu.forward_token(token, pos).unwrap();
        if pos > 0 {
            assert_eq!(after.copies_out - before.copies_out, 1, "pos {pos}: only lm_head copies out");
            assert_eq!(after.waits - before.waits, 1, "pos {pos}: only lm_head waits");
        }
        let g_lp = log_softmax(&g);
        let c_lp = log_softmax(&c);
        let mut order: Vec<usize> = (0..c_lp.len()).collect();
        order.sort_by(|&i, &j| c_lp[j].total_cmp(&c_lp[i]));
        for &id in &order[..5] {
            let diff = (g_lp[id] - c_lp[id]).abs();
            assert!(diff < 0.005, "pos {pos} token {id}: GPU {} vs CPU {} (diff {diff})", g_lp[id], c_lp[id]);
        }
        assert_eq!(argmax(&g), argmax(&c), "pos {pos}: greedy token mismatch");
        last_gpu = g;
    }

    // Reset must reproduce the same run.
    let mut replay = Vec::new();
    for pos in 0..20 {
        let token = ((pos * 7 + 3) % cfg.vocab_size) as u32;
        replay = gpu.forward_token(token, pos).unwrap();
    }
    assert_eq!(last_gpu, replay, "NVFP4 GPU pass must reproduce identically after reset");
}

#[test]
fn tiny_qwen4_nvfp4_ple_resident_matches_positional_and_mapped() {
    let dir = build_tiny_nvfp4("ple-resident");
    let cfg = load_config(&dir.0).unwrap();
    let weights = Weights::open_dir(&dir.0).unwrap();
    let layer = cfg.ple_layers[0];

    let mut resident =
        PleIo::open(&dir.0, &cfg, layer, PleOpts { mode: PleMode::Resident, ..PleOpts::default() }).unwrap();
    let mut positional =
        PleIo::open(&dir.0, &cfg, layer, PleOpts { mode: PleMode::Positional, ..PleOpts::default() }).unwrap();
    assert_eq!(resident.mode(), PleMode::Resident);
    assert_eq!(positional.mode(), PleMode::Positional);
    assert!(resident.table_bytes() > 0);

    // Budgeted auto-selection picks Resident when above mapped_below and within resident_max,
    // and Positional when resident_max is smaller than the table.
    let auto_res = PleIo::open_with_budget(
        &dir.0,
        &cfg,
        layer,
        PleOpts { mode: PleMode::Auto, mapped_below: 0, advise_every: 1 << 30 },
        resident.table_bytes(),
    )
    .unwrap();
    assert_eq!(auto_res.mode(), PleMode::Resident);
    let auto_pos = PleIo::open_with_budget(
        &dir.0,
        &cfg,
        layer,
        PleOpts { mode: PleMode::Auto, mapped_below: 0, advise_every: 1 << 30 },
        resident.table_bytes() - 1,
    )
    .unwrap();
    assert_eq!(auto_pos.mode(), PleMode::Positional);

    let emb = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
    let shards: Vec<&[u8]> =
        (0..cfg.split_ngram_parts).map(|s| weights.bytes(&format!("{emb}.shard_{s}.weight")).unwrap()).collect();
    let scale = f32::from_le_bytes(weights.bytes(&format!("{emb}.weight_scale")).unwrap().try_into().unwrap());
    let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
    let width = cfg.ple_embed_dim / heads;
    let total_rows = resident.rows_per_shard() * cfg.split_ngram_parts;
    let row_ids: Vec<usize> = (0..heads).map(|h| (h * 37 + 5) % total_rows).collect();

    let mut via_res = vec![0f32; cfg.ple_embed_dim];
    let mut via_pos = vec![0f32; cfg.ple_embed_dim];
    let mut via_map = vec![0f32; cfg.ple_embed_dim];
    resident.gather(&row_ids, &mut via_res).unwrap();
    positional.gather(&row_ids, &mut via_pos).unwrap();
    dluth_kernels::ple::gather_fp8(&shards, resident.rows_per_shard(), width, scale, &row_ids, &mut via_map);

    assert!(via_res.iter().any(|&v| v != 0.0), "gathered FP8 PLE row must be non-zero");
    assert!(
        via_res.iter().zip(&via_map).all(|(a, b)| a.to_bits() == b.to_bits()),
        "Resident FP8 PLE gather must match Mapped bit-for-bit"
    );
    assert!(
        via_pos.iter().zip(&via_map).all(|(a, b)| a.to_bits() == b.to_bits()),
        "Positional FP8 PLE gather must match Mapped bit-for-bit"
    );

    // Parallel batch loader produces identical rows in both Resident and Positional modes.
    for (budget, expect_mode) in
        [(resident.table_bytes(), PleMode::Resident), (resident.table_bytes() - 1, PleMode::Positional)]
    {
        let mut batch = PleIo::open_batch_with_budget(
            &dir.0,
            &cfg,
            &cfg.ple_layers,
            PleOpts { mode: PleMode::Auto, mapped_below: 0, advise_every: 1 << 30 },
            budget,
        )
        .unwrap();
        let (_, got_io) = batch.iter_mut().find(|(l, _)| *l == layer).expect("layer present in batch");
        assert_eq!(got_io.mode(), expect_mode);
        let mut via_batch = vec![0f32; cfg.ple_embed_dim];
        got_io.gather(&row_ids, &mut via_batch).unwrap();
        assert!(
            via_batch.iter().zip(&via_map).all(|(a, b)| a.to_bits() == b.to_bits()),
            "open_batch_with_budget ({expect_mode:?}) must match Mapped bit-for-bit"
        );
    }
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B_NVFP4 and a GB10"]
fn real_qwen4_nvfp4_gpu_matches_cpu() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B_NVFP4") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B_NVFP4 not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/qwen4-35b-a3b-greedy.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
    let case = &golden["cases"][0];
    let prompt: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, Qwen4WeightFormat::ModelOptNvfp4);

    // 1. Verify Resident FP8 PLE matches Mapped bit-for-bit on the real 20.5 GB table.
    {
        let weights = Weights::open_dir(&dir).unwrap();
        let layer = cfg.ple_layers[0];
        let pfx = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
        let mut io = PleIo::open(&dir, &cfg, layer, PleOpts { mode: PleMode::Resident, ..PleOpts::default() }).unwrap();
        assert_eq!(io.mode(), PleMode::Resident);
        let shards: Vec<&[u8]> =
            (0..cfg.split_ngram_parts).map(|s| weights.bytes(&format!("{pfx}.shard_{s}.weight")).unwrap()).collect();
        let scale = f32::from_le_bytes(weights.bytes(&format!("{pfx}.weight_scale")).unwrap().try_into().unwrap());
        let heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let width = cfg.ple_embed_dim / heads;
        let total_rows = io.rows_per_shard() * cfg.split_ngram_parts;
        let ids: Vec<usize> = (0..heads).map(|h| (h * 999_983 + 123_456) % total_rows).collect();
        let mut via_res = vec![0f32; cfg.ple_embed_dim];
        let mut via_map = vec![0f32; cfg.ple_embed_dim];
        io.gather(&ids, &mut via_res).unwrap();
        dluth_kernels::ple::gather_fp8(&shards, io.rows_per_shard(), width, scale, &ids, &mut via_map);
        assert!(
            via_res.iter().zip(&via_map).all(|(a, b)| a.to_bits() == b.to_bits()),
            "real Resident FP8 PLE gather must match Mapped bit-for-bit"
        );
    }

    // 2. Run CPU oracle first on the prompt and drop its widened weights + mapping before GPU.
    let cpu_scores: Vec<Vec<f32>> = {
        let cpu_weights = Weights::open_dir(&dir).unwrap();
        let mut cpu = Qwen4Cpu::new(cfg.clone(), &cpu_weights, prompt.len() + 4).unwrap();
        prompt.iter().enumerate().map(|(pos, &tok)| cpu.forward_token(tok, pos).unwrap()).collect()
    };

    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let stats = ops.stats();
    eprintln!(
        "real NVFP4 eager weight upload: {:.2} GB (estimate for 32K: {:.2} GB)",
        ops.eager_bytes() as f64 / 1e9,
        estimate_device_bytes(&cfg, 32_768).unwrap() as f64 / 1e9
    );

    let mut gpu = Qwen4::with_ops(cfg, &weights, prompt.len() + 4, ops).unwrap();
    let mut worst_early = 0.0f32;
    for (pos, &tok) in prompt.iter().enumerate() {
        let before = *stats.borrow();
        let g = gpu.forward_token(tok, pos).unwrap();
        let after = *stats.borrow();
        if pos > 0 {
            assert_eq!(after.copies_out - before.copies_out, 1, "pos {pos}: copies_out");
            assert_eq!(after.waits - before.waits, 1, "pos {pos}: waits");
        }
        // Positions 0..5 have no early rank-8/9 router tie flip and stay within `close_scores`
        // (measured <= 0.00403 top-5, <= 0.00170 top-1). Across all 30 positions, 2e-6 router
        // near-ties between ranks 8 and 9 can flip an expert in an intermediate layer, while
        // greedy argmax still matches the CPU oracle at every position.
        if pos < 5 {
            worst_early = worst_early.max(close_scores(&g, &cpu_scores[pos], &format!("real NVFP4 pos {pos}")));
        } else {
            assert_eq!(argmax(&g), argmax(&cpu_scores[pos]), "real NVFP4 pos {pos}: greedy token mismatch");
        }
    }
    eprintln!(
        "real NVFP4 GPU matched CPU argmax on all {} prompt positions (pos 0..5 worst top-5 diff {worst_early:.5})",
        prompt.len()
    );
}

#[test]
fn tiny_qwen4_chunked_wy_batched_nvfp4_and_bf16_match_single_token() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();

    // 80 tokens crosses WY_CHUNK = 64 (1 full parallel WY chunk + 16-token tail),
    // MATMAT_MAX_BATCH = 16 (Bf16Tiles tensor cores), and tiny QSA indexer_budget = 16.
    let nvfp4_dir = build_tiny_nvfp4("wy-batched");
    for (label, dir) in [("bf16", fixture()), ("nvfp4", nvfp4_dir.0.clone())] {
        let cfg = load_config(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let tokens: Vec<u32> = (0..80).map(|i| ((i * 13 + 5) % cfg.vocab_size) as u32).collect();

        let mut cpu = Qwen4Cpu::new(cfg.clone(), &weights, 96).unwrap();
        cpu.feed(&tokens, 0).unwrap();
        let cpu_scores = cpu.next_scores().unwrap();

        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut gpu = Qwen4::with_ops(cfg.clone(), &weights, 96, ops).unwrap();
        gpu.feed(&tokens, 0).unwrap();
        let gpu_scores = gpu.next_scores().unwrap();

        let g_lp = log_softmax(&gpu_scores);
        let c_lp = log_softmax(&cpu_scores);
        let mut order: Vec<usize> = (0..c_lp.len()).collect();
        order.sort_by(|&a, &b| c_lp[b].total_cmp(&c_lp[a]));
        for &id in &order[..5] {
            let diff = (g_lp[id] - c_lp[id]).abs();
            assert!(
                diff < 0.02,
                "{label} 80-token batched sweep token {id}: GPU {} vs CPU {} (diff {diff})",
                g_lp[id],
                c_lp[id]
            );
        }
        assert_eq!(argmax(&gpu_scores), argmax(&cpu_scores), "{label} 80-token batched sweep: argmax mismatch");

        // Follow up with 4 single-token decode steps to prove GDN/QSA/PLE state carried over cleanly.
        let mut next = argmax(&cpu_scores);
        for step in 0..4 {
            let pos = tokens.len() + step;
            let g = gpu.forward_token(next, pos).unwrap();
            let c = cpu.forward_token(next, pos).unwrap();
            assert_eq!(argmax(&g), argmax(&c), "{label} decode after 80-token sweep step {step}: argmax mismatch");
            next = argmax(&c);
        }
    }
}

#[test]
fn tiny_qwen4_gpu_snapshot_restore_matches_clean_continuation() {
    let dir = fixture();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut gpu = Qwen4::with_ops(cfg.clone(), &weights, 96, ops).unwrap();

    // 19 tokens: not a multiple of compress_ratio = 4 (non-empty QSA staging) and past budget 16.
    let turn1: Vec<u32> = (0..19).map(|i| ((i * 7 + 3) % cfg.vocab_size) as u32).collect();
    let turn2: Vec<u32> = (0..15).map(|i| ((i * 11 + 5) % cfg.vocab_size) as u32).collect();
    let garbage: Vec<u32> = (0..12).map(|i| ((i * 13 + 9) % cfg.vocab_size) as u32).collect();

    gpu.feed(&turn1, 0).unwrap();
    let snap = gpu.snapshot().unwrap();
    assert_eq!(snap.position(), turn1.len());

    gpu.feed(&turn2, turn1.len()).unwrap();
    let want = gpu.next_scores().unwrap();

    // Corrupt live GPU GDN, PLE, and QSA state.
    gpu.feed(&garbage, turn1.len() + turn2.len()).unwrap();
    assert_eq!(gpu.next_position(), turn1.len() + turn2.len() + garbage.len());

    // Restoring snapshot must reproduce turn 2 bit-for-bit.
    gpu.restore(&snap).unwrap();
    assert_eq!(gpu.next_position(), turn1.len());
    gpu.feed(&turn2, turn1.len()).unwrap();
    let got = gpu.next_scores().unwrap();
    assert_eq!(got, want, "restored GPU snapshot must match clean continuation bit-for-bit");

    // Resetting and feeding a completely different conversation from position 0 overwrites
    // every device QSA KV page, slab, GDN state, and PLE conv buffer; restoring `snap` must
    // still reproduce turn 2 bit-for-bit.
    let other: Vec<u32> = (0..25).map(|i| ((i * 19 + 11) % cfg.vocab_size) as u32).collect();
    gpu.reset().unwrap();
    gpu.feed(&other, 0).unwrap();
    gpu.restore(&snap).unwrap();
    assert_eq!(gpu.next_position(), turn1.len());
    gpu.feed(&turn2, turn1.len()).unwrap();
    let after_other = gpu.next_scores().unwrap();
    assert_eq!(
        after_other, want,
        "restored GPU snapshot must reproduce turn 2 bit-for-bit after another conversation overwrote KV pages"
    );
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B_NVFP4 and a GB10"]
fn real_qwen4_256k_context_fits_and_decodes_on_gb10() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B_NVFP4") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B_NVFP4 not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let cfg = load_config(&dir).unwrap();
    let est_256k = estimate_device_bytes(&cfg, 262_144).unwrap();
    let est_512k = estimate_device_bytes(&cfg, 524_288).unwrap();
    eprintln!(
        "BE-NVFP4 device estimate: 256K = {:.2} GB, 512K = {:.2} GB",
        est_256k as f64 / 1e9,
        est_512k as f64 / 1e9
    );

    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let base_bufs = dev.live_buffers();

    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut model = Qwen4::with_ops(cfg.clone(), &weights, 262_144, ops).unwrap();

    // Verify 128-token batched sweep (2 WY chunks) matches single-token decode on real BE-NVFP4.
    let prompt: Vec<u32> = (0..128).map(|i| ((i * 37 + 100) % cfg.vocab_size) as u32).collect();
    let started = std::time::Instant::now();
    model.feed(&prompt, 0).unwrap();
    let batched_sec = started.elapsed().as_secs_f64();
    let batched_scores = model.next_scores().unwrap();
    let snap = model.snapshot().unwrap();
    let tail: [u32; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
    model.feed(&tail, prompt.len()).unwrap();
    let want_after_tail = model.next_scores().unwrap();

    // Corrupt live state, restore snapshot, replay tail, verify bit-exact equality.
    model.feed(&[1, 2, 3, 4], prompt.len() + tail.len()).unwrap();
    model.restore(&snap).unwrap();
    model.feed(&tail, prompt.len()).unwrap();
    let got_after_tail = model.next_scores().unwrap();
    assert_eq!(got_after_tail, want_after_tail, "real 256K BE-NVFP4 snapshot restore must match bit-for-bit");

    // Verify single-token decode on the same 128-token prompt agrees with the batched sweep.
    model.reset().unwrap();
    let mut single_scores = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        single_scores = model.forward_token(tok, pos).unwrap();
    }
    assert_eq!(
        argmax(&batched_scores),
        argmax(&single_scores),
        "real BE-NVFP4 128-token batched WY sweep argmax must match single-token decode"
    );
    let avail_kb = mem_available_kb().unwrap_or(0);
    eprintln!(
        "real BE-NVFP4 256K context: 128-token WY sweep in {:.2} s ({:.1} tok/s), MemAvailable = {:.1} GiB",
        batched_sec,
        prompt.len() as f64 / batched_sec,
        avail_kb as f64 / (1024.0 * 1024.0)
    );
    drop(model);
    assert_eq!(dev.live_buffers(), base_bufs, "256K model must leak zero device buffers");
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B_NVFP4 and a GB10"]
fn real_qwen4_nvfp4_batched_mma_matches_single_token() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B_NVFP4") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B_NVFP4 not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut model = Qwen4::with_ops(cfg, &weights, 4096, ops).unwrap();

    let tok = dluth_model::tokenizer::Tokenizer::from_dir(&dir).unwrap();
    let prompt = tok
        .encode("Explain how inserting into a B-tree works, then write the insert in Rust with unit tests and clear comments.")
        .unwrap();
    let n = prompt.len();
    let mut ref_logits = Vec::new();
    for (i, &t) in prompt.iter().enumerate() {
        ref_logits = model.forward_token(t, i).unwrap();
    }
    model.reset().unwrap();
    model.feed(&prompt[..n - 1], 0).unwrap();
    let batch_logits = model.forward_token(prompt[n - 1], n - 1).unwrap();
    let (a, b) = (log_softmax(&batch_logits), log_softmax(&ref_logits));
    let mut ord: Vec<usize> = (0..b.len()).collect();
    ord.sort_by(|&i, &j| b[j].total_cmp(&b[i]));
    let top_batch = argmax(&a);
    let top1 = (a[ord[0]] - b[ord[0]]).abs();
    let top5 = ord[..5].iter().map(|&i| (a[i] - b[i]).abs()).fold(0.0f32, f32::max);
    eprintln!("real BE-NVFP4 sm_121a MMA batched parity ({n} tok): top1={top1:.5}, top5={top5:.5}");
    assert_eq!(top_batch as usize, ord[0], "batched sm_121a MMA argmax must match single-token decode");
    assert!(top1 < 0.02, "top-1 log-prob diff {top1} >= 0.02");
    assert!(top5 < 0.10, "top-5 log-prob diff {top5} >= 0.10");
}

struct MtpTempDir(PathBuf);

impl MtpTempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("dluth-cuda-mtp-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        MtpTempDir(path)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for MtpTempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Builds a temporary copy of `tiny-qwen4` with `mtp_num_hidden_layers: 1` and 31 BF16 `mtp.*` tensors.
fn build_tiny_mtp_cuda_dir(tag: &str) -> MtpTempDir {
    use dluth_core::f32_to_bf16;
    use serde_json::{json, Map, Value};

    let src = fixture();
    let dir = MtpTempDir::new(tag);
    for entry in std::fs::read_dir(&src).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), dir.path().join(entry.file_name())).unwrap();
        }
    }
    let mut doc: Value = serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    let theta = doc["text_config"]["rope_parameters"]["rope_theta"].as_f64().unwrap();
    doc["text_config"]["mtp_num_hidden_layers"] = json!(1);
    doc["text_config"]["mtp_use_dedicated_embeddings"] = json!(false);
    doc["text_config"]["mtp"] = json!({
        "hybrid": true,
        "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": null,
        "num_hidden_layers": 1,
        "rope_theta": theta
    });
    std::fs::write(dir.path().join("config.json"), serde_json::to_string_pretty(&doc).unwrap()).unwrap();

    let cfg = load_config(dir.path()).unwrap();
    let base_w = Weights::open_dir(&src).unwrap();
    let full_idx = (0..cfg.num_hidden_layers).find(|&i| cfg.is_full(i)).expect("full layer");
    let h = cfg.hidden_size;
    let hc = cfg.hc_count * h;
    let bf16_bytes = |vals: &[f32]| -> Vec<u8> { vals.iter().flat_map(|&v| f32_to_bf16(v).to_le_bytes()).collect() };

    let mut all: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    for name in base_w.names() {
        let info = base_w.info(name).unwrap();
        let dt = match info.dtype {
            dluth_core::DType::BF16 => "BF16",
            dluth_core::DType::I64 => "I64",
            dluth_core::DType::F32 => "F32",
            dluth_core::DType::I8 => "I8",
            dluth_core::DType::U8 => "U8",
            dluth_core::DType::F8E4M3 => "F8_E4M3",
            dluth_core::DType::F8E8M0 => "F8_E8M0",
            dluth_core::DType::F16 => "F16",
            dluth_core::DType::I32 => "I32",
        };
        all.push((name.to_string(), dt, info.shape.clone(), base_w.bytes(name).unwrap().to_vec()));
    }

    let pre_emb: Vec<f32> = (0..h).map(|i| -0.25 + 0.05 * ((i % 7) as f32)).collect();
    let pre_hid: Vec<f32> = (0..hc).map(|i| -0.15 + 0.03 * ((i % 11) as f32)).collect();
    let mut fc_emb = vec![0.0f32; h * h];
    let mut fc_hid = vec![0.0f32; h * h];
    for r in 0..h {
        for c in 0..h {
            fc_emb[r * h + c] = if r == c { 0.4 } else { 0.02 * (((r + c) % 5) as f32 - 2.0) };
            fc_hid[r * h + c] = if r == c { 0.7 } else { 0.01 * (((r * 3 + c) % 5) as f32 - 2.0) };
        }
    }
    all.push(("mtp.pre_fc_norm_embedding.weight".into(), "BF16", vec![h], bf16_bytes(&pre_emb)));
    all.push(("mtp.pre_fc_norm_hidden.weight".into(), "BF16", vec![hc], bf16_bytes(&pre_hid)));
    all.push(("mtp.fc_embedding.weight".into(), "BF16", vec![h, h], bf16_bytes(&fc_emb)));
    all.push(("mtp.fc_hidden.weight".into(), "BF16", vec![h, h], bf16_bytes(&fc_hid)));

    let src_p = format!("model.language_model.layers.{full_idx}");
    for suf in [
        "attn_hyper_connection.hc_norm.weight",
        "attn_hyper_connection.input_mix_weight_down.weight",
        "attn_hyper_connection.input_mix_weight_up.weight",
        "attn_hyper_connection.block_inject_weight.weight",
        "mlp_hyper_connection.hc_norm.weight",
        "mlp_hyper_connection.input_mix_weight_down.weight",
        "mlp_hyper_connection.input_mix_weight_up.weight",
        "mlp_hyper_connection.block_inject_weight.weight",
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
        "self_attn.indexer.index_qk_proj.weight",
        "self_attn.indexer.q_layernorm.weight",
        "self_attn.indexer.k_layernorm.weight",
        "mlp.gate.weight",
        "mlp.experts.gate_up_proj",
        "mlp.experts.down_proj",
        "mlp.shared_expert.gate_proj.weight",
        "mlp.shared_expert.up_proj.weight",
        "mlp.shared_expert.down_proj.weight",
        "mlp.shared_expert_gate.weight",
    ] {
        let sname = format!("{src_p}.{suf}");
        all.push((
            format!("mtp.layers.0.{suf}"),
            "BF16",
            base_w.info(&sname).unwrap().shape.clone(),
            base_w.bytes(&sname).unwrap().to_vec(),
        ));
    }
    for suf in ["hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"] {
        let sname = format!("model.language_model.hyper_connection_mixer.{suf}");
        all.push((
            format!("mtp.hyper_connection_mixer.{suf}"),
            "BF16",
            base_w.info(&sname).unwrap().shape.clone(),
            base_w.bytes(&sname).unwrap().to_vec(),
        ));
    }
    let mut header = Map::new();
    let mut data = Vec::new();
    for (name, dt, shape, bytes) in &all {
        let start = data.len();
        data.extend_from_slice(bytes);
        header.insert(name.clone(), json!({ "dtype": dt, "shape": shape, "data_offsets": [start, data.len()] }));
    }
    let hb = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut raw = Vec::with_capacity(8 + hb.len() + data.len());
    raw.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    raw.extend_from_slice(&hb);
    raw.extend_from_slice(&data);
    std::fs::write(dir.path().join("model.safetensors"), raw).unwrap();
    dir
}

#[test]
fn cuda_qwen4_verify_and_rollback_matches_cpu_across_accept_counts() {
    let dir = fixture();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let base_bufs = dev.live_buffers();

    // Prompt length 11 crosses indexer_compress_ratio boundaries during verify rollbacks.
    let prompt: Vec<u32> = (1..=11).collect();
    let max_new = 14usize;
    let eos = cfg.eos_token_id;

    let mut cpu = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    cpu.feed(&prompt, 0).unwrap();
    let mut want = prompt.clone();
    cpu.continue_drafted(&mut want, max_new, eos, 0, &mut |s| argmax(s), &mut |_| true).unwrap();
    let want_gen = &want[prompt.len()..];

    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut gpu = Qwen4::with_ops(cfg.clone(), &weights, 64, ops).unwrap();

    // 1. All-wrong guesses (forces GDN + PLE + QSA rollback on every sweep).
    gpu.feed(&prompt, 0).unwrap();
    let mut got = prompt.clone();
    let stats = gpu
        .continue_with_proposer(
            &mut got,
            max_new,
            eos,
            3,
            &mut |text, room| {
                let idx = text.len() - prompt.len();
                (0..room).map(|j| (want_gen.get(idx + j).copied().unwrap_or(0) + 1) % cfg.vocab_size as u32).collect()
            },
            &mut |s| argmax(s),
            &mut |_| true,
        )
        .unwrap();
    assert_eq!(got, want, "CUDA all-wrong verify/rollback must match CPU exactly");
    assert_eq!(stats.accepted, 0);
    // Verify the post-rollback logits (not only argmax) match clean CPU state: catches silent
    // GDN recurrent or PLE state drift when rejected drafts are not restored.
    let probe_tok = *got.last().unwrap();
    let probe_pos = got.len() - 1;
    let gpu_probe = gpu.forward_token(probe_tok, probe_pos).unwrap();
    let mut cpu_probe_model = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    cpu_probe_model.feed(&want[..want.len() - 1], 0).unwrap();
    let cpu_probe = cpu_probe_model.forward_token(probe_tok, probe_pos).unwrap();
    let max_logit_diff = gpu_probe.iter().zip(&cpu_probe).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_logit_diff < 5e-3, "post-rollback logits drifted from CPU by {max_logit_diff} (expected < 5e-3)");
    gpu.reset().unwrap();
    gpu.feed(&prompt, 0).unwrap();
    for (offset, &tok) in want[prompt.len()..want.len() - 1].iter().enumerate() {
        gpu.feed(&[tok], prompt.len() + offset).unwrap();
    }
    let gpu_clean = gpu.forward_token(probe_tok, probe_pos).unwrap();
    let max_gpu_diff = gpu_probe.iter().zip(&gpu_clean).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    // Rollback restores exact GDN, PLE, and QSA state on the device, so post-rollback logits
    // match a clean GPU run within floating-point Matmat batching rounding (< 1e-5).
    assert!(
        max_gpu_diff < 1e-5,
        "post-rollback GPU logits drifted from clean GPU run by {max_gpu_diff} (expected < 1e-5)"
    );

    // 2. Partial accept (first right, second wrong -> mid-batch rollback across block boundaries).
    gpu.reset().unwrap();
    gpu.feed(&prompt, 0).unwrap();
    let mut got = prompt.clone();
    let stats = gpu
        .continue_with_proposer(
            &mut got,
            max_new,
            eos,
            3,
            &mut |text, room| {
                let idx = text.len() - prompt.len();
                (0..room)
                    .map(|j| {
                        let truth = want_gen.get(idx + j).copied().unwrap_or(0);
                        if j == 1 {
                            (truth + 1) % cfg.vocab_size as u32
                        } else {
                            truth
                        }
                    })
                    .collect()
            },
            &mut |s| argmax(s),
            &mut |_| true,
        )
        .unwrap();
    assert_eq!(got, want, "CUDA partial-accept verify/rollback must match CPU exactly");
    assert!(stats.accepted > 0 && stats.accepted < stats.drafted);

    // 3. All-right guesses (full accept, zero rollbacks).
    gpu.reset().unwrap();
    gpu.feed(&prompt, 0).unwrap();
    let mut got = prompt.clone();
    let stats = gpu
        .continue_with_proposer(
            &mut got,
            max_new,
            eos,
            3,
            &mut |text, room| {
                let idx = text.len() - prompt.len();
                (0..room).map(|j| want_gen.get(idx + j).copied().unwrap_or(0)).collect()
            },
            &mut |s| argmax(s),
            &mut |_| true,
        )
        .unwrap();
    assert_eq!(got, want, "CUDA all-right verify must match CPU exactly");
    assert_eq!(stats.accepted, stats.drafted);

    drop(gpu);
    assert_eq!(dev.live_buffers(), base_bufs, "CUDA verify/rollback checkpoints must leak zero buffers");
}

#[test]
fn cuda_qwen4_mtp_matches_cpu_and_drafts_losslessly() {
    let dir = build_tiny_mtp_cuda_dir("mtp");
    let cfg = load_config(dir.path()).unwrap();
    let weights = Weights::open_dir(dir.path()).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let base_bufs = dev.live_buffers();

    let prompt: Vec<u32> = vec![1, 5, 9, 13, 17, 21, 25, 29];
    let max_new = 14usize;
    let eos = cfg.eos_token_id;

    let mut cpu = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
    cpu.set_mtp_active(true).unwrap();
    cpu.feed(&prompt, 0).unwrap();
    let mut want = prompt.clone();
    let cpu_stats = cpu.continue_drafted(&mut want, max_new, eos, 2, &mut |s| argmax(s), &mut |_| true).unwrap();

    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, dir.path()).unwrap();
    let mut gpu = Qwen4::with_ops(cfg.clone(), &weights, 64, ops).unwrap();
    assert!(gpu.has_mtp());
    gpu.set_mtp_active(true).unwrap();
    for guesses in [1usize, 2, 3] {
        gpu.reset().unwrap();
        gpu.feed(&prompt, 0).unwrap();
        let mut got = prompt.clone();
        let stats = gpu.continue_drafted(&mut got, max_new, eos, guesses, &mut |s| argmax(s), &mut |_| true).unwrap();
        assert_eq!(got, want, "CUDA MTP guesses={guesses} must match CPU token-for-token");
        assert!(stats.drafted > 0);
        if guesses == 2 {
            assert_eq!(stats.accepted, cpu_stats.accepted, "CUDA MTP draft acceptance must match CPU oracle");
        }
    }

    // Verify multi-turn snapshot/restore with MTP active on GPU.
    gpu.reset().unwrap();
    gpu.feed(&prompt, 0).unwrap();
    let snap = gpu.snapshot().unwrap();
    let turn2: [u32; 4] = [3, 7, 11, 15];
    gpu.feed(&turn2, prompt.len()).unwrap();
    let mut want_t2 = [prompt.as_slice(), turn2.as_slice()].concat();
    gpu.continue_drafted(&mut want_t2, 8, eos, 2, &mut |s| argmax(s), &mut |_| true).unwrap();

    gpu.restore(&snap).unwrap();
    gpu.feed(&turn2, prompt.len()).unwrap();
    let mut got_t2 = [prompt.as_slice(), turn2.as_slice()].concat();
    gpu.continue_drafted(&mut got_t2, 8, eos, 2, &mut |s| argmax(s), &mut |_| true).unwrap();
    assert_eq!(got_t2, want_t2, "CUDA MTP snapshot/restore must match clean continuation");

    // A live snapshot must hold no device buffers after the model is dropped.
    drop(gpu);
    assert_eq!(dev.live_buffers(), base_bufs, "CUDA MTP must leak zero device buffers");
    drop(snap);
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B_NVFP4 and a GB10"]
fn real_qwen4_mtp_speculative_matches_greedy_on_gb10() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B_NVFP4") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B_NVFP4 not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.mtp_num_hidden_layers, 1);
    let weights = Weights::open_dir(&dir).unwrap();
    let tok = dluth_model::tokenizer::Tokenizer::from_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let base_bufs = dev.live_buffers();

    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut model = Qwen4::with_ops(cfg.clone(), &weights, 4096, ops).unwrap();
    assert!(model.has_mtp());

    let prompt = tok
        .encode("<|im_start|>user\nWrite a Rust function to compute Fibonacci numbers iteratively.<|im_end|>\n<|im_start|>assistant\n<|thought|>\n")
        .unwrap();
    let max_new = 48usize;
    let eos = cfg.eos_token_id;

    // Baseline: guesses = 0, MTP inactive.
    model.feed(&prompt, 0).unwrap();
    let mut want = prompt.clone();
    let t0 = std::time::Instant::now();
    let base_stats = model.continue_drafted(&mut want, max_new, eos, 0, &mut |s| argmax(s), &mut |_| true).unwrap();
    let base_s = t0.elapsed().as_secs_f64();

    // Speculative: guesses = 2, MTP active.
    model.reset().unwrap();
    model.set_mtp_active(true).unwrap();
    model.feed(&prompt, 0).unwrap();
    let mut got = prompt.clone();
    let t1 = std::time::Instant::now();
    let spec_stats = model.continue_drafted(&mut got, max_new, eos, 2, &mut |s| argmax(s), &mut |_| true).unwrap();
    let spec_s = t1.elapsed().as_secs_f64();

    let rate = 100.0 * spec_stats.accepted as f64 / spec_stats.drafted.max(1) as f64;
    eprintln!(
        "real BE-NVFP4 MTP ({max_new} tok): base={:.1} tok/s ({} sweeps), spec(k=2)={:.1} tok/s ({} sweeps, {}/{} = {:.1}% accepted)",
        max_new as f64 / base_s,
        base_stats.sweeps,
        max_new as f64 / spec_s,
        spec_stats.sweeps,
        spec_stats.accepted,
        spec_stats.drafted,
        rate,
    );
    assert_eq!(got, want, "real BE-NVFP4 MTP speculative tokens must match greedy baseline exactly");
    assert!(spec_stats.drafted > 0);
    assert!(rate >= 50.0, "expected >= 50% MTP acceptance on real BE-NVFP4, got {rate:.1}%");

    drop(model);
    assert_eq!(dev.live_buffers(), base_bufs, "real BE-NVFP4 MTP must leak zero device buffers");
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B_NVFP4 and a GB10"]
fn profile_qwen4_decode_and_mtp_on_gb10() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B_NVFP4") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B_NVFP4 not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let stats = ops.stats();
    let mut model = Qwen4::with_ops(cfg.clone(), &weights, 4096, ops).unwrap();
    model.set_mtp_active(true).unwrap();

    // Warm up 64 tokens so every lazy weight and pool buffer is resident.
    let prompt: Vec<u32> = (0..64).map(|i| ((i * 37 + 100) % cfg.vocab_size) as u32).collect();
    model.feed(&prompt, 0).unwrap();
    let _ = model.next_scores().unwrap();

    // 1. Untimed steady-state single-token decode (20 tokens, MTP off).
    model.reset().unwrap();
    model.set_mtp_active(false).unwrap();
    model.feed(&prompt, 0).unwrap();
    let _ = model.next_scores().unwrap();
    let s0 = *stats.borrow();
    let t0 = std::time::Instant::now();
    for step in 0..20usize {
        let _ = model.forward_token(100 + step as u32, prompt.len() + step).unwrap();
    }
    let dt_ms = t0.elapsed().as_secs_f64() * 1000.0 / 20.0;
    let s1 = *stats.borrow();
    eprintln!(
        "=== UNTIMED 1-TOKEN DECODE ===\n  {:.2} ms/tok ({:.1} tok/s), waits={}, copies_in={}, copies_out={}, matmat={}",
        dt_ms,
        1000.0 / dt_ms,
        (s1.waits - s0.waits) / 20,
        (s1.copies_in - s0.copies_in) / 20,
        (s1.copies_out - s0.copies_out) / 20,
        (s1.matmat - s0.matmat) / 20,
    );

    // 2. Per-kernel breakdown for 1 steady-state decode token.
    dev.time_kernels(true);
    let _ = model.forward_token(200, prompt.len() + 20).unwrap();
    let times = dev.kernel_times();
    dev.time_kernels(false);
    let mut by_name: std::collections::BTreeMap<String, (f64, usize)> = std::collections::BTreeMap::new();
    let mut total_ms = 0.0f64;
    let mut total_launches = 0usize;
    for ((name, _blocks), (dur, count)) in times {
        let ms = dur.as_secs_f64() * 1000.0;
        total_ms += ms;
        total_launches += count;
        let e = by_name.entry(name).or_default();
        e.0 += ms;
        e.1 += count;
    }
    let mut rows: Vec<(String, f64, usize)> = by_name.into_iter().map(|(k, (ms, n))| (k, ms, n)).collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    eprintln!("=== PER-KERNEL 1-TOKEN DECODE (total {total_ms:.2} ms across {total_launches} launches) ===");
    for (name, ms, n) in &rows {
        eprintln!("  {:32} {:7.2} ms  ({:4} launches, {:5.1} us/launch)", name, ms, n, ms * 1000.0 / (*n as f64));
    }

    // 3. Per-kernel breakdown for 1 MTP K=1 speculative sweep (2 tokens verified).
    model.reset().unwrap();
    model.set_mtp_active(true).unwrap();
    model.feed(&prompt, 0).unwrap();
    let mut text = prompt.clone();
    // Run 10 tokens untimed to get steady-state K=1 speed, then 1 timed sweep.
    let t0 = std::time::Instant::now();
    let st = model.continue_drafted(&mut text, 20, cfg.eos_token_id, 1, &mut |s| argmax(s), &mut |_| true).unwrap();
    let mtp_ms = t0.elapsed().as_secs_f64() * 1000.0;
    eprintln!(
        "=== UNTIMED MTP K=1 (20 tok) ===\n  {:.2} ms/sweep ({:.1} tok/s), sweeps={}, drafted={}, accepted={}",
        mtp_ms / st.sweeps.max(1) as f64,
        20_000.0 / mtp_ms,
        st.sweeps,
        st.drafted,
        st.accepted,
    );
    let last_tok = *text.last().unwrap();
    model.feed(&[last_tok], text.len() - 1).unwrap();
    dev.time_kernels(true);
    let _ = model.continue_drafted(&mut text, 3, cfg.eos_token_id, 1, &mut |s| argmax(s), &mut |_| true).unwrap();
    let mtp_times = dev.kernel_times();
    dev.time_kernels(false);
    let mut mtp_by_name: std::collections::BTreeMap<String, (f64, usize)> = std::collections::BTreeMap::new();
    let mut mtp_total_ms = 0.0f64;
    let mut mtp_total_launches = 0usize;
    for ((name, _blocks), (dur, count)) in mtp_times {
        let ms = dur.as_secs_f64() * 1000.0;
        mtp_total_ms += ms;
        mtp_total_launches += count;
        let e = mtp_by_name.entry(name).or_default();
        e.0 += ms;
        e.1 += count;
    }
    let mut mtp_rows: Vec<(String, f64, usize)> = mtp_by_name.into_iter().map(|(k, (ms, n))| (k, ms, n)).collect();
    mtp_rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    eprintln!(
        "=== PER-KERNEL MTP K=1 (~1-2 sweeps, total {mtp_total_ms:.2} ms across {mtp_total_launches} launches) ==="
    );
    for (name, ms, n) in mtp_rows.iter().take(20) {
        eprintln!("  {:32} {:7.2} ms  ({:4} launches, {:5.1} us/launch)", name, ms, n, ms * 1000.0 / (*n as f64));
    }
}

#[test]
fn cuda_graph_decode_and_verify_match_cpu_across_sparse_boundary() {
    // Runs both 1-token decode (`step_one` CUDA Graph) and speculative `verify_batch` CUDA Graph
    // across `indexer_budget` (dense -> sparse transition) and a second sequence reset, verifying
    // tight parity with the CPU oracle and zero leaked device buffers on drop.
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let max_seq = (cfg.indexer_budget + 32).max(48);
    let tokens: Vec<u32> = (0..(cfg.indexer_budget + 8)).map(|i| (i % 13) as u32 + 1).collect();

    {
        let mut cpu = Qwen4::new(cfg.clone(), &weights, max_seq).unwrap();
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut gpu = Qwen4::with_ops(cfg.clone(), &weights, max_seq, ops).unwrap();

        // Sequence 1: 1-token decode crossing `indexer_budget` (exercises warm, capture, replay,
        // dense->sparse recapture, and replay in sparse mode).
        for (pos, &tok) in tokens.iter().enumerate() {
            let want = cpu.forward_token(tok, pos).unwrap();
            let got = gpu.forward_token(tok, pos).unwrap();
            let diff = close_scores(&got, &want, &format!("graph step_one pos={pos}"));
            assert!(diff <= 1e-4, "graph step_one pos={pos}: max diff {diff} > 1e-4");
        }

        // Sequence 2: reset and verify speculative `continue_with_proposer` across dense->sparse.
        let mut cpu_text = tokens[..2].to_vec();
        let mut gpu_text = tokens[..2].to_vec();
        cpu.feed(&cpu_text, 0).unwrap();
        gpu.feed(&gpu_text, 0).unwrap();
        let steps = cfg.indexer_budget + 6;
        let greedy = |scores: &[f32]| -> u32 {
            scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
        };
        for _ in 0..steps {
            let next = greedy(&cpu.next_scores().unwrap());
            cpu_text.push(next);
            cpu.feed(&[next], cpu_text.len() - 1).unwrap();
        }
        let mut prop_i = 0usize;
        gpu.continue_with_proposer(
            &mut gpu_text,
            steps,
            u32::MAX,
            2,
            &mut |cur, room| {
                // Alternate matching and mismatching drafts so both accept and rollback paths run.
                prop_i += 1;
                (0..room)
                    .map(|j| if prop_i.is_multiple_of(2) { cur[cur.len() - 1] } else { (j as u32 + 1) % 7 })
                    .collect()
            },
            &mut |scores| greedy(scores),
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(gpu_text, cpu_text, "graph verify_batch diverged from CPU across dense->sparse boundary");

        // Sequence 3: feed a much wider prompt than earlier sequences so QSA reallocates its
        // cached per-step scratch buffers, then verify both `step_one` and `verify_batch`
        // invalidate and recapture cleanly instead of dereferencing freed scratch pointers.
        let wide_prompt: Vec<u32> = (0..(cfg.indexer_budget + 12)).map(|i| ((i * 3 + 2) % 19) as u32 + 1).collect();
        let mut cpu_wide = wide_prompt.clone();
        let mut gpu_wide = wide_prompt.clone();
        cpu.feed(&cpu_wide, 0).unwrap();
        gpu.feed(&gpu_wide, 0).unwrap();
        for _ in 0..4 {
            let want = cpu.next_scores().unwrap();
            let got = gpu.next_scores().unwrap();
            let diff = close_scores(&got, &want, "post-wide-prefill step_one");
            assert!(diff <= 1e-4, "post-wide-prefill step_one: max diff {diff} > 1e-4");
            let next = greedy(&want);
            cpu_wide.push(next);
            gpu_wide.push(next);
            cpu.feed(&[next], cpu_wide.len() - 1).unwrap();
            gpu.feed(&[next], gpu_wide.len() - 1).unwrap();
        }
        for _ in 0..4 {
            let next = greedy(&cpu.next_scores().unwrap());
            cpu_wide.push(next);
            cpu.feed(&[next], cpu_wide.len() - 1).unwrap();
        }
        gpu.continue_with_proposer(
            &mut gpu_wide,
            4,
            u32::MAX,
            2,
            &mut |cur, room| (0..room).map(|j| (cur[cur.len() - 1] + j as u32) % 17 + 1).collect(),
            &mut |scores| greedy(scores),
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(gpu_wide, cpu_wide, "graph verify_batch diverged after wider-prefill scratch reallocation");
    }
    assert_eq!(dev.live_buffers(), 0, "leaked device buffers after dropping graph-cached model");
}

#[test]
fn cuda_graph_dense_verify_capture_across_compress_ratio_boundary() {
    // Regression test: on a fresh model below `indexer_budget` (dense mode), `prepare_step`
    // and `step_with_dpos` must agree on the `scores_buf` scratch size (`blocks = 0`) so
    // crossing a multiple of `indexer_compress_ratio` between the warm verify step and the
    // CUDA-graph capture step never triggers `cuMemAlloc` inside `begin_capture`.
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let mut cfg = load_config(&dir).unwrap();
    let ratio = cfg.indexer_compress_ratio.max(2);
    cfg.indexer_budget = cfg.indexer_budget.max(ratio * 12);
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let max_seq = cfg.indexer_budget + 16;
    let greedy = |scores: &[f32]| -> u32 {
        scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
    };

    // Sweep prompt lengths across one full `compress_ratio` period on fresh models so one
    // iteration is guaranteed to cross an `end / ratio` boundary on the exact capture step.
    for extra in 0..ratio {
        let prompt_len = ratio * 3 + extra;
        let prompt: Vec<u32> = (0..prompt_len).map(|i| ((i * 5 + 1) % 17) as u32 + 1).collect();
        let mut cpu = Qwen4::new(cfg.clone(), &weights, max_seq).unwrap();
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut gpu = Qwen4::with_ops(cfg.clone(), &weights, max_seq, ops).unwrap();

        let mut cpu_text = prompt.clone();
        let mut gpu_text = prompt;
        // Feed token-by-token so QSA scratch starts at single-token size, matching a live
        // sequence whose verify batch size exceeds earlier `scores_buf` allocations.
        for (p, &tok) in cpu_text.iter().enumerate() {
            cpu.feed(&[tok], p).unwrap();
            gpu.feed(&[tok], p).unwrap();
        }
        let steps = ratio * 2 + 2;
        for _ in 0..steps {
            let next = greedy(&cpu.next_scores().unwrap());
            cpu_text.push(next);
            cpu.feed(&[next], cpu_text.len() - 1).unwrap();
        }
        gpu.continue_with_proposer(
            &mut gpu_text,
            steps,
            u32::MAX,
            1,
            &mut |cur, room| vec![cur[cur.len() - 1]; room],
            &mut |scores| greedy(scores),
            &mut |_| true,
        )
        .unwrap();
        assert_eq!(gpu_text, cpu_text, "dense verify capture diverged for prompt_len={prompt_len}");
    }
    assert_eq!(dev.live_buffers(), 0, "leaked device buffers after dense verify capture test");
}

#[test]
fn qwen4_cuda_verify_topk_matches_full_vocab_sampling() {
    use dluth_model::inkling::sample::{Sampler, Sampling};

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let dir = fixture();
    let (weights, cfg) = open();
    let max_seq = 64;
    let prompt = [1u32, 2, 3, 4];

    {
        let ops_full = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut gpu_full = Qwen4::with_ops(cfg.clone(), &weights, max_seq, ops_full).unwrap();
        let ops_topk = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut gpu_topk = Qwen4::with_ops(cfg.clone(), &weights, max_seq, ops_topk).unwrap();

        for sampling in [
            Sampling::greedy(),
            Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 1.5, seed: 0 },
            Sampling { temperature: 1.0, top_p: 1.0, top_k: 1, presence_penalty: 0.0, seed: 7 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 0.0, seed: 19 },
            Sampling { temperature: 0.7, top_p: 0.8, top_k: 5, presence_penalty: 0.0, seed: 42 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 0, presence_penalty: 0.0, seed: 99 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 0, presence_penalty: 1.5, seed: 99 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 1.5, seed: 19 },
            Sampling { temperature: 0.7, top_p: 0.8, top_k: 5, presence_penalty: -0.6, seed: 42 },
        ] {
            gpu_full.reset().unwrap();
            gpu_topk.reset().unwrap();
            gpu_full.feed(&prompt, 0).unwrap();
            gpu_topk.feed(&prompt, 0).unwrap();

            let mut want = prompt.to_vec();
            let mut got = prompt.to_vec();
            let mut s_full = Sampler::new(sampling);
            let mut s_topk = Sampler::new(sampling);

            let want_stats = gpu_full
                .continue_with_proposer(
                    &mut want,
                    16,
                    u32::MAX,
                    3,
                    &mut |cur, room| (0..room).map(|j| (cur[cur.len() - 1] + j as u32) % 17).collect(),
                    &mut |scores| s_full.pick(scores),
                    &mut |_| true,
                )
                .unwrap();
            let got_stats = gpu_topk
                .continue_with_proposer_sampled(
                    &mut got,
                    16,
                    u32::MAX,
                    3,
                    &mut |cur, room| (0..room).map(|j| (cur[cur.len() - 1] + j as u32) % 17).collect(),
                    &mut s_topk,
                    &mut |_| true,
                )
                .unwrap();

            assert_eq!(got, want, "GPU top-k sampling diverged from full-vocab sampling for {sampling:?}");
            assert_eq!(got_stats, want_stats, "GPU top-k verify stats diverged for {sampling:?}");
        }

        // Exercise mid-verify-batch `reset_seen_on` inside captured CUDA Graph replay using an
        // oracle proposer whose draft tokens are accepted across the reset boundary, with a
        // negative penalty (boosts seen tokens) so ignoring the reset on the post-reset row
        // changes the chosen token.
        let mut found = None;
        for pen in [-0.01f32, -0.02, -0.04, -0.06, -0.08, -0.12, -0.16, -0.20, -0.30, -0.5] {
            let s = Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: pen, seed: 0 };
            gpu_full.reset().unwrap();
            gpu_full.feed(&prompt, 0).unwrap();
            let mut no_reset = prompt.to_vec();
            let mut samp = Sampler::new(s);
            gpu_full
                .continue_drafted(&mut no_reset, 16, u32::MAX, 0, &mut |scores| samp.pick(scores), &mut |_| true)
                .unwrap();
            let first = no_reset[prompt.len()];
            if let Some(rt) = no_reset[prompt.len() + 1..prompt.len() + 4].iter().copied().find(|&t| t != first) {
                gpu_full.reset().unwrap();
                gpu_full.feed(&prompt, 0).unwrap();
                let mut with_reset = prompt.to_vec();
                let mut samp2 = Sampler::new(s);
                samp2.reset_seen_on(Some(rt));
                gpu_full
                    .continue_drafted(&mut with_reset, 16, u32::MAX, 0, &mut |scores| samp2.pick(scores), &mut |_| true)
                    .unwrap();
                if with_reset != no_reset {
                    found = Some((s, rt, with_reset));
                    break;
                }
            }
        }
        let (reset_sampling, reset_tok, want) =
            found.expect("tiny fixture must have a mid-batch reset token that changes post-reset tokens");

        gpu_topk.reset().unwrap();
        gpu_topk.feed(&prompt, 0).unwrap();
        let mut got = prompt.to_vec();
        let mut s_topk = Sampler::new(reset_sampling);
        s_topk.reset_seen_on(Some(reset_tok));
        let got_stats = gpu_topk
            .continue_with_proposer_sampled(
                &mut got,
                16,
                u32::MAX,
                5,
                &mut |cur, room| {
                    let start = cur.len();
                    want.get(start..(start + room).min(want.len())).unwrap_or(&[]).to_vec()
                },
                &mut s_topk,
                &mut |_| true,
            )
            .unwrap();
        assert_eq!(got, want, "GPU penalized verify top-k diverged across mid-batch reset_seen_on");
        assert!(got_stats.accepted >= 5, "expected accepted drafts across reset boundary, got {got_stats:?}");
    }
    assert_eq!(dev.live_buffers(), 0, "leaked device buffers after dropping top-k verify models");
}

#[test]
fn cuda_multi_slot_shares_ple_and_matches_solo_cpu() {
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let prompts: [Vec<u32>; 3] = [vec![1, 5, 9, 13], vec![2, 6, 10, 14, 18, 22], vec![3, 7, 11, 15, 19]];
    let greedy = |scores: &[f32]| -> u32 {
        scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
    };

    {
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut gpu = Qwen4::with_slots(cfg.clone(), &weights, 64, 3, ops).unwrap();
        let mut cpus: Vec<Qwen4Cpu<'_>> = (0..3).map(|_| Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap()).collect();

        let mut next = [0u32; 3];
        for i in 0..3 {
            gpu.feed_slot(i, &prompts[i], 0).unwrap();
            cpus[i].feed(&prompts[i], 0).unwrap();
            let got = gpu.next_scores_slot(i).unwrap();
            let want = cpus[i].next_scores().unwrap();
            let diff = close_scores(&got, &want, &format!("multi-slot prompt slot={i}"));
            assert!(diff <= 2e-4, "slot {i} prompt max diff {diff}");
            next[i] = greedy(&want);
        }

        for step in 0..6 {
            let batch = [(2, next[2]), (0, next[0]), (1, next[1])];
            let got_all = gpu.decode_slots(&batch).unwrap();
            for (idx, &(slot, tok)) in batch.iter().enumerate() {
                let p = cpus[slot].next_position();
                let want = cpus[slot].forward_token(tok, p).unwrap();
                let diff = close_scores(&got_all[idx], &want, &format!("multi-slot step={step} slot={slot}"));
                assert!(diff <= 2e-4, "step {step} slot {slot} max diff {diff}");
                next[slot] = greedy(&want);
            }
        }
    }
    assert_eq!(dev.live_buffers(), 0, "leaked device buffers after dropping multi-slot GPU model");
}

#[test]
fn cuda_multi_slot_batched_decode_matches_cpu_across_nvfp4_sparse_and_widths() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();

    // 1. BF16 mixed dense/sparse QSA positions across B = 2, 4, 8 and matmat launch-count check
    //    proving weights are read once per batched sweep rather than once per slot.
    {
        let dir = fixture();
        let weights = Weights::open_dir(&dir).unwrap();
        let cfg = load_config(&dir).unwrap();
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let stats = ops.stats();
        let mut gpu = Qwen4::with_slots(cfg.clone(), &weights, 96, 8, ops).unwrap();
        let mut cpus: Vec<Qwen4Cpu<'_>> = (0..8).map(|_| Qwen4Cpu::new(cfg.clone(), &weights, 96).unwrap()).collect();

        // Mix lengths below and above indexer_budget (16) so dense and sparse QSA slots decode together.
        let lengths = [4usize, 15, 21, 29, 6, 17, 25, 33];
        let mut next = [0u32; 8];
        for (slot, &len) in lengths.iter().enumerate() {
            let prompt: Vec<u32> = (0..len).map(|j| ((slot * 13 + j * 7 + 1) % cfg.vocab_size) as u32).collect();
            gpu.feed_slot(slot, &prompt, 0).unwrap();
            cpus[slot].feed(&prompt, 0).unwrap();
            let want = cpus[slot].next_scores().unwrap();
            next[slot] = argmax(&want);
        }

        // Measure single-slot matmat launches on slot 0 (1 decode step via forward_token_slot).
        let solo_before = stats.borrow().matmat;
        let solo_p0 = cpus[0].next_position();
        let solo_want0 = cpus[0].forward_token(next[0], solo_p0).unwrap();
        let solo_got0 = gpu.forward_token_slot(0, next[0], solo_p0).unwrap();
        let solo_matmat = stats.borrow().matmat - solo_before;
        assert!(close_scores(&solo_got0, &solo_want0, "solo baseline slot 0") <= 2e-4);
        next[0] = argmax(&solo_want0);

        for width in [2usize, 4, 8] {
            let batch: Vec<(usize, u32)> = (0..width).map(|s| (s, next[s])).collect();
            let before = stats.borrow().matmat;
            let got_all = gpu.decode_slots(&batch).unwrap();
            let batched_matmat = stats.borrow().matmat - before;
            if width >= 4 {
                assert!(
                    batched_matmat < solo_matmat * 2,
                    "B={width} decode_slots used {batched_matmat} matmat calls vs {solo_matmat} solo; weights were not batched"
                );
            }
            for (idx, &(slot, tok)) in batch.iter().enumerate() {
                let p = cpus[slot].next_position();
                let want = cpus[slot].forward_token(tok, p).unwrap();
                let diff = close_scores(&got_all[idx], &want, &format!("BF16 B={width} slot={slot}"));
                assert!(diff <= 2e-4, "BF16 B={width} slot={slot} max diff {diff}");
                assert_eq!(argmax(&got_all[idx]), argmax(&want), "BF16 B={width} slot={slot} greedy mismatch");
                next[slot] = argmax(&want);
            }
        }
    }

    // 2. ModelOpt NVFP4 + FP8 PLE across B = 2 (decode_routed_batch), B = 4 (verify_routed_grouped),
    //    and B = 9 (moe_batch / prefill_routed_device).
    {
        let dir = build_tiny_nvfp4("batch-slots");
        let cfg = load_config(&dir.0).unwrap();
        let weights = Weights::open_dir(&dir.0).unwrap();
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir.0).unwrap();
        let mut gpu = Qwen4::with_slots(cfg.clone(), &weights, 64, 9, ops).unwrap();
        let mut cpus: Vec<Qwen4Cpu<'_>> = (0..9).map(|_| Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap()).collect();

        let mut next = [0u32; 9];
        for slot in 0..9 {
            let len = 5 + (slot * 3) % 18;
            let prompt: Vec<u32> = (0..len).map(|j| ((slot * 11 + j * 5 + 2) % cfg.vocab_size) as u32).collect();
            gpu.feed_slot(slot, &prompt, 0).unwrap();
            cpus[slot].feed(&prompt, 0).unwrap();
            let want = cpus[slot].next_scores().unwrap();
            next[slot] = argmax(&want);
        }

        for width in [2usize, 4, 9] {
            let batch: Vec<(usize, u32)> = (0..width).map(|s| (s, next[s])).collect();
            let got_all = gpu.decode_slots(&batch).unwrap();
            for (idx, &(slot, tok)) in batch.iter().enumerate() {
                let p = cpus[slot].next_position();
                let want = cpus[slot].forward_token(tok, p).unwrap();
                let g_lp = log_softmax(&got_all[idx]);
                let c_lp = log_softmax(&want);
                let mut order: Vec<usize> = (0..c_lp.len()).collect();
                order.sort_by(|&i, &j| c_lp[j].total_cmp(&c_lp[i]));
                for &id in &order[..5] {
                    let diff = (g_lp[id] - c_lp[id]).abs();
                    assert!(
                        diff < 0.005,
                        "NVFP4 B={width} slot={slot} token {id}: GPU {} vs CPU {} (diff {diff})",
                        g_lp[id],
                        c_lp[id]
                    );
                }
                assert_eq!(argmax(&got_all[idx]), argmax(&want), "NVFP4 B={width} slot={slot} greedy mismatch");
                next[slot] = argmax(&want);
            }
        }
    }
    assert_eq!(dev.live_buffers(), 0, "leaked device buffers after multi-slot batched decode tests");
}

#[test]
fn cuda_multi_slot_batched_lm_head_and_graph_replay_match_cpu() {
    use dluth_model::inkling::sample::{Sampler, Sampling};
    let dir = fixture();
    let weights = Weights::open_dir(&dir).unwrap();
    let cfg = load_config(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();

    {
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let stats = ops.stats();
        let mut gpu = Qwen4::with_slots(cfg.clone(), &weights, 96, 4, ops).unwrap();
        let mut cpus: Vec<Qwen4Cpu<'_>> = (0..4).map(|_| Qwen4Cpu::new(cfg.clone(), &weights, 96).unwrap()).collect();

        // Start right below indexer_budget (16) so slots cross dense -> sparse on staggered steps,
        // exercising multi-slot CUDA graph warmup, capture, replay, invalidation, and recapture.
        let lengths = [12usize, 13, 14, 15];
        for (slot, &len) in lengths.iter().enumerate() {
            let prompt: Vec<u32> = (0..len).map(|j| ((slot * 17 + j * 5 + 3) % cfg.vocab_size) as u32).collect();
            gpu.feed_slot(slot, &prompt, 0).unwrap();
            cpus[slot].feed(&prompt, 0).unwrap();
        }

        // Heterogeneous samplers exercising every LmHeadReq variant in one batched lm_head call:
        // slot 0: Argmax, slot 1: TopK + presence_penalty, slot 2: TopK no penalty, slot 3: Full (top_k = 0).
        let configs = [
            Sampling::greedy(),
            Sampling { temperature: 0.8, top_k: 8, top_p: 0.95, seed: 11, presence_penalty: 1.5 },
            Sampling { temperature: 0.7, top_k: 6, top_p: 0.9, seed: 22, presence_penalty: 0.0 },
            Sampling { temperature: 0.8, top_k: 0, top_p: 0.9, seed: 33, presence_penalty: 0.0 },
        ];
        let mut gpu_samplers: Vec<Sampler> = configs.iter().copied().map(Sampler::new).collect();
        let mut cpu_samplers: Vec<Sampler> = configs.iter().copied().map(Sampler::new).collect();

        let sample_four = |gpu: &mut Qwen4<'_, CudaQwen4Ops<'_>>, samplers: &mut [Sampler]| -> Vec<u32> {
            let (s0, rest) = samplers.split_at_mut(1);
            let (s1, rest) = rest.split_at_mut(1);
            let (s2, s3) = rest.split_at_mut(1);
            let mut targets: Vec<(usize, &mut Sampler)> =
                vec![(0, &mut s0[0]), (1, &mut s1[0]), (2, &mut s2[0]), (3, &mut s3[0])];
            gpu.sample_slots(&mut targets).unwrap()
        };

        let matmat_before = stats.borrow().matmat;
        let mut cur = sample_four(&mut gpu, &mut gpu_samplers);
        let lm_head_matmat = stats.borrow().matmat - matmat_before;
        assert_eq!(
            lm_head_matmat, 1,
            "batched sample_slots across 4 slots must run 1 unembed matmat, ran {lm_head_matmat}"
        );
        for slot in 0..4 {
            let want = cpus[slot].sample_next_slot(0, &mut cpu_samplers[slot]).unwrap();
            assert_eq!(cur[slot], want, "initial heterogeneous sample_slots mismatch on slot {slot}");
        }

        // Run 10 decode steps: includes warmup, graph capture, steady-state replay, staggered
        // dense -> sparse transitions, and an active slot-set change ([0, 2] then back to [0..4]).
        for step in 0..10 {
            if step == 5 {
                let sub = [(0, cur[0]), (2, cur[2])];
                gpu.decode_slots_advance(&sub).unwrap();
                let (s0, rest) = gpu_samplers.split_at_mut(1);
                let mut targets: Vec<(usize, &mut Sampler)> = vec![(0, &mut s0[0]), (2, &mut rest[1])];
                let picked = gpu.sample_slots(&mut targets).unwrap();
                for (&(slot, tok), got) in sub.iter().zip(picked) {
                    let p = cpus[slot].next_position();
                    cpus[slot].feed(&[tok], p).unwrap();
                    let want = cpus[slot].sample_next_slot(0, &mut cpu_samplers[slot]).unwrap();
                    assert_eq!(got, want, "subset [0, 2] step {step} slot {slot} diverged");
                    cur[slot] = want;
                }
                continue;
            }
            let batch: Vec<(usize, u32)> = (0..4).map(|s| (s, cur[s])).collect();
            gpu.decode_slots_advance(&batch).unwrap();
            let mb = stats.borrow().matmat;
            let got = sample_four(&mut gpu, &mut gpu_samplers);
            assert_eq!(stats.borrow().matmat - mb, 1, "step {step} sample_slots must run 1 unembed matmat");
            for slot in 0..4 {
                let p = cpus[slot].next_position();
                cpus[slot].feed(&[cur[slot]], p).unwrap();
                let want = cpus[slot].sample_next_slot(0, &mut cpu_samplers[slot]).unwrap();
                assert_eq!(got[slot], want, "heterogeneous graph step {step} slot {slot} diverged");
                cur[slot] = want;
            }
        }

        // Also exercise uniform TopK (no presence penalty) fast path in lm_head_batch.
        let mut uniform_gpu: Vec<Sampler> = (0..4)
            .map(|i| {
                Sampler::new(Sampling {
                    temperature: 0.7,
                    top_k: 8,
                    top_p: 0.9,
                    seed: 100 + i as u64,
                    presence_penalty: 0.0,
                })
            })
            .collect();
        let mut uniform_cpu: Vec<Sampler> = (0..4)
            .map(|i| {
                Sampler::new(Sampling {
                    temperature: 0.7,
                    top_k: 8,
                    top_p: 0.9,
                    seed: 100 + i as u64,
                    presence_penalty: 0.0,
                })
            })
            .collect();
        let batch: Vec<(usize, u32)> = (0..4).map(|s| (s, cur[s])).collect();
        gpu.decode_slots_advance(&batch).unwrap();
        let mb = stats.borrow().matmat;
        let got_u = sample_four(&mut gpu, &mut uniform_gpu);
        assert_eq!(stats.borrow().matmat - mb, 1, "uniform TopK sample_slots must run 1 unembed matmat");
        for slot in 0..4 {
            let p = cpus[slot].next_position();
            cpus[slot].feed(&[cur[slot]], p).unwrap();
            let want = cpus[slot].sample_next_slot(0, &mut uniform_cpu[slot]).unwrap();
            assert_eq!(got_u[slot], want, "uniform TopK slot {slot} diverged");
        }
    }
    assert_eq!(dev.live_buffers(), 0, "leaked device buffers after multi-slot graph and lm_head_batch test");
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B_NVFP4 and a GB10"]
fn real_qwen4_nvfp4_batched_decode_matches_solo_and_benchmarks_on_gb10() {
    let Ok(dir) = std::env::var("DLUTH_QWEN4_35B_A3B_NVFP4") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B_NVFP4 not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, Qwen4WeightFormat::ModelOptNvfp4);
    let weights = Weights::open_dir(&dir).unwrap();
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut gpu = Qwen4::with_slots(cfg.clone(), &weights, 1024, 8, ops).unwrap();

    // 1. Parity: 4 distinct prompts decoded concurrently via decode_slots must match solo GPU decode.
    let prompts: [Vec<u32>; 4] = [
        (0..24).map(|i| (1000 + i * 37) as u32).collect(),
        (0..31).map(|i| (2000 + i * 53) as u32).collect(),
        (0..19).map(|i| (3000 + i * 71) as u32).collect(),
        (0..40).map(|i| (4000 + i * 89) as u32).collect(),
    ];
    let steps = 8usize;
    let mut solo_toks: Vec<Vec<u32>> = Vec::with_capacity(4);
    for p in &prompts {
        gpu.feed_slot(0, p, 0).unwrap();
        let mut out = Vec::with_capacity(steps);
        let mut tok = argmax(&gpu.next_scores_slot(0).unwrap());
        out.push(tok);
        for s in 1..steps {
            let logits = gpu.forward_token_slot(0, tok, p.len() + s - 1).unwrap();
            tok = argmax(&logits);
            out.push(tok);
        }
        solo_toks.push(out);
    }

    let mut next = [0u32; 4];
    let mut got_toks: Vec<Vec<u32>> = (0..4).map(|_| Vec::with_capacity(steps)).collect();
    for (slot, p) in prompts.iter().enumerate() {
        gpu.feed_slot(slot, p, 0).unwrap();
        next[slot] = argmax(&gpu.next_scores_slot(slot).unwrap());
        got_toks[slot].push(next[slot]);
    }
    for _ in 1..steps {
        let batch = [(0, next[0]), (1, next[1]), (2, next[2]), (3, next[3])];
        let scores = gpu.decode_slots(&batch).unwrap();
        for slot in 0..4 {
            next[slot] = argmax(&scores[slot]);
            got_toks[slot].push(next[slot]);
        }
    }
    for slot in 0..4 {
        assert_eq!(got_toks[slot], solo_toks[slot], "real Qwen4 NVFP4 slot {slot} diverged from solo");
    }

    // 2. Benchmark aggregate decode throughput at B = 1, 2, 4, 8 with distinct prompts per slot (20 sweeps each after warmup).
    for width in [1usize, 2, 4, 8] {
        for slot in 0..width {
            let bench_prompt: Vec<u32> = (0..64).map(|i| (500 + slot * 97 + i * 17) as u32).collect();
            gpu.feed_slot(slot, &bench_prompt, 0).unwrap();
        }
        let mut cur: Vec<(usize, u32)> = (0..width).map(|s| (s, (700 + s as u32))).collect();
        // Warmup 3 sweeps (populates CUDA graph for B=1 and multi-slot CUDA graph for B>1).
        let mut samplers: Vec<dluth_model::inkling::sample::Sampler> = (0..width)
            .map(|_| dluth_model::inkling::sample::Sampler::new(dluth_model::inkling::sample::Sampling::greedy()))
            .collect();
        for _ in 0..3 {
            if width == 1 {
                let p = gpu.slot_next_position(0).unwrap();
                gpu.feed_slot(0, &[cur[0].1], p).unwrap();
                let _ = gpu.sample_next_slot(0, &mut samplers[0]).unwrap();
            } else {
                gpu.decode_slots_advance(&cur).unwrap();
                let mut targets: Vec<(usize, &mut dluth_model::inkling::sample::Sampler)> =
                    samplers.iter_mut().enumerate().collect();
                let _ = gpu.sample_slots(&mut targets).unwrap();
            }
        }
        let iters = 20usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            if width == 1 {
                let p = gpu.slot_next_position(0).unwrap();
                gpu.feed_slot(0, &[cur[0].1], p).unwrap();
                cur[0].1 = gpu.sample_next_slot(0, &mut samplers[0]).unwrap();
            } else {
                gpu.decode_slots_advance(&cur).unwrap();
                let mut targets: Vec<(usize, &mut dluth_model::inkling::sample::Sampler)> =
                    samplers.iter_mut().enumerate().collect();
                let picked = gpu.sample_slots(&mut targets).unwrap();
                for (entry, tok) in cur.iter_mut().zip(picked) {
                    entry.1 = tok;
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let ms_per_sweep = secs * 1000.0 / iters as f64;
        let agg_tok_s = (width * iters) as f64 / secs;
        let per_user_tok_s = iters as f64 / secs;
        eprintln!(
            "=== REAL QWEN4-35B-A3B NVFP4 BATCHED DECODE B={width} ===\n  {ms_per_sweep:.2} ms/sweep | {agg_tok_s:.1} agg tok/s | {per_user_tok_s:.1} tok/s/user"
        );
    }
}

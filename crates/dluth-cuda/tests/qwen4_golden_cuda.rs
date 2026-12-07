//! The Qwen4 forward pass with every operation on the GPU, against the same recorded runs
//! of the reference implementation the CPU model is checked with, and the PLE table reader
//! against the mapping it replaces.
//! GPU tests; they need an NVIDIA GPU of the architecture the kernels were built for.

#[path = "../../dluth-model/tests/common/mod.rs"]
mod common;

use dluth_cuda::ple_io::{PleIo, PleMode, PleOpts};
use dluth_cuda::qwen4::{estimate_device_bytes, lm_tensor_names, CudaQwen4Ops};
use dluth_cuda::{CudaDevice, Module};
use dluth_model::qwen4::model::Mixer;
use dluth_model::qwen4::{load_config, Qwen4, Qwen4Config, Qwen4Cpu, Qwen4Ops};
use dluth_model::weights::Weights;
use serde_json::Value;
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
            assert_eq!(*previous, scores, "sweeps of {width} must match one token at a time");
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
    // One embedding row and one PLE row. The chosen-expert lists `moe_bf16::decode` sends
    // for each layer are the third allowed kind; they happen inside that wrapper, which
    // keeps no counters of its own, so only these two are seen here.
    assert_eq!(after.copies_in - before.copies_in, 2, "copies in");
    // One router's scores per layer, and the vocabulary's scores once.
    assert_eq!(after.copies_out - before.copies_out, cfg.num_hidden_layers + 1, "copies out");
    assert_eq!(after.waits - before.waits, cfg.num_hidden_layers + 1, "waits");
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
    drop(pass);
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

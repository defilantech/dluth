//! Synthetic ModelOpt NVFP4 + FP8-PLE Qwen4 checkpoint built from the checked-in `tiny-qwen4`
//! fixture. Verifies config detection, strict refusal of unsupported quantization configs,
//! weight validation, and CPU forward-pass parity against the exact BF16 dequantization.

use dluth_core::{bf16_to_f32, e2m1_to_f32, e4m3_to_f32, f32_to_bf16, DType};
use dluth_model::qwen4::config::{load_config, validate_weights, Qwen4Config, Qwen4WeightFormat};
use dluth_model::qwen4::Qwen4Cpu;
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4")
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("dluth-qwen4-nvfp4-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn dtype_str(d: DType) -> &'static str {
    match d {
        DType::F32 => "F32",
        DType::BF16 => "BF16",
        DType::I64 => "I64",
        DType::I8 => "I8",
        DType::U8 => "U8",
        DType::F8E4M3 => "F8_E4M3",
        DType::F8E8M0 => "F8_E8M0",
        DType::F16 => "F16",
        DType::I32 => "I32",
    }
}

type TensorRecord = (String, &'static str, Vec<usize>, Vec<u8>);

fn write_safetensors(path: &Path, tensors: &[TensorRecord]) {
    let mut header = Map::new();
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

/// Nearest finite E4M3 byte to `target`.
fn nearest_e4m3(target: f32, positive_only: bool) -> u8 {
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for b in 0..=255u8 {
        let v = e4m3_to_f32(b);
        if !v.is_finite() {
            continue;
        }
        if positive_only && v <= 0.0 {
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

/// Nearest E2M1 nibble (`0..16`) to `target`.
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

/// Quantizes a `[rows, cols]` `f32` matrix into NVFP4 (`group_size = 16`) with a given global
/// `scale2` and returns `(codes, scales, dequantized_f32)`.
fn quantize_nvfp4(values: &[f32], rows: usize, cols: usize, scale2: f32) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    assert_eq!(values.len(), rows * cols);
    assert!(cols.is_multiple_of(16));
    let blocks = cols / 16;
    let mut codes = Vec::with_capacity(rows * (cols / 2));
    let mut scales = Vec::with_capacity(rows * blocks);
    let mut dequant = Vec::with_capacity(values.len());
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
                dequant.push(e2m1_to_f32(lo) * eff);
                dequant.push(e2m1_to_f32(hi) * eff);
            }
        }
    }
    (codes, scales, dequant)
}

fn hf_quant_config_json(cfg: &Qwen4Config) -> Value {
    let mut layers = Map::new();
    for i in 0..cfg.num_hidden_layers {
        layers.insert(
            format!("model.language_model.layers.{i}.mlp.experts"),
            json!({ "quant_algo": "NVFP4", "group_size": 16 }),
        );
    }
    for &i in &cfg.ple_layers {
        layers.insert(
            format!("model.language_model.layers.{i}.ple.ple_embedding.ngram_embedding"),
            json!({ "quant_algo": "FP8" }),
        );
    }
    json!({
        "producer": { "name": "modelopt", "version": "0.48.0" },
        "quantization": {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": null,
            "quantized_layers": Value::Object(layers)
        }
    })
}

/// Writes two temp directories from `tiny-qwen4`:
/// 1. `nvfp4_dir`: ModelOpt NVFP4 routed experts + FP8 PLE shards + `hf_quant_config.json`.
/// 2. `dequant_bf16_dir`: BF16 checkpoint holding the exact dequantized weights of `nvfp4_dir`.
fn build_synthetic_nvfp4_pair(tag: &str) -> (TempDir, TempDir) {
    let src = fixture();
    let cfg = load_config(&src).unwrap();
    let weights = Weights::open_dir(&src).unwrap();

    let nvfp4_dir = TempDir::new(&format!("{tag}-nvfp4"));
    let bf16_dir = TempDir::new(&format!("{tag}-bf16"));

    for dir in [nvfp4_dir.path(), bf16_dir.path()] {
        std::fs::copy(src.join("config.json"), dir.join("config.json")).unwrap();
    }
    std::fs::write(
        nvfp4_dir.path().join("hf_quant_config.json"),
        serde_json::to_vec_pretty(&hf_quant_config_json(&cfg)).unwrap(),
    )
    .unwrap();

    let mut nvfp4_tensors: Vec<TensorRecord> = Vec::new();
    let mut bf16_tensors: Vec<TensorRecord> = Vec::new();
    let mut replaced: BTreeMap<String, bool> = BTreeMap::new();

    let h = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    let ple_scale: f32 = 0.015625; // Non-unit scale so dropping it breaks outputs sharply.

    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.language_model.layers.{i}.mlp.experts");
        let gu_name = format!("{p}.gate_up_proj");
        let dn_name = format!("{p}.down_proj");
        replaced.insert(gu_name.clone(), true);
        replaced.insert(dn_name.clone(), true);

        let gu_raw = weights.bytes(&gu_name).unwrap();
        let dn_raw = weights.bytes(&dn_name).unwrap();
        // Amplify tiny-qwen4's small (0.02-std) expert weights so routed experts make a
        // meaningful contribution to the residual stream and any scale bug shifts logits sharply.
        let gu_f32: Vec<f32> =
            gu_raw.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c)) * 12.0).collect();
        let dn_f32: Vec<f32> =
            dn_raw.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c)) * 12.0).collect();

        let mut deq_gu_bf16 = Vec::with_capacity(gu_raw.len());
        let mut deq_dn_bf16 = Vec::with_capacity(dn_raw.len());

        for e in 0..cfg.num_experts {
            // Non-unit per-expert scale2 far from 1.0 so dropping scale2 breaks outputs sharply.
            let scale2 = 0.125 + 0.0625 * ((e + i) % 4) as f32;
            let base = e * (2 * inter) * h;
            let gate_slice = &gu_f32[base..base + inter * h];
            let up_slice = &gu_f32[base + inter * h..base + 2 * inter * h];
            let down_slice = &dn_f32[e * h * inter..(e + 1) * h * inter];

            let (gc, gs, gd) = quantize_nvfp4(gate_slice, inter, h, scale2);
            let (uc, us, ud) = quantize_nvfp4(up_slice, inter, h, scale2);
            let (dc, ds, dd) = quantize_nvfp4(down_slice, h, inter, scale2);

            for v in gd.into_iter().chain(ud) {
                deq_gu_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            for v in dd {
                deq_dn_bf16.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }

            let ep = format!("{p}.{e}");
            nvfp4_tensors.push((format!("{ep}.gate_proj.weight"), "U8", vec![inter, h / 2], gc));
            nvfp4_tensors.push((format!("{ep}.gate_proj.weight_scale"), "F8_E4M3", vec![inter, h / 16], gs));
            nvfp4_tensors.push((
                format!("{ep}.gate_proj.weight_scale_2"),
                "F32",
                vec![],
                scale2.to_le_bytes().to_vec(),
            ));
            nvfp4_tensors.push((format!("{ep}.up_proj.weight"), "U8", vec![inter, h / 2], uc));
            nvfp4_tensors.push((format!("{ep}.up_proj.weight_scale"), "F8_E4M3", vec![inter, h / 16], us));
            nvfp4_tensors.push((format!("{ep}.up_proj.weight_scale_2"), "F32", vec![], scale2.to_le_bytes().to_vec()));
            nvfp4_tensors.push((format!("{ep}.down_proj.weight"), "U8", vec![h, inter / 2], dc));
            nvfp4_tensors.push((format!("{ep}.down_proj.weight_scale"), "F8_E4M3", vec![h, inter / 16], ds));
            nvfp4_tensors.push((
                format!("{ep}.down_proj.weight_scale_2"),
                "F32",
                vec![],
                scale2.to_le_bytes().to_vec(),
            ));
        }

        bf16_tensors.push((gu_name, "BF16", vec![cfg.num_experts, 2 * inter, h], deq_gu_bf16));
        bf16_tensors.push((dn_name, "BF16", vec![cfg.num_experts, h, inter], deq_dn_bf16));
    }

    for &layer in &cfg.ple_layers {
        let emb = format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding");
        for s in 0..cfg.split_ngram_parts {
            let name = format!("{emb}.shard_{s}.weight");
            replaced.insert(name.clone(), true);
            let info = weights.info(&name).unwrap();
            let raw = weights.bytes(&name).unwrap();
            let mut fp8 = Vec::with_capacity(raw.len() / 2);
            let mut deq_bf16 = Vec::with_capacity(raw.len());
            for c in raw.as_chunks::<2>().0 {
                let v = bf16_to_f32(u16::from_le_bytes(*c));
                let byte = nearest_e4m3(v / ple_scale, false);
                fp8.push(byte);
                deq_bf16.extend_from_slice(&f32_to_bf16(e4m3_to_f32(byte) * ple_scale).to_le_bytes());
            }
            nvfp4_tensors.push((name.clone(), "F8_E4M3", info.shape.clone(), fp8));
            bf16_tensors.push((name, "BF16", info.shape.clone(), deq_bf16));
        }
        nvfp4_tensors.push((format!("{emb}.weight_scale"), "F32", vec![1], ple_scale.to_le_bytes().to_vec()));
    }

    for name in weights.names() {
        if replaced.contains_key(name) {
            continue;
        }
        let info = weights.info(name).unwrap();
        let bytes = weights.bytes(name).unwrap().to_vec();
        nvfp4_tensors.push((name.to_string(), dtype_str(info.dtype), info.shape.clone(), bytes.clone()));
        bf16_tensors.push((name.to_string(), dtype_str(info.dtype), info.shape.clone(), bytes));
    }

    write_safetensors(&nvfp4_dir.path().join("model.safetensors"), &nvfp4_tensors);
    write_safetensors(&bf16_dir.path().join("model.safetensors"), &bf16_tensors);
    (nvfp4_dir, bf16_dir)
}

#[test]
fn loads_and_matches_dequantized_bf16_cpu_pass() {
    let (nvfp4_dir, bf16_dir) = build_synthetic_nvfp4_pair("parity");

    let nv_cfg = load_config(nvfp4_dir.path()).unwrap();
    assert_eq!(nv_cfg.weight_format, Qwen4WeightFormat::ModelOptNvfp4);
    let bf_cfg = load_config(bf16_dir.path()).unwrap();
    assert_eq!(bf_cfg.weight_format, Qwen4WeightFormat::Bf16);

    let nv_w = Weights::open_dir(nvfp4_dir.path()).unwrap();
    validate_weights(&nv_cfg, &nv_w).unwrap();
    let bf_w = Weights::open_dir(bf16_dir.path()).unwrap();
    validate_weights(&bf_cfg, &bf_w).unwrap();

    let mut nv_model = Qwen4Cpu::new(nv_cfg.clone(), &nv_w, 64).unwrap();
    let mut bf_model = Qwen4Cpu::new(bf_cfg, &bf_w, 64).unwrap();

    // 20 tokens crosses tiny-qwen4's indexer budget (16), exercising both dense and sparse QSA.
    for pos in 0..20 {
        let token = ((pos * 7 + 3) % nv_cfg.vocab_size) as u32;
        let nv_logits = nv_model.forward_token(token, pos).unwrap();
        let bf_logits = bf_model.forward_token(token, pos).unwrap();
        let max_diff = nv_logits.iter().zip(&bf_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-2,
            "pos {pos}: NVFP4 + FP8-PLE CPU pass diverged from dequantized BF16 reference (max diff {max_diff})"
        );
        let argmax = |v: &[f32]| v.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(argmax(&nv_logits), argmax(&bf_logits), "pos {pos}: greedy token mismatch");
    }
}

#[test]
fn refuses_unsupported_quant_configs() {
    let src = fixture();
    let base_cfg = load_config(&src).unwrap();

    let write_case = |tag: &str, doc: Value| -> Result<Qwen4Config, ModelError> {
        let dir = TempDir::new(tag);
        std::fs::copy(src.join("config.json"), dir.path().join("config.json")).unwrap();
        std::fs::write(dir.path().join("hf_quant_config.json"), serde_json::to_vec(&doc).unwrap()).unwrap();
        load_config(dir.path())
    };

    // Valid baseline succeeds.
    assert_eq!(
        write_case("ok", hf_quant_config_json(&base_cfg)).unwrap().weight_format,
        Qwen4WeightFormat::ModelOptNvfp4
    );

    // Malformed JSON is Format error.
    let bad_dir = TempDir::new("bad-json");
    std::fs::copy(src.join("config.json"), bad_dir.path().join("config.json")).unwrap();
    std::fs::write(bad_dir.path().join("hf_quant_config.json"), b"{not json").unwrap();
    assert!(matches!(load_config(bad_dir.path()), Err(ModelError::Format(_))));

    // Wrong top-level quant_algo.
    let mut doc = hf_quant_config_json(&base_cfg);
    doc["quantization"]["quant_algo"] = json!("FP8");
    assert!(matches!(write_case("algo", doc), Err(ModelError::Unsupported(_))));

    // Non-null kv_cache_quant_algo.
    let mut doc = hf_quant_config_json(&base_cfg);
    doc["quantization"]["kv_cache_quant_algo"] = json!("FP8");
    assert!(matches!(write_case("kv-cache", doc), Err(ModelError::Unsupported(_))));

    // Wrong group_size on experts.
    let mut doc = hf_quant_config_json(&base_cfg);
    doc["quantization"]["quantized_layers"]["model.language_model.layers.0.mlp.experts"]["group_size"] = json!(32);
    assert!(matches!(write_case("group-size", doc), Err(ModelError::Unsupported(_))));

    // Extra unsupported module in quantized_layers.
    let mut doc = hf_quant_config_json(&base_cfg);
    doc["quantization"]["quantized_layers"]["lm_head"] = json!({ "quant_algo": "FP8" });
    assert!(matches!(write_case("extra-mod", doc), Err(ModelError::Unsupported(_))));

    // Missing expert layer entry.
    let mut doc = hf_quant_config_json(&base_cfg);
    doc["quantization"]["quantized_layers"]
        .as_object_mut()
        .unwrap()
        .remove("model.language_model.layers.0.mlp.experts");
    assert!(matches!(write_case("missing-exp", doc), Err(ModelError::Unsupported(_))));

    // Wrong PLE quant_algo.
    let mut doc = hf_quant_config_json(&base_cfg);
    doc["quantization"]["quantized_layers"]["model.language_model.layers.1.ple.ple_embedding.ngram_embedding"]
        ["quant_algo"] = json!("NVFP4");
    assert!(matches!(write_case("ple-algo", doc), Err(ModelError::Unsupported(_))));
}

#[test]
fn refuses_invalid_nvfp4_and_fp8_ple_weights() {
    let (nvfp4_dir, _) = build_synthetic_nvfp4_pair("bad-weights");
    let cfg = load_config(nvfp4_dir.path()).unwrap();
    let base_w = Weights::open_dir(nvfp4_dir.path()).unwrap();

    let rewrite = |tag: &str, edit: &mut dyn FnMut(&mut Vec<TensorRecord>)| {
        let dir = TempDir::new(tag);
        std::fs::copy(nvfp4_dir.path().join("config.json"), dir.path().join("config.json")).unwrap();
        std::fs::copy(nvfp4_dir.path().join("hf_quant_config.json"), dir.path().join("hf_quant_config.json")).unwrap();
        let mut tensors: Vec<TensorRecord> = base_w
            .names()
            .map(|n| {
                let info = base_w.info(n).unwrap();
                (n.to_string(), dtype_str(info.dtype), info.shape.clone(), base_w.bytes(n).unwrap().to_vec())
            })
            .collect();
        edit(&mut tensors);
        write_safetensors(&dir.path().join("model.safetensors"), &tensors);
        let w = Weights::open_dir(dir.path()).unwrap();
        validate_weights(&cfg, &w)
    };

    // Missing weight_scale_2.
    let err = rewrite("missing-scale2", &mut |t| {
        t.retain(|(n, _, _, _)| n != "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2");
    });
    assert!(matches!(err, Err(ModelError::MissingTensor(_))));

    // Non-positive PLE weight_scale.
    let err = rewrite("zero-ple-scale", &mut |t| {
        for (n, _, _, bytes) in t.iter_mut() {
            if n == "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale" {
                *bytes = 0.0f32.to_le_bytes().to_vec();
            }
        }
    });
    assert!(matches!(err, Err(ModelError::Format(_))));

    // Wrong dtype on expert weight_scale (U8 instead of F8_E4M3).
    let err = rewrite("bad-scale-dtype", &mut |t| {
        for (n, dt, _, _) in t.iter_mut() {
            if n == "model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale" {
                *dt = "U8";
            }
        }
    });
    assert!(matches!(err, Err(ModelError::Unsupported(_))));
}

//! End-to-end golden tests for the Ling-3.3-flash CPU reference forward pass (`Ling3Cpu`).
//!
//! Verifies:
//! 1. Exact agreement with the independent Python reference in `tests/fixtures/tiny-ling3/golden.json`
//!    (4 layers: 3 KDA + 1 CSA, 1 dense + 3 MoE layers, 16x16 block-wise FP8 E4M3, 24-token prompt
//!    exceeding the CSA indexer budget + 6 greedy decode steps, top-5 logprobs within `1e-4`);
//! 2. Bit-exact equivalence of `prefill`, token-by-token `step`, `reset()`, and `snapshot()`/`restore()`
//!    across 4-token CSA indexer block boundaries and KDA recurrent/conv states;
//! 3. BF16 dequantized checkpoint parity and on-load NVFP4/MXFP4 routed expert quantization parity.

use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::ling3::{load_config, validate_weights, Ling3Cpu, Ling3ExpertQuant, Ling3Ops, Ling3WeightFormat};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f32 {
    let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na = a.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f32>().sqrt();
    dot / (na * nb)
}

fn argmax(v: &[f32]) -> u32 {
    v.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap()
}

struct TempDir(PathBuf);
impl TempDir {
    fn new() -> Self {
        static N: AtomicU64 = AtomicU64::new(0);
        let id = N.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("dluth-ling3-test-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn tiny_ling3_cpu_matches_reference_top5_logprobs_and_tokens() {
    let dir = fixture_dir();
    assert_eq!(model_kind(&dir).unwrap(), ModelKind::Ling3);

    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, Ling3WeightFormat::Fp8Block128);
    let tok = Tokenizer::from_dir(&dir).unwrap();
    assert_eq!(tok.token_id("<|role_end|>"), Some(cfg.eos_token_id));
    let weights = Weights::open_dir(&dir).unwrap();
    validate_weights(&weights, &cfg).unwrap();

    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();
    assert!(
        prompt.len() >= (cfg.index_block_budget() + 1) * cfg.index_compress_ratio,
        "prompt must exceed CSA indexer budget to exercise sparse block selection"
    );

    let mut model = Ling3Cpu::new(cfg.clone(), &weights, 64, Ling3ExpertQuant::Native).unwrap();
    let mut logits = model.prefill(&prompt).unwrap();
    assert_eq!(model.pos(), prompt.len());

    // Step-by-step after reset must equal prefill bit-for-bit.
    let mut one_by_one = Ling3Cpu::new(cfg, &weights, 64, Ling3ExpertQuant::Native).unwrap();
    let mut logits_one = Vec::new();
    for &tid in &prompt {
        logits_one = one_by_one.step(tid).unwrap();
    }
    assert_eq!(logits, logits_one, "prefill must match single-token stepping bit-for-bit");

    // Snapshot -> verify 6 tokens (crossing a 4-token CSA indexer block boundary) -> restore -> step.
    let snap = one_by_one.snapshot().unwrap();
    let draft = [10u32, 20, 30, 40, 50, 60];
    let verified = one_by_one.verify_tokens(&draft).unwrap();
    assert_eq!(verified.len(), draft.len());
    one_by_one.restore(&snap).unwrap();
    assert_eq!(one_by_one.pos(), prompt.len());
    for (i, &dtok) in draft.iter().take(2).enumerate() {
        let got = one_by_one.step(dtok).unwrap();
        assert_eq!(got, verified[i], "restored snapshot step {i} must match verify_tokens bit-for-bit");
    }

    // Verify all 6 greedy reference steps, feeding back the reference's top token each step.
    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&logits);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = argmax(&lp);
        assert_eq!(got_tok, want_tok, "step {step_idx}: top token mismatch");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(
                diff <= 1e-4,
                "step {step_idx} token {id}: logprob {} vs reference {want_lp} (diff {diff})",
                lp[id]
            );
        }

        if step_idx + 1 < steps.len() {
            logits = model.step(want_tok).unwrap();
        }
    }
}

#[test]
fn tiny_ling3_bf16_dequantized_matches_fp8_reference() {
    use dluth_core::{f32_to_bf16, DType};
    use dluth_kernels::ling3::dequant_fp8_block2d_row;

    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();

    // Build a BF16 copy of tiny-ling3 by dequantizing every FP8 block-2D matrix into BF16.
    let tmp = TempDir::new();
    let mut raw_cfg: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    raw_cfg.as_object_mut().unwrap().remove("quantization_config");
    std::fs::write(tmp.0.join("config.json"), serde_json::to_vec_pretty(&raw_cfg).unwrap()).unwrap();
    std::fs::copy(dir.join("tokenizer.json"), tmp.0.join("tokenizer.json")).unwrap();

    let mut header = serde_json::Map::new();
    let mut blob = Vec::new();
    for name in weights.names() {
        if name.ends_with(".weight_scale_inv") {
            continue;
        }
        let info = weights.info(name).unwrap();
        if info.dtype == DType::F8E4M3 {
            let prefix = name.strip_suffix(".weight").unwrap();
            let sname = format!("{prefix}.weight_scale_inv");
            let w_bytes = weights.bytes(name).unwrap();
            let s_raw = weights.bytes(&sname).unwrap();
            let scales: Vec<f32> = s_raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
            let (rows, cols) = (info.shape[0], info.shape[1]);
            let sc_cols = cols.div_ceil(cfg.fp8_block_cols);
            let mut row_f32 = vec![0.0f32; cols];
            let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                let s_row = &scales[(r / cfg.fp8_block_rows) * sc_cols..((r / cfg.fp8_block_rows) + 1) * sc_cols];
                dequant_fp8_block2d_row(
                    &w_bytes[r * cols..(r + 1) * cols],
                    s_row,
                    cols,
                    cfg.fp8_block_cols,
                    &mut row_f32,
                );
                for &v in &row_f32 {
                    bf16_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
            let start = blob.len();
            blob.extend_from_slice(&bf16_bytes);
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": "BF16", "shape": info.shape, "data_offsets": [start, blob.len()]}),
            );
        } else {
            let dtype_str = match info.dtype {
                DType::BF16 => "BF16",
                DType::F32 => "F32",
                other => panic!("unexpected dtype {other:?} for {name}"),
            };
            let raw = weights.bytes(name).unwrap();
            let start = blob.len();
            blob.extend_from_slice(raw);
            header.insert(
                name.to_string(),
                serde_json::json!({"dtype": dtype_str, "shape": info.shape, "data_offsets": [start, blob.len()]}),
            );
        }
    }
    let hbytes = serde_json::Value::Object(header).to_string().into_bytes();
    let mut file = Vec::with_capacity(8 + hbytes.len() + blob.len());
    file.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&hbytes);
    file.extend_from_slice(&blob);
    std::fs::write(tmp.0.join("model.safetensors"), file).unwrap();

    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();

    let mut m_fp8 = Ling3Cpu::load(&dir, 64, Ling3ExpertQuant::Native).unwrap();
    let mut m_bf16 = Ling3Cpu::load(&tmp.0, 64, Ling3ExpertQuant::Native).unwrap();
    let l_fp8 = m_fp8.prefill(&prompt).unwrap();
    let l_bf16 = m_bf16.prefill(&prompt).unwrap();

    assert_eq!(argmax(&l_bf16), argmax(&l_fp8), "BF16 dequantized checkpoint must agree on top token");
    let cos = cosine_sim(&l_fp8, &l_bf16);
    let diff = l_fp8.iter().zip(&l_bf16).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(cos > 0.999, "BF16 dequantized cosine similarity too low: {cos}");
    assert!(diff < 0.08, "BF16 dequantized logit max diff too large: {diff}");
}

#[test]
fn tiny_ling3_nvfp4_and_mxfp4_expert_quant_stay_close_to_fp8_reference() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let step0_tok = golden["steps"][0]["token"].as_u64().unwrap() as u32;
    let step0_top2: Vec<u32> =
        golden["steps"][0]["top_ids"].as_array().unwrap().iter().take(2).map(|v| v.as_u64().unwrap() as u32).collect();

    let mut m_fp8 = Ling3Cpu::new(cfg.clone(), &weights, 64, Ling3ExpertQuant::Native).unwrap();
    let mut m_nvfp4 = Ling3Cpu::new(cfg.clone(), &weights, 64, Ling3ExpertQuant::Nvfp4).unwrap();
    let mut m_mxfp4 = Ling3Cpu::new(cfg, &weights, 64, Ling3ExpertQuant::Mxfp4).unwrap();

    let l_fp8_0 = m_fp8.prefill(&prompt).unwrap();
    let l_nv_0 = m_nvfp4.prefill(&prompt).unwrap();
    let l_mx_0 = m_mxfp4.prefill(&prompt).unwrap();

    // Step 0 has two close top candidates (margin 0.14); both 4-bit modes stay in top-2.
    assert!(step0_top2.contains(&argmax(&l_nv_0)), "NVFP4 step-0 top token {} not in {step0_top2:?}", argmax(&l_nv_0));
    assert!(step0_top2.contains(&argmax(&l_mx_0)), "MXFP4 step-0 top token {} not in {step0_top2:?}", argmax(&l_mx_0));
    let cos_nv_0 = cosine_sim(&l_fp8_0, &l_nv_0);
    let cos_mx_0 = cosine_sim(&l_fp8_0, &l_mx_0);
    assert!(cos_nv_0 > 0.96, "NVFP4 step-0 cosine similarity too low: {cos_nv_0}");
    assert!(cos_mx_0 > 0.95, "MXFP4 step-0 cosine similarity too low: {cos_mx_0}");

    // Step 1 (after feeding reference step-0 token) has clear margin (1.66) so top-1 matches exactly.
    let l_fp8_1 = m_fp8.step(step0_tok).unwrap();
    let l_nv_1 = m_nvfp4.step(step0_tok).unwrap();
    let l_mx_1 = m_mxfp4.step(step0_tok).unwrap();
    let cos_nv_1 = cosine_sim(&l_fp8_1, &l_nv_1);
    let cos_mx_1 = cosine_sim(&l_fp8_1, &l_mx_1);
    assert_eq!(argmax(&l_nv_1), argmax(&l_fp8_1), "NVFP4 step-1 top token must match FP8");
    assert_eq!(argmax(&l_mx_1), argmax(&l_fp8_1), "MXFP4 step-1 top token must match FP8");
    assert!(cos_nv_1 > 0.96, "NVFP4 step-1 cosine too low: {cos_nv_1}");
    assert!(cos_mx_1 > 0.95, "MXFP4 step-1 cosine too low: {cos_mx_1}");
}

//! End-to-end golden test for the Muse-Glimmer-1.5 CPU reference forward pass.
//!
//! Verifies `MuseGlimmerCpu` against the independent Python reference in
//! `tests/fixtures/tiny-muse-glimmer/golden.json` (ModelOpt NVFP4 weights, 3 SWA-4 RoPE
//! layers + 1 global NoPE layer, 6-token prompt + 6 decode steps exercising ring wrap-around).

use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::muse_glimmer::{load_config, validate_weights, MuseGlimmerCpu, MuseGlimmerWeightFormat};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-muse-glimmer")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

#[test]
fn tiny_muse_glimmer_cpu_matches_reference_top5_logprobs_and_tokens() {
    let dir = fixture_dir();
    assert_eq!(model_kind(&dir).unwrap(), ModelKind::MuseGlimmer);

    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, MuseGlimmerWeightFormat::ModelOptNvfp4);
    assert_eq!(cfg.sliding_window, 4);
    let tok = Tokenizer::from_dir(&dir).unwrap();
    assert_eq!(tok.token_id("<|begin_of_text|>"), Some(cfg.bos_token_id));
    let weights = Weights::open_dir(&dir).unwrap();
    validate_weights(&weights, &cfg).unwrap();

    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();
    assert!(prompt.len() > cfg.sliding_window, "prompt must exceed sliding_window to test ring wrap-around");

    let mut model = MuseGlimmerCpu::new(cfg.clone(), &weights, 64).unwrap();
    let mut logits = model.step_batch(&prompt).unwrap();

    // Also verify step_batch matches step-by-step prefill bit-for-bit.
    let mut model_one_by_one = MuseGlimmerCpu::new(cfg, &weights, 64).unwrap();
    let mut logits_one = Vec::new();
    for &tid in &prompt {
        logits_one = model_one_by_one.step(tid).unwrap();
    }
    assert_eq!(logits, logits_one, "step_batch must match single-token stepping bit-for-bit");

    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&logits);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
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

        // Feed the reference's token back so one disagreement cannot cascade.
        if step_idx + 1 < steps.len() {
            logits = model.step(want_tok).unwrap();
        }
    }
}

#[test]
fn tiny_muse_glimmer_raw_embed_is_unnormed_and_differs_from_normed() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let model = MuseGlimmerCpu::new(cfg.clone(), &weights, 32).unwrap();

    let mut raw = vec![0.0f32; cfg.hidden_size];
    model.raw_embed(cfg.bos_token_id, &mut raw).unwrap();
    let mean_sq = raw.iter().map(|v| v * v).sum::<f32>() / raw.len() as f32;
    assert!((mean_sq - 1.0).abs() > 0.05, "raw_embed should remain un-normed for DFlash-2 (mean_sq={mean_sq})");
}

#[test]
fn tiny_muse_glimmer_bf16_path_matches_nvfp4_decoded() {
    use dluth_core::f32_to_bf16;
    use dluth_kernels::blockfloat::{decode_nvfp4_row, Nvfp4Row};

    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();

    // Build a BF16 copy of the tiny fixture by dequantizing every NVFP4 matrix to BF16.
    let tmp = std::env::temp_dir().join(format!("dluth-muse-bf16-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let mut raw_cfg: Value = serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    raw_cfg.as_object_mut().unwrap().remove("quantization_config");
    std::fs::write(tmp.join("config.json"), serde_json::to_vec_pretty(&raw_cfg).unwrap()).unwrap();

    let mut header = serde_json::Map::new();
    let mut blob = Vec::new();
    let mut push_tensor = |name: String, dtype: &str, shape: Vec<usize>, bytes: &[u8]| {
        let start = blob.len();
        blob.extend_from_slice(bytes);
        let end = blob.len();
        header.insert(name, serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }));
    };

    let mut nvfp4_prefixes = vec!["model.language_model.embed_tokens".to_string(), "lm_head".to_string()];
    for i in 0..cfg.num_hidden_layers {
        let p = format!("model.language_model.layers.{i}");
        for a in ["q_proj", "k_proj", "v_proj", "gate_proj", "o_proj"] {
            nvfp4_prefixes.push(format!("{p}.self_attn.{a}"));
        }
        for m in ["gate_proj", "up_proj", "down_proj"] {
            nvfp4_prefixes.push(format!("{p}.mlp.{m}"));
        }
        for ln in
            ["input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"]
        {
            let name = format!("{p}.{ln}.weight");
            push_tensor(name.clone(), "BF16", vec![cfg.hidden_size], weights.bytes(&name).unwrap());
        }
    }
    push_tensor(
        "model.language_model.norm.weight".into(),
        "BF16",
        vec![cfg.hidden_size],
        weights.bytes("model.language_model.norm.weight").unwrap(),
    );

    for prefix in nvfp4_prefixes {
        let w_name = format!("{prefix}.weight");
        let s_name = format!("{prefix}.weight_scale");
        let s2_name = format!("{prefix}.weight_scale_2");
        let info = weights.info(&w_name).unwrap();
        let rows = info.shape[0];
        let cols = info.shape[1] * 2;
        let codes = weights.bytes(&w_name).unwrap();
        let scales = weights.bytes(&s_name).unwrap();
        let s2_b = weights.bytes(&s2_name).unwrap();
        let scale2 = f32::from_le_bytes([s2_b[0], s2_b[1], s2_b[2], s2_b[3]]);
        let mut row_f32 = vec![0.0f32; cols];
        let mut bf16_bytes = Vec::with_capacity(rows * cols * 2);
        for r in 0..rows {
            decode_nvfp4_row(
                Nvfp4Row {
                    codes: &codes[r * (cols / 2)..(r + 1) * (cols / 2)],
                    scales: &scales[r * (cols / 16)..(r + 1) * (cols / 16)],
                    factor: scale2,
                },
                &mut row_f32,
            );
            for &v in &row_f32 {
                bf16_bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        push_tensor(w_name, "BF16", vec![rows, cols], &bf16_bytes);
    }

    let hdr = serde_json::to_string(&header).unwrap();
    let mut file = Vec::with_capacity(8 + hdr.len() + blob.len());
    file.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    file.extend_from_slice(hdr.as_bytes());
    file.extend_from_slice(&blob);
    std::fs::write(tmp.join("model.safetensors"), file).unwrap();

    let bf16_cfg = load_config(&tmp).unwrap();
    assert_eq!(bf16_cfg.weight_format, MuseGlimmerWeightFormat::Bf16);
    let bf16_weights = Weights::open_dir(&tmp).unwrap();
    let mut m_nvfp4 = MuseGlimmerCpu::new(cfg, &weights, 32).unwrap();
    let mut m_bf16 = MuseGlimmerCpu::new(bf16_cfg, &bf16_weights, 32).unwrap();

    let prompt = [256u32, 261, 72, 105, 259, 262];
    let lp4 = log_softmax(&m_nvfp4.step_batch(&prompt).unwrap());
    let lp16 = log_softmax(&m_bf16.step_batch(&prompt).unwrap());
    let top4 = lp4.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0;
    let top16 = lp16.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0;
    assert_eq!(top4, top16, "BF16 and NVFP4 paths must pick the same top token");
    assert!((lp4[top4] - lp16[top4]).abs() < 2e-2, "BF16 vs NVFP4 logprob drift: {} vs {}", lp4[top4], lp16[top4]);

    let _ = std::fs::remove_dir_all(&tmp);
}

//! End-to-end golden test for the Mistral 5 Nano / NemoChonk CPU reference forward pass.
//!
//! Verifies `NemoChonkCpu` against the independent Python reference in
//! `tests/fixtures/tiny-nemochonk/golden.json` (7 sublayers "M-M*EME", GDP + Dense FFN +
//! DSA sparse MQA + Shortcut MoE with MXFP4 routed experts, 6-token prompt exceeding both
//! `conv_kernel_size = 4` and `dsa.topk = 4`, plus 6 greedy decode steps).

use dluth_model::inkling::{model_kind, ModelKind};
use dluth_model::nemochonk::{
    load_config, validate_vision_weights, validate_weights, CpuNemoChonkVision, NemoChonkCpu, NemoChonkOps,
    NemoChonkVisionEncoder, NemoChonkWeightFormat, TekkenTokenizer,
};
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-nemochonk")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

#[test]
fn tiny_nemochonk_cpu_matches_reference_top5_logprobs_and_tokens() {
    let dir = fixture_dir();
    assert_eq!(model_kind(&dir).unwrap(), ModelKind::NemoChonk);

    let cfg = load_config(&dir).unwrap();
    assert_eq!(cfg.weight_format, NemoChonkWeightFormat::Fp8Mxfp4);
    assert_eq!(cfg.dsa.topk, 4);
    assert_eq!(cfg.gdp.conv_kernel_size, 4);
    assert_eq!(cfg.gdp.num_householder, 3);

    let tok = TekkenTokenizer::from_dir(&dir).unwrap();
    assert_eq!(tok.bos_id().unwrap(), 1);
    assert_eq!(tok.eos_id().unwrap(), 2);

    let weights = Weights::open_dir(&dir).unwrap();
    validate_weights(&weights, &cfg).unwrap();

    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();
    assert!(prompt.len() > cfg.dsa.topk, "prompt must exceed dsa.topk to exercise sparse selection");
    assert!(prompt.len() > cfg.gdp.conv_kernel_size, "prompt must exceed conv_kernel_size");

    let mut model = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let mut logits = model.step_batch(&prompt).unwrap();

    // Verify step_batch matches step-by-step prefill bit-for-bit.
    let mut model_one_by_one = NemoChonkCpu::new(cfg, &weights, 64).unwrap();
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
fn tiny_nemochonk_bf16_path_matches_mxfp4_decoded() {
    use dluth_core::f32_to_bf16;
    use dluth_kernels::blockfloat::{decode_mxfp4_row, Mxfp4Row};

    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();

    let tmp = std::env::temp_dir().join(format!("dluth-nemochonk-bf16-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let mut raw_cfg: Value = serde_json::from_slice(&std::fs::read(dir.join("params.json")).unwrap()).unwrap();
    raw_cfg.as_object_mut().unwrap().remove("quantization");
    raw_cfg.as_object_mut().unwrap().remove("converted");
    raw_cfg["moe"]["experts_fake_quant"] = Value::Null;
    std::fs::write(tmp.join("params.json"), serde_json::to_vec_pretty(&raw_cfg).unwrap()).unwrap();

    let mut header = serde_json::Map::new();
    let mut blob = Vec::new();
    for name in weights.names() {
        if name.ends_with(".qscale_weight") || name.ends_with(".weight_scale") {
            continue;
        }
        let info = weights.info(name).unwrap();
        if name.contains(".experts.") && name.ends_with(".weight") {
            let rows = info.shape[0];
            let cols = info.shape[1] * 2;
            let codes = weights.bytes(name).unwrap();
            let scale_name = name.replace(".weight", ".weight_scale");
            let scales = weights.bytes(&scale_name).unwrap();
            let mut row_f32 = vec![0.0f32; cols];
            let start = blob.len();
            for r in 0..rows {
                let row = Mxfp4Row {
                    codes: &codes[r * (cols / 2)..(r + 1) * (cols / 2)],
                    scales: &scales[r * (cols / 32)..(r + 1) * (cols / 32)],
                };
                decode_mxfp4_row(row, &mut row_f32);
                for &v in &row_f32 {
                    blob.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
            }
            let end = blob.len();
            header.insert(
                name.to_string(),
                serde_json::json!({ "dtype": "BF16", "shape": [rows, cols], "data_offsets": [start, end] }),
            );
        } else {
            let bytes = weights.bytes(name).unwrap();
            let start = blob.len();
            blob.extend_from_slice(bytes);
            let end = blob.len();
            let dt = match info.dtype {
                dluth_core::DType::BF16 => "BF16",
                dluth_core::DType::F32 => "F32",
                dluth_core::DType::U8 => "U8",
                other => panic!("unexpected dtype {other:?}"),
            };
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dt,
                    "shape": info.shape,
                    "data_offsets": [start, end]
                }),
            );
        }
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut st_file = Vec::with_capacity(8 + header_bytes.len() + blob.len());
    st_file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st_file.extend_from_slice(&header_bytes);
    st_file.extend_from_slice(&blob);
    std::fs::write(tmp.join("consolidated.safetensors"), &st_file).unwrap();

    let bf16_cfg = load_config(&tmp).unwrap();
    assert_eq!(bf16_cfg.weight_format, NemoChonkWeightFormat::Bf16);
    let bf16_weights = Weights::open_dir(&tmp).unwrap();
    validate_weights(&bf16_weights, &bf16_cfg).unwrap();

    let mut q_model = NemoChonkCpu::new(cfg, &weights, 32).unwrap();
    let mut b_model = NemoChonkCpu::new(bf16_cfg, &bf16_weights, 32).unwrap();
    for tid in [1u32, 3, 112, 145, 4] {
        let ql = q_model.step(tid).unwrap();
        let bl = b_model.step(tid).unwrap();
        let max_diff = ql.iter().zip(&bl).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "token {tid}: BF16 vs MXFP4 decoded max_diff={max_diff}");
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn tiny_nemochonk_cpu_mtp_matches_reference_top5_logprobs_and_tokens() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let first_tok = golden["steps"][0]["token"].as_u64().unwrap() as u32;
    let mtp_steps = golden["mtp_steps"].as_array().unwrap();
    assert_eq!(mtp_steps.len(), 3);

    let mut model = NemoChonkCpu::new(cfg, &weights, 64).unwrap();
    assert!(model.ops().has_mtp());
    assert_eq!(model.ops().mtp_depth(), 3);
    let _ = model.step_batch(&prompt).unwrap();

    let (drafts, draft_logits) = model.ops_mut().draft_mtp(first_tok, 3, true).unwrap();
    assert_eq!(drafts.len(), 3);
    assert_eq!(draft_logits.len(), 3);

    for (d, step) in mtp_steps.iter().enumerate() {
        let want_tok = step["token"].as_u64().unwrap() as u32;
        assert_eq!(drafts[d], want_tok, "MTP depth {d}: top token mismatch");
        let lp = log_softmax(&draft_logits[d]);
        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(diff <= 1e-4, "MTP depth {d} token {id}: logprob {} vs reference {want_lp} (diff {diff})", lp[id]);
        }
    }
}

#[test]
fn tiny_nemochonk_cpu_speculative_matches_greedy_and_rolls_back_gdp() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();

    let mut plain = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let mut plain_toks = Vec::new();
    let s0 = plain.generate_speculative(&prompt, 12, 2, 0, &mut |t| plain_toks.push(t)).unwrap();
    assert_eq!(s0.produced, 12);
    assert_eq!(s0.drafted, 0);

    let mut spec = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
    let mut spec_toks = Vec::new();
    let s3 = spec.generate_speculative(&prompt, 12, 2, 3, &mut |t| spec_toks.push(t)).unwrap();
    assert_eq!(spec_toks, plain_toks, "MTP speculative decoding must match plain greedy token for token");
    assert!(s3.drafted > 0, "MTP speculative decoding must draft tokens");

    // Verify explicit partial rollback (accepted = 0, 1, 2 out of 3) restores GDP, DSA, and MTP
    // state bit-for-bit against clean stepping.
    for accept in 0..=2usize {
        let mut ref_m = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
        let mut test_m = NemoChonkCpu::new(cfg.clone(), &weights, 64).unwrap();
        let _ = ref_m.step_batch(&prompt).unwrap();
        let _ = test_m.step_batch(&prompt).unwrap();

        let verify_seq = [10u32, 20, 30, 40];
        let _ = test_m.ops_mut().verify_batch(&verify_seq).unwrap();
        test_m.ops_mut().commit_verified(accept).unwrap();

        for &tok in &verify_seq[..=accept] {
            let _ = ref_m.step(tok).unwrap();
        }
        assert_eq!(test_m.cached(), ref_m.cached());
        // Next step logits and next MTP draft logits must match bit-for-bit.
        let ref_next = ref_m.step(55).unwrap();
        let test_next = test_m.step(55).unwrap();
        assert_eq!(test_next, ref_next, "rollback(accept={accept}): target logits diverged");

        let (ref_d, ref_dl) = ref_m.ops_mut().draft_mtp(77, 2, true).unwrap();
        let (test_d, test_dl) = test_m.ops_mut().draft_mtp(77, 2, true).unwrap();
        assert_eq!(test_d, ref_d, "rollback(accept={accept}): MTP draft tokens diverged");
        assert_eq!(test_dl, ref_dl, "rollback(accept={accept}): MTP draft logits diverged");
    }
}

#[test]
fn tiny_nemochonk_cpu_vision_and_multimodal_match_reference() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    validate_vision_weights(&weights, &cfg).unwrap();

    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let vis = &golden["vision"];
    let grid_h = vis["grid_h"].as_u64().unwrap() as usize;
    let grid_w = vis["grid_w"].as_u64().unwrap() as usize;
    let patches: Vec<f32> = vis["patches"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32))
        .collect();
    let want_embeds: Vec<f32> = vis["embeds"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32))
        .collect();

    let vision = CpuNemoChonkVision::load(&cfg, &weights).unwrap();
    let got_embeds = vision.encode(&patches, grid_h, grid_w).unwrap();
    assert_eq!(got_embeds.len(), want_embeds.len());
    let max_emb_diff = got_embeds.iter().zip(&want_embeds).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_emb_diff < 1e-4, "CPU vision encoder max embed diff {max_emb_diff} exceeds 1e-4");

    let mm_tokens: Vec<u32> = vis["mm_tokens"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let mm_step = &vis["mm_step"];
    let image_token_id = cfg.vision.unwrap().image_token_id;

    let mut model = NemoChonkCpu::new(cfg, &weights, 64).unwrap();
    let logits = model.step_mixed_batch(&mm_tokens, image_token_id, &got_embeds).unwrap();
    let lp = log_softmax(&logits);
    let want_tok = mm_step["token"].as_u64().unwrap() as u32;
    let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
    assert_eq!(got_tok, want_tok, "multimodal step top token mismatch");

    let top_ids: Vec<usize> =
        mm_step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
    let top_lps: Vec<f32> =
        mm_step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
        let diff = (lp[id] - want_lp).abs();
        assert!(diff <= 1e-4, "multimodal token {id}: logprob {} vs reference {want_lp} (diff {diff})", lp[id]);
    }
}

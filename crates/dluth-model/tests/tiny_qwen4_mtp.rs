//! Synthetic Qwen4 checkpoint with built-in Multi-Token Prediction (`mtp.*`) built from the
//! checked-in `tiny-qwen4` fixture. Verifies MTP config/weight validation, strict refusal of
//! unsupported MTP configs, exact lossless speculative decoding against plain generation on
//! the CPU reference, and exact verify/rollback under forced wrong/partial/full guesses.

use dluth_core::f32_to_bf16;
use dluth_model::qwen4::config::{load_config, validate_weights};
use dluth_model::qwen4::Qwen4Cpu;
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use serde_json::{json, Map, Value};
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
        let path = std::env::temp_dir().join(format!("dluth-qwen4-mtp-{tag}-{}-{n}", std::process::id()));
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

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn write_safetensors(path: &Path, tensors: &[(String, &'static str, Vec<usize>, Vec<u8>)]) {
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

/// Builds a copy of `tiny-qwen4` with `mtp_num_hidden_layers: 1` and a complete set of 31
/// `mtp.*` BF16 tensors cloned from the fixture's full-attention layer and final mixer.
fn build_tiny_mtp_dir(tag: &str, drop_tensor: Option<&str>) -> TempDir {
    let src = fixture();
    let dir = TempDir::new(tag);
    for entry in std::fs::read_dir(&src).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), dir.path().join(&name)).unwrap();
        }
    }
    let mut json: Value = serde_json::from_str(&std::fs::read_to_string(src.join("config.json")).unwrap()).unwrap();
    let theta = json["text_config"]["rope_parameters"]["rope_theta"].as_f64().unwrap();
    json["text_config"]["mtp_num_hidden_layers"] = json!(1);
    json["text_config"]["mtp_use_dedicated_embeddings"] = json!(false);
    json["text_config"]["mtp"] = json!({
        "hybrid": true,
        "layer_types": ["full_attention"],
        "mtp_use_hidden_state_from_layer": null,
        "num_hidden_layers": 1,
        "rope_theta": theta
    });
    std::fs::write(dir.path().join("config.json"), serde_json::to_string_pretty(&json).unwrap()).unwrap();

    let cfg = load_config(dir.path()).unwrap();
    let base_w = Weights::open_dir(&src).unwrap();
    let full_idx = (0..cfg.num_hidden_layers).find(|&i| cfg.is_full(i)).expect("tiny-qwen4 has a full layer");
    let h = cfg.hidden_size;
    let hc = cfg.hc_count * h;

    let mut mtp_tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
    let mut push = |name: String, shape: Vec<usize>, bytes: Vec<u8>| {
        if drop_tensor == Some(name.as_str()) {
            return;
        }
        mtp_tensors.push((name, "BF16", shape, bytes));
    };

    // Deterministic non-trivial pre-fusion norms & projections.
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
    push("mtp.pre_fc_norm_embedding.weight".into(), vec![h], bf16_bytes(&pre_emb));
    push("mtp.pre_fc_norm_hidden.weight".into(), vec![hc], bf16_bytes(&pre_hid));
    push("mtp.fc_embedding.weight".into(), vec![h, h], bf16_bytes(&fc_emb));
    push("mtp.fc_hidden.weight".into(), vec![h, h], bf16_bytes(&fc_hid));

    let src_p = format!("model.language_model.layers.{full_idx}");
    let dst_p = "mtp.layers.0";
    let suffixes = [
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
    ];
    for suf in suffixes {
        let src_name = format!("{src_p}.{suf}");
        let info = base_w.info(&src_name).unwrap();
        let bytes = base_w.bytes(&src_name).unwrap().to_vec();
        push(format!("{dst_p}.{suf}"), info.shape.clone(), bytes);
    }
    for suf in ["hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"] {
        let src_name = format!("model.language_model.hyper_connection_mixer.{suf}");
        let info = base_w.info(&src_name).unwrap();
        let bytes = base_w.bytes(&src_name).unwrap().to_vec();
        push(format!("mtp.hyper_connection_mixer.{suf}"), info.shape.clone(), bytes);
    }

    // Rewrite model.safetensors combining original tensors + mtp.* tensors so Weights::open_dir finds all.
    let mut all_tensors = Vec::new();
    for name in base_w.names() {
        let info = base_w.info(name).unwrap();
        let dtype = match info.dtype {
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
        all_tensors.push((name.to_string(), dtype, info.shape.clone(), base_w.bytes(name).unwrap().to_vec()));
    }
    all_tensors.extend(mtp_tensors);
    write_safetensors(&dir.path().join("model.safetensors"), &all_tensors);
    dir
}

fn argmax(scores: &[f32]) -> u32 {
    scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).expect("non-empty scores").0 as u32
}

#[test]
fn mtp_config_and_weights_validate_and_refuse_invalid() {
    let dir = build_tiny_mtp_dir("valid", None);
    let cfg = load_config(dir.path()).unwrap();
    assert_eq!(cfg.mtp_num_hidden_layers, 1);
    let w = Weights::open_dir(dir.path()).unwrap();
    validate_weights(&cfg, &w).unwrap();

    // Missing MTP weight must fail validation.
    let bad_w = build_tiny_mtp_dir("missing-fc", Some("mtp.fc_embedding.weight"));
    let bad_cfg = load_config(bad_w.path()).unwrap();
    let bad_weights = Weights::open_dir(bad_w.path()).unwrap();
    assert!(matches!(validate_weights(&bad_cfg, &bad_weights), Err(ModelError::MissingTensor(_))));

    // Unsupported MTP config fields must be refused.
    for mutate in [
        |j: &mut Value| j["text_config"]["mtp_num_hidden_layers"] = json!(2),
        |j: &mut Value| j["text_config"]["mtp_use_dedicated_embeddings"] = json!(true),
        |j: &mut Value| j["text_config"]["mtp"]["layer_types"] = json!(["linear_attention"]),
        |j: &mut Value| j["text_config"]["mtp"]["mtp_use_hidden_state_from_layer"] = json!(0),
    ] {
        let mut json: Value =
            serde_json::from_str(&std::fs::read_to_string(dir.path().join("config.json")).unwrap()).unwrap();
        mutate(&mut json);
        let t = TempDir::new("bad-cfg");
        std::fs::write(t.path().join("config.json"), json.to_string()).unwrap();
        assert!(matches!(load_config(t.path()), Err(ModelError::Unsupported(_))));
    }
}

#[test]
fn continue_drafted_with_mtp_matches_plain_generation_exactly() {
    let dir = build_tiny_mtp_dir("parity", None);
    let cfg = load_config(dir.path()).unwrap();
    let w = Weights::open_dir(dir.path()).unwrap();
    let prompt: Vec<u32> = vec![1, 5, 9, 13, 17, 21, 25, 29];
    let max_new = 14usize;
    let eos = cfg.eos_token_id;

    let mut plain = Qwen4Cpu::new(cfg.clone(), &w, 64).unwrap();
    assert!(plain.has_mtp());
    plain.feed(&prompt, 0).unwrap();
    let mut want = prompt.clone();
    let plain_stats = plain.continue_drafted(&mut want, max_new, eos, 0, &mut |s| argmax(s), &mut |_| true).unwrap();
    assert_eq!(plain_stats.drafted, 0);

    for guesses in [1usize, 2, 3] {
        let mut spec = Qwen4Cpu::new(cfg.clone(), &w, 64).unwrap();
        spec.set_mtp_active(true).unwrap();
        spec.feed(&prompt, 0).unwrap();
        let mut got = prompt.clone();
        let stats = spec.continue_drafted(&mut got, max_new, eos, guesses, &mut |s| argmax(s), &mut |_| true).unwrap();
        assert_eq!(got, want, "MTP guesses={guesses} must match plain generation token-for-token");
        assert!(stats.drafted > 0, "MTP guesses={guesses} must propose draft tokens");
    }
}

#[test]
fn continue_with_proposer_matches_plain_under_forced_rejections_and_accepts() {
    let src = fixture();
    let cfg = load_config(&src).unwrap();
    let w = Weights::open_dir(&src).unwrap();
    // Start near a compress_ratio boundary so rollbacks cross indexer block boundaries.
    let prompt: Vec<u32> = (1..=11).collect();
    let max_new = 12usize;
    let eos = cfg.eos_token_id;

    let mut plain = Qwen4Cpu::new(cfg.clone(), &w, 64).unwrap();
    plain.feed(&prompt, 0).unwrap();
    let mut want = prompt.clone();
    plain.continue_drafted(&mut want, max_new, eos, 0, &mut |s| argmax(s), &mut |_| true).unwrap();
    let want_gen = &want[prompt.len()..];

    // 1. All-wrong guesses (every sweep rejects at index 0).
    let mut m = Qwen4Cpu::new(cfg.clone(), &w, 64).unwrap();
    m.feed(&prompt, 0).unwrap();
    let mut got = prompt.clone();
    let stats = m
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
    assert_eq!(got, want, "all-wrong guesses must still match plain generation");
    assert_eq!(stats.accepted, 0);
    assert!(stats.drafted > 0);
    // Check full logit equality after rejected-draft rollback, not only argmax.
    let probe_tok = *got.last().unwrap();
    let probe_pos = got.len() - 1;
    let rolled_logits = m.forward_token(probe_tok, probe_pos).unwrap();
    let plain_logits = plain.forward_token(probe_tok, probe_pos).unwrap();
    let max_diff = rolled_logits.iter().zip(&plain_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "CPU post-rollback logits drifted by {max_diff}");

    // 2. Partial accept (first guess right, second wrong, third right -> rolls back mid-batch).
    m.reset().unwrap();
    m.feed(&prompt, 0).unwrap();
    let mut got = prompt.clone();
    let stats = m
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
    assert_eq!(got, want, "partial-accept rollbacks must match plain generation");
    assert!(stats.accepted > 0 && stats.accepted < stats.drafted);

    // 3. All-right guesses (full accept, zero rollbacks).
    m.reset().unwrap();
    m.feed(&prompt, 0).unwrap();
    let mut got = prompt.clone();
    let stats = m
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
    assert_eq!(got, want, "all-right guesses must match plain generation");
    assert_eq!(stats.accepted, stats.drafted);
    assert!(stats.sweeps < max_new);
}

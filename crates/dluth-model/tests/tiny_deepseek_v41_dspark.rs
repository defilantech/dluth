//! Unit & integration tests for the DeepSeek-V4.1 DSpark 3-layer MTP speculative draft stack:
//! verifies draft execution, multi-rank `balanced_partition` sharding (`dspark_n_routed_experts = 5`
//! across `world_size = 3`), `verify_tokens` + `commit_verified` rollback parity across all
//! acceptance lengths `keep = 1..=4`, and bit-identical greedy speculative generation.

use dluth_core::f32_to_bf16;
use dluth_model::comm::{Comm, InProcessComm};
use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu, DeepseekV41Model};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        static CTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = CTR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        p.push(format!("dluth-dsv41-dspark-{tag}-{pid}-{n}"));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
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

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    }
}

struct StBuilder {
    rng: Rng,
    header: serde_json::Map<String, Value>,
    data: Vec<u8>,
}

impl StBuilder {
    fn new(seed: u64) -> Self {
        Self { rng: Rng(seed), header: serde_json::Map::new(), data: Vec::new() }
    }

    fn push_raw(&mut self, name: String, dt: &str, shape: Vec<usize>, bytes: &[u8]) {
        let start = self.data.len();
        self.data.extend_from_slice(bytes);
        let end = self.data.len();
        self.header.insert(name, json!({"dtype": dt, "shape": shape, "data_offsets": [start, end]}));
    }

    fn push_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let mut buf = Vec::with_capacity(n * 2);
        for _ in 0..n {
            buf.extend_from_slice(&f32_to_bf16(bias + self.rng.next_f32(scale)).to_le_bytes());
        }
        self.push_raw(name, "BF16", shape, &buf);
    }

    fn push_f32(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
        let n: usize = shape.iter().product();
        let mut buf = Vec::with_capacity(n * 4);
        for _ in 0..n {
            buf.extend_from_slice(&(bias + self.rng.next_f32(scale)).to_le_bytes());
        }
        self.push_raw(name, "F32", shape, &buf);
    }

    fn push_fp8_lin(&mut self, prefix: &str, rows: usize, cols: usize) {
        let mut w = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            let r = self.rng.next_u32();
            let sign = ((r >> 31) as u8) << 7;
            let mag = (r & 0x3F) as u8;
            w.push(sign | mag);
        }
        let s = vec![123u8; (rows / 32) * (cols / 32)];
        self.push_raw(format!("{prefix}.weight"), "F8_E4M3", vec![rows, cols], &w);
        self.push_raw(format!("{prefix}.scale"), "F8_E8M0", vec![rows / 32, cols / 32], &s);
    }

    fn push_mxfp4_lin(&mut self, prefix: &str, rows: usize, cols: usize) {
        let mut w = Vec::with_capacity(rows * (cols / 2));
        for _ in 0..rows * (cols / 2) {
            w.push((self.rng.next_u32() & 0xFF) as u8);
        }
        let s = vec![123u8; rows * (cols / 32)];
        self.push_raw(format!("{prefix}.weight"), "I8", vec![rows, cols / 2], &w);
        self.push_raw(format!("{prefix}.scale"), "F8_E8M0", vec![rows, cols / 32], &s);
    }
}

/// Copies `tests/fixtures/tiny-deepseek-v41` into a temp directory and appends a deterministic
/// 2-layer DSpark stack (`mtp.0`, `mtp.1`, `dspark_n_routed_experts = 5`, `dspark_block_size = 3`).
fn make_dspark_fixture(tag: &str) -> TempDir {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
    let dst = TempDir::new(tag);

    let mut cfg: Value = serde_json::from_slice(&std::fs::read(base.join("config.json")).unwrap()).unwrap();
    cfg["text_config"]["compress_ratios"] = json!([0, 2, 2, 1, 1, 0, 0]);
    cfg["text_config"]["num_nextn_predict_layers"] = json!(2);
    cfg["text_config"]["dspark_block_size"] = json!(3);
    cfg["text_config"]["dspark_noise_token_id"] = json!(263);
    cfg["text_config"]["dspark_target_layer_ids"] = json!([3, 4]);
    cfg["text_config"]["dspark_markov_rank"] = json!(16);
    cfg["text_config"]["dspark_n_routed_experts"] = json!(5);
    cfg["text_config"]["dspark_num_experts_per_tok"] = json!(2);
    std::fs::write(dst.path().join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    std::fs::copy(base.join("tokenizer.json"), dst.path().join("tokenizer.json")).unwrap();
    std::fs::copy(base.join("model.safetensors"), dst.path().join("model-00001-of-00002.safetensors")).unwrap();

    // Synthesize `model-00002-of-00002.safetensors` containing only the DSpark `mtp.*` tensors.
    let mut b = StBuilder::new(0xD5_0A_12_34_56_78_9A_BC);

    // mtp.0 main_proj ([32, 64] for 2 target layers * hidden 32) & main_norm ([32])
    b.push_fp8_lin("mtp.0.main_proj", 32, 64);
    b.push_bf16("mtp.0.main_norm.weight".into(), vec![32], 0.05, 1.0);

    for m in 0..2 {
        let p = format!("mtp.{m}");
        b.push_bf16(format!("{p}.attn_norm.weight"), vec![32], 0.05, 1.0);
        b.push_bf16(format!("{p}.ffn_norm.weight"), vec![32], 0.05, 1.0);
        b.push_f32(format!("{p}.attn.attn_sink"), vec![4], 0.2, 0.0);
        b.push_bf16(format!("{p}.attn.q_norm.weight"), vec![32], 0.05, 1.0);
        b.push_bf16(format!("{p}.attn.kv_norm.weight"), vec![32], 0.05, 1.0);
        b.push_fp8_lin(&format!("{p}.attn.wq_a"), 32, 32);
        b.push_fp8_lin(&format!("{p}.attn.wq_b"), 128, 32);
        b.push_fp8_lin(&format!("{p}.attn.wkv"), 32, 32);
        b.push_fp8_lin(&format!("{p}.attn.wo_a"), 64, 64);
        b.push_fp8_lin(&format!("{p}.attn.wo_b"), 32, 64);
        b.push_bf16(format!("{p}.ffn.gate.weight"), vec![5, 32], 0.1, 0.0);
        b.push_f32(format!("{p}.ffn.gate.bias"), vec![5], 0.05, 0.0);
        b.push_fp8_lin(&format!("{p}.ffn.shared_experts.w1"), 32, 32);
        b.push_fp8_lin(&format!("{p}.ffn.shared_experts.w2"), 32, 32);
        b.push_fp8_lin(&format!("{p}.ffn.shared_experts.w3"), 32, 32);
        for e in 0..5 {
            b.push_mxfp4_lin(&format!("{p}.ffn.experts.{e}.w1"), 32, 32);
            b.push_mxfp4_lin(&format!("{p}.ffn.experts.{e}.w2"), 32, 32);
            b.push_mxfp4_lin(&format!("{p}.ffn.experts.{e}.w3"), 32, 32);
        }
        for sub in ["attn", "ffn"] {
            b.push_f32(format!("{p}.hc_{sub}_fn"), vec![24, 128], 0.05, 0.0);
            b.push_f32(format!("{p}.hc_{sub}_base"), vec![24], 0.05, 0.0);
            b.push_f32(format!("{p}.hc_{sub}_scale"), vec![3], 0.02, 0.1);
        }
    }

    b.push_bf16("mtp.1.norm.weight".into(), vec![32], 0.05, 1.0);
    b.push_bf16("mtp.1.markov_head.embed.weight".into(), vec![264, 16], 1.0, 0.0);
    b.push_bf16("mtp.1.markov_head.head.weight".into(), vec![264, 16], 1.0, 0.0);
    b.push_bf16("mtp.1.confidence_head.proj.weight".into(), vec![1, 48], 0.1, 0.0);

    let hbytes = serde_json::to_vec(&Value::Object(b.header.clone())).unwrap();
    let mut st = Vec::with_capacity(8 + hbytes.len() + b.data.len());
    st.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&hbytes);
    st.extend_from_slice(&b.data);
    std::fs::write(dst.path().join("model-00002-of-00002.safetensors"), st).unwrap();

    // Build safetensors index spanning both shards.
    let w1 = Weights::open_dir(&base).unwrap();
    let mut weight_map = serde_json::Map::new();
    for name in w1.names() {
        weight_map.insert(name.to_string(), json!("model-00001-of-00002.safetensors"));
    }
    for name in b.header.keys() {
        weight_map.insert(name.clone(), json!("model-00002-of-00002.safetensors"));
    }
    let idx = json!({ "metadata": {}, "weight_map": weight_map });
    std::fs::write(dst.path().join("model.safetensors.index.json"), serde_json::to_vec(&idx).unwrap()).unwrap();
    dst
}

fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap()
}

#[test]
fn dspark_verify_commit_rollback_matches_plain_step_for_all_keep_counts() {
    let dir = make_dspark_fixture("rollback");
    let cfg = load_config(dir.path()).unwrap();
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    let weights = Weights::open_dir(dir.path()).unwrap();

    let prompt = [0u32, 12, 34, 56, 78, 90];
    let candidate_batch = [11u32, 22, 33, 44];
    let follow_tok = 55u32;

    for keep in 1..=candidate_batch.len() {
        let mut plain = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
        let mut spec = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();

        for &t in &prompt {
            plain.step(t).unwrap();
            spec.step(t).unwrap();
        }
        assert_eq!(spec.dspark_block_size(), 3);

        // Run verify_tokens on the full 4-token batch, then commit only `keep`.
        let v_logits = spec.verify_tokens(&candidate_batch).unwrap();
        spec.commit_verified(keep).unwrap();

        // Plain model runs only the committed prefix.
        let mut p_logits = Vec::with_capacity(keep);
        for &t in &candidate_batch[..keep] {
            p_logits.push(plain.step(t).unwrap());
        }
        assert_eq!(spec.next_position(), plain.next_position());
        for i in 0..keep {
            assert_eq!(v_logits[i], p_logits[i], "keep={keep} step {i}: verify logits mismatch");
        }

        // Subsequent main step AND DSpark draft must match bit-for-bit after rollback!
        let (draft_p, conf_p) = plain.dspark_draft_with_confidence(follow_tok, 3).unwrap();
        let (draft_s, conf_s) = spec.dspark_draft_with_confidence(follow_tok, 3).unwrap();
        assert_eq!(draft_s.len(), 3);
        assert_eq!(draft_s, draft_p, "keep={keep}: DSpark draft diverged after commit_verified");
        assert_eq!(conf_s, conf_p, "keep={keep}: DSpark confidence diverged after commit_verified");
        assert!(conf_s.iter().all(|c| c.is_finite()));

        let next_p = plain.step(follow_tok).unwrap();
        let next_s = spec.step(follow_tok).unwrap();
        assert_eq!(next_s, next_p, "keep={keep}: follow-up main logits diverged after rollback");
    }
}

#[test]
fn dspark_greedy_speculative_decode_matches_plain_generation_and_ep3() {
    let dir = make_dspark_fixture("greedy");
    let cfg = load_config(dir.path()).unwrap();
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    let weights = Weights::open_dir(dir.path()).unwrap();

    let prompt = [0u32, 5, 19, 42, 77, 103, 12];
    let max_new = 14usize;

    // 1. Plain greedy reference.
    let mut plain = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
    let mut plain_logits = Vec::new();
    for &t in &prompt {
        plain_logits = plain.step(t).unwrap();
    }
    let mut plain_out = Vec::with_capacity(max_new);
    let mut cur = argmax(&plain_logits);
    plain_out.push(cur);
    while plain_out.len() < max_new {
        plain_logits = plain.step(cur).unwrap();
        cur = argmax(&plain_logits);
        plain_out.push(cur);
    }

    // 2. Single-rank DSpark greedy speculative decode.
    let mut spec = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
    let mut logits = Vec::new();
    for &t in &prompt {
        logits = spec.step(t).unwrap();
    }
    let mut spec_out = Vec::with_capacity(max_new);
    let mut last_tok = argmax(&logits);
    spec_out.push(last_tok);
    while spec_out.len() < max_new {
        let remaining = max_new - spec_out.len();
        let max_drafts = spec.dspark_block_size().min(remaining.saturating_sub(1));
        if max_drafts == 0 {
            logits = spec.step(last_tok).unwrap();
            last_tok = argmax(&logits);
            spec_out.push(last_tok);
            continue;
        }
        let drafts = spec.dspark_draft(last_tok, max_drafts).unwrap();
        let mut batch = Vec::with_capacity(1 + drafts.len());
        batch.push(last_tok);
        batch.extend_from_slice(&drafts);
        let v_logits = spec.verify_tokens(&batch).unwrap();

        let mut accepted = 0usize;
        let mut next_tok = argmax(&v_logits[0]);
        for (i, &d) in drafts.iter().enumerate() {
            if next_tok == d {
                accepted += 1;
                next_tok = argmax(&v_logits[i + 1]);
            } else {
                break;
            }
        }
        spec.commit_verified(accepted + 1).unwrap();
        for &d in &drafts[..accepted] {
            spec_out.push(d);
        }
        spec_out.push(next_tok);
        last_tok = next_tok;
    }
    assert_eq!(spec_out, plain_out, "DSpark greedy decode must match plain greedy token-for-token");

    // 3. 3-rank EP=3 InProcessComm with uneven MTP expert sharding (5 experts -> 2, 2, 1).
    let group = InProcessComm::new_group(3).unwrap();
    let (single_drafts, single_confs) = {
        let mut m = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
        let mut l = Vec::new();
        for &t in &prompt {
            l = m.step(t).unwrap();
        }
        m.dspark_draft_with_confidence(argmax(&l), 3).unwrap()
    };
    let rank_drafts: Vec<(Vec<u32>, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let cfg = cfg.clone();
                let weights = &weights;
                let tok = &tok;
                s.spawn(move || {
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut m = DeepseekV41Cpu::new_with_comm(cfg, weights, tok, 64, comm_dyn).unwrap();
                    let mut l = Vec::new();
                    for &t in &prompt {
                        l = m.step(t).unwrap();
                    }
                    m.dspark_draft_with_confidence(argmax(&l), 3).unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (r, (drafts, confs)) in rank_drafts.iter().enumerate() {
        assert_eq!(drafts, &single_drafts, "rank {r} DSpark drafts differ from single rank");
        for (a, b) in confs.iter().zip(&single_confs) {
            assert!((a - b).abs() <= 1e-5, "rank {r} DSpark confidence mismatch: {a} vs {b}");
        }
    }
}

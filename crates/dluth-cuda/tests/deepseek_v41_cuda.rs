//! GPU oracle tests for `DeepseekV41Cuda` against the CPU reference and PyTorch golden fixture.

use dluth_core::Backend;
use dluth_cuda::deepseek_v41::{estimate_device_bytes, estimate_scratch_bytes, DeepseekV41Cuda};
use dluth_cuda::{CudaDevice, Module};
use dluth_kernels::deepseek_attn;
use dluth_model::comm::{Comm, InProcessComm};
use dluth_model::deepseek_v41::{load_config, DeepseekV41Cpu, DeepseekV41Model, EngramOpts};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::Arc;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41")
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_z = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_z).collect()
}

#[test]
fn tiny_deepseek_v41_cuda_matches_cpu_oracle_and_golden() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    assert!(estimate_device_bytes(&cfg, 64, 1) > 0);

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let mut gpu = DeepseekV41Cuda::load(&dev, &module, &dir, cfg.clone(), &weights, &tok, 64).unwrap();
    let mut cpu = DeepseekV41Cpu::new(cfg, &weights, &tok, 64).unwrap();

    let mut gpu_logits = Vec::new();
    let mut cpu_logits = Vec::new();
    for &tid in &prompt {
        gpu_logits = gpu.step(tid).unwrap();
        cpu_logits = cpu.step(tid).unwrap();
    }

    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&gpu_logits);
        let cpu_lp = log_softmax(&cpu_logits);
        let max_vs_cpu = lp.iter().zip(&cpu_lp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_vs_cpu <= 5e-4, "step {step_idx}: GPU vs CPU max logprob diff {max_vs_cpu}");

        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "step {step_idx}: top token mismatch");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let top_lps: Vec<f32> =
            step["top_logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (&id, &want_lp) in top_ids.iter().zip(&top_lps) {
            let diff = (lp[id] - want_lp).abs();
            assert!(diff <= 5e-4, "step {step_idx} token {id}: diff {diff}");
        }

        if step_idx + 1 < steps.len() {
            gpu_logits = gpu.step(want_tok).unwrap();
            cpu_logits = cpu.step(want_tok).unwrap();
        }
    }

    // Verify lossless GPU snapshot / restore roundtrip.
    let snap = gpu.snapshot().unwrap();
    gpu.reset();
    gpu.restore(&snap).unwrap();
    let a = gpu.step(1).unwrap();
    let b = cpu.step(1).unwrap();
    let diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(diff <= 5e-4, "post-restore GPU vs CPU logit diff {diff}");

    // Verify batched `prefill_tokens` (including multi-chunk `compute_logits=false` + `true`)
    // produces identical logits AND KV/compressor/Engram state to token-by-token `step()`.
    gpu.reset();
    cpu.reset();
    let mid = prompt.len() / 2;
    let empty = gpu.prefill_tokens(&prompt[..mid], false).unwrap();
    assert!(empty.is_empty());
    let mut batch_logits = gpu.prefill_tokens(&prompt[mid..], true).unwrap();
    let mut cpu_ref = Vec::new();
    for &tid in &prompt {
        cpu_ref = cpu.step(tid).unwrap();
    }
    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&batch_logits);
        let cpu_lp = log_softmax(&cpu_ref);
        let max_diff = lp.iter().zip(&cpu_lp).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(max_diff <= 5e-4, "batched prefill step {step_idx}: GPU vs CPU max logprob diff {max_diff}");
        if step_idx + 1 < steps.len() {
            let want_tok = step["token"].as_u64().unwrap() as u32;
            batch_logits = gpu.step(want_tok).unwrap();
            cpu_ref = cpu.step(want_tok).unwrap();
        }
    }
}

#[test]
fn tiny_deepseek_v41_cuda_three_threads_ep3_matches_golden() {
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let group = InProcessComm::new_group(3).unwrap();
    let rank_logits: Vec<Vec<Vec<f32>>> = std::thread::scope(|s| {
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let dir = &dir;
                let cfg = cfg.clone();
                let weights = &weights;
                let tok = &tok;
                let prompt = &prompt;
                s.spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut gpu = DeepseekV41Cuda::load_with_comm(
                        &dev,
                        &module,
                        dir,
                        cfg,
                        weights,
                        tok,
                        64,
                        comm_dyn,
                        EngramOpts::default(),
                    )
                    .unwrap();
                    let mut out = Vec::with_capacity(steps.len());
                    let mut logits = gpu.prefill_tokens(prompt, true).unwrap();
                    for (step_idx, step) in steps.iter().enumerate() {
                        out.push(logits.clone());
                        if step_idx + 1 < steps.len() {
                            let want_tok = step["token"].as_u64().unwrap() as u32;
                            logits = gpu.step(want_tok).unwrap();
                        }
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    assert_eq!(rank_logits[0], rank_logits[1]);
    assert_eq!(rank_logits[0], rank_logits[2]);
    for (step_idx, step) in steps.iter().enumerate() {
        let lp = log_softmax(&rank_logits[0][step_idx]);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap();
        assert_eq!(got_tok, want_tok, "GPU EP=3 step {step_idx}: top token mismatch");
    }
}

#[test]
fn gpu_indexer_and_radix_topk_match_cpu_oracle() {
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let k_scores = module.kernel("ds_indexer_scores").unwrap();
    let k_cands = module.kernel("ds_select_candidate_blocks").unwrap();
    let k_topk = module.kernel("ds_select_topk_compressed").unwrap();

    let ih = 32usize;
    let idim = 128usize;
    let comp_len = 1024usize;
    let block_size = 32usize;
    let topk_blocks = 8usize;
    let topk = 256usize;
    let offset = 2048usize;

    // Deliberately include ties, negative scores, and varying magnitudes across heads.
    let iq: Vec<f32> = (0..ih * idim).map(|i| (((i * 7) % 19) as f32 - 9.0) * 0.05).collect();
    let ik: Vec<f32> = (0..comp_len * idim)
        .map(|i| {
            let slot = i / idim;
            let d = i % idim;
            // Force exact duplicate keys every 17 slots to exercise radix tie-breaking!
            let key_group = slot % 17;
            (((key_group * 13 + d * 3) % 23) as f32 - 11.0) * 0.04
        })
        .collect();
    let iw: Vec<f32> = (0..ih).map(|h| if h % 3 == 0 { -0.2 } else { 0.15 + (h as f32) * 0.01 }).collect();

    let mut cpu_scores = vec![0.0f32; comp_len];
    deepseek_attn::indexer_scores(&iq, &ik, &iw, ih, idim, comp_len, &mut cpu_scores);

    let as_bytes = |s: &[f32]| -> &[u8] {
        // SAFETY: `f32` has no padding bytes.
        unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
    };
    let d_iq = dev.alloc(iq.len() * 4).unwrap();
    let d_ik = dev.alloc(ik.len() * 4).unwrap();
    let d_iw = dev.alloc(iw.len() * 4).unwrap();
    let d_scores = dev.alloc(comp_len * 4).unwrap();
    let d_bscores = dev.alloc(comp_len * 4).unwrap();
    let d_cmask = dev.alloc(comp_len).unwrap();
    let d_out = dev.alloc(topk * 4).unwrap();
    dev.upload(&d_iq, as_bytes(&iq)).unwrap();
    dev.upload(&d_ik, as_bytes(&ik)).unwrap();
    dev.upload(&d_iw, as_bytes(&iw)).unwrap();

    {
        let mut p_iq = d_iq.handle;
        let mut p_ik = d_ik.handle;
        let mut p_iw = d_iw.handle;
        let mut p_cm = 0u64;
        let mut p_sc = d_scores.handle;
        let mut ihu = ih as u32;
        let mut idu = idim as u32;
        let mut clu = comp_len as u32;
        let mut args: [*mut c_void; 8] = [
            &mut p_iq as *mut _ as *mut c_void,
            &mut p_ik as *mut _ as *mut c_void,
            &mut p_iw as *mut _ as *mut c_void,
            &mut p_cm as *mut _ as *mut c_void,
            &mut p_sc as *mut _ as *mut c_void,
            &mut ihu as *mut _ as *mut c_void,
            &mut idu as *mut _ as *mut c_void,
            &mut clu as *mut _ as *mut c_void,
        ];
        // SAFETY: test buffers match `[ih, idim]`, `[comp_len, idim]`, `[ih]`, `[comp_len]`.
        unsafe { k_scores.launch((clu.div_ceil(8), 1, 1), (32, 8, 1), &mut args) }.unwrap();
    }

    let mut gpu_scores_b = vec![0u8; comp_len * 4];
    dev.download(&d_scores, &mut gpu_scores_b).unwrap();
    let gpu_scores: Vec<f32> = gpu_scores_b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let max_score_diff = cpu_scores.iter().zip(&gpu_scores).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_score_diff < 1e-5, "ds_indexer_scores max diff {max_score_diff}");

    // Upload CPU scores so candidate-block & radix-topk tie-breaking are checked bit-for-bit identically.
    dev.upload(&d_scores, as_bytes(&cpu_scores)).unwrap();
    let cpu_cands = deepseek_attn::select_candidate_blocks(&cpu_scores, comp_len, topk_blocks, block_size);
    {
        let mut p_sc = d_scores.handle;
        let mut p_bs = d_bscores.handle;
        let mut p_cm = d_cmask.handle;
        let mut clu = comp_len as u32;
        let mut tkb = topk_blocks as u32;
        let mut bsz = block_size as u32;
        let mut args: [*mut c_void; 6] = [
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_bs as *mut _ as *mut c_void,
            &mut p_cm as *mut _ as *mut c_void,
            &mut clu as *mut _ as *mut c_void,
            &mut tkb as *mut _ as *mut c_void,
            &mut bsz as *mut _ as *mut c_void,
        ];
        // SAFETY: test buffers sized for `comp_len`.
        unsafe { k_cands.launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
    }
    let mut gpu_cands_u8 = vec![0u8; comp_len];
    dev.download(&d_cmask, &mut gpu_cands_u8).unwrap();
    let gpu_cands: Vec<bool> = gpu_cands_u8.iter().map(|&b| b != 0).collect();
    assert_eq!(gpu_cands, cpu_cands, "ds_select_candidate_blocks mismatch");

    // Check masked top-k AND unmasked top-k.
    for use_mask in [false, true] {
        let cpu_topk = deepseek_attn::select_topk_compressed(
            &cpu_scores,
            comp_len,
            use_mask.then_some(cpu_cands.as_slice()),
            topk,
            offset,
        );
        let mut p_sc = d_scores.handle;
        let mut p_cm = if use_mask { d_cmask.handle } else { 0u64 };
        let mut p_out = d_out.handle;
        let mut clu = comp_len as u32;
        let mut tku = topk as u32;
        let mut offu = offset as u32;
        let mut padu = topk as u32;
        let mut args: [*mut c_void; 7] = [
            &mut p_sc as *mut _ as *mut c_void,
            &mut p_cm as *mut _ as *mut c_void,
            &mut p_out as *mut _ as *mut c_void,
            &mut clu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut offu as *mut _ as *mut c_void,
            &mut padu as *mut _ as *mut c_void,
        ];
        // SAFETY: test buffers sized for `comp_len` and `topk` (`pad_to = topk`).
        unsafe { k_topk.launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        let mut gpu_out_b = vec![0u8; topk * 4];
        dev.download(&d_out, &mut gpu_out_b).unwrap();
        let gpu_topk: Vec<i32> = gpu_out_b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
        assert_eq!(gpu_topk, cpu_topk, "ds_select_topk_compressed mismatch (use_mask={use_mask})");
    }
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        static CTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = CTR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        p.push(format!("dluth-dsv41-cuda-dspark-{tag}-{pid}-{n}"));
        std::fs::create_dir_all(&p).unwrap();
        Self(p)
    }

    fn path(&self) -> &std::path::Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn make_gpu_dspark_fixture(tag: &str) -> TempDir {
    use dluth_core::f32_to_bf16;
    use serde_json::json;

    let base = fixture_dir();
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
    struct Builder {
        rng: Rng,
        header: serde_json::Map<String, Value>,
        data: Vec<u8>,
    }
    impl Builder {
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
                w.push((((r >> 31) as u8) << 7) | ((r & 0x3F) as u8));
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

    let mut b = Builder { rng: Rng(0xD5_0A_12_34_56_78_9A_BC), header: serde_json::Map::new(), data: Vec::new() };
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

    let w1 = Weights::open_dir(&base).unwrap();
    let mut weight_map = serde_json::Map::new();
    for name in w1.names() {
        weight_map.insert(name.to_string(), json!("model-00001-of-00002.safetensors"));
    }
    for name in b.header.keys() {
        weight_map.insert(name.clone(), json!("model-00002-of-00002.safetensors"));
    }
    std::fs::write(
        dst.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({ "metadata": {}, "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    dst
}

#[test]
fn gpu_dspark_single_and_ep3_match_cpu_oracle_and_rollback() {
    let dir = make_gpu_dspark_fixture("oracle");
    let cfg = load_config(dir.path()).unwrap();
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    let weights = Weights::open_dir(dir.path()).unwrap();

    let prompt = [0u32, 12, 34, 56, 78, 90];
    let candidate = [11u32, 22, 33, 44];
    let follow = 55u32;

    // 1. CPU oracle baseline.
    let mut cpu = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
    for &t in &prompt {
        cpu.step(t).unwrap();
    }
    let cpu_drafts = cpu.dspark_draft(11, 3).unwrap();
    assert_eq!(cpu_drafts.len(), 3);

    // 2. Single-rank GPU vs CPU oracle across all rollback `keep = 1..=4`.
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    for keep in 1..=candidate.len() {
        let mut cpu_k = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
        let mut gpu = DeepseekV41Cuda::load(&dev, &module, dir.path(), cfg.clone(), &weights, &tok, 64).unwrap();

        cpu_k.prefill_tokens(&prompt, true).unwrap();
        gpu.prefill_tokens(&prompt, true).unwrap();
        assert_eq!(gpu.dspark_block_size(), 3);
        assert_eq!(gpu.dspark_draft(11, 3).unwrap(), cpu_drafts, "keep={keep}: pre-verify GPU draft != CPU");

        let c_v = cpu_k.verify_tokens(&candidate).unwrap();
        let g_v = gpu.verify_tokens(&candidate).unwrap();
        cpu_k.commit_verified(keep).unwrap();
        gpu.commit_verified(keep).unwrap();
        assert_eq!(gpu.next_position(), cpu_k.next_position());

        for i in 0..keep {
            let max_diff = c_v[i].iter().zip(&g_v[i]).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 5e-4, "keep={keep} step {i}: verify logits max_diff {max_diff}");
        }

        let c_d2 = cpu_k.dspark_draft(follow, 3).unwrap();
        let g_d2 = gpu.dspark_draft(follow, 3).unwrap();
        assert_eq!(g_d2, c_d2, "keep={keep}: post-rollback GPU DSpark draft != CPU");

        let c_next = cpu_k.step(follow).unwrap();
        let g_next = gpu.step(follow).unwrap();
        let max_diff = c_next.iter().zip(&g_next).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 5e-4, "keep={keep}: post-rollback GPU step max_diff {max_diff}");
    }

    // 3. 3-thread EP=3 + TP=3 GPU DSpark (uneven 5 -> 2/2/1 MTP experts + 24-byte distributed argmax).
    let group = InProcessComm::new_group(3).unwrap();
    let rank_out: Vec<(Vec<u32>, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let cfg = cfg.clone();
                let weights = &weights;
                let tok = &tok;
                let dir_path = dir.path();
                s.spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut gpu = DeepseekV41Cuda::load_with_comm(
                        &dev,
                        &module,
                        dir_path,
                        cfg,
                        weights,
                        tok,
                        64,
                        comm_dyn,
                        EngramOpts::default(),
                    )
                    .unwrap();
                    gpu.prefill_tokens(&prompt, true).unwrap();
                    let d = gpu.dspark_draft(11, 3).unwrap();
                    let v = gpu.verify_tokens(&candidate).unwrap();
                    gpu.commit_verified(2).unwrap();
                    let d2 = gpu.dspark_draft(follow, 3).unwrap();
                    let mut all_d = d;
                    all_d.extend_from_slice(&d2);
                    (all_d, v[1].clone())
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut cpu_ep = DeepseekV41Cpu::new(cfg, &weights, &tok, 64).unwrap();
    cpu_ep.prefill_tokens(&prompt, true).unwrap();
    let mut want_d = cpu_ep.dspark_draft(11, 3).unwrap();
    let want_v = cpu_ep.verify_tokens(&candidate).unwrap();
    cpu_ep.commit_verified(2).unwrap();
    want_d.extend_from_slice(&cpu_ep.dspark_draft(follow, 3).unwrap());

    for (r, (d, v1)) in rank_out.iter().enumerate() {
        assert_eq!(d, &want_d, "EP=3+TP=3 rank {r} GPU DSpark drafts differ from CPU oracle");
        let max_diff = want_v[1].iter().zip(v1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 5e-4, "EP=3+TP=3 rank {r} verify logits max_diff {max_diff}");
    }

    // 4. Verify `verify_tokens_greedy` (GPU lowest-id argmax + tiny distributed merge) matches
    //    CPU `verify_tokens` argmax bit-for-bit on both single-rank and 3-rank distributed paths.
    let want_greedy: Vec<u32> = want_v
        .iter()
        .map(|row| {
            let mut best = 0usize;
            for (i, &v) in row.iter().enumerate() {
                if v > row[best] {
                    best = i;
                }
            }
            best as u32
        })
        .collect();
    let cfg_g = load_config(dir.path()).unwrap();
    let mut gpu_g1 = DeepseekV41Cuda::load(&dev, &module, dir.path(), cfg_g.clone(), &weights, &tok, 64).unwrap();
    gpu_g1.prefill_tokens(&prompt, true).unwrap();
    let got_g1 = gpu_g1.verify_tokens_greedy(&candidate).unwrap();
    gpu_g1.commit_verified(2).unwrap();
    assert_eq!(got_g1, want_greedy, "single-rank verify_tokens_greedy != CPU argmax");

    let group_g = InProcessComm::new_group(3).unwrap();
    let greedy_ranks: Vec<Vec<u32>> = std::thread::scope(|s| {
        let handles: Vec<_> = group_g
            .into_iter()
            .map(|comm| {
                let cfg = cfg_g.clone();
                let weights = &weights;
                let tok = &tok;
                let dir_path = dir.path();
                s.spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut gpu = DeepseekV41Cuda::load_with_comm(
                        &dev,
                        &module,
                        dir_path,
                        cfg,
                        weights,
                        tok,
                        64,
                        comm_dyn,
                        EngramOpts::default(),
                    )
                    .unwrap();
                    gpu.prefill_tokens(&prompt, true).unwrap();
                    let picks = gpu.verify_tokens_greedy(&candidate).unwrap();
                    gpu.commit_verified(2).unwrap();
                    picks
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (r, picks) in greedy_ranks.iter().enumerate() {
        assert_eq!(picks, &want_greedy, "EP=3+TP=3 rank {r} verify_tokens_greedy != CPU argmax");
    }

    // 5. Verify probabilistic DSpark (`dspark_draft_sampled` + `verify_tokens_sampled`) matches
    //    `DeepseekV41Cpu` bit-for-bit across seeds on both single-rank and 3-rank sharded vocab.
    let temp = 1.0f32;
    for &(draft_seed, verify_seed) in &[(0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888u64), (7, 99), (12345, 67890)] {
        let mut cpu_s = DeepseekV41Cpu::new(cfg_g.clone(), &weights, &tok, 64).unwrap();
        cpu_s.prefill_tokens(&prompt, true).unwrap();
        let want_sd = cpu_s.dspark_draft_sampled(11, 3, temp, draft_seed).unwrap();
        let mut s_cand = vec![11u32];
        s_cand.extend_from_slice(&want_sd);
        let want_se = cpu_s.verify_tokens_sampled(&s_cand, temp, verify_seed).unwrap();
        cpu_s.commit_verified(want_se.len().min(s_cand.len())).unwrap();

        let mut gpu_s1 = DeepseekV41Cuda::load(&dev, &module, dir.path(), cfg_g.clone(), &weights, &tok, 64).unwrap();
        gpu_s1.prefill_tokens(&prompt, true).unwrap();
        let got_sd1 = gpu_s1.dspark_draft_sampled(11, 3, temp, draft_seed).unwrap();
        assert_eq!(got_sd1, want_sd, "single-rank sampled drafts != CPU for seed {draft_seed}");
        let got_se1 = gpu_s1.verify_tokens_sampled(&s_cand, temp, verify_seed).unwrap();
        gpu_s1.commit_verified(got_se1.len().min(s_cand.len())).unwrap();
        assert_eq!(got_se1, want_se, "single-rank verify_tokens_sampled != CPU for seed {verify_seed}");

        let group_s = InProcessComm::new_group(3).unwrap();
        let sampled_ranks: Vec<(Vec<u32>, Vec<u32>)> = std::thread::scope(|s| {
            let handles: Vec<_> = group_s
                .into_iter()
                .map(|comm| {
                    let cfg = cfg_g.clone();
                    let weights = &weights;
                    let tok = &tok;
                    let dir_path = dir.path();
                    s.spawn(move || {
                        let dev = CudaDevice::open(0).unwrap();
                        let module = Module::load_embedded(&dev).unwrap();
                        let comm_dyn: Arc<dyn Comm> = comm;
                        let mut gpu = DeepseekV41Cuda::load_with_comm(
                            &dev,
                            &module,
                            dir_path,
                            cfg,
                            weights,
                            tok,
                            64,
                            comm_dyn,
                            EngramOpts::default(),
                        )
                        .unwrap();
                        gpu.prefill_tokens(&prompt, true).unwrap();
                        let sd = gpu.dspark_draft_sampled(11, 3, temp, draft_seed).unwrap();
                        let mut cand = vec![11u32];
                        cand.extend_from_slice(&sd);
                        let se = gpu.verify_tokens_sampled(&cand, temp, verify_seed).unwrap();
                        gpu.commit_verified(se.len().min(cand.len())).unwrap();
                        (sd, se)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (r, (sd, se)) in sampled_ranks.iter().enumerate() {
            assert_eq!(sd, &want_sd, "EP=3+TP=3 rank {r} sampled drafts != CPU for seed {draft_seed}");
            assert_eq!(se, &want_se, "EP=3+TP=3 rank {r} verify_tokens_sampled != CPU for seed {verify_seed}");
        }
    }
}

fn make_gpu_vision_fixture(tag: &str) -> TempDir {
    use dluth_core::f32_to_bf16;
    use serde_json::json;

    let base = fixture_dir();
    let dst = TempDir::new(tag);

    let mut cfg: Value = serde_json::from_slice(&std::fs::read(base.join("config.json")).unwrap()).unwrap();
    cfg["image_token_id"] = json!(262);
    cfg["vision_config"] = json!({
        "model_type": "deepseek_v41_vision",
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "intermediate_size": 64,
        "patch_size": 2,
        "rope_theta": 10000,
        "downsample_ratio": 2,
        "max_image_tokens": 32,
        "min_pixels": 16,
        "max_wh_ratio": null
    });
    std::fs::write(dst.path().join("config.json"), serde_json::to_vec_pretty(&cfg).unwrap()).unwrap();
    std::fs::copy(base.join("tokenizer.json"), dst.path().join("tokenizer.json")).unwrap();
    std::fs::copy(base.join("model.safetensors"), dst.path().join("model-00001-of-00002.safetensors")).unwrap();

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
    struct Builder {
        rng: Rng,
        header: serde_json::Map<String, Value>,
        data: Vec<u8>,
    }
    impl Builder {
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
        fn push_f32_const(&mut self, name: String, shape: Vec<usize>, vals: &[f32]) {
            let mut buf = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                buf.extend_from_slice(&v.to_le_bytes());
            }
            self.push_raw(name, "F32", shape, &buf);
        }
    }

    let mut b = Builder { rng: Rng(0x56_49_53_49_4F_4E_34_31), header: serde_json::Map::new(), data: Vec::new() };
    for l in 0..5 {
        let vals = [3.5f32, -3.5, 0.25, -0.25, 0.1, -0.1];
        b.push_f32_const(format!("layers.{l}.ffn.gate.bias_vl"), vec![6], &vals);
    }
    b.push_bf16("vision.patch_embed.proj.weight".into(), vec![32, 12], 0.15, 0.0);
    b.push_bf16("vision.patch_embed.proj.bias".into(), vec![32], 0.05, 0.0);
    for l in 0..2 {
        let p = format!("vision.blocks.{l}");
        b.push_bf16(format!("{p}.norm1.weight"), vec![32], 0.05, 1.0);
        b.push_bf16(format!("{p}.norm2.weight"), vec![32], 0.05, 1.0);
        b.push_bf16(format!("{p}.attn.wqkv.weight"), vec![96, 32], 0.15, 0.0);
        b.push_bf16(format!("{p}.attn.wqkv.bias"), vec![96], 0.05, 0.0);
        b.push_bf16(format!("{p}.attn.wo.weight"), vec![32, 32], 0.15, 0.0);
        b.push_bf16(format!("{p}.attn.wo.bias"), vec![32], 0.05, 0.0);
        b.push_bf16(format!("{p}.mlp.w1.weight"), vec![128, 32], 0.15, 0.0);
        b.push_bf16(format!("{p}.mlp.w2.weight"), vec![32, 64], 0.15, 0.0);
    }
    b.push_bf16("vision.norm.weight".into(), vec![32], 0.05, 1.0);
    b.push_bf16("aligner.w1.weight".into(), vec![32, 128], 0.15, 0.0);
    b.push_bf16("aligner.w1.bias".into(), vec![32], 0.05, 0.0);
    b.push_bf16("aligner.w2.weight".into(), vec![32, 32], 0.15, 0.0);
    b.push_bf16("aligner.w2.bias".into(), vec![32], 0.05, 0.0);
    b.push_bf16("image_start".into(), vec![32], 0.2, 0.0);
    b.push_bf16("image_end".into(), vec![32], 0.2, 0.0);
    b.push_bf16("image_newline".into(), vec![32], 0.2, 0.0);

    let hbytes = serde_json::to_vec(&Value::Object(b.header.clone())).unwrap();
    let mut st = Vec::with_capacity(8 + hbytes.len() + b.data.len());
    st.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&hbytes);
    st.extend_from_slice(&b.data);
    std::fs::write(dst.path().join("model-00002-of-00002.safetensors"), st).unwrap();

    let w1 = Weights::open_dir(&base).unwrap();
    let mut weight_map = serde_json::Map::new();
    for name in w1.names() {
        weight_map.insert(name.to_string(), json!("model-00001-of-00002.safetensors"));
    }
    for name in b.header.keys() {
        weight_map.insert(name.clone(), json!("model-00002-of-00002.safetensors"));
    }
    std::fs::write(
        dst.path().join("model.safetensors.index.json"),
        serde_json::to_vec(&json!({ "metadata": {}, "weight_map": weight_map })).unwrap(),
    )
    .unwrap();
    dst
}

#[test]
fn gpu_vision_and_vl_prefill_match_cpu_oracle() {
    use dluth_cuda::deepseek_v41_vision::DeepseekV41VisionCuda;
    use dluth_model::deepseek_v41::DeepseekV41Vision;

    let dir = make_gpu_vision_fixture("oracle");
    let cfg = load_config(dir.path()).unwrap();
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    let weights = Weights::open_dir(dir.path()).unwrap();

    // Deterministic 3x3 patch grid (odd dimensions to exercise Aligner padding).
    let n_vit_h = 3usize;
    let n_vit_w = 3usize;
    let patch_dim = 3 * 2 * 2;
    let patches: Vec<f32> = (0..n_vit_h * n_vit_w * patch_dim).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();

    let cpu_vis = DeepseekV41Vision::load(&cfg, &weights).unwrap();
    let cpu_span = cpu_vis.encode_image_span(&patches, n_vit_h, n_vit_w).unwrap();

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let gpu_vis = DeepseekV41VisionCuda::load(&dev, &module, &cfg, &weights).unwrap();
    let gpu_span = gpu_vis.encode_image_span(&patches, n_vit_h, n_vit_w).unwrap();

    assert_eq!(gpu_span.len(), cpu_span.len());
    let vis_diff = cpu_span.iter().zip(&gpu_span).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(vis_diff < 1e-4, "GPU ViT+Aligner span max_diff {vis_diff}");

    // Multimodal prefill: [text, image_span, text] on CPU vs single-rank GPU vs 3-rank EP=3+TP=3 GPU.
    let mut cpu = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
    cpu.prefill_tokens(&[0, 12], false).unwrap();
    cpu.prefill_image_embeddings(&cpu_span, false).unwrap();
    let cpu_logits = cpu.prefill_tokens(&[34, 56], true).unwrap();

    let mut gpu = DeepseekV41Cuda::load(&dev, &module, dir.path(), cfg.clone(), &weights, &tok, 64).unwrap();
    gpu.prefill_tokens(&[0, 12], false).unwrap();
    gpu.prefill_image_embeddings(&gpu_span, false).unwrap();
    let gpu_logits = gpu.prefill_tokens(&[34, 56], true).unwrap();
    let single_diff = cpu_logits.iter().zip(&gpu_logits).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(single_diff < 5e-4, "GPU single-rank VL prefill max_diff {single_diff}");

    let group = InProcessComm::new_group(3).unwrap();
    let rank_logits: Vec<Vec<f32>> = std::thread::scope(|s| {
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let cfg = cfg.clone();
                let weights = &weights;
                let tok = &tok;
                let dir_path = dir.path();
                let span = &gpu_span;
                s.spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut g = DeepseekV41Cuda::load_with_comm(
                        &dev,
                        &module,
                        dir_path,
                        cfg,
                        weights,
                        tok,
                        64,
                        comm_dyn,
                        EngramOpts::default(),
                    )
                    .unwrap();
                    g.prefill_tokens(&[0, 12], false).unwrap();
                    g.prefill_image_embeddings(span, false).unwrap();
                    g.prefill_tokens(&[34, 56], true).unwrap()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (r, rl) in rank_logits.iter().enumerate() {
        let diff = cpu_logits.iter().zip(rl).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 5e-4, "GPU EP=3+TP=3 rank {r} VL prefill max_diff {diff}");
    }
}

/// Clones `tiny-deepseek-v41` with `moe_intermediate_size = 96` (`96 / 32 = 3 >= world_size = 3`)
/// and distinct per-block MXFP4/FP8 expert weights so 3-rank GPU execution takes the zero-skew
/// TP-sharded routed MoE (`32` inter/rank) and 8-lane grouped down-projection paths.
fn make_gpu_tp_moe_fixture(tag: &str) -> TempDir {
    use serde_json::{json, Value};

    let base = fixture_dir();
    let dst = TempDir::new(&format!("gpu_tp_moe_{tag}"));
    std::fs::copy(base.join("tokenizer.json"), dst.path().join("tokenizer.json")).unwrap();
    let mut cfg_val: Value = serde_json::from_slice(&std::fs::read(base.join("config.json")).unwrap()).unwrap();
    cfg_val["text_config"]["moe_intermediate_size"] = json!(96);
    std::fs::write(dst.path().join("config.json"), serde_json::to_vec_pretty(&cfg_val).unwrap()).unwrap();

    let w1 = Weights::open_dir(&base).unwrap();
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut push = |name: String, dt: &str, shape: Vec<usize>, bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(name, json!({"dtype": dt, "shape": shape, "data_offsets": [start, end]}));
    };

    // Deterministic non-repeating bytes per slice so wrong row/col offsets never alias.
    let mut rng_state: u64 = 0x54_50_33_4D_4F_45_41;
    let mut next_u8 = || -> u8 {
        rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng_state >> 32) as u8
    };

    let base_names: Vec<String> = w1.names().map(str::to_string).collect();
    for name in &base_names {
        let is_routed_or_shared = name.contains(".ffn.experts.") || name.contains(".ffn.shared_experts.");
        if is_routed_or_shared {
            continue;
        }
        let info = w1.info(name).unwrap();
        let dt = match info.dtype {
            dluth_core::DType::F32 => "F32",
            dluth_core::DType::F16 => "F16",
            dluth_core::DType::BF16 => "BF16",
            dluth_core::DType::F8E4M3 => "F8_E4M3",
            dluth_core::DType::F8E8M0 => "F8_E8M0",
            dluth_core::DType::I32 => "I32",
            dluth_core::DType::I64 => "I64",
            dluth_core::DType::I8 => "I8",
            dluth_core::DType::U8 => "U8",
        };
        let bytes = w1.bytes(name).unwrap();
        push(name.clone(), dt, info.shape.clone(), bytes);
    }

    let h = 32usize;
    let inter = 96usize;
    for l in 0..5 {
        let p = format!("layers.{l}");
        // Routed MXFP4 experts (6 experts, [96, 32] w1/w3, [32, 96] w2).
        for e in 0..6 {
            let ep = format!("{p}.ffn.experts.{e}");
            for (proj, rows, cols) in [("w1", inter, h), ("w2", h, inter), ("w3", inter, h)] {
                let codes: Vec<u8> = (0..rows * (cols / 2)).map(|_| next_u8()).collect();
                // UE8M0 scales around 2^-3..2^-1 (`124..=126`) keep activations well-conditioned.
                let scales: Vec<u8> = (0..rows * (cols / 32)).map(|_| 124 + (next_u8() % 3)).collect();
                push(format!("{ep}.{proj}.weight"), "I8", vec![rows, cols / 2], &codes);
                push(format!("{ep}.{proj}.scale"), "F8_E8M0", vec![rows, cols / 32], &scales);
            }
        }
        // Shared FP8 expert ([96, 32] w1/w3, [32, 96] w2).
        for (proj, rows, cols) in [("w1", inter, h), ("w2", h, inter), ("w3", inter, h)] {
            // Keep E4M3 codes finite (exponent < 15 -> avoid 0x7f/0xff NaNs).
            let vals: Vec<u8> = (0..rows * cols).map(|_| next_u8() & 0xbf).collect();
            let scales: Vec<u8> = (0..(rows / 32) * (cols / 32)).map(|_| 124 + (next_u8() % 3)).collect();
            push(format!("{p}.ffn.shared_experts.{proj}.weight"), "F8_E4M3", vec![rows, cols], &vals);
            push(format!("{p}.ffn.shared_experts.{proj}.scale"), "F8_E8M0", vec![rows / 32, cols / 32], &scales);
        }
    }

    let hbytes = serde_json::to_vec(&Value::Object(header)).unwrap();
    let mut st = Vec::with_capacity(8 + hbytes.len() + data.len());
    st.extend_from_slice(&(hbytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&hbytes);
    st.extend_from_slice(&data);
    std::fs::write(dst.path().join("model.safetensors"), st).unwrap();
    dst
}

#[test]
fn gpu_tp3_routed_moe_and_8lane_down_match_cpu_oracle() {
    let dir = make_gpu_tp_moe_fixture("oracle");
    let cfg = load_config(dir.path()).unwrap();
    let tok = Tokenizer::from_dir(dir.path()).unwrap();
    let weights = Weights::open_dir(dir.path()).unwrap();
    let prompt = [0u32, 12, 34, 56, 78, 90];
    let step_tok = 42u32;

    let mut cpu = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
    let cpu_prefill = cpu.prefill_tokens(&prompt, true).unwrap();
    let cpu_step = cpu.step(step_tok).unwrap();

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let mut gpu1 = DeepseekV41Cuda::load(&dev, &module, dir.path(), cfg.clone(), &weights, &tok, 64).unwrap();
    let gpu1_prefill = gpu1.prefill_tokens(&prompt, true).unwrap();
    let gpu1_step = gpu1.step(step_tok).unwrap();
    let d1p = cpu_prefill.iter().zip(&gpu1_prefill).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let d1s = cpu_step.iter().zip(&gpu1_step).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d1p < 5e-4, "single-rank GPU TP-MoE fixture prefill max_diff {d1p}");
    assert!(d1s < 5e-4, "single-rank GPU TP-MoE fixture step max_diff {d1s}");

    // 3-rank TP=3 routed MoE (32 inter/rank, 8-lane grouped down kernel, overlapped Engram).
    let group = InProcessComm::new_group(3).unwrap();
    let results: Vec<(Vec<f32>, Vec<f32>)> = std::thread::scope(|s| {
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let cfg = cfg.clone();
                let weights = &weights;
                let tok = &tok;
                let dir_path = dir.path();
                s.spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let comm_dyn: Arc<dyn Comm> = comm;
                    let mut g = DeepseekV41Cuda::load_with_comm(
                        &dev,
                        &module,
                        dir_path,
                        cfg,
                        weights,
                        tok,
                        64,
                        comm_dyn,
                        EngramOpts::default(),
                    )
                    .unwrap();
                    let lp = g.prefill_tokens(&prompt, true).unwrap();
                    let ls = g.step(step_tok).unwrap();
                    (lp, ls)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    for (r, (lp, ls)) in results.iter().enumerate() {
        let dp = cpu_prefill.iter().zip(lp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let ds = cpu_step.iter().zip(ls).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(dp < 5e-4, "TP=3 rank {r} GPU prefill max_diff {dp}");
        assert!(ds < 5e-4, "TP=3 rank {r} GPU step max_diff {ds}");
    }
}

#[test]
fn gpu_wave2_batched_attn_wrap_and_fp8_tc_match_cpu_oracle() {
    use dluth_core::{e4m3_to_f32, e8m0_to_f32, f32_to_e4m3, f32_to_ue8m0_ceil};
    use std::ffi::c_void;

    // 1. Batched FlashMQA wrap-around (`win = 8`), `b8` (`batch = 6`) & `b16` (`batch = 12`) FP8 TC,
    //    both `batch <= win` (`ds_kv_scatter_batch`) and `batch > win` scatter paths vs CPU oracle.
    let dir = fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let tok = Tokenizer::from_dir(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();

    let mut cpu = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let mut gpu = DeepseekV41Cuda::load(&dev, &module, &dir, cfg, &weights, &tok, 64).unwrap();

    // Chunk 1: `pos = 0..6` (crosses `compress_ratio = 2` boundary while `< win = 8`).
    let c1 = [0u32, 12, 34, 56, 78, 90];
    let cpu1 = cpu.prefill_tokens(&c1, true).unwrap();
    let gpu1 = gpu.prefill_tokens(&c1, true).unwrap();
    let d1 = cpu1.iter().zip(&gpu1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d1 < 5e-4, "chunk1 (pos 0..6) max_diff {d1}");

    // Chunk 2: `pos = 6..12` (`batch = 6 <= win = 8`, wraps past `win = 8` -> exercises `ds_fill_window_idxs_batch`
    // mixing pre-batch `window_kv` + current-batch `wkv` + `compress_kv` and `ds_kv_scatter_batch`!).
    let c2 = [21u32, 43, 65, 87, 109, 131];
    let cpu2 = cpu.prefill_tokens(&c2, true).unwrap();
    let gpu2 = gpu.prefill_tokens(&c2, true).unwrap();
    let d2 = cpu2.iter().zip(&gpu2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d2 < 5e-4, "chunk2 (pos 6..12, sliding-window wrap) max_diff {d2}");

    // Chunk 3: `pos = 12..24` (`batch = 12 > 8` -> exercises `ds_fp8_tc_gemm_b16` and `ds_grouped_wo_a_fp8_tc_b16`).
    let c3 = [5u32, 15, 25, 35, 45, 55, 65, 75, 85, 95, 105, 115];
    let cpu3 = cpu.prefill_tokens(&c3, true).unwrap();
    let gpu3 = gpu.prefill_tokens(&c3, true).unwrap();
    let d3 = cpu3.iter().zip(&gpu3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d3 < 5e-4, "chunk3 (pos 12..24, b16 FP8 TC) max_diff {d3}");

    // Chunk 4: `pos = 24..48` (`batch = 24 > 16` -> exercises multi-tile `grid.y = 2` across
    // `ds_fp8_tc_gemm_b16`, `ds_grouped_wo_a_fp8_tc_b16`, `ds_bf16_gemm`, and `ds_fp8_gate_up_silu_batch`).
    let c4: Vec<u32> = (0u32..24).map(|i| (i * 7 + 3) % 200).collect();
    let cpu4_mt = cpu.prefill_tokens(&c4, true).unwrap();
    let gpu4_mt = gpu.prefill_tokens(&c4, true).unwrap();
    let d4_mt = cpu4_mt.iter().zip(&gpu4_mt).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d4_mt < 5e-4, "chunk4 (pos 24..48, multi-tile batch=24) max_diff {d4_mt}");

    // Follow-up single-token decode verifies `window_kv` state left behind by batched scatter is exact.
    let cpu4 = cpu.step(77).unwrap();
    let gpu4 = gpu.step(77).unwrap();
    let d4 = cpu4.iter().zip(&gpu4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(d4 < 5e-4, "post-wrap step max_diff {d4}");

    // 2. Direct kernel oracle check for `ds_act_quant_fp8_pack` + `ds_fp8_tc_gemm_b8` +
    // `ds_fp8_tc_gate_up_silu_b8` (`rows = 1280, cols = 384` exercises both the 2x-unrolled loop and tail).
    let rows = 1280usize;
    let cols = 384usize;
    let batch = 6usize;
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next_u32 = || -> u32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    let w_vals: Vec<u8> =
        (0..rows * cols).map(|_| ((next_u32() & 0x3f) as u8) | (((next_u32() & 1) as u8) << 7)).collect();
    let w_scales: Vec<u8> = (0..(rows / 32) * (cols / 32)).map(|_| 124 + (next_u32() % 4) as u8).collect();
    let x_host: Vec<f32> =
        (0..batch * cols).map(|_| ((next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0) * 3.0).collect();

    // CPU reference with block-32 UE8M0 FP8 dynamic activation quantization.
    let mut x_q_cpu = vec![0.0f32; batch * cols];
    for g in 0..(batch * cols) / 32 {
        let slice = &x_host[g * 32..(g + 1) * 32];
        let amax = slice.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let sc = e8m0_to_f32(f32_to_ue8m0_ceil(amax.max(1e-4) / 448.0));
        for i in 0..32 {
            x_q_cpu[g * 32 + i] = e4m3_to_f32(f32_to_e4m3(slice[i] / sc)) * sc;
        }
    }
    let mut want = vec![0.0f32; batch * rows];
    for t in 0..batch {
        for r in 0..rows {
            let mut acc = 0.0f32;
            for b in 0..cols / 32 {
                let ws = e8m0_to_f32(w_scales[(r / 32) * (cols / 32) + b]);
                let mut sub = 0.0f32;
                for k in 0..32 {
                    sub += e4m3_to_f32(w_vals[r * cols + b * 32 + k]) * x_q_cpu[t * cols + b * 32 + k];
                }
                acc += sub * ws;
            }
            want[t * rows + r] = acc;
        }
    }

    let d_w = dev.alloc(w_vals.len()).unwrap();
    let d_ws = dev.alloc(w_scales.len()).unwrap();
    let d_x = dev.alloc(x_host.len() * 4).unwrap();
    let d_xe = dev.alloc(batch * cols).unwrap();
    let d_xs = dev.alloc(batch * (cols / 32) * 4).unwrap();
    let d_out = dev.alloc(batch * rows * 4).unwrap();
    dev.upload(&d_w, &w_vals).unwrap();
    dev.upload(&d_ws, &w_scales).unwrap();
    // SAFETY: `x_host` is a contiguous f32 slice whose byte length is `x_host.len() * 4`.
    let x_bytes = unsafe { std::slice::from_raw_parts(x_host.as_ptr().cast::<u8>(), x_host.len() * 4) };
    dev.upload(&d_x, x_bytes).unwrap();

    let k_pack = module.kernel("ds_act_quant_fp8_pack").unwrap();
    let k_tc = module.kernel("ds_fp8_tc_gemm_b8").unwrap();
    {
        let mut xptr = d_x.handle;
        let mut eptr = d_xe.handle;
        let mut sptr = d_xs.handle;
        let mut fptr = 0u64;
        let mut n = (batch * cols) as u32;
        let mut args: [*mut c_void; 5] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut eptr as *mut _ as *mut c_void,
            &mut sptr as *mut _ as *mut c_void,
            &mut fptr as *mut _ as *mut c_void,
            &mut n as *mut _ as *mut c_void,
        ];
        // SAFETY: `d_x`, `d_xe`, and `d_xs` are allocated for `batch * cols` elements.
        unsafe { k_pack.launch((n / 32, 1, 1), (32, 1, 1), &mut args) }.unwrap();
    }
    {
        let mut wptr = d_w.handle;
        let mut wsptr = d_ws.handle;
        let mut xeptr = d_xe.handle;
        let mut xsptr = d_xs.handle;
        let mut optr = d_out.handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let mut acc = 0u32;
        let mut args: [*mut c_void; 9] = [
            &mut wptr as *mut _ as *mut c_void,
            &mut wsptr as *mut _ as *mut c_void,
            &mut xeptr as *mut _ as *mut c_void,
            &mut xsptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: all device buffers match `[rows, cols]` weights, `[batch, cols]` packed x, `[batch, rows]` output.
        unsafe { k_tc.launch((r.div_ceil(16), 1, 1), (128, 1, 1), &mut args) }.unwrap();
    }
    let mut got_bytes = vec![0u8; batch * rows * 4];
    dev.download(&d_out, &mut got_bytes).unwrap();
    let got: Vec<f32> = got_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let max_diff = want.iter().zip(&got).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "ds_fp8_tc_gemm_b8 max_diff {max_diff}");

    // 3. Direct kernel oracle check for `ds_fp8_tc_gate_up_silu_b8` (fused gate + up + clamped SwiGLU).
    let w3_vals: Vec<u8> =
        (0..rows * cols).map(|_| ((next_u32() & 0x3f) as u8) | (((next_u32() & 1) as u8) << 7)).collect();
    let w3_scales: Vec<u8> = (0..(rows / 32) * (cols / 32)).map(|_| 124 + (next_u32() % 4) as u8).collect();
    let limit = 7.0f32;
    let mut want_silu = vec![0.0f32; batch * rows];
    for t in 0..batch {
        for r in 0..rows {
            let mut acc_u = 0.0f32;
            for b in 0..cols / 32 {
                let ws = e8m0_to_f32(w3_scales[(r / 32) * (cols / 32) + b]);
                let mut sub = 0.0f32;
                for k in 0..32 {
                    sub += e4m3_to_f32(w3_vals[r * cols + b * 32 + k]) * x_q_cpu[t * cols + b * 32 + k];
                }
                acc_u += sub * ws;
            }
            let gv = want[t * rows + r].min(limit);
            let uv = acc_u.clamp(-limit, limit);
            want_silu[t * rows + r] = (gv / (1.0 + (-gv).exp())) * uv;
        }
    }
    let d_w3 = dev.alloc(w3_vals.len()).unwrap();
    let d_w3s = dev.alloc(w3_scales.len()).unwrap();
    dev.upload(&d_w3, &w3_vals).unwrap();
    dev.upload(&d_w3s, &w3_scales).unwrap();
    let k_gu = module.kernel("ds_fp8_tc_gate_up_silu_b8").unwrap();
    {
        let mut w1p = d_w.handle;
        let mut w1sp = d_ws.handle;
        let mut w3p = d_w3.handle;
        let mut w3sp = d_w3s.handle;
        let mut xeptr = d_xe.handle;
        let mut xsptr = d_xs.handle;
        let mut optr = d_out.handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let mut lim = limit;
        let mut args: [*mut c_void; 11] = [
            &mut w1p as *mut _ as *mut c_void,
            &mut w1sp as *mut _ as *mut c_void,
            &mut w3p as *mut _ as *mut c_void,
            &mut w3sp as *mut _ as *mut c_void,
            &mut xeptr as *mut _ as *mut c_void,
            &mut xsptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut b as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        // SAFETY: `d_w`/`d_w3` hold `[rows, cols]` FP8, `d_xe`/`d_xs` hold `[batch, cols]` packed FP8, `d_out` holds `[batch, rows]`.
        unsafe { k_gu.launch((r.div_ceil(16), 1, 1), (128, 1, 1), &mut args) }.unwrap();
    }
    dev.download(&d_out, &mut got_bytes).unwrap();
    let got_silu: Vec<f32> = got_bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let silu_diff = want_silu.iter().zip(&got_silu).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(silu_diff < 1e-4, "ds_fp8_tc_gate_up_silu_b8 max_diff {silu_diff}");
}

#[test]
fn gpu_wave4_bf16_tc_indexer_and_batched_radix_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, f32_to_bf16};
    use dluth_kernels::deepseek_attn;
    use std::ffi::c_void;

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    // Real DeepSeek-V4.1-Flash indexer head shape (`ih = 32`, `idim = 128`), non-multiple-of-16
    // `max_comp = 1031`, `sub = 6`, `block_size = 8`, `topk_blocks = 32` (`cand_cap = 256`), `topk = 64`.
    let ih = 32usize;
    let idim = 128usize;
    let sub = 6usize;
    let pos0 = 1025usize;
    let ratio = 1usize;
    let max_comp = (pos0 + sub) / ratio; // 1031
    let block_size = 8usize;
    let topk_blocks = 32usize;
    let cand_cap = topk_blocks * block_size;
    let topk = 64usize;
    let offset = 134usize;
    let pad_to = topk;
    let block_stride = max_comp / block_size + 2;

    let mut state: u64 = 0x517C_C1B7_2722_0A95;
    let mut next_f32 = || -> f32 {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
    };

    let iq_raw: Vec<f32> = (0..sub * ih * idim).map(|_| next_f32() * 2.0).collect();
    let ik_raw: Vec<f32> = (0..max_comp * idim).map(|_| next_f32() * 2.0).collect();
    let iw_host: Vec<f32> = (0..sub * ih).map(|_| next_f32().abs() + 0.1).collect();

    let d_iq_f32 = dev.alloc(iq_raw.len() * 4).unwrap();
    let d_iq_bf16 = dev.alloc(iq_raw.len() * 2).unwrap();
    let d_ik_f32 = dev.alloc(ik_raw.len() * 4).unwrap();
    let d_ik_bf16 = dev.alloc(ik_raw.len() * 2).unwrap();
    let d_iw = dev.alloc(iw_host.len() * 4).unwrap();
    let d_scores = dev.alloc(sub * max_comp * 4).unwrap();
    let d_bscores = dev.alloc(sub * block_stride * 4).unwrap();
    let d_cands = dev.alloc(sub * cand_cap * 4).unwrap();
    let d_ccounts = dev.alloc(sub * 4).unwrap();
    let d_out = dev.alloc(sub * topk * 4).unwrap();

    // SAFETY: contiguous f32 slices have valid byte views of length `len * 4`.
    unsafe {
        dev.upload(&d_iq_f32, std::slice::from_raw_parts(iq_raw.as_ptr().cast::<u8>(), iq_raw.len() * 4)).unwrap();
        dev.upload(&d_ik_f32, std::slice::from_raw_parts(ik_raw.as_ptr().cast::<u8>(), ik_raw.len() * 4)).unwrap();
        dev.upload(&d_iw, std::slice::from_raw_parts(iw_host.as_ptr().cast::<u8>(), iw_host.len() * 4)).unwrap();
    }

    // 1. Quantize `iq` and `ik` directly to lossless BF16 via `ds_act_quant_fp4_ue8m0_bf16`.
    let k_qbf16 = module.kernel("ds_act_quant_fp4_ue8m0_bf16").unwrap();
    for (src, dst, n) in [(&d_iq_f32, &d_iq_bf16, iq_raw.len()), (&d_ik_f32, &d_ik_bf16, ik_raw.len())] {
        let mut s = src.handle;
        let mut d = dst.handle;
        let mut nu = n as u32;
        let mut args: [*mut c_void; 3] =
            [&mut s as *mut _ as *mut c_void, &mut d as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
        // SAFETY: buffers sized for `n` elements (`n % 32 == 0`).
        unsafe { k_qbf16.launch((nu / 32, 1, 1), (32, 1, 1), &mut args) }.unwrap();
    }

    // Download quantized BF16 `iq`/`ik` and verify roundtrip exactness for CPU oracle.
    let mut iq_u16_b = vec![0u8; iq_raw.len() * 2];
    let mut ik_u16_b = vec![0u8; ik_raw.len() * 2];
    dev.download(&d_iq_bf16, &mut iq_u16_b).unwrap();
    dev.download(&d_ik_bf16, &mut ik_u16_b).unwrap();
    let iq_cpu: Vec<f32> = iq_u16_b.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect();
    let ik_cpu: Vec<f32> = ik_u16_b.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect();
    for &v in iq_cpu.iter().chain(&ik_cpu) {
        assert_eq!(bf16_to_f32(f32_to_bf16(v)).to_bits(), v.to_bits());
    }

    // 2. Full BF16 TC batched scoring (`ds_indexer_scores_bf16_tc`).
    let k_tc = module.kernel("ds_indexer_scores_bf16_tc").unwrap();
    {
        let mut iqp = d_iq_bf16.handle;
        let mut ikp = d_ik_bf16.handle;
        let mut iwp = d_iw.handle;
        let mut scp = d_scores.handle;
        let mut ihu = ih as u32;
        let mut idu = idim as u32;
        let mut subu = sub as u32;
        let mut ssu = max_comp as u32;
        let mut p0u = pos0 as u32;
        let mut ratu = ratio as u32;
        let mut args: [*mut c_void; 10] = [
            &mut iqp as *mut _ as *mut c_void,
            &mut ikp as *mut _ as *mut c_void,
            &mut iwp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut ihu as *mut _ as *mut c_void,
            &mut idu as *mut _ as *mut c_void,
            &mut subu as *mut _ as *mut c_void,
            &mut ssu as *mut _ as *mut c_void,
            &mut p0u as *mut _ as *mut c_void,
            &mut ratu as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[sub, ih, 128]`, `[max_comp, 128]`, and `[sub, max_comp]`.
        unsafe { k_tc.launch(((max_comp as u32).div_ceil(64), 1, 1), (256, 1, 1), &mut args) }.unwrap();
    }

    let mut gpu_scores_b = vec![0u8; sub * max_comp * 4];
    dev.download(&d_scores, &mut gpu_scores_b).unwrap();
    let gpu_scores: Vec<f32> = gpu_scores_b.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();

    let mut cpu_scores_all = Vec::with_capacity(sub);
    let mut cpu_cands_all = Vec::with_capacity(sub);
    for b in 0..sub {
        let comp_b = (pos0 + b + 1) / ratio;
        let mut sc = vec![0.0f32; comp_b];
        deepseek_attn::indexer_scores(
            &iq_cpu[b * ih * idim..(b + 1) * ih * idim],
            &ik_cpu[..comp_b * idim],
            &iw_host[b * ih..(b + 1) * ih],
            ih,
            idim,
            comp_b,
            &mut sc,
        );
        let max_diff = sc
            .iter()
            .zip(&gpu_scores[b * max_comp..b * max_comp + comp_b])
            .map(|(a, g)| (a - g).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "ds_indexer_scores_bf16_tc tok {b} max_diff {max_diff}");
        cpu_cands_all.push(deepseek_attn::select_candidate_blocks(&sc, comp_b, topk_blocks, block_size));
        cpu_scores_all.push(sc);
    }

    // 3. Compact candidate selection (`ds_select_candidate_blocks_batch`) + compact TC scoring + batched radix top-k.
    let k_cands = module.kernel("ds_select_candidate_blocks_batch").unwrap();
    {
        let mut scp = d_scores.handle;
        let mut bsp = d_bscores.handle;
        let mut cip = d_cands.handle;
        let mut ccp = d_ccounts.handle;
        let mut ssu = max_comp as u32;
        let mut bsu = block_stride as u32;
        let mut ccap = cand_cap as u32;
        let mut p0u = pos0 as u32;
        let mut ratu = ratio as u32;
        let mut tkb = topk_blocks as u32;
        let mut bsz = block_size as u32;
        let mut args: [*mut c_void; 11] = [
            &mut scp as *mut _ as *mut c_void,
            &mut bsp as *mut _ as *mut c_void,
            &mut cip as *mut _ as *mut c_void,
            &mut ccp as *mut _ as *mut c_void,
            &mut ssu as *mut _ as *mut c_void,
            &mut bsu as *mut _ as *mut c_void,
            &mut ccap as *mut _ as *mut c_void,
            &mut p0u as *mut _ as *mut c_void,
            &mut ratu as *mut _ as *mut c_void,
            &mut tkb as *mut _ as *mut c_void,
            &mut bsz as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `sub` batches and `cand_cap` candidates.
        unsafe { k_cands.launch((sub as u32, 1, 1), (512, 1, 1), &mut args) }.unwrap();
    }

    let k_tc_cands = module.kernel("ds_indexer_scores_bf16_tc_cands").unwrap();
    {
        let mut iqp = d_iq_bf16.handle;
        let mut ikp = d_ik_bf16.handle;
        let mut iwp = d_iw.handle;
        let mut cip = d_cands.handle;
        let mut ccp = d_ccounts.handle;
        let mut scp = d_scores.handle;
        let mut ihu = ih as u32;
        let mut idu = idim as u32;
        let mut ccap = cand_cap as u32;
        let mut ssu = max_comp as u32;
        let mut args: [*mut c_void; 10] = [
            &mut iqp as *mut _ as *mut c_void,
            &mut ikp as *mut _ as *mut c_void,
            &mut iwp as *mut _ as *mut c_void,
            &mut cip as *mut _ as *mut c_void,
            &mut ccp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut ihu as *mut _ as *mut c_void,
            &mut idu as *mut _ as *mut c_void,
            &mut ccap as *mut _ as *mut c_void,
            &mut ssu as *mut _ as *mut c_void,
        ];
        // SAFETY: `d_cands`/`d_ccounts` hold valid indices into `d_ik_bf16`.
        unsafe { k_tc_cands.launch(((cand_cap as u32).div_ceil(64), sub as u32, 1), (256, 1, 1), &mut args) }.unwrap();
    }

    let k_topk = module.kernel("ds_select_topk_compressed_batch").unwrap();
    {
        let mut scp = d_scores.handle;
        let mut cip = d_cands.handle;
        let mut ccp = d_ccounts.handle;
        let mut outp = d_out.handle;
        let mut ssu = max_comp as u32;
        let mut ccap = cand_cap as u32;
        let mut osu = topk as u32;
        let mut p0u = pos0 as u32;
        let mut ratu = ratio as u32;
        let mut tku = topk as u32;
        let mut offu = offset as u32;
        let mut padu = pad_to as u32;
        let mut args: [*mut c_void; 12] = [
            &mut scp as *mut _ as *mut c_void,
            &mut cip as *mut _ as *mut c_void,
            &mut ccp as *mut _ as *mut c_void,
            &mut outp as *mut _ as *mut c_void,
            &mut ssu as *mut _ as *mut c_void,
            &mut ccap as *mut _ as *mut c_void,
            &mut osu as *mut _ as *mut c_void,
            &mut p0u as *mut _ as *mut c_void,
            &mut ratu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut offu as *mut _ as *mut c_void,
            &mut padu as *mut _ as *mut c_void,
        ];
        // SAFETY: `d_out` holds `[sub, topk]` ints.
        unsafe { k_topk.launch((sub as u32, 1, 1), (512, 1, 1), &mut args) }.unwrap();
    }

    let mut out_b = vec![0u8; sub * topk * 4];
    dev.download(&d_out, &mut out_b).unwrap();
    let gpu_out: Vec<i32> = out_b.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
    for b in 0..sub {
        let comp_b = (pos0 + b + 1) / ratio;
        let want_topk =
            deepseek_attn::select_topk_compressed(&cpu_scores_all[b], comp_b, Some(&cpu_cands_all[b]), topk, offset);
        assert_eq!(
            &gpu_out[b * topk..(b + 1) * topk],
            want_topk.as_slice(),
            "batched compact candidate radix top-k mismatch at tok {b}"
        );
    }
}

#[test]
fn gpu_wave5_mxf4_fp8_tc_moe_fp8_b64_bf16_tc_and_flash_mqa_match_cpu_oracle() {
    use dluth_core::{bf16_to_f32, e2m1_to_f32, e4m3_to_f32, e8m0_to_f32, f32_to_bf16, f32_to_e4m3, f32_to_ue8m0_ceil};

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    struct Rng(u64);
    impl Rng {
        fn u32(&mut self) -> u32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn f32(&mut self) -> f32 {
            ((self.u32() & 0xffff) as f32 / 32768.0) - 1.0
        }
    }
    let mut rng = Rng(0x55aa);

    let upload_f32 = |xs: &[f32]| {
        let buf = dev.alloc(xs.len() * 4).unwrap();
        let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u8 = |xs: &[u8]| {
        let buf = dev.alloc(xs.len()).unwrap();
        dev.upload(&buf, xs).unwrap();
        buf
    };
    let upload_u16 = |xs: &[u16]| {
        let buf = dev.alloc(xs.len() * 2).unwrap();
        let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u32 = |xs: &[u32]| {
        let buf = dev.alloc(xs.len() * 4).unwrap();
        let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let upload_u64 = |xs: &[u64]| {
        let buf = dev.alloc(xs.len() * 8).unwrap();
        let bytes: Vec<u8> = xs.iter().flat_map(|v| v.to_le_bytes()).collect();
        dev.upload(&buf, &bytes).unwrap();
        buf
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        dev.download(buf, &mut raw).unwrap();
        raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };

    // 1. Hardware `mxf8f6f4` MXFP4 x FP8 TC routed MoE (`batch=40 > 32` to test multi-pass `toff`, `h=256`, `inter=128`).
    {
        let batch = 40usize;
        let h = 256usize;
        let inter = 128usize;
        let local_e = 6usize;
        let top_k = 2usize;
        let limit = 7.0f32;

        let x_raw: Vec<f32> = (0..batch * h).map(|_| rng.f32() * 0.5).collect();
        let mut x_e4m3 = vec![0u8; batch * h];
        let mut x_scales = vec![0.0f32; batch * (h / 32)];
        let mut x_deq = vec![0.0f32; batch * h];
        for t in 0..batch {
            for b in 0..(h / 32) {
                let sl = &x_raw[t * h + b * 32..t * h + (b + 1) * 32];
                let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                let sc = e8m0_to_f32(f32_to_ue8m0_ceil(amax.max(1e-4) / 448.0));
                x_scales[t * (h / 32) + b] = sc;
                for i in 0..32 {
                    let q = f32_to_e4m3(sl[i] / sc);
                    x_e4m3[t * h + b * 32 + i] = q;
                    x_deq[t * h + b * 32 + i] = e4m3_to_f32(q) * sc;
                }
            }
        }

        // Route expert 0 to all 40 tokens (tests >24 and >32 tile loops!), plus varied expert 1..5.
        let mut chosen_ids = vec![0u32; batch * top_k];
        let mut chosen_wts = vec![0.0f32; batch * top_k];
        for t in 0..batch {
            chosen_ids[t * top_k] = 0;
            chosen_ids[t * top_k + 1] = 1 + (t as u32 % (local_e as u32 - 1));
            chosen_wts[t * top_k] = 0.6;
            chosen_wts[t * top_k + 1] = 0.4;
        }

        let mut w1c_host = Vec::new();
        let mut w1s_host = Vec::new();
        let mut w3c_host = Vec::new();
        let mut w3s_host = Vec::new();
        let mut w2c_host = Vec::new();
        let mut w2s_host = Vec::new();
        for _ in 0..local_e {
            w1c_host.push((0..inter * (h / 2)).map(|_| (rng.u32() & 0xff) as u8).collect::<Vec<_>>());
            w1s_host.push((0..inter * (h / 32)).map(|_| (121 + (rng.u32() % 6)) as u8).collect::<Vec<_>>());
            w3c_host.push((0..inter * (h / 2)).map(|_| (rng.u32() & 0xff) as u8).collect::<Vec<_>>());
            w3s_host.push((0..inter * (h / 32)).map(|_| (121 + (rng.u32() % 6)) as u8).collect::<Vec<_>>());
            w2c_host.push((0..h * (inter / 2)).map(|_| (rng.u32() & 0xff) as u8).collect::<Vec<_>>());
            w2s_host.push((0..h * (inter / 32)).map(|_| (121 + (rng.u32() % 6)) as u8).collect::<Vec<_>>());
        }

        let d_w1c: Vec<_> = w1c_host.iter().map(|v| upload_u8(v)).collect();
        let d_w1s: Vec<_> = w1s_host.iter().map(|v| upload_u8(v)).collect();
        let d_w3c: Vec<_> = w3c_host.iter().map(|v| upload_u8(v)).collect();
        let d_w3s: Vec<_> = w3s_host.iter().map(|v| upload_u8(v)).collect();
        let d_w2c: Vec<_> = w2c_host.iter().map(|v| upload_u8(v)).collect();
        let d_w2s: Vec<_> = w2s_host.iter().map(|v| upload_u8(v)).collect();
        let p_w1c = upload_u64(&d_w1c.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w1s = upload_u64(&d_w1s.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w3c = upload_u64(&d_w3c.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w3s = upload_u64(&d_w3s.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w2c = upload_u64(&d_w2c.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w2s = upload_u64(&d_w2s.iter().map(|b| b.handle).collect::<Vec<_>>());

        let d_xe = upload_u8(&x_e4m3);
        let d_xs = upload_f32(&x_scales);
        let d_ids = upload_u32(&chosen_ids);
        let d_wts = upload_f32(&chosen_wts);
        let d_ge = dev.alloc(batch * top_k * 4).unwrap();
        let d_gs = dev.alloc(batch * top_k * 4).unwrap();
        let d_gc = dev.alloc(batch * top_k * 4).unwrap();
        let d_gsl = dev.alloc(batch * top_k * 4).unwrap();
        let d_gn = dev.alloc(4).unwrap();
        let d_act = dev.alloc(batch * top_k * inter * 4).unwrap();
        let d_ae = dev.alloc(batch * top_k * inter).unwrap();
        let d_as = dev.alloc(batch * top_k * (inter / 32)).unwrap();
        let d_part = dev.alloc(batch * top_k * h * 4).unwrap();
        let d_out = dev.alloc(batch * h * 4).unwrap();

        let mut bu = batch as u32;
        let mut tku = top_k as u32;
        let mut offu = 0u32;
        let mut locu = local_e as u32;
        let mut iu = inter as u32;
        let mut hu = h as u32;
        let mut lim = limit;

        {
            let k = module.kernel("ds_moe_group_tokens_par").unwrap();
            let mut ids = d_ids.handle;
            let mut ge = d_ge.handle;
            let mut gs = d_gs.handle;
            let mut gc = d_gc.handle;
            let mut gsl = d_gsl.handle;
            let mut gn = d_gn.handle;
            let mut args: [*mut c_void; 10] = [
                &mut ids as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `batch * top_k` slots and `local_e <= 512`.
            unsafe { k.launch((1, 1, 1), (512, 1, 1), &mut args) }.unwrap();
        }
        {
            let k = module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_grouped").unwrap();
            let mut c1 = p_w1c.handle;
            let mut s1 = p_w1s.handle;
            let mut c3 = p_w3c.handle;
            let mut s3 = p_w3s.handle;
            let mut xe = d_xe.handle;
            let mut xs = d_xs.handle;
            let mut wts = d_wts.handle;
            let mut ge = d_ge.handle;
            let mut gs = d_gs.handle;
            let mut gc = d_gc.handle;
            let mut gsl = d_gsl.handle;
            let mut gn = d_gn.handle;
            let mut act = d_act.handle;
            let mut args: [*mut c_void; 17] = [
                &mut c1 as *mut _ as *mut c_void,
                &mut s1 as *mut _ as *mut c_void,
                &mut c3 as *mut _ as *mut c_void,
                &mut s3 as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut wts as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut act as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
            ];
            // SAFETY: pointer tables and activation buffers match `[batch, h]` / `[batch, top_k, inter]`.
            unsafe { k.launch((iu.div_ceil(64), locu, 1), (128, 1, 1), &mut args) }.unwrap();
        }
        {
            let k = module.kernel("ds_act_quant_fp8_pack_routed").unwrap();
            let mut act = d_act.handle;
            let mut ids = d_ids.handle;
            let mut ae = d_ae.handle;
            let mut asc = d_as.handle;
            let mut args: [*mut c_void; 8] = [
                &mut act as *mut _ as *mut c_void,
                &mut ids as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
            ];
            // SAFETY: `d_ae`/`d_as` cover `[batch, top_k, inter]` and `[batch, top_k, inter/32]`.
            unsafe { k.launch((iu / 32, tku, bu), (32, 1, 1), &mut args) }.unwrap();
        }
        {
            let k = module.kernel("ds_mxfp4_fp8_tc_down_grouped").unwrap();
            let mut c2 = p_w2c.handle;
            let mut s2 = p_w2s.handle;
            let mut ae = d_ae.handle;
            let mut asc = d_as.handle;
            let mut ge = d_ge.handle;
            let mut gs = d_gs.handle;
            let mut gc = d_gc.handle;
            let mut gsl = d_gsl.handle;
            let mut gn = d_gn.handle;
            let mut part = d_part.handle;
            let mut args: [*mut c_void; 13] = [
                &mut c2 as *mut _ as *mut c_void,
                &mut s2 as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut part as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
            ];
            // SAFETY: `d_part` holds `[batch, top_k, h]`.
            unsafe { k.launch((hu.div_ceil(64), locu, 1), (128, 1, 1), &mut args) }.unwrap();
        }
        {
            let k = module.kernel("ds_moe_sum_partials").unwrap();
            let mut part = d_part.handle;
            let mut ids = d_ids.handle;
            let mut out = d_out.handle;
            let mut args: [*mut c_void; 7] = [
                &mut part as *mut _ as *mut c_void,
                &mut ids as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
            ];
            // SAFETY: `d_out` holds `[batch, h]`.
            unsafe { k.launch((hu.div_ceil(256), bu, 1), (256, 1, 1), &mut args) }.unwrap();
        }

        let gpu_out = download_f32(&d_out, batch * h);
        let mxfp4_dot = |codes: &[u8], scales: &[u8], row: usize, cols: usize, x: &[f32]| -> f32 {
            let mut sum = 0.0f32;
            for b in 0..(cols / 32) {
                let sc = e8m0_to_f32(scales[row * (cols / 32) + b]);
                let mut bs = 0.0f32;
                for i in 0..16 {
                    let byte = codes[row * (cols / 2) + b * 16 + i];
                    bs += e2m1_to_f32(byte & 0xf) * x[b * 32 + i * 2];
                    bs += e2m1_to_f32(byte >> 4) * x[b * 32 + i * 2 + 1];
                }
                sum += bs * sc;
            }
            sum
        };
        let mut worst = 0.0f32;
        for t in 0..batch {
            let mut cpu_tok = vec![0.0f32; h];
            for slot in 0..top_k {
                let e = chosen_ids[t * top_k + slot] as usize;
                let rw = chosen_wts[t * top_k + slot];
                let mut act = vec![0.0f32; inter];
                for (r, slot_act) in act.iter_mut().enumerate() {
                    let g = mxfp4_dot(&w1c_host[e], &w1s_host[e], r, h, &x_deq[t * h..(t + 1) * h]);
                    let u = mxfp4_dot(&w3c_host[e], &w3s_host[e], r, h, &x_deq[t * h..(t + 1) * h]);
                    let gc = g.min(limit);
                    let uc = u.clamp(-limit, limit);
                    *slot_act = (gc / (1.0 + (-gc).exp())) * uc * rw;
                }
                // Quantize `act` identically to `ds_act_quant_fp8_pack_routed`.
                let mut act_q = vec![0.0f32; inter];
                for b in 0..(inter / 32) {
                    let sl = &act[b * 32..(b + 1) * 32];
                    let amax = sl.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
                    let sc = e8m0_to_f32(f32_to_ue8m0_ceil(amax.max(1e-4) / 448.0));
                    for i in 0..32 {
                        act_q[b * 32 + i] = e4m3_to_f32(f32_to_e4m3(sl[i] / sc)) * sc;
                    }
                }
                for (r, out_val) in cpu_tok.iter_mut().enumerate() {
                    *out_val += mxfp4_dot(&w2c_host[e], &w2s_host[e], r, inter, &act_q);
                }
            }
            for r in 0..h {
                worst = worst.max((gpu_out[t * h + r] - cpu_tok[r]).abs());
            }
        }
        assert!(worst < 5e-3, "mxfp4_fp8_tc routed MoE max_diff {worst}");
        for b in d_w1c.into_iter().chain(d_w1s).chain(d_w3c).chain(d_w3s).chain(d_w2c).chain(d_w2s) {
            let _ = dev.free(b);
        }
        for b in [
            p_w1c, p_w1s, p_w3c, p_w3s, p_w2c, p_w2s, d_xe, d_xs, d_ids, d_wts, d_ge, d_gs, d_gc, d_gsl, d_gn, d_act,
            d_ae, d_as, d_part, d_out,
        ] {
            let _ = dev.free(b);
        }
    }

    // 2. 64x64 hardware block-scaled FP8 TC (`ds_fp8_tc_gemm_b64`, `ds_fp8_tc_gate_up_silu_b64`, `ds_grouped_wo_a_fp8_tc_b64`)
    //    + 64x64 BF16 TC (`ds_bf16_tc_gemm_b64`).
    {
        let batch = 80usize;
        let rows = 96usize;
        let cols = 128usize;
        let w1_v: Vec<u8> = (0..rows * cols).map(|_| ((rng.u32() & 0x37) | ((rng.u32() & 1) << 7)) as u8).collect();
        let w1_s: Vec<u8> = (0..(rows / 32) * (cols / 32)).map(|_| (124 + (rng.u32() % 4)) as u8).collect();
        let w3_v: Vec<u8> = (0..rows * cols).map(|_| ((rng.u32() & 0x37) | ((rng.u32() & 1) << 7)) as u8).collect();
        let w3_s: Vec<u8> = (0..(rows / 32) * (cols / 32)).map(|_| (124 + (rng.u32() % 4)) as u8).collect();
        let x_e: Vec<u8> = (0..batch * cols).map(|_| ((rng.u32() & 0x37) | ((rng.u32() & 1) << 7)) as u8).collect();
        let x_s: Vec<f32> = (0..batch * (cols / 32)).map(|_| e8m0_to_f32((124 + (rng.u32() % 4)) as u8)).collect();

        let d_w1v = upload_u8(&w1_v);
        let d_w1s = upload_u8(&w1_s);
        let d_w3v = upload_u8(&w3_v);
        let d_w3s = upload_u8(&w3_s);
        let d_xe = upload_u8(&x_e);
        let d_xs = upload_f32(&x_s);
        let d_out = dev.alloc(batch * rows * 4).unwrap();
        let d_gu = dev.alloc(batch * rows * 4).unwrap();

        let mut ru = rows as u32;
        let mut cu = cols as u32;
        let mut bu = batch as u32;
        let mut acc = 0u32;
        {
            let k = module.kernel("ds_fp8_tc_gemm_b64").unwrap();
            let mut wv = d_w1v.handle;
            let mut ws = d_w1s.handle;
            let mut xe = d_xe.handle;
            let mut xs = d_xs.handle;
            let mut out = d_out.handle;
            let mut args: [*mut c_void; 9] = [
                &mut wv as *mut _ as *mut c_void,
                &mut ws as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut ru as *mut _ as *mut c_void,
                &mut cu as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
                &mut acc as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[rows, cols]` and `[batch, rows]`.
            unsafe { k.launch((ru.div_ceil(64), bu.div_ceil(64), 1), (128, 1, 1), &mut args) }.unwrap();
        }
        let mut lim = 6.0f32;
        {
            let k = module.kernel("ds_fp8_tc_gate_up_silu_b64").unwrap();
            let mut v1 = d_w1v.handle;
            let mut s1 = d_w1s.handle;
            let mut v3 = d_w3v.handle;
            let mut s3 = d_w3s.handle;
            let mut xe = d_xe.handle;
            let mut xs = d_xs.handle;
            let mut out = d_gu.handle;
            let mut args: [*mut c_void; 11] = [
                &mut v1 as *mut _ as *mut c_void,
                &mut s1 as *mut _ as *mut c_void,
                &mut v3 as *mut _ as *mut c_void,
                &mut s3 as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut ru as *mut _ as *mut c_void,
                &mut cu as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[rows, cols]` and `[batch, rows]`.
            unsafe { k.launch((ru.div_ceil(64), bu.div_ceil(64), 1), (128, 1, 1), &mut args) }.unwrap();
        }
        let gpu_fp8 = download_f32(&d_out, batch * rows);
        let gpu_gu = download_f32(&d_gu, batch * rows);

        let mut max_fp8 = 0.0f32;
        let mut max_gu = 0.0f32;
        for t in 0..batch {
            for r in 0..rows {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                for b in 0..(cols / 32) {
                    let sw1 = e8m0_to_f32(w1_s[(r / 32) * (cols / 32) + b]);
                    let sw3 = e8m0_to_f32(w3_s[(r / 32) * (cols / 32) + b]);
                    let sx = x_s[t * (cols / 32) + b];
                    let mut bg = 0.0f32;
                    let mut bu_acc = 0.0f32;
                    for i in 0..32 {
                        let xv = e4m3_to_f32(x_e[t * cols + b * 32 + i]);
                        bg += e4m3_to_f32(w1_v[r * cols + b * 32 + i]) * xv;
                        bu_acc += e4m3_to_f32(w3_v[r * cols + b * 32 + i]) * xv;
                    }
                    g += bg * sw1 * sx;
                    u += bu_acc * sw3 * sx;
                }
                max_fp8 = max_fp8.max((gpu_fp8[t * rows + r] - g).abs());
                let gc = g.min(lim);
                let uc = u.clamp(-lim, lim);
                let want_gu = (gc / (1.0 + (-gc).exp())) * uc;
                max_gu = max_gu.max((gpu_gu[t * rows + r] - want_gu).abs());
            }
        }
        assert!(max_fp8 < 1e-3, "ds_fp8_tc_gemm_b64 max_diff {max_fp8}");
        assert!(max_gu < 2e-3, "ds_fp8_tc_gate_up_silu_b64 max_diff {max_gu}");

        // Grouped wo_a b64 (`o_groups = 2`, `group_in = 64`, `o_lora_rank = 64`, `batch = 80`).
        let og = 2usize;
        let gin = 64usize;
        let olr = 64usize;
        let wo_v: Vec<u8> = (0..og * olr * gin).map(|_| ((rng.u32() & 0x37) | ((rng.u32() & 1) << 7)) as u8).collect();
        let wo_s: Vec<u8> = (0..(og * olr / 32) * (gin / 32)).map(|_| (125 + (rng.u32() % 3)) as u8).collect();
        let d_wov = upload_u8(&wo_v);
        let d_wos = upload_u8(&wo_s);
        let d_womid = dev.alloc(batch * og * olr * 4).unwrap();
        {
            let k = module.kernel("ds_grouped_wo_a_fp8_tc_b64").unwrap();
            let mut xe = d_xe.handle;
            let mut xs = d_xs.handle;
            let mut wv = d_wov.handle;
            let mut ws = d_wos.handle;
            let mut om = d_womid.handle;
            let mut ogu = og as u32;
            let mut ginu = gin as u32;
            let mut olru = olr as u32;
            let mut args: [*mut c_void; 9] = [
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut wv as *mut _ as *mut c_void,
                &mut ws as *mut _ as *mut c_void,
                &mut om as *mut _ as *mut c_void,
                &mut ogu as *mut _ as *mut c_void,
                &mut ginu as *mut _ as *mut c_void,
                &mut olru as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
            ];
            // SAFETY: `d_xe` has `batch * (og * gin) = batch * 128` bytes.
            unsafe { k.launch((olru.div_ceil(64), bu.div_ceil(64), ogu), (128, 1, 1), &mut args) }.unwrap();
        }
        let gpu_wo = download_f32(&d_womid, batch * og * olr);
        let mut max_wo = 0.0f32;
        for t in 0..batch {
            for g_idx in 0..og {
                for r in 0..olr {
                    let mut sum = 0.0f32;
                    for b in 0..(gin / 32) {
                        let sw = e8m0_to_f32(wo_s[((g_idx * olr + r) / 32) * (gin / 32) + b]);
                        let sx = x_s[t * (cols / 32) + g_idx * (gin / 32) + b];
                        let mut bs = 0.0f32;
                        for i in 0..32 {
                            bs += e4m3_to_f32(wo_v[(g_idx * olr + r) * gin + b * 32 + i])
                                * e4m3_to_f32(x_e[t * cols + g_idx * gin + b * 32 + i]);
                        }
                        sum += bs * sw * sx;
                    }
                    max_wo = max_wo.max((gpu_wo[t * (og * olr) + g_idx * olr + r] - sum).abs());
                }
            }
        }
        assert!(max_wo < 1e-3, "ds_grouped_wo_a_fp8_tc_b64 max_diff {max_wo}");

        // BF16 TC 64x64 GEMM (`rows=96, cols=128, batch=80`).
        let w_bf: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(rng.f32())).collect();
        let x_f: Vec<f32> = (0..batch * cols).map(|_| rng.f32()).collect();
        let d_wbf = upload_u16(&w_bf);
        let d_xf = upload_f32(&x_f);
        {
            let k = module.kernel("ds_bf16_tc_gemm_b64").unwrap();
            let mut wp = d_wbf.handle;
            let mut xp = d_xf.handle;
            let mut op = d_out.handle;
            let mut args: [*mut c_void; 7] = [
                &mut wp as *mut _ as *mut c_void,
                &mut xp as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut ru as *mut _ as *mut c_void,
                &mut cu as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
                &mut acc as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[rows, cols]` and `[batch, rows]`.
            unsafe { k.launch((ru.div_ceil(64), bu.div_ceil(64), 1), (128, 1, 1), &mut args) }.unwrap();
        }
        let gpu_bf = download_f32(&d_out, batch * rows);
        let mut max_bf = 0.0f32;
        for t in 0..batch {
            for r in 0..rows {
                let mut sum = 0.0f32;
                for c in 0..cols {
                    sum += bf16_to_f32(w_bf[r * cols + c]) * bf16_to_f32(f32_to_bf16(x_f[t * cols + c]));
                }
                max_bf = max_bf.max((gpu_bf[t * rows + r] - sum).abs());
            }
        }
        assert!(max_bf < 1e-3, "ds_bf16_tc_gemm_b64 max_diff {max_bf}");

        for b in [d_w1v, d_w1s, d_w3v, d_w3s, d_xe, d_xs, d_out, d_gu, d_wov, d_wos, d_womid, d_wbf, d_xf] {
            let _ = dev.free(b);
        }
    }

    // 3. BF16 TC Sparse FlashMQA (`ds_sparse_flash_mqa_tc_d512`) with both `num_splits=1` and `num_splits=4`.
    {
        let batch = 4usize;
        let nh = 16usize;
        let d = 512usize;
        let win = 32usize;
        let bkv_len = 4usize;
        let comp_slots = 48usize;
        let n_slots = 80usize;
        let q: Vec<f32> = (0..batch * nh * d).map(|_| rng.f32() * 0.5).collect();
        let win_kv: Vec<f32> = (0..win * d).map(|_| bf16_to_f32(f32_to_bf16(rng.f32() * 0.5))).collect();
        let batch_kv: Vec<f32> = (0..bkv_len * d).map(|_| bf16_to_f32(f32_to_bf16(rng.f32() * 0.5))).collect();
        let comp_kv: Vec<u16> = (0..comp_slots * d).map(|_| f32_to_bf16(rng.f32() * 0.5)).collect();
        let sink: Vec<f32> = (0..nh).map(|i| -0.5 + i as f32 * 0.1).collect();
        let mut idxs = vec![-1i32; batch * n_slots];
        for t in 0..batch {
            for s in 0..win {
                idxs[t * n_slots + s] = s as i32;
            }
            for s in 0..=t {
                idxs[t * n_slots + win + s] = (win + s) as i32;
            }
            for s in 0..40 {
                idxs[t * n_slots + win + bkv_len + s] = (win + bkv_len + s) as i32;
            }
        }

        let d_q = upload_f32(&q);
        let d_wkv = upload_f32(&win_kv);
        let d_bkv = upload_f32(&batch_kv);
        let d_ckv = upload_u16(&comp_kv);
        let d_sink = upload_f32(&sink);
        let d_idxs = upload_u32(&idxs.iter().map(|&v| v as u32).collect::<Vec<_>>());
        let d_out = dev.alloc(batch * nh * d * 4).unwrap();
        let d_po = dev.alloc(batch * 4 * nh * d * 4).unwrap();
        let d_pm = dev.alloc(batch * 4 * nh * 4).unwrap();
        let d_pl = dev.alloc(batch * 4 * nh * 4).unwrap();

        let inv_sd = (d as f32).powf(-0.5);
        let mut cpu_out = vec![0.0f32; batch * nh * d];
        for t in 0..batch {
            for h_idx in 0..nh {
                let mut scores = Vec::new();
                let mut vecs: Vec<Vec<f32>> = Vec::new();
                for s in 0..n_slots {
                    let slot = idxs[t * n_slots + s];
                    if slot < 0 {
                        continue;
                    }
                    let us = slot as usize;
                    let kv: Vec<f32> = if us < win {
                        win_kv[us * d..(us + 1) * d].to_vec()
                    } else if us < win + bkv_len {
                        batch_kv[(us - win) * d..(us - win + 1) * d].to_vec()
                    } else {
                        let cs = us - win - bkv_len;
                        comp_kv[cs * d..(cs + 1) * d].iter().map(|&u| bf16_to_f32(u)).collect()
                    };
                    let dot: f32 =
                        q[(t * nh + h_idx) * d..(t * nh + h_idx + 1) * d].iter().zip(&kv).map(|(a, b)| a * b).sum();
                    scores.push(dot * inv_sd);
                    vecs.push(kv);
                }
                let m = scores.iter().copied().fold(sink[h_idx], f32::max);
                let mut l = (sink[h_idx] - m).exp();
                let mut acc = vec![0.0f32; d];
                for (sc, kv) in scores.iter().zip(&vecs) {
                    let w = (sc - m).exp();
                    l += w;
                    for i in 0..d {
                        acc[i] += w * kv[i];
                    }
                }
                for i in 0..d {
                    cpu_out[(t * nh + h_idx) * d + i] = acc[i] / l;
                }
            }
        }

        for num_splits in [1u32, 4u32] {
            let k = module.kernel("ds_sparse_flash_mqa_tc_d512").unwrap();
            let mut qp = d_q.handle;
            let mut wp = d_wkv.handle;
            let mut bp = d_bkv.handle;
            let mut cp = d_ckv.handle;
            let mut sp = d_sink.handle;
            let mut ip = d_idxs.handle;
            let mut op = d_out.handle;
            let mut pop = d_po.handle;
            let mut pmp = d_pm.handle;
            let mut plp = d_pl.handle;
            let mut nhu = nh as u32;
            let mut winu = win as u32;
            let mut bkvu = bkv_len as u32;
            let mut strideu = n_slots as u32;
            let mut nsu = n_slots as u32;
            let mut nsp = num_splits;
            let mut isd = inv_sd;
            let mut args: [*mut c_void; 17] = [
                &mut qp as *mut _ as *mut c_void,
                &mut wp as *mut _ as *mut c_void,
                &mut bp as *mut _ as *mut c_void,
                &mut cp as *mut _ as *mut c_void,
                &mut sp as *mut _ as *mut c_void,
                &mut ip as *mut _ as *mut c_void,
                &mut op as *mut _ as *mut c_void,
                &mut pop as *mut _ as *mut c_void,
                &mut pmp as *mut _ as *mut c_void,
                &mut plp as *mut _ as *mut c_void,
                &mut nhu as *mut _ as *mut c_void,
                &mut winu as *mut _ as *mut c_void,
                &mut bkvu as *mut _ as *mut c_void,
                &mut strideu as *mut _ as *mut c_void,
                &mut nsu as *mut _ as *mut c_void,
                &mut nsp as *mut _ as *mut c_void,
                &mut isd as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[batch, nh, 512]` and `num_splits <= 4`.
            unsafe { k.launch((1, num_splits, batch as u32), (128, 1, 1), &mut args) }.unwrap();
            if num_splits > 1 {
                let kc = module.kernel("ds_sparse_attn_combine_batch").unwrap();
                let mut du = d as u32;
                let mut cargs: [*mut c_void; 8] = [
                    &mut pop as *mut _ as *mut c_void,
                    &mut pmp as *mut _ as *mut c_void,
                    &mut plp as *mut _ as *mut c_void,
                    &mut sp as *mut _ as *mut c_void,
                    &mut op as *mut _ as *mut c_void,
                    &mut nhu as *mut _ as *mut c_void,
                    &mut du as *mut _ as *mut c_void,
                    &mut nsp as *mut _ as *mut c_void,
                ];
                // SAFETY: `partial_{o,m,l}` hold `[batch, num_splits, nh]` entries.
                unsafe { kc.launch((nhu, batch as u32, 1), (128, 1, 1), &mut cargs) }.unwrap();
            }
            let gpu_attn = download_f32(&d_out, batch * nh * d);
            let max_d = gpu_attn.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_d < 5e-4, "ds_sparse_flash_mqa_tc_d512 splits={num_splits} max_diff {max_d}");
        }

        for b in [d_q, d_wkv, d_bkv, d_ckv, d_sink, d_idxs, d_out, d_po, d_pm, d_pl] {
            let _ = dev.free(b);
        }
    }
}

/// Verifies Wave 6 prefill acceleration kernels against CPU/Wave-5 oracles:
/// 1. `ds_hc_mixes_proj_batch` + `ds_hc_mixes_sinkhorn_batch` (multi-16 token tiles + tail),
/// 2. `ds_moe_build_tiles_32_64` + `ds_mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack` (fused in-warp
///    UE8M0 FP8 pack) + `ds_zero_f32` + `ds_mxfp4_fp8_tc_down_smem_64x64_atomic` across multi-tile
///    hot experts (`cnt > 64`),
/// 3. `ds_sparse_flash_mqa_tc_d512_24h` (`n_heads = 24`, single-KV-load 8-warp FlashMQA),
/// 4. `ds_f32_to_bf16_vec` + `ds_bf16_to_f32_vec` round-trip.
#[test]
fn wave6_smem_moe_hc_proj_flash_mqa_24h_and_bf16_vec_match_oracle() {
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    let upload = |bytes: &[u8]| {
        let b = dev.alloc(bytes.len().max(4)).unwrap();
        dev.upload(&b, bytes).unwrap();
        b
    };
    let upload_f32 = |v: &[f32]| {
        // SAFETY: `f32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        upload(bytes)
    };
    let upload_u32 = |v: &[u32]| {
        // SAFETY: `u32` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        upload(bytes)
    };
    let upload_u64 = |v: &[u64]| {
        // SAFETY: `u64` has no padding bytes.
        let bytes = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
        upload(bytes)
    };
    let download_f32 = |buf: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut out = vec![0.0f32; n];
        // SAFETY: `f32` slice is uniquely borrowed.
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        dev.download(buf, bytes).unwrap();
        out
    };
    let mut rng = 0x51a7_2048_u64;
    let mut next_f32 = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    };

    // --- 1. `ds_hc_mixes_proj_batch` + `ds_hc_mixes_sinkhorn_batch` vs `ds_hc_mixes_proj` ---
    {
        let (hc, h, batch) = (4usize, 256usize, 40usize);
        let mix_hc = (2 + hc) * hc;
        let hc_dim = hc * h;
        let streams: Vec<f32> = (0..batch * hc_dim).map(|_| next_f32(0.5)).collect();
        let hc_fn: Vec<f32> = (0..mix_hc * hc_dim).map(|_| next_f32(0.05)).collect();
        let hc_base: Vec<f32> = (0..mix_hc).map(|_| next_f32(0.2)).collect();
        let d_s = upload_f32(&streams);
        let d_fn = upload_f32(&hc_fn);
        let d_base = upload_f32(&hc_base);
        let d_m_ref = dev.alloc(batch * mix_hc * 4).unwrap();
        let d_r_ref = dev.alloc(batch * 4).unwrap();
        let d_m_new = dev.alloc(batch * mix_hc * 4).unwrap();
        let d_r_new = dev.alloc(batch * 4).unwrap();
        let d_pre_ref = dev.alloc(batch * hc * 4).unwrap();
        let d_post_ref = dev.alloc(batch * hc * 4).unwrap();
        let d_comb_ref = dev.alloc(batch * hc * hc * 4).unwrap();
        let d_pre_new = dev.alloc(batch * hc * 4).unwrap();
        let d_post_new = dev.alloc(batch * hc * 4).unwrap();
        let d_comb_new = dev.alloc(batch * hc * hc * 4).unwrap();

        let mut sp = d_s.handle;
        let mut fp = d_fn.handle;
        let mut mrp = d_m_ref.handle;
        let mut rrp = d_r_ref.handle;
        let mut mnp = d_m_new.handle;
        let mut rnp = d_r_new.handle;
        let mut hcu = hc as u32;
        let mut hu = h as u32;
        let mut bu = batch as u32;
        let mut eps = 1e-6f32;
        let mut args_ref: [*mut c_void; 8] = [
            &mut sp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut mrp as *mut _ as *mut c_void,
            &mut rrp as *mut _ as *mut c_void,
            &mut hcu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        let mut args_new: [*mut c_void; 8] = [
            &mut sp as *mut _ as *mut c_void,
            &mut fp as *mut _ as *mut c_void,
            &mut mnp as *mut _ as *mut c_void,
            &mut rnp as *mut _ as *mut c_void,
            &mut hcu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut eps as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[batch, hc, h]` and `[batch, mix_hc]`.
        unsafe {
            module.kernel("ds_hc_mixes_proj").unwrap().launch(((mix_hc + 1) as u32, 1, 1), (256, 1, 1), &mut args_ref)
        }
        .unwrap();
        // SAFETY: buffers sized for `[batch, hc, h]` and `[batch, mix_hc]`.
        unsafe {
            module.kernel("ds_hc_mixes_proj_batch").unwrap().launch((bu.div_ceil(16), 1, 1), (256, 1, 1), &mut args_new)
        }
        .unwrap();

        let mut bp = d_base.handle;
        let mut s0 = 0.7f32;
        let mut s1 = 0.8f32;
        let mut s2 = 0.9f32;
        let mut pr_ref = d_pre_ref.handle;
        let mut po_ref = d_post_ref.handle;
        let mut cb_ref = d_comb_ref.handle;
        let mut pr_new = d_pre_new.handle;
        let mut po_new = d_post_new.handle;
        let mut cb_new = d_comb_new.handle;
        let mut iters = 20u32;
        let mut heps = 1e-6f32;
        let mut sargs_ref: [*mut c_void; 12] = [
            &mut rrp as *mut _ as *mut c_void,
            &mut mrp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut pr_ref as *mut _ as *mut c_void,
            &mut po_ref as *mut _ as *mut c_void,
            &mut cb_ref as *mut _ as *mut c_void,
            &mut hcu as *mut _ as *mut c_void,
            &mut iters as *mut _ as *mut c_void,
            &mut heps as *mut _ as *mut c_void,
        ];
        let mut sargs_new: [*mut c_void; 13] = [
            &mut rnp as *mut _ as *mut c_void,
            &mut mnp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut s0 as *mut _ as *mut c_void,
            &mut s1 as *mut _ as *mut c_void,
            &mut s2 as *mut _ as *mut c_void,
            &mut pr_new as *mut _ as *mut c_void,
            &mut po_new as *mut _ as *mut c_void,
            &mut cb_new as *mut _ as *mut c_void,
            &mut hcu as *mut _ as *mut c_void,
            &mut iters as *mut _ as *mut c_void,
            &mut heps as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
        ];
        // SAFETY: Sinkhorn buffers hold `batch` tokens.
        unsafe { module.kernel("ds_hc_mixes_sinkhorn").unwrap().launch((1, 1, 1), (bu, 1, 1), &mut sargs_ref) }
            .unwrap();
        // SAFETY: Sinkhorn buffers hold `batch` tokens.
        unsafe {
            module.kernel("ds_hc_mixes_sinkhorn_batch").unwrap().launch(
                (bu.div_ceil(256), 1, 1),
                (256, 1, 1),
                &mut sargs_new,
            )
        }
        .unwrap();

        let mix_diff = download_f32(&d_m_ref, batch * mix_hc)
            .iter()
            .zip(download_f32(&d_m_new, batch * mix_hc))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let comb_diff = download_f32(&d_comb_ref, batch * hc * hc)
            .iter()
            .zip(download_f32(&d_comb_new, batch * hc * hc))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(mix_diff < 1e-4, "ds_hc_mixes_proj_batch mix max_diff {mix_diff}");
        assert!(comb_diff < 1e-5, "ds_hc_mixes_sinkhorn_batch comb max_diff {comb_diff}");
        for b in [
            d_s, d_fn, d_base, d_m_ref, d_r_ref, d_m_new, d_r_new, d_pre_ref, d_post_ref, d_comb_ref, d_pre_new,
            d_post_new, d_comb_new,
        ] {
            let _ = dev.free(b);
        }
    }

    // --- 2. Wave 6 SMEM `32x64` fused-FP8-pack + `64x64` atomic MoE vs Wave 5 grouped oracle ---
    {
        let (batch, h, inter, local_e, top_k) = (100usize, 256usize, 128usize, 4usize, 2usize);
        let x: Vec<f32> = (0..batch * h).map(|_| next_f32(1.0)).collect();
        let mut chosen_ids = vec![0u32; batch * top_k];
        let mut chosen_wts = vec![0.0f32; batch * top_k];
        // Route >70 tokens to expert 0 (multi-tile > 64) and remaining across experts 1..3.
        for t in 0..batch {
            let e0 = if t < 75 { 0u32 } else { ((t % 3) + 1) as u32 };
            let e1 = ((t + 1) % local_e) as u32;
            chosen_ids[t * top_k] = e0;
            chosen_ids[t * top_k + 1] = if e1 == e0 { (e0 + 1) % local_e as u32 } else { e1 };
            chosen_wts[t * top_k] = 0.65;
            chosen_wts[t * top_k + 1] = 0.35;
        }
        let mut mrng = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rand_mxfp4 = |rows: usize, cols: usize| -> (Vec<u8>, Vec<u8>) {
            let mut codes = vec![0u8; rows * (cols / 2)];
            let mut scales = vec![0u8; rows * (cols / 32)];
            for c in &mut codes {
                mrng = mrng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *c = (mrng >> 56) as u8;
            }
            for s in &mut scales {
                mrng = mrng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *s = 123u8 + ((mrng >> 61) as u8);
            }
            (codes, scales)
        };
        let mut d_w1c = Vec::new();
        let mut d_w1s = Vec::new();
        let mut d_w3c = Vec::new();
        let mut d_w3s = Vec::new();
        let mut d_w2c = Vec::new();
        let mut d_w2s = Vec::new();
        for _ in 0..local_e {
            let (c1, s1) = rand_mxfp4(inter, h);
            let (c3, s3) = rand_mxfp4(inter, h);
            let (c2, s2) = rand_mxfp4(h, inter);
            d_w1c.push(upload(&c1));
            d_w1s.push(upload(&s1));
            d_w3c.push(upload(&c3));
            d_w3s.push(upload(&s3));
            d_w2c.push(upload(&c2));
            d_w2s.push(upload(&s2));
        }
        let p_w1c = upload_u64(&d_w1c.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w1s = upload_u64(&d_w1s.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w3c = upload_u64(&d_w3c.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w3s = upload_u64(&d_w3s.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w2c = upload_u64(&d_w2c.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p_w2s = upload_u64(&d_w2s.iter().map(|b| b.handle).collect::<Vec<_>>());

        let d_x = upload_f32(&x);
        let d_xe = dev.alloc(batch * h).unwrap();
        let d_xs = dev.alloc(batch * (h / 32) * 4).unwrap();
        let d_ids = upload_u32(&chosen_ids);
        let d_wts = upload_f32(&chosen_wts);
        let d_ge = dev.alloc(batch * top_k * 4).unwrap();
        let d_gs = dev.alloc(batch * top_k * 4).unwrap();
        let d_gc = dev.alloc(batch * top_k * 4).unwrap();
        let d_gsl = dev.alloc(batch * top_k * 4).unwrap();
        let d_gn = dev.alloc(4).unwrap();
        let max_t32 = local_e + (batch * top_k) / 32 + 1;
        let max_t64 = local_e + (batch * top_k) / 64 + 1;
        let d_t32e = dev.alloc(max_t32 * 4).unwrap();
        let d_t32s = dev.alloc(max_t32 * 4).unwrap();
        let d_t32c = dev.alloc(max_t32 * 4).unwrap();
        let d_t32n = dev.alloc(4).unwrap();
        let d_t64e = dev.alloc(max_t64 * 4).unwrap();
        let d_t64s = dev.alloc(max_t64 * 4).unwrap();
        let d_t64c = dev.alloc(max_t64 * 4).unwrap();
        let d_t64n = dev.alloc(4).unwrap();
        let d_act = dev.alloc(batch * top_k * inter * 4).unwrap();
        let d_ae_ref = dev.alloc(batch * top_k * inter).unwrap();
        let d_as_ref = dev.alloc(batch * top_k * (inter / 32)).unwrap();
        let d_ae_new = dev.alloc(batch * top_k * inter).unwrap();
        let d_as_new = dev.alloc(batch * top_k * (inter / 32)).unwrap();
        let d_part = dev.alloc(batch * top_k * h * 4).unwrap();
        let d_out_ref = dev.alloc(batch * h * 4).unwrap();
        let d_out_new = dev.alloc(batch * h * 4).unwrap();

        let mut bu = batch as u32;
        let mut hu = h as u32;
        let mut iu = inter as u32;
        let mut tku = top_k as u32;
        let mut offu = 0u32;
        let mut locu = local_e as u32;
        let mut lim = 10.0f32;
        {
            let mut xp = d_x.handle;
            let mut xe = d_xe.handle;
            let mut xs = d_xs.handle;
            let mut f0 = 0u64;
            let mut tot = (batch * h) as u32;
            let mut args: [*mut c_void; 5] = [
                &mut xp as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut f0 as *mut _ as *mut c_void,
                &mut tot as *mut _ as *mut c_void,
            ];
            // SAFETY: `d_x`/`d_xe`/`d_xs` cover `batch * h` elements.
            unsafe { module.kernel("ds_act_quant_fp8_pack").unwrap().launch((tot / 32, 1, 1), (32, 1, 1), &mut args) }
                .unwrap();
        }
        {
            let mut ids = d_ids.handle;
            let mut ge = d_ge.handle;
            let mut gs = d_gs.handle;
            let mut gc = d_gc.handle;
            let mut gsl = d_gsl.handle;
            let mut gn = d_gn.handle;
            let mut args: [*mut c_void; 10] = [
                &mut ids as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
            ];
            // SAFETY: group arrays hold `batch * top_k` u32s.
            unsafe { module.kernel("ds_moe_group_tokens_par").unwrap().launch((1, 1, 1), (512, 1, 1), &mut args) }
                .unwrap();
        }
        // Reference Wave 5 path:
        {
            let mut c1 = p_w1c.handle;
            let mut s1 = p_w1s.handle;
            let mut c3 = p_w3c.handle;
            let mut s3 = p_w3s.handle;
            let mut xe = d_xe.handle;
            let mut xs = d_xs.handle;
            let mut wts = d_wts.handle;
            let mut ge = d_ge.handle;
            let mut gs = d_gs.handle;
            let mut gc = d_gc.handle;
            let mut gsl = d_gsl.handle;
            let mut gn = d_gn.handle;
            let mut act = d_act.handle;
            let mut args: [*mut c_void; 17] = [
                &mut c1 as *mut _ as *mut c_void,
                &mut s1 as *mut _ as *mut c_void,
                &mut c3 as *mut _ as *mut c_void,
                &mut s3 as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut wts as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut act as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
            ];
            // SAFETY: reference Wave 5 grouped TC gate+up+SwiGLU.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_grouped").unwrap().launch(
                    (iu / 64, locu, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            .unwrap();
            let mut ids = d_ids.handle;
            let mut ae = d_ae_ref.handle;
            let mut asc = d_as_ref.handle;
            let mut qargs: [*mut c_void; 8] = [
                &mut act as *mut _ as *mut c_void,
                &mut ids as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
            ];
            // SAFETY: packs active `moe_act` slots into FP8 E4M3 + UE8M0 bytes.
            unsafe {
                module.kernel("ds_act_quant_fp8_pack_routed").unwrap().launch(
                    (iu / 32, tku, bu),
                    (32, 1, 1),
                    &mut qargs,
                )
            }
            .unwrap();
            let mut c2 = p_w2c.handle;
            let mut s2 = p_w2s.handle;
            let mut part = d_part.handle;
            let mut dargs: [*mut c_void; 13] = [
                &mut c2 as *mut _ as *mut c_void,
                &mut s2 as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut part as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
            ];
            // SAFETY: reference Wave 5 grouped TC down-projection.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_down_grouped").unwrap().launch(
                    (hu / 64, locu, 1),
                    (128, 1, 1),
                    &mut dargs,
                )
            }
            .unwrap();
            let mut out = d_out_ref.handle;
            let mut sargs: [*mut c_void; 7] = [
                &mut part as *mut _ as *mut c_void,
                &mut ids as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
            ];
            // SAFETY: sums `[batch, top_k, h]` partials into `d_out_ref`.
            unsafe {
                module.kernel("ds_moe_sum_partials").unwrap().launch((hu.div_ceil(256), bu, 1), (256, 1, 1), &mut sargs)
            }
            .unwrap();
        }
        // Wave 6 SMEM path (tiles + fused FP8 pack + zero + atomic down):
        {
            let mut ge = d_ge.handle;
            let mut gs = d_gs.handle;
            let mut gc = d_gc.handle;
            let mut gn = d_gn.handle;
            let mut t32e = d_t32e.handle;
            let mut t32s = d_t32s.handle;
            let mut t32c = d_t32c.handle;
            let mut t32n = d_t32n.handle;
            let mut t64e = d_t64e.handle;
            let mut t64s = d_t64s.handle;
            let mut t64c = d_t64c.handle;
            let mut t64n = d_t64n.handle;
            let mut bargs: [*mut c_void; 12] = [
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut t32e as *mut _ as *mut c_void,
                &mut t32s as *mut _ as *mut c_void,
                &mut t32c as *mut _ as *mut c_void,
                &mut t32n as *mut _ as *mut c_void,
                &mut t64e as *mut _ as *mut c_void,
                &mut t64s as *mut _ as *mut c_void,
                &mut t64c as *mut _ as *mut c_void,
                &mut t64n as *mut _ as *mut c_void,
            ];
            // SAFETY: tile buffers sized for `max_t32` and `max_t64`.
            unsafe { module.kernel("ds_moe_build_tiles_32_64").unwrap().launch((1, 1, 1), (1, 1, 1), &mut bargs) }
                .unwrap();

            let mut c1 = p_w1c.handle;
            let mut s1 = p_w1s.handle;
            let mut c3 = p_w3c.handle;
            let mut s3 = p_w3s.handle;
            let mut xe = d_xe.handle;
            let mut xs = d_xs.handle;
            let mut wts = d_wts.handle;
            let mut gsl = d_gsl.handle;
            let mut ae = d_ae_new.handle;
            let mut asc = d_as_new.handle;
            let mut gargs: [*mut c_void; 18] = [
                &mut c1 as *mut _ as *mut c_void,
                &mut s1 as *mut _ as *mut c_void,
                &mut c3 as *mut _ as *mut c_void,
                &mut s3 as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut wts as *mut _ as *mut c_void,
                &mut t32e as *mut _ as *mut c_void,
                &mut t32s as *mut _ as *mut c_void,
                &mut t32c as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut t32n as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
            ];
            // SAFETY: Wave 6 SMEM `32x64` fused FP8 pack gate+up+SwiGLU.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack").unwrap().launch(
                    (iu / 64, max_t32 as u32, 1),
                    (128, 1, 1),
                    &mut gargs,
                )
            }
            .unwrap();

            let mut out = d_out_new.handle;
            let mut tot = (batch * h) as u32;
            let mut zargs: [*mut c_void; 2] = [&mut out as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void];
            // SAFETY: zeroes `d_out_new` (`batch * h` f32s).
            unsafe {
                module.kernel("ds_zero_f32").unwrap().launch((tot.div_ceil(1024), 1, 1), (256, 1, 1), &mut zargs)
            }
            .unwrap();

            let mut c2 = p_w2c.handle;
            let mut s2 = p_w2s.handle;
            let mut dargs: [*mut c_void; 13] = [
                &mut c2 as *mut _ as *mut c_void,
                &mut s2 as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut t64e as *mut _ as *mut c_void,
                &mut t64s as *mut _ as *mut c_void,
                &mut t64c as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut t64n as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
            ];
            // SAFETY: Wave 6 SMEM `64x64` atomic down-projection into zeroed `d_out_new`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_down_smem_64x64_atomic").unwrap().launch(
                    (hu / 64, max_t64 as u32, 1),
                    (128, 1, 1),
                    &mut dargs,
                )
            }
            .unwrap();
        }

        let ref_out = download_f32(&d_out_ref, batch * h);
        let new_out = download_f32(&d_out_new, batch * h);
        let moe_diff = ref_out.iter().zip(&new_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(moe_diff < 1e-4, "wave6 SMEM fused-pack + atomic MoE max_diff {moe_diff}");

        for b in d_w1c.into_iter().chain(d_w1s).chain(d_w3c).chain(d_w3s).chain(d_w2c).chain(d_w2s) {
            let _ = dev.free(b);
        }
        for b in [
            p_w1c, p_w1s, p_w3c, p_w3s, p_w2c, p_w2s, d_x, d_xe, d_xs, d_ids, d_wts, d_ge, d_gs, d_gc, d_gsl, d_gn,
            d_t32e, d_t32s, d_t32c, d_t32n, d_t64e, d_t64s, d_t64c, d_t64n, d_act, d_ae_ref, d_as_ref, d_ae_new,
            d_as_new, d_part, d_out_ref, d_out_new,
        ] {
            let _ = dev.free(b);
        }
    }

    // --- 3. `ds_sparse_flash_mqa_tc_d512_24h` vs `ds_sparse_flash_mqa_tc_d512` ---
    {
        let (batch, nh, d, win, bkv_len, comp_n, n_slots) =
            (4usize, 24usize, 512usize, 16usize, 4usize, 32usize, 48usize);
        let q: Vec<f32> = (0..batch * nh * d).map(|_| next_f32(0.5)).collect();
        let wkv: Vec<f32> =
            (0..win * d).map(|_| dluth_core::bf16_to_f32(dluth_core::f32_to_bf16(next_f32(0.5)))).collect();
        let bkv: Vec<f32> =
            (0..bkv_len * d).map(|_| dluth_core::bf16_to_f32(dluth_core::f32_to_bf16(next_f32(0.5)))).collect();
        let ckv: Vec<u16> = (0..comp_n * d).map(|_| dluth_core::f32_to_bf16(next_f32(0.5))).collect();
        let sink: Vec<f32> = (0..nh).map(|_| next_f32(0.2)).collect();
        let mut idxs = vec![-1i32; batch * n_slots];
        for t in 0..batch {
            for s in 0..win {
                idxs[t * n_slots + s] = s as i32;
            }
            for s in 0..=t {
                idxs[t * n_slots + win + s] = (win + s) as i32;
            }
            for s in 0..24 {
                idxs[t * n_slots + win + bkv_len + s] = (win + bkv_len + ((s + t * 3) % comp_n)) as i32;
            }
        }
        let d_q = upload_f32(&q);
        let d_wkv = upload_f32(&wkv);
        let d_bkv = upload_f32(&bkv);
        // SAFETY: `u16` has no padding bytes.
        let ckv_bytes = unsafe { std::slice::from_raw_parts(ckv.as_ptr() as *const u8, ckv.len() * 2) };
        let d_ckv = upload(ckv_bytes);
        let d_sink = upload_f32(&sink);
        // SAFETY: `i32` has no padding bytes.
        let idx_bytes = unsafe { std::slice::from_raw_parts(idxs.as_ptr() as *const u8, idxs.len() * 4) };
        let d_idxs = upload(idx_bytes);
        let d_out16 = dev.alloc(batch * nh * d * 4).unwrap();
        let d_out24 = dev.alloc(batch * nh * d * 4).unwrap();
        let d_dummy = dev.alloc(64).unwrap();

        let mut qp = d_q.handle;
        let mut wp = d_wkv.handle;
        let mut bp = d_bkv.handle;
        let mut cp = d_ckv.handle;
        let mut sp = d_sink.handle;
        let mut ip = d_idxs.handle;
        let mut o16 = d_out16.handle;
        let mut o24 = d_out24.handle;
        let mut dm = d_dummy.handle;
        let mut nhu = nh as u32;
        let mut winu = win as u32;
        let mut bkvu = bkv_len as u32;
        let mut strideu = n_slots as u32;
        let mut nsu = n_slots as u32;
        let mut nsp = 1u32;
        let mut isd = (d as f32).powf(-0.5);
        let mut args16: [*mut c_void; 17] = [
            &mut qp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut o16 as *mut _ as *mut c_void,
            &mut dm as *mut _ as *mut c_void,
            &mut dm as *mut _ as *mut c_void,
            &mut dm as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut winu as *mut _ as *mut c_void,
            &mut bkvu as *mut _ as *mut c_void,
            &mut strideu as *mut _ as *mut c_void,
            &mut nsu as *mut _ as *mut c_void,
            &mut nsp as *mut _ as *mut c_void,
            &mut isd as *mut _ as *mut c_void,
        ];
        let mut args24: [*mut c_void; 13] = [
            &mut qp as *mut _ as *mut c_void,
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut ip as *mut _ as *mut c_void,
            &mut o24 as *mut _ as *mut c_void,
            &mut nhu as *mut _ as *mut c_void,
            &mut winu as *mut _ as *mut c_void,
            &mut bkvu as *mut _ as *mut c_void,
            &mut strideu as *mut _ as *mut c_void,
            &mut nsu as *mut _ as *mut c_void,
            &mut isd as *mut _ as *mut c_void,
        ];
        // SAFETY: `q`/`out` sized for `[batch, 24, 512]`.
        unsafe {
            module.kernel("ds_sparse_flash_mqa_tc_d512").unwrap().launch(
                (nhu.div_ceil(16), 1, batch as u32),
                (128, 1, 1),
                &mut args16,
            )
        }
        .unwrap();
        // SAFETY: `q`/`out` sized for `[batch, 24, 512]`.
        unsafe {
            module.kernel("ds_sparse_flash_mqa_tc_d512_24h").unwrap().launch(
                (1, 1, batch as u32),
                (256, 1, 1),
                &mut args24,
            )
        }
        .unwrap();
        let diff24 = download_f32(&d_out16, batch * nh * d)
            .iter()
            .zip(download_f32(&d_out24, batch * nh * d))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(diff24 < 1e-5, "ds_sparse_flash_mqa_tc_d512_24h max_diff {diff24}");

        // --- 4. `ds_f32_to_bf16_vec` + `ds_bf16_to_f32_vec` round-trip ---
        let n_vec = 4099usize;
        let v_in: Vec<f32> = (0..n_vec).map(|_| next_f32(10.0)).collect();
        let d_vin = upload_f32(&v_in);
        let d_bf16 = dev.alloc(n_vec * 2).unwrap();
        let d_vout = dev.alloc(n_vec * 4).unwrap();
        let mut p_in = d_vin.handle;
        let mut p_bf = d_bf16.handle;
        let mut p_out = d_vout.handle;
        let mut nu = n_vec as u32;
        let mut a1: [*mut c_void; 3] =
            [&mut p_in as *mut _ as *mut c_void, &mut p_bf as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
        let mut a2: [*mut c_void; 3] =
            [&mut p_bf as *mut _ as *mut c_void, &mut p_out as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
        // SAFETY: buffers hold `n_vec` f32/u16 elements.
        unsafe { module.kernel("ds_f32_to_bf16_vec").unwrap().launch((nu.div_ceil(1024), 1, 1), (256, 1, 1), &mut a1) }
            .unwrap();
        // SAFETY: buffers hold `n_vec` u16/f32 elements.
        unsafe { module.kernel("ds_bf16_to_f32_vec").unwrap().launch((nu.div_ceil(1024), 1, 1), (256, 1, 1), &mut a2) }
            .unwrap();
        let v_out = download_f32(&d_vout, n_vec);
        for (i, (&got, &src)) in v_out.iter().zip(&v_in).enumerate() {
            let want = dluth_model::comm::bf16_to_f32(dluth_model::comm::f32_to_bf16_rne(src));
            assert_eq!(got.to_bits(), want.to_bits(), "bf16 vec round-trip mismatch at {i}");
        }

        for b in [d_q, d_wkv, d_bkv, d_ckv, d_sink, d_idxs, d_out16, d_out24, d_dummy, d_vin, d_bf16, d_vout] {
            let _ = dev.free(b);
        }
    }
}

/// Verifies Wave 8 `B<=8` coalesced K=256 MXFP4 routed MoE kernels
/// (`ds_mxfp4_fp8_tc_gate_up_silu_pack_b8` + `ds_mxfp4_fp8_tc_down_b8`) match the existing
/// `ds_mxfp4_fp8_tc_gate_up_silu_grouped` + `ds_act_quant_fp8_pack_routed` + `ds_mxfp4_fp8_tc_down_grouped`
/// reference path at `h=512, inter=256, batch=6, top_k=4`.
#[test]
fn wave8_b8_mxfp4_moe_matches_grouped_oracle() {
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    let (h, inter, batch, top_k, n_exp) = (512usize, 256usize, 6usize, 4usize, 6usize);
    let mut rng = 0x8888_4141_u64;
    let mut next_u32 = || -> u32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 32) as u32
    };
    let upload = |bytes: &[u8]| {
        let b = dev.alloc(bytes.len().max(4)).unwrap();
        dev.upload(&b, bytes).unwrap();
        b
    };
    let upload_f32 = |v: &[f32]| {
        // SAFETY: `f32` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };
    let upload_u32 = |v: &[u32]| {
        // SAFETY: `u32` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };
    let upload_u64 = |v: &[u64]| {
        // SAFETY: `u64` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };

    let mut w1c_b = Vec::new();
    let mut w1s_b = Vec::new();
    let mut w3c_b = Vec::new();
    let mut w3s_b = Vec::new();
    let mut w2c_b = Vec::new();
    let mut w2s_b = Vec::new();
    for _ in 0..n_exp {
        let mk_codes =
            |n: usize, next: &mut dyn FnMut() -> u32| -> Vec<u8> { (0..n).map(|_| (next() & 0xff) as u8).collect() };
        let mk_scales =
            |n: usize, next: &mut dyn FnMut() -> u32| -> Vec<u8> { (0..n).map(|_| 124 + (next() % 4) as u8).collect() };
        w1c_b.push(upload(&mk_codes(inter * h / 2, &mut next_u32)));
        w1s_b.push(upload(&mk_scales(inter * h / 32, &mut next_u32)));
        w3c_b.push(upload(&mk_codes(inter * h / 2, &mut next_u32)));
        w3s_b.push(upload(&mk_scales(inter * h / 32, &mut next_u32)));
        w2c_b.push(upload(&mk_codes(h * inter / 2, &mut next_u32)));
        w2s_b.push(upload(&mk_scales(h * inter / 32, &mut next_u32)));
    }
    let p1c = upload_u64(&w1c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
    let p1s = upload_u64(&w1s_b.iter().map(|b| b.handle).collect::<Vec<_>>());
    let p3c = upload_u64(&w3c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
    let p3s = upload_u64(&w3s_b.iter().map(|b| b.handle).collect::<Vec<_>>());
    let p2c = upload_u64(&w2c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
    let p2s = upload_u64(&w2s_b.iter().map(|b| b.handle).collect::<Vec<_>>());

    let x_e4m3: Vec<u8> =
        (0..batch * h).map(|_| ((next_u32() & 0x3f) as u8) | (((next_u32() & 1) as u8) << 7)).collect();
    let x_scales: Vec<f32> = (0..batch * (h / 32)).map(|_| 0.125f32 * (1u32 << (next_u32() % 3)) as f32).collect();
    let chosen_ids: Vec<u32> = vec![
        0, 1, 2, 99, // tok 0
        0, 2, 3, 99, // tok 1
        0, 1, 4, 5, // tok 2
        1, 2, 3, 4, // tok 3
        0, 5, 99, 99, // tok 4
        2, 3, 4, 5, // tok 5
    ];
    let chosen_wts: Vec<f32> = (0..batch * top_k).map(|i| 0.15 + 0.05 * (i % 4) as f32).collect();

    let d_xe = upload(&x_e4m3);
    let d_xs = upload_f32(&x_scales);
    let d_ids = upload_u32(&chosen_ids);
    let d_wts = upload_f32(&chosen_wts);
    let d_ge = dev.alloc(64 * 4).unwrap();
    let d_gs = dev.alloc(64 * 4).unwrap();
    let d_gc = dev.alloc(64 * 4).unwrap();
    let d_gsl = dev.alloc(64 * 4).unwrap();
    let d_gn = dev.alloc(4).unwrap();
    let d_act = dev.alloc(batch * top_k * inter * 4).unwrap();
    let d_ae_ref = dev.alloc(batch * top_k * inter).unwrap();
    let d_as_ref = dev.alloc(batch * top_k * inter / 32).unwrap();
    let d_ae_new = dev.alloc(batch * top_k * inter).unwrap();
    let d_as_new = dev.alloc(batch * top_k * inter / 32).unwrap();
    let d_part_ref = dev.alloc(batch * top_k * h * 4).unwrap();
    let d_part_new = dev.alloc(batch * top_k * h * 4).unwrap();
    let d_out_ref = dev.alloc(batch * h * 4).unwrap();
    let d_out_new = dev.alloc(batch * h * 4).unwrap();

    let mut bu = batch as u32;
    let mut tku = top_k as u32;
    let mut offu = 0u32;
    let mut locu = n_exp as u32;
    let mut hu = h as u32;
    let mut iu = inter as u32;
    let mut lim = 7.0f32;
    let max_groups = (batch * top_k).min(n_exp) as u32;

    // Group active local experts.
    {
        let mut ids = d_ids.handle;
        let mut ge = d_ge.handle;
        let mut gs = d_gs.handle;
        let mut gc = d_gc.handle;
        let mut gsl = d_gsl.handle;
        let mut gn = d_gn.handle;
        let mut args: [*mut c_void; 10] = [
            &mut ids as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut offu as *mut _ as *mut c_void,
            &mut locu as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
        ];
        // SAFETY: grouping scratch arrays hold 64 u32s.
        unsafe { module.kernel("ds_moe_group_tokens_par").unwrap().launch((1, 1, 1), (512, 1, 1), &mut args) }.unwrap();
    }

    // Reference path: grouped gate+up -> act_quant_fp8_pack_routed -> grouped down -> sum_partials.
    {
        let (mut a1c, mut a1s, mut a3c, mut a3s) = (p1c.handle, p1s.handle, p3c.handle, p3s.handle);
        let (mut xe, mut xs, mut wts) = (d_xe.handle, d_xs.handle, d_wts.handle);
        let (mut ge, mut gs, mut gc, mut gsl, mut gn) =
            (d_ge.handle, d_gs.handle, d_gc.handle, d_gsl.handle, d_gn.handle);
        let mut act = d_act.handle;
        let mut args: [*mut c_void; 17] = [
            &mut a1c as *mut _ as *mut c_void,
            &mut a1s as *mut _ as *mut c_void,
            &mut a3c as *mut _ as *mut c_void,
            &mut a3s as *mut _ as *mut c_void,
            &mut xe as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut wts as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
            &mut act as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[6, 4, 256]`.
        unsafe {
            module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_grouped").unwrap().launch(
                (iu / 64, max_groups, 1),
                (128, 1, 1),
                &mut args,
            )
        }
        .unwrap();
        let mut ids = d_ids.handle;
        let mut ae = d_ae_ref.handle;
        let mut asc = d_as_ref.handle;
        let mut pargs: [*mut c_void; 8] = [
            &mut act as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut ae as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut offu as *mut _ as *mut c_void,
            &mut locu as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[6, 4, 256]`.
        unsafe {
            module.kernel("ds_act_quant_fp8_pack_routed").unwrap().launch((iu / 32, tku, bu), (32, 1, 1), &mut pargs)
        }
        .unwrap();
        let (mut a2c, mut a2s, mut part) = (p2c.handle, p2s.handle, d_part_ref.handle);
        let mut dargs: [*mut c_void; 13] = [
            &mut a2c as *mut _ as *mut c_void,
            &mut a2s as *mut _ as *mut c_void,
            &mut ae as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
            &mut part as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[6, 4, 512]`.
        unsafe {
            module.kernel("ds_mxfp4_fp8_tc_down_grouped").unwrap().launch(
                (hu / 64, max_groups, 1),
                (128, 1, 1),
                &mut dargs,
            )
        }
        .unwrap();
        let mut out = d_out_ref.handle;
        let mut sargs: [*mut c_void; 7] = [
            &mut part as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut offu as *mut _ as *mut c_void,
            &mut locu as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[6, 512]`.
        unsafe { module.kernel("ds_moe_sum_partials").unwrap().launch((hu / 256, bu, 1), (256, 1, 1), &mut sargs) }
            .unwrap();
    }

    // Wave 8 path: fused gate_up_silu_pack_b8 -> down_b8 -> sum_partials.
    {
        let (mut a1c, mut a1s, mut a3c, mut a3s) = (p1c.handle, p1s.handle, p3c.handle, p3s.handle);
        let (mut xe, mut xs, mut wts) = (d_xe.handle, d_xs.handle, d_wts.handle);
        let (mut ge, mut gs, mut gc, mut gsl, mut gn) =
            (d_ge.handle, d_gs.handle, d_gc.handle, d_gsl.handle, d_gn.handle);
        let (mut ae, mut asc) = (d_ae_new.handle, d_as_new.handle);
        let mut args: [*mut c_void; 18] = [
            &mut a1c as *mut _ as *mut c_void,
            &mut a1s as *mut _ as *mut c_void,
            &mut a3c as *mut _ as *mut c_void,
            &mut a3s as *mut _ as *mut c_void,
            &mut xe as *mut _ as *mut c_void,
            &mut xs as *mut _ as *mut c_void,
            &mut wts as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
            &mut ae as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut lim as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[6, 4, 256]`, `h=512`, `inter=256`.
        unsafe {
            module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_pack_b8").unwrap().launch(
                (iu / 64, max_groups, 1),
                (128, 1, 1),
                &mut args,
            )
        }
        .unwrap();
        let (mut a2c, mut a2s, mut part) = (p2c.handle, p2s.handle, d_part_new.handle);
        let mut dargs: [*mut c_void; 13] = [
            &mut a2c as *mut _ as *mut c_void,
            &mut a2s as *mut _ as *mut c_void,
            &mut ae as *mut _ as *mut c_void,
            &mut asc as *mut _ as *mut c_void,
            &mut ge as *mut _ as *mut c_void,
            &mut gs as *mut _ as *mut c_void,
            &mut gc as *mut _ as *mut c_void,
            &mut gsl as *mut _ as *mut c_void,
            &mut gn as *mut _ as *mut c_void,
            &mut part as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut iu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[6, 4, 512]`.
        unsafe {
            module.kernel("ds_mxfp4_fp8_tc_down_b8").unwrap().launch((hu / 64, max_groups, 1), (128, 1, 1), &mut dargs)
        }
        .unwrap();
        let mut ids = d_ids.handle;
        let mut out = d_out_new.handle;
        let mut sargs: [*mut c_void; 7] = [
            &mut part as *mut _ as *mut c_void,
            &mut ids as *mut _ as *mut c_void,
            &mut out as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
            &mut tku as *mut _ as *mut c_void,
            &mut offu as *mut _ as *mut c_void,
            &mut locu as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[6, 512]`.
        unsafe { module.kernel("ds_moe_sum_partials").unwrap().launch((hu / 256, bu, 1), (256, 1, 1), &mut sargs) }
            .unwrap();
    }

    let mut raw_ref = vec![0u8; batch * h * 4];
    let mut raw_new = vec![0u8; batch * h * 4];
    dev.download(&d_out_ref, &mut raw_ref).unwrap();
    dev.download(&d_out_new, &mut raw_new).unwrap();
    let v_ref: Vec<f32> = raw_ref.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let v_new: Vec<f32> = raw_new.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
    let max_diff = v_ref.iter().zip(&v_new).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 1e-4, "wave8 b8 MXFP4 MoE max_diff {max_diff}");
}

#[test]
fn gpu_packed_fp4_kv_mxf4_indexer_and_64x64_moe_match_oracles() {
    let dev = CudaDevice::open(0).expect("CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load cubin");
    let mut rng = 0x51a7_9921_c0de_f00du64;
    let mut next_f32 = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0 * scale
    };
    let upload_f32 = |v: &[f32]| -> dluth_core::Buffer {
        let b = dev.alloc(v.len() * 4).unwrap();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        dev.upload(&b, &bytes).unwrap();
        b
    };
    let download_f32 = |b: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        dev.download(b, &mut raw).unwrap();
        raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };

    // 1. Packed MXFP4 indexer (`ds_act_quant_fp4_ue8m0_pack_rows` + `ds_indexer_scores_mxf4_tc` + `_cands`) vs CPU oracle.
    let ih = 32usize;
    let idim = 128usize;
    let sub = 7usize;
    let pos0 = 260usize;
    let ratio = 2usize;
    let max_comp = (pos0 + sub) / ratio;
    let iq_host: Vec<f32> = (0..sub * ih * idim).map(|_| next_f32(2.0)).collect();
    let ik_host: Vec<f32> = (0..max_comp * idim).map(|_| next_f32(2.0)).collect();
    let iw_host: Vec<f32> = (0..sub * ih).map(|_| next_f32(1.0)).collect();

    let d_iq_f32 = upload_f32(&iq_host);
    let d_ik_f32 = upload_f32(&ik_host);
    let d_iw = upload_f32(&iw_host);
    let d_iq_bf16 = dev.alloc(sub * ih * idim * 2).unwrap();
    let d_ik_bf16 = dev.alloc(max_comp * idim * 2).unwrap();
    let d_iq_mxf4 = dev.alloc(sub * ih * 80).unwrap();
    let d_ik_mxf4 = dev.alloc(max_comp * 80).unwrap();
    let d_scores_mxf4 = dev.alloc(sub * max_comp * 4).unwrap();
    let d_scores_bf16 = dev.alloc(sub * max_comp * 4).unwrap();

    // Reference BF16 quantize + BF16 TC scores vs packed MXFP4 quantize + MXFP4 m16n8k64 TC scores.
    let k_qbf16 = module.kernel("ds_act_quant_fp4_ue8m0_bf16").unwrap();
    let k_qpack = module.kernel("ds_act_quant_fp4_ue8m0_pack_rows").unwrap();
    for (src, dst_b, dst_p, rows) in
        [(&d_iq_f32, &d_iq_bf16, &d_iq_mxf4, sub * ih), (&d_ik_f32, &d_ik_bf16, &d_ik_mxf4, max_comp)]
    {
        let mut ip = src.handle;
        let mut op = dst_b.handle;
        let mut nu = (rows * idim) as u32;
        let mut args: [*mut c_void; 3] =
            [&mut ip as *mut _ as *mut c_void, &mut op as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
        // SAFETY: buffers sized for `rows * idim`.
        unsafe { k_qbf16.launch((nu / 32, 1, 1), (32, 1, 1), &mut args) }.unwrap();

        let mut pp = dst_p.handle;
        let mut cols = idim as u32;
        let mut stride = 80u32;
        let mut pargs: [*mut c_void; 4] = [
            &mut ip as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut cols as *mut _ as *mut c_void,
            &mut stride as *mut _ as *mut c_void,
        ];
        // SAFETY: `dst_p` holds `rows * 80` bytes.
        unsafe { k_qpack.launch(((rows * (idim / 32)) as u32, 1, 1), (32, 1, 1), &mut pargs) }.unwrap();
    }

    {
        let mut iqp = d_iq_bf16.handle;
        let mut ikp = d_ik_bf16.handle;
        let mut iwp = d_iw.handle;
        let mut scp = d_scores_bf16.handle;
        let mut ihu = ih as u32;
        let mut idu = idim as u32;
        let mut subu = sub as u32;
        let mut ssu = max_comp as u32;
        let mut p0u = pos0 as u32;
        let mut ratu = ratio as u32;
        let mut args: [*mut c_void; 10] = [
            &mut iqp as *mut _ as *mut c_void,
            &mut ikp as *mut _ as *mut c_void,
            &mut iwp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut ihu as *mut _ as *mut c_void,
            &mut idu as *mut _ as *mut c_void,
            &mut subu as *mut _ as *mut c_void,
            &mut ssu as *mut _ as *mut c_void,
            &mut p0u as *mut _ as *mut c_void,
            &mut ratu as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[sub, ih, 128]` and `[sub, max_comp]`.
        unsafe {
            module.kernel("ds_indexer_scores_bf16_tc").unwrap().launch(
                ((max_comp as u32).div_ceil(64), 1, 1),
                (256, 1, 1),
                &mut args,
            )
        }
        .unwrap();
    }
    {
        let mut iqp = d_iq_mxf4.handle;
        let mut ikp = d_ik_mxf4.handle;
        let mut iwp = d_iw.handle;
        let mut scp = d_scores_mxf4.handle;
        let mut ihu = ih as u32;
        let mut subu = sub as u32;
        let mut ssu = max_comp as u32;
        let mut p0u = pos0 as u32;
        let mut ratu = ratio as u32;
        let mut args: [*mut c_void; 9] = [
            &mut iqp as *mut _ as *mut c_void,
            &mut ikp as *mut _ as *mut c_void,
            &mut iwp as *mut _ as *mut c_void,
            &mut scp as *mut _ as *mut c_void,
            &mut ihu as *mut _ as *mut c_void,
            &mut subu as *mut _ as *mut c_void,
            &mut ssu as *mut _ as *mut c_void,
            &mut p0u as *mut _ as *mut c_void,
            &mut ratu as *mut _ as *mut c_void,
        ];
        // SAFETY: packed MXFP4 buffers sized for `[sub, ih, 80]` and `[max_comp, 80]`.
        unsafe {
            module.kernel("ds_indexer_scores_mxf4_tc").unwrap().launch(
                ((max_comp as u32).div_ceil(128), 1, 1),
                (256, 1, 1),
                &mut args,
            )
        }
        .unwrap();
    }
    let sc_bf16 = download_f32(&d_scores_bf16, sub * max_comp);
    let sc_mxf4 = download_f32(&d_scores_mxf4, sub * max_comp);
    for b in 0..sub {
        let comp_b = (pos0 + b + 1) / ratio;
        let max_diff = sc_bf16[b * max_comp..b * max_comp + comp_b]
            .iter()
            .zip(&sc_mxf4[b * max_comp..b * max_comp + comp_b])
            .map(|(a, g)| (a - g).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "ds_indexer_scores_mxf4_tc tok {b} max_diff {max_diff}");
    }

    // 2. Packed NVFP4 FlashMQA (`ds_act_quant_fp4_e4m3_pack_rows` + `ds_sparse_flash_mqa_tc_d512_24h_fp4`) vs BF16 FlashMQA.
    let d = 512usize;
    let nh = 22usize;
    let win = 16usize;
    let batch = 3usize;
    let n_comp = 48usize;
    let n_slots = win + 32;
    let q_h: Vec<f32> = (0..batch * nh * d).map(|_| next_f32(1.0)).collect();
    let w_h: Vec<f32> = (0..win * d).map(|_| next_f32(1.0)).collect();
    let b_h: Vec<f32> = (0..batch * d).map(|_| next_f32(1.0)).collect();
    let c_h: Vec<f32> = (0..n_comp * d).map(|_| next_f32(1.0)).collect();
    let sink_h: Vec<f32> = (0..nh).map(|_| next_f32(0.5)).collect();
    let mut idxs_h = vec![-1i32; batch * n_slots];
    for t in 0..batch {
        for s in 0..win {
            idxs_h[t * n_slots + s] = s as i32;
        }
        for s in 0..32 {
            idxs_h[t * n_slots + win + s] = (win + batch + ((t * 7 + s) % n_comp)) as i32;
        }
    }
    let d_q = upload_f32(&q_h);
    let d_w = upload_f32(&w_h);
    let d_b = upload_f32(&b_h);
    let d_c_f32 = upload_f32(&c_h);
    let d_sink = upload_f32(&sink_h);
    let d_idxs = dev.alloc(idxs_h.len() * 4).unwrap();
    let idx_bytes: Vec<u8> = idxs_h.iter().flat_map(|x| x.to_le_bytes()).collect();
    dev.upload(&d_idxs, &idx_bytes).unwrap();
    let d_c_bf16 = dev.alloc(n_comp * d * 2).unwrap();
    let d_c_fp4 = dev.alloc(n_comp * 288).unwrap();
    let d_o_bf16 = dev.alloc(batch * nh * d * 4).unwrap();
    let d_o_fp4 = dev.alloc(batch * nh * d * 4).unwrap();
    {
        let mut ip = d_c_f32.handle;
        let mut ob = d_c_bf16.handle;
        let mut nu = (n_comp * d) as u32;
        let mut args: [*mut c_void; 3] =
            [&mut ip as *mut _ as *mut c_void, &mut ob as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
        // SAFETY: `d_c_f32` and `d_c_bf16` hold `n_comp * d` elements.
        unsafe { module.kernel("ds_act_quant_fp4_e4m3_bf16").unwrap().launch((nu / 16, 1, 1), (16, 1, 1), &mut args) }
            .unwrap();

        let mut of = d_c_fp4.handle;
        let mut cols = d as u32;
        let mut stride = 288u32;
        let mut pargs: [*mut c_void; 4] = [
            &mut ip as *mut _ as *mut c_void,
            &mut of as *mut _ as *mut c_void,
            &mut cols as *mut _ as *mut c_void,
            &mut stride as *mut _ as *mut c_void,
        ];
        // SAFETY: `d_c_fp4` holds `n_comp * 288` bytes.
        unsafe {
            module.kernel("ds_act_quant_fp4_e4m3_pack_rows").unwrap().launch(
                ((n_comp * (d / 16)) as u32, 1, 1),
                (16, 1, 1),
                &mut pargs,
            )
        }
        .unwrap();
    }
    let (mut qp, mut wp, mut bp, mut sp, mut ip) = (d_q.handle, d_w.handle, d_b.handle, d_sink.handle, d_idxs.handle);
    let (mut cb, mut cf, mut ob, mut of) = (d_c_bf16.handle, d_c_fp4.handle, d_o_bf16.handle, d_o_fp4.handle);
    let (mut nhu, mut winu, mut bkvu, mut strideu, mut nsu) =
        (nh as u32, win as u32, batch as u32, n_slots as u32, n_slots as u32);
    let mut isd = (d as f32).powf(-0.5);
    let mut args_b: [*mut c_void; 13] = [
        &mut qp as *mut _ as *mut c_void,
        &mut wp as *mut _ as *mut c_void,
        &mut bp as *mut _ as *mut c_void,
        &mut cb as *mut _ as *mut c_void,
        &mut sp as *mut _ as *mut c_void,
        &mut ip as *mut _ as *mut c_void,
        &mut ob as *mut _ as *mut c_void,
        &mut nhu as *mut _ as *mut c_void,
        &mut winu as *mut _ as *mut c_void,
        &mut bkvu as *mut _ as *mut c_void,
        &mut strideu as *mut _ as *mut c_void,
        &mut nsu as *mut _ as *mut c_void,
        &mut isd as *mut _ as *mut c_void,
    ];
    let mut args_f: [*mut c_void; 13] = [
        &mut qp as *mut _ as *mut c_void,
        &mut wp as *mut _ as *mut c_void,
        &mut bp as *mut _ as *mut c_void,
        &mut cf as *mut _ as *mut c_void,
        &mut sp as *mut _ as *mut c_void,
        &mut ip as *mut _ as *mut c_void,
        &mut of as *mut _ as *mut c_void,
        &mut nhu as *mut _ as *mut c_void,
        &mut winu as *mut _ as *mut c_void,
        &mut bkvu as *mut _ as *mut c_void,
        &mut strideu as *mut _ as *mut c_void,
        &mut nsu as *mut _ as *mut c_void,
        &mut isd as *mut _ as *mut c_void,
    ];
    // SAFETY: buffers sized for `[batch, nh, d]` and `n_comp` compressed slots.
    unsafe {
        module.kernel("ds_sparse_flash_mqa_tc_d512_24h").unwrap().launch((1, 1, batch as u32), (256, 1, 1), &mut args_b)
    }
    .unwrap();
    // SAFETY: packed NVFP4 `d_c_fp4` holds `n_comp * 288` bytes.
    unsafe {
        module.kernel("ds_sparse_flash_mqa_tc_d512_24h_fp4").unwrap().launch(
            (1, 1, batch as u32),
            (256, 1, 1),
            &mut args_f,
        )
    }
    .unwrap();
    let diff_fp4 = download_f32(&d_o_bf16, batch * nh * d)
        .iter()
        .zip(download_f32(&d_o_fp4, batch * nh * d))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert_eq!(diff_fp4, 0.0, "packed NVFP4 FlashMQA must be bit-exact with BF16 FlashMQA (max_diff {diff_fp4})");
}

#[test]
fn gpu_vit_tc_linear_and_d64_flash_attn_match_scalar_oracles() {
    use dluth_core::f32_to_bf16;

    let dev = CudaDevice::open(0).expect("CUDA device 0");
    let module = Module::load_embedded(&dev).expect("load cubin");
    let mut rng = 0x7170_c0de_1214_f00du64;
    let mut next_f32 = |scale: f32| -> f32 {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((rng >> 40) as f32) / ((1u64 << 24) as f32) - 0.5) * 2.0 * scale
    };
    let upload_f32 = |v: &[f32]| -> dluth_core::Buffer {
        let b = dev.alloc(v.len() * 4).unwrap();
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        dev.upload(&b, &bytes).unwrap();
        b
    };
    let upload_bf16 = |v: &[f32]| -> dluth_core::Buffer {
        let b = dev.alloc(v.len() * 2).unwrap();
        let bytes: Vec<u8> = v.iter().flat_map(|&x| f32_to_bf16(x).to_le_bytes()).collect();
        dev.upload(&b, &bytes).unwrap();
        b
    };
    let download_f32 = |b: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        dev.download(b, &mut raw).unwrap();
        raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };

    // 1. `ds_vit_bf16_linear_tc` vs `ds_vit_bf16_linear` on BOTH aligned (real ViT `3072 x 1024`,
    //    residual=true) and unaligned (`patch_embed`-like `1024 x 588`, cols % 8 != 0, residual=false).
    let k_lin_ref = module.kernel("ds_vit_bf16_linear").unwrap();
    let k_lin_tc = module.kernel("ds_vit_bf16_linear_tc").unwrap();
    for (rows, cols, n_tokens, add_res) in [(1024usize, 588usize, 77usize, 0u32), (3072, 1024, 195, 1)] {
        let w_h: Vec<f32> = (0..rows * cols).map(|_| next_f32(0.15)).collect();
        let b_h: Vec<f32> = (0..rows).map(|_| next_f32(0.1)).collect();
        // Round x_h to BF16 once so scalar FP32 oracle and TC BF16 kernel multiply identical operands.
        let x_h: Vec<f32> = (0..n_tokens * cols).map(|_| dluth_core::bf16_to_f32(f32_to_bf16(next_f32(1.0)))).collect();
        let init_out: Vec<f32> = (0..n_tokens * rows).map(|_| next_f32(0.5)).collect();

        let d_w = upload_bf16(&w_h);
        let d_b = upload_f32(&b_h);
        let d_x = upload_f32(&x_h);
        let d_ref = upload_f32(&init_out);
        let d_tc = upload_f32(&init_out);

        let (mut wp, mut bp, mut xp) = (d_w.handle, d_b.handle, d_x.handle);
        let (mut rp, mut tp) = (d_ref.handle, d_tc.handle);
        let (mut ru, mut cu, mut nu, mut resu) = (rows as u32, cols as u32, n_tokens as u32, add_res);
        let mut args_ref: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut ru as *mut _ as *mut c_void,
            &mut cu as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut resu as *mut _ as *mut c_void,
        ];
        let mut args_tc: [*mut c_void; 8] = [
            &mut wp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut tp as *mut _ as *mut c_void,
            &mut ru as *mut _ as *mut c_void,
            &mut cu as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut resu as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[rows, cols]`, `[n_tokens, cols]`, `[n_tokens, rows]`.
        unsafe { k_lin_ref.launch((ru.div_ceil(32), nu.div_ceil(16), 1), (16, 16, 1), &mut args_ref) }.unwrap();
        // SAFETY: buffers sized for `[rows, cols]`, `[n_tokens, cols]`, `[n_tokens, rows]`.
        unsafe { k_lin_tc.launch((ru.div_ceil(64), nu.div_ceil(64), 1), (256, 1, 1), &mut args_tc) }.unwrap();

        let v_ref = download_f32(&d_ref, n_tokens * rows);
        let v_tc = download_f32(&d_tc, n_tokens * rows);
        let max_diff = v_ref.iter().zip(&v_tc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(
            max_diff < 5e-4,
            "ds_vit_bf16_linear_tc ({rows}x{cols}, n={n_tokens}, res={add_res}) max_diff {max_diff}"
        );
    }

    // 2. `ds_vit_attn_tc_d64` vs `ds_vit_attn` on real DeepSeek-V4.1 ViT head shape (`nh=16, hd=64`,
    //    `n_tokens=291` non-multiple of both 128 and 32 to exercise partial-tile bounds).
    let nh = 16usize;
    let hd = 64usize;
    let n_tokens = 291usize;
    let scale = (hd as f32).powf(-0.5);
    let q_h: Vec<f32> = (0..n_tokens * nh * hd).map(|_| next_f32(1.0)).collect();
    let k_h: Vec<f32> = (0..n_tokens * nh * hd).map(|_| next_f32(1.0)).collect();
    let v_h: Vec<f32> = (0..n_tokens * nh * hd).map(|_| next_f32(1.0)).collect();

    let d_q = upload_f32(&q_h);
    let d_k = upload_f32(&k_h);
    let d_v = upload_f32(&v_h);
    let d_o_ref = dev.alloc(n_tokens * nh * hd * 4).unwrap();
    let d_o_tc = dev.alloc(n_tokens * nh * hd * 4).unwrap();

    let (mut qp, mut kp, mut vp) = (d_q.handle, d_k.handle, d_v.handle);
    let (mut orp, mut otp) = (d_o_ref.handle, d_o_tc.handle);
    let (mut nu, mut nhu, mut hdu, mut sc) = (n_tokens as u32, nh as u32, hd as u32, scale);
    let mut args_ref: [*mut c_void; 8] = [
        &mut qp as *mut _ as *mut c_void,
        &mut kp as *mut _ as *mut c_void,
        &mut vp as *mut _ as *mut c_void,
        &mut orp as *mut _ as *mut c_void,
        &mut nu as *mut _ as *mut c_void,
        &mut nhu as *mut _ as *mut c_void,
        &mut hdu as *mut _ as *mut c_void,
        &mut sc as *mut _ as *mut c_void,
    ];
    let mut args_tc: [*mut c_void; 7] = [
        &mut qp as *mut _ as *mut c_void,
        &mut kp as *mut _ as *mut c_void,
        &mut vp as *mut _ as *mut c_void,
        &mut otp as *mut _ as *mut c_void,
        &mut nu as *mut _ as *mut c_void,
        &mut nhu as *mut _ as *mut c_void,
        &mut sc as *mut _ as *mut c_void,
    ];
    // SAFETY: `q`/`k`/`v`/`out` hold `[n_tokens, nh * hd]` f32.
    unsafe { module.kernel("ds_vit_attn").unwrap().launch((nhu, nu, 1), (32, 1, 1), &mut args_ref) }.unwrap();
    // SAFETY: `q`/`k`/`v`/`out` hold `[n_tokens, nh * 64]` f32.
    unsafe {
        module.kernel("ds_vit_attn_tc_d64").unwrap().launch((nhu, nu.div_ceil(128), 1), (256, 1, 1), &mut args_tc)
    }
    .unwrap();

    let o_ref = download_f32(&d_o_ref, n_tokens * nh * hd);
    let o_tc = download_f32(&d_o_tc, n_tokens * nh * hd);
    let max_diff = o_ref.iter().zip(&o_tc).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff < 5e-3, "ds_vit_attn_tc_d64 max_diff {max_diff}");
}

/// Verifies PR 1 decode kernels on GB10:
/// 1. `ds_bf16_small_batch_b16` vs `ds_bf16_gemm` at `batch=13` (non-multiple of 8).
/// 2. `ds_mxfp4_fp8_tc_gate_up_silu_pack_b16` + `ds_mxfp4_fp8_tc_down_b16` vs grouped TC oracle at
///    `batch=14`, covering both `cnt > 8` (`cnt=11`) and `cnt <= 8` (`cnt=3`) experts in one launch.
/// 3. `ds_argmax_f32_top2` exact top-1 / tie-break / top-2 across `n=1`, `n=17`, and `n=43094`.
/// 4. `ds_filter_near_logits` at `vocab_count=43094` (non-multiple of 32) and end-to-end
///    `DeepseekV41Cuda::verify_tokens_near` + `batch=12` suffix verification with rollback on single-rank and EP=3.
#[test]
fn b16_decode_kernels_and_verify_tokens_near_match_oracle() {
    use dluth_core::f32_to_bf16;
    use dluth_model::deepseek_v41::EngramOpts;
    use dluth_model::inkling::sample::{Sampler, Sampling};

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    let mut rng_u = 0xB16_1214_u64;
    let mut next_u32 = || -> u32 {
        rng_u = rng_u.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng_u >> 32) as u32
    };
    let mut rng_f = 0xF32_1214_u64;
    let mut next_f32 = |scale: f32| -> f32 {
        rng_f = rng_f.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((((rng_f >> 32) as u32 as f64) / (u32::MAX as f64)) * 2.0 - 1.0) as f32 * scale
    };
    let upload = |bytes: &[u8]| {
        let b = dev.alloc(bytes.len().max(4)).unwrap();
        dev.upload(&b, bytes).unwrap();
        b
    };
    let upload_f32 = |v: &[f32]| {
        // SAFETY: `f32` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };
    let upload_u32 = |v: &[u32]| {
        // SAFETY: `u32` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };
    let upload_u64 = |v: &[u64]| {
        // SAFETY: `u64` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };
    let download_f32 = |b: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        dev.download(b, &mut raw).unwrap();
        raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };

    // 1. `ds_bf16_small_batch_b16` vs `ds_bf16_gemm` at batch=13.
    {
        let (rows, cols, batch) = (257usize, 512usize, 13usize);
        let w_bytes: Vec<u8> = (0..rows * cols).flat_map(|_| f32_to_bf16(next_f32(0.5)).to_le_bytes()).collect();
        let x_h: Vec<f32> = (0..batch * cols).map(|_| next_f32(0.5)).collect();
        let d_w = upload(&w_bytes);
        let d_x = upload_f32(&x_h);
        let d_ref = dev.alloc(batch * rows * 4).unwrap();
        let d_new = dev.alloc(batch * rows * 4).unwrap();
        let (mut wp, mut xp, mut rp, mut np) = (d_w.handle, d_x.handle, d_ref.handle, d_new.handle);
        let (mut ru, mut cu, mut bu, mut acc) = (rows as u32, cols as u32, batch as u32, 0u32);
        let mut a_ref: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut ru as *mut _ as *mut c_void,
            &mut cu as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        let mut a_new: [*mut c_void; 7] = [
            &mut wp as *mut _ as *mut c_void,
            &mut xp as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut ru as *mut _ as *mut c_void,
            &mut cu as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[rows, cols]`, `[batch, cols]`, `[batch, rows]`.
        unsafe {
            module.kernel("ds_bf16_gemm").unwrap().launch(
                (ru.div_ceil(32), bu.div_ceil(16), 1),
                (16, 16, 1),
                &mut a_ref,
            )
        }
        .unwrap();
        // SAFETY: `batch = 13 <= 16`, `cols = 512 % 8 == 0`.
        unsafe {
            module.kernel("ds_bf16_small_batch_b16").unwrap().launch((ru.div_ceil(4), 1, 1), (32, 4, 1), &mut a_new)
        }
        .unwrap();
        let v_ref = download_f32(&d_ref, batch * rows);
        let v_new = download_f32(&d_new, batch * rows);
        let max_diff = v_ref.iter().zip(&v_new).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "ds_bf16_small_batch_b16 max_diff {max_diff}");
    }

    // 2. `ds_mxfp4_fp8_tc_gate_up_silu_pack_b16` + `ds_mxfp4_fp8_tc_down_b16` at batch=14
    //    with expert 0 receiving 11 tokens (`> 8`, exercises `has_hi`) and expert 3 receiving 3 (`<= 8`).
    {
        let (h, inter, batch, top_k, n_exp) = (512usize, 256usize, 14usize, 4usize, 6usize);
        let mut w1c_b = Vec::new();
        let mut w1s_b = Vec::new();
        let mut w3c_b = Vec::new();
        let mut w3s_b = Vec::new();
        let mut w2c_b = Vec::new();
        let mut w2s_b = Vec::new();
        for _ in 0..n_exp {
            let mk_codes = |n: usize, next: &mut dyn FnMut() -> u32| -> Vec<u8> {
                (0..n).map(|_| (next() & 0xff) as u8).collect()
            };
            let mk_scales = |n: usize, next: &mut dyn FnMut() -> u32| -> Vec<u8> {
                (0..n).map(|_| 124 + (next() % 4) as u8).collect()
            };
            w1c_b.push(upload(&mk_codes(inter * h / 2, &mut next_u32)));
            w1s_b.push(upload(&mk_scales(inter * h / 32, &mut next_u32)));
            w3c_b.push(upload(&mk_codes(inter * h / 2, &mut next_u32)));
            w3s_b.push(upload(&mk_scales(inter * h / 32, &mut next_u32)));
            w2c_b.push(upload(&mk_codes(h * inter / 2, &mut next_u32)));
            w2s_b.push(upload(&mk_scales(h * inter / 32, &mut next_u32)));
        }
        let p1c = upload_u64(&w1c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p1s = upload_u64(&w1s_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p3c = upload_u64(&w3c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p3s = upload_u64(&w3s_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p2c = upload_u64(&w2c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p2s = upload_u64(&w2s_b.iter().map(|b| b.handle).collect::<Vec<_>>());

        let x_e4m3: Vec<u8> =
            (0..batch * h).map(|_| ((next_u32() & 0x3f) as u8) | (((next_u32() & 1) as u8) << 7)).collect();
        let x_scales: Vec<f32> = (0..batch * (h / 32)).map(|_| 0.125f32 * (1u32 << (next_u32() % 3)) as f32).collect();
        let mut chosen_ids = Vec::with_capacity(batch * top_k);
        for t in 0..batch {
            // Expert 0 gets tokens 0..11 (cnt=11 > 8); expert 1 gets 0..9 (cnt=9 > 8);
            // expert 2 gets 0..8 (cnt=8); expert 3 gets 11..14 (cnt=3 <= 8).
            chosen_ids.push(if t < 11 { 0 } else { 3 });
            chosen_ids.push(if t < 9 { 1 } else { 4 });
            chosen_ids.push(if t < 8 { 2 } else { 5 });
            chosen_ids.push(99);
        }
        let chosen_wts: Vec<f32> = (0..batch * top_k).map(|i| 0.15 + 0.04 * (i % 5) as f32).collect();

        let d_xe = upload(&x_e4m3);
        let d_xs = upload_f32(&x_scales);
        let d_ids = upload_u32(&chosen_ids);
        let d_wts = upload_f32(&chosen_wts);
        let d_ge = dev.alloc(64 * 4).unwrap();
        let d_gs = dev.alloc(64 * 4).unwrap();
        let d_gc = dev.alloc(64 * 4).unwrap();
        let d_gsl = dev.alloc(64 * 4).unwrap();
        let d_gn = dev.alloc(4).unwrap();
        let d_act = dev.alloc(batch * top_k * inter * 4).unwrap();
        let d_ae_ref = dev.alloc(batch * top_k * inter).unwrap();
        let d_as_ref = dev.alloc(batch * top_k * inter / 32).unwrap();
        let d_ae_new = dev.alloc(batch * top_k * inter).unwrap();
        let d_as_new = dev.alloc(batch * top_k * inter / 32).unwrap();
        let d_part_ref = dev.alloc(batch * top_k * h * 4).unwrap();
        let d_part_new = dev.alloc(batch * top_k * h * 4).unwrap();
        let d_out_ref = dev.alloc(batch * h * 4).unwrap();
        let d_out_new = dev.alloc(batch * h * 4).unwrap();

        let (mut bu, mut tku, mut offu, mut locu) = (batch as u32, top_k as u32, 0u32, n_exp as u32);
        let (mut hu, mut iu, mut lim) = (h as u32, inter as u32, 7.0f32);
        let max_groups = (batch * top_k).min(n_exp) as u32;
        {
            let (mut ids, mut ge, mut gs, mut gc, mut gsl, mut gn) =
                (d_ids.handle, d_ge.handle, d_gs.handle, d_gc.handle, d_gsl.handle, d_gn.handle);
            let mut gargs: [*mut c_void; 10] = [
                &mut ids as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `batch * top_k = 56 <= 64`.
            unsafe { module.kernel("ds_moe_group_tokens_par").unwrap().launch((1, 1, 1), (512, 1, 1), &mut gargs) }
                .unwrap();
        }
        // Reference grouped path.
        {
            let (mut a1c, mut a1s, mut a3c, mut a3s) = (p1c.handle, p1s.handle, p3c.handle, p3s.handle);
            let (mut xe, mut xs, mut wts) = (d_xe.handle, d_xs.handle, d_wts.handle);
            let (mut ge, mut gs, mut gc, mut gsl, mut gn) =
                (d_ge.handle, d_gs.handle, d_gc.handle, d_gsl.handle, d_gn.handle);
            let mut act = d_act.handle;
            let mut args: [*mut c_void; 17] = [
                &mut a1c as *mut _ as *mut c_void,
                &mut a1s as *mut _ as *mut c_void,
                &mut a3c as *mut _ as *mut c_void,
                &mut a3s as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut wts as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut act as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[14, 4, 256]`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_grouped").unwrap().launch(
                    (iu / 64, max_groups, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            .unwrap();
            let (mut ids, mut ae, mut asc) = (d_ids.handle, d_ae_ref.handle, d_as_ref.handle);
            let mut pargs: [*mut c_void; 8] = [
                &mut act as *mut _ as *mut c_void,
                &mut ids as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[14, 4, 256]`.
            unsafe {
                module.kernel("ds_act_quant_fp8_pack_routed").unwrap().launch(
                    (iu / 32, tku, bu),
                    (32, 1, 1),
                    &mut pargs,
                )
            }
            .unwrap();
            let (mut a2c, mut a2s, mut part) = (p2c.handle, p2s.handle, d_part_ref.handle);
            let mut dargs: [*mut c_void; 13] = [
                &mut a2c as *mut _ as *mut c_void,
                &mut a2s as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut part as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[14, 4, 512]`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_down_grouped").unwrap().launch(
                    (hu / 64, max_groups, 1),
                    (128, 1, 1),
                    &mut dargs,
                )
            }
            .unwrap();
            let mut out = d_out_ref.handle;
            let mut sargs: [*mut c_void; 7] = [
                &mut part as *mut _ as *mut c_void,
                &mut ids as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[14, 512]`.
            unsafe { module.kernel("ds_moe_sum_partials").unwrap().launch((hu / 256, bu, 1), (256, 1, 1), &mut sargs) }
                .unwrap();
        }
        // New coalesced `b16` path.
        {
            let (mut a1c, mut a1s, mut a3c, mut a3s) = (p1c.handle, p1s.handle, p3c.handle, p3s.handle);
            let (mut xe, mut xs, mut wts) = (d_xe.handle, d_xs.handle, d_wts.handle);
            let (mut ge, mut gs, mut gc, mut gsl, mut gn) =
                (d_ge.handle, d_gs.handle, d_gc.handle, d_gsl.handle, d_gn.handle);
            let (mut ae, mut asc) = (d_ae_new.handle, d_as_new.handle);
            let mut args: [*mut c_void; 18] = [
                &mut a1c as *mut _ as *mut c_void,
                &mut a1s as *mut _ as *mut c_void,
                &mut a3c as *mut _ as *mut c_void,
                &mut a3s as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut wts as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[14, 4, 256]`, `h=512`, `inter=256`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_pack_b16").unwrap().launch(
                    (iu / 64, max_groups, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            .unwrap();
            let (mut a2c, mut a2s, mut part) = (p2c.handle, p2s.handle, d_part_new.handle);
            let mut dargs: [*mut c_void; 13] = [
                &mut a2c as *mut _ as *mut c_void,
                &mut a2s as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut part as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[14, 4, 512]`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_down_b16").unwrap().launch(
                    (hu / 64, max_groups, 1),
                    (128, 1, 1),
                    &mut dargs,
                )
            }
            .unwrap();
            let (mut ids, mut out) = (d_ids.handle, d_out_new.handle);
            let mut sargs: [*mut c_void; 7] = [
                &mut part as *mut _ as *mut c_void,
                &mut ids as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[14, 512]`.
            unsafe { module.kernel("ds_moe_sum_partials").unwrap().launch((hu / 256, bu, 1), (256, 1, 1), &mut sargs) }
                .unwrap();
        }
        let v_ref = download_f32(&d_out_ref, batch * h);
        let v_new = download_f32(&d_out_new, batch * h);
        let max_diff = v_ref.iter().zip(&v_new).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "b16 MXFP4 MoE max_diff {max_diff}");
    }

    // 3. `ds_argmax_f32_top2` exact top-1 / tie-break / top-2 across small and real shard sizes.
    for (n, vstart, tie) in [(1usize, 100u32, false), (17, 200, true), (43094, 43094, false), (43094, 0, true)] {
        let mut logits: Vec<f32> = (0..n).map(|_| next_f32(5.0)).collect();
        if tie && n >= 10 {
            logits[3] = 9.5;
            logits[n - 2] = 9.5;
        } else if n >= 10 {
            logits[7] = 11.25;
            // Place runner-up on the same thread (`7 + 256`) when `n > 263` to exercise intra-thread `sec_v`.
            if n > 263 {
                logits[7 + 256] = 10.75;
            } else {
                logits[n - 1] = 10.5;
            }
        }
        let d_l = upload_f32(&logits);
        let d_out = dev.alloc(12).unwrap();
        let (mut lp, mut op, mut nu, mut vs) = (d_l.handle, d_out.handle, n as u32, vstart);
        let mut args: [*mut c_void; 4] = [
            &mut lp as *mut _ as *mut c_void,
            &mut op as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut vs as *mut _ as *mut c_void,
        ];
        // SAFETY: `d_l` holds `n` f32s; `d_out` holds 3 f32s.
        unsafe { module.kernel("ds_argmax_f32_top2").unwrap().launch((1, 1, 1), (256, 1, 1), &mut args) }.unwrap();
        let got = download_f32(&d_out, 3);
        let mut exp_v = f32::NEG_INFINITY;
        let mut exp_i = 0usize;
        let mut exp_s = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > exp_v || (v == exp_v && i > exp_i) {
                if i > 0 || exp_v.is_finite() {
                    exp_s = exp_s.max(exp_v);
                }
                exp_v = v;
                exp_i = i;
            } else if v > exp_s {
                exp_s = v;
            }
        }
        assert_eq!(got[0], exp_v, "top2 best_v mismatch n={n} tie={tie}");
        assert_eq!(got[1] as u32, vstart + exp_i as u32, "top2 best_id mismatch n={n} tie={tie}");
        if n > 1 {
            assert_eq!(got[2], exp_s, "top2 second_v mismatch n={n} tie={tie}");
        }
    }

    // 4. `ds_filter_near_logits` at `vocab_count=43094` (non-multiple of 32) matches `Sampler::pick`.
    {
        let (batch, vc, vstart, cap) = (3usize, 43094usize, 43094u32, 2048usize);
        let mut logits = vec![0.0f32; batch * vc];
        for b in 0..batch {
            for i in 0..vc {
                logits[b * vc + i] = -20.0 + next_f32(5.0);
            }
            // Plant a handful of hot tokens including the tail index `vc - 1`.
            logits[b * vc + 13] = 6.0;
            logits[b * vc + 1024] = 5.2;
            logits[b * vc + vc - 1] = 4.9;
        }
        let best_v = vec![6.0f32; batch];
        let delta = 2.0f32;
        let d_l = upload_f32(&logits);
        let d_bv = upload_f32(&best_v);
        let d_pairs = dev.alloc(batch * cap * 8).unwrap();
        let d_cnt = upload_u32(&vec![0u32; batch]);
        let (mut lp, mut bp, mut pp, mut cp) = (d_l.handle, d_bv.handle, d_pairs.handle, d_cnt.handle);
        let (mut bu, mut vcu, mut vsu, mut dlt, mut capu) = (batch as u32, vc as u32, vstart, delta, cap as u32);
        let mut args: [*mut c_void; 9] = [
            &mut lp as *mut _ as *mut c_void,
            &mut bp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut vcu as *mut _ as *mut c_void,
            &mut vsu as *mut _ as *mut c_void,
            &mut dlt as *mut _ as *mut c_void,
            &mut capu as *mut _ as *mut c_void,
        ];
        // SAFETY: `d_pairs` holds `[batch, cap]` uint2s; `d_cnt`/`d_bv` hold `batch`.
        unsafe { module.kernel("ds_filter_near_logits").unwrap().launch((64, bu, 1), (256, 1, 1), &mut args) }.unwrap();
        let mut cnt_raw = vec![0u8; batch * 4];
        dev.download(&d_cnt, &mut cnt_raw).unwrap();
        for b in 0..batch {
            let cnt = u32::from_le_bytes(cnt_raw[b * 4..(b + 1) * 4].try_into().unwrap()) as usize;
            assert_eq!(cnt, 3, "row {b}: expected exactly the 3 planted hot tokens");
            let mut raw = vec![0u8; cnt * 8];
            dev.download_offset(&d_pairs, b * cap * 8, &mut raw).unwrap();
            let mut got: Vec<(u32, f32)> = raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| {
                    (
                        u32::from_le_bytes(c[0..4].try_into().unwrap()),
                        f32::from_bits(u32::from_le_bytes(c[4..8].try_into().unwrap())),
                    )
                })
                .collect();
            got.sort_by_key(|&(id, _)| id);
            assert_eq!(got, vec![(vstart + 13, 6.0), (vstart + 1024, 5.2), (vstart + vc as u32 - 1, 4.9)]);
        }
    }

    // 5. End-to-end `DeepseekV41Cuda::verify_tokens_near` + 12-token verify rollback on single-rank and EP=3.
    let dir = make_gpu_dspark_fixture("b16-near");
    let cfg = load_config(dir.path()).unwrap();
    let weights = Weights::open_dir(dir.path()).unwrap();
    let tokenizer = Tokenizer::from_dir(dir.path()).unwrap();
    let prompt = [1u32, 3, 5, 7, 9, 11];
    let cand12: Vec<u32> = (12..24).collect();
    let sampling = Sampling { temperature: 0.8, top_p: 0.9, top_k: 16, presence_penalty: 0.0, seed: 123 };

    let mut cpu = DeepseekV41Cpu::new(cfg.clone(), &weights, &tokenizer, 128).unwrap();
    let _ = cpu.prefill_tokens(&prompt, true).unwrap();
    let cpu_logits = cpu.verify_tokens(&cand12).unwrap();
    cpu.commit_verified(4).unwrap();
    let cpu_after = cpu.step_token(25).unwrap();
    let mut s_cpu = Sampler::new(sampling);
    let want_picks: Vec<u32> = cpu_logits.iter().map(|r| s_cpu.pick(r)).collect();
    let delta = s_cpu.near_reach_delta().unwrap();

    // Single-rank GPU: `max_verify_guesses() == 15`, 12-token `verify_tokens_near` + rollback.
    let mut gpu = DeepseekV41Cuda::load(&dev, &module, dir.path(), cfg.clone(), &weights, &tokenizer, 128).unwrap();
    assert_eq!(gpu.max_verify_guesses(), 15);
    let _ = gpu.prefill_tokens(&prompt, true).unwrap();
    let near_rows = gpu.verify_tokens_near(&cand12, delta).unwrap().expect("GPU must return Some");
    assert_eq!(near_rows.len(), cand12.len());
    gpu.commit_verified(4).unwrap();
    let gpu_after = gpu.step_token(25).unwrap();
    let mut s_gpu = Sampler::new(sampling);
    let got_picks: Vec<u32> = near_rows.iter().map(|r| s_gpu.pick_from_top(r)).collect();
    assert_eq!(got_picks, want_picks, "single-rank verify_tokens_near picks != CPU full verify_tokens");
    let after_diff = cpu_after.iter().zip(&gpu_after).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(after_diff < 5e-3, "post-12-token-rollback step diff {after_diff}");

    // Verify adaptive DSpark stopping truncates low-margin random-weight drafts cleanly and stays prefix-exact.
    let full_drafts = gpu.dspark_draft(25, 3).unwrap();
    assert_eq!(full_drafts.len(), 3);
    gpu.set_dspark_stop_ratios(0.95, 0.95);
    let pruned_drafts = gpu.dspark_draft(25, 3).unwrap();
    assert!(
        !pruned_drafts.is_empty() && pruned_drafts.len() < full_drafts.len(),
        "adaptive stop ratio 0.95 must prune low-margin drafts (got {:?} vs {:?})",
        pruned_drafts,
        full_drafts
    );
    assert_eq!(pruned_drafts[..], full_drafts[..pruned_drafts.len()]);
    gpu.set_dspark_stop_ratios(0.0, 0.0);

    // EP=3+TP=3 GPU: 12-token `verify_tokens_near` + rollback across 3 ranks.
    let comms = InProcessComm::new_group(3).unwrap();
    let mut handles = Vec::new();
    for comm in comms {
        let dir_p = dir.path().to_path_buf();
        let cfg_r = cfg.clone();
        let cand_r = cand12.clone();
        handles.push(std::thread::spawn(move || {
            let dev_r = CudaDevice::open(0).unwrap();
            let mod_r = Module::load_embedded(&dev_r).unwrap();
            let w_r = Weights::open_dir(&dir_p).unwrap();
            let t_r = Tokenizer::from_dir(&dir_p).unwrap();
            let mut g = DeepseekV41Cuda::load_with_comm(
                &dev_r,
                &mod_r,
                &dir_p,
                cfg_r.clone(),
                &w_r,
                &t_r,
                128,
                comm,
                EngramOpts::default(),
            )
            .unwrap();
            assert_eq!(g.max_verify_guesses(), 15);
            let _ = g.prefill_tokens(&prompt, true).unwrap();
            let rows = g.verify_tokens_near(&cand_r, delta).unwrap().expect("EP=3 GPU must return Some");
            g.commit_verified(4).unwrap();
            let after = g.step_token(25).unwrap();
            let mut sr = Sampler::new(sampling);
            let picks: Vec<u32> = rows.iter().map(|r| sr.pick_from_top(r)).collect();
            (picks, after)
        }));
    }
    for (r, h) in handles.into_iter().enumerate() {
        let (picks, after) = h.join().unwrap();
        assert_eq!(picks, want_picks, "EP=3 rank {r} verify_tokens_near picks != CPU");
        let diff = cpu_after.iter().zip(&after).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(diff < 5e-3, "EP=3 rank {r} post-rollback step diff {diff}");
    }
}

/// Verifies prefill kernels on GB10:
/// 1. `ds_fp8_tc_gemm_b128` vs `ds_fp8_tc_gemm_b64` at `rows=352, cols=256, batch=195` (both `acc=0` and `acc=1`).
/// 2. Coalesced `uint4` FP8-pack epilogue in `ds_mxfp4_fp8_tc_gate_up_silu_smem_64x64_pack` vs
///    `ds_mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack` across multi-tile experts (`batch=160`).
/// 3. `ds_hc_post_bf16` matches `ds_bf16_to_f32_vec` + `ds_hc_post` bit-for-bit.
#[test]
fn prefill_fp8_b128_coalesced_moe_and_hc_post_bf16_match_oracle() {
    use dluth_core::f32_to_bf16;

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    let mut rng_u = 0x3333_1214_u64;
    let mut next_u32 = || -> u32 {
        rng_u = rng_u.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng_u >> 32) as u32
    };
    let mut rng_f = 0x4444_1214_u64;
    let mut next_f32 = |scale: f32| -> f32 {
        rng_f = rng_f.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((((rng_f >> 32) as u32 as f64) / (u32::MAX as f64)) * 2.0 - 1.0) as f32 * scale
    };
    let upload = |bytes: &[u8]| {
        let b = dev.alloc(bytes.len().max(4)).unwrap();
        dev.upload(&b, bytes).unwrap();
        b
    };
    let upload_f32 = |v: &[f32]| {
        // SAFETY: `f32` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };
    let upload_u32 = |v: &[u32]| {
        // SAFETY: `u32` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };
    let upload_u64 = |v: &[u64]| {
        // SAFETY: `u64` has no padding bytes.
        upload(unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) })
    };
    let download_f32 = |b: &dluth_core::Buffer, n: usize| -> Vec<f32> {
        let mut raw = vec![0u8; n * 4];
        dev.download(b, &mut raw).unwrap();
        raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
    };

    // 1. `ds_fp8_tc_gemm_b128` vs `ds_fp8_tc_gemm_b64` (including non-multiple-of-128 rows & non-multiple-of-64 batch).
    for acc in [0u32, 1u32] {
        let (rows, cols, batch) = (352usize, 256usize, 195usize);
        let w_vals: Vec<u8> =
            (0..rows * cols).map(|_| ((next_u32() & 0x3f) as u8) | (((next_u32() & 1) as u8) << 7)).collect();
        let w_scales: Vec<u8> = (0..(rows / 32) * (cols / 32)).map(|_| 124 + (next_u32() % 5) as u8).collect();
        let x_e4m3: Vec<u8> =
            (0..batch * cols).map(|_| ((next_u32() & 0x3f) as u8) | (((next_u32() & 1) as u8) << 7)).collect();
        let x_scales: Vec<f32> =
            (0..batch * (cols / 32)).map(|_| 0.125f32 * (1u32 << (next_u32() % 3)) as f32).collect();
        let init: Vec<f32> = (0..batch * rows).map(|_| next_f32(1.0)).collect();

        let d_wv = upload(&w_vals);
        let d_ws = upload(&w_scales);
        let d_xe = upload(&x_e4m3);
        let d_xs = upload_f32(&x_scales);
        let d_ref = upload_f32(&init);
        let d_new = upload_f32(&init);
        let (mut wvp, mut wsp, mut xep, mut xsp) = (d_wv.handle, d_ws.handle, d_xe.handle, d_xs.handle);
        let (mut rp, mut np) = (d_ref.handle, d_new.handle);
        let (mut ru, mut cu, mut bu, mut accu) = (rows as u32, cols as u32, batch as u32, acc);
        let mut a_ref: [*mut c_void; 9] = [
            &mut wvp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xep as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut ru as *mut _ as *mut c_void,
            &mut cu as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut accu as *mut _ as *mut c_void,
        ];
        let mut a_new: [*mut c_void; 9] = [
            &mut wvp as *mut _ as *mut c_void,
            &mut wsp as *mut _ as *mut c_void,
            &mut xep as *mut _ as *mut c_void,
            &mut xsp as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut ru as *mut _ as *mut c_void,
            &mut cu as *mut _ as *mut c_void,
            &mut bu as *mut _ as *mut c_void,
            &mut accu as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[rows, cols]`, `[batch, cols]`, `[batch, rows]`.
        unsafe {
            module.kernel("ds_fp8_tc_gemm_b64").unwrap().launch(
                (ru.div_ceil(64), bu.div_ceil(64), 1),
                (128, 1, 1),
                &mut a_ref,
            )
        }
        .unwrap();
        // SAFETY: buffers sized for `[rows, cols]`, `[batch, cols]`, `[batch, rows]`.
        unsafe {
            module.kernel("ds_fp8_tc_gemm_b128").unwrap().launch(
                (ru.div_ceil(128), bu.div_ceil(64), 1),
                (256, 1, 1),
                &mut a_new,
            )
        }
        .unwrap();
        let v_ref = download_f32(&d_ref, batch * rows);
        let v_new = download_f32(&d_new, batch * rows);
        let max_diff = v_ref.iter().zip(&v_new).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "ds_fp8_tc_gemm_b128 (acc={acc}) max_diff {max_diff}");
    }

    // 2. Coalesced `64x64` vs `32x64` MXFP4 MoE pack + coalesced 32-lane `atomicAdd` down-projection
    //    at `batch=160` (expert 0: 140 tokens; expert 1: 95 tokens).
    {
        let (h, inter, batch, top_k, n_exp) = (512usize, 256usize, 160usize, 2usize, 4usize);
        let mut w1c_b = Vec::new();
        let mut w1s_b = Vec::new();
        let mut w3c_b = Vec::new();
        let mut w3s_b = Vec::new();
        let mut w2c_b = Vec::new();
        let mut w2s_b = Vec::new();
        for _ in 0..n_exp {
            let mk_c = |n: usize, next: &mut dyn FnMut() -> u32| -> Vec<u8> {
                (0..n).map(|_| (next() & 0xff) as u8).collect()
            };
            let mk_s = |n: usize, next: &mut dyn FnMut() -> u32| -> Vec<u8> {
                (0..n).map(|_| 124 + (next() % 4) as u8).collect()
            };
            w1c_b.push(upload(&mk_c(inter * h / 2, &mut next_u32)));
            w1s_b.push(upload(&mk_s(inter * h / 32, &mut next_u32)));
            w3c_b.push(upload(&mk_c(inter * h / 2, &mut next_u32)));
            w3s_b.push(upload(&mk_s(inter * h / 32, &mut next_u32)));
            w2c_b.push(upload(&mk_c(h * inter / 2, &mut next_u32)));
            w2s_b.push(upload(&mk_s(h * inter / 32, &mut next_u32)));
        }
        let p1c = upload_u64(&w1c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p1s = upload_u64(&w1s_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p3c = upload_u64(&w3c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p3s = upload_u64(&w3s_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p2c = upload_u64(&w2c_b.iter().map(|b| b.handle).collect::<Vec<_>>());
        let p2s = upload_u64(&w2s_b.iter().map(|b| b.handle).collect::<Vec<_>>());

        let x_e4m3: Vec<u8> =
            (0..batch * h).map(|_| ((next_u32() & 0x3f) as u8) | (((next_u32() & 1) as u8) << 7)).collect();
        let x_scales: Vec<f32> = (0..batch * (h / 32)).map(|_| 0.125f32 * (1u32 << (next_u32() % 3)) as f32).collect();
        let mut chosen_ids = Vec::with_capacity(batch * top_k);
        for t in 0..batch {
            chosen_ids.push(if t < 140 { 0 } else { 2 });
            chosen_ids.push(if t < 95 { 1 } else { 3 });
        }
        let chosen_wts: Vec<f32> = (0..batch * top_k).map(|i| 0.2 + 0.05 * (i % 5) as f32).collect();

        let d_xe = upload(&x_e4m3);
        let d_xs = upload_f32(&x_scales);
        let d_ids = upload_u32(&chosen_ids);
        let d_wts = upload_f32(&chosen_wts);
        let cap_grp = batch * top_k;
        let d_ge = dev.alloc(cap_grp * 4).unwrap();
        let d_gs = dev.alloc(cap_grp * 4).unwrap();
        let d_gc = dev.alloc(cap_grp * 4).unwrap();
        let d_gsl = dev.alloc(cap_grp * 4).unwrap();
        let d_gn = dev.alloc(4).unwrap();
        let d_t32e = dev.alloc(cap_grp * 4).unwrap();
        let d_t32s = dev.alloc(cap_grp * 4).unwrap();
        let d_t32c = dev.alloc(cap_grp * 4).unwrap();
        let d_t32n = dev.alloc(4).unwrap();
        let d_t64e = dev.alloc(cap_grp * 4).unwrap();
        let d_t64s = dev.alloc(cap_grp * 4).unwrap();
        let d_t64c = dev.alloc(cap_grp * 4).unwrap();
        let d_t64n = dev.alloc(4).unwrap();
        let d_ae_ref = dev.alloc(batch * top_k * inter).unwrap();
        let d_as_ref = dev.alloc(batch * top_k * inter / 32).unwrap();
        let d_ae_new = dev.alloc(batch * top_k * inter).unwrap();
        let d_as_new = dev.alloc(batch * top_k * inter / 32).unwrap();
        let d_out_ref = upload_f32(&vec![0.0f32; batch * h]);
        let d_out_new = upload_f32(&vec![0.0f32; batch * h]);

        let (mut bu, mut tku, mut offu, mut locu) = (batch as u32, top_k as u32, 0u32, n_exp as u32);
        let (mut hu, mut iu, mut lim) = (h as u32, inter as u32, 7.0f32);
        {
            let (mut ids, mut ge, mut gs, mut gc, mut gsl, mut gn) =
                (d_ids.handle, d_ge.handle, d_gs.handle, d_gc.handle, d_gsl.handle, d_gn.handle);
            let mut gargs: [*mut c_void; 10] = [
                &mut ids as *mut _ as *mut c_void,
                &mut bu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut locu as *mut _ as *mut c_void,
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `batch * top_k`.
            unsafe { module.kernel("ds_moe_group_tokens_par").unwrap().launch((1, 1, 1), (512, 1, 1), &mut gargs) }
                .unwrap();
        }
        let max_t32 = (n_exp + (batch * top_k) / 32) as u32;
        let max_t64 = (n_exp + (batch * top_k) / 64) as u32;
        {
            let (mut ge, mut gs, mut gc, mut gn) = (d_ge.handle, d_gs.handle, d_gc.handle, d_gn.handle);
            let (mut t32e, mut t32s, mut t32c, mut t32n) = (d_t32e.handle, d_t32s.handle, d_t32c.handle, d_t32n.handle);
            let (mut t64e, mut t64s, mut t64c, mut t64n) = (d_t64e.handle, d_t64s.handle, d_t64c.handle, d_t64n.handle);
            let mut bargs: [*mut c_void; 12] = [
                &mut ge as *mut _ as *mut c_void,
                &mut gs as *mut _ as *mut c_void,
                &mut gc as *mut _ as *mut c_void,
                &mut gn as *mut _ as *mut c_void,
                &mut t32e as *mut _ as *mut c_void,
                &mut t32s as *mut _ as *mut c_void,
                &mut t32c as *mut _ as *mut c_void,
                &mut t32n as *mut _ as *mut c_void,
                &mut t64e as *mut _ as *mut c_void,
                &mut t64s as *mut _ as *mut c_void,
                &mut t64c as *mut _ as *mut c_void,
                &mut t64n as *mut _ as *mut c_void,
            ];
            // SAFETY: tile tables sized for `batch * top_k`.
            unsafe { module.kernel("ds_moe_build_tiles_32_64").unwrap().launch((1, 1, 1), (1, 1, 1), &mut bargs) }
                .unwrap();
        }
        // 32x64 pack + 64x64 atomic down.
        {
            let (mut a1c, mut a1s, mut a3c, mut a3s) = (p1c.handle, p1s.handle, p3c.handle, p3s.handle);
            let (mut xe, mut xs, mut wts) = (d_xe.handle, d_xs.handle, d_wts.handle);
            let (mut te, mut ts, mut tc, mut gsl, mut tn) =
                (d_t32e.handle, d_t32s.handle, d_t32c.handle, d_gsl.handle, d_t32n.handle);
            let (mut ae, mut asc) = (d_ae_ref.handle, d_as_ref.handle);
            let mut args: [*mut c_void; 18] = [
                &mut a1c as *mut _ as *mut c_void,
                &mut a1s as *mut _ as *mut c_void,
                &mut a3c as *mut _ as *mut c_void,
                &mut a3s as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut wts as *mut _ as *mut c_void,
                &mut te as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut tc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut tn as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[160, 2, 256]`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_smem_32x64_pack").unwrap().launch(
                    (iu / 64, max_t32, 1),
                    (128, 1, 1),
                    &mut args,
                )
            }
            .unwrap();
            let (mut a2c, mut a2s, mut out) = (p2c.handle, p2s.handle, d_out_ref.handle);
            let (mut dte, mut dts, mut dtc, mut dtn) = (d_t64e.handle, d_t64s.handle, d_t64c.handle, d_t64n.handle);
            let mut dargs: [*mut c_void; 13] = [
                &mut a2c as *mut _ as *mut c_void,
                &mut a2s as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut dte as *mut _ as *mut c_void,
                &mut dts as *mut _ as *mut c_void,
                &mut dtc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut dtn as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
            ];
            // SAFETY: `d_out_ref` holds zeroed `[160, 512]`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_down_smem_64x64_atomic").unwrap().launch(
                    (hu / 64, max_t64, 1),
                    (128, 1, 1),
                    &mut dargs,
                )
            }
            .unwrap();
        }
        // 64x64 pack + 64x64 atomic down.
        {
            let (mut a1c, mut a1s, mut a3c, mut a3s) = (p1c.handle, p1s.handle, p3c.handle, p3s.handle);
            let (mut xe, mut xs, mut wts) = (d_xe.handle, d_xs.handle, d_wts.handle);
            let (mut te, mut ts, mut tc, mut gsl, mut tn) =
                (d_t64e.handle, d_t64s.handle, d_t64c.handle, d_gsl.handle, d_t64n.handle);
            let (mut ae, mut asc) = (d_ae_new.handle, d_as_new.handle);
            let mut args: [*mut c_void; 18] = [
                &mut a1c as *mut _ as *mut c_void,
                &mut a1s as *mut _ as *mut c_void,
                &mut a3c as *mut _ as *mut c_void,
                &mut a3s as *mut _ as *mut c_void,
                &mut xe as *mut _ as *mut c_void,
                &mut xs as *mut _ as *mut c_void,
                &mut wts as *mut _ as *mut c_void,
                &mut te as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut tc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut tn as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut lim as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[160, 2, 256]`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_gate_up_silu_smem_64x64_pack").unwrap().launch(
                    (iu / 64, max_t64, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            .unwrap();
            let (mut a2c, mut a2s, mut out) = (p2c.handle, p2s.handle, d_out_new.handle);
            let mut dargs: [*mut c_void; 13] = [
                &mut a2c as *mut _ as *mut c_void,
                &mut a2s as *mut _ as *mut c_void,
                &mut ae as *mut _ as *mut c_void,
                &mut asc as *mut _ as *mut c_void,
                &mut te as *mut _ as *mut c_void,
                &mut ts as *mut _ as *mut c_void,
                &mut tc as *mut _ as *mut c_void,
                &mut gsl as *mut _ as *mut c_void,
                &mut tn as *mut _ as *mut c_void,
                &mut out as *mut _ as *mut c_void,
                &mut hu as *mut _ as *mut c_void,
                &mut iu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
            ];
            // SAFETY: `d_out_new` holds zeroed `[160, 512]`.
            unsafe {
                module.kernel("ds_mxfp4_fp8_tc_down_smem_64x64_atomic").unwrap().launch(
                    (hu / 64, max_t64, 1),
                    (128, 1, 1),
                    &mut dargs,
                )
            }
            .unwrap();
        }
        let v_ref = download_f32(&d_out_ref, batch * h);
        let v_new = download_f32(&d_out_new, batch * h);
        let max_diff = v_ref.iter().zip(&v_new).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_diff < 1e-4, "coalesced 64x64 vs 32x64 MXFP4 MoE max_diff {max_diff}");
    }

    // 3. `ds_hc_post_bf16` matches `ds_bf16_to_f32_vec` + `ds_hc_post` bit-for-bit.
    {
        let (batch, hc, h) = (37usize, 4usize, 512usize);
        let sub_bf16: Vec<u8> = (0..batch * h).flat_map(|_| f32_to_bf16(next_f32(1.0)).to_le_bytes()).collect();
        let streams: Vec<f32> = (0..batch * hc * h).map(|_| next_f32(1.0)).collect();
        let post: Vec<f32> = (0..batch * hc).map(|_| next_f32(0.5)).collect();
        let comb: Vec<f32> = (0..batch * hc * hc).map(|_| next_f32(0.25)).collect();

        let d_sub_bf16 = upload(&sub_bf16);
        let d_sub_f32 = dev.alloc(batch * h * 4).unwrap();
        let d_streams = upload_f32(&streams);
        let d_post = upload_f32(&post);
        let d_comb = upload_f32(&comb);
        let d_ref = dev.alloc(batch * hc * h * 4).unwrap();
        let d_new = dev.alloc(batch * hc * h * 4).unwrap();

        let (mut bp, mut fp, mut tot) = (d_sub_bf16.handle, d_sub_f32.handle, (batch * h) as u32);
        let mut cargs: [*mut c_void; 3] =
            [&mut bp as *mut _ as *mut c_void, &mut fp as *mut _ as *mut c_void, &mut tot as *mut _ as *mut c_void];
        // SAFETY: `d_sub_bf16` and `d_sub_f32` hold `batch * h` elements.
        unsafe {
            module.kernel("ds_bf16_to_f32_vec").unwrap().launch((tot.div_ceil(1024), 1, 1), (256, 1, 1), &mut cargs)
        }
        .unwrap();

        let (mut sp, mut pp, mut cp, mut rp, mut np) =
            (d_streams.handle, d_post.handle, d_comb.handle, d_ref.handle, d_new.handle);
        let (mut hcu, mut hu) = (hc as u32, h as u32);
        let mut ref_args: [*mut c_void; 7] = [
            &mut fp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut rp as *mut _ as *mut c_void,
            &mut hcu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
        ];
        let mut new_args: [*mut c_void; 7] = [
            &mut bp as *mut _ as *mut c_void,
            &mut sp as *mut _ as *mut c_void,
            &mut pp as *mut _ as *mut c_void,
            &mut cp as *mut _ as *mut c_void,
            &mut np as *mut _ as *mut c_void,
            &mut hcu as *mut _ as *mut c_void,
            &mut hu as *mut _ as *mut c_void,
        ];
        // SAFETY: buffers sized for `[batch, hc, h]`.
        unsafe {
            module.kernel("ds_hc_post").unwrap().launch(
                (hu.div_ceil(256), hcu, batch as u32),
                (256, 1, 1),
                &mut ref_args,
            )
        }
        .unwrap();
        // SAFETY: buffers sized for `[batch, hc, h]` and `[batch, h]` BF16.
        unsafe {
            module.kernel("ds_hc_post_bf16").unwrap().launch(
                (hu.div_ceil(256), hcu, batch as u32),
                (256, 1, 1),
                &mut new_args,
            )
        }
        .unwrap();
        let v_ref = download_f32(&d_ref, batch * hc * h);
        let v_new = download_f32(&d_new, batch * hc * h);
        assert_eq!(v_new, v_ref, "ds_hc_post_bf16 must match ds_bf16_to_f32_vec + ds_hc_post bit-for-bit");
    }
}

#[test]
fn deepseek_v41_1m_footprint_fits_3x_gb10_and_scratch_stays_bounded() {
    let dir = fixture_dir();
    let mut cfg = load_config(&dir).unwrap();
    cfg.vocab_size = 129_280;
    cfg.hidden_size = 5120;
    cfg.num_hidden_layers = 43;
    cfg.num_attention_heads = 64;
    cfg.head_dim = 512;
    cfg.q_lora_rank = 1536;
    cfg.o_groups = 8;
    cfg.o_lora_rank = 1024;
    cfg.moe_intermediate_size = 2048;
    cfg.n_routed_experts = 384;
    cfg.num_experts_per_tok = 6;
    cfg.sliding_window = 128;
    cfg.kv_source_layer_ids = vec![2, 8, 14, 20];
    cfg.index_source_layer_ids = vec![2, 8, 14, 20, 24, 28, 32, 36];
    cfg.compress_ratios = {
        let mut r = vec![0; 43];
        for v in &mut r[2..20] {
            *v = 2;
        }
        for v in &mut r[20..40] {
            *v = 1;
        }
        r
    };
    cfg.index_n_heads = 32;
    cfg.index_head_dim = 128;
    cfg.index_topk = 512;
    cfg.candidate_source_layer_id = Some(20);
    cfg.candidate_topk_blocks = 2048;
    cfg.candidate_block_size = 8;
    cfg.hc_mult = 4;
    cfg.num_nextn_predict_layers = 3;
    cfg.dspark_block_size = 5;
    cfg.dspark_target_layer_ids = vec![37, 38, 39];
    cfg.dspark_markov_rank = 256;
    cfg.dspark_n_routed_experts = 128;
    cfg.dspark_num_experts_per_tok = 6;
    cfg.weight_format = dluth_model::deepseek_v41::DeepseekV41WeightFormat::Fp8Mxfp4;

    let gib = (1024 * 1024 * 1024) as f64;
    let w_512k = estimate_device_bytes(&cfg, 524_288, 3);
    let w_1m = estimate_device_bytes(&cfg, 1_048_576, 3);
    let s_512k = estimate_scratch_bytes(&cfg, 524_288, 3);
    let s_1m = estimate_scratch_bytes(&cfg, 1_048_576, 3);

    let kv_delta_gib = (w_1m - w_512k) as f64 / gib;
    let scratch_delta_gib = (s_1m - s_512k) as f64 / gib;
    let scratch_1m_gib = s_1m as f64 / gib;
    let total_1m_gib = (w_1m + s_1m) as f64 / gib;

    assert!(
        kv_delta_gib > 0.40 && kv_delta_gib < 0.55,
        "512K -> 1M compressed KV + indexer K delta must be ~0.47 GiB, got {kv_delta_gib:.3} GiB"
    );
    assert!(
        scratch_delta_gib < 0.12,
        "512K -> 1M scratch delta must stay under 0.12 GiB after 48-row scores cap, got {scratch_delta_gib:.3} GiB"
    );
    assert!(
        scratch_1m_gib < 2.05,
        "1M per-rank scratch must stay under 2.05 GiB after MAX_PREFILL_BATCH=2048 + scores cap, got {scratch_1m_gib:.3} GiB (512K={:.3} GiB)",
        s_512k as f64 / gib
    );
    assert!(total_1m_gib < 110.0, "1M per-rank total must fit on 3x GB10, got {total_1m_gib:.2} GiB");
}

#[test]
fn sharded_mxf4_indexer_and_3rank_ep3_match_single_rank_oracle() {
    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();

    // 1. Direct MXFP4 TC sharded indexer + sharded cand-block/topk pairs vs unsharded MXFP4 TC oracle.
    {
        let (ih, idim, sub, ratio, pos0) = (32usize, 128usize, 6usize, 1usize, 507usize);
        let max_comp = (pos0 + sub) / ratio; // 513 (non-multiple of 128, 8, and 3)
        let topk = 32usize;
        let block_size = 8usize;
        let topk_blocks = 12usize;
        let cand_cap = topk_blocks * block_size;
        let score_stride = max_comp.next_multiple_of(4);
        let block_stride = max_comp.div_ceil(block_size).next_multiple_of(4);
        let out_stride = topk + 4;
        let offset = 128usize;

        let mut rng = 0x51a7_d00d_cafe_babe_u64;
        let mut next_f32 = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (((rng >> 40) as f32) / (1u64 << 24) as f32) * 2.0 - 1.0
        };

        let iq_f32: Vec<f32> = (0..sub * ih * idim).map(|_| next_f32()).collect();
        let mut ik_f32: Vec<f32> = (0..max_comp * idim).map(|_| next_f32()).collect();
        // Copy identical keys across shard boundaries to force exact floating-point score ties.
        for &(src, dst) in &[(3usize, 173usize), (3usize, 345usize), (41usize, 211usize), (41usize, 400usize)] {
            let row = ik_f32[src * idim..(src + 1) * idim].to_vec();
            ik_f32[dst * idim..(dst + 1) * idim].copy_from_slice(&row);
        }
        let iw: Vec<f32> = (0..sub * ih).map(|_| next_f32().abs() * 0.1).collect();

        let to_bytes = |s: &[f32]| -> &[u8] {
            // SAFETY: `f32` has no padding bytes.
            unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
        };
        let d_iq_f32 = dev.alloc(iq_f32.len() * 4).unwrap();
        let d_ik_f32 = dev.alloc(ik_f32.len() * 4).unwrap();
        let d_iw = dev.alloc(iw.len() * 4).unwrap();
        dev.upload(&d_iq_f32, to_bytes(&iq_f32)).unwrap();
        dev.upload(&d_ik_f32, to_bytes(&ik_f32)).unwrap();
        dev.upload(&d_iw, to_bytes(&iw)).unwrap();

        // Pack `iq` and `ik` into MXFP4 (80 bytes / 128-dim row).
        let d_iq_mxf4 = dev.alloc(sub * ih * 80).unwrap();
        let d_ik_mxf4 = dev.alloc(max_comp * 80).unwrap();
        let k_pack = module.kernel("ds_act_quant_fp4_ue8m0_pack_rows").unwrap();
        for (src, dst, rows) in [(&d_iq_f32, &d_iq_mxf4, sub * ih), (&d_ik_f32, &d_ik_mxf4, max_comp)] {
            let (mut sp, mut dp, mut ru, mut du) = (src.handle, dst.handle, rows as u32, idim as u32);
            let mut args: [*mut c_void; 4] = [
                &mut sp as *mut _ as *mut c_void,
                &mut dp as *mut _ as *mut c_void,
                &mut ru as *mut _ as *mut c_void,
                &mut du as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `rows * idim` f32s -> `rows * 80` packed MXFP4 bytes.
            unsafe { k_pack.launch((ru, 1, 1), (128, 1, 1), &mut args) }.unwrap();
        }

        // Unsharded reference on GPU.
        let d_scores_ref = dev.alloc(sub * score_stride * 4).unwrap();
        let d_bscores_ref = dev.alloc(sub * block_stride * 4).unwrap();
        let d_cidxs_ref = dev.alloc(sub * cand_cap * 4).unwrap();
        let d_ccounts_ref = dev.alloc(sub * 4).unwrap();
        let d_topk_ref = dev.alloc(sub * out_stride * 4).unwrap();
        {
            let (mut iqp, mut ikp, mut iwp, mut scp) =
                (d_iq_mxf4.handle, d_ik_mxf4.handle, d_iw.handle, d_scores_ref.handle);
            let (mut ihu, mut subu, mut ssu, mut p0u, mut ratu) =
                (ih as u32, sub as u32, score_stride as u32, pos0 as u32, ratio as u32);
            let mut args: [*mut c_void; 9] = [
                &mut iqp as *mut _ as *mut c_void,
                &mut ikp as *mut _ as *mut c_void,
                &mut iwp as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut ihu as *mut _ as *mut c_void,
                &mut subu as *mut _ as *mut c_void,
                &mut ssu as *mut _ as *mut c_void,
                &mut p0u as *mut _ as *mut c_void,
                &mut ratu as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[sub, max_comp]`.
            unsafe {
                module.kernel("ds_indexer_scores_mxf4_tc").unwrap().launch(
                    ((max_comp as u32).div_ceil(128), 1, 1),
                    (256, 1, 1),
                    &mut args,
                )
            }
            .unwrap();
        }
        {
            let (mut scp, mut bsp, mut cip, mut ccp) =
                (d_scores_ref.handle, d_bscores_ref.handle, d_cidxs_ref.handle, d_ccounts_ref.handle);
            let (mut ssu, mut bsu, mut ccap, mut p0u, mut ratu, mut tkb, mut bsz) = (
                score_stride as u32,
                block_stride as u32,
                cand_cap as u32,
                pos0 as u32,
                ratio as u32,
                topk_blocks as u32,
                block_size as u32,
            );
            let mut args: [*mut c_void; 11] = [
                &mut scp as *mut _ as *mut c_void,
                &mut bsp as *mut _ as *mut c_void,
                &mut cip as *mut _ as *mut c_void,
                &mut ccp as *mut _ as *mut c_void,
                &mut ssu as *mut _ as *mut c_void,
                &mut bsu as *mut _ as *mut c_void,
                &mut ccap as *mut _ as *mut c_void,
                &mut p0u as *mut _ as *mut c_void,
                &mut ratu as *mut _ as *mut c_void,
                &mut tkb as *mut _ as *mut c_void,
                &mut bsz as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `sub` rows.
            unsafe {
                module.kernel("ds_select_candidate_blocks_batch").unwrap().launch(
                    (sub as u32, 1, 1),
                    (512, 1, 1),
                    &mut args,
                )
            }
            .unwrap();
        }
        {
            let (mut scp, mut cip, mut ccp, mut outp) = (d_scores_ref.handle, 0u64, 0u64, d_topk_ref.handle);
            let (mut ssu, mut ccap, mut osu, mut p0u, mut ratu, mut tku, mut offu, mut padu) = (
                score_stride as u32,
                cand_cap as u32,
                out_stride as u32,
                pos0 as u32,
                ratio as u32,
                topk as u32,
                offset as u32,
                topk as u32,
            );
            let mut args: [*mut c_void; 12] = [
                &mut scp as *mut _ as *mut c_void,
                &mut cip as *mut _ as *mut c_void,
                &mut ccp as *mut _ as *mut c_void,
                &mut outp as *mut _ as *mut c_void,
                &mut ssu as *mut _ as *mut c_void,
                &mut ccap as *mut _ as *mut c_void,
                &mut osu as *mut _ as *mut c_void,
                &mut p0u as *mut _ as *mut c_void,
                &mut ratu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut offu as *mut _ as *mut c_void,
                &mut padu as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `sub` rows.
            unsafe {
                module.kernel("ds_select_topk_compressed_batch").unwrap().launch(
                    (sub as u32, 1, 1),
                    (512, 1, 1),
                    &mut args,
                )
            }
            .unwrap();
        }

        let mut ref_cidxs_raw = vec![0u8; sub * cand_cap * 4];
        let mut ref_ccounts_raw = vec![0u8; sub * 4];
        let mut ref_topk_raw = vec![0u8; sub * out_stride * 4];
        dev.download(&d_cidxs_ref, &mut ref_cidxs_raw).unwrap();
        dev.download(&d_ccounts_ref, &mut ref_ccounts_raw).unwrap();
        dev.download(&d_topk_ref, &mut ref_topk_raw).unwrap();
        let ref_cidxs: Vec<i32> = ref_cidxs_raw.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();
        let ref_ccounts: Vec<u32> = ref_ccounts_raw.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        let ref_topk: Vec<i32> = ref_topk_raw.as_chunks::<4>().0.iter().map(|&c| i32::from_le_bytes(c)).collect();

        // Now run the 3-way sharded MXFP4 kernels across ranks 0, 1, 2 and merge.
        let ws = 3usize;
        let total_blks = max_comp.div_ceil(block_size);
        let d_scores_sh = dev.alloc(sub * score_stride * 4).unwrap();
        let d_bscores_sh = dev.alloc(sub * block_stride * 4).unwrap();
        let d_cand_pairs = dev.alloc(sub * topk_blocks * 8).unwrap();
        let d_topk_pairs = dev.alloc(sub * topk * 8).unwrap();
        let mut all_cand_pairs = Vec::with_capacity(ws * sub * topk_blocks * 2);
        let mut all_topk_pairs = Vec::with_capacity(ws * sub * topk * 2);

        for r in 0..ws {
            let base = total_blks / ws;
            let rem = total_blks % ws;
            let b_start = r * base + r.min(rem);
            let b_count = base + usize::from(r < rem);
            let k_start = (b_start * block_size).min(max_comp);
            let k_end = ((b_start + b_count) * block_size).min(max_comp);
            let local_max = k_end - k_start;

            let (mut iqp, mut ikp, mut iwp, mut scp) =
                (d_iq_mxf4.handle, d_ik_mxf4.handle, d_iw.handle, d_scores_sh.handle);
            let (mut ihu, mut subu, mut ssu, mut p0u, mut ratu, mut ksu, mut keu) =
                (ih as u32, sub as u32, score_stride as u32, pos0 as u32, ratio as u32, k_start as u32, k_end as u32);
            let mut sargs: [*mut c_void; 11] = [
                &mut iqp as *mut _ as *mut c_void,
                &mut ikp as *mut _ as *mut c_void,
                &mut iwp as *mut _ as *mut c_void,
                &mut scp as *mut _ as *mut c_void,
                &mut ihu as *mut _ as *mut c_void,
                &mut subu as *mut _ as *mut c_void,
                &mut ssu as *mut _ as *mut c_void,
                &mut p0u as *mut _ as *mut c_void,
                &mut ratu as *mut _ as *mut c_void,
                &mut ksu as *mut _ as *mut c_void,
                &mut keu as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `[sub, local_max]` at `[k_start, k_end)`.
            unsafe {
                module.kernel("ds_indexer_scores_mxf4_tc_shard").unwrap().launch(
                    ((local_max as u32).div_ceil(128), 1, 1),
                    (256, 1, 1),
                    &mut sargs,
                )
            }
            .unwrap();

            let (mut bsp, mut cpair_p) = (d_bscores_sh.handle, d_cand_pairs.handle);
            let (mut bsu, mut tkb, mut bsz) = (block_stride as u32, topk_blocks as u32, block_size as u32);
            let mut cargs: [*mut c_void; 11] = [
                &mut scp as *mut _ as *mut c_void,
                &mut bsp as *mut _ as *mut c_void,
                &mut cpair_p as *mut _ as *mut c_void,
                &mut ssu as *mut _ as *mut c_void,
                &mut bsu as *mut _ as *mut c_void,
                &mut p0u as *mut _ as *mut c_void,
                &mut ratu as *mut _ as *mut c_void,
                &mut tkb as *mut _ as *mut c_void,
                &mut bsz as *mut _ as *mut c_void,
                &mut ksu as *mut _ as *mut c_void,
                &mut keu as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `sub` rows.
            unsafe {
                module.kernel("ds_select_cand_block_pairs_shard_batch").unwrap().launch(
                    (sub as u32, 1, 1),
                    (512, 1, 1),
                    &mut cargs,
                )
            }
            .unwrap();

            let (mut tpair_p, mut tku) = (d_topk_pairs.handle, topk as u32);
            let mut targs: [*mut c_void; 8] = [
                &mut scp as *mut _ as *mut c_void,
                &mut tpair_p as *mut _ as *mut c_void,
                &mut ssu as *mut _ as *mut c_void,
                &mut p0u as *mut _ as *mut c_void,
                &mut ratu as *mut _ as *mut c_void,
                &mut tku as *mut _ as *mut c_void,
                &mut ksu as *mut _ as *mut c_void,
                &mut keu as *mut _ as *mut c_void,
            ];
            // SAFETY: buffers sized for `sub` rows.
            unsafe {
                module.kernel("ds_select_topk_pairs_shard_batch").unwrap().launch(
                    (sub as u32, 1, 1),
                    (512, 1, 1),
                    &mut targs,
                )
            }
            .unwrap();

            let mut raw_c = vec![0u8; sub * topk_blocks * 8];
            let mut raw_t = vec![0u8; sub * topk * 8];
            dev.download(&d_cand_pairs, &mut raw_c).unwrap();
            dev.download(&d_topk_pairs, &mut raw_t).unwrap();
            all_cand_pairs.extend(raw_c.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)));
            all_topk_pairs.extend(raw_t.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)));
        }

        // Verify exact bit-for-bit equality for every token in the sub-batch!
        for b in 0..sub {
            let comp_b = (pos0 + b + 1) / ratio;
            let mut cands: Vec<(f32, u32)> = Vec::new();
            for r in 0..ws {
                let base = r * sub * topk_blocks * 2 + b * topk_blocks * 2;
                for i in 0..topk_blocks {
                    let gb = all_cand_pairs[base + i * 2 + 1];
                    if gb != u32::MAX {
                        cands.push((f32::from_bits(all_cand_pairs[base + i * 2]), gb));
                    }
                }
            }
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            cands.truncate(topk_blocks.min(comp_b.div_ceil(block_size)));
            cands.retain(|&(s, _)| s > f32::NEG_INFINITY);
            cands.sort_unstable_by_key(|&(_, gb)| gb);
            let mut got_cands = Vec::new();
            for &(_, gb) in &cands {
                let lo = (gb as usize) * block_size;
                let hi = (lo + block_size).min(comp_b);
                for slot in lo..hi {
                    got_cands.push(slot as i32);
                }
            }
            let want_cnt = ref_ccounts[b] as usize;
            assert_eq!(got_cands.len(), want_cnt, "tok {b}: sharded cand count mismatch");
            assert_eq!(
                got_cands,
                &ref_cidxs[b * cand_cap..b * cand_cap + want_cnt],
                "tok {b}: sharded cand_idxs mismatch"
            );

            let mut slots: Vec<(f32, u32)> = Vec::new();
            for r in 0..ws {
                let base = r * sub * topk * 2 + b * topk * 2;
                for i in 0..topk {
                    let gi = all_topk_pairs[base + i * 2 + 1];
                    if gi != u32::MAX {
                        slots.push((f32::from_bits(all_topk_pairs[base + i * 2]), gi));
                    }
                }
            }
            slots.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            slots.truncate(topk.min(comp_b));
            slots.sort_unstable_by_key(|&(_, gi)| gi);
            let got_topk: Vec<i32> = slots
                .into_iter()
                .map(|(s, gi)| if s > f32::NEG_INFINITY { (gi as usize + offset) as i32 } else { -1 })
                .collect();
            assert_eq!(got_topk, &ref_topk[b * out_stride..b * out_stride + topk], "tok {b}: sharded topk mismatch");
        }
    }

    // 2. End-to-end 3-thread EP3 `DeepseekV41Cuda` with `set_shard_indexer_min_comp(1)` matches
    //    single-rank CPU oracle across both batched prefill and decode steps!
    {
        let dir = fixture_dir();
        let cfg = load_config(&dir).unwrap();
        let tok = Tokenizer::from_dir(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
        let prompt: Vec<u32> =
            golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
        let steps = golden["steps"].as_array().unwrap();

        let mut cpu = DeepseekV41Cpu::new(cfg.clone(), &weights, &tok, 64).unwrap();
        let mut cpu_logits = Vec::new();
        for &tid in &prompt {
            cpu_logits = cpu.step(tid).unwrap();
        }

        let group = InProcessComm::new_group(3).unwrap();
        let handles: Vec<_> = group
            .into_iter()
            .map(|comm| {
                let dir = dir.clone();
                let cfg = cfg.clone();
                let prompt = prompt.clone();
                let step_toks: Vec<u32> = steps.iter().map(|s| s["token"].as_u64().unwrap() as u32).collect();
                std::thread::spawn(move || {
                    let dev = CudaDevice::open(0).unwrap();
                    let module = Module::load_embedded(&dev).unwrap();
                    let tok = Tokenizer::from_dir(&dir).unwrap();
                    let weights = Weights::open_dir(&dir).unwrap();
                    let mut gpu = DeepseekV41Cuda::load_with_comm(
                        &dev,
                        &module,
                        &dir,
                        cfg,
                        &weights,
                        &tok,
                        64,
                        comm,
                        EngramOpts::default(),
                    )
                    .unwrap();
                    gpu.set_shard_indexer_min_comp(1);
                    let mut out = vec![gpu.prefill_tokens(&prompt, true).unwrap()];
                    for &t in &step_toks[..step_toks.len().saturating_sub(1)] {
                        out.push(gpu.step(t).unwrap());
                    }
                    out
                })
            })
            .collect();

        let rank_outputs: Vec<Vec<Vec<f32>>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (step_idx, step) in steps.iter().enumerate() {
            let gpu_lp = log_softmax(&rank_outputs[0][step_idx]);
            let cpu_lp = log_softmax(&cpu_logits);
            let max_diff = gpu_lp.iter().zip(&cpu_lp).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff <= 5e-4, "sharded EP3 step {step_idx}: GPU vs CPU max logprob diff {max_diff}");
            assert_eq!(
                rank_outputs[0][step_idx], rank_outputs[1][step_idx],
                "sharded EP3 rank 0 vs rank 1 logits must match bit-for-bit"
            );
            assert_eq!(
                rank_outputs[0][step_idx], rank_outputs[2][step_idx],
                "sharded EP3 rank 0 vs rank 2 logits must match bit-for-bit"
            );
            if step_idx + 1 < steps.len() {
                cpu_logits = cpu.step(step["token"].as_u64().unwrap() as u32).unwrap();
            }
        }
    }
}

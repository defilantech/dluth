//! CUDA vision encoder (`CudaQwen4Vision`) and multimodal 3D mRoPE Qwen4 parity tests
//! against the CPU oracle (`Qwen4Vision` + `Qwen4Cpu`) and PyTorch golden fixtures.

use dluth_cuda::qwen4::CudaQwen4Ops;
use dluth_cuda::vision::{estimate_vision_bytes, CudaQwen4Vision};
use dluth_cuda::{CudaDevice, Module};
use dluth_kernels::vision::GridThw;
use dluth_model::qwen4::{load_config, Qwen4, Qwen4Cpu, Qwen4Vision};
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::PathBuf;
use std::time::Instant;

fn fixture_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures").join(name)
}

fn parse_grids(val: &Value) -> Vec<GridThw> {
    val.as_array()
        .unwrap()
        .iter()
        .map(|g| {
            let a = g.as_array().unwrap();
            GridThw {
                t: a[0].as_u64().unwrap() as usize,
                h: a[1].as_u64().unwrap() as usize,
                w: a[2].as_u64().unwrap() as usize,
            }
        })
        .collect()
}

fn parse_f32s(val: &Value) -> Vec<f32> {
    val.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect()
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum_exp: f32 = logits.iter().map(|&x| (x - max).exp()).sum();
    let log_sum = max + sum_exp.ln();
    logits.iter().map(|&x| x - log_sum).collect()
}

fn argmax(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap()
}

#[test]
fn cuda_vision_matches_cpu_oracle_on_tiny_fixture() {
    let dir = fixture_dir("tiny-qwen4-vision");
    let cfg = load_config(&dir).expect("load vision config");
    let vcfg = cfg.vision.expect("vision_config");
    let weights = Weights::open_dir(&dir).expect("open vision weights");

    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("vision_golden.json")).unwrap()).unwrap();
    let grids = parse_grids(&golden["grid_thw"]);
    let patches = parse_f32s(&golden["patches"]);

    let cpu = Qwen4Vision::load(vcfg, &weights).expect("load CPU vision");
    let cpu_out = cpu.encode(&patches, &grids).expect("CPU vision encode");

    let dev = CudaDevice::open(0).expect("open CUDA device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");
    let gpu = CudaQwen4Vision::load(&dev, &module, vcfg, &weights).expect("load CUDA vision");
    assert_eq!(gpu.weight_bytes(), estimate_vision_bytes(&vcfg).unwrap());
    let gpu_out = gpu.encode(&patches, &grids).expect("CUDA vision encode");

    assert_eq!(gpu_out.len(), cpu_out.len());
    let mut max_err = 0.0f32;
    for (i, (&g, &c)) in gpu_out.iter().zip(&cpu_out).enumerate() {
        let err = (g - c).abs();
        max_err = max_err.max(err);
        assert!(err <= 1e-4 * (1.0 + c.abs()), "vision output mismatch at {i}: gpu {g} vs cpu {c} (err {err})");
    }
    eprintln!("cuda_vision_matches_cpu_oracle max_err={max_err:.3e}");
}

#[test]
fn cuda_multimodal_matches_cpu_and_pytorch_golden() {
    let dir = fixture_dir("tiny-qwen4-multimodal");
    let cfg = load_config(&dir).expect("load multimodal config");
    let vcfg = cfg.vision.expect("vision_config");
    let weights = Weights::open_dir(&dir).expect("open multimodal weights");

    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multimodal_golden.json")).unwrap()).unwrap();
    let prompt_ids: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_patches = parse_f32s(&golden["image_patches"]);
    let video_patches = parse_f32s(&golden["video_patches"]);
    let want_generated: Vec<u32> =
        golden["generated_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let want_top5 = golden["top5"].as_array().unwrap();

    let dev = CudaDevice::open(0).expect("open CUDA device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");
    let gpu_vis = CudaQwen4Vision::load(&dev, &module, vcfg, &weights).expect("load CUDA vision");
    let image_embeds = gpu_vis.encode(&image_patches, &image_grids).expect("encode image");
    let video_embeds = gpu_vis.encode(&video_patches, &video_grids).expect("encode video");

    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).expect("init CudaQwen4Ops");
    let mut gpu_model = Qwen4::with_ops(cfg.clone(), &weights, 64, ops).expect("create CUDA Qwen4");
    gpu_model
        .feed_multimodal(&prompt_ids, 0, &image_embeds, &image_grids, &video_embeds, &video_grids)
        .expect("CUDA feed_multimodal");

    // Also run CPU oracle for direct logit comparison.
    let cpu_vis = Qwen4Vision::load(vcfg, &weights).unwrap();
    let cpu_img = cpu_vis.encode(&image_patches, &image_grids).unwrap();
    let cpu_vid = cpu_vis.encode(&video_patches, &video_grids).unwrap();
    let mut cpu_model = Qwen4Cpu::new(cfg, &weights, 64).unwrap();
    cpu_model.feed_multimodal(&prompt_ids, 0, &cpu_img, &image_grids, &cpu_vid, &video_grids).unwrap();

    let tol = 5e-3f32;
    let mut max_ref_err = 0.0f32;
    let mut max_cpu_err = 0.0f32;
    let mut gpu_logits = gpu_model.next_scores().expect("CUDA prompt logits");
    let mut cpu_logits = cpu_model.next_scores().expect("CPU prompt logits");

    for (step, (&want_tok, top_entry)) in want_generated.iter().zip(want_top5).enumerate() {
        let got_tok = argmax(&gpu_logits);
        assert_eq!(got_tok, want_tok, "step {step}: CUDA top-1 {got_tok} != ref {want_tok}");
        let gpu_lps = log_softmax(&gpu_logits);
        let cpu_lps = log_softmax(&cpu_logits);
        let ids: Vec<usize> =
            top_entry["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        let ref_lps: Vec<f32> =
            top_entry["logprobs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        for (rank, (&id, &want_lp)) in ids.iter().zip(&ref_lps).enumerate() {
            let err = (gpu_lps[id] - want_lp).abs();
            let cpu_err = (gpu_lps[id] - cpu_lps[id]).abs();
            max_ref_err = max_ref_err.max(err);
            max_cpu_err = max_cpu_err.max(cpu_err);
            assert!(
                err <= tol,
                "step {step} rank {rank} token {id}: CUDA lp {} vs ref {want_lp} (err {err}, tol {tol})",
                gpu_lps[id]
            );
        }
        if step + 1 < want_generated.len() {
            let pos = prompt_ids.len() + step;
            gpu_logits = gpu_model.forward_token(want_tok, pos).expect("CUDA decode step");
            cpu_logits = cpu_model.forward_token(want_tok, pos).expect("CPU decode step");
        }
    }
    eprintln!("cuda_multimodal max_ref_err={max_ref_err:.3e}, max_cpu_err={max_cpu_err:.3e}");
}

#[test]
fn cuda_multimodal_snapshot_restore_and_multi_turn() {
    let dir = fixture_dir("tiny-qwen4-multimodal");
    let cfg = load_config(&dir).unwrap();
    let vcfg = cfg.vision.unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multimodal_golden.json")).unwrap()).unwrap();
    let prompt_ids: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_patches = parse_f32s(&golden["image_patches"]);
    let video_patches = parse_f32s(&golden["video_patches"]);

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let gpu_vis = CudaQwen4Vision::load(&dev, &module, vcfg, &weights).unwrap();
    let image_embeds = gpu_vis.encode(&image_patches, &image_grids).unwrap();
    let video_embeds = gpu_vis.encode(&video_patches, &video_grids).unwrap();

    // Single-pass multimodal prefill.
    let ops1 = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut single = Qwen4::with_ops(cfg.clone(), &weights, 64, ops1).unwrap();
    single.feed_multimodal(&prompt_ids, 0, &image_embeds, &image_grids, &video_embeds, &video_grids).unwrap();
    let want_logits = single.next_scores().unwrap();
    let next_tok = argmax(&want_logits);
    let want_next = single.forward_token(next_tok, prompt_ids.len()).unwrap();

    // Two-turn multimodal prefill with snapshot, text clobber, and restore in between.
    let cut = 11usize;
    let ops2 = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut multi = Qwen4::with_ops(cfg, &weights, 64, ops2).unwrap();
    multi.feed_multimodal(&prompt_ids[..cut], 0, &image_embeds, &image_grids, &[], &[]).unwrap();
    let snap = multi.snapshot().unwrap();
    multi.feed(&[4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], 0).unwrap();
    multi.restore(&snap).unwrap();
    multi.feed_multimodal(&prompt_ids[cut..], cut, &[], &[], &video_embeds, &video_grids).unwrap();
    let got_logits = multi.next_scores().unwrap();
    let got_next = multi.forward_token(next_tok, prompt_ids.len()).unwrap();

    let max_diff = got_logits
        .iter()
        .zip(&want_logits)
        .chain(got_next.iter().zip(&want_next))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 5e-3, "CUDA multi-turn snapshot/restore max logit diff {max_diff}");
}

#[test]
fn cuda_multimodal_cuda_graph_decode_and_verify_match_cpu_oracle() {
    let dir = fixture_dir("tiny-qwen4-multimodal");
    let cfg = load_config(&dir).unwrap();
    let vcfg = cfg.vision.unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multimodal_golden.json")).unwrap()).unwrap();
    let prompt_ids: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_patches = parse_f32s(&golden["image_patches"]);
    let video_patches = parse_f32s(&golden["video_patches"]);

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let gpu_vis = CudaQwen4Vision::load(&dev, &module, vcfg, &weights).unwrap();
    let image_embeds = gpu_vis.encode(&image_patches, &image_grids).unwrap();
    let video_embeds = gpu_vis.encode(&video_patches, &video_grids).unwrap();

    // CPU 3D mRoPE oracle across 24 generated tokens (crosses sparse boundary and multiple
    // sparse_block_size = 4 compressed-indexer blocks with rope_delta = -7).
    let cpu_vis = Qwen4Vision::load(vcfg, &weights).unwrap();
    let cpu_img = cpu_vis.encode(&image_patches, &image_grids).unwrap();
    let cpu_vid = cpu_vis.encode(&video_patches, &video_grids).unwrap();
    let mut cpu_model = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    cpu_model.feed_multimodal(&prompt_ids, 0, &cpu_img, &image_grids, &cpu_vid, &video_grids).unwrap();
    assert!(cpu_model.rope_delta() < 0, "fixture must exercise non-zero rope_delta");

    let steps = 24usize;
    let mut cpu_tokens = Vec::with_capacity(steps);
    let mut cpu_logits = cpu_model.next_scores().unwrap();
    for step in 0..steps {
        let tok = argmax(&cpu_logits);
        cpu_tokens.push(tok);
        if step + 1 < steps {
            cpu_logits = cpu_model.forward_token(tok, prompt_ids.len() + step).unwrap();
        }
    }
    let cpu_final_lps = log_softmax(&cpu_logits);

    // 1. CUDA single-token decode (warms up, captures, and replays step_one CUDA graph with
    //    shifted d_rope_pos across multiple compressed-indexer block completions).
    let ops1 = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut gpu_step = Qwen4::with_ops(cfg.clone(), &weights, 128, ops1).unwrap();
    gpu_step.feed_multimodal(&prompt_ids, 0, &image_embeds, &image_grids, &video_embeds, &video_grids).unwrap();
    let mut gpu_step_tokens = Vec::with_capacity(steps);
    let mut gpu_logits = gpu_step.next_scores().unwrap();
    for step in 0..steps {
        let tok = argmax(&gpu_logits);
        gpu_step_tokens.push(tok);
        if step + 1 < steps {
            gpu_logits = gpu_step.forward_token(tok, prompt_ids.len() + step).unwrap();
        }
    }
    assert_eq!(gpu_step_tokens, cpu_tokens, "CUDA-graph multimodal single-token decode diverged from CPU oracle");
    let step_max_lp_err =
        log_softmax(&gpu_logits).iter().zip(&cpu_final_lps).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(step_max_lp_err < 5e-3, "CUDA-graph step_one final logprob err {step_max_lp_err}");

    // 2. CUDA speculative verify_batch (warms up, captures, and replays verify_batch CUDA graph
    //    with shifted d_rope_pos, exercising both full accepts and partial rollbacks via
    //    rollback_after_step_shifted).
    let ops2 = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
    let mut gpu_verify = Qwen4::with_ops(cfg.clone(), &weights, 128, ops2).unwrap();
    gpu_verify.feed_multimodal(&prompt_ids, 0, &image_embeds, &image_grids, &video_embeds, &video_grids).unwrap();
    let mut text = prompt_ids.clone();
    let mut call_idx = 0usize;
    let oracle_ref = &cpu_tokens;
    let prompt_len = prompt_ids.len();
    let stats = gpu_verify
        .continue_with_proposer(
            &mut text,
            steps,
            u32::MAX,
            3,
            &mut |so_far, room| {
                let gen_so_far = so_far.len() - prompt_len;
                call_idx += 1;
                // Alternate perfect drafts (full accept) with partial matches (rollback).
                let mut drafts = Vec::with_capacity(room);
                for j in 0..room {
                    let want = oracle_ref.get(gen_so_far + j).copied().unwrap_or(1);
                    if call_idx.is_multiple_of(2) && j == 1 {
                        drafts.push((want + 1) % (cfg.vocab_size as u32));
                    } else {
                        drafts.push(want);
                    }
                }
                drafts
            },
            &mut argmax,
            &mut |_| true,
        )
        .unwrap();
    assert!(stats.drafted > 0 && stats.accepted > 0, "verify test must exercise drafted accepts: {stats:?}");
    assert_eq!(
        &text[prompt_len..],
        cpu_tokens.as_slice(),
        "CUDA-graph multimodal verify_batch + rollback diverged from CPU oracle"
    );

    // Final token fed into gpu_verify's position must also match CPU logits and support a
    // subsequent multimodal turn (confirming `pos_thw` stayed aligned through verify commits).
    let last_tok = *text.last().unwrap();
    let verify_final_logits = gpu_verify.forward_token(last_tok, prompt_len + steps - 1).unwrap();
    let cpu_after = cpu_model.forward_token(last_tok, prompt_len + steps - 1).unwrap();
    let verify_max_lp_err = log_softmax(&verify_final_logits)
        .iter()
        .zip(log_softmax(&cpu_after))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(verify_max_lp_err < 5e-3, "CUDA-graph verify_batch final logprob err {verify_max_lp_err}");
    eprintln!(
        "cuda_multimodal_cuda_graph_decode_and_verify: step_lp_err={step_max_lp_err:.3e}, verify_lp_err={verify_max_lp_err:.3e}, stats={stats:?}"
    );
}

#[test]
fn cuda_multimodal_batched_prefill_with_mtp_matches_cpu_oracle() {
    use dluth_core::f32_to_bf16;
    use serde_json::{json, Map};

    let src = fixture_dir("tiny-qwen4-multimodal");
    let tmp = std::env::temp_dir().join(format!("dluth-mm-mtp-{}-{}", std::process::id(), 1));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _guard = Cleanup(tmp.clone());

    for entry in std::fs::read_dir(&src).unwrap() {
        let entry = entry.unwrap();
        if entry.file_type().unwrap().is_file() {
            std::fs::copy(entry.path(), tmp.join(entry.file_name())).unwrap();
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
    std::fs::write(tmp.join("config.json"), serde_json::to_string_pretty(&doc).unwrap()).unwrap();

    let cfg = load_config(&tmp).unwrap();
    let vcfg = cfg.vision.unwrap();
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
    let mut file = Vec::with_capacity(8 + hb.len() + data.len());
    file.extend_from_slice(&(hb.len() as u64).to_le_bytes());
    file.extend_from_slice(&hb);
    file.extend_from_slice(&data);
    std::fs::write(tmp.join("model.safetensors"), &file).unwrap();

    let weights = Weights::open_dir(&tmp).unwrap();
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(src.join("multimodal_golden.json")).unwrap()).unwrap();
    let prompt_ids: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_patches = parse_f32s(&golden["image_patches"]);
    let video_patches = parse_f32s(&golden["video_patches"]);

    let cpu_vis = Qwen4Vision::load(vcfg, &weights).unwrap();
    let cpu_img = cpu_vis.encode(&image_patches, &image_grids).unwrap();
    let cpu_vid = cpu_vis.encode(&video_patches, &video_grids).unwrap();
    let mut cpu = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    cpu.set_mtp_active(true).unwrap();
    cpu.feed_multimodal(&prompt_ids, 0, &cpu_img, &image_grids, &cpu_vid, &video_grids).unwrap();
    let mut want = prompt_ids.clone();
    let cpu_stats = cpu.continue_drafted(&mut want, 12, u32::MAX, 2, &mut argmax, &mut |_| true).unwrap();

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    let gpu_vis = CudaQwen4Vision::load(&dev, &module, vcfg, &weights).unwrap();
    let gpu_img = gpu_vis.encode(&image_patches, &image_grids).unwrap();
    let gpu_vid = gpu_vis.encode(&video_patches, &video_grids).unwrap();
    let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &tmp).unwrap();
    let mut gpu = Qwen4::with_ops(cfg, &weights, 128, ops).unwrap();
    gpu.set_mtp_active(true).unwrap();
    gpu.feed_multimodal(&prompt_ids, 0, &gpu_img, &image_grids, &gpu_vid, &video_grids).unwrap();
    let mut got = prompt_ids.clone();
    let gpu_stats = gpu.continue_drafted(&mut got, 12, u32::MAX, 2, &mut argmax, &mut |_| true).unwrap();

    assert_eq!(got, want, "CUDA batched multimodal prefill with MTP diverged from CPU oracle");
    assert!(gpu_stats.drafted > 0, "MTP must propose draft tokens after multimodal prefill");
    assert_eq!(
        gpu_stats.accepted, cpu_stats.accepted,
        "CUDA MTP acceptance after batched multimodal prefill must match CPU oracle"
    );
}

#[test]
#[ignore = "requires DLUTH_QWEN4_35B_A3B checkpoint on a GB10"]
fn real_qwen4_vision_cuda_matches_cpu_and_benchmarks() {
    let Ok(dir_str) = std::env::var("DLUTH_QWEN4_35B_A3B") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B not set");
        return;
    };
    let dir = PathBuf::from(dir_str);
    let cfg = load_config(&dir).expect("load real Qwen4 config");
    let vcfg = cfg.vision.expect("real Qwen4 must carry vision_config");
    let weights = Weights::open_dir(&dir).expect("open real Qwen4 weights");

    let dev = CudaDevice::open(0).expect("open CUDA device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");
    let t0 = Instant::now();
    let gpu = CudaQwen4Vision::load(&dev, &module, vcfg, &weights).expect("load CUDA vision");
    eprintln!(
        "real Qwen4 vision loaded {:.1} MB in {:.2} s",
        gpu.weight_bytes() as f64 / 1e6,
        t0.elapsed().as_secs_f64()
    );

    // 1. Parity check vs CPU oracle on a 128x128 image (64 patches -> 16 merged tokens).
    let patch_dim = vcfg.kernel_config().patch_dim();
    let small_grid = [GridThw { t: 1, h: 8, w: 8 }];
    let small_patches: Vec<f32> = (0..64 * patch_dim).map(|i| ((i as f32) * 0.017).sin() * 0.5).collect();
    let cpu = Qwen4Vision::load(vcfg, &weights).expect("load CPU vision");
    let cpu_out = cpu.encode(&small_patches, &small_grid).expect("CPU encode");
    let gpu_out = gpu.encode(&small_patches, &small_grid).expect("CUDA encode");
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (&g, &c) in gpu_out.iter().zip(&cpu_out) {
        let abs = (g - c).abs();
        max_abs = max_abs.max(abs);
        max_rel = max_rel.max(abs / (1.0 + c.abs()));
    }
    eprintln!("real 27-block ViT parity (128x128, 64 patches): max_abs={max_abs:.3e}, max_rel={max_rel:.3e}");
    assert!(max_rel <= 5e-3, "real 27-block ViT parity drift: max_rel={max_rel}");

    // 2. Benchmark 1024x1024 (4,096 patches -> 1,024 tokens) and 1920x1088 (8,160 patches -> 2,040 tokens).
    for (label, h, w) in [("1024x1024", 64usize, 64usize), ("1920x1088", 68usize, 120usize)] {
        let n = h * w;
        let patches: Vec<f32> = (0..n * patch_dim).map(|i| ((i % 251) as f32 - 125.0) * 0.004).collect();
        let grid = [GridThw { t: 1, h, w }];
        // Warmup
        let _ = gpu.encode(&patches, &grid).expect("warmup");
        let start = Instant::now();
        let out = gpu.encode(&patches, &grid).expect("bench");
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        eprintln!("real Qwen4 ViT {label} ({n} patches -> {} tokens): {ms:.2} ms", out.len() / vcfg.out_hidden_size);
    }
}

#[test]
fn cuda_multi_slot_mixed_multimodal_and_text_batched_decode_matches_cpu() {
    let dir = fixture_dir("tiny-qwen4-multimodal");
    let cfg = load_config(&dir).unwrap();
    let vcfg = cfg.vision.unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value =
        serde_json::from_str(&std::fs::read_to_string(dir.join("multimodal_golden.json")).unwrap()).unwrap();
    let prompt_ids: Vec<u32> =
        golden["prompt_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let image_grids = parse_grids(&golden["image_grid_thw"]);
    let video_grids = parse_grids(&golden["video_grid_thw"]);
    let image_patches = parse_f32s(&golden["image_patches"]);
    let video_patches = parse_f32s(&golden["video_patches"]);
    let text_prompt: Vec<u32> = (0..18).map(|i| ((i * 7 + 5) % cfg.vocab_size) as u32).collect();

    let cpu_vis = Qwen4Vision::load(vcfg, &weights).unwrap();
    let cpu_img = cpu_vis.encode(&image_patches, &image_grids).unwrap();
    let cpu_vid = cpu_vis.encode(&video_patches, &video_grids).unwrap();
    let mut cpu_mm = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    cpu_mm.feed_multimodal(&prompt_ids, 0, &cpu_img, &image_grids, &cpu_vid, &video_grids).unwrap();
    assert!(cpu_mm.rope_delta() < 0, "multimodal slot must have non-zero rope_delta");
    let mut cpu_txt = Qwen4Cpu::new(cfg.clone(), &weights, 128).unwrap();
    cpu_txt.feed(&text_prompt, 0).unwrap();

    let dev = CudaDevice::open(0).unwrap();
    let module = Module::load_embedded(&dev).unwrap();
    {
        let gpu_vis = CudaQwen4Vision::load(&dev, &module, vcfg, &weights).unwrap();
        let gpu_img = gpu_vis.encode(&image_patches, &image_grids).unwrap();
        let gpu_vid = gpu_vis.encode(&video_patches, &video_grids).unwrap();
        let ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut gpu = Qwen4::with_slots(cfg.clone(), &weights, 128, 2, ops).unwrap();
        gpu.feed_slot_multimodal(0, &prompt_ids, 0, &gpu_img, &image_grids, &gpu_vid, &video_grids).unwrap();
        gpu.feed_slot(1, &text_prompt, 0).unwrap();

        let ops_solo = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &dir).unwrap();
        let mut gpu_solo_mm = Qwen4::with_ops(cfg.clone(), &weights, 128, ops_solo).unwrap();
        gpu_solo_mm.feed_multimodal(&prompt_ids, 0, &gpu_img, &image_grids, &gpu_vid, &video_grids).unwrap();

        let mut next_mm = argmax(&cpu_mm.next_scores().unwrap());
        let mut next_txt = argmax(&cpu_txt.next_scores().unwrap());

        // Step 16 tokens concurrently so slot 0 crosses past uniform_mrope_from into
        // `CudaQwen4Ops::step_batch_slots` alongside pure-text slot 1.
        let mut last_mm_lp_err = 0.0f32;
        for step in 0..16 {
            let got = gpu.decode_slots(&[(0, next_mm), (1, next_txt)]).unwrap();
            let p_mm = cpu_mm.next_position();
            let want_mm = cpu_mm.forward_token(next_mm, p_mm).unwrap();
            let solo_mm = gpu_solo_mm.forward_token(next_mm, p_mm).unwrap();
            let p_txt = cpu_txt.next_position();
            let want_txt = cpu_txt.forward_token(next_txt, p_txt).unwrap();

            let batched_vs_solo_mm = got[0].iter().zip(&solo_mm).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(
                batched_vs_solo_mm < 2e-4,
                "step {step} batched GPU multimodal diverged from solo GPU by {batched_vs_solo_mm}"
            );
            last_mm_lp_err = log_softmax(&got[0])
                .iter()
                .zip(log_softmax(&want_mm))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let err_txt = log_softmax(&got[1])
                .iter()
                .zip(log_softmax(&want_txt))
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(err_txt < 5e-3, "step {step} text slot max logprob err {err_txt}");
            assert_eq!(argmax(&got[0]), argmax(&want_mm), "step {step} multimodal greedy mismatch");
            assert_eq!(argmax(&got[1]), argmax(&want_txt), "step {step} text greedy mismatch");
            next_mm = argmax(&want_mm);
            next_txt = argmax(&want_txt);
        }
        assert!(last_mm_lp_err < 5e-3, "final multimodal slot max logprob err {last_mm_lp_err}");
    }
    assert_eq!(dev.live_buffers(), 0, "leaked device buffers after mixed multimodal batched decode");
}

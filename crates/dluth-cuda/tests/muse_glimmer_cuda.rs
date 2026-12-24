//! GPU parity and benchmark tests for `CudaMuseGlimmerOps` on GB10 (`sm_121a`).

use dluth_cuda::muse_glimmer::CudaMuseGlimmerOps;
use dluth_cuda::{CudaDevice, Module};
use dluth_model::muse_glimmer::{load_config, single_turn_prompt, MuseGlimmer, MuseGlimmerCpu, MuseGlimmerEffort};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::time::Instant;

fn log_softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = x.iter().map(|v| (v - max).exp()).sum::<f32>().ln();
    x.iter().map(|v| v - max - log_sum).collect()
}

fn tiny_fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-muse-glimmer")
}

#[test]
fn tiny_muse_glimmer_cuda_matches_cpu_oracle_and_golden() {
    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");

    let dir = tiny_fixture_dir();
    let cfg = load_config(&dir).unwrap();
    let weights = Weights::open_dir(&dir).unwrap();
    let golden: Value = serde_json::from_slice(&std::fs::read(dir.join("golden.json")).unwrap()).unwrap();
    let prompt: Vec<u32> = golden["prompt"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let steps = golden["steps"].as_array().unwrap();

    let mut cpu = MuseGlimmerCpu::new(cfg.clone(), &weights, 64).unwrap();
    let mut gpu = MuseGlimmer::from_ops(CudaMuseGlimmerOps::new(&dev, &module, cfg.clone(), &weights, 64).unwrap());

    // Raw un-normed embedding parity (needed for DFlash-2).
    let mut raw_cpu = vec![0.0f32; cfg.hidden_size];
    let mut raw_gpu = vec![0.0f32; cfg.hidden_size];
    cpu.raw_embed(cfg.bos_token_id, &mut raw_cpu).unwrap();
    gpu.raw_embed(cfg.bos_token_id, &mut raw_gpu).unwrap();
    for (i, (&c, &g)) in raw_cpu.iter().zip(&raw_gpu).enumerate() {
        assert!((c - g).abs() <= 1e-6, "raw_embed[{i}]: cpu={c} gpu={g}");
    }

    // Batched prefill + 6 decode steps (exercises sliding-window ring wrap-around).
    let mut cpu_logits = cpu.step_batch(&prompt).unwrap();
    let mut gpu_logits = gpu.step_batch(&prompt).unwrap();
    let mut max_lp_diff = 0.0f32;

    for (step_idx, step) in steps.iter().enumerate() {
        let lp_cpu = log_softmax(&cpu_logits);
        let lp_gpu = log_softmax(&gpu_logits);
        let want_tok = step["token"].as_u64().unwrap() as u32;
        let got_tok = lp_gpu.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        assert_eq!(got_tok, want_tok, "step {step_idx}: GPU top token {got_tok} != {want_tok}");

        let top_ids: Vec<usize> =
            step["top_ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as usize).collect();
        for &id in &top_ids {
            let diff = (lp_gpu[id] - lp_cpu[id]).abs();
            max_lp_diff = max_lp_diff.max(diff);
            // GPU stores KV in BF16 (matching Muse-Glimmer serving spec) while CPU oracle keeps KV
            // in F32; measured max top-5 drift on the tiny random-weight model is ~0.007.
            assert!(
                diff <= 0.02,
                "step {step_idx} token {id}: gpu logprob {} vs cpu {} (diff {diff})",
                lp_gpu[id],
                lp_cpu[id]
            );
        }
        if step_idx + 1 < steps.len() {
            cpu_logits = cpu.step(want_tok).unwrap();
            gpu_logits = gpu.step(want_tok).unwrap();
        }
    }

    // Single-token GPU stepping must agree with batched prefill GPU stepping.
    let mut gpu_single = MuseGlimmer::from_ops(CudaMuseGlimmerOps::new(&dev, &module, cfg, &weights, 64).unwrap());
    let mut single_logits = Vec::new();
    for &tid in &prompt {
        single_logits = gpu_single.step(tid).unwrap();
    }
    gpu.reset();
    let batch_logits = gpu.step_batch(&prompt).unwrap();
    for (i, (&a, &b)) in single_logits.iter().zip(&batch_logits).enumerate() {
        assert!((a - b).abs() <= 1e-4, "batch vs single logit[{i}]: {a} vs {b}");
    }
    eprintln!("tiny_muse_glimmer_cuda: max top-5 logprob diff vs CPU = {max_lp_diff:.6}");
}

#[test]
fn tiny_muse_glimmer_cuda_dflash2_matches_cpu_oracle() {
    use dluth_core::f32_to_bf16;
    use dluth_model::muse_glimmer::{load_dflash2_config, CpuMuseGlimmerDFlash, CpuMuseGlimmerOps};

    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");

    let target_dir = tiny_fixture_dir();
    let cfg = load_config(&target_dir).unwrap();
    let target_w = Weights::open_dir(&target_dir).unwrap();

    // Build a deterministic tiny NVFP4 non-causal DFlash-2 draft checkpoint in a temp dir.
    let tmp = std::env::temp_dir().join(format!("dluth-cuda-mg-dflash2-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let h = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let (heads, kv_heads, hd) = (4usize, 2usize, 16usize);
    let (q_w, kv_w) = (heads * hd, kv_heads * hd);
    let (block_size, ksz, gsz) = (4usize, 2usize, 16usize);
    let conv_out = 2 * ksz * (h / gsz);
    let (rank, top_k) = (8usize, 4usize);
    let taps = [1usize, 3usize];

    let dcfg_json = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "intermediate_size": inter,
        "num_hidden_layers": 2,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": hd,
        "rms_norm_eps": 1e-5,
        "rope_parameters": { "rope_theta": 500000.0, "rope_type": "default" },
        "vocab_size": cfg.vocab_size,
        "hidden_act": "silu",
        "attention_bias": false,
        "tie_word_embeddings": false,
        "is_causal": false,
        "num_target_layers": cfg.num_hidden_layers,
        "sliding_window": 6,
        "use_sliding_window": true,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "dflash_config": {
            "block_size": block_size,
            "mask_token_id": 0,
            "target_layer_ids": taps,
            "conv_kernel_size": ksz,
            "conv_group_size": gsz,
            "selector_rank": rank,
            "selector_top_k": top_k
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "W4A16_NVFP4",
            "group_size": 16,
            "kv_cache_quant_algo": null
        }
    });
    std::fs::write(tmp.join("config.json"), dcfg_json.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let add_raw = |header: &mut serde_json::Map<String, Value>,
                   data: &mut Vec<u8>,
                   name: &str,
                   dtype: &str,
                   shape: &[usize],
                   bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    };
    let add_bf16 =
        |header: &mut serde_json::Map<String, Value>, data: &mut Vec<u8>, name: &str, shape: &[usize], val: f32| {
            let n: usize = shape.iter().product();
            let raw: Vec<u8> = (0..n).flat_map(|_| f32_to_bf16(val).to_le_bytes()).collect();
            add_raw(header, data, name, "BF16", shape, &raw);
        };
    let add_nvfp4 = |header: &mut serde_json::Map<String, Value>,
                     data: &mut Vec<u8>,
                     prefix: &str,
                     rows: usize,
                     cols: usize,
                     seed: u8,
                     s2: f32| {
        let codes: Vec<u8> = (0..rows * (cols / 2))
            .map(|i| {
                let row = i / (cols / 2);
                let col = i % (cols / 2);
                let lo = ((row * 13 + col * 7 + seed as usize * 5) % 16) as u8;
                let hi = ((row * 17 + col * 11 + seed as usize * 3) % 16) as u8;
                (hi << 4) | lo
            })
            .collect();
        let scales = vec![0x38u8; rows * (cols / 16)];
        let scale2 = s2.to_le_bytes();
        add_raw(header, data, &format!("{prefix}.weight"), "U8", &[rows, cols / 2], &codes);
        add_raw(header, data, &format!("{prefix}.weight_scale"), "F8_E4M3", &[rows, cols / 16], &scales);
        add_raw(header, data, &format!("{prefix}.weight_scale_2"), "F32", &[], &scale2);
    };

    add_nvfp4(&mut header, &mut data, "fc", h, taps.len() * h, 1, 0.25);
    add_bf16(&mut header, &mut data, "hidden_norm.weight", &[h], 1.0);
    add_bf16(&mut header, &mut data, "norm.weight", &[h], 1.0);
    add_bf16(&mut header, &mut data, "candidate_selector.hidden_projection.weight", &[rank, h], 0.02);
    add_bf16(&mut header, &mut data, "candidate_selector.predecessor_codebook", &[cfg.vocab_size, rank], 0.01);
    add_bf16(&mut header, &mut data, "candidate_selector.successor_codebook", &[cfg.vocab_size, rank], 0.01);
    for i in 0..2 {
        let p = format!("layers.{i}");
        add_bf16(&mut header, &mut data, &format!("{p}.input_layernorm.weight"), &[h], 1.0);
        add_bf16(&mut header, &mut data, &format!("{p}.post_attention_layernorm.weight"), &[h], 1.0);
        add_nvfp4(&mut header, &mut data, &format!("{p}.self_attn.q_proj"), q_w, h, 2 + i as u8, 0.25);
        add_nvfp4(&mut header, &mut data, &format!("{p}.self_attn.k_proj"), kv_w, h, 3 + i as u8, 0.25);
        add_nvfp4(&mut header, &mut data, &format!("{p}.self_attn.v_proj"), kv_w, h, 4 + i as u8, 1.0);
        add_nvfp4(&mut header, &mut data, &format!("{p}.self_attn.o_proj"), h, q_w, 5 + i as u8, 1.0);
        add_bf16(&mut header, &mut data, &format!("{p}.self_attn.q_norm.weight"), &[hd], 1.0);
        add_bf16(&mut header, &mut data, &format!("{p}.self_attn.k_norm.weight"), &[hd], 1.0);
        add_bf16(&mut header, &mut data, &format!("{p}.attention_conv.base_kernel"), &[2, ksz, h], 0.5);
        add_bf16(&mut header, &mut data, &format!("{p}.attention_conv.kernel_projection.weight"), &[conv_out, h], 0.01);
        add_nvfp4(&mut header, &mut data, &format!("{p}.mlp.gate_proj"), inter, h, 6 + i as u8, 0.05);
        add_nvfp4(&mut header, &mut data, &format!("{p}.mlp.up_proj"), inter, h, 7 + i as u8, 0.05);
        add_nvfp4(&mut header, &mut data, &format!("{p}.mlp.down_proj"), h, inter, 8 + i as u8, 0.05);
        add_bf16(&mut header, &mut data, &format!("{p}.mlp_conv.base_kernel"), &[2, ksz, h], 0.5);
        add_bf16(&mut header, &mut data, &format!("{p}.mlp_conv.kernel_projection.weight"), &[conv_out, h], 0.01);
    }
    let header_bytes = Value::Object(header).to_string().into_bytes();
    let mut st = Vec::with_capacity(8 + header_bytes.len() + data.len());
    st.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&header_bytes);
    st.extend_from_slice(&data);
    std::fs::write(tmp.join("model.safetensors"), st).unwrap();

    let dcfg = load_dflash2_config(&tmp, &cfg).unwrap();
    let draft_w = Weights::open_dir(&tmp).unwrap();

    let mut cpu_ops = CpuMuseGlimmerOps::new(cfg.clone(), &target_w, 64).unwrap();
    let cpu_d = CpuMuseGlimmerDFlash::new(dcfg.clone(), &draft_w, &cfg, &target_w).unwrap();
    cpu_ops.attach_drafter(cpu_d).unwrap();
    let mut cpu = MuseGlimmer::from_ops(cpu_ops);

    let mut gpu_ops = CudaMuseGlimmerOps::new(&dev, &module, cfg.clone(), &target_w, 64).unwrap();
    gpu_ops.attach_dflash2(&module, dcfg.clone(), &draft_w).unwrap();
    let mut gpu = MuseGlimmer::from_ops(gpu_ops);

    let prompt = [1u32, 2, 3, 4, 5, 6];
    let cpu_l = cpu.step_batch(&prompt).unwrap();
    let gpu_l = gpu.step_batch(&prompt).unwrap();
    let anchor = cpu_l.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
    let gpu_anchor = gpu_l.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
    assert_eq!(gpu_anchor, anchor);

    let cpu_guesses = cpu.draft_step(anchor, 3).unwrap();
    let gpu_guesses = gpu.draft_step(anchor, 3).unwrap();
    assert_eq!(gpu_guesses, cpu_guesses, "CUDA DFlash-2 proposals must match CPU oracle");

    let mut batch = vec![anchor];
    batch.extend_from_slice(&gpu_guesses);
    let start_pos = gpu.cached();
    let cpu_ver = cpu.verify_batch_argmax(&batch).unwrap();
    let gpu_ver = gpu.verify_batch_argmax(&batch).unwrap();
    assert_eq!(gpu_ver, cpu_ver, "CUDA verify_batch_argmax must match CPU oracle");
    cpu.commit_verified(start_pos, 1).unwrap();
    gpu.commit_verified(start_pos, 1).unwrap();
    assert_eq!(gpu.draft_step(gpu_ver[0], 3).unwrap(), cpu.draft_step(cpu_ver[0], 3).unwrap());

    // Skip drafter ingest on positions `0..6` (leaving ring slots `0..6` zeroed) and ingest
    // `6..12` into slots `6..12` (`ring_cap = window + slack`). Then advance 4 more tokens and
    // rewind to `12`: GPU must index modulo `ring_cap` (not `window`) and match the CPU oracle.
    let mut cpu2_ops = CpuMuseGlimmerOps::new(cfg.clone(), &target_w, 64).unwrap();
    let cpu2_d = CpuMuseGlimmerDFlash::new(dcfg.clone(), &draft_w, &cfg, &target_w).unwrap();
    cpu2_ops.attach_drafter(cpu2_d).unwrap();
    let mut cpu2 = MuseGlimmer::from_ops(cpu2_ops);

    let mut gpu2_ops = CudaMuseGlimmerOps::new(&dev, &module, cfg.clone(), &target_w, 64).unwrap();
    gpu2_ops.attach_dflash2(&module, dcfg, &draft_w).unwrap();
    let mut gpu2 = MuseGlimmer::from_ops(gpu2_ops);

    let long_prompt = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12];
    cpu2.set_skip_drafter_ingest(true);
    gpu2.set_skip_drafter_ingest(true);
    cpu2.prefill_no_logits(&long_prompt[..6]).unwrap();
    gpu2.prefill_no_logits(&long_prompt[..6]).unwrap();
    cpu2.set_skip_drafter_ingest(false);
    gpu2.set_skip_drafter_ingest(false);
    let _ = cpu2.step_batch(&long_prompt[6..]).unwrap();
    let _ = gpu2.step_batch(&long_prompt[6..]).unwrap();
    let rewind_pos = gpu2.cached();
    let expected_draft = cpu2.draft_step(anchor, 3).unwrap();
    assert_eq!(gpu2.draft_step(anchor, 3).unwrap(), expected_draft);

    for tok in [anchor, 7u32, 8, 9] {
        let _ = cpu2.step(tok).unwrap();
        let _ = gpu2.step(tok).unwrap();
    }
    assert!(cpu2.can_truncate_to(rewind_pos));
    assert!(gpu2.can_truncate_to(rewind_pos));
    cpu2.truncate(rewind_pos).unwrap();
    gpu2.truncate(rewind_pos).unwrap();
    assert_eq!(gpu2.draft_step(anchor, 3).unwrap(), expected_draft);
    assert_eq!(cpu2.draft_step(anchor, 3).unwrap(), expected_draft);

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn tiny_muse_glimmer_cuda_nvfp4_global_kv_matches_cpu_oracle() {
    use dluth_core::f32_to_bf16;
    use dluth_model::muse_glimmer::{CpuMuseGlimmerOps, MuseGlimmerKvMode};

    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");

    // Tiny fixture has head_dim=8 (< 16), so Nvfp4Global must be refused cleanly.
    let tiny_dir = tiny_fixture_dir();
    let tiny_cfg = load_config(&tiny_dir).unwrap();
    let tiny_w = Weights::open_dir(&tiny_dir).unwrap();
    assert!(CpuMuseGlimmerOps::with_kv_mode(tiny_cfg.clone(), &tiny_w, 32, MuseGlimmerKvMode::Nvfp4Global).is_err());
    assert!(
        CudaMuseGlimmerOps::with_kv_mode(&dev, &module, tiny_cfg, &tiny_w, 32, MuseGlimmerKvMode::Nvfp4Global).is_err()
    );

    // Build a tiny 2-layer BF16 Muse-Glimmer model with head_dim=16 (1 sliding + 1 global NoPE).
    let tmp = std::env::temp_dir().join(format!("dluth-cuda-mg-fp4kv-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();
    let (vocab, h, inter, heads, kv_heads, hd) = (32usize, 32usize, 64usize, 2usize, 1usize, 16usize);
    let (q_w, kv_w) = (heads * hd, kv_heads * hd);
    let cfg_json = serde_json::json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": vocab,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "hidden_activation": "silu",
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.2,
            "final_logit_softcapping": 20.0,
            "max_position_embeddings": 128,
            "sliding_window": 4,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0.0],
            "rope_parameters": { "rope_type": "default", "rope_theta": 500000.0 },
            "bos_token_id": 1,
            "eos_token_id": [2],
            "pad_token_id": 0,
            "tie_word_embeddings": false
        }
    });
    std::fs::write(tmp.join("config.json"), cfg_json.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let mut add = |name: &str, shape: &[usize], seed: usize| {
        let n: usize = shape.iter().product();
        let raw: Vec<u8> = (0..n)
            .flat_map(|i| {
                let v = ((((i * 37 + seed * 17) % 19) as f32) - 9.0) * 0.04;
                f32_to_bf16(v).to_le_bytes()
            })
            .collect();
        let start = data.len();
        data.extend_from_slice(&raw);
        let end = data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, end] }),
        );
    };
    add("model.language_model.embed_tokens.weight", &[vocab, h], 1);
    add("model.language_model.norm.weight", &[h], 2);
    add("lm_head.weight", &[vocab, h], 3);
    for i in 0..2 {
        let p = format!("model.language_model.layers.{i}");
        add(&format!("{p}.input_layernorm.weight"), &[h], 10 + i);
        add(&format!("{p}.post_attention_layernorm.weight"), &[h], 12 + i);
        add(&format!("{p}.pre_feedforward_layernorm.weight"), &[h], 14 + i);
        add(&format!("{p}.post_feedforward_layernorm.weight"), &[h], 16 + i);
        add(&format!("{p}.self_attn.q_proj.weight"), &[q_w, h], 20 + i);
        add(&format!("{p}.self_attn.k_proj.weight"), &[kv_w, h], 22 + i);
        add(&format!("{p}.self_attn.v_proj.weight"), &[kv_w, h], 24 + i);
        add(&format!("{p}.self_attn.gate_proj.weight"), &[q_w, h], 26 + i);
        add(&format!("{p}.self_attn.o_proj.weight"), &[h, q_w], 28 + i);
        add(&format!("{p}.mlp.gate_proj.weight"), &[inter, h], 30 + i);
        add(&format!("{p}.mlp.up_proj.weight"), &[inter, h], 32 + i);
        add(&format!("{p}.mlp.down_proj.weight"), &[h, inter], 34 + i);
    }
    let header_bytes = Value::Object(header).to_string().into_bytes();
    let mut st = Vec::with_capacity(8 + header_bytes.len() + data.len());
    st.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&header_bytes);
    st.extend_from_slice(&data);
    std::fs::write(tmp.join("model.safetensors"), st).unwrap();

    let cfg = load_config(&tmp).unwrap();
    let weights = Weights::open_dir(&tmp).unwrap();
    // 12-token prompt exercises single-pass TILE_B=16 `mg_bf16_gemm_b16` against the CPU oracle.
    let prompt = [1u32, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23];

    let mut cpu = MuseGlimmer::from_ops(
        CpuMuseGlimmerOps::with_kv_mode(cfg.clone(), &weights, 64, MuseGlimmerKvMode::Nvfp4Global).unwrap(),
    );
    let mut gpu = MuseGlimmer::from_ops(
        CudaMuseGlimmerOps::with_kv_mode(&dev, &module, cfg, &weights, 64, MuseGlimmerKvMode::Nvfp4Global).unwrap(),
    );

    let mut cpu_l = cpu.step_batch(&prompt).unwrap();
    let mut gpu_l = gpu.step_batch(&prompt).unwrap();
    let mut max_lp_diff = 0.0f32;
    for step in 0..6 {
        let lp_c = log_softmax(&cpu_l);
        let lp_g = log_softmax(&gpu_l);
        let tok_c = lp_c.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        let tok_g = lp_g.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        assert_eq!(tok_g, tok_c, "NVFP4 global KV step {step}: gpu={tok_g} != cpu={tok_c}");
        let diff = (lp_g[tok_c as usize] - lp_c[tok_c as usize]).abs();
        max_lp_diff = max_lp_diff.max(diff);
        assert!(diff <= 0.02, "NVFP4 global KV step {step}: top-1 logprob diff {diff}");
        if step + 1 < 6 {
            cpu_l = cpu.step(tok_c).unwrap();
            gpu_l = gpu.step(tok_c).unwrap();
        }
    }
    eprintln!("tiny_muse_glimmer_cuda NVFP4 global KV: max top-1 logprob diff vs CPU = {max_lp_diff:.6}");
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn gqa16_hd128_nvfp4_tc_prefill_and_k512_decode_match_cpu_oracle() {
    use dluth_core::f32_to_bf16;
    use dluth_model::muse_glimmer::{CpuMuseGlimmerOps, MuseGlimmerKvMode};

    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");

    // 2-layer NVFP4 model with 30B-matching head_dim=128, GQA=16 (16Q/1KV), hidden=512, inter=512:
    // layer 0 is sliding BF16 (window=24), layer 1 is global NVFP4 NoPE.
    // A 41-token prefill exercises `mg_nvfp4_mma_gemm_k128`, L2-swizzled `mg_nvfp4_mma_gate_up_swiglu`,
    // `mg_attn_prefill_tc_bf16` (including sliding-window boundary + non-multiple-of-4 tail), and
    // `mg_attn_prefill_tc_nvfp4`; a 5-token batch exercises `K_TILE=512` `b16_k128` kernels.
    let tmp = std::env::temp_dir().join(format!("dluth-cuda-mg-gqa16-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let (vocab, h, inter, heads, kv_heads, hd) = (64usize, 512usize, 512usize, 16usize, 1usize, 128usize);
    let (q_w, kv_w) = (heads * hd, kv_heads * hd);
    let cfg_json = serde_json::json!({
        "model_type": "muse_glimmer",
        "text_config": {
            "model_type": "muse_glimmer_text",
            "vocab_size": vocab,
            "hidden_size": h,
            "intermediate_size": inter,
            "num_hidden_layers": 2,
            "num_attention_heads": heads,
            "num_key_value_heads": kv_heads,
            "head_dim": hd,
            "hidden_activation": "silu",
            "rms_norm_eps": 1e-5,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "output_multiplier": 0.2,
            "final_logit_softcapping": 20.0,
            "max_position_embeddings": 256,
            "sliding_window": 144,
            "layer_types": ["sliding_attention", "full_attention"],
            "layer_rope_theta": [500000.0, 0.0],
            "rope_parameters": { "rope_type": "default", "rope_theta": 500000.0 },
            "bos_token_id": 1,
            "eos_token_id": [2],
            "pad_token_id": 0,
            "tie_word_embeddings": false
        },
        "quantization_config": {
            "quant_method": "modelopt",
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": null,
            "quantized_layers": {
                "model.language_model.embed_tokens": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "lm_head": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.0.self_attn.q_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.0.self_attn.k_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.0.self_attn.v_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.0.self_attn.gate_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.0.self_attn.o_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.0.mlp.gate_proj": { "quant_algo": "NVFP4", "group_size": 16 },
                "model.language_model.layers.0.mlp.up_proj": { "quant_algo": "NVFP4", "group_size": 16 },
                "model.language_model.layers.0.mlp.down_proj": { "quant_algo": "NVFP4", "group_size": 16 },
                "model.language_model.layers.1.self_attn.q_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.1.self_attn.k_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.1.self_attn.v_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.1.self_attn.gate_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.1.self_attn.o_proj": { "quant_algo": "W4A16_NVFP4", "group_size": 16 },
                "model.language_model.layers.1.mlp.gate_proj": { "quant_algo": "NVFP4", "group_size": 16 },
                "model.language_model.layers.1.mlp.up_proj": { "quant_algo": "NVFP4", "group_size": 16 },
                "model.language_model.layers.1.mlp.down_proj": { "quant_algo": "NVFP4", "group_size": 16 }
            }
        }
    });
    std::fs::write(tmp.join("config.json"), cfg_json.to_string()).unwrap();

    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    let add_raw = |header: &mut serde_json::Map<String, Value>,
                   data: &mut Vec<u8>,
                   name: &str,
                   dtype: &str,
                   shape: &[usize],
                   bytes: &[u8]| {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    };
    let add_bf16 =
        |header: &mut serde_json::Map<String, Value>, data: &mut Vec<u8>, name: &str, shape: &[usize], seed: usize| {
            let n: usize = shape.iter().product();
            let raw: Vec<u8> = (0..n)
                .flat_map(|i| {
                    let v = 0.5 + ((((i * 31 + seed * 13) % 17) as f32) - 8.0) * 0.05;
                    f32_to_bf16(v).to_le_bytes()
                })
                .collect();
            add_raw(header, data, name, "BF16", shape, &raw);
        };
    let add_nvfp4_s2 = |header: &mut serde_json::Map<String, Value>,
                        data: &mut Vec<u8>,
                        prefix: &str,
                        rows: usize,
                        cols: usize,
                        seed: usize,
                        s2: f32| {
        let codes: Vec<u8> = (0..rows * (cols / 2))
            .map(|i| {
                let lo = ((i * 7 + seed * 3) % 15) as u8;
                let hi = ((i * 11 + seed * 5) % 15) as u8;
                (hi << 4) | lo
            })
            .collect();
        let scales = vec![0x38u8; rows * (cols / 16)];
        let scale2 = s2.to_le_bytes();
        add_raw(header, data, &format!("{prefix}.weight"), "U8", &[rows, cols / 2], &codes);
        add_raw(header, data, &format!("{prefix}.weight_scale"), "F8_E4M3", &[rows, cols / 16], &scales);
        add_raw(header, data, &format!("{prefix}.weight_scale_2"), "F32", &[], &scale2);
    };
    let add_nvfp4 = |header: &mut serde_json::Map<String, Value>,
                     data: &mut Vec<u8>,
                     prefix: &str,
                     rows: usize,
                     cols: usize,
                     seed: usize| {
        add_nvfp4_s2(header, data, prefix, rows, cols, seed, 0.2);
    };

    add_nvfp4(&mut header, &mut data, "model.language_model.embed_tokens", vocab, h, 1);
    add_bf16(&mut header, &mut data, "model.language_model.norm.weight", &[h], 2);
    // Vary `lm_head` block scales by row so no two vocab rows are exact duplicates (no tie-break ambiguity).
    {
        let codes: Vec<u8> = (0..vocab * (h / 2))
            .map(|i| {
                let row = i / (h / 2);
                let lo = ((i * 7 + (row ^ (row >> 3)) * 5 + 9) % 15) as u8;
                let hi = ((i * 11 + (row ^ (row >> 2)) * 3 + 15) % 15) as u8;
                (hi << 4) | lo
            })
            .collect();
        let scales: Vec<u8> = (0..vocab * (h / 16)).map(|i| 0x34u8 + ((i / (h / 16) + i) % 9) as u8).collect();
        let scale2 = 0.2f32.to_le_bytes();
        add_raw(&mut header, &mut data, "lm_head.weight", "U8", &[vocab, h / 2], &codes);
        add_raw(&mut header, &mut data, "lm_head.weight_scale", "F8_E4M3", &[vocab, h / 16], &scales);
        add_raw(&mut header, &mut data, "lm_head.weight_scale_2", "F32", &[], &scale2);
    }
    for i in 0..2 {
        let p = format!("model.language_model.layers.{i}");
        add_bf16(&mut header, &mut data, &format!("{p}.input_layernorm.weight"), &[h], 10 + i);
        add_bf16(&mut header, &mut data, &format!("{p}.post_attention_layernorm.weight"), &[h], 12 + i);
        add_bf16(&mut header, &mut data, &format!("{p}.pre_feedforward_layernorm.weight"), &[h], 14 + i);
        add_bf16(&mut header, &mut data, &format!("{p}.post_feedforward_layernorm.weight"), &[h], 16 + i);
        // Distinct `weight_scale_2` per segment verifies `CudaQkvg::Fused` preserves per-projection scales.
        add_nvfp4_s2(&mut header, &mut data, &format!("{p}.self_attn.q_proj"), q_w, h, 20 + i, 0.20);
        add_nvfp4_s2(&mut header, &mut data, &format!("{p}.self_attn.k_proj"), kv_w, h, 22 + i, 0.17);
        add_nvfp4_s2(&mut header, &mut data, &format!("{p}.self_attn.v_proj"), kv_w, h, 24 + i, 0.23);
        add_nvfp4_s2(&mut header, &mut data, &format!("{p}.self_attn.gate_proj"), q_w, h, 26 + i, 0.19);
        add_nvfp4(&mut header, &mut data, &format!("{p}.self_attn.o_proj"), h, q_w, 28 + i);
        add_nvfp4(&mut header, &mut data, &format!("{p}.mlp.gate_proj"), inter, h, 30 + i);
        add_nvfp4(&mut header, &mut data, &format!("{p}.mlp.up_proj"), inter, h, 32 + i);
        add_nvfp4(&mut header, &mut data, &format!("{p}.mlp.down_proj"), h, inter, 34 + i);
        let one = 1.0f32.to_le_bytes();
        add_raw(&mut header, &mut data, &format!("{p}.mlp.gate_proj.input_scale"), "F32", &[], &one);
        add_raw(&mut header, &mut data, &format!("{p}.mlp.up_proj.input_scale"), "F32", &[], &one);
        add_raw(&mut header, &mut data, &format!("{p}.mlp.down_proj.input_scale"), "F32", &[], &one);
    }
    let header_bytes = Value::Object(header).to_string().into_bytes();
    let mut st = Vec::with_capacity(8 + header_bytes.len() + data.len());
    st.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    st.extend_from_slice(&header_bytes);
    st.extend_from_slice(&data);
    std::fs::write(tmp.join("model.safetensors"), st).unwrap();

    let cfg = load_config(&tmp).unwrap();
    let weights = Weights::open_dir(&tmp).unwrap();
    let prompt: Vec<u32> = (0..137).map(|i| ((i * 5 + 3) % vocab) as u32).collect();

    let mut cpu = MuseGlimmer::from_ops(
        CpuMuseGlimmerOps::with_kv_mode(cfg.clone(), &weights, 256, MuseGlimmerKvMode::Nvfp4Global).unwrap(),
    );
    let mut gpu = MuseGlimmer::from_ops(
        CudaMuseGlimmerOps::with_kv_mode(&dev, &module, cfg.clone(), &weights, 256, MuseGlimmerKvMode::Nvfp4Global)
            .unwrap(),
    );

    // 1. Prefill 137 tokens (batch >= 32 -> TC FlashAttention BF16 + NVFP4, K_TILE=128 GEMM + SwiGLU).
    let cpu_l1 = cpu.step_batch(&prompt).unwrap();
    let gpu_l1 = gpu.step_batch(&prompt).unwrap();
    let lp_c1 = log_softmax(&cpu_l1);
    let lp_g1 = log_softmax(&gpu_l1);
    let max_d1 = lp_c1.iter().zip(&lp_g1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d1 <= 0.01, "GQA-16 TC prefill max logprob diff {max_d1} > 0.01");

    // 2. Follow-up 5-token batch (batch <= 16, eff_kv >= 128 -> TC split-K decode BF16 + NVFP4 + K_TILE=512).
    let tail = [4u32, 9, 15, 22, 31];
    let cpu_l2 = cpu.step_batch(&tail).unwrap();
    let gpu_l2 = gpu.step_batch(&tail).unwrap();
    let lp_c2 = log_softmax(&cpu_l2);
    let lp_g2 = log_softmax(&gpu_l2);
    let max_d2 = lp_c2.iter().zip(&lp_g2).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d2 <= 0.01, "GQA-16 TC split-K decode batch max logprob diff {max_d2} > 0.01");

    // 3. Follow-up 5-token batch past sliding_window=144 (exercises window wrap-around in TC split-K).
    let tail2 = [7u32, 13, 19, 25, 33];
    let cpu_l3 = cpu.step_batch(&tail2).unwrap();
    let gpu_l3 = gpu.step_batch(&tail2).unwrap();
    let lp_c3 = log_softmax(&cpu_l3);
    let lp_g3 = log_softmax(&gpu_l3);
    let max_d3 = lp_c3.iter().zip(&lp_g3).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d3 <= 0.01, "GQA-16 TC split-K sliding wrap max logprob diff {max_d3} > 0.01");

    // 4. Single-token step exercises `mg_nvfp4_gemv_b1_qkvg` and 12-token verify exercises fused
    // `mg_nvfp4_mma_gemm_b16_k128_argmax` + strided `mg_argmax_stage2`.
    let cpu_l4 = cpu.step(11).unwrap();
    let gpu_l4 = gpu.step(11).unwrap();
    let lp_c4 = log_softmax(&cpu_l4);
    let lp_g4 = log_softmax(&gpu_l4);
    let max_d4 = lp_c4.iter().zip(&lp_g4).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d4 <= 0.01, "GQA-16 B=1 fused QKVG max logprob diff {max_d4} > 0.01");

    let ver_batch = [2u32, 5, 8, 12, 17, 21, 26, 30, 35, 40, 45, 50];
    let cpu_ver = cpu.verify_batch_argmax(&ver_batch).unwrap();
    let gpu_ver = gpu.verify_batch_argmax(&ver_batch).unwrap();
    assert_eq!(gpu_ver, cpu_ver, "fused lm_head + argmax graph capture must match CPU oracle");

    // Second verify batch at the advanced `start_pos` replays the captured CUDA graph with new `d_start_pos` + tokens.
    let ver_batch2 = [51u32, 46, 39, 34, 29, 24, 19, 14, 9, 6, 3, 1];
    let cpu_ver2 = cpu.verify_batch_argmax(&ver_batch2).unwrap();
    let gpu_ver2 = gpu.verify_batch_argmax(&ver_batch2).unwrap();
    assert_eq!(gpu_ver2, cpu_ver2, "fused lm_head + argmax graph replay must match CPU oracle");

    // Follow-up single-token step reads KV slots written by the replayed graph (`start_pos` must have advanced).
    let cpu_l5 = cpu.step(17).unwrap();
    let gpu_l5 = gpu.step(17).unwrap();
    let lp_c5 = log_softmax(&cpu_l5);
    let lp_g5 = log_softmax(&gpu_l5);
    let max_d5 = lp_c5.iter().zip(&lp_g5).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d5 <= 0.01, "GQA-16 post-graph-replay KV continuity max logprob diff {max_d5} > 0.01");

    // 5. Graphed `verify_batch_topk` (k=16) capture + replay must match `verify_batch_logits`
    // bit-for-bit on `(id, val)` and under `Sampler::pick_from_top`, and advance KV cleanly.
    let base_pos = gpu.cached();
    let gpu_logits1 = gpu.verify_batch_logits(&ver_batch).unwrap();
    let gpu_logits2 = gpu.verify_batch_logits(&ver_batch2).unwrap();
    gpu.truncate(base_pos).unwrap();

    let gpu_topk1 = gpu.verify_batch_topk(&ver_batch, 16).unwrap();
    let gpu_topk2 = gpu.verify_batch_topk(&ver_batch2, 16).unwrap();
    let cpu_topk1 = cpu.verify_batch_topk(&ver_batch, 16).unwrap();
    let cpu_topk2 = cpu.verify_batch_topk(&ver_batch2, 16).unwrap();

    let sampling = dluth_model::inkling::sample::Sampling {
        temperature: 1.0,
        top_p: 0.95,
        top_k: 16,
        presence_penalty: 0.0,
        seed: 7,
    };
    let mut s_full = dluth_model::inkling::sample::Sampler::new(sampling);
    let mut s_topk = dluth_model::inkling::sample::Sampler::new(sampling);
    for (pass_idx, (g_logits, g_topk, c_topk)) in
        [(&gpu_logits1, &gpu_topk1, &cpu_topk1), (&gpu_logits2, &gpu_topk2, &cpu_topk2)].into_iter().enumerate()
    {
        for (row_idx, ((lrow, trow), crow)) in g_logits.iter().zip(g_topk).zip(c_topk).enumerate() {
            let mut want: Vec<(u32, f32)> = lrow.iter().enumerate().map(|(i, &v)| (i as u32, v)).collect();
            want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            want.truncate(16);
            assert_eq!(
                trow, &want,
                "verify_batch_topk pass {pass_idx} row {row_idx} must match verify_batch_logits top-16 bit-for-bit"
            );
            assert_eq!(
                s_topk.pick_from_top(trow),
                s_full.pick(lrow),
                "pick_from_top pass {pass_idx} row {row_idx} must match full-vocab pick bit-for-bit"
            );
            assert_eq!(
                trow[0].0, crow[0].0,
                "verify_batch_topk pass {pass_idx} row {row_idx} top-1 must match CPU oracle"
            );
        }
    }

    let cpu_l6 = cpu.step(19).unwrap();
    let gpu_l6 = gpu.step(19).unwrap();
    let lp_c6 = log_softmax(&cpu_l6);
    let lp_g6 = log_softmax(&gpu_l6);
    let max_d6 = lp_c6.iter().zip(&lp_g6).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_d6 <= 0.01, "GQA-16 post-topk-replay KV continuity max logprob diff {max_d6} > 0.01");

    eprintln!(
        "gqa16_hd128_nvfp4_tc_prefill: prefill={max_d1:.6}, splitk={max_d2:.6}, wrap={max_d3:.6}, b1={max_d4:.6}, replay_kv={max_d5:.6}, topk_replay_kv={max_d6:.6}"
    );
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn nvfp4_quantize_acts_smem_matches_wide_bit_for_bit() {
    use dluth_core::Backend;
    use std::ffi::c_void;

    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");
    let wide = module.kernel("mg_nvfp4_quantize_acts_3p_wide").unwrap();
    let smem = module.kernel("mg_nvfp4_quantize_acts_3p_smem").unwrap();
    let cols: usize = 24_576;
    let n_vecs: usize = 4;
    smem.set_max_dynamic_shared_bytes((cols * 4) as u32).unwrap();

    let mut host_x = Vec::with_capacity(n_vecs * cols * 4);
    for v in 0..n_vecs {
        for c in 0..cols {
            let base = (((v * 131 + c * 17) % 97) as f32 - 48.0) * 0.03;
            let spike = if c % 257 == v { 14.5 * if c % 2 == 0 { 1.0 } else { -1.0 } } else { 0.0 };
            host_x.extend_from_slice(&(base + spike).to_le_bytes());
        }
    }

    let x_buf = dev.alloc(host_x.len()).unwrap();
    dev.upload(&x_buf, &host_x).unwrap();

    let codes_bytes = 3 * n_vecs * (cols / 2);
    let scales_bytes = 3 * n_vecs * (cols / 16);
    let gscales_bytes = n_vecs * 2 * 4;
    let c_wide = dev.alloc(codes_bytes).unwrap();
    let s_wide = dev.alloc(scales_bytes).unwrap();
    let g_wide = dev.alloc(gscales_bytes).unwrap();
    let c_smem = dev.alloc(codes_bytes).unwrap();
    let s_smem = dev.alloc(scales_bytes).unwrap();
    let g_smem = dev.alloc(gscales_bytes).unwrap();

    let mut xh = x_buf.handle;
    let mut nv = n_vecs as u32;
    let mut c_u32 = cols as u32;
    let mut cw = c_wide.handle;
    let mut sw = s_wide.handle;
    let mut gw = g_wide.handle;
    let mut args_w: [*mut c_void; 6] = [
        std::ptr::from_mut(&mut xh).cast(),
        std::ptr::from_mut(&mut cw).cast(),
        std::ptr::from_mut(&mut sw).cast(),
        std::ptr::from_mut(&mut gw).cast(),
        std::ptr::from_mut(&mut nv).cast(),
        std::ptr::from_mut(&mut c_u32).cast(),
    ];
    // SAFETY: device buffers cover `n_vecs * cols` inputs and 3-piece NVFP4 outputs.
    unsafe { wide.launch((nv, 1, 1), (512, 1, 1), &mut args_w) }.unwrap();

    let mut cs = c_smem.handle;
    let mut ss = s_smem.handle;
    let mut gs = g_smem.handle;
    let mut args_s: [*mut c_void; 6] = [
        std::ptr::from_mut(&mut xh).cast(),
        std::ptr::from_mut(&mut cs).cast(),
        std::ptr::from_mut(&mut ss).cast(),
        std::ptr::from_mut(&mut gs).cast(),
        std::ptr::from_mut(&mut nv).cast(),
        std::ptr::from_mut(&mut c_u32).cast(),
    ];
    // SAFETY: device buffers cover `n_vecs * cols` inputs and 3-piece NVFP4 outputs; dynamic smem is `cols * 4`.
    unsafe { smem.launch_with_smem((nv, 1, 1), (512, 1, 1), (cols * 4) as u32, &mut args_s) }.unwrap();

    let mut out_cw = vec![0u8; codes_bytes];
    let mut out_sw = vec![0u8; scales_bytes];
    let mut out_gw = vec![0u8; gscales_bytes];
    let mut out_cs = vec![0u8; codes_bytes];
    let mut out_ss = vec![0u8; scales_bytes];
    let mut out_gs = vec![0u8; gscales_bytes];
    dev.download(&c_wide, &mut out_cw).unwrap();
    dev.download(&s_wide, &mut out_sw).unwrap();
    dev.download(&g_wide, &mut out_gw).unwrap();
    dev.download(&c_smem, &mut out_cs).unwrap();
    dev.download(&s_smem, &mut out_ss).unwrap();
    dev.download(&g_smem, &mut out_gs).unwrap();

    assert_eq!(out_gs, out_gw, "global_scales mismatch between smem and wide quantizers");
    assert_eq!(out_sw, out_ss, "block scales mismatch between smem and wide quantizers");
    assert_eq!(out_cw, out_cs, "codes mismatch between smem and wide quantizers");

    for b in [x_buf, c_wide, s_wide, g_wide, c_smem, s_smem, g_smem] {
        dev.free(b).unwrap();
    }
}

#[test]
fn mg_dflash2_attend_ring_cap_matches_cpu() {
    use dluth_core::{bf16_to_f32, f32_to_bf16, Backend};
    use std::ffi::c_void;

    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");
    let attend = module.kernel("mg_dflash2_attend").unwrap();

    let (heads, kv_heads, hd) = (4usize, 2usize, 16usize);
    let (window, ring_cap, pos, bs) = (8usize, 20usize, 14usize, 4usize);
    let (q_w, kv_w) = (heads * hd, kv_heads * hd);
    let group = heads / kv_heads;
    let scale = 1.0 / (hd as f32).sqrt();

    let q: Vec<f32> = (0..bs * q_w).map(|i| (((i * 29 + 7) % 31) as f32 - 15.0) * 0.08).collect();
    let k_draft: Vec<f32> = (0..bs * kv_w).map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.08).collect();
    let v_draft: Vec<f32> = (0..bs * kv_w).map(|i| (((i * 13 + 11) % 23) as f32 - 11.0) * 0.08).collect();
    // Distinct values per ring slot so indexing modulo `window` instead of `ring_cap` at `pos = 14`
    // reads slots `0..6` instead of `8..14` and diverges strongly.
    let k_ring_bf16: Vec<u16> = (0..ring_cap * kv_w)
        .map(|i| {
            let slot = i / kv_w;
            let col = i % kv_w;
            let v = (((slot * 41 + col * 19 + 5) % 37) as f32 - 18.0) * 0.09;
            f32_to_bf16(v)
        })
        .collect();
    let v_ring_bf16: Vec<u16> = (0..ring_cap * kv_w)
        .map(|i| {
            let slot = i / kv_w;
            let col = i % kv_w;
            let v = (((slot * 53 + col * 23 + 13) % 41) as f32 - 20.0) * 0.11;
            f32_to_bf16(v)
        })
        .collect();

    let to_f32_bytes = |xs: &[f32]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let to_u16_bytes = |xs: &[u16]| -> Vec<u8> { xs.iter().flat_map(|v| v.to_le_bytes()).collect() };

    let q_buf = dev.alloc(q.len() * 4).unwrap();
    let kr_buf = dev.alloc(k_ring_bf16.len() * 2).unwrap();
    let vr_buf = dev.alloc(v_ring_bf16.len() * 2).unwrap();
    let kd_buf = dev.alloc(k_draft.len() * 4).unwrap();
    let vd_buf = dev.alloc(v_draft.len() * 4).unwrap();
    let out_buf = dev.alloc(bs * q_w * 4).unwrap();
    dev.upload(&q_buf, &to_f32_bytes(&q)).unwrap();
    dev.upload(&kr_buf, &to_u16_bytes(&k_ring_bf16)).unwrap();
    dev.upload(&vr_buf, &to_u16_bytes(&v_ring_bf16)).unwrap();
    dev.upload(&kd_buf, &to_f32_bytes(&k_draft)).unwrap();
    dev.upload(&vd_buf, &to_f32_bytes(&v_draft)).unwrap();

    let mut qh = q_buf.handle;
    let mut krh = kr_buf.handle;
    let mut vrh = vr_buf.handle;
    let mut kdh = kd_buf.handle;
    let mut vdh = vd_buf.handle;
    let mut oh = out_buf.handle;
    let mut nh = heads as u32;
    let mut nkv = kv_heads as u32;
    let mut hdv = hd as u32;
    let mut wv = window as u32;
    let mut rcv = ring_cap as u32;
    let mut pv = pos as u32;
    let mut bsv = bs as u32;
    let mut ic = 0u32;
    let mut null_ptr = 0u64;
    let mut args: [*mut c_void; 15] = [
        std::ptr::from_mut(&mut qh).cast(),
        std::ptr::from_mut(&mut krh).cast(),
        std::ptr::from_mut(&mut vrh).cast(),
        std::ptr::from_mut(&mut kdh).cast(),
        std::ptr::from_mut(&mut vdh).cast(),
        std::ptr::from_mut(&mut oh).cast(),
        std::ptr::from_mut(&mut nh).cast(),
        std::ptr::from_mut(&mut nkv).cast(),
        std::ptr::from_mut(&mut hdv).cast(),
        std::ptr::from_mut(&mut wv).cast(),
        std::ptr::from_mut(&mut rcv).cast(),
        std::ptr::from_mut(&mut pv).cast(),
        std::ptr::from_mut(&mut bsv).cast(),
        std::ptr::from_mut(&mut ic).cast(),
        std::ptr::from_mut(&mut null_ptr).cast(),
    ];
    // SAFETY: all device buffers match `(heads, kv_heads, head_dim, ring_cap, block_size)` and `d_pos == null`.
    unsafe { attend.launch((nh, bsv, 1), (128, 1, 1), &mut args) }.unwrap();

    let mut out_raw = vec![0u8; bs * q_w * 4];
    dev.download(&out_buf, &mut out_raw).unwrap();
    let gpu_out: Vec<f32> = out_raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();

    let mut cpu_out = vec![0.0f32; bs * q_w];
    for t in 0..bs {
        let q_pos = pos + t;
        let ctx_start = (q_pos + 1).saturating_sub(window).min(pos);
        let ctx_len = pos - ctx_start;
        let total = ctx_len + bs;
        let mut scores = vec![0.0f32; total];
        for head in 0..heads {
            let kvh = head / group;
            let qv = &q[t * q_w + head * hd..t * q_w + (head + 1) * hd];
            for (idx, p) in (ctx_start..pos).enumerate() {
                let slot = p % ring_cap;
                let kr = &k_ring_bf16[slot * kv_w + kvh * hd..slot * kv_w + (kvh + 1) * hd];
                scores[idx] = qv.iter().zip(kr).map(|(&a, &b)| a * bf16_to_f32(b)).sum::<f32>() * scale;
            }
            for j in 0..bs {
                let kd = &k_draft[j * kv_w + kvh * hd..j * kv_w + (kvh + 1) * hd];
                scores[ctx_len + j] = qv.iter().zip(kd).map(|(&a, &b)| a * b).sum::<f32>() * scale;
            }
            let max_s = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - max_s).exp();
                sum += *s;
            }
            let dst = &mut cpu_out[t * q_w + head * hd..t * q_w + (head + 1) * hd];
            for (idx, p) in (ctx_start..pos).enumerate() {
                let slot = p % ring_cap;
                let vr = &v_ring_bf16[slot * kv_w + kvh * hd..slot * kv_w + (kvh + 1) * hd];
                let w = scores[idx] / sum;
                for (o, &v) in dst.iter_mut().zip(vr) {
                    *o += w * bf16_to_f32(v);
                }
            }
            for j in 0..bs {
                let vd = &v_draft[j * kv_w + kvh * hd..j * kv_w + (kvh + 1) * hd];
                let w = scores[ctx_len + j] / sum;
                for (o, &v) in dst.iter_mut().zip(vd) {
                    *o += w * v;
                }
            }
        }
    }

    let max_diff = gpu_out.iter().zip(&cpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(max_diff <= 1e-4, "mg_dflash2_attend ring_cap max_diff={max_diff}");

    for b in [q_buf, kr_buf, vr_buf, kd_buf, vd_buf, out_buf] {
        dev.free(b).unwrap();
    }
}

#[test]
#[ignore]
fn real_muse_glimmer_30b_cuda_matches_recorded_golden_and_benchmarks_gb10() {
    let Ok(dir) = std::env::var("DLUTH_MUSE_GLIMMER_30B") else {
        eprintln!("skip: DLUTH_MUSE_GLIMMER_30B not set");
        return;
    };
    let dir = Path::new(&dir);
    let dev = CudaDevice::open(0).expect("open GB10 device");
    let module = Module::load_embedded(&dev).expect("load embedded cubin");

    let cfg = load_config(dir).unwrap();
    let tok = Tokenizer::from_dir(dir).unwrap();
    let weights = Weights::open_dir(dir).unwrap();

    let t_load = Instant::now();
    let ops = CudaMuseGlimmerOps::new(&dev, &module, cfg.clone(), &weights, 4096).unwrap();
    let weight_gb = ops.weight_bytes() as f64 / 1e9;
    eprintln!("loaded Muse-Glimmer-1.5-30B-NVFP4 ({weight_gb:.2} GB) in {:.2} s", t_load.elapsed().as_secs_f64());
    let mut gpu = MuseGlimmer::from_ops(ops);

    // 1. Verify exact parity against recorded CPU golden fixture.
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/muse-glimmer-1.5-30b-greedy.json");
    let golden: Value = serde_json::from_str(&std::fs::read_to_string(&fixture).unwrap()).unwrap();
    let case = &golden["cases"][0];
    let prompt: Vec<u32> = serde_json::from_value(case["prompt_ids"].clone()).unwrap();
    let want: Vec<u32> = serde_json::from_value(case["generated_ids"].clone()).unwrap();

    let mut logits = gpu.step_batch(&prompt).unwrap();
    let mut max_diff = 0.0f32;
    for (step, &expected) in want.iter().enumerate() {
        let lp = log_softmax(&logits);
        let got = lp.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        assert_eq!(got, expected, "real 30B step {step}: GPU chose {got} instead of {expected}");
        let ids: Vec<u32> = serde_json::from_value(case["top5"][step]["ids"].clone()).unwrap();
        let lps: Vec<f32> = serde_json::from_value(case["top5"][step]["logprobs"].clone()).unwrap();
        for (&id, &want_lp) in ids.iter().zip(&lps) {
            let diff = (lp[id as usize] - want_lp).abs();
            max_diff = max_diff.max(diff);
            // Measured max top-5 logprob diff on the real 30B checkpoint (BF16 KV vs F32 CPU KV) is ~0.004.
            assert!(
                diff <= 0.02,
                "real 30B step {step} token {id}: gpu logprob {} vs cpu oracle {want_lp} (diff {diff})",
                lp[id as usize]
            );
        }
        if step + 1 < want.len() {
            logits = gpu.step(expected).unwrap();
        }
    }
    eprintln!("real 30B golden: {} tokens matched, max top-5 logprob diff = {max_diff:.5}", want.len());

    // 2. Real chat prompt generation & GB10 speed measurement.
    let chat_prompt = single_turn_prompt("What is the capital of Ireland? Answer in one word.", MuseGlimmerEffort::Low);
    let chat_ids = tok.encode(&chat_prompt).unwrap();
    let mut stops = cfg.eos_token_ids.clone();
    if let Some(eot) = tok.token_id("<|eot|>") {
        stops.push(eot);
    }

    let t0 = Instant::now();
    let mut first_at = None;
    let out = gpu
        .generate_greedy_with(&chat_ids, 64, &stops, &mut |_| {
            first_at.get_or_insert_with(Instant::now);
        })
        .unwrap();
    let t1 = Instant::now();
    let first = first_at.unwrap_or(t1);
    let prefill_s = (first - t0).as_secs_f64();
    let decode_s = (t1 - first).as_secs_f64();
    let decoded = out.len().saturating_sub(1);
    let reply = tok.decode(&out);
    eprintln!(
        "GB10 chat: prompt {} tok in {:.3} s ({:.1} tok/s), decode {} tok in {:.3} s ({:.2} tok/s)\nreply: {reply:?}",
        chat_ids.len(),
        prefill_s,
        chat_ids.len() as f64 / prefill_s.max(1e-9),
        decoded,
        decode_s,
        decoded as f64 / decode_s.max(1e-9),
    );
    assert!(reply.contains("Dublin"), "expected Dublin in reply: {reply:?}");

    // 3. Real 30B + real 1.7 GB W4A16 NVFP4 DFlash-2 drafter exactness & acceptance benchmark.
    let Ok(draft_dir) = std::env::var("DLUTH_MUSE_GLIMMER_30B_DRAFT") else {
        eprintln!("skip: DLUTH_MUSE_GLIMMER_30B_DRAFT not set");
        return;
    };
    let draft_dir = Path::new(&draft_dir);
    let dcfg = dluth_model::muse_glimmer::load_dflash2_config(draft_dir, &cfg).unwrap();
    let dweights = Weights::open_dir(draft_dir).unwrap();

    let t_dload = Instant::now();
    // Compute plain greedy baseline first and free `gpu` before allocating `ops_spec` so memory stays minimal.
    let code_prompt = single_turn_prompt(
        "Write a Python function that merges overlapping intervals. Explain it briefly and include tests.",
        MuseGlimmerEffort::Low,
    );
    let code_ids = tok.encode(&code_prompt).unwrap();
    let max_new = 128usize;

    let t_plain = Instant::now();
    let plain_out = gpu.generate_greedy(&code_ids, max_new, &stops).unwrap();
    let plain_s = t_plain.elapsed().as_secs_f64();
    drop(gpu);

    let mut ops_spec = CudaMuseGlimmerOps::new(&dev, &module, cfg.clone(), &weights, 4096).unwrap();
    ops_spec.attach_dflash2(&module, dcfg, &dweights).unwrap();
    eprintln!(
        "loaded Muse-Glimmer-1.5-30B + DFlash-2 ({:.2} GB total) in {:.2} s",
        ops_spec.weight_bytes() as f64 / 1e9,
        t_dload.elapsed().as_secs_f64()
    );
    let mut spec = MuseGlimmer::from_ops(ops_spec);

    // Test multiple guess depths (15 = block_size - 1, plus 7) on the same prompt.
    for &guesses_k in &[15usize, 7usize] {
        spec.reset();
        let first_logits = spec.step_batch(&code_ids).unwrap();
        let t_first = Instant::now();
        let mut cur = first_logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).unwrap().0 as u32;
        let mut spec_out = vec![cur];
        let mut sweeps = 1usize;
        let mut total_guessed = 0usize;
        let mut total_accepted = 0usize;

        while spec_out.len() < max_new && !stops.contains(&cur) {
            let rem = max_new - spec_out.len();
            let k = guesses_k.min(spec.max_draft()).min(rem);
            let start_pos = spec.cached();
            let guesses = spec.draft_step(cur, k).unwrap();
            total_guessed += guesses.len();
            let mut batch = Vec::with_capacity(1 + guesses.len());
            batch.push(cur);
            batch.extend_from_slice(&guesses);
            let verified = spec.verify_batch_argmax(&batch).unwrap();
            sweeps += 1;

            let mut acc = 0usize;
            while acc < guesses.len() && verified[acc] == guesses[acc] {
                acc += 1;
            }
            let mut emitted_acc = 0usize;
            let mut stopped = false;
            for &g in &guesses[..acc] {
                emitted_acc += 1;
                spec_out.push(g);
                if stops.contains(&g) || spec_out.len() >= max_new {
                    stopped = true;
                    break;
                }
            }
            total_accepted += emitted_acc;
            spec.commit_verified(start_pos, 1 + emitted_acc).unwrap();
            if stopped {
                break;
            }
            let bonus = verified[acc];
            spec_out.push(bonus);
            cur = bonus;
        }
        let t_s1 = Instant::now();
        let decode_s = (t_s1 - t_first).as_secs_f64();
        let decoded = spec_out.len().saturating_sub(1);
        eprintln!(
            "GB10 DFlash-2 (guesses={guesses_k}): {} tok in {:.3} s ({:.2} tok/s), sweeps={sweeps}, \
             accepted={total_accepted}/{total_guessed} ({:.1}%), avg {:.2} tok/sweep (plain total {:.3} s)",
            spec_out.len(),
            decode_s,
            decoded as f64 / decode_s.max(1e-9),
            if total_guessed > 0 { 100.0 * total_accepted as f64 / total_guessed as f64 } else { 0.0 },
            spec_out.len() as f64 / sweeps as f64,
            plain_s,
        );
        assert_eq!(
            spec_out,
            plain_out,
            "DFlash-2 (guesses={guesses_k}) diverged from plain greedy! spec={:?} plain={:?}",
            tok.decode(&spec_out),
            tok.decode(&plain_out)
        );
    }
}

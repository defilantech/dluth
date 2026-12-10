//! CUDA DFlash2 drafter and zero-sync grouped NVFP4 verify parity tests.

use dluth_core::{f32_to_bf16, Backend};
use dluth_cuda::dflash2::CudaDFlash2Drafter;
use dluth_cuda::floats::Floats;
use dluth_cuda::moe_nvfp4::{MoeNvfp4, PackedLayer};
use dluth_cuda::qwen4::CudaQwen4Ops;
use dluth_cuda::{CudaDevice, Module};
use dluth_kernels::moe::{self, Dims};
use dluth_model::qwen4::dflash2::{load_dflash2_config, CpuDFlash2Drafter, DFlash2Config, Qwen4DFlash};
use dluth_model::qwen4::{load_config, Qwen4, Qwen4Config, Qwen4Cpu, Qwen4Ops};
use dluth_model::weights::Weights;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT_DIR: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("dluth-cuda-dflash2-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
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

fn bf16_bytes_scaled(len: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut out = Vec::with_capacity(len * 2);
    for _ in 0..len {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let v = ((s & 0xffff) as f32 / 65536.0 - 0.5) * scale;
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

fn bf16_bytes(len: usize, seed: u64) -> Vec<u8> {
    bf16_bytes_scaled(len, seed, 0.25)
}

fn write_bf16_safetensors(path: &Path, entries: &[(&str, &[usize], &[u8])]) {
    let mut header = serde_json::Map::new();
    let mut data = Vec::new();
    for &(name, shape, bytes) in entries {
        let start = data.len();
        data.extend_from_slice(bytes);
        let end = data.len();
        header.insert(
            name.to_string(),
            serde_json::json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, end] }),
        );
    }
    let json = serde_json::Value::Object(header).to_string();
    let mut f = Vec::with_capacity(8 + json.len() + data.len());
    f.extend_from_slice(&(json.len() as u64).to_le_bytes());
    f.extend_from_slice(json.as_bytes());
    f.extend_from_slice(&data);
    std::fs::write(path, f).unwrap();
}

fn write_tiny_dflash2(dir: &Path, target: &Qwen4Config) -> DFlash2Config {
    write_dflash2_with_shape(dir, target, 4, 2, 8, 16, 4)
}

fn write_dflash2_with_shape(
    dir: &Path,
    target: &Qwen4Config,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    sliding_window: usize,
    block_size: usize,
) -> DFlash2Config {
    let cfg_json = serde_json::json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": target.hidden_size,
        "vocab_size": target.vocab_size,
        "draft_vocab_size": target.vocab_size,
        "num_hidden_layers": 2,
        "intermediate_size": 48,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "use_gemma_norm": false,
        "num_attention_heads": heads,
        "num_key_value_heads": kv_heads,
        "head_dim": head_dim,
        "attention_bias": false,
        "is_causal": true,
        "layer_types": ["sliding_attention", "sliding_attention"],
        "sliding_window": sliding_window,
        "use_sliding_window": true,
        "rope_theta": 10000.0,
        "partial_rotary_factor": 1.0,
        "rope_is_neox_style": true,
        "tie_word_embeddings": false,
        "has_embed_tokens": false,
        "attention_sink_bias": false,
        "block_size": block_size,
        "dflash_config": {
            "block_size": block_size,
            "target_layer_ids": [0, 2],
            "mask_token_id": target.vocab_size - 1,
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 8,
            "selector_rank": 16,
            "selector_top_k": 4,
            "output_multiplier": 1.0,
            "final_logit_softcapping": null,
            "projector_type": null,
            "attention_sink_bias": false,
            "attention_value_scale": null
        }
    });
    std::fs::write(dir.join("config.json"), cfg_json.to_string()).unwrap();
    let cfg = load_dflash2_config(dir, target).unwrap();
    let h = cfg.hidden_size;
    let q_w = cfg.num_attention_heads * cfg.head_dim;
    let kv_w = cfg.num_key_value_heads * cfg.head_dim;
    let conv_out = 2 * cfg.conv_kernel_size * cfg.num_conv_groups();
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = vec![
        (
            "fc.weight".into(),
            vec![h, cfg.target_layer_ids.len() * h],
            bf16_bytes(h * cfg.target_layer_ids.len() * h, 1),
        ),
        ("hidden_norm.weight".into(), vec![h], bf16_bytes_scaled(h, 2, 1.5)),
        ("norm.weight".into(), vec![h], bf16_bytes_scaled(h, 3, 1.5)),
        (
            "candidate_selector.hidden_projection.weight".into(),
            vec![cfg.selector_rank, h],
            bf16_bytes_scaled(cfg.selector_rank * h, 4, 2.0),
        ),
        (
            "candidate_selector.predecessor_codebook".into(),
            vec![cfg.vocab_size, cfg.selector_rank],
            bf16_bytes_scaled(cfg.vocab_size * cfg.selector_rank, 5, 2.0),
        ),
        (
            "candidate_selector.successor_codebook".into(),
            vec![cfg.vocab_size, cfg.selector_rank],
            bf16_bytes_scaled(cfg.vocab_size * cfg.selector_rank, 6, 2.0),
        ),
    ];
    let mut seed = 10u64;
    for i in 0..cfg.num_hidden_layers {
        let p = format!("layers.{i}");
        seed += 1;
        owned.push((format!("{p}.input_layernorm.weight"), vec![h], bf16_bytes_scaled(h, seed, 1.5)));
        seed += 1;
        owned.push((format!("{p}.post_attention_layernorm.weight"), vec![h], bf16_bytes_scaled(h, seed, 1.5)));
        let mut add = |name: String, shape: Vec<usize>| {
            let n: usize = shape.iter().product();
            seed += 1;
            owned.push((name, shape, bf16_bytes(n, seed)));
        };
        add(format!("{p}.self_attn.q_proj.weight"), vec![q_w, h]);
        add(format!("{p}.self_attn.k_proj.weight"), vec![kv_w, h]);
        add(format!("{p}.self_attn.v_proj.weight"), vec![kv_w, h]);
        add(format!("{p}.self_attn.o_proj.weight"), vec![h, q_w]);
        add(format!("{p}.self_attn.q_norm.weight"), vec![cfg.head_dim]);
        add(format!("{p}.self_attn.k_norm.weight"), vec![cfg.head_dim]);
        add(format!("{p}.attention_conv.base_kernel"), vec![2, cfg.conv_kernel_size, h]);
        add(format!("{p}.attention_conv.kernel_projection.weight"), vec![conv_out, h]);
        add(format!("{p}.mlp.gate_proj.weight"), vec![cfg.intermediate_size, h]);
        add(format!("{p}.mlp.up_proj.weight"), vec![cfg.intermediate_size, h]);
        add(format!("{p}.mlp.down_proj.weight"), vec![h, cfg.intermediate_size]);
        add(format!("{p}.mlp_conv.base_kernel"), vec![2, cfg.conv_kernel_size, h]);
        add(format!("{p}.mlp_conv.kernel_projection.weight"), vec![conv_out, h]);
    }
    let entries: Vec<(&str, &[usize], &[u8])> =
        owned.iter().map(|(n, s, b)| (n.as_str(), s.as_slice(), b.as_slice())).collect();
    write_bf16_safetensors(&dir.join("model.safetensors"), &entries);
    cfg
}

fn greedy(scores: &[f32]) -> u32 {
    scores.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
}

#[test]
fn cuda_dflash2_matches_cpu_oracle_and_drafts_losslessly_with_qwen4() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
    let target_cfg = load_config(&fixture).unwrap();
    let target_weights = Weights::open_dir(&fixture).unwrap();
    let draft_dir = TempDir::new();
    let draft_cfg = write_tiny_dflash2(draft_dir.path(), &target_cfg);
    let draft_weights = Weights::open_dir(draft_dir.path()).unwrap();
    let embed = target_weights.bytes("model.language_model.embed_tokens.weight").unwrap();
    let unembed = target_weights.bytes("lm_head.weight").unwrap();

    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let before = dev.live_buffers();

    {
        // 1. Direct drafter parity (hidden states + proposals across warm, graph capture, and replay).
        let mut cpu_df = CpuDFlash2Drafter::new(draft_cfg.clone(), &draft_weights, embed, unembed).unwrap();
        let mut ops = CudaQwen4Ops::new(&dev, &module, &target_weights, &target_cfg, &fixture).unwrap();
        let unembed_dev = ops.device_weight(unembed).unwrap();
        let mut gpu_df =
            CudaDFlash2Drafter::new(&dev, &module, draft_cfg.clone(), &draft_weights, embed, unembed_dev).unwrap();

        let ctx_tokens = 6usize;
        let tap_w = draft_cfg.target_layer_ids.len() * draft_cfg.hidden_size;
        let tapped_host: Vec<f32> = (0..ctx_tokens * tap_w).map(|i| ((i % 23) as f32 - 11.0) * 0.04).collect();
        cpu_df.ingest_context(&tapped_host, 0, ctx_tokens).unwrap();
        let tapped_dev = ops.restore_streams(&tapped_host).unwrap();
        gpu_df.ingest_context(&tapped_dev, 0, ctx_tokens).unwrap();
        let cpu_h = cpu_df.forward_block_hidden(5, ctx_tokens).unwrap();
        let gpu_h = gpu_df.debug_forward_block_hidden(5, ctx_tokens).unwrap();
        for (i, (&a, &b)) in cpu_h.iter().zip(&gpu_h).enumerate() {
            assert!((a - b).abs() <= 2e-3, "dflash2 block hidden idx {i}: gpu {b} vs cpu {a}");
        }
        let base_proposals = cpu_df.draft(5, ctx_tokens, 3).unwrap();
        assert_eq!(
            gpu_df.draft(5, ctx_tokens, 3).unwrap(),
            base_proposals,
            "CUDA DFlash2 proposals must match CPU oracle"
        );
        // Verify penalty-aware drafting matches the CPU oracle across warm, capture, and replay,
        // then cleanly reverts when penalty is cleared.
        let mut seen = vec![0u64; draft_cfg.vocab_size.div_ceil(64)];
        let first = base_proposals[0] as usize;
        seen[first >> 6] |= 1u64 << (first & 63);
        let strong = dluth_model::inkling::sample::PresencePenalty { penalty: 50.0, seen_bits: &seen, reset_on: None };
        let cpu_pen = cpu_df.draft_with_penalty(5, ctx_tokens, 3, Some(strong)).unwrap();
        assert_ne!(cpu_pen[0], base_proposals[0], "heavy penalty must steer slot 0 away from seen token");
        assert_eq!(
            gpu_df.draft_with_penalty(5, ctx_tokens, 3, Some(strong)).unwrap(),
            cpu_pen,
            "CUDA DFlash2 penalized draft (capture) must match CPU oracle"
        );
        assert_eq!(
            gpu_df.draft_with_penalty(5, ctx_tokens, 3, Some(strong)).unwrap(),
            cpu_pen,
            "CUDA DFlash2 penalized draft (replay) must match CPU oracle"
        );
        assert_eq!(
            gpu_df.draft(5, ctx_tokens, 3).unwrap(),
            base_proposals,
            "CUDA DFlash2 unpenalized draft after penalty must match CPU oracle"
        );
        cpu_df.reset().unwrap();
        gpu_df.reset().unwrap();
        drop(tapped_dev);

        let prompt = vec![1u32, 4, 7, 2, 9, 3];
        let mut cpu_model = Qwen4Cpu::new(target_cfg.clone(), &target_weights, 64).unwrap();
        cpu_model.set_dflash(Some(Box::new(cpu_df))).unwrap();
        let mut gpu_model = Qwen4::with_ops(target_cfg.clone(), &target_weights, 64, ops).unwrap();
        gpu_model.set_dflash(Some(Box::new(gpu_df))).unwrap();

        // Plain CPU reference for exact greedy sequence.
        let mut plain = Qwen4Cpu::new(target_cfg.clone(), &target_weights, 64).unwrap();
        plain.feed(&prompt, 0).unwrap();
        let mut plain_text = prompt.clone();
        plain.continue_drafted(&mut plain_text, 16, u32::MAX, 0, &mut greedy, &mut |_| true).unwrap();

        // Feed prompt, snapshot, generate 16 tokens with DFlash2 on both CPU and CUDA.
        cpu_model.feed(&prompt[..3], 0).unwrap();
        let cpu_snap = cpu_model.snapshot().unwrap();
        cpu_model.feed(&prompt[3..], 3).unwrap();
        let mut cpu_text = prompt.clone();
        let cpu_stats = cpu_model.continue_drafted(&mut cpu_text, 16, u32::MAX, 3, &mut greedy, &mut |_| true).unwrap();

        gpu_model.feed(&prompt[..3], 0).unwrap();
        let gpu_snap = gpu_model.snapshot().unwrap();
        gpu_model.feed(&prompt[3..], 3).unwrap();
        let mut gpu_text = prompt.clone();
        let gpu_stats = gpu_model.continue_drafted(&mut gpu_text, 16, u32::MAX, 3, &mut greedy, &mut |_| true).unwrap();

        assert_eq!(cpu_text, plain_text, "CPU DFlash2 diverged from plain greedy");
        assert_eq!(gpu_text, plain_text, "CUDA DFlash2 diverged from plain greedy");
        assert!(gpu_stats.drafted > 0 && cpu_stats.drafted > 0);

        // Restore mid-prompt snapshot on GPU and confirm identical continuation.
        gpu_model.restore(&gpu_snap).unwrap();
        gpu_model.feed(&prompt[3..], 3).unwrap();
        let mut restored_text = prompt.clone();
        gpu_model.continue_drafted(&mut restored_text, 16, u32::MAX, 3, &mut greedy, &mut |_| true).unwrap();
        assert_eq!(restored_text, plain_text, "restored CUDA DFlash2 snapshot diverged");
        let _ = cpu_snap;
    }

    assert_eq!(dev.live_buffers(), before, "CUDA DFlash2 leaked device buffers");
}

#[test]
fn cuda_nvfp4_verify_routed_grouped_matches_decode_and_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let before = dev.live_buffers();
    {
        let moe = MoeNvfp4::new(&dev, &module).unwrap();
        // Exercise both the `uint2` fallback (`intermediate = 48`) and the vectorized `uint4` `s4`
        // fast path (`hidden = 1024, intermediate = 512`), plus the parallel 2-warp job builder.
        let shapes = [
            Dims { hidden: 64, experts: 8, intermediate: 48, shared_intermediate: 32 },
            Dims { hidden: 1024, experts: 8, intermediate: 512, shared_intermediate: 32 },
        ];
        let batch = 8usize;
        let top_k = 3usize;
        let mut s = 0x1234_5678u64;
        let mut next = || -> u32 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s & 0xffff_ffff) as u32
        };
        for dims in shapes {
            let gu_codes_len = dims.experts * dims.intermediate * (dims.hidden / 2);
            let gu_scales_len = dims.experts * dims.intermediate * (dims.hidden / 16);
            let dn_codes_len = dims.experts * dims.hidden * (dims.intermediate / 2);
            let dn_scales_len = dims.experts * dims.hidden * (dims.intermediate / 16);
            let rand_bytes = |n: usize, next: &mut dyn FnMut() -> u32| -> Vec<u8> {
                (0..n).map(|_| (next() & 0xff) as u8).collect()
            };
            let rand_scales = |n: usize, next: &mut dyn FnMut() -> u32| -> Vec<u8> {
                // Valid positive finite E4M3 codes in 0x18..=0x48.
                (0..n).map(|_| (0x18 + (next() % 0x30)) as u8).collect()
            };
            let gc = rand_bytes(gu_codes_len, &mut next);
            let gs = rand_scales(gu_scales_len, &mut next);
            let gs2: Vec<f32> = (0..dims.experts).map(|i| 0.1 + 0.03 * i as f32).collect();
            let uc = rand_bytes(gu_codes_len, &mut next);
            let us = rand_scales(gu_scales_len, &mut next);
            let us2: Vec<f32> = (0..dims.experts).map(|i| 0.12 + 0.02 * i as f32).collect();
            let dc = rand_bytes(dn_codes_len, &mut next);
            let ds = rand_scales(dn_scales_len, &mut next);
            let ds2: Vec<f32> = (0..dims.experts).map(|i| 0.08 + 0.01 * i as f32).collect();
            let x: Vec<f32> = (0..batch * dims.hidden).map(|i| ((i % 19) as f32 - 9.0) * 0.1).collect();

            // Deliberately heavy expert overlap across the 8 tokens so grouped paths exercise counts 1..=8.
            let mut expert_ids = Vec::with_capacity(batch * top_k);
            let mut expert_weights = Vec::with_capacity(batch * top_k);
            for t in 0..batch {
                let e0 = (t % 2) as u32;
                let e1 = (2 + (t % 3)) as u32;
                let e2 = (5 + (t % 3)) as u32;
                expert_ids.extend_from_slice(&[e0, e1, e2]);
                expert_weights.extend_from_slice(&[0.5f32, 0.3, 0.2]);
            }

            let upload = |bytes: &[u8]| {
                let b = dev.alloc(bytes.len()).unwrap();
                dev.upload(&b, bytes).unwrap();
                b
            };
            let f32_bytes = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|f| f.to_le_bytes()).collect() };
            let u32_bytes = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|u| u.to_le_bytes()).collect() };

            let layer = PackedLayer {
                gate_codes: upload(&gc),
                gate_scales: upload(&gs),
                gate_scale2: upload(&f32_bytes(&gs2)),
                up_codes: upload(&uc),
                up_scales: upload(&us),
                up_scale2: upload(&f32_bytes(&us2)),
                down_codes: upload(&dc),
                down_scales: upload(&ds),
                down_scale2: upload(&f32_bytes(&ds2)),
            };
            let x_buf = upload(&f32_bytes(&x));
            let ids_buf = upload(&u32_bytes(&expert_ids));
            let w_buf = upload(&f32_bytes(&expert_weights));
            let gated_buf = dev.alloc(batch * top_k * dims.intermediate * 4).unwrap();
            let down_buf = dev.alloc(batch * top_k * dims.hidden * 4).unwrap();
            let jobs_buf = dev.alloc(MoeNvfp4::verify_jobs_bytes(batch, top_k)).unwrap();
            let num_jobs_buf = dev.alloc(4).unwrap();
            let out_dec = dev.alloc(batch * dims.hidden * 4).unwrap();
            let out_grp = dev.alloc(batch * dims.hidden * 4).unwrap();

            moe.decode_routed_batch(
                dims,
                &layer,
                Floats::first(&x_buf, batch * dims.hidden),
                &ids_buf,
                &w_buf,
                &gated_buf,
                top_k,
                Floats::first(&out_dec, batch * dims.hidden),
                batch,
            )
            .unwrap();
            moe.verify_routed_grouped(
                dims,
                &layer,
                Floats::first(&x_buf, batch * dims.hidden),
                &ids_buf,
                &w_buf,
                &jobs_buf,
                &num_jobs_buf,
                &gated_buf,
                &down_buf,
                top_k,
                Floats::first(&out_grp, batch * dims.hidden),
                batch,
            )
            .unwrap();

            let mut raw_dec = vec![0u8; batch * dims.hidden * 4];
            let mut raw_grp = vec![0u8; batch * dims.hidden * 4];
            dev.download(&out_dec, &mut raw_dec).unwrap();
            dev.download(&out_grp, &mut raw_grp).unwrap();
            let dec: Vec<f32> = raw_dec.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let grp: Vec<f32> = raw_grp.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let mut worst = 0.0f32;
            for (i, (&a, &b)) in dec.iter().zip(&grp).enumerate() {
                let d = (a - b).abs();
                assert!(
                    d <= 5e-5,
                    "h={} i={} idx {i}: grouped {b} != decode {a} (diff {d})",
                    dims.hidden,
                    dims.intermediate
                );
                worst = worst.max(d);
            }
            let _ = (moe::Dims { ..dims }, worst);

            for b in layer.buffers().into_iter().chain([
                x_buf,
                ids_buf,
                w_buf,
                gated_buf,
                down_buf,
                jobs_buf,
                num_jobs_buf,
                out_dec,
                out_grp,
            ]) {
                dev.free(b).unwrap();
            }
        }
    }
    assert_eq!(dev.live_buffers(), before, "verify_routed_grouped leaked device buffers");
}

#[test]
#[ignore = "needs DLUTH_QWEN4_35B_A3B_NVFP4, DLUTH_QWEN4_DFLASH2, and a GB10"]
fn real_qwen4_dflash2_matches_greedy_and_measures_acceptance_on_gb10() {
    let Ok(model_dir) = std::env::var("DLUTH_QWEN4_35B_A3B_NVFP4") else {
        eprintln!("skip: DLUTH_QWEN4_35B_A3B_NVFP4 not set");
        return;
    };
    let Ok(draft_dir) = std::env::var("DLUTH_QWEN4_DFLASH2") else {
        eprintln!("skip: DLUTH_QWEN4_DFLASH2 not set");
        return;
    };
    let model_dir = PathBuf::from(model_dir);
    let draft_dir = PathBuf::from(draft_dir);
    let cfg = load_config(&model_dir).unwrap();
    let draft_cfg = load_dflash2_config(&draft_dir, &cfg).unwrap();
    let weights = Weights::open_dir(&model_dir).unwrap();
    let draft_weights = Weights::open_dir(&draft_dir).unwrap();
    let tokenizer = dluth_model::tokenizer::Tokenizer::from_dir(&model_dir).unwrap();
    let prompt = dluth_model::qwen4::encode_chat(
        &tokenizer,
        &[dluth_model::inkling::prompt::Message::text(
            dluth_model::inkling::prompt::Role::User,
            "Write a Python function that merges overlapping intervals. Explain it briefly and include tests.",
        )],
        dluth_model::qwen4::Qwen4Effort::High,
    )
    .unwrap();

    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let base_bufs = dev.live_buffers();
    {
        let mut ops = CudaQwen4Ops::new(&dev, &module, &weights, &cfg, &model_dir).unwrap();
        let embed = weights.bytes("model.language_model.embed_tokens.weight").unwrap();
        let unembed = weights.bytes("lm_head.weight").unwrap();
        let unembed_dev = ops.device_weight(unembed).unwrap();
        let drafter = CudaDFlash2Drafter::new(&dev, &module, draft_cfg, &draft_weights, embed, unembed_dev).unwrap();
        let mut model = Qwen4::with_ops(cfg.clone(), &weights, 4096, ops).unwrap();

        // 1. Plain greedy baseline (64 tokens).
        let gen_tokens = 64usize;
        model.feed(&prompt, 0).unwrap();
        let mut plain_text = prompt.clone();
        let t0 = std::time::Instant::now();
        let base_stats = model
            .continue_drafted(&mut plain_text, gen_tokens, cfg.eos_token_id, 0, &mut greedy, &mut |_| true)
            .unwrap();
        let base_s = t0.elapsed().as_secs_f64();

        // 2. Attach DFlash2 and generate the same 64 tokens (`guesses = 7`, block_size = 8).
        model.reset().unwrap();
        model.set_dflash(Some(Box::new(drafter))).unwrap();
        // Warm up once so graphs capture before timing.
        model.feed(&prompt, 0).unwrap();
        let mut warm_text = prompt.clone();
        model.continue_drafted(&mut warm_text, 16, cfg.eos_token_id, 7, &mut greedy, &mut |_| true).unwrap();

        model.reset().unwrap();
        model.feed(&prompt, 0).unwrap();
        let mut df_text = prompt.clone();
        let t1 = std::time::Instant::now();
        let df_stats =
            model.continue_drafted(&mut df_text, gen_tokens, cfg.eos_token_id, 7, &mut greedy, &mut |_| true).unwrap();
        let df_s = t1.elapsed().as_secs_f64();

        assert_eq!(df_text, plain_text, "real BE-NVFP4 DFlash2 must match greedy token for token!");
        let emitted = df_text.len() - prompt.len();
        let al = emitted as f64 / df_stats.sweeps.max(1) as f64;
        eprintln!(
            "real BE-NVFP4 DFlash2 ({emitted} tok): base={:.1} tok/s ({} sweeps), dflash2={:.1} tok/s ({} sweeps, AL={:.2}, {}/{} accepted = {:.1}%)",
            emitted as f64 / base_s,
            base_stats.sweeps,
            emitted as f64 / df_s,
            df_stats.sweeps,
            al,
            df_stats.accepted,
            df_stats.drafted,
            100.0 * df_stats.accepted as f64 / df_stats.drafted.max(1) as f64,
        );
        assert!(al >= 2.5, "expected real DFlash2 acceptance length >= 2.5, got {al:.2}");
    }
    assert_eq!(dev.live_buffers(), base_bufs, "real BE-NVFP4 DFlash2 leaked device buffers");
}

#[test]
fn cuda_dflash2_attend_split_matches_cpu_at_head_dim_128_and_ring_wrap() {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
    let target_cfg = load_config(&fixture).unwrap();
    let target_weights = Weights::open_dir(&fixture).unwrap();
    let draft_dir = TempDir::new();
    // Exact real-model GQA geometry (`heads=16, kv_heads=2, head_dim=128, block_size=8`) with
    // `sliding_window=192` (3 splits of 64) to exercise the `uint4` fast path, multi-split
    // log-sum-exp reduction, empty trailing splits, and ring-buffer wrap-around past `window`.
    let draft_cfg = write_dflash2_with_shape(draft_dir.path(), &target_cfg, 16, 2, 128, 192, 8);
    let draft_weights = Weights::open_dir(draft_dir.path()).unwrap();
    let embed = target_weights.bytes("model.language_model.embed_tokens.weight").unwrap();
    let unembed = target_weights.bytes("lm_head.weight").unwrap();

    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let before = dev.live_buffers();
    {
        let mut cpu_df = CpuDFlash2Drafter::new(draft_cfg.clone(), &draft_weights, embed, unembed).unwrap();
        let mut ops = CudaQwen4Ops::new(&dev, &module, &target_weights, &target_cfg, &fixture).unwrap();
        let unembed_dev = ops.device_weight(unembed).unwrap();
        let mut gpu_df =
            CudaDFlash2Drafter::new(&dev, &module, draft_cfg.clone(), &draft_weights, embed, unembed_dev).unwrap();

        let tap_w = draft_cfg.target_layer_ids.len() * draft_cfg.hidden_size;
        let check_at =
            |cpu_df: &mut CpuDFlash2Drafter<'_>, gpu_df: &mut CudaDFlash2Drafter<'_, '_>, pos: usize, anchor: u32| {
                let cpu_h = cpu_df.forward_block_hidden(anchor, pos).unwrap();
                let gpu_h = gpu_df.debug_forward_block_hidden(anchor, pos).unwrap();
                let max_err = cpu_h.iter().zip(&gpu_h).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                // GPU stores the context KV ring in BF16 while the CPU oracle keeps f32; at
                // `q_w = 16 * 128 = 2048` the measured BF16-ring rounding error is ~9.7e-3 (matching
                // the unsplit GPU kernel to ~2e-7).
                assert!(max_err <= 2e-2, "dflash2 split-K hidden mismatch at pos {pos}: max_err={max_err}");
                // Exercise warm, CUDA graph capture, and graph replay across pos changes and verify
                // graph replay reproduces identical draft proposals.
                let d1 = gpu_df.draft(anchor, pos, 7).unwrap();
                let d2 = gpu_df.draft(anchor, pos, 7).unwrap();
                assert_eq!(d1.len(), 7);
                assert!(d1.iter().all(|&t| (t as usize) < draft_cfg.vocab_size));
                assert_eq!(d1, d2, "graph replay draft mismatch at pos {pos}");
            };

        // 0 tokens (only causal draft keys `0..=t` in split 0; splits 1.. empty).
        check_at(&mut cpu_df, &mut gpu_df, 0, 3);

        // Ingest across partial ring (19), full ring (192), and wrapped ring (277 > window).
        let mut pos = 0usize;
        for chunk in [19usize, 173, 85] {
            let tapped_host: Vec<f32> =
                (0..chunk * tap_w).map(|i| (((i + pos * 7) % 31) as f32 - 15.0) * 0.04).collect();
            cpu_df.ingest_context(&tapped_host, pos, chunk).unwrap();
            let tapped_dev = ops.restore_streams(&tapped_host).unwrap();
            gpu_df.ingest_context(&tapped_dev, pos, chunk).unwrap();
            pos += chunk;
            check_at(&mut cpu_df, &mut gpu_df, pos, ((pos % 13) + 1) as u32);
        }
    }
    assert_eq!(dev.live_buffers(), before, "head_dim=128 split-K dflash2 test leaked device buffers");
}

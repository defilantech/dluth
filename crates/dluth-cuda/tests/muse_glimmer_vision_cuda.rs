//! CUDA vs CPU oracle tests for the Muse-Glimmer-1.5 ViT-G/14 perception encoder (`#198`).
//!
//! 1. Non-ignored synthetic mixed MXFP8 + W4A16 NVFP4 + BF16 test (including both `head_dim = 8`
//!    and `head_dim = 96` TC FlashAttention paths) checking `CudaMuseGlimmerVision` against
//!    `CpuMuseGlimmerVision`.
//! 2. `#[ignore]` real 30B checkpoint test on GB10 (`DLUTH_MUSE_GLIMMER_30B`):
//!    - verifies GPU vs CPU oracle numerical parity on a small image (56x56);
//!    - benchmarks ViT-G/14 latency at 512x512 and 1024x1024;
//!    - runs end-to-end multimodal generation with a crisp colored-shape synthetic image and
//!      prints the model's description.

use dluth_core::{bf16_to_f32, f32_to_bf16};
use dluth_cuda::muse_glimmer::CudaMuseGlimmerOps;
use dluth_cuda::muse_glimmer_vision::CudaMuseGlimmerVision;
use dluth_cuda::{CudaDevice, Module};
use dluth_kernels::vision::GridThw;
use dluth_model::muse_glimmer::{
    load_config, load_processor_configs, preprocess_image_rgb, CpuMuseGlimmerVision, MuseGlimmer, MuseGlimmerConfig,
    MuseGlimmerEffort, MuseGlimmerKvMode, MuseGlimmerLayerKind, MuseGlimmerVisionConfig, MuseGlimmerVisionEncoder,
    MuseGlimmerVisionLayerKind, MuseGlimmerVisionTokens, MuseGlimmerWeightFormat,
};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use serde_json::{json, Map};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

struct TestTensor {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn bf16_tensor(name: &str, shape: &[usize], vals: &[f32]) -> TestTensor {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    TestTensor { name: name.to_string(), dtype: "BF16", shape: shape.to_vec(), bytes }
}

fn f32_tensor(name: &str, shape: &[usize], vals: &[f32]) -> TestTensor {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    TestTensor { name: name.to_string(), dtype: "F32", shape: shape.to_vec(), bytes }
}

fn raw_tensor(name: &str, dtype: &'static str, shape: &[usize], bytes: Vec<u8>) -> TestTensor {
    TestTensor { name: name.to_string(), dtype, shape: shape.to_vec(), bytes }
}

fn write_safetensors(path: &Path, tensors: &[TestTensor]) {
    let mut header = Map::new();
    let mut data = Vec::new();
    for t in tensors {
        let start = data.len();
        data.extend_from_slice(&t.bytes);
        let end = data.len();
        header.insert(t.name.clone(), json!({ "dtype": t.dtype, "shape": t.shape, "data_offsets": [start, end] }));
    }
    let header_bytes = serde_json::to_string(&header).unwrap().into_bytes();
    let mut file = Vec::with_capacity(8 + header_bytes.len() + data.len());
    file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file.extend_from_slice(&header_bytes);
    file.extend_from_slice(&data);
    std::fs::write(path, file).unwrap();
}

fn temp_dir(tag: &str) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "dluth-mg-vis-cuda-{tag}-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run_synthetic_parity(hidden_size: usize, intermediate_size: usize, num_heads: usize) {
    let dev = CudaDevice::open(0).expect("open GB10");
    let module = Module::load_embedded(&dev).expect("load cubin");

    let dir = temp_dir(&format!("h{hidden_size}"));
    let vis = MuseGlimmerVisionConfig {
        num_hidden_layers: 2,
        hidden_size,
        intermediate_size,
        num_attention_heads: num_heads,
        patch_size: 2,
        patch_temporal: 2,
        merge_size: 2,
        pos_emb_height: 4,
        pos_emb_width: 4,
        max_position_embeddings: 16,
        layer_norm_eps: 1e-5,
        rope_theta: 10_000.0,
        video_compression_ratio: 4,
        layer_types: vec![MuseGlimmerVisionLayerKind::WindowAttention, MuseGlimmerVisionLayerKind::FullAttention],
        out_hidden_size: hidden_size * 4,
        projector_hidden_size: 64,
    };
    let cfg = MuseGlimmerConfig {
        weight_format: MuseGlimmerWeightFormat::ModelOptNvfp4,
        bos_token_id: 1,
        eos_token_ids: vec![2],
        pad_token_id: 0,
        image_token_id: Some(10),
        video_token_id: Some(11),
        vocab_size: 32,
        hidden_size: 64,
        intermediate_size: 64,
        num_hidden_layers: 1,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: 16,
        max_position_embeddings: 64,
        rms_norm_eps: 1e-5,
        post_norm_eps: 1e-5,
        qk_scale_factor: 1.0,
        output_multiplier: 1.0,
        final_logit_softcapping: 20.0,
        rope_theta: 10_000.0,
        sliding_window: 16,
        layer_types: vec![MuseGlimmerLayerKind::FullAttention],
        layer_rope_theta: vec![0.0],
        vision: Some(vis.clone()),
    };

    let make_bf16 = |rows: usize, cols: usize, seed: usize| -> Vec<f32> {
        (0..rows * cols)
            .map(|i| {
                let v = (((i.wrapping_mul(37).wrapping_add(seed * 19)) % 29) as f32 - 14.0) * 0.03;
                bf16_to_f32(f32_to_bf16(v))
            })
            .collect()
    };

    let mut tensors = Vec::new();
    let vt = "model.vision_tower";
    let d = hidden_size;
    let inter = intermediate_size;
    tensors.push(bf16_tensor(
        &format!("{vt}.patch_embedder.patch_embedding.weight"),
        &[d, vis.patch_input_dim()],
        &make_bf16(d, vis.patch_input_dim(), 1),
    ));
    tensors.push(bf16_tensor(
        &format!("{vt}.patch_embedder.position_embedding_table.weight"),
        &[16, d],
        &make_bf16(16, d, 2),
    ));
    tensors.push(bf16_tensor(&format!("{vt}.ln_pre.weight"), &[d], &vec![1.0; d]));
    tensors.push(bf16_tensor(&format!("{vt}.ln_pre.bias"), &[d], &vec![0.0; d]));
    tensors.push(bf16_tensor(&format!("{vt}.ln_post.weight"), &[d], &vec![1.0; d]));
    tensors.push(bf16_tensor(&format!("{vt}.ln_post.bias"), &[d], &vec![0.0; d]));

    let fp8_table: [u8; 8] = [0x38, 0x34, 0x30, 0x28, 0xB8, 0xB4, 0xB0, 0xA8];
    for i in 0..2 {
        let p = format!("{vt}.layers.{i}");
        tensors.push(bf16_tensor(&format!("{p}.norm1.weight"), &[d], &vec![1.0; d]));
        tensors.push(bf16_tensor(&format!("{p}.norm1.bias"), &[d], &make_bf16(d, 1, 5 + i)));
        tensors.push(bf16_tensor(&format!("{p}.norm2.weight"), &[d], &vec![1.0; d]));
        tensors.push(bf16_tensor(&format!("{p}.norm2.bias"), &[d], &make_bf16(d, 1, 7 + i)));
        for (k, name) in ["q_proj", "k_proj", "v_proj", "proj"].iter().enumerate() {
            let prefix = format!("{p}.attn.{name}");
            let w: Vec<u8> = (0..d * d).map(|idx| fp8_table[(idx.wrapping_mul(13) + i + k) % 8]).collect();
            tensors.push(raw_tensor(&format!("{prefix}.weight"), "F8_E4M3", &[d, d], w));
            tensors.push(raw_tensor(
                &format!("{prefix}.weight_scale_inv"),
                "U8",
                &[d, d / 32],
                vec![123u8; d * (d / 32)],
            ));
            tensors.push(bf16_tensor(&format!("{prefix}.bias"), &[d], &make_bf16(d, 1, 10 + i * 4 + k)));
        }
        let fc1_codes: Vec<u8> =
            (0..inter * (d / 2)).map(|idx| ((idx * 7 + i) % 16) as u8 | ((((idx * 3 + 5) % 16) as u8) << 4)).collect();
        tensors.push(raw_tensor(&format!("{p}.mlp.fc1.weight"), "U8", &[inter, d / 2], fc1_codes));
        tensors.push(raw_tensor(
            &format!("{p}.mlp.fc1.weight_scale"),
            "F8_E4M3",
            &[inter, d / 16],
            vec![0x34u8; inter * (d / 16)],
        ));
        tensors.push(f32_tensor(&format!("{p}.mlp.fc1.weight_scale_2"), &[1], &[0.125]));
        tensors.push(bf16_tensor(&format!("{p}.mlp.fc1.bias"), &[inter], &make_bf16(inter, 1, 30 + i)));

        let fc2_w: Vec<u8> = (0..d * inter).map(|idx| fp8_table[(idx.wrapping_mul(11) + i) % 8]).collect();
        tensors.push(raw_tensor(&format!("{p}.mlp.fc2.weight"), "F8_E4M3", &[d, inter], fc2_w));
        tensors.push(raw_tensor(
            &format!("{p}.mlp.fc2.weight_scale_inv"),
            "U8",
            &[d, inter / 32],
            vec![123u8; d * (inter / 32)],
        ));
        tensors.push(bf16_tensor(&format!("{p}.mlp.fc2.bias"), &[d], &make_bf16(d, 1, 40 + i)));
    }
    tensors.push(bf16_tensor("model.vision_adapter.fc1.weight", &[64, d * 4], &make_bf16(64, d * 4, 50)));
    tensors.push(bf16_tensor("model.vision_adapter.fc2.weight", &[64, 64], &make_bf16(64, 64, 51)));
    tensors.push(bf16_tensor("model.vision_projection.weight", &[64, 64], &make_bf16(64, 64, 52)));

    write_safetensors(&dir.join("model.safetensors"), &tensors);
    let weights = Weights::open_dir(&dir).unwrap();
    let cpu = CpuMuseGlimmerVision::load(&cfg, &weights).unwrap();
    let gpu = CudaMuseGlimmerVision::load(&dev, &module, &cfg, &weights).unwrap();

    // Non-square 6x8 grid (> 4x4 window) -> exercises both window & full attention + non-square pos_embed.
    let grids = [GridThw { t: 1, h: 6, w: 8 }];
    let patches: Vec<f32> = (0..48 * vis.patch_input_dim()).map(|i| ((i % 23) as f32 - 11.0) * 0.08).collect();
    let cpu_out = cpu.encode(&patches, &grids).unwrap();
    let gpu_out = gpu.encode(&patches, &grids).unwrap();
    assert_eq!(cpu_out.len(), gpu_out.len());
    let max_diff = cpu_out.iter().zip(&gpu_out).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mse = cpu_out.iter().zip(&gpu_out).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / cpu_out.len() as f32;
    eprintln!(
        "Muse-Glimmer synthetic ViT parity (d={d}, head_dim={}): max_diff={max_diff:.6}, rmse={:.6}",
        d / num_heads,
        mse.sqrt()
    );
    assert!(max_diff < 0.05, "CUDA vs CPU vision max_diff {max_diff} too large");
    assert!(mse.sqrt() < 0.015, "CUDA vs CPU vision rmse {} too large", mse.sqrt());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn tiny_muse_glimmer_vision_cuda_matches_cpu_oracle() {
    // Exercises fallback `vision_attend_seg` (head_dim=8) AND TC `mg_vit_attend_seg_tc_d96` (head_dim=96).
    run_synthetic_parity(32, 64, 4);
    run_synthetic_parity(192, 256, 2);
}

#[test]
#[ignore]
fn real_muse_glimmer_30b_vision_cuda_parity_and_end_to_end() {
    let Some(dir) = std::env::var_os("DLUTH_MUSE_GLIMMER_30B") else {
        eprintln!("skip: DLUTH_MUSE_GLIMMER_30B not set");
        return;
    };
    let dir = PathBuf::from(dir);
    let cfg = load_config(&dir).expect("load config");
    let vis_cfg = cfg.vision.as_ref().expect("vision_config").clone();
    let (img_cfg, _) = load_processor_configs(&dir, &vis_cfg).expect("load processor config");
    let tok = Tokenizer::from_dir(&dir).expect("load tokenizer");
    let vtoks = MuseGlimmerVisionTokens::resolve(&cfg, &tok).expect("resolve vision tokens");
    let weights = Weights::open_dir(&dir).expect("open weights");

    let dev = CudaDevice::open(0).expect("open GB10");
    let module = Module::load_embedded(&dev).expect("load cubin");

    // 1. Load CUDA ViT-G/14 and verify exact numerical parity vs CPU oracle on a 56x56 (4x4 patches) image.
    let t0 = Instant::now();
    let gpu_vis = CudaMuseGlimmerVision::load(&dev, &module, &cfg, &weights).expect("load CUDA vision");
    eprintln!(
        "Loaded CUDA ViT-G/14 ({:.2} GB) in {:.2}s",
        gpu_vis.weight_bytes() as f64 / 1e9,
        t0.elapsed().as_secs_f64()
    );

    let mut small_rgb = vec![0u8; 56 * 56 * 3];
    for y in 0..56 {
        for x in 0..56 {
            let off = (y * 56 + x) * 3;
            small_rgb[off] = if x < 28 { 230 } else { 20 };
            small_rgb[off + 1] = if y < 28 { 220 } else { 30 };
            small_rgb[off + 2] = 40;
        }
    }
    let small_prep = preprocess_image_rgb(&small_rgb, 56, 56, &img_cfg).unwrap();
    assert_eq!(small_prep.grid, GridThw { t: 1, h: 4, w: 4 });
    let gpu_small = gpu_vis.encode(&small_prep.patches, &[small_prep.grid]).expect("GPU encode 56x56");

    let cpu_vis = CpuMuseGlimmerVision::load(&cfg, &weights).expect("load CPU vision");
    let cpu_small = cpu_vis.encode(&small_prep.patches, &[small_prep.grid]).expect("CPU encode 56x56");
    drop(cpu_vis);

    let max_diff = cpu_small.iter().zip(&gpu_small).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    let mse = cpu_small.iter().zip(&gpu_small).map(|(a, b)| (a - b).powi(2)).sum::<f32>() / cpu_small.len() as f32;
    let dot: f64 = cpu_small.iter().zip(&gpu_small).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
    let n1: f64 = cpu_small.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
    let n2: f64 = gpu_small.iter().map(|&b| (b as f64).powi(2)).sum::<f64>().sqrt();
    let cos = dot / (n1 * n2);
    eprintln!(
        "Real 50-layer ViT-G/14 CUDA vs CPU parity (56x56, 16 patches -> 4 tokens): cos={cos:.6}, rmse={:.6}, max_diff={max_diff:.6}",
        mse.sqrt()
    );
    assert!(cos > 0.998, "cosine similarity {cos} too low");

    // 2. Benchmark ViT-G/14 latency at 512x512 and 1024x1024 on GB10.
    for side in [512usize, 1024usize] {
        let mut rgb = vec![0u8; side * side * 3];
        for y in 0..side {
            for x in 0..side {
                let off = (y * side + x) * 3;
                // Bright red square on solid blue background!
                let in_sq = x >= side / 4 && x < 3 * side / 4 && y >= side / 4 && y < 3 * side / 4;
                rgb[off] = if in_sq { 240 } else { 15 };
                rgb[off + 1] = 20;
                rgb[off + 2] = if in_sq { 20 } else { 235 };
            }
        }
        let prep = preprocess_image_rgb(&rgb, side, side, &img_cfg).unwrap();
        let _warm = gpu_vis.encode(&prep.patches, &[prep.grid]).unwrap();
        let t = Instant::now();
        let emb = gpu_vis.encode(&prep.patches, &[prep.grid]).unwrap();
        let ms = t.elapsed().as_secs_f64() * 1000.0;
        eprintln!(
            "GB10 ViT-G/14 {side}x{side} (grid={}x{}, {} patches -> {} merged tokens): {ms:.1} ms ({} floats)",
            prep.grid.h,
            prep.grid.w,
            prep.grid.patches(),
            prep.num_tokens,
            emb.len()
        );
    }

    // 3. End-to-end multimodal generation: feed a 224x224 solid red circle on pure white background.
    let side = 224usize;
    let mut rgb = vec![255u8; side * side * 3];
    let cx = side as isize / 2;
    let cy = side as isize / 2;
    let r2 = (side as isize / 3).pow(2);
    for y in 0..side {
        for x in 0..side {
            let dx = x as isize - cx;
            let dy = y as isize - cy;
            if dx * dx + dy * dy <= r2 {
                let off = (y * side + x) * 3;
                rgb[off] = 235;
                rgb[off + 1] = 20;
                rgb[off + 2] = 20;
            }
        }
    }
    let prep = preprocess_image_rgb(&rgb, side, side, &img_cfg).unwrap();
    let img_embeds = gpu_vis.encode(&prep.patches, &[prep.grid]).unwrap();

    let ops = CudaMuseGlimmerOps::with_kv_mode(&dev, &module, cfg.clone(), &weights, 2048, MuseGlimmerKvMode::Bf16)
        .expect("load CUDA LLM");
    let mut model = MuseGlimmer::from_ops(ops);

    let prefix = format!(
        "<|begin_of_text|><|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\n\
Knowledge cutoff: 2026-02-28.\n\n\
Reasoning strength: {}.\n\n\
Use the appropriate recipient for each message:\n\n\
- \"self\": private reasoning and tool planning.\n\
- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n\
- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n\
# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|><|start|>user<|message|>",
        MuseGlimmerEffort::Low.strength()
    );
    let mut pre_toks = tok.encode(&prefix).unwrap();
    pre_toks.push(vtoks.image_start_token_id);
    let mut post_toks = vec![vtoks.image_end_token_id];
    post_toks.extend(
        tok.encode("What shape and color are in this image? Reply in one short sentence.<|eot|><|start|>assistant")
            .unwrap(),
    );

    model.prefill_no_logits(&pre_toks).unwrap();
    model.prefill_embeds_no_logits(&img_embeds).unwrap();
    let first_logits = model.step_batch(&post_toks).unwrap();
    let mut next = first_logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
    let mut generated = vec![next];
    let eot = tok.token_id("<|eot|>").unwrap_or_else(|| cfg.primary_eos());
    for _ in 1..128 {
        if next == eot || cfg.eos_token_ids.contains(&next) {
            break;
        }
        next = model.step_argmax(next).unwrap();
        generated.push(next);
    }
    let reply = tok.decode(&generated);
    eprintln!("Multimodal 30B reply to red circle on white:\n{reply}");
    let lower = reply.to_ascii_lowercase();
    assert!(
        lower.contains("red") && (lower.contains("circle") || lower.contains("dot") || lower.contains("round")),
        "expected model to recognize red circle, got: {reply:?}"
    );
}

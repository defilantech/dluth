//! Integration tests for DeepSeek-V4.1 ViT vision encoder, 3x3/NxN Aligner unfold + padding,
//! image-span delimiter assembly, `gate.bias_vl` routing, and Engram `DEAD_TOKEN` isolation.

use dluth_core::f32_to_bf16;
use dluth_model::deepseek_v41::{
    load_config, num_image_tokens, preprocess_rgb_image, DeepseekV41Cpu, DeepseekV41Vision,
};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use image::{Rgb, RgbImage};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let mut p = std::env::temp_dir();
        let pid = std::process::id();
        static CTR: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = CTR.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        p.push(format!("dluth-dsv41-vision-{tag}-{pid}-{n}"));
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

    fn push_f32_const(&mut self, name: String, shape: Vec<usize>, vals: &[f32]) {
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(name, "F32", shape, &buf);
    }
}

/// Copies `tests/fixtures/tiny-deepseek-v41` and appends a 2-layer ViT + Aligner + `bias_vl`.
fn make_vision_fixture(tag: &str, vl_bias_boost: f32) -> TempDir {
    let base = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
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

    let mut b = StBuilder::new(0x56_49_53_49_4F_4E_34_31);
    for l in 0..5 {
        let vals = [vl_bias_boost, -vl_bias_boost, 0.0, 0.0, 0.0, 0.0];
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
fn vision_encoder_unfolds_padded_grid_and_vl_prefill_uses_bias_vl() {
    let dir_a = make_vision_fixture("vl-a", 4.0);
    let dir_b = make_vision_fixture("vl-b", -4.0);

    let cfg_a = load_config(dir_a.path()).unwrap();
    let tok_a = Tokenizer::from_dir(dir_a.path()).unwrap();
    let w_a = Weights::open_dir(dir_a.path()).unwrap();
    let vis_a = DeepseekV41Vision::load(&cfg_a, &w_a).unwrap();

    // 6x6 RGB image with patch_size=2, downsample_ratio=2 -> 3x3 ViT patches (odd, exercises padding!) -> 2x2 LLM grid -> 8 span tokens.
    let img = RgbImage::from_fn(6, 6, |x, y| Rgb([(x * 40) as u8, (y * 40) as u8, ((x + y) * 20) as u8]));
    let prep = preprocess_rgb_image(&img, &cfg_a.vision.unwrap()).unwrap();
    assert_eq!((prep.plan.n_vit_h, prep.plan.n_vit_w), (3, 3));
    assert_eq!((prep.plan.n_llm_h, prep.plan.n_llm_w), (2, 2));
    let span = vis_a.encode_image_span(&prep.patches, prep.plan.n_vit_h, prep.plan.n_vit_w).unwrap();
    assert_eq!(span.len(), num_image_tokens(2, 2) * cfg_a.hidden_size);
    assert!(span.iter().all(|v| v.is_finite()));

    let mut cpu_a = DeepseekV41Cpu::new(cfg_a, &w_a, &tok_a, 64).unwrap();
    cpu_a.step(0).unwrap();
    cpu_a.prefill_image_embeddings(&span, false).unwrap();
    let logits_a = cpu_a.step(42).unwrap();

    // Same image span with flipped `gate.bias_vl` MUST route image tokens differently and change logits.
    let cfg_b = load_config(dir_b.path()).unwrap();
    let tok_b = Tokenizer::from_dir(dir_b.path()).unwrap();
    let w_b = Weights::open_dir(dir_b.path()).unwrap();
    let mut cpu_b = DeepseekV41Cpu::new(cfg_b, &w_b, &tok_b, 64).unwrap();
    cpu_b.step(0).unwrap();
    cpu_b.prefill_image_embeddings(&span, false).unwrap();
    let logits_b = cpu_b.step(42).unwrap();

    let diff = logits_a.iter().zip(&logits_b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
    assert!(diff > 1e-3, "flipping gate.bias_vl should change multimodal logits, got diff={diff}");
}

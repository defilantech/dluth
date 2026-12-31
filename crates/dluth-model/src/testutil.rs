//! Helpers shared by this crate's unit tests.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

static NEXT: AtomicUsize = AtomicUsize::new(0);

/// A directory under the system temp directory, unique per call, removed when dropped.
pub struct TempDir(PathBuf);

impl TempDir {
    pub fn new() -> Self {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("dluth-test-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The bytes of a safetensors file: 8-byte little-endian header length, the JSON header, the data.
pub fn safetensors_bytes(header: &str, data: &[u8]) -> Vec<u8> {
    let mut f = Vec::with_capacity(8 + header.len() + data.len());
    f.extend_from_slice(&(header.len() as u64).to_le_bytes());
    f.extend_from_slice(header.as_bytes());
    f.extend_from_slice(data);
    f
}

/// Shape numbers of the tiny synthetic Qwen3 model used across unit tests.
pub const H: usize = 8;
pub const I: usize = 16;
pub const L: usize = 1;
pub const NH: usize = 2;
pub const NKV: usize = 1;
pub const D: usize = 4;
pub const V: usize = 10;

/// How a tensor's values are chosen.
#[derive(Clone, Copy)]
pub enum Fill {
    Zeros,
    /// Small deterministic pseudo-random values from the seed; norm weights are 1.0.
    Random(u64),
}

/// Builds a model directory (config.json, two weight shards and an index) piece by piece,
/// so each test can break exactly one thing.
pub struct TinyModel {
    pub config: serde_json::Value,
    /// Name, shape and dtype name of every tensor to write.
    pub tensors: Vec<(String, Vec<usize>, &'static str)>,
    pub fill: Fill,
    pub write_second_shard: bool,
    pub index_override: Option<serde_json::Value>,
}

impl TinyModel {
    pub fn new() -> Self {
        let config = serde_json::json!({
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "hidden_size": H, "intermediate_size": I, "num_hidden_layers": L,
            "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": D,
            "vocab_size": V, "rms_norm_eps": 1e-6, "rope_theta": 1000000,
            "max_position_embeddings": 64, "tie_word_embeddings": false,
            "eos_token_id": 9, "bos_token_id": 8, "hidden_act": "silu",
            "attention_bias": false, "rope_scaling": null, "use_sliding_window": false,
            "sliding_window": null, "torch_dtype": "bfloat16"
        });
        // Written out by hand, independently of the table the loader validates against.
        let mut t: Vec<(String, Vec<usize>)> = vec![("model.embed_tokens.weight".into(), vec![V, H])];
        for i in 0..L {
            let p = format!("model.layers.{i}");
            t.push((format!("{p}.input_layernorm.weight"), vec![H]));
            t.push((format!("{p}.self_attn.q_proj.weight"), vec![NH * D, H]));
            t.push((format!("{p}.self_attn.k_proj.weight"), vec![NKV * D, H]));
            t.push((format!("{p}.self_attn.v_proj.weight"), vec![NKV * D, H]));
            t.push((format!("{p}.self_attn.o_proj.weight"), vec![H, NH * D]));
            t.push((format!("{p}.self_attn.q_norm.weight"), vec![D]));
            t.push((format!("{p}.self_attn.k_norm.weight"), vec![D]));
            t.push((format!("{p}.post_attention_layernorm.weight"), vec![H]));
            t.push((format!("{p}.mlp.gate_proj.weight"), vec![I, H]));
            t.push((format!("{p}.mlp.up_proj.weight"), vec![I, H]));
            t.push((format!("{p}.mlp.down_proj.weight"), vec![H, I]));
        }
        t.push(("model.norm.weight".into(), vec![H]));
        t.push(("lm_head.weight".into(), vec![V, H]));
        TinyModel {
            config,
            tensors: t.into_iter().map(|(n, s)| (n, s, "BF16")).collect(),
            fill: Fill::Zeros,
            write_second_shard: true,
            index_override: None,
        }
    }

    pub fn random(seed: u64) -> Self {
        TinyModel { fill: Fill::Random(seed), ..Self::new() }
    }

    pub fn without(mut self, name: &str) -> Self {
        self.tensors.retain(|(n, _, _)| n != name);
        self
    }

    pub fn with_shape(mut self, name: &str, shape: Vec<usize>) -> Self {
        self.tensors.iter_mut().find(|(n, _, _)| n == name).expect("tensor to reshape").1 = shape;
        self
    }

    pub fn with_dtype(mut self, name: &str, dtype: &'static str) -> Self {
        self.tensors.iter_mut().find(|(n, _, _)| n == name).expect("tensor to retype").2 = dtype;
        self
    }

    pub fn with_config(mut self, edit: impl FnOnce(&mut serde_json::Value)) -> Self {
        edit(&mut self.config);
        self
    }

    pub fn write(&self) -> TempDir {
        let dir = TempDir::new();
        std::fs::write(dir.path().join("config.json"), self.config.to_string()).unwrap();
        let half = self.tensors.len() / 2;
        let files = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"];
        let mut weight_map = serde_json::Map::new();
        let mut state = match self.fill {
            Fill::Random(seed) => seed.wrapping_mul(2).wrapping_add(1),
            Fill::Zeros => 0,
        };
        for (shard, chunk) in [&self.tensors[..half], &self.tensors[half..]].into_iter().enumerate() {
            let mut header = serde_json::Map::new();
            let mut data: Vec<u8> = Vec::new();
            for (name, shape, dtype) in chunk {
                let elem = match *dtype {
                    "F32" => 4,
                    "BF16" => 2,
                    "I64" => 8,
                    "U8" | "F8_E4M3" => 1,
                    other => panic!("test model: no element size for {other}"),
                };
                let n: usize = shape.iter().product();
                let start = data.len();
                for _ in 0..n {
                    let value = match self.fill {
                        Fill::Zeros => 0.0,
                        Fill::Random(_) if name.contains("norm") => 1.0,
                        Fill::Random(_) => {
                            // A 64-bit linear congruential generator; the top bits are the usable ones.
                            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            ((state >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
                        }
                    };
                    match elem {
                        8 => data.extend_from_slice(&1i64.to_le_bytes()),
                        4 => data.extend_from_slice(&value.to_le_bytes()),
                        2 => data.extend_from_slice(&dluth_core::f32_to_bf16(value).to_le_bytes()),
                        // One-byte types (packed 4-bit pairs, 8-bit floats, scale codes): zero.
                        _ => data.push(0),
                    }
                }
                header.insert(
                    name.clone(),
                    serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}),
                );
                weight_map.insert(name.clone(), files[shard].into());
            }
            if shard == 0 || self.write_second_shard {
                let bytes = safetensors_bytes(&serde_json::Value::Object(header).to_string(), &data);
                std::fs::write(dir.path().join(files[shard]), bytes).unwrap();
            }
        }
        let index = self
            .index_override
            .clone()
            .unwrap_or_else(|| serde_json::json!({"metadata": {}, "weight_map": weight_map}));
        std::fs::write(dir.path().join("model.safetensors.index.json"), index.to_string()).unwrap();
        dir
    }
}

/// Shape numbers of the tiny synthetic Inkling model used across unit tests: 8 layers in
/// blocks of 2, layers 2 to 5 looped, odd layers global, the last two layers in MXFP8.
pub mod ink {
    pub const H: usize = 32;
    pub const I: usize = 32;
    pub const L: usize = 8;
    pub const NH: usize = 4;
    pub const NKV: usize = 2;
    pub const D: usize = 8;
    pub const REL: usize = 4;
    pub const WINDOW: usize = 8;
    /// Reach of the relative-position term in a global layer; not the window, so the two
    /// cannot be confused unnoticed.
    pub const EXTENT: usize = 12;
    pub const TAPS: usize = 4;
    pub const E: usize = 8;
    pub const V: usize = 40;
    pub const V_OUT: usize = 37;
    pub const RANK: usize = 4;
    pub const LOOP: std::ops::Range<usize> = 2..6;
    pub const FIRST_MXFP8: usize = 6;
}

impl TinyModel {
    /// A model directory in the layout of a released Inkling checkpoint, all weights zero.
    pub fn inkling() -> Self {
        use ink::*;
        // Built in pieces: one literal with every key is deeper than the JSON macro allows.
        let mut text = serde_json::json!({
            "model_type": "inkling2_loop_text", "model_max_length": 4096,
            "hidden_size": H, "num_hidden_layers": L, "vocab_size": V, "unpadded_vocab_size": V_OUT,
            "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": D,
            "swa_num_attention_heads": NH, "swa_num_key_value_heads": NKV, "swa_head_dim": D,
            "d_rel": REL, "rel_extent": EXTENT, "sliding_window_size": WINDOW,
            "q_bias": false, "o_bias": false
        });
        let more = serde_json::json!({
            "log_scaling_n_floor": 16, "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6,
            "use_value_norm_no_gamma": true, "qk_l2_clip_threshold": 4.0, "rel_l2_clip_threshold": 2.0,
            "local_layer_ids": [0, 2, 4, 6], "sconv_kernel_size": TAPS,
            "final_logit_softcapping": 30.0, "n_layers_per_attn_res_block": 2,
            "attn_res_normalize_values": true
        });
        let experts = serde_json::json!({
            "n_routed_experts": E, "num_experts_per_tok": 2, "n_shared_experts": 0,
            "intermediate_size": I, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0,
            "route_scale": 2.0, "use_gate_bias": true,
            "loop_config": {"core_start": LOOP.start, "core_end": LOOP.end, "num_passes": 3,
                            "gate_rank": RANK, "is_varloop": false}
        });
        for part in [more, experts] {
            for (key, value) in part.as_object().expect("an object") {
                text[key] = value.clone();
            }
        }
        let config = serde_json::json!({
            "architectures": ["Inkling2LoopForConditionalGeneration"],
            "model_type": "inkling2_loop",
            "dtype": "bfloat16",
            "eos_token_id": 6,
            "text_config": text,
            "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
        });
        // Written out by hand, independently of the table the loader validates against.
        let (q, kv) = (NH * D, NKV * D);
        let mut t: Vec<(String, Vec<usize>, &'static str)> = vec![
            ("model.llm.embed.weight".into(), vec![V, H], "BF16"),
            ("model.llm.embed_norm.weight".into(), vec![H], "BF16"),
            ("model.llm.norm.weight".into(), vec![H], "BF16"),
            ("model.llm.unembed.weight".into(), vec![V, H], "BF16"),
            ("model.llm.attn_res.output_query".into(), vec![H], "F32"),
            ("model.llm.middle_cycle_cross_pass_queries".into(), vec![2 * LOOP.len(), H], "F32"),
            ("model.llm.middle_cycle_cross_pass_kv_queries".into(), vec![2 * LOOP.len(), H], "F32"),
            // Not part of the text model; a loader must step over these.
            ("model.visual.proj_out.weight".into(), vec![H, 8], "BF16"),
            ("model.visual.backbone.ln_pre.weight".into(), vec![8], "BF16"),
        ];
        for i in 0..L {
            let global = i % 2 == 1;
            let p = format!("model.llm.layers.{i}");
            if i > 0 {
                let shape = if global { vec![3, H] } else { vec![H] };
                t.push((format!("model.llm.attn_res.attn_queries.{}", i - 1), shape, "F32"));
            }
            t.push((format!("model.llm.attn_res.mlp_queries.{i}"), vec![H], "F32"));
            if global {
                for part in ["q", "k", "v"] {
                    t.push((format!("{p}.{part}_input_norm.weight"), vec![H], "BF16"));
                }
                for part in ["k", "v"] {
                    t.push((format!("{p}.attn.{part}_sconv.static_w"), vec![TAPS, kv], "BF16"));
                    t.push((format!("{p}.attn.{part}_sconv.weight_proj"), vec![NKV * TAPS, H], "BF16"));
                }
            } else {
                t.push((format!("{p}.attn_norm.weight"), vec![H], "BF16"));
                for part in ["k", "v"] {
                    t.push((format!("{p}.attn.{part}_sconv.weight"), vec![kv, 1, TAPS], "BF16"));
                }
            }
            for (name, shape) in [
                ("attn.wq_du.weight", vec![q, H]),
                ("attn.wk_dv.weight", vec![kv, H]),
                ("attn.wv_dv.weight", vec![kv, H]),
                ("attn.wo_ud.weight", vec![H, q]),
                ("attn.gate_attn.weight", vec![q, H]),
                ("attn.wr_du.weight", vec![NH * REL, H]),
                ("attn.attn_sink_proj.weight", vec![NH, H]),
                ("attn.q_l2_clip.scale", vec![NH, D]),
                ("attn.rel_l2_clip.scale", vec![NH, REL]),
                ("attn.rel_logits_proj.proj", vec![REL, if global { EXTENT } else { WINDOW }]),
                ("attn_sconv.weight", vec![H, 1, TAPS]),
                ("mlp_sconv.weight", vec![H, 1, TAPS]),
                ("mlp_norm.weight", vec![H]),
                ("mlp.gate.weight", vec![E, H]),
            ] {
                t.push((format!("{p}.{name}"), shape, "BF16"));
            }
            t.push((format!("{p}.mlp.gate.bias"), vec![E], "F32"));
            let x = format!("{p}.mlp.experts");
            if i < FIRST_MXFP8 {
                t.push((format!("{x}.w13_weight"), vec![E, 2 * I, H / 2], "U8"));
                t.push((format!("{x}.w13_weight_scale"), vec![E, 2 * I, H / 16], "F8_E4M3"));
                t.push((format!("{x}.w13_weight_amax"), vec![E], "F32"));
                t.push((format!("{x}.w13_weight_outer_scale_denominator"), vec![1], "F32"));
                t.push((format!("{x}.w2_weight"), vec![E, H, I / 2], "U8"));
                t.push((format!("{x}.w2_weight_scale"), vec![E, H, I / 16], "F8_E4M3"));
                t.push((format!("{x}.w2_weight_amax"), vec![E], "F32"));
                t.push((format!("{x}.w2_weight_outer_scale_denominator"), vec![1], "F32"));
            } else {
                t.push((format!("{x}.w13_weight"), vec![E, 2 * I, H], "F8_E4M3"));
                t.push((format!("{x}.w13_weight_scale"), vec![E, 2 * I, H / 32], "U8"));
                t.push((format!("{x}.w2_weight"), vec![E, H, I], "F8_E4M3"));
                t.push((format!("{x}.w2_weight_scale"), vec![E, H, I / 32], "U8"));
            }
            if LOOP.contains(&i) {
                for gate in ["attn", "k", "v", "mlp"] {
                    t.push((format!("{p}.controllers.{gate}.down_weight"), vec![RANK, 2 * H], "BF16"));
                    t.push((format!("{p}.controllers.{gate}.forget_weight"), vec![H, RANK], "BF16"));
                    t.push((format!("{p}.controllers.{gate}.gain_weight"), vec![H, RANK], "BF16"));
                }
            }
        }
        TinyModel { config, tensors: t, fill: Fill::Zeros, write_second_shard: true, index_override: None }
    }

    /// A model directory with the tiny Qwen4 text shape used by the kernel tests.
    pub fn qwen4() -> Self {
        // Built in pieces: one literal with every key is deeper than the JSON macro allows.
        let mut text = serde_json::json!({
            "model_type": "qwen4_moe_text",
            "hidden_size": 32, "num_hidden_layers": 4,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "vocab_size": 260, "max_position_embeddings": 128,
            "bos_token_id": 1, "eos_token_id": 1,
            "rms_norm_eps": 1e-6, "attention_bias": false, "tie_word_embeddings": false,
            "hidden_act": "silu", "output_gate_type": "sigmoid", "mamba_ssm_dtype": "float32",
            "hc_count": 4, "hc_lowrank": 8,
            "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 16,
            "shared_expert_intermediate_size": 16
        });
        let linear = serde_json::json!({
            "linear_conv_kernel_dim": 4, "linear_key_head_dim": 8, "linear_value_head_dim": 8,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "indexer_budget": 16, "indexer_compress_ratio": 4, "indexer_head_dim": 8,
            "indexer_kv_heads": 1, "indexer_n_heads": 2
        });
        let moe = serde_json::json!({
            "ple_layer_ids": [2], "ple_embed_dim": 16, "ple_conv_kernel_size": 4,
            "ngram_size": 3, "heads_per_ngram": 4, "ngram_vocab_size_base": 100,
            "split_ngram_parts": 4, "make_ngram_vocab_size_divisible_by": 8,
            "partial_rotary_factor": 0.25,
            "rope_parameters": {
                "rope_type": "default", "rope_theta": 10000.0, "mrope_interleaved": true,
                "mrope_section": [1, 1, 0], "partial_rotary_factor": 0.25
            }
        });
        for part in [linear, moe] {
            for (key, value) in part.as_object().expect("an object") {
                text[key] = value.clone();
            }
        }
        let config = serde_json::json!({"model_type": "qwen4_moe", "text_config": text});
        let mut t: Vec<(String, Vec<usize>, &'static str)> = vec![
            ("model.language_model.embed_tokens.weight".into(), vec![260, 32], "BF16"),
            ("lm_head.weight".into(), vec![260, 32], "BF16"),
            ("model.language_model.hyper_connection_mixer.hc_norm.weight".into(), vec![128], "BF16"),
            ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(), vec![8, 128], "BF16"),
            ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(), vec![128, 8], "BF16"),
        ];
        for layer in 0..4 {
            let p = format!("model.language_model.layers.{layer}");
            for part in ["attn_hyper_connection", "mlp_hyper_connection"] {
                let x = format!("{p}.{part}");
                t.push((format!("{x}.hc_norm.weight"), vec![128], "BF16"));
                t.push((format!("{x}.input_mix_weight_down.weight"), vec![8, 128], "BF16"));
                t.push((format!("{x}.input_mix_weight_up.weight"), vec![128, 8], "BF16"));
                t.push((format!("{x}.block_inject_weight.weight"), vec![4, 128], "BF16"));
            }
            if layer == 3 {
                let x = format!("{p}.self_attn");
                for (name, shape) in [
                    ("q_proj.weight", vec![128, 32]),
                    ("k_proj.weight", vec![32, 32]),
                    ("v_proj.weight", vec![32, 32]),
                    ("o_proj.weight", vec![32, 64]),
                    ("q_norm.weight", vec![16]),
                    ("k_norm.weight", vec![16]),
                    ("indexer.index_qk_proj.weight", vec![24, 32]),
                    ("indexer.q_layernorm.weight", vec![8]),
                    ("indexer.k_layernorm.weight", vec![8]),
                ] {
                    t.push((format!("{x}.{name}"), shape, "BF16"));
                }
            } else {
                let x = format!("{p}.linear_attn");
                for (name, shape) in [
                    ("in_proj_qkv.weight", vec![64, 32]),
                    ("in_proj_z.weight", vec![32, 32]),
                    ("in_proj_a.weight", vec![4, 32]),
                    ("in_proj_b.weight", vec![4, 32]),
                    ("conv1d.weight", vec![64, 1, 4]),
                    ("A_log", vec![4]),
                    ("dt_bias", vec![4]),
                    ("norm.weight", vec![8]),
                    ("out_proj.weight", vec![32, 32]),
                ] {
                    t.push((format!("{x}.{name}"), shape, "BF16"));
                }
            }
            let mlp = format!("{p}.mlp");
            for (name, shape) in [
                ("gate.weight", vec![8, 32]),
                ("experts.gate_up_proj", vec![8, 32, 32]),
                ("experts.down_proj", vec![8, 32, 16]),
                ("shared_expert.gate_proj.weight", vec![16, 32]),
                ("shared_expert.up_proj.weight", vec![16, 32]),
                ("shared_expert.down_proj.weight", vec![32, 16]),
                ("shared_expert_gate.weight", vec![1, 32]),
            ] {
                t.push((format!("{mlp}.{name}"), shape, "BF16"));
            }
            if layer == 1 {
                let x = format!("{p}.ple");
                for (name, shape) in [
                    ("key_proj.weight", vec![128, 16]),
                    ("value_proj.weight", vec![32, 16]),
                    ("norm_key.weight", vec![128]),
                    ("norm_query.weight", vec![128]),
                    ("norm_conv.weight", vec![128]),
                    ("conv1d.weight", vec![128, 1, 4]),
                ] {
                    t.push((format!("{x}.{name}"), shape, "BF16"));
                }
                let e = format!("{x}.ple_embedding");
                t.push((format!("{e}.layer_multipliers"), vec![3], "I64"));
                t.push((format!("{e}.ngram_heads_offsets"), vec![8], "I64"));
                t.push((format!("{e}.ngram_heads_vocab_sizes"), vec![8], "I64"));
                for shard in 0..4 {
                    t.push((format!("{e}.ngram_embedding.shard_{shard}.weight"), vec![232, 2], "BF16"));
                }
            }
        }
        TinyModel { config, tensors: t, fill: Fill::Random(0x5154), write_second_shard: true, index_override: None }
    }

    /// Edits the nested text configuration of an Inkling model.
    pub fn with_text_config(mut self, edit: impl FnOnce(&mut serde_json::Value)) -> Self {
        edit(&mut self.config["text_config"]);
        self
    }

    /// Tiny 4-layer Ling-3.3-flash (`bailing_moe_v3_vl`) BF16 fixture:
    /// layer 0 = dense + KDA, layers 1..2 = MoE + KDA (layer 2 clamped), layer 3 = MoE + CSA (clamped),
    /// plus a tiny 2-block `qwen3_moe_vit` vision encoder and 2-layer `linear_proj`.
    pub fn ling3() -> Self {
        Self::ling3_with_fp8(false)
    }

    /// Tiny 4-layer Ling-3.3-flash (`bailing_moe_v3_vl`) fixture with block-wise `[16, 16]` FP8 E4M3 linears.
    pub fn ling3_fp8() -> Self {
        Self::ling3_with_fp8(true)
    }

    fn ling3_with_fp8(fp8: bool) -> Self {
        let (h, inter, moe_i, shared_i, v) = (64usize, 96usize, 32usize, 32usize, 256usize);
        let (nh, hd, qlora, kvlora, nope, rope, vd) = (4usize, 16usize, 32usize, 32usize, 16usize, 8usize, 16usize);
        let (inh, idim, ratio, itopk) = (2usize, 16usize, 4usize, 16usize);
        let (n_exp, topk, n_grp, topk_grp, conv_k) = (8usize, 2usize, 2usize, 1usize, 4usize);
        let (v_depth, v_h, v_i, v_heads, v_pos, v_out) = (2usize, 32usize, 64usize, 4usize, 16usize, 128usize);
        let blk = 16usize;

        let mut text = serde_json::json!({
            "model_type": "bailing_hybrid",
            "num_hidden_layers": 4,
            "hidden_size": h,
            "intermediate_size": inter,
            "vocab_size": v,
            "max_position_embeddings": 1024,
            "first_k_dense_replace": 1,
            "eos_token_id": 250,
            "pad_token_id": 251,
            "num_attention_heads": nh,
            "num_key_value_heads": nh,
            "head_dim": hd,
            "q_lora_rank": qlora,
            "kv_lora_rank": kvlora,
            "qk_nope_head_dim": nope,
            "qk_rope_head_dim": rope,
            "v_head_dim": vd,
            "qk_head_dim": nope + rope,
            "rotary_dim": rope,
            "partial_rotary_factor": 0.5,
            "rope_theta": 20000000.0,
            "rms_norm_eps": 1e-6,
            "rope_interleave": true,
            "rope_scaling": null,
            "mrope_section": [1, 1, 2],
            "use_interleaved_frame_timestamp": true
        });
        let attn_extra = serde_json::json!({
            "layer_group_size": [1, 1, 1, 0],
            "group_norm_size": 1,
            "linear_silu": true,
            "use_mla_nope": false,
            "short_conv_kernel_size": conv_k,
            "gated_attention_proj_granularity_type": "head_wise",
            "no_kda_lora": true,
            "kda_safe_gate": true,
            "kda_lower_bound": -5.0,
            "index_n_heads": inh,
            "index_head_dim": idim,
            "index_topk": itopk,
            "index_compress_ratio": ratio,
            "index_weighted_pooling": true,
            "index_k_norm_type": "LayerNorm",
            "index_k_norm_eps": 1e-6,
            "indexer_rope_interleave": true
        });
        let moe_extra = serde_json::json!({
            "num_experts": n_exp,
            "num_experts_per_tok": topk,
            "moe_intermediate_size": moe_i,
            "moe_shared_expert_intermediate_size": shared_i,
            "num_shared_experts": 1,
            "n_group": n_grp,
            "topk_group": topk_grp,
            "score_function": "sigmoid",
            "scoring_func": "sigmoid",
            "topk_method": "noaux_tc",
            "moe_router_enable_expert_bias": true,
            "norm_topk_prob": true,
            "routed_scaling_factor": 2.5,
            "hidden_act": "silu",
            "use_qkv_bias": false,
            "use_bias": false,
            "tie_word_embeddings": false,
            "use_attention_residual": false,
            "use_power_adaptive_activation": false,
            "use_latent_moe": false,
            "num_nextn_predict_layers": 0,
            "expert_swiglu_limit_list": [0, 0, 10, 10],
            "share_expert_swiglu_limit_list": [0, 0, 10, 10]
        });
        for part in [attn_extra, moe_extra] {
            for (k, val) in part.as_object().expect("json object") {
                text[k] = val.clone();
            }
        }
        let vision = serde_json::json!({
            "model_type": "qwen3_moe_vit",
            "depth": v_depth,
            "hidden_size": v_h,
            "hidden_act": "gelu_pytorch_tanh",
            "intermediate_size": v_i,
            "num_heads": v_heads,
            "in_channels": 3,
            "patch_size": 4,
            "spatial_merge_size": 2,
            "temporal_patch_size": 2,
            "num_position_embeddings": v_pos,
            "out_hidden_size": v_out,
            "deepstack_visual_indexes": [],
            "disable_merger_proj": true
        });
        let mut config = serde_json::json!({
            "model_type": "bailing_moe_v3_vl",
            "architectures": ["BailingMoeV3VLForConditionalGeneration"],
            "tie_word_embeddings": false,
            "norm_query_embeds": false,
            "image_token_id": 252,
            "video_token_id": 253,
            "vision_start_token_id": 254,
            "vision_end_token_id": 255,
            "text_config": text,
            "vision_config": vision
        });
        if fp8 {
            config["quantization_config"] = serde_json::json!({
                "quant_method": "fp8",
                "fmt": "e4m3",
                "activation_scheme": "dynamic",
                "weight_block_size": [blk, blk]
            });
        }

        let mut t: Vec<(String, Vec<usize>, &'static str)> = vec![
            ("model.word_embeddings.weight".into(), vec![v, h], "BF16"),
            ("model.norm.weight".into(), vec![h], "BF16"),
            ("lm_head.weight".into(), vec![v, h], "BF16"),
        ];
        let push_lin = |t: &mut Vec<(String, Vec<usize>, &'static str)>, prefix: String, rows: usize, cols: usize| {
            if fp8 {
                t.push((format!("{prefix}.weight"), vec![rows, cols], "F8_E4M3"));
                t.push((format!("{prefix}.weight_scale_inv"), vec![rows.div_ceil(blk), cols.div_ceil(blk)], "F32"));
            } else {
                t.push((format!("{prefix}.weight"), vec![rows, cols], "BF16"));
            }
        };

        let kda_dim = nh * hd;
        for l in 0..4usize {
            let lp = format!("model.layers.{l}");
            t.push((format!("{lp}.input_layernorm.weight"), vec![h], "BF16"));
            t.push((format!("{lp}.post_attention_layernorm.weight"), vec![h], "BF16"));
            let ap = format!("{lp}.attention");
            if l < 3 {
                for name in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] {
                    push_lin(&mut t, format!("{ap}.{name}"), kda_dim, h);
                }
                push_lin(&mut t, format!("{ap}.o_proj"), h, kda_dim);
                t.push((format!("{ap}.b_proj.weight"), vec![nh, h], "BF16"));
                for name in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                    t.push((format!("{ap}.{name}.weight"), vec![kda_dim, 1, conv_k], "BF16"));
                }
                t.push((format!("{ap}.A_log"), vec![nh], "F32"));
                t.push((format!("{ap}.dt_bias"), vec![kda_dim], "F32"));
                t.push((format!("{ap}.o_norm.weight"), vec![hd], "BF16"));
            } else {
                push_lin(&mut t, format!("{ap}.q_a_proj"), qlora, h);
                t.push((format!("{ap}.q_a_layernorm.weight"), vec![qlora], "BF16"));
                push_lin(&mut t, format!("{ap}.q_b_proj"), nh * (nope + rope), qlora);
                push_lin(&mut t, format!("{ap}.kv_a_proj_with_mqa"), kvlora + rope, h);
                t.push((format!("{ap}.kv_a_layernorm.weight"), vec![kvlora], "BF16"));
                t.push((format!("{ap}.w_kc"), vec![nh, nope, kvlora], "BF16"));
                t.push((format!("{ap}.w_vc"), vec![nh, kvlora, vd], "BF16"));
                t.push((format!("{ap}.g_proj.weight"), vec![nh, h], "BF16"));
                push_lin(&mut t, format!("{ap}.dense"), h, nh * vd);
                let ip = format!("{ap}.indexer");
                t.push((format!("{ip}.wq_b.weight"), vec![inh * idim, qlora], "BF16"));
                t.push((format!("{ip}.wk.weight"), vec![idim, h], "BF16"));
                t.push((format!("{ip}.wk_gate.weight"), vec![idim, h], "BF16"));
                t.push((format!("{ip}.wk_gate_ape"), vec![ratio, idim], "BF16"));
                t.push((format!("{ip}.k_norm.weight"), vec![idim], "BF16"));
                t.push((format!("{ip}.k_norm.bias"), vec![idim], "BF16"));
                t.push((format!("{ip}.weights_proj.weight"), vec![inh, h], "BF16"));
            }

            let mp = format!("{lp}.mlp");
            if l == 0 {
                push_lin(&mut t, format!("{mp}.gate_proj"), inter, h);
                push_lin(&mut t, format!("{mp}.up_proj"), inter, h);
                push_lin(&mut t, format!("{mp}.down_proj"), h, inter);
            } else {
                t.push((format!("{mp}.gate.weight"), vec![n_exp, h], "BF16"));
                t.push((format!("{mp}.gate.expert_bias"), vec![n_exp], "F32"));
                push_lin(&mut t, format!("{mp}.shared_experts.gate_proj"), shared_i, h);
                push_lin(&mut t, format!("{mp}.shared_experts.up_proj"), shared_i, h);
                push_lin(&mut t, format!("{mp}.shared_experts.down_proj"), h, shared_i);
                for e in 0..n_exp {
                    let ep = format!("{mp}.experts.{e}");
                    push_lin(&mut t, format!("{ep}.gate_proj"), moe_i, h);
                    push_lin(&mut t, format!("{ep}.up_proj"), moe_i, h);
                    push_lin(&mut t, format!("{ep}.down_proj"), h, moe_i);
                }
            }
        }

        // Vision encoder + projector.
        t.push(("model.visual.patch_embed.proj.weight".into(), vec![v_h, 3, 2, 4, 4], "BF16"));
        t.push(("model.visual.patch_embed.proj.bias".into(), vec![v_h], "BF16"));
        t.push(("model.visual.pos_embed.weight".into(), vec![v_pos, v_h], "BF16"));
        t.push(("model.visual.merger.norm.weight".into(), vec![v_h], "BF16"));
        t.push(("model.visual.merger.norm.bias".into(), vec![v_h], "BF16"));
        for b in 0..v_depth {
            let bp = format!("model.visual.blocks.{b}");
            for p in ["norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"] {
                t.push((format!("{bp}.{p}"), vec![v_h], "BF16"));
            }
            t.push((format!("{bp}.attn.qkv.weight"), vec![3 * v_h, v_h], "BF16"));
            t.push((format!("{bp}.attn.qkv.bias"), vec![3 * v_h], "BF16"));
            t.push((format!("{bp}.attn.proj.weight"), vec![v_h, v_h], "BF16"));
            t.push((format!("{bp}.attn.proj.bias"), vec![v_h], "BF16"));
            t.push((format!("{bp}.mlp.linear_fc1.weight"), vec![v_i, v_h], "BF16"));
            t.push((format!("{bp}.mlp.linear_fc1.bias"), vec![v_i], "BF16"));
            t.push((format!("{bp}.mlp.linear_fc2.weight"), vec![v_h, v_i], "BF16"));
            t.push((format!("{bp}.mlp.linear_fc2.bias"), vec![v_h], "BF16"));
        }
        t.push(("linear_proj.0.weight".into(), vec![h, v_out], "BF16"));
        t.push(("linear_proj.0.bias".into(), vec![h], "BF16"));
        t.push(("linear_proj.2.weight".into(), vec![h, h], "BF16"));
        t.push(("linear_proj.2.bias".into(), vec![h], "BF16"));

        TinyModel { config, tensors: t, fill: Fill::Random(0x4C33), write_second_shard: true, index_override: None }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_writes_a_valid_directory() {
        let dir = TinyModel::qwen4().write();
        let cfg = crate::qwen4::config::load_config(dir.path()).unwrap();
        assert_eq!((cfg.hidden_size, cfg.num_hidden_layers, cfg.vocab_size), (32, 4, 260));
        assert_eq!(cfg.ple_layers, [1]);
        let weights = crate::weights::Weights::open_dir(dir.path()).unwrap();
        crate::qwen4::config::validate_weights(&cfg, &weights).unwrap();
    }
}

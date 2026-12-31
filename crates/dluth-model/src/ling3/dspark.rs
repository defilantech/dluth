//! CPU reference implementation, config parser, and weight validator for the official
//! `Ling-3.3-flash-dspark` (`LingV3ForCausalLMDSparkMLA`) speculative drafter.
//!
//! Architecture (matches `inclusionAI/Ling-3.3-flash-dspark`):
//! - Projects concatenated residual-added target hidden states from `target_layer_ids` (`[55, 63, 71]`)
//!   through `dspark.target_proj` and `dspark.target_norm`, then injects compressed MLA KV vectors
//!   (`kv_a_proj_with_mqa` + `kv_a_layernorm` + RoPE) into a 3-layer sliding-window (`swa_window_size = 2048`)
//!   KV cache.
//! - Drafts `block_size = 5` tokens in parallel from `[last_token, mask_token_id, ...]` through 3
//!   bidirectional absorbed-MLA + head-wise sigmoid gate + 128-expert top-4 MoE layers, sharing the
//!   target model's token embeddings and `lm_head`.
//! - Refines base logits sequentially with a low-rank Vanilla Markov head (`markov_w2 @ markov_w1[prev]`)
//!   and predicts per-token acceptance confidence (`sigmoid(proj([h, markov_w1[prev]]) + bias)`).

use crate::error::ModelError;
use crate::ling3::config::Ling3Config;
use crate::weights::Weights;
use dluth_core::{bf16_to_f32, DType};
use dluth_kernels::ling3::{
    apply_rope_interleave_inplace, csa_mla_attention, moe_group_limited_topk, rms_norm, rope_cos_sin, swiglu_clamped,
};
use serde_json::Value;
use std::path::Path;

/// Validated configuration for `Ling-3.3-flash-dspark`.
#[derive(Clone, Debug, PartialEq)]
pub struct Ling3DsparkConfig {
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub num_attention_heads: usize,
    pub q_lora_rank: usize,
    pub kv_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub moe_intermediate_size: usize,
    pub moe_shared_expert_intermediate_size: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub target_layer_ids: Vec<usize>,
    pub block_size: usize,
    pub mask_token_id: u32,
    pub markov_rank: usize,
    pub swa_window_size: usize,
    pub confidence_head_with_markov: bool,
    pub confidence_head_pre_norm: bool,
}

impl Ling3DsparkConfig {
    pub fn qk_head_dim(&self) -> usize {
        self.qk_nope_head_dim + self.qk_rope_head_dim
    }

    pub fn kv_cache_dim(&self) -> usize {
        self.kv_lora_rank + self.qk_rope_head_dim
    }
}

fn req_usize(obj: &Value, key: &str) -> Result<usize, ModelError> {
    obj.get(key)
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| ModelError::Format(format!("dspark config missing integer field `{key}`")))
}

fn opt_usize(primary: &Value, fallback: &Value, key: &str) -> Result<usize, ModelError> {
    primary
        .get(key)
        .or_else(|| fallback.get(key))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .ok_or_else(|| ModelError::Format(format!("dspark config missing integer field `{key}`")))
}

fn opt_f32(primary: &Value, fallback: &Value, key: &str) -> Result<f32, ModelError> {
    primary
        .get(key)
        .or_else(|| fallback.get(key))
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .ok_or_else(|| ModelError::Format(format!("dspark config missing numeric field `{key}`")))
}

/// Parses a `Ling-3.3-flash-dspark` `config.json` from raw bytes and checks compatibility with `target`.
pub fn parse_dspark_config_bytes(bytes: &[u8], target: &Ling3Config) -> Result<Ling3DsparkConfig, ModelError> {
    let root: Value = serde_json::from_slice(bytes).map_err(|e| ModelError::Format(format!("dspark config: {e}")))?;
    let ds = root
        .get("dspark_config")
        .ok_or_else(|| ModelError::Format("dspark config missing `dspark_config` object".into()))?;
    let text = root.get("text_config").unwrap_or(&root);

    let archs = ds
        .get("architectures")
        .and_then(Value::as_array)
        .ok_or_else(|| ModelError::Format("dspark_config missing `architectures`".into()))?;
    if !archs.iter().any(|a| a.as_str() == Some("LingV3ForCausalLMDSparkMLA")) {
        return Err(ModelError::Format(format!("unsupported dspark architecture: {archs:?}")));
    }
    if ds.get("attention_type").and_then(Value::as_str) != Some("mla") {
        return Err(ModelError::Format("Ling-3.3 DSpark requires attention_type == \"mla\"".into()));
    }
    let markov_type = ds.get("markov_head_type").and_then(Value::as_str).unwrap_or("vanilla");
    if markov_type != "vanilla" {
        return Err(ModelError::Format(format!("unsupported dspark markov_head_type `{markov_type}`")));
    }
    if ds.get("quantization_config").is_some_and(|v| !v.is_null()) {
        return Err(ModelError::Format("quantized Ling-3.3 DSpark checkpoints are not supported".into()));
    }

    let target_layer_ids: Vec<usize> = ds
        .get("target_layer_ids")
        .and_then(Value::as_array)
        .ok_or_else(|| ModelError::Format("dspark_config missing `target_layer_ids`".into()))?
        .iter()
        .map(|v| {
            v.as_u64()
                .map(|x| x as usize)
                .ok_or_else(|| ModelError::Format("invalid integer in `target_layer_ids`".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    if target_layer_ids.is_empty() {
        return Err(ModelError::Format("dspark `target_layer_ids` must be non-empty".into()));
    }
    for &lid in &target_layer_ids {
        if lid >= target.num_hidden_layers {
            return Err(ModelError::Format(format!(
                "dspark target_layer_id {lid} >= target num_hidden_layers {}",
                target.num_hidden_layers
            )));
        }
    }

    let hidden_size = opt_usize(ds, text, "hidden_size")?;
    let vocab_size = opt_usize(ds, text, "vocab_size")?;
    if hidden_size != target.hidden_size || vocab_size != target.vocab_size {
        return Err(ModelError::Format(format!(
            "dspark (hidden={hidden_size}, vocab={vocab_size}) does not match target ({}, {})",
            target.hidden_size, target.vocab_size
        )));
    }

    let block_size = req_usize(ds, "block_size")?;
    let markov_rank = req_usize(ds, "markov_rank")?;
    let swa_window_size = req_usize(ds, "swa_window_size")?;
    let mask_token_id = req_usize(ds, "mask_token_id")? as u32;
    if block_size == 0 || markov_rank == 0 || swa_window_size == 0 {
        return Err(ModelError::Format("dspark block_size, markov_rank, and swa_window_size must be > 0".into()));
    }
    if (mask_token_id as usize) >= vocab_size {
        return Err(ModelError::Format(format!("dspark mask_token_id {mask_token_id} >= vocab_size {vocab_size}")));
    }

    let num_experts = req_usize(ds, "num_experts")?;
    let num_experts_per_tok = req_usize(ds, "num_experts_per_tok")?;
    let n_group = opt_usize(ds, text, "n_group")?;
    let topk_group = opt_usize(ds, text, "topk_group")?;
    if n_group == 0 || !num_experts.is_multiple_of(n_group) || topk_group == 0 || topk_group > n_group {
        return Err(ModelError::Format(format!(
            "invalid dspark MoE grouping: num_experts={num_experts}, n_group={n_group}, topk_group={topk_group}"
        )));
    }

    Ok(Ling3DsparkConfig {
        num_hidden_layers: req_usize(ds, "num_hidden_layers")?,
        hidden_size,
        vocab_size,
        num_attention_heads: opt_usize(ds, text, "num_attention_heads")?,
        q_lora_rank: opt_usize(ds, text, "q_lora_rank")?,
        kv_lora_rank: opt_usize(ds, text, "kv_lora_rank")?,
        qk_nope_head_dim: opt_usize(ds, text, "qk_nope_head_dim")?,
        qk_rope_head_dim: opt_usize(ds, text, "qk_rope_head_dim")?,
        v_head_dim: opt_usize(ds, text, "v_head_dim")?,
        num_experts,
        num_experts_per_tok,
        n_group,
        topk_group,
        routed_scaling_factor: opt_f32(ds, text, "routed_scaling_factor")?,
        moe_intermediate_size: opt_usize(ds, text, "moe_intermediate_size")?,
        moe_shared_expert_intermediate_size: opt_usize(ds, text, "moe_shared_expert_intermediate_size")?,
        rope_theta: opt_f32(ds, text, "rope_theta")?,
        rms_norm_eps: opt_f32(ds, text, "rms_norm_eps")?,
        target_layer_ids,
        block_size,
        mask_token_id,
        markov_rank,
        swa_window_size,
        confidence_head_with_markov: ds.get("confidence_head_with_markov").and_then(Value::as_bool).unwrap_or(true),
        confidence_head_pre_norm: ds.get("confidence_head_pre_norm").and_then(Value::as_bool).unwrap_or(true),
    })
}

/// Loads and validates `config.json` from a `Ling-3.3-flash-dspark` directory.
pub fn load_dspark_config(dir: &Path, target: &Ling3Config) -> Result<Ling3DsparkConfig, ModelError> {
    let bytes = std::fs::read(dir.join("config.json"))
        .map_err(|e| ModelError::Format(format!("read dspark config.json: {e}")))?;
    parse_dspark_config_bytes(&bytes, target)
}

fn check_tensor(w: &Weights, name: &str, expected_shape: &[usize], expected_dtype: DType) -> Result<(), ModelError> {
    let info = w.info(name)?;
    if info.dtype != expected_dtype {
        return Err(ModelError::Format(format!(
            "dspark tensor `{name}` dtype mismatch: expected {expected_dtype:?}, got {:?}",
            info.dtype
        )));
    }
    if info.shape != expected_shape {
        return Err(ModelError::Format(format!(
            "dspark tensor `{name}` shape mismatch: expected {expected_shape:?}, got {:?}",
            info.shape
        )));
    }
    Ok(())
}

/// Validates all required tensor names, dtypes, and shapes in a `Ling-3.3-flash-dspark` checkpoint.
pub fn validate_dspark_weights(cfg: &Ling3DsparkConfig, w: &Weights) -> Result<(), ModelError> {
    let h = cfg.hidden_size;
    let nh = cfg.num_attention_heads;
    let ql = cfg.q_lora_rank;
    let kvl = cfg.kv_lora_rank;
    let qkd = cfg.qk_head_dim();
    let nope = cfg.qk_nope_head_dim;
    let rope = cfg.qk_rope_head_dim;
    let vd = cfg.v_head_dim;
    let ei = cfg.moe_intermediate_size;
    let shi = cfg.moe_shared_expert_intermediate_size;
    let ne = cfg.num_experts;
    let v = cfg.vocab_size;
    let mr = cfg.markov_rank;

    check_tensor(w, "dspark.target_proj.weight", &[h, cfg.target_layer_ids.len() * h], DType::BF16)?;
    check_tensor(w, "dspark.target_norm.weight", &[h], DType::BF16)?;
    check_tensor(w, "dspark.final_layernorm.weight", &[h], DType::BF16)?;
    check_tensor(w, "dspark.markov_head.markov_w1.weight", &[v, mr], DType::BF16)?;
    check_tensor(w, "dspark.markov_head.markov_w2.weight", &[v, mr], DType::BF16)?;

    let conf_in = h + if cfg.confidence_head_with_markov { mr } else { 0 };
    check_tensor(w, "dspark.confidence_head.proj.weight", &[1, conf_in], DType::BF16)?;
    check_tensor(w, "dspark.confidence_head.proj.bias", &[1], DType::BF16)?;

    for l in 0..cfg.num_hidden_layers {
        let p = format!("dspark.layers.{l}");
        check_tensor(w, &format!("{p}.input_layernorm.weight"), &[h], DType::BF16)?;
        check_tensor(w, &format!("{p}.post_attention_layernorm.weight"), &[h], DType::BF16)?;

        let ap = format!("{p}.attention");
        check_tensor(w, &format!("{ap}.q_a_proj.weight"), &[ql, h], DType::BF16)?;
        check_tensor(w, &format!("{ap}.q_a_layernorm.weight"), &[ql], DType::BF16)?;
        check_tensor(w, &format!("{ap}.q_b_proj.weight"), &[nh * qkd, ql], DType::BF16)?;
        check_tensor(w, &format!("{ap}.kv_a_proj_with_mqa.weight"), &[kvl + rope, h], DType::BF16)?;
        check_tensor(w, &format!("{ap}.kv_a_layernorm.weight"), &[kvl], DType::BF16)?;
        check_tensor(w, &format!("{ap}.kv_b_proj.weight"), &[nh * (nope + vd), kvl], DType::BF16)?;
        check_tensor(w, &format!("{ap}.g_proj.weight"), &[nh, h], DType::BF16)?;
        check_tensor(w, &format!("{ap}.dense.weight"), &[h, nh * vd], DType::BF16)?;

        let mp = format!("{p}.mlp");
        check_tensor(w, &format!("{mp}.gate.weight"), &[ne, h], DType::BF16)?;
        check_tensor(w, &format!("{mp}.gate.expert_bias"), &[ne], DType::F32)?;
        check_tensor(w, &format!("{mp}.shared_experts.gate_proj.weight"), &[shi, h], DType::BF16)?;
        check_tensor(w, &format!("{mp}.shared_experts.up_proj.weight"), &[shi, h], DType::BF16)?;
        check_tensor(w, &format!("{mp}.shared_experts.down_proj.weight"), &[h, shi], DType::BF16)?;
        for e in 0..ne {
            let ep = format!("{mp}.experts.{e}");
            check_tensor(w, &format!("{ep}.gate_proj.weight"), &[ei, h], DType::BF16)?;
            check_tensor(w, &format!("{ep}.up_proj.weight"), &[ei, h], DType::BF16)?;
            check_tensor(w, &format!("{ep}.down_proj.weight"), &[h, ei], DType::BF16)?;
        }
    }
    Ok(())
}

fn load_bf16_f32(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let raw = w.bytes(name)?;
    Ok(raw.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect())
}

fn load_f32_vec(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let raw = w.bytes(name)?;
    Ok(raw.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect())
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for (r, out_r) in out.iter_mut().enumerate().take(rows) {
        let row = &w[r * cols..(r + 1) * cols];
        let mut s = 0.0f32;
        for (&wv, &xv) in row.iter().zip(x.iter()) {
            s += wv * xv;
        }
        *out_r = s;
    }
}

fn matvec_bf16(w_bytes: &[u8], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for (r, out_r) in out.iter_mut().enumerate().take(rows) {
        let row = &w_bytes[r * cols * 2..(r + 1) * cols * 2];
        let mut s = 0.0f32;
        for (&chunk, &xv) in row.as_chunks::<2>().0.iter().zip(x.iter()) {
            s += bf16_to_f32(u16::from_le_bytes(chunk)) * xv;
        }
        *out_r = s;
    }
}

fn apply_rope_interleave_pos(x: &mut [f32], pos: usize, theta: f32) {
    let (cos, sin) = rope_cos_sin(pos, x.len(), theta);
    apply_rope_interleave_inplace(x, &cos, &sin);
}

struct DsparkExpert {
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
}

struct DsparkLayer {
    input_norm: Vec<f32>,
    post_attn_norm: Vec<f32>,
    q_a_proj: Vec<f32>,
    q_a_norm: Vec<f32>,
    q_b_proj: Vec<f32>,
    kv_a_proj: Vec<f32>,
    kv_a_norm: Vec<f32>,
    /// Absorbed `W_KC[head, nope, kv_lora]` extracted from `kv_b_proj`.
    w_kc: Vec<f32>,
    /// Absorbed `W_VC[head, kv_lora, v_dim]` extracted from `kv_b_proj`.
    w_vc: Vec<f32>,
    g_proj: Vec<f32>,
    dense: Vec<f32>,
    router_w: Vec<f32>,
    router_bias: Vec<f32>,
    shared: DsparkExpert,
    experts: Vec<DsparkExpert>,
}

/// Snapshot of DSpark's SWA-2048 MLA KV ring buffers for exact prefix cache restore / rollback.
#[derive(Clone, Debug)]
pub struct Ling3DsparkSnapshot {
    pub pos: usize,
    pub kv_caches: Vec<Vec<f32>>,
}

/// Pure-Rust CPU reference implementation of `Ling-3.3-flash-dspark`.
pub struct Ling3DsparkCpu {
    cfg: Ling3DsparkConfig,
    target_proj: Vec<f32>,
    target_norm: Vec<f32>,
    final_norm: Vec<f32>,
    markov_w1: Vec<u8>,
    markov_w2: Vec<u8>,
    confidence_proj: Vec<f32>,
    confidence_bias: f32,
    layers: Vec<DsparkLayer>,
    /// Per-layer ring buffer of size `[swa_window_size, kv_lora_rank + qk_rope_head_dim]`.
    kv_caches: Vec<Vec<f32>>,
    pos: usize,
}

impl Ling3DsparkCpu {
    /// Loads and validates a `Ling-3.3-flash-dspark` checkpoint from `dir`.
    pub fn load(dir: &Path, target_cfg: &Ling3Config) -> Result<Self, ModelError> {
        let cfg = load_dspark_config(dir, target_cfg)?;
        let w = Weights::open_dir(dir)?;
        validate_dspark_weights(&cfg, &w)?;

        let nh = cfg.num_attention_heads;
        let kvl = cfg.kv_lora_rank;
        let nope = cfg.qk_nope_head_dim;
        let vd = cfg.v_head_dim;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let p = format!("dspark.layers.{l}");
            let ap = format!("{p}.attention");
            let mp = format!("{p}.mlp");

            let kv_b = load_bf16_f32(&w, &format!("{ap}.kv_b_proj.weight"))?;
            let mut w_kc = vec![0.0f32; nh * nope * kvl];
            let mut w_vc = vec![0.0f32; nh * kvl * vd];
            for hi in 0..nh {
                let row_base = hi * (nope + vd);
                for n in 0..nope {
                    let src = &kv_b[(row_base + n) * kvl..(row_base + n + 1) * kvl];
                    w_kc[(hi * nope + n) * kvl..(hi * nope + n + 1) * kvl].copy_from_slice(src);
                }
                for v in 0..vd {
                    let src = &kv_b[(row_base + nope + v) * kvl..(row_base + nope + v + 1) * kvl];
                    for (c, &val) in src.iter().enumerate() {
                        w_vc[(hi * kvl + c) * vd + v] = val;
                    }
                }
            }

            let mut experts = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                let ep = format!("{mp}.experts.{e}");
                experts.push(DsparkExpert {
                    gate: load_bf16_f32(&w, &format!("{ep}.gate_proj.weight"))?,
                    up: load_bf16_f32(&w, &format!("{ep}.up_proj.weight"))?,
                    down: load_bf16_f32(&w, &format!("{ep}.down_proj.weight"))?,
                });
            }

            layers.push(DsparkLayer {
                input_norm: load_bf16_f32(&w, &format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: load_bf16_f32(&w, &format!("{p}.post_attention_layernorm.weight"))?,
                q_a_proj: load_bf16_f32(&w, &format!("{ap}.q_a_proj.weight"))?,
                q_a_norm: load_bf16_f32(&w, &format!("{ap}.q_a_layernorm.weight"))?,
                q_b_proj: load_bf16_f32(&w, &format!("{ap}.q_b_proj.weight"))?,
                kv_a_proj: load_bf16_f32(&w, &format!("{ap}.kv_a_proj_with_mqa.weight"))?,
                kv_a_norm: load_bf16_f32(&w, &format!("{ap}.kv_a_layernorm.weight"))?,
                w_kc,
                w_vc,
                g_proj: load_bf16_f32(&w, &format!("{ap}.g_proj.weight"))?,
                dense: load_bf16_f32(&w, &format!("{ap}.dense.weight"))?,
                router_w: load_bf16_f32(&w, &format!("{mp}.gate.weight"))?,
                router_bias: load_f32_vec(&w, &format!("{mp}.gate.expert_bias"))?,
                shared: DsparkExpert {
                    gate: load_bf16_f32(&w, &format!("{mp}.shared_experts.gate_proj.weight"))?,
                    up: load_bf16_f32(&w, &format!("{mp}.shared_experts.up_proj.weight"))?,
                    down: load_bf16_f32(&w, &format!("{mp}.shared_experts.down_proj.weight"))?,
                },
                experts,
            });
        }

        let kv_dim = cfg.kv_cache_dim();
        let kv_caches = vec![vec![0.0f32; cfg.swa_window_size * kv_dim]; cfg.num_hidden_layers];
        let conf_bias_v = load_bf16_f32(&w, "dspark.confidence_head.proj.bias")?;

        Ok(Self {
            target_proj: load_bf16_f32(&w, "dspark.target_proj.weight")?,
            target_norm: load_bf16_f32(&w, "dspark.target_norm.weight")?,
            final_norm: load_bf16_f32(&w, "dspark.final_layernorm.weight")?,
            markov_w1: w.bytes("dspark.markov_head.markov_w1.weight")?.to_vec(),
            markov_w2: w.bytes("dspark.markov_head.markov_w2.weight")?.to_vec(),
            confidence_proj: load_bf16_f32(&w, "dspark.confidence_head.proj.weight")?,
            confidence_bias: conf_bias_v[0],
            cfg,
            layers,
            kv_caches,
            pos: 0,
        })
    }

    pub fn config(&self) -> &Ling3DsparkConfig {
        &self.cfg
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        for c in &mut self.kv_caches {
            c.fill(0.0);
        }
    }

    pub fn snapshot(&self) -> Ling3DsparkSnapshot {
        Ling3DsparkSnapshot { pos: self.pos, kv_caches: self.kv_caches.clone() }
    }

    pub fn restore(&mut self, snap: &Ling3DsparkSnapshot) {
        self.pos = snap.pos;
        for (dst, src) in self.kv_caches.iter_mut().zip(snap.kv_caches.iter()) {
            dst.copy_from_slice(src);
        }
    }

    /// Injects `target_hiddens` (one concatenated `[target_layer_ids.len() * hidden_size]` slice
    /// per committed token starting at `start_pos`) into all draft layers' SWA MLA KV ring buffers.
    pub fn inject_target_kv(&mut self, target_hiddens: &[Vec<f32>], start_pos: usize) -> Result<(), ModelError> {
        let h = self.cfg.hidden_size;
        let in_dim = self.cfg.target_layer_ids.len() * h;
        let kvl = self.cfg.kv_lora_rank;
        let rope = self.cfg.qk_rope_head_dim;
        let kv_dim = kvl + rope;
        let win = self.cfg.swa_window_size;

        let mut proj = vec![0.0f32; h];
        let mut ctx = vec![0.0f32; h];
        let mut kva = vec![0.0f32; kv_dim];
        let mut k_nope = vec![0.0f32; kvl];

        for (i, th) in target_hiddens.iter().enumerate() {
            if th.len() != in_dim {
                return Err(ModelError::Format(format!(
                    "dspark inject_target_kv expected {in_dim} floats, got {}",
                    th.len()
                )));
            }
            let p = start_pos + i;
            let slot = p % win;
            matvec(&self.target_proj, th, h, in_dim, &mut proj);
            rms_norm(&proj, &self.target_norm, self.cfg.rms_norm_eps, &mut ctx);

            for (l, layer) in self.layers.iter().enumerate() {
                matvec(&layer.kv_a_proj, &ctx, kv_dim, h, &mut kva);
                rms_norm(&kva[..kvl], &layer.kv_a_norm, self.cfg.rms_norm_eps, &mut k_nope);
                let mut k_rope = kva[kvl..kv_dim].to_vec();
                apply_rope_interleave_pos(&mut k_rope, p, self.cfg.rope_theta);

                let dst = &mut self.kv_caches[l][slot * kv_dim..(slot + 1) * kv_dim];
                dst[..kvl].copy_from_slice(&k_nope);
                dst[kvl..kv_dim].copy_from_slice(&k_rope);
            }
            self.pos = p + 1;
        }
        Ok(())
    }

    /// Runs one parallel DSpark draft round of `block_size` tokens starting from `last_token` at `start_pos`.
    /// Returns `(draft_tokens, acceptance_confidences)` (length `min(max_drafts, block_size)`).
    pub fn draft_block(
        &self,
        last_token: u32,
        start_pos: usize,
        embed_bf16: &[u8],
        lm_head_bf16: &[u8],
        max_drafts: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        let block = self.cfg.block_size;
        let keep = max_drafts.min(block);
        if keep == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_attention_heads;
        let ql = self.cfg.q_lora_rank;
        let kvl = self.cfg.kv_lora_rank;
        let nope = self.cfg.qk_nope_head_dim;
        let rope = self.cfg.qk_rope_head_dim;
        let qkd = nope + rope;
        let vd = self.cfg.v_head_dim;
        let kv_dim = kvl + rope;
        let win = self.cfg.swa_window_size;

        let mut hidden = vec![vec![0.0f32; h]; block];
        for (b, row) in hidden.iter_mut().enumerate() {
            let tok = if b == 0 { last_token } else { self.cfg.mask_token_id } as usize;
            let bytes = &embed_bf16[tok * h * 2..(tok + 1) * h * 2];
            for (dst, &c) in row.iter_mut().zip(bytes.as_chunks::<2>().0.iter()) {
                *dst = bf16_to_f32(u16::from_le_bytes(c));
            }
        }

        // Committed SWA window positions `[win_start..self.pos)` + bidirectional draft block `[0..block)`.
        let win_start = self.pos.saturating_sub(win);
        let n_ctx = self.pos - win_start;
        let total_kv = n_ctx + block;
        let all_idxs: Vec<usize> = (0..total_kv).collect();

        let mut normed = vec![vec![0.0f32; h]; block];
        let mut qa = vec![0.0f32; ql];
        let mut qlora = vec![0.0f32; ql];
        let mut qb = vec![0.0f32; nh * qkd];
        let mut kva = vec![0.0f32; kv_dim];
        let mut k_nope = vec![0.0f32; kvl];
        let mut g_head = vec![0.0f32; nh];
        let mut q_pass_blk = vec![vec![0.0f32; nh * nope]; block];
        let mut q_rot_blk = vec![vec![0.0f32; nh * rope]; block];
        let mut attn_y = vec![0.0f32; nh * vd];
        let mut attn_out = vec![0.0f32; h];
        let mut router_logits = vec![0.0f32; self.cfg.num_experts];
        let mut sh_g = vec![0.0f32; self.cfg.moe_shared_expert_intermediate_size];
        let mut sh_u = vec![0.0f32; self.cfg.moe_shared_expert_intermediate_size];
        let mut sh_act = vec![0.0f32; self.cfg.moe_shared_expert_intermediate_size];
        let mut exp_g = vec![0.0f32; self.cfg.moe_intermediate_size];
        let mut exp_u = vec![0.0f32; self.cfg.moe_intermediate_size];
        let mut exp_act = vec![0.0f32; self.cfg.moe_intermediate_size];
        let mut exp_out = vec![0.0f32; h];
        let mut mlp_out = vec![0.0f32; h];

        for (l, layer) in self.layers.iter().enumerate() {
            // Build contiguous `[n_ctx + block, kv_dim]` KV view for bidirectional draft attention.
            let mut kv_view = vec![0.0f32; total_kv * kv_dim];
            for i in 0..n_ctx {
                let slot = (win_start + i) % win;
                kv_view[i * kv_dim..(i + 1) * kv_dim]
                    .copy_from_slice(&self.kv_caches[l][slot * kv_dim..(slot + 1) * kv_dim]);
            }

            for b in 0..block {
                let p = start_pos + b;
                rms_norm(&hidden[b], &layer.input_norm, self.cfg.rms_norm_eps, &mut normed[b]);

                matvec(&layer.kv_a_proj, &normed[b], kv_dim, h, &mut kva);
                rms_norm(&kva[..kvl], &layer.kv_a_norm, self.cfg.rms_norm_eps, &mut k_nope);
                let mut k_rope = kva[kvl..kv_dim].to_vec();
                apply_rope_interleave_pos(&mut k_rope, p, self.cfg.rope_theta);
                let dst = &mut kv_view[(n_ctx + b) * kv_dim..(n_ctx + b + 1) * kv_dim];
                dst[..kvl].copy_from_slice(&k_nope);
                dst[kvl..kv_dim].copy_from_slice(&k_rope);

                matvec(&layer.q_a_proj, &normed[b], ql, h, &mut qa);
                rms_norm(&qa, &layer.q_a_norm, self.cfg.rms_norm_eps, &mut qlora);
                matvec(&layer.q_b_proj, &qlora, nh * qkd, ql, &mut qb);

                for hi in 0..nh {
                    q_pass_blk[b][hi * nope..(hi + 1) * nope].copy_from_slice(&qb[hi * qkd..hi * qkd + nope]);
                    let qr = &mut q_rot_blk[b][hi * rope..(hi + 1) * rope];
                    qr.copy_from_slice(&qb[hi * qkd + nope..(hi + 1) * qkd]);
                    apply_rope_interleave_pos(qr, p, self.cfg.rope_theta);
                }
            }

            for b in 0..block {
                matvec(&layer.g_proj, &normed[b], nh, h, &mut g_head);
                csa_mla_attention(
                    &q_pass_blk[b],
                    &q_rot_blk[b],
                    &layer.w_kc,
                    &layer.w_vc,
                    &kv_view,
                    &g_head,
                    &all_idxs,
                    nh,
                    nope,
                    rope,
                    kvl,
                    vd,
                    &mut attn_y,
                );
                matvec(&layer.dense, &attn_y, h, nh * vd, &mut attn_out);
                for (dst, &v) in hidden[b].iter_mut().zip(attn_out.iter()) {
                    *dst += v;
                }

                // Post-attention RMSNorm + Shared + Routed MoE MLP.
                rms_norm(&hidden[b], &layer.post_attn_norm, self.cfg.rms_norm_eps, &mut normed[b]);
                matvec(&layer.shared.gate, &normed[b], self.cfg.moe_shared_expert_intermediate_size, h, &mut sh_g);
                matvec(&layer.shared.up, &normed[b], self.cfg.moe_shared_expert_intermediate_size, h, &mut sh_u);
                swiglu_clamped(&sh_g, &sh_u, 0.0, &mut sh_act);
                matvec(&layer.shared.down, &sh_act, h, self.cfg.moe_shared_expert_intermediate_size, &mut mlp_out);

                matvec(&layer.router_w, &normed[b], self.cfg.num_experts, h, &mut router_logits);
                let chosen = moe_group_limited_topk(
                    &router_logits,
                    &layer.router_bias,
                    self.cfg.n_group,
                    self.cfg.topk_group,
                    self.cfg.num_experts_per_tok,
                    self.cfg.routed_scaling_factor,
                );
                for (eid, wt) in chosen {
                    let exp = &layer.experts[eid];
                    matvec(&exp.gate, &normed[b], self.cfg.moe_intermediate_size, h, &mut exp_g);
                    matvec(&exp.up, &normed[b], self.cfg.moe_intermediate_size, h, &mut exp_u);
                    swiglu_clamped(&exp_g, &exp_u, 0.0, &mut exp_act);
                    matvec(&exp.down, &exp_act, h, self.cfg.moe_intermediate_size, &mut exp_out);
                    for (dst, &v) in mlp_out.iter_mut().zip(exp_out.iter()) {
                        *dst += wt * v;
                    }
                }
                for (dst, &v) in hidden[b].iter_mut().zip(mlp_out.iter()) {
                    *dst += v;
                }
            }
        }

        // Final norm -> shared target lm_head + sequential Vanilla Markov head + confidence head.
        let v = self.cfg.vocab_size;
        let mr = self.cfg.markov_rank;
        let mut base_logits = vec![0.0f32; v];
        let mut markov_bias = vec![0.0f32; v];
        let mut me = vec![0.0f32; mr];
        let mut final_h = vec![0.0f32; h];
        let mut drafts = Vec::with_capacity(keep);
        let mut confs = Vec::with_capacity(keep);
        let mut prev_tok = last_token as usize;

        for row_h in hidden.iter().take(keep) {
            rms_norm(row_h, &self.final_norm, self.cfg.rms_norm_eps, &mut final_h);
            matvec_bf16(lm_head_bf16, &final_h, v, h, &mut base_logits);

            let me_raw = &self.markov_w1[prev_tok * mr * 2..(prev_tok + 1) * mr * 2];
            for (dst, &c) in me.iter_mut().zip(me_raw.as_chunks::<2>().0.iter()) {
                *dst = bf16_to_f32(u16::from_le_bytes(c));
            }
            matvec_bf16(&self.markov_w2, &me, v, mr, &mut markov_bias);

            let mut best_i = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (i, (&bl, &mb)) in base_logits.iter().zip(markov_bias.iter()).enumerate() {
                let s = bl + mb;
                if s > best_v {
                    best_v = s;
                    best_i = i as u32;
                }
            }

            let feat_h: &[f32] = if self.cfg.confidence_head_pre_norm { &final_h } else { row_h };
            let mut conf_raw = self.confidence_bias;
            for (&a, &w) in feat_h.iter().zip(self.confidence_proj.iter()) {
                conf_raw += a * w;
            }
            if self.cfg.confidence_head_with_markov {
                for (&a, &w) in me.iter().zip(self.confidence_proj[h..].iter()) {
                    conf_raw += a * w;
                }
            }
            let conf = 1.0f32 / (1.0f32 + (-conf_raw).exp());
            drafts.push(best_i);
            confs.push(conf);
            prev_tok = best_i as usize;
        }

        Ok((drafts, confs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ling3::config::load_config;
    use dluth_core::f32_to_bf16;
    use std::path::PathBuf;

    fn write_tiny_dspark_fixture(dir: &Path, target: &Ling3Config) {
        std::fs::create_dir_all(dir).unwrap();
        let h = target.hidden_size;
        let v = target.vocab_size;
        let nh = target.num_attention_heads;
        let ql = target.q_lora_rank;
        let kvl = target.kv_lora_rank;
        let nope = target.qk_nope_head_dim;
        let rope = target.qk_rope_head_dim;
        let vd = target.v_head_dim;
        let qkd = nope + rope;
        let ei = target.moe_intermediate_size;
        let shi = target.moe_shared_expert_intermediate_size;
        let ne = 4usize;
        let mr = 8usize;

        let cfg_json = serde_json::json!({
            "model_type": "bailing_moe_v3_vl",
            "dspark_bundle_format": "namespaced_safetensors",
            "dspark_bundle_version": 1,
            "text_config": {
                "hidden_size": h,
                "vocab_size": v,
                "num_attention_heads": nh,
                "q_lora_rank": ql,
                "kv_lora_rank": kvl,
                "qk_nope_head_dim": nope,
                "qk_rope_head_dim": rope,
                "v_head_dim": vd,
                "moe_intermediate_size": ei,
                "moe_shared_expert_intermediate_size": shi,
                "n_group": 2,
                "topk_group": 1,
                "routed_scaling_factor": 2.5,
                "rope_theta": target.rope_theta,
                "rms_norm_eps": target.rms_norm_eps,
            },
            "dspark_config": {
                "architectures": ["LingV3ForCausalLMDSparkMLA"],
                "attention_type": "mla",
                "num_hidden_layers": 2,
                "num_attention_heads": nh,
                "num_target_layers": target.num_hidden_layers,
                "target_layer_ids": [0, target.num_hidden_layers - 1],
                "first_k_dense_replace": 0,
                "block_size": 3,
                "mask_token_id": 1,
                "markov_rank": mr,
                "markov_head_type": "vanilla",
                "confidence_head_with_markov": true,
                "confidence_head_pre_norm": true,
                "quantization_config": null,
                "swa_window_size": 8,
                "num_experts": ne,
                "num_experts_per_tok": 2,
            }
        });
        std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&cfg_json).unwrap()).unwrap();

        struct Builder {
            rng: u64,
            tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)>,
        }
        impl Builder {
            fn next_f(&mut self, scale: f32) -> f32 {
                self.rng = self.rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((((self.rng >> 40) as f32) / ((1u64 << 24) as f32)) - 0.5) * 2.0 * scale
            }
            fn push_bf16(&mut self, name: String, shape: Vec<usize>, scale: f32, bias: f32) {
                let n: usize = shape.iter().product();
                let mut bytes = Vec::with_capacity(n * 2);
                for _ in 0..n {
                    bytes.extend_from_slice(&f32_to_bf16(self.next_f(scale) + bias).to_le_bytes());
                }
                self.tensors.push((name, "BF16", shape, bytes));
            }
            fn push_f32(&mut self, name: String, shape: Vec<usize>, scale: f32) {
                let n: usize = shape.iter().product();
                let mut bytes = Vec::with_capacity(n * 4);
                for _ in 0..n {
                    bytes.extend_from_slice(&self.next_f(scale).to_le_bytes());
                }
                self.tensors.push((name, "F32", shape, bytes));
            }
        }
        let mut b = Builder { rng: 0xD59A_1234_u64, tensors: Vec::new() };

        b.push_bf16("dspark.target_proj.weight".into(), vec![h, 2 * h], 0.05, 0.0);
        b.push_bf16("dspark.target_norm.weight".into(), vec![h], 0.05, 1.0);
        b.push_bf16("dspark.final_layernorm.weight".into(), vec![h], 0.05, 1.0);
        b.push_bf16("dspark.markov_head.markov_w1.weight".into(), vec![v, mr], 0.1, 0.0);
        b.push_bf16("dspark.markov_head.markov_w2.weight".into(), vec![v, mr], 0.1, 0.0);
        b.push_bf16("dspark.confidence_head.proj.weight".into(), vec![1, h + mr], 0.05, 0.0);
        b.push_bf16("dspark.confidence_head.proj.bias".into(), vec![1], 0.05, 0.0);

        for l in 0..2 {
            let p = format!("dspark.layers.{l}");
            b.push_bf16(format!("{p}.input_layernorm.weight"), vec![h], 0.05, 1.0);
            b.push_bf16(format!("{p}.post_attention_layernorm.weight"), vec![h], 0.05, 1.0);
            let ap = format!("{p}.attention");
            b.push_bf16(format!("{ap}.q_a_proj.weight"), vec![ql, h], 0.05, 0.0);
            b.push_bf16(format!("{ap}.q_a_layernorm.weight"), vec![ql], 0.05, 1.0);
            b.push_bf16(format!("{ap}.q_b_proj.weight"), vec![nh * qkd, ql], 0.05, 0.0);
            b.push_bf16(format!("{ap}.kv_a_proj_with_mqa.weight"), vec![kvl + rope, h], 0.05, 0.0);
            b.push_bf16(format!("{ap}.kv_a_layernorm.weight"), vec![kvl], 0.05, 1.0);
            b.push_bf16(format!("{ap}.kv_b_proj.weight"), vec![nh * (nope + vd), kvl], 0.05, 0.0);
            b.push_bf16(format!("{ap}.g_proj.weight"), vec![nh, h], 0.05, 0.0);
            b.push_bf16(format!("{ap}.dense.weight"), vec![h, nh * vd], 0.05, 0.0);
            let mp = format!("{p}.mlp");
            b.push_bf16(format!("{mp}.gate.weight"), vec![ne, h], 0.05, 0.0);
            b.push_f32(format!("{mp}.gate.expert_bias"), vec![ne], 0.05);
            b.push_bf16(format!("{mp}.shared_experts.gate_proj.weight"), vec![shi, h], 0.05, 0.0);
            b.push_bf16(format!("{mp}.shared_experts.up_proj.weight"), vec![shi, h], 0.05, 0.0);
            b.push_bf16(format!("{mp}.shared_experts.down_proj.weight"), vec![h, shi], 0.05, 0.0);
            for e in 0..ne {
                let ep = format!("{mp}.experts.{e}");
                b.push_bf16(format!("{ep}.gate_proj.weight"), vec![ei, h], 0.05, 0.0);
                b.push_bf16(format!("{ep}.up_proj.weight"), vec![ei, h], 0.05, 0.0);
                b.push_bf16(format!("{ep}.down_proj.weight"), vec![h, ei], 0.05, 0.0);
            }
        }
        let tensors = b.tensors;

        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, bytes) in tensors {
            let start = data.len();
            data.extend_from_slice(&bytes);
            let end = data.len();
            header.insert(name, serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }));
        }
        let header_bytes = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + data.len());
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.extend_from_slice(&data);
        std::fs::write(dir.join("draft_model.safetensors"), out).unwrap();
    }

    #[test]
    fn ling3_dspark_cpu_validates_injects_drafts_and_restores_snapshots() {
        let target_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-ling3");
        let target_cfg = load_config(&target_dir).unwrap();
        let target_w = Weights::open_dir(&target_dir).unwrap();
        let embed = target_w.bytes("model.word_embeddings.weight").unwrap();
        let lm_head = target_w.bytes("lm_head.weight").unwrap();

        let tmp = std::env::temp_dir().join(format!("dluth-ling3-dspark-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        write_tiny_dspark_fixture(&tmp, &target_cfg);

        let mut ds = Ling3DsparkCpu::load(&tmp, &target_cfg).unwrap();
        let h = target_cfg.hidden_size;
        let ctx_batch: Vec<Vec<f32>> =
            (0..10).map(|t| (0..2 * h).map(|i| (((t * 17 + i) % 19) as f32 - 9.0) * 0.05).collect()).collect();
        // Inject 10 positions (> swa_window_size = 8) to exercise ring wraparound.
        ds.inject_target_kv(&ctx_batch[..6], 0).unwrap();
        let snap = ds.snapshot();
        ds.inject_target_kv(&ctx_batch[6..], 6).unwrap();
        let (drafts_a, confs_a) = ds.draft_block(2, 10, embed, lm_head, 3).unwrap();
        assert_eq!(drafts_a.len(), 3);
        assert_eq!(confs_a.len(), 3);
        for &c in &confs_a {
            assert!((0.0..=1.0).contains(&c), "confidence out of [0,1]: {c}");
        }

        // Snapshot restore + replay must reproduce bit-exact drafts and confidences.
        ds.restore(&snap);
        assert_eq!(ds.pos(), 6);
        ds.inject_target_kv(&ctx_batch[6..], 6).unwrap();
        let (drafts_b, confs_b) = ds.draft_block(2, 10, embed, lm_head, 3).unwrap();
        assert_eq!(drafts_a, drafts_b);
        assert_eq!(confs_a, confs_b);

        let _ = std::fs::remove_dir_all(&tmp);
    }
}

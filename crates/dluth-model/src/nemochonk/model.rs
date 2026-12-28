//! Mistral 5 Nano / NemoChonk CPU reference forward pass, structured around `NemoChonkOps`.
//!
//! `CpuNemoChonkOps` is the plain `f32` CPU oracle that future GPU (`dluth-hip`) kernels are
//! verified against. Supports both unquantized `Bf16` checkpoints (e.g. tiny fixtures) and
//! released `Fp8Mxfp4` checkpoints (BF16 dense/attention/GDP/shared weights + packed `1x32`
//! UE8M0 MXFP4 routed experts).

use crate::error::ModelError;
use crate::nemochonk::config::{validate_weights, NemoChonkBlockKind, NemoChonkConfig, NemoChonkWeightFormat};
use crate::weights::Weights;
use dluth_core::{bf16_to_f32, DType};
use dluth_kernels::{
    blockfloat, cpu,
    nemochonk::{
        clamped_relu2_inplace, dsa_indexer_select, gdp_step, layernorm, quantize_dequant_fp8_ue8m0,
        rmsnorm_gated_after, sigmoid_score_bias_route, sparse_mqa_step, wide_residual_read, wide_residual_write,
        GdpDims, GdpState,
    },
};

const INDEXER_AMAX_FLOOR: f32 = 1e-10;
const FP8_CACHE_GROUP: usize = 128;

fn load_f32_vec(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let info = w.info(name)?;
    let bytes = w.bytes(name)?;
    Ok(match info.dtype {
        DType::F32 => bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        DType::BF16 => bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect(),
        other => return Err(ModelError::Format(format!("{name}: unexpected dtype {other:?}"))),
    })
}

struct WideConnWeights {
    read_logit: Vec<f32>,
    write_logit: Vec<f32>,
    retention_logit: Vec<f32>,
}

impl WideConnWeights {
    fn load(w: &Weights, prefix: &str) -> Result<Self, ModelError> {
        Ok(Self {
            read_logit: load_f32_vec(w, &format!("{prefix}.reader.read_logit"))?,
            write_logit: load_f32_vec(w, &format!("{prefix}.writer.write_logit"))?,
            retention_logit: load_f32_vec(w, &format!("{prefix}.writer.discount.retention_logit"))?,
        })
    }
}

struct GdpWeights<'a> {
    norm: Vec<f32>,
    conn: WideConnWeights,
    wq: &'a [u8],
    wk: &'a [u8],
    wv: &'a [u8],
    wo: &'a [u8],
    wo_gate: &'a [u8],
    o_norm: Vec<f32>,
    q_conv: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    w_beta: &'a [u8],
    w_decay: &'a [u8],
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
}

impl<'a> GdpWeights<'a> {
    fn load(w: &'a Weights, p: &str) -> Result<Self, ModelError> {
        Ok(Self {
            norm: load_f32_vec(w, &format!("{p}.attention_norm.weight"))?,
            conn: WideConnWeights::load(w, &format!("{p}.attention_connection"))?,
            wq: w.bytes(&format!("{p}.attention.wq.weight"))?,
            wk: w.bytes(&format!("{p}.attention.wk.weight"))?,
            wv: w.bytes(&format!("{p}.attention.wv.weight"))?,
            wo: w.bytes(&format!("{p}.attention.wo.weight"))?,
            wo_gate: w.bytes(&format!("{p}.attention.wo_gate.weight"))?,
            o_norm: load_f32_vec(w, &format!("{p}.attention.o_norm.weight"))?,
            q_conv: load_f32_vec(w, &format!("{p}.attention.q_conv1d.weight"))?,
            k_conv: load_f32_vec(w, &format!("{p}.attention.k_conv1d.weight"))?,
            v_conv: load_f32_vec(w, &format!("{p}.attention.v_conv1d.weight"))?,
            w_beta: w.bytes(&format!("{p}.attention.w_beta.weight"))?,
            w_decay: w.bytes(&format!("{p}.attention.w_decay.weight"))?,
            a_log: load_f32_vec(w, &format!("{p}.attention.decay.A_log"))?,
            dt_bias: load_f32_vec(w, &format!("{p}.attention.decay.dt_bias"))?,
        })
    }
}

struct DsaWeights<'a> {
    norm: Vec<f32>,
    conn: WideConnWeights,
    wq: &'a [u8],
    wk: &'a [u8],
    wv: &'a [u8],
    wo: &'a [u8],
    q_input_norm_w: Vec<f32>,
    q_input_norm_b: Vec<f32>,
    k_norm_w: Vec<f32>,
    k_norm_b: Vec<f32>,
    idx_wq_b: &'a [u8],
    idx_wk: &'a [u8],
    idx_weights_proj: &'a [u8],
}

impl<'a> DsaWeights<'a> {
    fn load(w: &'a Weights, p: &str) -> Result<Self, ModelError> {
        Ok(Self {
            norm: load_f32_vec(w, &format!("{p}.attention_norm.weight"))?,
            conn: WideConnWeights::load(w, &format!("{p}.attention_connection"))?,
            wq: w.bytes(&format!("{p}.attention.wq.weight"))?,
            wk: w.bytes(&format!("{p}.attention.wk.weight"))?,
            wv: w.bytes(&format!("{p}.attention.wv.weight"))?,
            wo: w.bytes(&format!("{p}.attention.wo.weight"))?,
            q_input_norm_w: load_f32_vec(w, &format!("{p}.attention.indexer.q_input_norm.weight"))?,
            q_input_norm_b: load_f32_vec(w, &format!("{p}.attention.indexer.q_input_norm.bias"))?,
            k_norm_w: load_f32_vec(w, &format!("{p}.attention.indexer.k_norm.weight"))?,
            k_norm_b: load_f32_vec(w, &format!("{p}.attention.indexer.k_norm.bias"))?,
            idx_wq_b: w.bytes(&format!("{p}.attention.indexer.wq_b.weight"))?,
            idx_wk: w.bytes(&format!("{p}.attention.indexer.wk.weight"))?,
            idx_weights_proj: w.bytes(&format!("{p}.attention.indexer.weights_proj.weight"))?,
        })
    }
}

struct DenseFfnWeights<'a> {
    norm: Vec<f32>,
    conn: WideConnWeights,
    w1: &'a [u8],
    w2: &'a [u8],
}

impl<'a> DenseFfnWeights<'a> {
    fn load(w: &'a Weights, p: &str) -> Result<Self, ModelError> {
        Ok(Self {
            norm: load_f32_vec(w, &format!("{p}.ffn_norm.weight"))?,
            conn: WideConnWeights::load(w, &format!("{p}.ffn_connection"))?,
            w1: w.bytes(&format!("{p}.ffn.ffn.w1.weight"))?,
            w2: w.bytes(&format!("{p}.ffn.ffn.w2.weight"))?,
        })
    }
}

enum ExpertWeights<'a> {
    Bf16 { w1: &'a [u8], w2: &'a [u8] },
    Mxfp4 { w1_codes: &'a [u8], w1_scales: &'a [u8], w2_codes: &'a [u8], w2_scales: &'a [u8] },
}

struct MoeWeights<'a> {
    ffn_norm: Vec<f32>,
    ffn_conn: WideConnWeights,
    shortcut_norm: Vec<f32>,
    shortcut_read_logit: Vec<f32>,
    gate: &'a [u8],
    router_biases: Vec<f32>,
    down_proj: &'a [u8],
    latent_norm: Vec<f32>,
    up_proj: &'a [u8],
    shared_w1: &'a [u8],
    shared_w2: &'a [u8],
    experts: Vec<ExpertWeights<'a>>,
}

impl<'a> MoeWeights<'a> {
    fn load(w: &'a Weights, p: &str, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        let mut experts = Vec::with_capacity(cfg.moe.num_experts);
        for e in 0..cfg.moe.num_experts {
            let ep = format!("{p}.experts.{e}");
            let ew = match cfg.weight_format {
                NemoChonkWeightFormat::Bf16 => ExpertWeights::Bf16 {
                    w1: w.bytes(&format!("{ep}.w1.weight"))?,
                    w2: w.bytes(&format!("{ep}.w2.weight"))?,
                },
                NemoChonkWeightFormat::Fp8Mxfp4 => ExpertWeights::Mxfp4 {
                    w1_codes: w.bytes(&format!("{ep}.w1.weight"))?,
                    w1_scales: w.bytes(&format!("{ep}.w1.weight_scale"))?,
                    w2_codes: w.bytes(&format!("{ep}.w2.weight"))?,
                    w2_scales: w.bytes(&format!("{ep}.w2.weight_scale"))?,
                },
            };
            experts.push(ew);
        }
        Ok(Self {
            ffn_norm: load_f32_vec(w, &format!("{p}.ffn_norm.weight"))?,
            ffn_conn: WideConnWeights::load(w, &format!("{p}.ffn_connection"))?,
            shortcut_norm: load_f32_vec(w, &format!("{p}.shortcut_moe_pre_norm.weight"))?,
            shortcut_read_logit: load_f32_vec(w, &format!("{p}.shortcut_moe_reader.read_logit"))?,
            gate: w.bytes(&format!("{p}.gate.weight"))?,
            router_biases: load_f32_vec(w, &format!("{p}.router_biases"))?,
            down_proj: w.bytes(&format!("{p}.routed_expert_down_proj.weight"))?,
            latent_norm: load_f32_vec(w, &format!("{p}.routed_expert_norm.weight"))?,
            up_proj: w.bytes(&format!("{p}.routed_expert_up_proj.weight"))?,
            shared_w1: w.bytes(&format!("{p}.shared_experts.w1.weight"))?,
            shared_w2: w.bytes(&format!("{p}.shared_experts.w2.weight"))?,
            experts,
        })
    }
}

enum BlockWeights<'a> {
    GdpOnly { gdp: GdpWeights<'a>, gdp_slot: usize },
    DsaOnly { dsa: DsaWeights<'a>, dsa_slot: usize },
    DenseFfn { ffn: DenseFfnWeights<'a> },
    GdpMoe { gdp: GdpWeights<'a>, gdp_slot: usize, moe: MoeWeights<'a> },
    DsaMoe { dsa: DsaWeights<'a>, dsa_slot: usize, moe: MoeWeights<'a> },
}

struct DsaCache {
    k: Vec<f32>,
    v: Vec<f32>,
    idx_k: Vec<f32>,
    kv_stride: usize,
    idx_dim: usize,
}

impl DsaCache {
    fn new(max_seq: usize, kv_stride: usize, idx_dim: usize) -> Self {
        Self {
            k: vec![0.0; max_seq * kv_stride],
            v: vec![0.0; max_seq * kv_stride],
            idx_k: vec![0.0; max_seq * idx_dim],
            kv_stride,
            idx_dim,
        }
    }

    fn reset(&mut self) {
        self.k.fill(0.0);
        self.v.fill(0.0);
        self.idx_k.fill(0.0);
    }
}

/// Backend contract for running Mistral 5 Nano / NemoChonk text decoding.
pub trait NemoChonkOps {
    fn cfg(&self) -> &NemoChonkConfig;
    fn max_seq(&self) -> usize;
    fn cached(&self) -> usize;
    fn reset(&mut self);

    /// Advances the model by one token id, returning FP32 `[vocab_size]` logits when `want_logits`
    /// is true (skipping the unembedding projection when false).
    fn step_token_inner(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError>;
}

/// CPU reference implementation of `NemoChonkOps` in `f32`.
pub struct CpuNemoChonkOps<'a> {
    cfg: NemoChonkConfig,
    max_seq: usize,
    pos: usize,
    tok_embeddings: &'a [u8],
    final_norm: Vec<f32>,
    wide_readout: Vec<f32>,
    output_weight: &'a [u8],
    blocks: Vec<BlockWeights<'a>>,
    gdp_states: Vec<GdpState>,
    dsa_caches: Vec<DsaCache>,
}

impl<'a> CpuNemoChonkOps<'a> {
    /// Validates `weights` against `cfg` and prepares CPU state for sequences up to `max_seq`.
    pub fn new(cfg: NemoChonkConfig, weights: &'a Weights, max_seq: usize) -> Result<Self, ModelError> {
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Capacity(format!(
                "max_seq {max_seq} must be in 1..={}",
                cfg.max_position_embeddings
            )));
        }
        validate_weights(weights, &cfg)?;

        let tok_embeddings = weights.bytes("tok_embeddings.weight")?;
        let final_norm = load_f32_vec(weights, "norm.weight")?;
        let wide_readout = load_f32_vec(weights, "wide_residual_readout.read_logit")?;
        let output_weight = weights.bytes("output.weight")?;

        let gdp_dims = GdpDims {
            heads_qk: cfg.gdp.n_qk_heads,
            heads_v: cfg.gdp.n_v_heads,
            qk_dim: cfg.gdp.qk_head_dim,
            v_dim: cfg.gdp.v_head_dim,
            conv_kernel: cfg.gdp.conv_kernel_size,
            num_householder: cfg.gdp.num_householder,
        };

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        let mut gdp_states = Vec::new();
        let mut dsa_caches = Vec::new();

        for b in &cfg.blocks {
            let p = format!("layers.{}", b.layer_idx);
            let bw = match b.kind {
                NemoChonkBlockKind::GdpOnly => {
                    let gdp_slot = gdp_states.len();
                    gdp_states.push(GdpState::zeros(gdp_dims));
                    BlockWeights::GdpOnly { gdp: GdpWeights::load(weights, &p)?, gdp_slot }
                }
                NemoChonkBlockKind::DsaOnly => {
                    let dsa_slot = dsa_caches.len();
                    dsa_caches.push(DsaCache::new(max_seq, cfg.attn_kv_dim(), cfg.dsa.head_dim));
                    BlockWeights::DsaOnly { dsa: DsaWeights::load(weights, &p)?, dsa_slot }
                }
                NemoChonkBlockKind::DenseFfn => BlockWeights::DenseFfn { ffn: DenseFfnWeights::load(weights, &p)? },
                NemoChonkBlockKind::GdpMoe => {
                    let gdp_slot = gdp_states.len();
                    gdp_states.push(GdpState::zeros(gdp_dims));
                    BlockWeights::GdpMoe {
                        gdp: GdpWeights::load(weights, &p)?,
                        gdp_slot,
                        moe: MoeWeights::load(weights, &p, &cfg)?,
                    }
                }
                NemoChonkBlockKind::DsaMoe => {
                    let dsa_slot = dsa_caches.len();
                    dsa_caches.push(DsaCache::new(max_seq, cfg.attn_kv_dim(), cfg.dsa.head_dim));
                    BlockWeights::DsaMoe {
                        dsa: DsaWeights::load(weights, &p)?,
                        dsa_slot,
                        moe: MoeWeights::load(weights, &p, &cfg)?,
                    }
                }
            };
            blocks.push(bw);
        }

        Ok(Self {
            cfg,
            max_seq,
            pos: 0,
            tok_embeddings,
            final_norm,
            wide_readout,
            output_weight,
            blocks,
            gdp_states,
            dsa_caches,
        })
    }

    fn read_norm(&self, streams: &[f32], read_logit: &[f32], norm_w: &[f32], tmp: &mut [f32], out: &mut [f32]) {
        wide_residual_read(streams, read_logit, self.cfg.wide_residual.num_residuals, self.cfg.dim, tmp);
        cpu::rmsnorm(tmp, norm_w, self.cfg.norm_eps, out);
    }

    fn run_dense_ffn(&self, w: &DenseFfnWeights<'a>, ffn_in: &[f32], out: &mut [f32]) {
        let d = self.cfg.dim;
        let h = self.cfg.hidden_dim;
        let mut mid = vec![0.0f32; h];
        cpu::matvec_bf16(w.w1, h, d, ffn_in, &mut mid);
        clamped_relu2_inplace(&mut mid, self.cfg.squared_relu_tanh_clamp_scale);
        cpu::matvec_bf16(w.w2, d, h, &mid, out);
    }

    fn run_moe(&self, w: &MoeWeights<'a>, ffn_in: &[f32], shortcut_in: &[f32], out: &mut [f32]) {
        let d = self.cfg.dim;
        let m = &self.cfg.moe;
        let clamp = self.cfg.squared_relu_tanh_clamp_scale;

        // Shared expert runs on post-attention ffn_in.
        let mut shared_mid = vec![0.0f32; m.expert_hidden_dim];
        cpu::matvec_bf16(w.shared_w1, m.expert_hidden_dim, d, ffn_in, &mut shared_mid);
        clamped_relu2_inplace(&mut shared_mid, clamp);
        cpu::matvec_bf16(w.shared_w2, d, m.expert_hidden_dim, &shared_mid, out);

        // Router and routed experts run on pre-attention shortcut_in.
        let mut router_logits = vec![0.0f32; m.num_experts];
        cpu::matvec_bf16(w.gate, m.num_experts, d, shortcut_in, &mut router_logits);
        let chosen = sigmoid_score_bias_route(&router_logits, &w.router_biases, m.num_experts_per_tok, m.routed_scale);

        let mut latent = vec![0.0f32; m.expert_latent_dim];
        cpu::matvec_bf16(w.down_proj, m.expert_latent_dim, d, shortcut_in, &mut latent);

        let mut routed_latent = vec![0.0f32; m.expert_latent_dim];
        let mut exp_mid = vec![0.0f32; m.expert_hidden_dim];
        let mut exp_out = vec![0.0f32; m.expert_latent_dim];
        for (eid, weight) in chosen {
            match &w.experts[eid] {
                ExpertWeights::Bf16 { w1, w2 } => {
                    cpu::matvec_bf16(w1, m.expert_hidden_dim, m.expert_latent_dim, &latent, &mut exp_mid);
                    clamped_relu2_inplace(&mut exp_mid, clamp);
                    cpu::matvec_bf16(w2, m.expert_latent_dim, m.expert_hidden_dim, &exp_mid, &mut exp_out);
                }
                ExpertWeights::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales } => {
                    blockfloat::matvec_mxfp4(
                        w1_codes,
                        w1_scales,
                        m.expert_hidden_dim,
                        m.expert_latent_dim,
                        &latent,
                        &mut exp_mid,
                    );
                    clamped_relu2_inplace(&mut exp_mid, clamp);
                    blockfloat::matvec_mxfp4(
                        w2_codes,
                        w2_scales,
                        m.expert_latent_dim,
                        m.expert_hidden_dim,
                        &exp_mid,
                        &mut exp_out,
                    );
                }
            }
            for (acc, &v) in routed_latent.iter_mut().zip(&exp_out) {
                *acc += weight * v;
            }
        }

        let mut normed_latent = vec![0.0f32; m.expert_latent_dim];
        cpu::rmsnorm(&routed_latent, &w.latent_norm, self.cfg.norm_eps, &mut normed_latent);
        let mut routed_out = vec![0.0f32; d];
        cpu::matvec_bf16(w.up_proj, d, m.expert_latent_dim, &normed_latent, &mut routed_out);

        for (dst, &r) in out.iter_mut().zip(&routed_out) {
            *dst += r;
        }
    }
}

impl<'a> NemoChonkOps for CpuNemoChonkOps<'a> {
    fn cfg(&self) -> &NemoChonkConfig {
        &self.cfg
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn cached(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) {
        self.pos = 0;
        for st in &mut self.gdp_states {
            st.reset();
        }
        for cache in &mut self.dsa_caches {
            cache.reset();
        }
    }

    fn step_token_inner(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        let tid = token as usize;
        if tid >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("token id {token} out of range 0..{}", self.cfg.vocab_size)));
        }
        if self.pos >= self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds the cache of {}",
                self.pos + 1,
                self.max_seq
            )));
        }
        let pos = self.pos;
        let d = self.cfg.dim;
        let num_streams = self.cfg.wide_residual.num_residuals;
        let max_forget = self.cfg.wide_residual.retention_max_forget;

        // Read BF16 embedding row and broadcast across all wide-residual streams.
        let row_bytes = &self.tok_embeddings[tid * d * 2..(tid + 1) * d * 2];
        let mut streams = vec![0.0f32; num_streams * d];
        for (i, chunk) in row_bytes.as_chunks::<2>().0.iter().enumerate() {
            let val = bf16_to_f32(u16::from_le_bytes(*chunk));
            for s in 0..num_streams {
                streams[s * d + i] = val;
            }
        }

        let mut tmp = vec![0.0f32; d];
        let mut attn_in = vec![0.0f32; d];
        let mut shortcut_in = vec![0.0f32; d];
        let mut ffn_in = vec![0.0f32; d];
        let mut update = vec![0.0f32; d];

        // Iterate blocks by index so we can borrow self.blocks[idx] cleanly alongside state mutations.
        for idx in 0..self.blocks.len() {
            // Take temporary ownership? No: split block weights vs mutable states by matching on a raw pointer?
            // Even cleaner: destructure self fields directly inside a helper method without any unsafe!
            let (has_shortcut, mixer_kind) = match &self.blocks[idx] {
                BlockWeights::GdpOnly { gdp_slot, .. } => (false, (0u8, *gdp_slot)),
                BlockWeights::DsaOnly { dsa_slot, .. } => (false, (1u8, *dsa_slot)),
                BlockWeights::DenseFfn { .. } => (false, (2u8, 0)),
                BlockWeights::GdpMoe { gdp_slot, .. } => (true, (0u8, *gdp_slot)),
                BlockWeights::DsaMoe { dsa_slot, .. } => (true, (1u8, *dsa_slot)),
            };

            if has_shortcut {
                let (read_logit, norm_w) = match &self.blocks[idx] {
                    BlockWeights::GdpMoe { moe, .. } | BlockWeights::DsaMoe { moe, .. } => {
                        (&moe.shortcut_read_logit, &moe.shortcut_norm)
                    }
                    _ => unreachable!(),
                };
                self.read_norm(&streams, read_logit, norm_w, &mut tmp, &mut shortcut_in);
            }

            match mixer_kind.0 {
                0 => {
                    let gdp_slot = mixer_kind.1;
                    // Read input before mutable borrow of gdp_states.
                    {
                        let gdp = match &self.blocks[idx] {
                            BlockWeights::GdpOnly { gdp, .. } | BlockWeights::GdpMoe { gdp, .. } => gdp,
                            _ => unreachable!(),
                        };
                        wide_residual_read(&streams, &gdp.conn.read_logit, num_streams, d, &mut tmp);
                        cpu::rmsnorm(&tmp, &gdp.norm, self.cfg.norm_eps, &mut attn_in);
                    }
                    // Run GDP borrowing self.blocks[idx] and self.gdp_states[gdp_slot] disjointly.
                    let gdp = match &self.blocks[idx] {
                        BlockWeights::GdpOnly { gdp, .. } | BlockWeights::GdpMoe { gdp, .. } => gdp,
                        _ => unreachable!(),
                    };
                    let g = GdpDims {
                        heads_qk: self.cfg.gdp.n_qk_heads,
                        heads_v: self.cfg.gdp.n_v_heads,
                        qk_dim: self.cfg.gdp.qk_head_dim,
                        v_dim: self.cfg.gdp.v_head_dim,
                        conv_kernel: self.cfg.gdp.conv_kernel_size,
                        num_householder: self.cfg.gdp.num_householder,
                    };
                    let mut q_raw = vec![0.0f32; g.q_dim()];
                    let mut k_raw = vec![0.0f32; g.k_dim()];
                    let mut v_raw = vec![0.0f32; g.v_dim_total()];
                    let mut gate = vec![0.0f32; g.o_dim()];
                    let mut decay_raw = vec![0.0f32; g.heads_v];
                    let mut beta_raw = vec![0.0f32; g.beta_dim()];
                    cpu::matvec_bf16(gdp.wq, g.q_dim(), d, &attn_in, &mut q_raw);
                    cpu::matvec_bf16(gdp.wk, g.k_dim(), d, &attn_in, &mut k_raw);
                    cpu::matvec_bf16(gdp.wv, g.v_dim_total(), d, &attn_in, &mut v_raw);
                    cpu::matvec_bf16(gdp.wo_gate, g.o_dim(), d, &attn_in, &mut gate);
                    cpu::matvec_bf16(gdp.w_decay, g.heads_v, d, &attn_in, &mut decay_raw);
                    cpu::matvec_bf16(gdp.w_beta, g.beta_dim(), d, &attn_in, &mut beta_raw);
                    let mut core_out = vec![0.0f32; g.o_dim()];
                    gdp_step(
                        &mut self.gdp_states[gdp_slot],
                        &q_raw,
                        &k_raw,
                        &v_raw,
                        &decay_raw,
                        &beta_raw,
                        &gdp.q_conv,
                        &gdp.k_conv,
                        &gdp.v_conv,
                        &gdp.a_log,
                        &gdp.dt_bias,
                        g,
                        &mut core_out,
                    );
                    let mut normed = vec![0.0f32; g.o_dim()];
                    rmsnorm_gated_after(
                        &core_out,
                        &gate,
                        &gdp.o_norm,
                        g.heads_v,
                        g.v_dim,
                        self.cfg.norm_eps,
                        &mut normed,
                    );
                    cpu::matvec_bf16(gdp.wo, d, g.o_dim(), &normed, &mut update);
                    wide_residual_write(
                        &mut streams,
                        &update,
                        &gdp.conn.write_logit,
                        &gdp.conn.retention_logit,
                        max_forget,
                        num_streams,
                        d,
                    );
                }
                1 => {
                    let dsa_slot = mixer_kind.1;
                    let dsa_w = match &self.blocks[idx] {
                        BlockWeights::DsaOnly { dsa, .. } | BlockWeights::DsaMoe { dsa, .. } => dsa,
                        _ => unreachable!(),
                    };
                    wide_residual_read(&streams, &dsa_w.conn.read_logit, num_streams, d, &mut tmp);
                    cpu::rmsnorm(&tmp, &dsa_w.norm, self.cfg.norm_eps, &mut attn_in);

                    let q_dim = self.cfg.attn_q_dim();
                    let kv_dim = self.cfg.attn_kv_dim();
                    let dsa_cfg = &self.cfg.dsa;
                    let mut q = vec![0.0f32; q_dim];
                    let mut k = vec![0.0f32; kv_dim];
                    let mut v = vec![0.0f32; kv_dim];
                    cpu::matvec_bf16(dsa_w.wq, q_dim, d, &attn_in, &mut q);
                    cpu::matvec_bf16(dsa_w.wk, kv_dim, d, &attn_in, &mut k);
                    cpu::matvec_bf16(dsa_w.wv, kv_dim, d, &attn_in, &mut v);

                    let mut q_in_normed = vec![0.0f32; d];
                    layernorm(
                        &attn_in,
                        &dsa_w.q_input_norm_w,
                        &dsa_w.q_input_norm_b,
                        dsa_cfg.norm_eps,
                        &mut q_in_normed,
                    );
                    let mut idx_q = vec![0.0f32; dsa_cfg.q_dim()];
                    cpu::matvec_bf16(dsa_w.idx_wq_b, dsa_cfg.q_dim(), d, &q_in_normed, &mut idx_q);
                    let mut idx_k_raw = vec![0.0f32; dsa_cfg.head_dim];
                    cpu::matvec_bf16(dsa_w.idx_wk, dsa_cfg.head_dim, d, &attn_in, &mut idx_k_raw);
                    let mut idx_k = vec![0.0f32; dsa_cfg.head_dim];
                    layernorm(&idx_k_raw, &dsa_w.k_norm_w, &dsa_w.k_norm_b, dsa_cfg.norm_eps, &mut idx_k);
                    let mut idx_w = vec![0.0f32; dsa_cfg.n_heads];
                    cpu::matvec_bf16(dsa_w.idx_weights_proj, dsa_cfg.n_heads, d, &attn_in, &mut idx_w);
                    let w_scale = (dsa_cfg.head_dim as f32).powf(-0.5) * (dsa_cfg.n_heads as f32).powf(-0.5);
                    for val in &mut idx_w {
                        *val *= w_scale;
                    }

                    let cache = &mut self.dsa_caches[dsa_slot];
                    let kv_off = pos * cache.kv_stride;
                    let idx_off = pos * cache.idx_dim;
                    if dsa_cfg.fp8_kv_cache && kv_dim.is_multiple_of(FP8_CACHE_GROUP) {
                        quantize_dequant_fp8_ue8m0(&k, FP8_CACHE_GROUP, 0.0, &mut cache.k[kv_off..kv_off + kv_dim]);
                        quantize_dequant_fp8_ue8m0(&v, FP8_CACHE_GROUP, 0.0, &mut cache.v[kv_off..kv_off + kv_dim]);
                    } else {
                        cache.k[kv_off..kv_off + kv_dim].copy_from_slice(&k);
                        cache.v[kv_off..kv_off + kv_dim].copy_from_slice(&v);
                    }
                    if dsa_cfg.fp8_indexer && dsa_cfg.head_dim.is_multiple_of(FP8_CACHE_GROUP) {
                        quantize_dequant_fp8_ue8m0(
                            &idx_k,
                            FP8_CACHE_GROUP,
                            INDEXER_AMAX_FLOOR,
                            &mut cache.idx_k[idx_off..idx_off + dsa_cfg.head_dim],
                        );
                        let mut idx_q_quant = vec![0.0f32; dsa_cfg.q_dim()];
                        quantize_dequant_fp8_ue8m0(&idx_q, FP8_CACHE_GROUP, INDEXER_AMAX_FLOOR, &mut idx_q_quant);
                        idx_q = idx_q_quant;
                    } else {
                        cache.idx_k[idx_off..idx_off + dsa_cfg.head_dim].copy_from_slice(&idx_k);
                    }

                    let mut selected = Vec::new();
                    dsa_indexer_select(
                        &idx_q,
                        &idx_w,
                        &cache.idx_k,
                        pos + 1,
                        dsa_cfg.n_heads,
                        dsa_cfg.head_dim,
                        dsa_cfg.topk,
                        &mut selected,
                    );
                    let mut ctx = vec![0.0f32; q_dim];
                    sparse_mqa_step(
                        &q,
                        &cache.k,
                        &cache.v,
                        &selected,
                        self.cfg.n_heads,
                        self.cfg.n_kv_heads,
                        self.cfg.head_dim,
                        &mut ctx,
                    );
                    cpu::matvec_bf16(dsa_w.wo, d, q_dim, &ctx, &mut update);
                    wide_residual_write(
                        &mut streams,
                        &update,
                        &dsa_w.conn.write_logit,
                        &dsa_w.conn.retention_logit,
                        max_forget,
                        num_streams,
                        d,
                    );
                }
                _ => {}
            }

            match &self.blocks[idx] {
                BlockWeights::DenseFfn { ffn } => {
                    self.read_norm(&streams, &ffn.conn.read_logit, &ffn.norm, &mut tmp, &mut ffn_in);
                    self.run_dense_ffn(ffn, &ffn_in, &mut update);
                    wide_residual_write(
                        &mut streams,
                        &update,
                        &ffn.conn.write_logit,
                        &ffn.conn.retention_logit,
                        max_forget,
                        num_streams,
                        d,
                    );
                }
                BlockWeights::GdpMoe { moe, .. } | BlockWeights::DsaMoe { moe, .. } => {
                    self.read_norm(&streams, &moe.ffn_conn.read_logit, &moe.ffn_norm, &mut tmp, &mut ffn_in);
                    self.run_moe(moe, &ffn_in, &shortcut_in, &mut update);
                    wide_residual_write(
                        &mut streams,
                        &update,
                        &moe.ffn_conn.write_logit,
                        &moe.ffn_conn.retention_logit,
                        max_forget,
                        num_streams,
                        d,
                    );
                }
                BlockWeights::GdpOnly { .. } | BlockWeights::DsaOnly { .. } => {}
            }
        }

        self.pos += 1;
        if !want_logits {
            return Ok(None);
        }

        let mut final_h = vec![0.0f32; d];
        self.read_norm(&streams, &self.wide_readout, &self.final_norm, &mut tmp, &mut final_h);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        cpu::matvec_bf16(self.output_weight, self.cfg.vocab_size, d, &final_h, &mut logits);
        Ok(Some(logits))
    }
}

/// NemoChonk decoder parameterized over its backend ops (`CpuNemoChonkOps` or future GPU ops).
pub struct NemoChonk<O: NemoChonkOps> {
    ops: O,
}

/// CPU reference NemoChonk model.
pub type NemoChonkCpu<'a> = NemoChonk<CpuNemoChonkOps<'a>>;

impl<'a> NemoChonkCpu<'a> {
    pub fn new(cfg: NemoChonkConfig, weights: &'a Weights, max_seq: usize) -> Result<Self, ModelError> {
        Ok(Self { ops: CpuNemoChonkOps::new(cfg, weights, max_seq)? })
    }
}

impl<O: NemoChonkOps> NemoChonk<O> {
    pub fn from_ops(ops: O) -> Self {
        Self { ops }
    }

    pub fn ops(&self) -> &O {
        &self.ops
    }

    pub fn ops_mut(&mut self) -> &mut O {
        &mut self.ops
    }

    pub fn cfg(&self) -> &NemoChonkConfig {
        self.ops.cfg()
    }

    pub fn cached(&self) -> usize {
        self.ops.cached()
    }

    pub fn reset(&mut self) {
        self.ops.reset();
    }

    /// Advances the model by one token and returns FP32 `[vocab_size]` logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        Ok(self.ops.step_token_inner(token, true)?.expect("want_logits=true must return logits"))
    }

    /// Advances the model by one token without computing unembedding logits.
    pub fn step_no_logits(&mut self, token: u32) -> Result<(), ModelError> {
        let _ = self.ops.step_token_inner(token, false)?;
        Ok(())
    }

    /// Prefills a non-empty prompt slice, returning logits for the final prompt token.
    pub fn step_batch(&mut self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("step_batch requires at least one token".into()));
        }
        let (&last, prefix) = tokens.split_last().expect("non-empty");
        for &tok in prefix {
            self.step_no_logits(tok)?;
        }
        self.step(last)
    }

    /// Greedy generation from `prompt`, stopping after `max_new` tokens or when `eos` is emitted.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<usize, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Format("prompt must contain at least one token".into()));
        }
        if prompt.len() + max_new > self.ops.max_seq() {
            return Err(ModelError::Capacity(format!(
                "prompt ({}) + max_new ({max_new}) exceeds the cache of {}",
                prompt.len(),
                self.ops.max_seq()
            )));
        }
        self.reset();
        let mut logits = self.step_batch(prompt)?;
        let mut produced = 0usize;
        while produced < max_new {
            let next =
                logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(eos);
            on_token(next);
            produced += 1;
            if next == eos || produced == max_new {
                break;
            }
            logits = self.step(next)?;
        }
        Ok(produced)
    }
}

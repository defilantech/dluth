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

struct MtpLayerWeights<'a> {
    attn_norm: Vec<f32>,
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
    ffn_norm: Vec<f32>,
    shortcut_norm: Vec<f32>,
    gate: &'a [u8],
    router_biases: Vec<f32>,
    down_proj: &'a [u8],
    latent_norm: Vec<f32>,
    up_proj: &'a [u8],
    shared_w1: &'a [u8],
    shared_w2: &'a [u8],
    experts: Vec<ExpertWeights<'a>>,
}

impl<'a> MtpLayerWeights<'a> {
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
            attn_norm: load_f32_vec(w, &format!("{p}.attention_norm.weight"))?,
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
            ffn_norm: load_f32_vec(w, &format!("{p}.ffn_norm.weight"))?,
            shortcut_norm: load_f32_vec(w, &format!("{p}.shortcut_moe_pre_norm.weight"))?,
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

struct MtpCpu<'a> {
    norm_e: Vec<f32>,
    norm_h: Vec<f32>,
    linear: &'a [u8],
    final_norm: Vec<f32>,
    layers: Vec<MtpLayerWeights<'a>>,
    caches: Vec<DsaCache>,
    pos: usize,
}

impl<'a> MtpCpu<'a> {
    fn load(w: &'a Weights, cfg: &NemoChonkConfig, max_seq: usize) -> Result<Option<Self>, ModelError> {
        let Some(mtp) = cfg.mtp else {
            return Ok(None);
        };
        let mut layers = Vec::with_capacity(mtp.n_layers);
        let mut caches = Vec::with_capacity(mtp.n_layers);
        for i in 0..mtp.n_layers {
            layers.push(MtpLayerWeights::load(w, &format!("mtp_layers.{i}"), cfg)?);
            caches.push(DsaCache::new(max_seq, cfg.attn_kv_dim(), mtp.dsa.head_dim));
        }
        Ok(Some(Self {
            norm_e: load_f32_vec(w, "mtp_norm_e.weight")?,
            norm_h: load_f32_vec(w, "mtp_norm_h.weight")?,
            linear: w.bytes("mtp_linear.weight")?,
            final_norm: load_f32_vec(w, "mtp_norm.weight")?,
            layers,
            caches,
            pos: 0,
        }))
    }

    fn reset(&mut self) {
        self.pos = 0;
        for c in &mut self.caches {
            c.reset();
        }
    }
}

struct PendingVerifyCpu {
    start_pos: usize,
    prev_target_hidden: Vec<f32>,
    tokens: Vec<u32>,
    target_hiddens: Vec<Vec<f32>>,
    gdp_snapshots: Vec<Vec<GdpState>>,
}

/// Host-side snapshot of one DSA cache buffer (`k`, `v`, or `idx_k`) up to `pos` tokens.
#[derive(Clone, Debug)]
pub enum NemoChonkDsaBufSnapshot {
    Fp32(Vec<f32>),
    Fp8 { q: Vec<u8>, sc: Vec<f32> },
}

impl NemoChonkDsaBufSnapshot {
    pub fn byte_size(&self) -> usize {
        match self {
            Self::Fp32(v) => v.len() * std::mem::size_of::<f32>(),
            Self::Fp8 { q, sc } => q.len() + sc.len() * std::mem::size_of::<f32>(),
        }
    }
}

/// Host-side snapshot of one DSA layer's KV and indexer-key caches up to `pos` tokens.
#[derive(Clone, Debug)]
pub struct NemoChonkDsaSnapshot {
    pub k: NemoChonkDsaBufSnapshot,
    pub v: NemoChonkDsaBufSnapshot,
    pub idx_k: NemoChonkDsaBufSnapshot,
}

impl NemoChonkDsaSnapshot {
    pub fn byte_size(&self) -> usize {
        self.k.byte_size() + self.v.byte_size() + self.idx_k.byte_size()
    }
}

/// Host-side snapshot of one GDP linear-attention layer (conv1d taps and recurrent matrix).
#[derive(Clone, Debug)]
pub struct NemoChonkGdpSnapshot {
    pub q_conv: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    pub recurrent: Vec<f32>,
}

impl NemoChonkGdpSnapshot {
    pub fn byte_size(&self) -> usize {
        (self.q_conv.len() + self.k_conv.len() + self.v_conv.len() + self.recurrent.len()) * std::mem::size_of::<f32>()
    }
}

/// Host-side snapshot of the Shortcut-MoE MTP head state (DSA caches up to `pos` and last target hidden).
#[derive(Clone, Debug)]
pub struct NemoChonkMtpSnapshot {
    pub pos: usize,
    pub last_target_hidden: Vec<f32>,
    pub caches: Vec<NemoChonkDsaSnapshot>,
}

impl NemoChonkMtpSnapshot {
    pub fn byte_size(&self) -> usize {
        let h = self.last_target_hidden.len() * std::mem::size_of::<f32>();
        let c: usize = self.caches.iter().map(NemoChonkDsaSnapshot::byte_size).sum();
        h + c
    }
}

/// Complete host-side snapshot of a NemoChonk conversation prefix (GDP recurrent states, DSA KV +
/// indexer caches up to `pos`, and optional MTP state).
#[derive(Clone, Debug)]
pub struct NemoChonkSnapshot {
    pub pos: usize,
    pub gdp_states: Vec<NemoChonkGdpSnapshot>,
    pub dsa_caches: Vec<NemoChonkDsaSnapshot>,
    pub mtp: Option<NemoChonkMtpSnapshot>,
}

impl NemoChonkSnapshot {
    /// Approximate heap bytes occupied by this snapshot, used by `PrefixCache` for LRU eviction.
    pub fn byte_size(&self) -> usize {
        let gdp: usize = self.gdp_states.iter().map(NemoChonkGdpSnapshot::byte_size).sum();
        let dsa: usize = self.dsa_caches.iter().map(NemoChonkDsaSnapshot::byte_size).sum();
        let mtp = self.mtp.as_ref().map_or(0, NemoChonkMtpSnapshot::byte_size);
        gdp + dsa + mtp
    }
}

/// Statistics returned by speculative NemoChonk generation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecStats {
    pub produced: usize,
    pub sweeps: usize,
    pub drafted: usize,
    pub accepted: usize,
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

    /// Advances the model by a non-empty prompt chunk, returning logits for the final token when
    /// `want_last_logits` is true. Backends override this to batch weight reads across the chunk.
    fn prefill_batch(&mut self, tokens: &[u32], want_last_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill_batch requires at least one token".into()));
        }
        let (&last, prefix) = tokens.split_last().expect("non-empty");
        for &tok in prefix {
            self.step_token_inner(tok, false)?;
        }
        self.step_token_inner(last, want_last_logits)
    }

    /// Advances the model by one precomputed `[dim]` FP32 embedding (e.g. a merged vision token),
    /// returning FP32 `[vocab_size]` logits when `want_logits` is true.
    fn step_embed_inner(&mut self, _embed: &[f32], _want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        Err(ModelError::Unsupported("multimodal embedding injection is not supported by this backend".into()))
    }

    /// Prefills a non-empty prompt slice whose `image_token_id` positions are replaced sequentially
    /// by `[dim]` FP32 vision embeddings from `image_embeds` (`image_embeds.len() == n_img * dim`).
    fn prefill_mixed(
        &mut self,
        tokens: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
        want_last_logits: bool,
    ) -> Result<Option<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill_mixed requires at least one token".into()));
        }
        if image_embeds.is_empty() {
            return self.prefill_batch(tokens, want_last_logits);
        }
        let d = self.cfg().dim;
        let n_img = tokens.iter().filter(|&&t| t == image_token_id).count();
        if image_embeds.len() != n_img * d {
            return Err(ModelError::Format(format!(
                "prefill_mixed: {} image tokens require {} floats, got {}",
                n_img,
                n_img * d,
                image_embeds.len()
            )));
        }
        let mut img_cursor = 0usize;
        let last_idx = tokens.len() - 1;
        let mut out = None;
        for (i, &tok) in tokens.iter().enumerate() {
            let want = want_last_logits && i == last_idx;
            if tok == image_token_id {
                let emb = &image_embeds[img_cursor * d..(img_cursor + 1) * d];
                img_cursor += 1;
                out = self.step_embed_inner(emb, want)?;
            } else {
                out = self.step_token_inner(tok, want)?;
            }
        }
        Ok(out)
    }

    /// Whether the loaded checkpoint includes a built-in MTP speculative draft head.
    fn has_mtp(&self) -> bool {
        self.cfg().mtp.is_some()
    }

    /// Configured MTP draft depth (`0` when absent).
    fn mtp_depth(&self) -> usize {
        self.cfg().mtp.map_or(0, |m| m.depth)
    }

    /// Maximum number of speculative guesses that `verify_batch` can verify and roll back in a
    /// single sweep (may exceed `mtp_depth()` for recurrent MTP or prompt/output n-gram lookup).
    fn max_verify_guesses(&self) -> usize {
        self.mtp_depth()
    }

    /// Runs up to `num_drafts` autoregressive MTP draft steps from `(anchor_token, last_hidden)`
    /// without advancing committed target or MTP state. When `return_logits` is true, also returns
    /// each draft step's FP32 `[vocab_size]` logits (used by golden and parity tests).
    fn draft_mtp(
        &mut self,
        _anchor_token: u32,
        _num_drafts: usize,
        _return_logits: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), ModelError> {
        Ok((Vec::new(), Vec::new()))
    }

    /// Runs confidence-gated autoregressive MTP drafting up to `max_drafts` steps, stopping early
    /// when draft confidence is low. Defaults to fixed `draft_mtp`.
    fn draft_mtp_adaptive(&mut self, anchor_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
        Ok(self.draft_mtp(anchor_token, max_drafts, false)?.0)
    }

    /// Runs a batched target verification pass over `tokens` (`1 + K`: anchor plus `K` drafts),
    /// snapshotting GDP states for rollback, and returns FP32 `[vocab_size]` logits for every
    /// position `0..=K`. Must be followed by `commit_verified(accepted)`.
    fn verify_batch(&mut self, _tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        Err(ModelError::Format("verify_batch is not supported by this backend".into()))
    }

    /// Greedy variant of `verify_batch`: returns only the `1 + K` argmax token IDs, allowing GPU
    /// backends to replay captured graphs without downloading `[1 + K, vocab_size]` logits.
    fn verify_batch_argmax(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        let logits = self.verify_batch(tokens)?;
        Ok(logits
            .iter()
            .map(|row| {
                row.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(0)
            })
            .collect())
    }

    /// Sampled variant of `verify_batch`: returns `Ok(Some(rows))` where each row holds every
    /// `(token_id, logit)` pair within `delta` of that row's maximum logit so `Sampler::pick_from_top`
    /// matches `Sampler::pick` bit-for-bit without downloading `[1 + K, vocab_size]` logits.
    /// Backends that do not implement device-side filtering return `Ok(None)` and callers fall back
    /// to `verify_batch`.
    #[allow(clippy::type_complexity)]
    fn verify_batch_near(&mut self, _tokens: &[u32], _delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        Ok(None)
    }

    /// Greedy variant of `step_token_inner(token, true)`: advances by one token and returns its
    /// argmax token ID without transferring `[vocab_size]` logits to the host.
    fn step_argmax(&mut self, token: u32) -> Result<u32, ModelError> {
        let logits = self
            .step_token_inner(token, true)?
            .ok_or_else(|| ModelError::Format("step_token_inner returned no logits".into()))?;
        Ok(logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(0))
    }

    /// Commits `accepted` drafted tokens (`0..=K`) from the preceding `verify_batch`, rolling back
    /// rejected target GDP + DSA states and syncing the MTP KV cache with exact target hiddens.
    fn commit_verified(&mut self, _accepted: usize) -> Result<(), ModelError> {
        Err(ModelError::Format("commit_verified is not supported by this backend".into()))
    }

    /// Estimated heap bytes needed by [`Self::snapshot`] at the current position, used to pre-evict
    /// older LRU cache entries before allocating a new snapshot.
    fn estimate_snapshot_bytes(&self) -> usize {
        0
    }

    /// Captures a lossless host-side snapshot of the live conversation state up to `cached()`.
    fn snapshot(&self) -> Result<NemoChonkSnapshot, ModelError> {
        Err(ModelError::Unsupported("prefix snapshotting is not supported by this backend".into()))
    }

    /// Restores the live conversation state from a snapshot previously produced by this backend.
    fn restore(&mut self, _snap: &NemoChonkSnapshot) -> Result<(), ModelError> {
        Err(ModelError::Unsupported("prefix restore is not supported by this backend".into()))
    }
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
    mtp: Option<MtpCpu<'a>>,
    last_target_hidden: Vec<f32>,
    pending_verify: Option<PendingVerifyCpu>,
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

        let mtp = MtpCpu::load(weights, &cfg, max_seq)?;
        let last_target_hidden = vec![0.0f32; cfg.dim];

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
            mtp,
            last_target_hidden,
            pending_verify: None,
        })
    }

    fn embed_row(&self, token: u32) -> Result<Vec<f32>, ModelError> {
        let tid = token as usize;
        if tid >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("token id {token} out of range 0..{}", self.cfg.vocab_size)));
        }
        let d = self.cfg.dim;
        let row_bytes = &self.tok_embeddings[tid * d * 2..(tid + 1) * d * 2];
        Ok(row_bytes.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect())
    }

    fn run_mtp_step_at(
        &mut self,
        mtp_pos: usize,
        token: u32,
        prev_h: &[f32],
        want_logits: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        let emb = self.embed_row(token)?;
        self.run_mtp_step_embed_at(mtp_pos, &emb, prev_h, want_logits)
    }

    fn run_mtp_step_embed_at(
        &mut self,
        mtp_pos: usize,
        emb: &[f32],
        prev_h: &[f32],
        want_logits: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        let mtp_cfg = self.cfg.mtp.ok_or_else(|| ModelError::Format("checkpoint has no MTP head".into()))?;
        if mtp_pos >= self.max_seq {
            return Err(ModelError::Capacity(format!(
                "MTP position {} exceeds cache of {}",
                mtp_pos + 1,
                self.max_seq
            )));
        }
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let clamp = self.cfg.squared_relu_tanh_clamp_scale;
        let m_cfg = &self.cfg.moe;
        let dsa_cfg = mtp_cfg.dsa;
        let q_dim = self.cfg.attn_q_dim();
        let kv_dim = self.cfg.attn_kv_dim();
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let head_dim = self.cfg.head_dim;

        let mtp = self.mtp.as_mut().expect("mtp weights present");
        let mut concat = vec![0.0f32; 2 * d];
        cpu::rmsnorm(emb, &mtp.norm_e, eps, &mut concat[..d]);
        cpu::rmsnorm(prev_h, &mtp.norm_h, eps, &mut concat[d..]);
        let mut residual = vec![0.0f32; d];
        cpu::matvec_bf16(mtp.linear, d, 2 * d, &concat, &mut residual);

        let mut attn_in = vec![0.0f32; d];
        let mut shortcut_in = vec![0.0f32; d];
        let mut ffn_in = vec![0.0f32; d];
        let mut attn_out = vec![0.0f32; d];
        let mut shared_out = vec![0.0f32; d];

        for l_idx in 0..mtp.layers.len() {
            let layer = &mtp.layers[l_idx];
            cpu::rmsnorm(&residual, &layer.attn_norm, eps, &mut attn_in);
            cpu::rmsnorm(&residual, &layer.shortcut_norm, eps, &mut shortcut_in);

            let mut q = vec![0.0f32; q_dim];
            let mut k = vec![0.0f32; kv_dim];
            let mut v = vec![0.0f32; kv_dim];
            cpu::matvec_bf16(layer.wq, q_dim, d, &attn_in, &mut q);
            cpu::matvec_bf16(layer.wk, kv_dim, d, &attn_in, &mut k);
            cpu::matvec_bf16(layer.wv, kv_dim, d, &attn_in, &mut v);

            let mut q_in_normed = vec![0.0f32; d];
            layernorm(&attn_in, &layer.q_input_norm_w, &layer.q_input_norm_b, dsa_cfg.norm_eps, &mut q_in_normed);
            let mut idx_q = vec![0.0f32; dsa_cfg.q_dim()];
            cpu::matvec_bf16(layer.idx_wq_b, dsa_cfg.q_dim(), d, &q_in_normed, &mut idx_q);
            let mut idx_k_raw = vec![0.0f32; dsa_cfg.head_dim];
            cpu::matvec_bf16(layer.idx_wk, dsa_cfg.head_dim, d, &attn_in, &mut idx_k_raw);
            let mut idx_k = vec![0.0f32; dsa_cfg.head_dim];
            layernorm(&idx_k_raw, &layer.k_norm_w, &layer.k_norm_b, dsa_cfg.norm_eps, &mut idx_k);
            let mut idx_w = vec![0.0f32; dsa_cfg.n_heads];
            cpu::matvec_bf16(layer.idx_weights_proj, dsa_cfg.n_heads, d, &attn_in, &mut idx_w);
            let w_scale = (dsa_cfg.head_dim as f32).powf(-0.5) * (dsa_cfg.n_heads as f32).powf(-0.5);
            for val in &mut idx_w {
                *val *= w_scale;
            }

            let cache = &mut mtp.caches[l_idx];
            let kv_off = mtp_pos * cache.kv_stride;
            let idx_off = mtp_pos * cache.idx_dim;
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
                mtp_pos + 1,
                dsa_cfg.n_heads,
                dsa_cfg.head_dim,
                dsa_cfg.topk,
                &mut selected,
            );
            let mut ctx = vec![0.0f32; q_dim];
            sparse_mqa_step(&q, &cache.k, &cache.v, &selected, n_heads, n_kv_heads, head_dim, &mut ctx);
            cpu::matvec_bf16(layer.wo, d, q_dim, &ctx, &mut attn_out);
            for (r, &a) in residual.iter_mut().zip(&attn_out) {
                *r += a;
            }

            cpu::rmsnorm(&residual, &layer.ffn_norm, eps, &mut ffn_in);
            let mut shared_mid = vec![0.0f32; m_cfg.expert_hidden_dim];
            cpu::matvec_bf16(layer.shared_w1, m_cfg.expert_hidden_dim, d, &ffn_in, &mut shared_mid);
            clamped_relu2_inplace(&mut shared_mid, clamp);
            cpu::matvec_bf16(layer.shared_w2, d, m_cfg.expert_hidden_dim, &shared_mid, &mut shared_out);

            let mut router_logits = vec![0.0f32; m_cfg.num_experts];
            cpu::matvec_bf16(layer.gate, m_cfg.num_experts, d, &shortcut_in, &mut router_logits);
            let chosen = sigmoid_score_bias_route(
                &router_logits,
                &layer.router_biases,
                m_cfg.num_experts_per_tok,
                m_cfg.routed_scale,
            );

            let mut latent = vec![0.0f32; m_cfg.expert_latent_dim];
            cpu::matvec_bf16(layer.down_proj, m_cfg.expert_latent_dim, d, &shortcut_in, &mut latent);
            let mut routed_latent = vec![0.0f32; m_cfg.expert_latent_dim];
            let mut exp_mid = vec![0.0f32; m_cfg.expert_hidden_dim];
            let mut exp_out = vec![0.0f32; m_cfg.expert_latent_dim];
            for (eid, weight) in chosen {
                match &layer.experts[eid] {
                    ExpertWeights::Bf16 { w1, w2 } => {
                        cpu::matvec_bf16(w1, m_cfg.expert_hidden_dim, m_cfg.expert_latent_dim, &latent, &mut exp_mid);
                        clamped_relu2_inplace(&mut exp_mid, clamp);
                        cpu::matvec_bf16(w2, m_cfg.expert_latent_dim, m_cfg.expert_hidden_dim, &exp_mid, &mut exp_out);
                    }
                    ExpertWeights::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales } => {
                        blockfloat::matvec_mxfp4(
                            w1_codes,
                            w1_scales,
                            m_cfg.expert_hidden_dim,
                            m_cfg.expert_latent_dim,
                            &latent,
                            &mut exp_mid,
                        );
                        clamped_relu2_inplace(&mut exp_mid, clamp);
                        blockfloat::matvec_mxfp4(
                            w2_codes,
                            w2_scales,
                            m_cfg.expert_latent_dim,
                            m_cfg.expert_hidden_dim,
                            &exp_mid,
                            &mut exp_out,
                        );
                    }
                }
                for (acc, &val) in routed_latent.iter_mut().zip(&exp_out) {
                    *acc += weight * val;
                }
            }
            let mut normed_latent = vec![0.0f32; m_cfg.expert_latent_dim];
            cpu::rmsnorm(&routed_latent, &layer.latent_norm, eps, &mut normed_latent);
            let mut routed_out = vec![0.0f32; d];
            cpu::matvec_bf16(layer.up_proj, d, m_cfg.expert_latent_dim, &normed_latent, &mut routed_out);
            for ((r, &s), &u) in residual.iter_mut().zip(&shared_out).zip(&routed_out) {
                *r += s + u;
            }
        }

        let mut next_h = vec![0.0f32; d];
        cpu::rmsnorm(&residual, &mtp.final_norm, eps, &mut next_h);
        let logits = if want_logits {
            let mut l = vec![0.0f32; self.cfg.vocab_size];
            cpu::matvec_bf16(self.output_weight, self.cfg.vocab_size, d, &next_h, &mut l);
            Some(l)
        } else {
            None
        };
        Ok((next_h, logits))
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
        self.pending_verify = None;
        self.last_target_hidden.fill(0.0);
        for st in &mut self.gdp_states {
            st.reset();
        }
        for cache in &mut self.dsa_caches {
            cache.reset();
        }
        if let Some(mtp) = &mut self.mtp {
            mtp.reset();
        }
    }

    fn step_token_inner(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        let emb = self.embed_row(token)?;
        self.step_embed_inner(&emb, want_logits)
    }

    fn step_embed_inner(&mut self, embed: &[f32], want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        if embed.len() != self.cfg.dim {
            return Err(ModelError::Format(format!("embed length {} != dim {}", embed.len(), self.cfg.dim)));
        }
        self.pending_verify = None;
        if self.mtp.is_some() && self.pos > 0 {
            let mtp_pos = self.mtp.as_ref().expect("mtp").pos;
            let prev_h = self.last_target_hidden.clone();
            let _ = self.run_mtp_step_embed_at(mtp_pos, embed, &prev_h, false)?;
            self.mtp.as_mut().expect("mtp").pos = mtp_pos + 1;
        }
        let (final_h, logits) = self.step_target_embed(embed, want_logits)?;
        self.last_target_hidden = final_h;
        Ok(logits)
    }

    fn max_verify_guesses(&self) -> usize {
        self.mtp_depth().max(7)
    }

    fn draft_mtp(
        &mut self,
        anchor_token: u32,
        num_drafts: usize,
        return_logits: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), ModelError> {
        if self.cfg.mtp.is_none() || num_drafts == 0 || self.pos == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let base_mtp_pos = self.mtp.as_ref().expect("mtp").pos;
        let room_target = self.max_seq.saturating_sub(self.pos + 1);
        let room_mtp = self.max_seq.saturating_sub(base_mtp_pos);
        let steps = num_drafts.min(self.max_verify_guesses()).min(room_target).min(room_mtp);
        if steps == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let mut cur_tok = anchor_token;
        let mut cur_h = self.last_target_hidden.clone();
        let mut drafts = Vec::with_capacity(steps);
        let mut all_logits = if return_logits { Vec::with_capacity(steps) } else { Vec::new() };
        for d in 0..steps {
            let (next_h, logits_opt) = self.run_mtp_step_at(base_mtp_pos + d, cur_tok, &cur_h, true)?;
            let logits = logits_opt.expect("want_logits=true");
            let next_tok =
                logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(0);
            drafts.push(next_tok);
            if return_logits {
                all_logits.push(logits);
            }
            cur_tok = next_tok;
            cur_h = next_h;
        }
        Ok((drafts, all_logits))
    }

    fn verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_batch requires at least one token".into()));
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "verify_batch ({} + {}) exceeds the cache of {}",
                self.pos,
                tokens.len(),
                self.max_seq
            )));
        }
        let start_pos = self.pos;
        let prev_target_hidden = self.last_target_hidden.clone();
        let mut logits_out = Vec::with_capacity(tokens.len());
        let mut target_hiddens = Vec::with_capacity(tokens.len());
        let mut gdp_snapshots = Vec::with_capacity(tokens.len().saturating_sub(1));

        for (i, &tok) in tokens.iter().enumerate() {
            let (h, logits) = self.step_target_only(tok, true)?;
            target_hiddens.push(h);
            logits_out.push(logits.expect("want_logits=true"));
            if i + 1 < tokens.len() {
                gdp_snapshots.push(self.gdp_states.clone());
            }
        }
        self.pending_verify = Some(PendingVerifyCpu {
            start_pos,
            prev_target_hidden,
            tokens: tokens.to_vec(),
            target_hiddens,
            gdp_snapshots,
        });
        Ok(logits_out)
    }

    fn commit_verified(&mut self, accepted: usize) -> Result<(), ModelError> {
        let pending = self
            .pending_verify
            .take()
            .ok_or_else(|| ModelError::Format("commit_verified called without pending verify_batch".into()))?;
        let k = pending.tokens.len().saturating_sub(1);
        if accepted > k {
            return Err(ModelError::Format(format!("commit_verified({accepted}) exceeds drafted count {k}")));
        }
        if accepted < k {
            self.gdp_states = pending.gdp_snapshots[accepted].clone();
        }
        self.pos = pending.start_pos + accepted + 1;
        self.last_target_hidden = pending.target_hiddens[accepted].clone();

        if self.mtp.is_some() {
            let base_mtp_pos = pending.start_pos.saturating_sub(1);
            let mut cur_mtp = base_mtp_pos;
            for j in 0..=accepted {
                if pending.start_pos + j == 0 {
                    continue;
                }
                let prev_h = if j == 0 { &pending.prev_target_hidden } else { &pending.target_hiddens[j - 1] };
                let _ = self.run_mtp_step_at(cur_mtp, pending.tokens[j], prev_h, false)?;
                cur_mtp += 1;
            }
            self.mtp.as_mut().expect("mtp").pos = cur_mtp;
        }
        Ok(())
    }

    fn estimate_snapshot_bytes(&self) -> usize {
        let f32_b = std::mem::size_of::<f32>();
        let gdp: usize = self
            .gdp_states
            .iter()
            .map(|st| (st.q_conv.len() + st.k_conv.len() + st.v_conv.len() + st.recurrent.len()) * f32_b)
            .sum();
        let dsa: usize = self.dsa_caches.iter().map(|c| self.pos * (2 * c.kv_stride + c.idx_dim) * f32_b).sum();
        let mtp = self.mtp.as_ref().map_or(0, |m| {
            let caches: usize = m.caches.iter().map(|c| m.pos * (2 * c.kv_stride + c.idx_dim) * f32_b).sum();
            self.last_target_hidden.len() * f32_b + caches
        });
        gdp + dsa + mtp
    }

    fn snapshot(&self) -> Result<NemoChonkSnapshot, ModelError> {
        if self.pending_verify.is_some() {
            return Err(ModelError::Format("cannot snapshot while verify_batch commit is pending".into()));
        }
        let gdp_states = self
            .gdp_states
            .iter()
            .map(|st| NemoChonkGdpSnapshot {
                q_conv: st.q_conv.clone(),
                k_conv: st.k_conv.clone(),
                v_conv: st.v_conv.clone(),
                recurrent: st.recurrent.clone(),
            })
            .collect();
        let dsa_caches = self
            .dsa_caches
            .iter()
            .map(|c| NemoChonkDsaSnapshot {
                k: NemoChonkDsaBufSnapshot::Fp32(c.k[..self.pos * c.kv_stride].to_vec()),
                v: NemoChonkDsaBufSnapshot::Fp32(c.v[..self.pos * c.kv_stride].to_vec()),
                idx_k: NemoChonkDsaBufSnapshot::Fp32(c.idx_k[..self.pos * c.idx_dim].to_vec()),
            })
            .collect();
        let mtp = self.mtp.as_ref().map(|m| NemoChonkMtpSnapshot {
            pos: m.pos,
            last_target_hidden: self.last_target_hidden.clone(),
            caches: m
                .caches
                .iter()
                .map(|c| NemoChonkDsaSnapshot {
                    k: NemoChonkDsaBufSnapshot::Fp32(c.k[..m.pos * c.kv_stride].to_vec()),
                    v: NemoChonkDsaBufSnapshot::Fp32(c.v[..m.pos * c.kv_stride].to_vec()),
                    idx_k: NemoChonkDsaBufSnapshot::Fp32(c.idx_k[..m.pos * c.idx_dim].to_vec()),
                })
                .collect(),
        });
        Ok(NemoChonkSnapshot { pos: self.pos, gdp_states, dsa_caches, mtp })
    }

    fn restore(&mut self, snap: &NemoChonkSnapshot) -> Result<(), ModelError> {
        if snap.pos > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "snapshot position {} exceeds cache of {}",
                snap.pos, self.max_seq
            )));
        }
        if snap.gdp_states.len() != self.gdp_states.len() {
            return Err(ModelError::Format(format!(
                "snapshot GDP layer count {} != {}",
                snap.gdp_states.len(),
                self.gdp_states.len()
            )));
        }
        if snap.dsa_caches.len() != self.dsa_caches.len() {
            return Err(ModelError::Format(format!(
                "snapshot DSA layer count {} != {}",
                snap.dsa_caches.len(),
                self.dsa_caches.len()
            )));
        }
        if snap.mtp.is_some() != self.mtp.is_some() {
            return Err(ModelError::Format("snapshot MTP presence does not match model".into()));
        }
        for (st, s) in self.gdp_states.iter().zip(&snap.gdp_states) {
            if st.q_conv.len() != s.q_conv.len()
                || st.k_conv.len() != s.k_conv.len()
                || st.v_conv.len() != s.v_conv.len()
                || st.recurrent.len() != s.recurrent.len()
            {
                return Err(ModelError::Format("snapshot GDP state shape mismatch".into()));
            }
        }
        let check_dsa = |caches: &[DsaCache], snaps: &[NemoChonkDsaSnapshot], pos: usize| -> Result<(), ModelError> {
            for (c, s) in caches.iter().zip(snaps) {
                let want_kv = pos * c.kv_stride;
                let want_idx = pos * c.idx_dim;
                match (&s.k, &s.v, &s.idx_k) {
                    (
                        NemoChonkDsaBufSnapshot::Fp32(k),
                        NemoChonkDsaBufSnapshot::Fp32(v),
                        NemoChonkDsaBufSnapshot::Fp32(idx_k),
                    ) if k.len() == want_kv && v.len() == want_kv && idx_k.len() == want_idx => {}
                    _ => return Err(ModelError::Format("snapshot DSA cache format or length mismatch".into())),
                }
            }
            Ok(())
        };
        check_dsa(&self.dsa_caches, &snap.dsa_caches, snap.pos)?;
        if let (Some(m), Some(ms)) = (&self.mtp, &snap.mtp) {
            if ms.pos > self.max_seq {
                return Err(ModelError::Capacity(format!(
                    "snapshot MTP position {} exceeds cache of {}",
                    ms.pos, self.max_seq
                )));
            }
            if ms.last_target_hidden.len() != self.last_target_hidden.len() || ms.caches.len() != m.caches.len() {
                return Err(ModelError::Format("snapshot MTP state shape mismatch".into()));
            }
            check_dsa(&m.caches, &ms.caches, ms.pos)?;
        }

        self.pending_verify = None;
        self.pos = snap.pos;
        for (st, s) in self.gdp_states.iter_mut().zip(&snap.gdp_states) {
            st.q_conv.copy_from_slice(&s.q_conv);
            st.k_conv.copy_from_slice(&s.k_conv);
            st.v_conv.copy_from_slice(&s.v_conv);
            st.recurrent.copy_from_slice(&s.recurrent);
        }
        let copy_dsa = |caches: &mut [DsaCache], snaps: &[NemoChonkDsaSnapshot], pos: usize| {
            for (c, s) in caches.iter_mut().zip(snaps) {
                if let (
                    NemoChonkDsaBufSnapshot::Fp32(k),
                    NemoChonkDsaBufSnapshot::Fp32(v),
                    NemoChonkDsaBufSnapshot::Fp32(idx_k),
                ) = (&s.k, &s.v, &s.idx_k)
                {
                    c.k[..pos * c.kv_stride].copy_from_slice(k);
                    c.v[..pos * c.kv_stride].copy_from_slice(v);
                    c.idx_k[..pos * c.idx_dim].copy_from_slice(idx_k);
                }
            }
        };
        copy_dsa(&mut self.dsa_caches, &snap.dsa_caches, snap.pos);
        if let (Some(m), Some(ms)) = (&mut self.mtp, &snap.mtp) {
            m.pos = ms.pos;
            self.last_target_hidden.copy_from_slice(&ms.last_target_hidden);
            copy_dsa(&mut m.caches, &ms.caches, ms.pos);
        }
        Ok(())
    }
}

impl<'a> CpuNemoChonkOps<'a> {
    fn step_target_only(&mut self, token: u32, want_logits: bool) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        let emb = self.embed_row(token)?;
        self.step_target_embed(&emb, want_logits)
    }

    fn step_target_embed(
        &mut self,
        embed: &[f32],
        want_logits: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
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

        // Broadcast `[dim]` embedding across all wide-residual streams.
        let mut streams = vec![0.0f32; num_streams * d];
        for s in 0..num_streams {
            streams[s * d..(s + 1) * d].copy_from_slice(embed);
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
        let mut final_h = vec![0.0f32; d];
        self.read_norm(&streams, &self.wide_readout, &self.final_norm, &mut tmp, &mut final_h);
        let logits = if want_logits {
            let mut l = vec![0.0f32; self.cfg.vocab_size];
            cpu::matvec_bf16(self.output_weight, self.cfg.vocab_size, d, &final_h, &mut l);
            Some(l)
        } else {
            None
        };
        Ok((final_h, logits))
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

    pub fn estimate_snapshot_bytes(&self) -> usize {
        self.ops.estimate_snapshot_bytes()
    }

    pub fn snapshot(&self) -> Result<NemoChonkSnapshot, ModelError> {
        self.ops.snapshot()
    }

    pub fn restore(&mut self, snap: &NemoChonkSnapshot) -> Result<(), ModelError> {
        self.ops.restore(snap)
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
        Ok(self.ops.prefill_batch(tokens, true)?.expect("want_last_logits=true must return logits"))
    }

    /// Prefills a non-empty prompt slice without computing unembedding logits.
    pub fn step_batch_no_logits(&mut self, tokens: &[u32]) -> Result<(), ModelError> {
        let _ = self.ops.prefill_batch(tokens, false)?;
        Ok(())
    }

    /// Prefills a multimodal prompt slice whose `image_token_id` entries are substituted with
    /// sequential `[dim]` vision embeddings from `image_embeds`, returning final logits.
    pub fn step_mixed_batch(
        &mut self,
        tokens: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<Vec<f32>, ModelError> {
        Ok(self
            .ops
            .prefill_mixed(tokens, image_token_id, image_embeds, true)?
            .expect("want_last_logits=true must return logits"))
    }

    /// Prefills a multimodal prompt slice without computing unembedding logits.
    pub fn step_mixed_batch_no_logits(
        &mut self,
        tokens: &[u32],
        image_token_id: u32,
        image_embeds: &[f32],
    ) -> Result<(), ModelError> {
        let _ = self.ops.prefill_mixed(tokens, image_token_id, image_embeds, false)?;
        Ok(())
    }

    /// Greedy generation using built-in MTP speculation when `guesses > 0` and the checkpoint
    /// carries an MTP head. Guaranteed to produce the exact same tokens as `guesses = 0`.
    pub fn generate_speculative(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        guesses: usize,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<SpecStats, ModelError> {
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
        let mut stats = SpecStats::default();
        if max_new == 0 {
            return Ok(stats);
        }

        let logits = self.step_batch(prompt)?;
        let argmax = |v: &[f32]| -> u32 {
            v.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(eos)
        };
        let mut anchor = argmax(&logits);
        on_token(anchor);
        stats.produced += 1;
        stats.sweeps += 1;
        if anchor == eos || stats.produced == max_new {
            return Ok(stats);
        }

        let use_mtp = guesses > 0 && self.ops.has_mtp();
        if !use_mtp {
            while stats.produced < max_new {
                let logits = self.step(anchor)?;
                anchor = argmax(&logits);
                on_token(anchor);
                stats.produced += 1;
                stats.sweeps += 1;
                if anchor == eos {
                    break;
                }
            }
            return Ok(stats);
        }

        let depth = guesses.min(self.ops.mtp_depth());
        while stats.produced < max_new {
            let remaining = max_new - stats.produced;
            // We always emit at least 1 token (the bonus token) per verification sweep, so we can
            // draft at most `remaining - 1` speculative tokens in addition to `anchor`.
            let want = depth.min(remaining.saturating_sub(1));
            if want == 0 {
                let logits = self.step(anchor)?;
                anchor = argmax(&logits);
                on_token(anchor);
                stats.produced += 1;
                stats.sweeps += 1;
                break;
            }
            let (drafts, _) = self.ops.draft_mtp(anchor, want, false)?;
            if drafts.is_empty() {
                let logits = self.step(anchor)?;
                anchor = argmax(&logits);
                on_token(anchor);
                stats.produced += 1;
                stats.sweeps += 1;
                if anchor == eos {
                    break;
                }
                continue;
            }

            let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
            verify_tokens.push(anchor);
            verify_tokens.extend_from_slice(&drafts);
            let verify_logits = self.ops.verify_batch(&verify_tokens)?;
            stats.sweeps += 1;
            stats.drafted += drafts.len();

            let mut accepted = 0usize;
            for (j, &d) in drafts.iter().enumerate() {
                if argmax(&verify_logits[j]) == d {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let bonus = argmax(&verify_logits[accepted]);
            stats.accepted += accepted;
            self.ops.commit_verified(accepted)?;

            let mut hit_eos = false;
            for &tok in &drafts[..accepted] {
                on_token(tok);
                stats.produced += 1;
                if tok == eos || stats.produced == max_new {
                    hit_eos = true;
                    break;
                }
            }
            if hit_eos {
                break;
            }
            on_token(bonus);
            stats.produced += 1;
            anchor = bonus;
            if bonus == eos || stats.produced == max_new {
                break;
            }
        }
        Ok(stats)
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

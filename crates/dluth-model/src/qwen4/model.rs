//! The Qwen4 text forward pass, one token at a time, in `f32`.
//!
//! The pass is written once in terms of `Qwen4Ops`, so another backend can reuse the layer
//! order and the state handling. `CpuQwen4Ops` is the reference: it keeps the embedding,
//! unembedding, MoE and PLE shard matrices as BF16 bytes and widens the attention, GDN, PLE
//! projections and mixer matrices to `f32` when the model is opened.

use crate::error::ModelError;
use crate::inkling::sample::{PresencePenalty, Sampler};
use crate::qwen4::config::{ngram_shard_shapes, read_scalar_f32, validate_weights, Qwen4Config, Qwen4WeightFormat};
use crate::qwen4::dflash2::Qwen4DFlash;
use crate::qwen4::vision::compute_rope_index;
use crate::weights::Weights;
use dluth_core::bf16_to_f32;
use dluth_kernels::vision::GridThw;
use dluth_kernels::{cpu, gdn, hyperconn, moe, ple, qsa};

/// Maximum draft tokens verified in one speculative sweep (`verify_batch` takes at most
/// `1 + MAX_DRAFT` tokens).
pub const MAX_DRAFT: usize = 8;

/// One position's hidden state, or its hyper-connection streams.
pub type Vec1 = Vec<f32>;

/// A hyper-connection mixer, widened to `f32`. The final mixer has no block.
pub struct Mixer {
    pub norm: Vec<f32>,
    pub down: Vec<f32>,
    pub up: Vec<f32>,
    pub block: Vec<f32>,
}

/// The Gated DeltaNet weights of one layer, widened to `f32`.
pub struct GdnWeights {
    pub in_qkv: Vec<f32>,
    pub in_z: Vec<f32>,
    pub in_b: Vec<f32>,
    pub in_a: Vec<f32>,
    pub conv: Vec<f32>,
    pub a_log: Vec<f32>,
    pub dt_bias: Vec<f32>,
    pub norm: Vec<f32>,
    pub out_proj: Vec<f32>,
}

/// The full-attention weights of one layer, widened to `f32`.
pub struct QsaWeights {
    pub q_proj: Vec<f32>,
    pub k_proj: Vec<f32>,
    pub v_proj: Vec<f32>,
    pub o_proj: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub index_qk_proj: Vec<f32>,
    pub index_q_norm: Vec<f32>,
    pub index_k_norm: Vec<f32>,
}

/// One PLE layer: widened projections and the raw BF16 or FP8-E4M3 shard table.
pub struct PleWeights<'w> {
    pub key_proj: Vec<f32>,
    pub value_proj: Vec<f32>,
    pub norm_key: Vec<f32>,
    pub norm_query: Vec<f32>,
    pub norm_conv: Vec<f32>,
    pub conv: Vec<f32>,
    pub shards: Vec<&'w [u8]>,
    pub rows_per_shard: usize,
    /// `None` when `shards` are BF16; `Some(scale)` when `shards` are `F8_E4M3` scaled by `scale`.
    pub fp8_scale: Option<f32>,
    pub multipliers: Vec<i64>,
    pub offsets: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
}

/// One routed expert stored in ModelOpt NVFP4 (`U8` codes, `F8_E4M3` block-16 scales, `f32` global scale).
#[derive(Clone, Copy)]
pub struct Nvfp4Expert<'w> {
    pub gate_codes: &'w [u8],
    pub gate_scales: &'w [u8],
    pub gate_scale2: f32,
    pub up_codes: &'w [u8],
    pub up_scales: &'w [u8],
    pub up_scale2: f32,
    pub down_codes: &'w [u8],
    pub down_scales: &'w [u8],
    pub down_scale2: f32,
}

/// Routed expert storage: stacked BF16 tensors or unfused ModelOpt NVFP4 tensors.
pub enum RoutedExperts<'w> {
    Bf16 { gate_up: &'w [u8], down: &'w [u8] },
    Nvfp4(Vec<Nvfp4Expert<'w>>),
}

/// The mixture-of-experts weights of one layer, kept as stored checkpoint bytes.
pub struct Moe<'w> {
    pub gate: &'w [u8],
    pub routed: RoutedExperts<'w>,
    pub shared_gate: &'w [u8],
    pub shared_up: &'w [u8],
    pub shared_down: &'w [u8],
    pub shared_expert_gate: &'w [u8],
}

/// Which attention a layer uses, with its weights.
pub enum Attention {
    Linear(GdnWeights),
    Full(QsaWeights),
}

/// One layer, in the order the token meets it.
pub struct Layer<'w> {
    pub attention: Attention,
    pub ple: Option<PleWeights<'w>>,
    pub attn_mixer: Mixer,
    pub mlp_mixer: Mixer,
    pub moe: Moe<'w>,
}

/// The built-in Multi-Token Prediction (MTP) head: pre-fusion norms and linear projections,
/// one full-attention BF16-MoE layer, and its final hyper-connection mixer.
pub struct MtpWeights<'w> {
    pub pre_fc_norm_embedding: Vec<f32>,
    pub pre_fc_norm_hidden: Vec<f32>,
    pub fc_embedding: Vec<f32>,
    pub fc_hidden: Vec<f32>,
    pub layer: Layer<'w>,
    pub final_mixer: Mixer,
}

/// Vocabulary outputs of a speculative verify batch: either full `[batch, vocab_size]`
/// scores or per-row deterministic top-`k` `(token_id, logit)` pairs ordered descending by
/// logit with ties broken by lowest token id.
#[derive(Clone, Debug)]
pub enum VerifyLogits {
    /// `[batch, vocab_size]`, row-major.
    Full(Vec<f32>),
    /// `[batch, k]` `(token_id, logit)` pairs, row-major.
    TopK { k: usize, pairs: Vec<(u32, f32)> },
}

/// Output of a speculative verify batch: vocabulary scores (full or top-`k`), pre-final-mixer
/// streams for every token in the verified batch, and optional concatenated tapped target
/// hidden states for a DFlash2 drafter.
pub struct VerifyBatch<S, T = Vec<f32>> {
    pub logits: VerifyLogits,
    /// One `[hc_count, hidden]` stream state per token in the batch.
    pub streams: Vec<S>,
    /// Optional `[batch, tap_layers.len() * hidden]` tapped features when a DFlash2 drafter is attached.
    pub tapped: Option<T>,
}

/// Return type of `Qwen4Ops::verify_batch`.
pub type VerifyBatchResult<S, T> = Option<Result<VerifyBatch<S, T>, ModelError>>;

/// Return type of `Qwen4Ops::step_one`.
pub type StepOneResult<V, S, T> = Option<Result<(V, S, Option<T>), ModelError>>;

/// Optional MTP state passed into `Qwen4Ops::feed_batch` so the backend can advance the MTP
/// KV cache in batch alongside the main trunk.
pub struct MtpFeed<'a, 'w, P, S> {
    pub weights: &'a MtpWeights<'w>,
    pub pass: &'a mut P,
    pub prev_streams: Option<&'a S>,
    pub pos: usize,
}

/// Return type of `Qwen4Ops::feed_batch`.
pub type FeedBatchResult<V, S> = Option<Result<(V, S), ModelError>>;

/// One sequence slot's inputs and mutable layer passes for a batched multi-slot decode step.
pub struct SlotStep<'a, P> {
    pub passes: &'a mut [P],
    /// Up to `ngram_size` tokens ending with `token` (the PLE window for this position).
    pub window: &'a [u32],
    pub token: u32,
    /// Sequence position being written (`cached` before this step).
    pub pos: usize,
    /// Effective scalar RoPE position (`pos + rope_delta`) for this text decode token.
    pub rope_pos: usize,
}

/// Return type of `Qwen4Ops::step_batch_slots`: one `(last_hidden, post_layer_streams)` per slot.
pub type StepBatchSlotsResult<V, S> = Option<Result<Vec<(V, S)>, ModelError>>;

/// Per-slot output mode requested from `Qwen4Ops::lm_head_batch`.
pub enum LmHeadReq<'a> {
    /// Greedy argmax token id computed on device.
    Argmax,
    /// Deterministic top-`k` `(token_id, adjusted_score)` pairs after applying optional presence penalty.
    TopK { k: usize, presence: Option<PresencePenalty<'a>> },
    /// Full `[vocab_size]` vocabulary scores.
    Full,
}

/// Per-slot output returned by `Qwen4Ops::lm_head_batch`.
pub enum LmHeadOut {
    Argmax(u32),
    TopK(Vec<(u32, f32)>),
    Full(Vec<f32>),
}

/// Return type of `Qwen4Ops::lm_head_batch`.
pub type LmHeadBatchResult = Option<Result<Vec<LmHeadOut>, ModelError>>;

type DraftProposer<'a> = &'a mut dyn FnMut(&[u32], usize) -> Vec<u32>;

enum TokenPicker<'a> {
    Closure(&'a mut dyn FnMut(&[f32]) -> u32),
    Sampler(&'a mut Sampler),
}

impl TokenPicker<'_> {
    fn top_k(&self) -> usize {
        match self {
            TokenPicker::Closure(_) => 0,
            TokenPicker::Sampler(s) => s.penalized_top_k().unwrap_or(0),
        }
    }

    fn presence(&self) -> Option<PresencePenalty<'_>> {
        match self {
            TokenPicker::Closure(_) => None,
            TokenPicker::Sampler(s) => s.presence_penalty_state(),
        }
    }

    fn pick_single<O: Qwen4Ops>(&mut self, model: &mut Qwen4<'_, O>) -> Result<u32, ModelError> {
        match self {
            TokenPicker::Closure(f) => Ok(f(&model.logits()?)),
            TokenPicker::Sampler(s) => model.sample_next(s),
        }
    }

    fn pick_verify(&mut self, logits: &VerifyLogits, row: usize, vocab: usize) -> u32 {
        match (self, logits) {
            (TokenPicker::Closure(f), VerifyLogits::Full(scores)) => f(&scores[row * vocab..(row + 1) * vocab]),
            (TokenPicker::Sampler(s), VerifyLogits::Full(scores)) => s.pick(&scores[row * vocab..(row + 1) * vocab]),
            (TokenPicker::Sampler(s), VerifyLogits::TopK { k, pairs }) => {
                s.pick_from_adjusted_top(&pairs[row * *k..(row + 1) * *k])
            }
            (TokenPicker::Closure(_), VerifyLogits::TopK { .. }) => {
                unreachable!("closure picker requests top_k == 0 so backends return VerifyLogits::Full")
            }
        }
    }
}

/// Counts from one speculative generation run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4DraftStats {
    /// Forward sweeps through the main model (single-token or verify batches).
    pub sweeps: usize,
    /// Draft tokens proposed and checked in verify sweeps.
    pub drafted: usize,
    /// Draft tokens accepted by the main model.
    pub accepted: usize,
}

/// Output of one speculative verify sweep on slot 0 (`step_drafted_sweep_slot0`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Qwen4SweepStep {
    /// One or more sampled tokens emitted during this sweep. Every token except the last
    /// has already been fed into slot 0; the last token is the pending next decode input.
    pub tokens: Vec<u32>,
    pub stats: Qwen4DraftStats,
}

/// Everything one layer remembers between tokens on the CPU.
pub struct Pass {
    gdn: Option<gdn::State>,
    qsa: Option<qsa::Decode>,
    ple: Option<ple::ConvState>,
}

/// Saved CPU QSA cache state: cursor length plus optional full KV/indexer copy.
struct CpuQsaSnapshot {
    len: usize,
    kv: Option<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

/// Saved CPU layer state at a turn boundary.
pub struct CpuPassSnapshot {
    gdn_conv: Option<Vec<f32>>,
    gdn_recurrent: Option<Vec<f32>>,
    qsa: Option<CpuQsaSnapshot>,
    ple_conv: Option<Vec<f32>>,
}

fn try_clone_f32(slice: &[f32], what: &str) -> Result<Vec<f32>, ModelError> {
    let mut out = Vec::new();
    out.try_reserve_exact(slice.len())
        .map_err(|_| ModelError::Capacity(format!("not enough memory for {what} ({} bytes)", slice.len() * 4)))?;
    out.extend_from_slice(slice);
    Ok(out)
}

/// The operations a Qwen4 forward pass is made of, on values that live wherever the
/// implementation keeps them.
///
/// The forward pass is written once in terms of these operations. The CPU implementation,
/// `CpuQwen4Ops`, is the reference: its operations are the `dluth-kernels` functions. A
/// device implementation may keep its values on the device and compute there. It is correct
/// if each operation gives what `CpuQwen4Ops` gives, and it must pass the same golden checks.
pub trait Qwen4Ops {
    /// One position's hidden state.
    type V: Clone;
    /// One position's `hc_count` streams, `[hc_count, hidden]`.
    type Streams: Clone;
    /// What one layer remembers between tokens.
    type Pass;
    /// Saved mutable state of one layer at a turn boundary.
    type Snapshot;
    /// Concatenated tapped target hidden states (`[count, num_taps * hidden]`) for DFlash2.
    type Tapped;

    /// Memory for one layer's application, empty, with room for `max_seq` positions.
    fn new_pass(&mut self, cfg: &Qwen4Config, layer: usize, max_seq: usize) -> Result<Self::Pass, ModelError>;
    /// Memory for a standalone full-attention layer (such as the MTP head), with no GDN or PLE.
    fn new_full_pass(&mut self, cfg: &Qwen4Config, max_seq: usize) -> Result<Self::Pass, ModelError>;
    /// Forgets every token.
    fn reset_pass(&mut self, pass: &mut Self::Pass) -> Result<(), ModelError>;
    /// Captures one layer's lightweight mutable state (GDN/conv1d/PLE/QSA cursor) for
    /// intra-step rollback within a single conversation.
    fn snapshot_pass(&mut self, cfg: &Qwen4Config, pass: &Self::Pass) -> Result<Self::Snapshot, ModelError>;
    /// Captures one layer's full self-contained state (including active QSA KV pages and
    /// indexer keys) so a saved conversation can be restored after another sequence overwrites
    /// live KV caches.
    fn snapshot_pass_full(&mut self, cfg: &Qwen4Config, pass: &Self::Pass) -> Result<Self::Snapshot, ModelError>;
    /// Host memory, in bytes, held by one saved layer snapshot.
    fn snapshot_bytes(snapshot: &Self::Snapshot) -> usize;
    /// Restores one layer's mutable state from a saved snapshot.
    fn restore_pass(
        &mut self,
        cfg: &Qwen4Config,
        pass: &mut Self::Pass,
        snapshot: &Self::Snapshot,
    ) -> Result<(), ModelError>;
    /// Captures one position's streams into host floats for a turn-boundary snapshot so
    /// snapshots hold no live device buffers.
    fn snapshot_streams(&mut self, streams: &Self::Streams) -> Result<Vec<f32>, ModelError>;
    /// Uploads host floats captured by `snapshot_streams` back into a backend stream value.
    fn restore_streams(&mut self, data: &[f32]) -> Result<Self::Streams, ModelError>;

    /// Packs one token's tapped attention-stage inputs (`num_taps` vectors of `hidden`) into
    /// a single `Tapped` row.
    fn pack_tapped(&mut self, taps: &[Self::V]) -> Result<Self::Tapped, ModelError>;

    /// Concatenates `rows` single-token `Tapped` buffers into a `[rows.len(), tap_width]` batch.
    fn concat_tapped(&mut self, rows: &[Self::Tapped]) -> Result<Self::Tapped, ModelError>;

    /// Optional batched forward pass for `tokens.len() > 1` starting at `pos`. `history` holds
    /// the up to `ngram_size - 1` tokens immediately preceding `tokens[0]`. When `mtp` is
    /// `Some(...)`, the backend also advances the MTP KV cache. When `dflash` is `Some(...)`,
    /// the backend captures `dflash.tap_layers()` over chunks overlapping the trailing sliding
    /// window and ingests them directly into the drafter. Returns `Some(Ok((last, last_streams)))`
    /// when handled in batch, or `None` to fall back to single-token `advance`.
    #[allow(clippy::too_many_arguments)]
    fn feed_batch<'d>(
        &mut self,
        _cfg: &Qwen4Config,
        _embed: &[u8],
        _layers: &[Layer<'_>],
        _final_mixer: &Mixer,
        _passes: &mut [Self::Pass],
        _history: &[u32],
        _tokens: &[u32],
        _pos: usize,
        _mtp: Option<MtpFeed<'_, '_, Self::Pass, Self::Streams>>,
        _dflash: Option<&mut (dyn Qwen4DFlash<Self::Tapped> + 'd)>,
    ) -> FeedBatchResult<Self::V, Self::Streams> {
        None
    }

    /// Optional batched multimodal forward pass for `tokens.len() > 1` starting at `pos`.
    /// `pos_thw` holds all `pos + tokens.len()` 3D `[t, h, w]` mRoPE coordinates for the
    /// sequence so far; `image_embeds` and `video_embeds` hold flattened `[count, hidden]`
    /// visual embeddings matching the placeholder tokens in `tokens`. Returns `None` to fall
    /// back to the token-by-token multimodal loop.
    #[allow(clippy::too_many_arguments)]
    fn feed_multimodal_batch<'d>(
        &mut self,
        _cfg: &Qwen4Config,
        _embed: &[u8],
        _layers: &[Layer<'_>],
        _final_mixer: &Mixer,
        _passes: &mut [Self::Pass],
        _history: &[u32],
        _tokens: &[u32],
        _pos: usize,
        _pos_thw: &[[u32; 3]],
        _image_embeds: &[f32],
        _video_embeds: &[f32],
        _mtp: Option<MtpFeed<'_, '_, Self::Pass, Self::Streams>>,
        _dflash: Option<&mut (dyn Qwen4DFlash<Self::Tapped> + 'd)>,
    ) -> FeedBatchResult<Self::V, Self::Streams> {
        None
    }

    /// Optional batched single-token decode across multiple independent sequence slots in one
    /// weight sweep. Each entry in `steps` is a distinct sequence at its own `pos` and
    /// `rope_pos` (guaranteed uniform scalar text RoPE, no non-uniform 3D mRoPE). Returns
    /// `None` to fall back to stepping each slot sequentially (the CPU oracle path).
    fn step_batch_slots(
        &mut self,
        _cfg: &Qwen4Config,
        _embed: &[u8],
        _layers: &[Layer<'_>],
        _final_mixer: &Mixer,
        _steps: &mut [SlotStep<'_, Self::Pass>],
    ) -> StepBatchSlotsResult<Self::V, Self::Streams> {
        None
    }

    /// Optional single-token forward pass through every layer and `final_mixer` at `pos`
    /// with scalar RoPE coordinate `rope_pos` (`pos + rope_delta`), returning
    /// `(last_hidden, post_layer_streams, optional_tapped)`. Backends may override this to
    /// capture and replay the full decode pass as a CUDA graph.
    #[allow(clippy::too_many_arguments)]
    fn step_one(
        &mut self,
        _cfg: &Qwen4Config,
        _embed: &[u8],
        _layers: &[Layer<'_>],
        _final_mixer: &Mixer,
        _passes: &mut [Self::Pass],
        _history: &[u32],
        _token: u32,
        _pos: usize,
        _rope_pos: usize,
        _tap_layers: &[usize],
    ) -> StepOneResult<Self::V, Self::Streams, Self::Tapped> {
        None
    }

    /// Optional batched speculative verification for `2 <= tokens.len() <= MAX_DRAFT + 1`
    /// starting at `pos` with scalar RoPE coordinate `rope_pos` (`pos + rope_delta`).
    /// Computes logits (or per-row top-`top_k` `(id, adjusted_score)` pairs when `top_k > 0`
    /// and supported by the backend, applying `presence` row by row across `tokens[1..=row]`),
    /// pre-final-mixer streams, and optional tapped target features for every token while
    /// retaining per-token checkpoints so `commit_verify(keep)` can keep the first `keep`
    /// (`1..=tokens.len()`) tokens and roll back the rest.
    #[allow(clippy::too_many_arguments)]
    fn verify_batch(
        &mut self,
        _cfg: &Qwen4Config,
        _embed: &[u8],
        _unembed: &[u8],
        _layers: &[Layer<'_>],
        _final_mixer: &Mixer,
        _passes: &mut [Self::Pass],
        _history: &[u32],
        _tokens: &[u32],
        _pos: usize,
        _rope_pos: usize,
        _tap_layers: &[usize],
        _top_k: usize,
        _presence: Option<PresencePenalty<'_>>,
    ) -> VerifyBatchResult<Self::Streams, Self::Tapped> {
        None
    }

    /// Commits the first `keep` (`1..=batch`) tokens of the preceding `verify_batch`, rolling
    /// back mutable layer state for any rejected tail tokens.
    fn commit_verify(
        &mut self,
        _cfg: &Qwen4Config,
        _passes: &mut [Self::Pass],
        _keep: usize,
    ) -> Result<(), ModelError> {
        Ok(())
    }

    /// Fuses the previous position's `streams` and `token`'s embedding into the initial
    /// `hc_count` streams for the MTP layer.
    fn mtp_fuse(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        streams: &Self::Streams,
        token: u32,
    ) -> Result<Self::Streams, ModelError>;

    /// Advances the MTP layer by one token at `pos`, returning its post-layer streams.
    #[allow(clippy::too_many_arguments)]
    fn mtp_step_one(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut Self::Pass,
        streams: &Self::Streams,
        token: u32,
        pos: usize,
    ) -> Result<Self::Streams, ModelError> {
        let mut s = self.mtp_fuse(cfg, embed, w, streams, token)?;
        let x = self.hc_mix(cfg, &w.layer.attn_mixer, &s)?;
        let y = match &w.layer.attention {
            Attention::Full(qsa) => self.full_attention_step(cfg, qsa, pass, &x, pos)?,
            Attention::Linear(_) => return Err(ModelError::Unsupported("MTP layer must use full attention".into())),
        };
        s = self.hc_inject(cfg, &w.layer.attn_mixer, &s, &y)?;
        let x = self.hc_mix(cfg, &w.layer.mlp_mixer, &s)?;
        let y = self.moe_step(cfg, &w.layer.moe, &x)?;
        self.hc_inject(cfg, &w.layer.mlp_mixer, &s, &y)
    }

    /// Like `mtp_step_one`, rotating the MTP full-attention layer with 3D mRoPE coordinates
    /// `pos_thw[0..=pos]`.
    #[allow(clippy::too_many_arguments)]
    fn mtp_step_one_mrope(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut Self::Pass,
        streams: &Self::Streams,
        token: u32,
        pos: usize,
        pos_thw: &[[u32; 3]],
    ) -> Result<Self::Streams, ModelError> {
        let mut s = self.mtp_fuse(cfg, embed, w, streams, token)?;
        let x = self.hc_mix(cfg, &w.layer.attn_mixer, &s)?;
        let y = match &w.layer.attention {
            Attention::Full(qsa) => self.full_attention_step_mrope(cfg, qsa, pass, &x, pos, pos_thw)?,
            Attention::Linear(_) => return Err(ModelError::Unsupported("MTP layer must use full attention".into())),
        };
        s = self.hc_inject(cfg, &w.layer.attn_mixer, &s, &y)?;
        let x = self.hc_mix(cfg, &w.layer.mlp_mixer, &s)?;
        let y = self.moe_step(cfg, &w.layer.moe, &x)?;
        self.hc_inject(cfg, &w.layer.mlp_mixer, &s, &y)
    }

    /// Advances the MTP KV cache over `tokens.len()` `(streams[i], tokens[i])` pairs starting
    /// at `pos` and returns the post-layer streams of the final token (without running `lm_head`).
    #[allow(clippy::too_many_arguments)]
    fn mtp_catchup_and_step(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut Self::Pass,
        streams: &[Self::Streams],
        tokens: &[u32],
        pos: usize,
    ) -> Result<Self::Streams, ModelError> {
        let mut last = None;
        for (i, (s, &tok)) in streams.iter().zip(tokens).enumerate() {
            last = Some(self.mtp_step_one(cfg, embed, w, pass, s, tok, pos + i)?);
        }
        last.ok_or_else(|| ModelError::Capacity("mtp_catchup_and_step requires at least one token".into()))
    }

    /// Advances the MTP KV cache over `tokens.len()` accepted `(streams[i], tokens[i])` pairs
    /// starting at `pos` without computing `lm_head`. Backends may override this to batch the
    /// single MTP layer.
    #[allow(clippy::too_many_arguments)]
    fn mtp_catchup_batch(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut Self::Pass,
        streams: &[Self::Streams],
        tokens: &[u32],
        pos: usize,
    ) -> Result<(), ModelError> {
        for (i, (s, &tok)) in streams.iter().zip(tokens).enumerate() {
            let _ = self.mtp_step_one(cfg, embed, w, pass, s, tok, pos + i)?;
        }
        Ok(())
    }

    /// Optional shifted-RoPE MTP single step at `(pos, rope_pos)`. Returns `None` when the
    /// backend does not accelerate shifted scalar RoPE (falling back to `mtp_step_one_mrope`).
    #[allow(clippy::too_many_arguments)]
    fn mtp_step_one_shifted(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut Self::Pass,
        streams: &Self::Streams,
        token: u32,
        pos: usize,
        rope_pos: usize,
    ) -> Option<Result<Self::Streams, ModelError>> {
        if rope_pos == pos {
            Some(self.mtp_step_one(cfg, embed, w, pass, streams, token, pos))
        } else {
            None
        }
    }

    /// Optional shifted-RoPE batched MTP catchup + step at `(pos, rope_pos)`.
    #[allow(clippy::too_many_arguments)]
    fn mtp_catchup_and_step_shifted(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut Self::Pass,
        streams: &[Self::Streams],
        tokens: &[u32],
        pos: usize,
        rope_pos: usize,
    ) -> Option<Result<Self::Streams, ModelError>> {
        if rope_pos == pos {
            Some(self.mtp_catchup_and_step(cfg, embed, w, pass, streams, tokens, pos))
        } else {
            None
        }
    }

    /// Optional shifted-RoPE batched MTP catchup at `(pos, rope_pos)`.
    #[allow(clippy::too_many_arguments)]
    fn mtp_catchup_batch_shifted(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut Self::Pass,
        streams: &[Self::Streams],
        tokens: &[u32],
        pos: usize,
        rope_pos: usize,
    ) -> Option<Result<(), ModelError>> {
        if rope_pos == pos {
            Some(self.mtp_catchup_batch(cfg, embed, w, pass, streams, tokens, pos))
        } else {
            None
        }
    }

    /// The token's embedding row, copied into every stream.
    fn embed(&mut self, table: &[u8], token: u32, cfg: &Qwen4Config) -> Result<Self::Streams, ModelError>;
    /// Broadcasts an already-computed `[hidden_size]` embedding vector (such as a vision
    /// encoder output) into every stream.
    fn embed_vector(&mut self, embedding: &[f32], cfg: &Qwen4Config) -> Result<Self::Streams, ModelError> {
        let _ = (embedding, cfg);
        Err(ModelError::Unsupported("this backend does not implement multimodal embedding injection".into()))
    }
    /// Adds the PLE layer's contribution to the streams. `window` ends at the current token.
    fn ple_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights,
        pass: &mut Self::Pass,
        window: &[u32],
        streams: &mut Self::Streams,
    ) -> Result<(), ModelError>;
    /// The sublayer input blended from the streams.
    fn hc_mix(&mut self, cfg: &Qwen4Config, mixer: &Mixer, streams: &Self::Streams) -> Result<Self::V, ModelError>;
    /// Writes a sublayer output back into every stream.
    fn hc_inject(
        &mut self,
        cfg: &Qwen4Config,
        mixer: &Mixer,
        streams: &Self::Streams,
        y: &Self::V,
    ) -> Result<Self::Streams, ModelError>;
    /// One Gated DeltaNet layer, one token.
    fn linear_attention_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        pass: &mut Self::Pass,
        x: &Self::V,
    ) -> Result<Self::V, ModelError>;
    /// One full-attention layer, one token at `pos`.
    fn full_attention_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &QsaWeights,
        pass: &mut Self::Pass,
        x: &Self::V,
        pos: usize,
    ) -> Result<Self::V, ModelError>;
    /// One full-attention layer, one token at `pos`, using 3D interleaved mRoPE coordinates
    /// `pos_thw[0..=pos]`.
    #[allow(clippy::too_many_arguments)]
    fn full_attention_step_mrope(
        &mut self,
        cfg: &Qwen4Config,
        w: &QsaWeights,
        pass: &mut Self::Pass,
        x: &Self::V,
        pos: usize,
        pos_thw: &[[u32; 3]],
    ) -> Result<Self::V, ModelError> {
        let _ = (cfg, w, pass, x, pos, pos_thw);
        Err(ModelError::Unsupported("this backend does not implement 3D mRoPE full attention".into()))
    }
    /// The router, the chosen experts and the gated shared expert.
    fn moe_step(&mut self, cfg: &Qwen4Config, w: &Moe, x: &Self::V) -> Result<Self::V, ModelError>;
    /// Collapses the streams with the final mixer.
    fn final_mix(&mut self, cfg: &Qwen4Config, mixer: &Mixer, streams: &Self::Streams) -> Result<Self::V, ModelError>;
    /// Scores every token of the vocabulary.
    fn lm_head(&mut self, cfg: &Qwen4Config, unembed: &[u8], x: &Self::V) -> Result<Vec<f32>, ModelError>;
    /// Returns the greedy argmax token id from `lm_head` without transferring the full vocabulary
    /// logits when the backend supports device-side argmax.
    fn lm_head_argmax(&mut self, cfg: &Qwen4Config, unembed: &[u8], x: &Self::V) -> Result<u32, ModelError> {
        Ok(argmax(&self.lm_head(cfg, unembed, x)?))
    }
    /// Returns the deterministic top-`k` `(token_id, adjusted_score)` pairs (descending by
    /// adjusted score, lower token id breaking ties) without transferring the full vocabulary
    /// logits when the backend accelerates top-`k` extraction for `k`, subtracting
    /// `presence.penalty` for tokens set in `presence.seen_bits` before ranking. Returns
    /// `Ok(None)` to fall back to `lm_head`.
    fn lm_head_topk(
        &mut self,
        _cfg: &Qwen4Config,
        _unembed: &[u8],
        _x: &Self::V,
        _k: usize,
        _presence: Option<PresencePenalty<'_>>,
    ) -> Result<Option<Vec<(u32, f32)>>, ModelError> {
        Ok(None)
    }
    /// Optional batched `lm_head` across multiple slots' final hidden states (`xs.len() >= 2`),
    /// sharing one read of the unembedding matrix across every active slot regardless of
    /// whether each slot requests `Argmax`, `TopK`, or `Full` vocabulary logits. Returns `None`
    /// to fall back to per-slot `lm_head_*` calls.
    fn lm_head_batch(
        &mut self,
        _cfg: &Qwen4Config,
        _unembed: &[u8],
        _xs: &[&Self::V],
        _requests: &[LmHeadReq<'_>],
    ) -> LmHeadBatchResult {
        None
    }
}

/// The operations on the CPU, in `f32`.
pub struct CpuQwen4Ops;

/// A zeroed buffer of `len` floats, or a refusal when that much memory cannot be reserved.
fn try_vec(len: usize, what: &str) -> Result<Vec<f32>, ModelError> {
    let refusal = || ModelError::Capacity(format!("cannot reserve {len} values for the {what}"));
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| refusal())?;
    v.resize(len, 0.0);
    Ok(v)
}

/// The product of `values`, refused when it overflows.
fn checked(values: &[usize], what: &str) -> Result<usize, ModelError> {
    values
        .iter()
        .try_fold(1usize, |acc, &v| acc.checked_mul(v))
        .ok_or_else(|| ModelError::Capacity(format!("the {what} does not fit in memory")))
}

/// Refuses PLE hash metadata that would index outside the shard table.
fn check_ple_metadata(
    layer: usize,
    heads: usize,
    ngram_size: usize,
    rows: usize,
    multipliers: &[i64],
    offsets: &[i64],
    vocab_sizes: &[i64],
) -> Result<(), ModelError> {
    if multipliers.len() != ngram_size || offsets.len() != heads || vocab_sizes.len() != heads {
        return Err(ModelError::Format(format!(
            "layer {layer}: PLE metadata has {} multipliers and {} offsets for {heads} heads of {ngram_size}-grams",
            multipliers.len(),
            offsets.len()
        )));
    }
    for (h, (&offset, &vocab)) in offsets.iter().zip(vocab_sizes).enumerate() {
        let end = offset.checked_add(vocab);
        if vocab <= 0 || offset < 0 || end.is_none_or(|e| e as usize > rows) {
            return Err(ModelError::Format(format!(
                "layer {layer}: PLE head {h} covers {vocab} entries from row {offset} of {rows}"
            )));
        }
    }
    Ok(())
}

fn widen(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    Ok(w.bytes(name)?.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect())
}

fn i64_values(bytes: &[u8]) -> Vec<i64> {
    bytes.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c)).collect()
}

fn mixer(w: &Weights, prefix: &str, with_block: bool) -> Result<Mixer, ModelError> {
    Ok(Mixer {
        norm: widen(w, &format!("{prefix}.hc_norm.weight"))?,
        down: widen(w, &format!("{prefix}.input_mix_weight_down.weight"))?,
        up: widen(w, &format!("{prefix}.input_mix_weight_up.weight"))?,
        block: if with_block { widen(w, &format!("{prefix}.block_inject_weight.weight"))? } else { Vec::new() },
    })
}

fn gdn_dims(cfg: &Qwen4Config) -> gdn::Dims {
    gdn::Dims {
        hidden: cfg.hidden_size,
        heads_k: cfg.linear_num_key_heads,
        heads_v: cfg.linear_num_value_heads,
        k_dim: cfg.linear_key_head_dim,
        v_dim: cfg.linear_value_head_dim,
        kernel: cfg.linear_conv_kernel_dim,
    }
}

fn qsa_config(cfg: &Qwen4Config) -> qsa::Config {
    qsa::Config {
        hidden: cfg.hidden_size,
        heads: cfg.num_attention_heads,
        kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rotary_dim: (cfg.head_dim as f32 * cfg.partial_rotary_factor) as usize,
        theta: cfg.rope_theta,
        indexer_heads: cfg.indexer_n_heads,
        indexer_head_dim: cfg.indexer_head_dim,
        budget: cfg.indexer_budget,
        compress_ratio: cfg.indexer_compress_ratio,
        eps: cfg.rms_norm_eps,
    }
}

impl Qwen4Ops for CpuQwen4Ops {
    type V = Vec1;
    type Streams = Vec1;
    type Pass = Pass;
    type Snapshot = CpuPassSnapshot;
    type Tapped = Vec<f32>;

    fn pack_tapped(&mut self, taps: &[Vec1]) -> Result<Vec<f32>, ModelError> {
        let total: usize = taps.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for v in taps {
            out.extend_from_slice(v);
        }
        Ok(out)
    }

    fn concat_tapped(&mut self, rows: &[Vec<f32>]) -> Result<Vec<f32>, ModelError> {
        let total: usize = rows.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for r in rows {
            out.extend_from_slice(r);
        }
        Ok(out)
    }

    fn new_pass(&mut self, cfg: &Qwen4Config, layer: usize, max_seq: usize) -> Result<Pass, ModelError> {
        let mut pass = Pass { gdn: None, qsa: None, ple: None };
        if cfg.is_full(layer) {
            let c = qsa_config(cfg);
            let kv_width = checked(&[c.kv_heads, c.head_dim], "QSA key width")?;
            pass.qsa = Some(qsa::Decode {
                k: try_vec(checked(&[max_seq, kv_width], "QSA keys")?, "QSA keys")?,
                v: try_vec(checked(&[max_seq, kv_width], "QSA values")?, "QSA values")?,
                idx_k: try_vec(checked(&[max_seq, c.indexer_head_dim], "indexer keys")?, "indexer keys")?,
                len: 0,
            });
        } else {
            let d = gdn_dims(cfg);
            pass.gdn = Some(gdn::State {
                conv: try_vec(checked(&[d.conv_dim(), d.kernel - 1], "convolution history")?, "convolution history")?,
                recurrent: try_vec(checked(&[d.heads_v, d.k_dim, d.v_dim], "recurrent state")?, "recurrent state")?,
            });
        }
        if cfg.ple_layer_index(layer).is_some() {
            let channels = cfg.hc_count * cfg.hidden_size;
            let window = checked(&[channels, cfg.ple_conv_kernel_size - 1, cfg.ngram_size], "PLE convolution history")?;
            pass.ple = Some(ple::ConvState { state: try_vec(window, "PLE convolution history")? });
        }
        Ok(pass)
    }

    fn new_full_pass(&mut self, cfg: &Qwen4Config, max_seq: usize) -> Result<Pass, ModelError> {
        let c = qsa_config(cfg);
        let kv_width = checked(&[c.kv_heads, c.head_dim], "QSA key width")?;
        Ok(Pass {
            gdn: None,
            qsa: Some(qsa::Decode {
                k: try_vec(checked(&[max_seq, kv_width], "QSA keys")?, "QSA keys")?,
                v: try_vec(checked(&[max_seq, kv_width], "QSA values")?, "QSA values")?,
                idx_k: try_vec(checked(&[max_seq, c.indexer_head_dim], "indexer keys")?, "indexer keys")?,
                len: 0,
            }),
            ple: None,
        })
    }

    fn mtp_fuse(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        streams: &Vec1,
        token: u32,
    ) -> Result<Vec1, ModelError> {
        let h = cfg.hidden_size;
        let start = token as usize * h * 2;
        let row = embed.get(start..start + h * 2).ok_or_else(|| {
            ModelError::Capacity(format!(
                "token {token} is outside the embedding table of {} rows",
                embed.len() / (h * 2)
            ))
        })?;
        let emb: Vec<f32> = row.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect();
        let mut out = vec![0.0f32; cfg.hc_count * h];
        hyperconn::mtp_fuse(
            streams,
            &emb,
            &w.pre_fc_norm_hidden,
            &w.pre_fc_norm_embedding,
            &w.fc_hidden,
            &w.fc_embedding,
            cfg.hc_count,
            h,
            cfg.rms_norm_eps,
            &mut out,
        );
        Ok(out)
    }

    fn reset_pass(&mut self, pass: &mut Pass) -> Result<(), ModelError> {
        if let Some(g) = &mut pass.gdn {
            g.conv.fill(0.0);
            g.recurrent.fill(0.0);
        }
        if let Some(q) = &mut pass.qsa {
            q.k.fill(0.0);
            q.v.fill(0.0);
            q.idx_k.fill(0.0);
            q.len = 0;
        }
        if let Some(p) = &mut pass.ple {
            p.state.fill(0.0);
        }
        Ok(())
    }

    fn snapshot_pass(&mut self, _cfg: &Qwen4Config, pass: &Pass) -> Result<CpuPassSnapshot, ModelError> {
        Ok(CpuPassSnapshot {
            gdn_conv: pass.gdn.as_ref().map(|g| try_clone_f32(&g.conv, "GDN conv snapshot")).transpose()?,
            gdn_recurrent: pass
                .gdn
                .as_ref()
                .map(|g| try_clone_f32(&g.recurrent, "GDN recurrent snapshot"))
                .transpose()?,
            qsa: pass.qsa.as_ref().map(|q| CpuQsaSnapshot { len: q.len, kv: None }),
            ple_conv: pass.ple.as_ref().map(|p| try_clone_f32(&p.state, "PLE conv snapshot")).transpose()?,
        })
    }

    fn snapshot_pass_full(&mut self, cfg: &Qwen4Config, pass: &Pass) -> Result<CpuPassSnapshot, ModelError> {
        let qsa = match pass.qsa.as_ref() {
            Some(q) => {
                let c = qsa_config(cfg);
                let kv_elems = q.len * c.kv_heads * c.head_dim;
                let idx_elems = q.len * c.indexer_head_dim;
                let k = try_clone_f32(&q.k[..kv_elems], "QSA K snapshot")?;
                let v = try_clone_f32(&q.v[..kv_elems], "QSA V snapshot")?;
                let idx_k = try_clone_f32(&q.idx_k[..idx_elems], "QSA indexer snapshot")?;
                Some(CpuQsaSnapshot { len: q.len, kv: Some((k, v, idx_k)) })
            }
            None => None,
        };
        Ok(CpuPassSnapshot {
            gdn_conv: pass.gdn.as_ref().map(|g| try_clone_f32(&g.conv, "GDN conv snapshot")).transpose()?,
            gdn_recurrent: pass
                .gdn
                .as_ref()
                .map(|g| try_clone_f32(&g.recurrent, "GDN recurrent snapshot"))
                .transpose()?,
            qsa,
            ple_conv: pass.ple.as_ref().map(|p| try_clone_f32(&p.state, "PLE conv snapshot")).transpose()?,
        })
    }

    fn snapshot_bytes(snapshot: &CpuPassSnapshot) -> usize {
        let mut bytes = 0usize;
        if let Some(v) = &snapshot.gdn_conv {
            bytes += v.len() * 4;
        }
        if let Some(v) = &snapshot.gdn_recurrent {
            bytes += v.len() * 4;
        }
        if let Some(q) = &snapshot.qsa {
            if let Some((k, v, idx)) = &q.kv {
                bytes += (k.len() + v.len() + idx.len()) * 4;
            }
        }
        if let Some(v) = &snapshot.ple_conv {
            bytes += v.len() * 4;
        }
        bytes
    }

    fn restore_pass(
        &mut self,
        _cfg: &Qwen4Config,
        pass: &mut Pass,
        snapshot: &CpuPassSnapshot,
    ) -> Result<(), ModelError> {
        if let (Some(g), Some(conv), Some(rec)) = (pass.gdn.as_mut(), &snapshot.gdn_conv, &snapshot.gdn_recurrent) {
            if g.conv.len() != conv.len() || g.recurrent.len() != rec.len() {
                return Err(ModelError::Device("GDN snapshot shape mismatch".into()));
            }
            g.conv.copy_from_slice(conv);
            g.recurrent.copy_from_slice(rec);
        }
        if let (Some(q), Some(saved)) = (pass.qsa.as_mut(), &snapshot.qsa) {
            if let Some((k, v, idx_k)) = &saved.kv {
                if k.len() > q.k.len() || v.len() > q.v.len() || idx_k.len() > q.idx_k.len() {
                    return Err(ModelError::Device("QSA snapshot exceeds KV cache capacity".into()));
                }
                q.k[..k.len()].copy_from_slice(k);
                q.v[..v.len()].copy_from_slice(v);
                q.idx_k[..idx_k.len()].copy_from_slice(idx_k);
            }
            q.len = saved.len;
        }
        if let (Some(p), Some(state)) = (pass.ple.as_mut(), &snapshot.ple_conv) {
            if p.state.len() != state.len() {
                return Err(ModelError::Device("PLE snapshot shape mismatch".into()));
            }
            p.state.copy_from_slice(state);
        }
        Ok(())
    }

    fn snapshot_streams(&mut self, streams: &Vec1) -> Result<Vec<f32>, ModelError> {
        Ok(streams.clone())
    }

    fn restore_streams(&mut self, data: &[f32]) -> Result<Vec1, ModelError> {
        Ok(data.to_vec())
    }

    fn embed(&mut self, table: &[u8], token: u32, cfg: &Qwen4Config) -> Result<Vec1, ModelError> {
        let h = cfg.hidden_size;
        let start = token as usize * h * 2;
        let row = table.get(start..start + h * 2).ok_or_else(|| {
            ModelError::Capacity(format!(
                "token {token} is outside the embedding table of {} rows",
                table.len() / (h * 2)
            ))
        })?;
        let mut out = Vec::with_capacity(cfg.hc_count * h);
        for _ in 0..cfg.hc_count {
            out.extend(row.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))));
        }
        Ok(out)
    }

    fn embed_vector(&mut self, embedding: &[f32], cfg: &Qwen4Config) -> Result<Vec1, ModelError> {
        let h = cfg.hidden_size;
        if embedding.len() != h {
            return Err(ModelError::Format(format!(
                "multimodal embedding vector has {} values, expected hidden_size {h}",
                embedding.len()
            )));
        }
        let mut out = Vec::with_capacity(cfg.hc_count * h);
        for _ in 0..cfg.hc_count {
            out.extend_from_slice(embedding);
        }
        Ok(out)
    }

    fn ple_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights,
        pass: &mut Pass,
        window: &[u32],
        streams: &mut Vec1,
    ) -> Result<(), ModelError> {
        let Some(conv) = pass.ple.as_mut() else {
            return Err(ModelError::Device("a PLE layer has no convolution state".into()));
        };
        debug_assert_eq!(w.shards.len(), cfg.split_ngram_parts);
        let n = ple::Ngram {
            size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos_token_id,
            vocab_sizes: &w.vocab_sizes,
            offsets: &w.offsets,
            multipliers: &w.multipliers,
        };
        let weights = ple::Weights {
            key_proj: &w.key_proj,
            value_proj: &w.value_proj,
            norm_key: &w.norm_key,
            norm_query: &w.norm_query,
            norm_conv: &w.norm_conv,
            conv: &w.conv,
        };
        let mut out = vec![0.0f32; streams.len()];
        match w.fp8_scale {
            None => ple::step(
                streams,
                window,
                &n,
                &w.shards,
                w.rows_per_shard,
                &weights,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.ple_embed_dim,
                cfg.ple_conv_kernel_size,
                cfg.ngram_size,
                cfg.rms_norm_eps,
                conv,
                &mut out,
            ),
            Some(scale) => ple::step_fp8(
                streams,
                window,
                &n,
                &w.shards,
                w.rows_per_shard,
                scale,
                &weights,
                cfg.hc_count,
                cfg.hidden_size,
                cfg.ple_embed_dim,
                cfg.ple_conv_kernel_size,
                cfg.ngram_size,
                cfg.rms_norm_eps,
                conv,
                &mut out,
            ),
        }
        for (s, o) in streams.iter_mut().zip(out) {
            *s += o;
        }
        Ok(())
    }
    fn hc_mix(&mut self, cfg: &Qwen4Config, mixer: &Mixer, streams: &Vec1) -> Result<Vec1, ModelError> {
        let d = hyperconn::Dims { hc: cfg.hc_count, hidden: cfg.hidden_size, lowrank: cfg.hc_lowrank };
        let mut normed = vec![0.0f32; cfg.hc_count * cfg.hidden_size];
        let mut out = vec![0.0f32; cfg.hidden_size];
        hyperconn::mix(streams, &mixer.norm, &mixer.down, &mixer.up, d, cfg.rms_norm_eps, &mut normed, &mut out);
        Ok(out)
    }

    fn hc_inject(&mut self, cfg: &Qwen4Config, mixer: &Mixer, streams: &Vec1, y: &Vec1) -> Result<Vec1, ModelError> {
        let d = hyperconn::Dims { hc: cfg.hc_count, hidden: cfg.hidden_size, lowrank: cfg.hc_lowrank };
        let mut normed = vec![0.0f32; cfg.hc_count * cfg.hidden_size];
        let mut out = vec![0.0f32; cfg.hc_count * cfg.hidden_size];
        hyperconn::inject(streams, y, &mixer.norm, &mixer.block, d, cfg.rms_norm_eps, &mut normed, &mut out);
        Ok(out)
    }

    fn linear_attention_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        pass: &mut Pass,
        x: &Vec1,
    ) -> Result<Vec1, ModelError> {
        let Some(state) = pass.gdn.as_mut() else {
            return Err(ModelError::Device("a linear layer has no recurrent state".into()));
        };
        let weights = gdn::Weights {
            in_qkv: &w.in_qkv,
            in_z: &w.in_z,
            in_b: &w.in_b,
            in_a: &w.in_a,
            conv: &w.conv,
            a_log: &w.a_log,
            dt_bias: &w.dt_bias,
            norm: &w.norm,
            out_proj: &w.out_proj,
        };
        let mut out = vec![0.0f32; cfg.hidden_size];
        gdn::layer(x, 1, &weights, gdn_dims(cfg), cfg.rms_norm_eps, state, &mut out);
        Ok(out)
    }

    fn full_attention_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &QsaWeights,
        pass: &mut Pass,
        x: &Vec1,
        pos: usize,
    ) -> Result<Vec1, ModelError> {
        let Some(state) = pass.qsa.as_mut() else {
            return Err(ModelError::Device("a full layer has no key cache".into()));
        };
        let weights = qsa::Weights {
            q_proj: &w.q_proj,
            k_proj: &w.k_proj,
            v_proj: &w.v_proj,
            o_proj: &w.o_proj,
            q_norm: &w.q_norm,
            k_norm: &w.k_norm,
            index_qk_proj: &w.index_qk_proj,
            index_q_norm: &w.index_q_norm,
            index_k_norm: &w.index_k_norm,
        };
        let mut out = vec![0.0f32; cfg.hidden_size];
        qsa::decode_step(state, x, pos, &qsa_config(cfg), &weights, &mut out);
        Ok(out)
    }

    fn full_attention_step_mrope(
        &mut self,
        cfg: &Qwen4Config,
        w: &QsaWeights,
        pass: &mut Pass,
        x: &Vec1,
        pos: usize,
        pos_thw: &[[u32; 3]],
    ) -> Result<Vec1, ModelError> {
        let Some(state) = pass.qsa.as_mut() else {
            return Err(ModelError::Device("a full layer has no key cache".into()));
        };
        let weights = qsa::Weights {
            q_proj: &w.q_proj,
            k_proj: &w.k_proj,
            v_proj: &w.v_proj,
            o_proj: &w.o_proj,
            q_norm: &w.q_norm,
            k_norm: &w.k_norm,
            index_qk_proj: &w.index_qk_proj,
            index_q_norm: &w.index_q_norm,
            index_k_norm: &w.index_k_norm,
        };
        let mut out = vec![0.0f32; cfg.hidden_size];
        qsa::decode_step_mrope(state, x, pos, pos_thw, cfg.mrope_section_array(), &qsa_config(cfg), &weights, &mut out);
        Ok(out)
    }

    fn moe_step(&mut self, cfg: &Qwen4Config, w: &Moe, x: &Vec1) -> Result<Vec1, ModelError> {
        let dims = moe::Dims {
            hidden: cfg.hidden_size,
            experts: cfg.num_experts,
            intermediate: cfg.moe_intermediate_size,
            shared_intermediate: cfg.shared_expert_intermediate_size,
        };
        match &w.routed {
            RoutedExperts::Bf16 { gate_up, down } => {
                let weights = moe::Weights {
                    gate: w.gate,
                    gate_up,
                    down,
                    shared_gate: w.shared_gate,
                    shared_up: w.shared_up,
                    shared_down: w.shared_down,
                    shared_expert_gate: w.shared_expert_gate,
                };
                Ok(moe::step(x, &weights, dims, cfg.num_experts_per_tok))
            }
            RoutedExperts::Nvfp4(experts) => {
                let list: Vec<moe::Nvfp4Expert> = experts
                    .iter()
                    .map(|e| moe::Nvfp4Expert {
                        gate_codes: e.gate_codes,
                        gate_scales: e.gate_scales,
                        gate_scale2: e.gate_scale2,
                        up_codes: e.up_codes,
                        up_scales: e.up_scales,
                        up_scale2: e.up_scale2,
                        down_codes: e.down_codes,
                        down_scales: e.down_scales,
                        down_scale2: e.down_scale2,
                    })
                    .collect();
                let weights = moe::Nvfp4Weights {
                    gate: w.gate,
                    experts: &list,
                    shared_gate: w.shared_gate,
                    shared_up: w.shared_up,
                    shared_down: w.shared_down,
                    shared_expert_gate: w.shared_expert_gate,
                };
                Ok(moe::step_nvfp4(x, &weights, dims, cfg.num_experts_per_tok))
            }
        }
    }

    fn final_mix(&mut self, cfg: &Qwen4Config, mixer: &Mixer, streams: &Vec1) -> Result<Vec1, ModelError> {
        self.hc_mix(cfg, mixer, streams)
    }

    fn lm_head(&mut self, cfg: &Qwen4Config, unembed: &[u8], x: &Vec1) -> Result<Vec<f32>, ModelError> {
        let mut out = vec![0.0f32; cfg.vocab_size];
        cpu::matvec_bf16(unembed, cfg.vocab_size, cfg.hidden_size, x, &mut out);
        Ok(out)
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for (i, v) in logits.iter().enumerate() {
        if *v > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// Saved full-model state at a turn boundary so a continuing turn can reuse the prefix
/// without re-prefilling.
pub struct Qwen4Snapshot<O: Qwen4Ops> {
    passes: Vec<O::Snapshot>,
    mtp_pass: Option<O::Snapshot>,
    mtp_cached: usize,
    last_streams: Option<Vec<f32>>,
    dflash: Option<Vec<u8>>,
    history: Vec<u32>,
    pos_thw: Vec<[u32; 3]>,
    rope_delta: i64,
    cached: usize,
}

impl<O: Qwen4Ops> Qwen4Snapshot<O> {
    /// The sequence position captured by this snapshot.
    pub fn position(&self) -> usize {
        self.cached
    }

    /// Whether this snapshot includes synchronized MTP KV state.
    pub fn has_mtp(&self) -> bool {
        self.mtp_pass.is_some()
    }

    /// Whether this snapshot includes synchronized DFlash2 drafter context.
    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Host memory, in bytes, occupied by this snapshot's buffers.
    pub fn byte_size(&self) -> usize {
        let mut bytes: usize = self.passes.iter().map(O::snapshot_bytes).sum();
        if let Some(mtp) = &self.mtp_pass {
            bytes += O::snapshot_bytes(mtp);
        }
        if let Some(streams) = &self.last_streams {
            bytes += streams.len() * 4;
        }
        if let Some(df) = &self.dflash {
            bytes += df.len();
        }
        bytes += self.history.len() * 4;
        bytes += self.pos_thw.len() * std::mem::size_of::<[u32; 3]>();
        bytes
    }
}

/// Per-conversation mutable state held inside one slot of a `Qwen4` model.
struct Qwen4Slot<O: Qwen4Ops> {
    passes: Vec<O::Pass>,
    mtp_pass: Option<O::Pass>,
    mtp_cached: usize,
    /// The last `ngram_size - 1` tokens fed, which start the next token's window.
    history: Vec<u32>,
    /// 3D `[t, h, w]` mRoPE coordinates for every cached token when the sequence contains
    /// multimodal inputs. Empty for pure-text sequences.
    pos_thw: Vec<[u32; 3]>,
    /// Offset added to scalar sequence position `pos` during text continuation after
    /// multimodal inputs (`rope_pos = pos + rope_delta`).
    rope_delta: i64,
    /// Smallest sequence index `p` from which every position `k >= p` in `pos_thw` has
    /// uniform coordinates `[k + rope_delta; 3]`. Any decode/verify/MTP batch whose earliest
    /// completable sparse block starts at `>= uniform_mrope_from` is bit-for-bit identical to
    /// scalar shifted RoPE (`rope_pos = pos + rope_delta`) and stays on CUDA graphs.
    uniform_mrope_from: usize,
    last: Option<O::V>,
    last_streams: Option<O::Streams>,
    /// Accepted `(streams, tokens, start_pos)` waiting to be folded into the next MTP draft
    /// step (or flushed before snapshot / non-speculative step). Only used on slot 0.
    deferred_mtp: Option<(Vec<O::Streams>, Vec<u32>, usize)>,
    cached: usize,
}

impl<O: Qwen4Ops> Qwen4Slot<O> {
    /// Whether a text-continuation step or batch starting at `pos` has every completable
    /// sparse-indexer block starting on a uniform `[k + rope_delta; 3]` position, allowing
    /// the fast shifted-RoPE CUDA-graph, grouped-verify, and batched multi-slot paths.
    fn can_use_shifted_rope(&self, pos: usize, compress_ratio: usize) -> bool {
        if self.pos_thw.is_empty() {
            return true;
        }
        let first_block_start = (pos / compress_ratio) * compress_ratio;
        first_block_start >= self.uniform_mrope_from
    }

    /// Effective scalar RoPE coordinate for a text token at sequence position `pos`.
    fn effective_text_pos(&self, pos: usize) -> Result<u32, ModelError> {
        let eff = (pos as i64)
            .checked_add(self.rope_delta)
            .ok_or_else(|| ModelError::Capacity("effective mRoPE position overflows i64".into()))?;
        u32::try_from(eff)
            .map_err(|_| ModelError::Capacity(format!("effective mRoPE position {eff} is outside u32 range")))
    }
}

/// The Qwen4 model and its sequence slots, computed by the operations `O`.
pub struct Qwen4<'w, O: Qwen4Ops> {
    cfg: Qwen4Config,
    embed: &'w [u8],
    unembed: &'w [u8],
    final_mixer: Mixer,
    layers: Vec<Layer<'w>>,
    slots: Vec<Qwen4Slot<O>>,
    mtp: Option<MtpWeights<'w>>,
    mtp_active: bool,
    dflash: Option<Box<dyn Qwen4DFlash<O::Tapped> + 'w>>,
    dflash_active: bool,
    max_seq: usize,
    ops: O,
}

/// The model on the CPU: the reference every faster path is compared with.
pub type Qwen4Cpu<'w> = Qwen4<'w, CpuQwen4Ops>;

impl<'w> Qwen4<'w, CpuQwen4Ops> {
    /// Checks the weights against the configuration and reserves state for one sequence of `max_seq`.
    pub fn new(cfg: Qwen4Config, w: &'w Weights, max_seq: usize) -> Result<Self, ModelError> {
        Self::with_ops(cfg, w, max_seq, CpuQwen4Ops)
    }

    /// Checks the weights against the configuration and reserves `max_slots` independent
    /// sequence slots, each with room for `max_seq` positions.
    pub fn new_with_slots(
        cfg: Qwen4Config,
        w: &'w Weights,
        max_seq: usize,
        max_slots: usize,
    ) -> Result<Self, ModelError> {
        Self::with_slots(cfg, w, max_seq, max_slots, CpuQwen4Ops)
    }
}

impl<'w, O: Qwen4Ops> Qwen4<'w, O> {
    /// As `Qwen4Cpu::new`, with every operation of the forward pass computed by `ops`.
    pub fn with_ops(cfg: Qwen4Config, w: &'w Weights, max_seq: usize, ops: O) -> Result<Self, ModelError> {
        Self::with_slots(cfg, w, max_seq, 1, ops)
    }

    /// As `Qwen4::with_ops`, reserving `max_slots` independent sequence slots sharing one
    /// copy of the model's weights.
    pub fn with_slots(
        cfg: Qwen4Config,
        w: &'w Weights,
        max_seq: usize,
        max_slots: usize,
        mut ops: O,
    ) -> Result<Self, ModelError> {
        if max_slots == 0 {
            return Err(ModelError::Capacity("max_slots must be at least 1".into()));
        }
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Capacity(format!(
                "max_seq {max_seq} must be between 1 and the model's limit of {}",
                cfg.max_position_embeddings
            )));
        }
        validate_weights(&cfg, w)?;
        let (shapes, heads) = ngram_shard_shapes(&cfg)?;
        let m = "model.language_model";
        let build_layer = |i: usize| -> Result<Layer<'w>, ModelError> {
            let p = format!("{m}.layers.{i}");
            let attention = if cfg.is_full(i) {
                let x = format!("{p}.self_attn");
                Attention::Full(QsaWeights {
                    q_proj: widen(w, &format!("{x}.q_proj.weight"))?,
                    k_proj: widen(w, &format!("{x}.k_proj.weight"))?,
                    v_proj: widen(w, &format!("{x}.v_proj.weight"))?,
                    o_proj: widen(w, &format!("{x}.o_proj.weight"))?,
                    q_norm: widen(w, &format!("{x}.q_norm.weight"))?,
                    k_norm: widen(w, &format!("{x}.k_norm.weight"))?,
                    index_qk_proj: widen(w, &format!("{x}.indexer.index_qk_proj.weight"))?,
                    index_q_norm: widen(w, &format!("{x}.indexer.q_layernorm.weight"))?,
                    index_k_norm: widen(w, &format!("{x}.indexer.k_layernorm.weight"))?,
                })
            } else {
                let x = format!("{p}.linear_attn");
                Attention::Linear(GdnWeights {
                    in_qkv: widen(w, &format!("{x}.in_proj_qkv.weight"))?,
                    in_z: widen(w, &format!("{x}.in_proj_z.weight"))?,
                    in_b: widen(w, &format!("{x}.in_proj_b.weight"))?,
                    in_a: widen(w, &format!("{x}.in_proj_a.weight"))?,
                    conv: widen(w, &format!("{x}.conv1d.weight"))?,
                    a_log: widen(w, &format!("{x}.A_log"))?,
                    dt_bias: widen(w, &format!("{x}.dt_bias"))?,
                    norm: widen(w, &format!("{x}.norm.weight"))?,
                    out_proj: widen(w, &format!("{x}.out_proj.weight"))?,
                })
            };
            let ple = match cfg.ple_layer_index(i) {
                None => None,
                Some(index) => {
                    let x = format!("{p}.ple");
                    let rows_per_shard = shapes[index].0;
                    let mut shards = Vec::with_capacity(cfg.split_ngram_parts);
                    for shard in 0..cfg.split_ngram_parts {
                        shards.push(w.bytes(&format!("{x}.ple_embedding.ngram_embedding.shard_{shard}.weight"))?);
                    }
                    let multipliers = i64_values(w.bytes(&format!("{x}.ple_embedding.layer_multipliers"))?);
                    let offsets = i64_values(w.bytes(&format!("{x}.ple_embedding.ngram_heads_offsets"))?);
                    let vocab_sizes = i64_values(w.bytes(&format!("{x}.ple_embedding.ngram_heads_vocab_sizes"))?);
                    let rows = rows_per_shard.checked_mul(cfg.split_ngram_parts).ok_or_else(|| {
                        ModelError::Capacity(format!("layer {i}: the PLE table does not fit in memory"))
                    })?;
                    check_ple_metadata(i, heads, cfg.ngram_size, rows, &multipliers, &offsets, &vocab_sizes)?;
                    let fp8_scale = match cfg.weight_format {
                        Qwen4WeightFormat::Bf16 => None,
                        Qwen4WeightFormat::ModelOptNvfp4 => {
                            Some(read_scalar_f32(w, &format!("{x}.ple_embedding.ngram_embedding.weight_scale"))?)
                        }
                    };
                    Some(PleWeights {
                        key_proj: widen(w, &format!("{x}.key_proj.weight"))?,
                        value_proj: widen(w, &format!("{x}.value_proj.weight"))?,
                        norm_key: widen(w, &format!("{x}.norm_key.weight"))?,
                        norm_query: widen(w, &format!("{x}.norm_query.weight"))?,
                        norm_conv: widen(w, &format!("{x}.norm_conv.weight"))?,
                        conv: widen(w, &format!("{x}.conv1d.weight"))?,
                        shards,
                        rows_per_shard,
                        fp8_scale,
                        multipliers,
                        offsets,
                        vocab_sizes,
                    })
                }
            };
            let mlp = format!("{p}.mlp");
            let routed = match cfg.weight_format {
                Qwen4WeightFormat::Bf16 => RoutedExperts::Bf16 {
                    gate_up: w.bytes(&format!("{mlp}.experts.gate_up_proj"))?,
                    down: w.bytes(&format!("{mlp}.experts.down_proj"))?,
                },
                Qwen4WeightFormat::ModelOptNvfp4 => {
                    let mut experts = Vec::with_capacity(cfg.num_experts);
                    for e in 0..cfg.num_experts {
                        let ep = format!("{mlp}.experts.{e}");
                        experts.push(Nvfp4Expert {
                            gate_codes: w.bytes(&format!("{ep}.gate_proj.weight"))?,
                            gate_scales: w.bytes(&format!("{ep}.gate_proj.weight_scale"))?,
                            gate_scale2: read_scalar_f32(w, &format!("{ep}.gate_proj.weight_scale_2"))?,
                            up_codes: w.bytes(&format!("{ep}.up_proj.weight"))?,
                            up_scales: w.bytes(&format!("{ep}.up_proj.weight_scale"))?,
                            up_scale2: read_scalar_f32(w, &format!("{ep}.up_proj.weight_scale_2"))?,
                            down_codes: w.bytes(&format!("{ep}.down_proj.weight"))?,
                            down_scales: w.bytes(&format!("{ep}.down_proj.weight_scale"))?,
                            down_scale2: read_scalar_f32(w, &format!("{ep}.down_proj.weight_scale_2"))?,
                        });
                    }
                    RoutedExperts::Nvfp4(experts)
                }
            };
            Ok(Layer {
                attention,
                ple,
                attn_mixer: mixer(w, &format!("{p}.attn_hyper_connection"), true)?,
                mlp_mixer: mixer(w, &format!("{p}.mlp_hyper_connection"), true)?,
                moe: Moe {
                    gate: w.bytes(&format!("{mlp}.gate.weight"))?,
                    routed,
                    shared_gate: w.bytes(&format!("{mlp}.shared_expert.gate_proj.weight"))?,
                    shared_up: w.bytes(&format!("{mlp}.shared_expert.up_proj.weight"))?,
                    shared_down: w.bytes(&format!("{mlp}.shared_expert.down_proj.weight"))?,
                    shared_expert_gate: w.bytes(&format!("{mlp}.shared_expert_gate.weight"))?,
                },
            })
        };
        let n_layers = cfg.num_hidden_layers;
        let workers =
            std::thread::available_parallelism().map(usize::from).unwrap_or(1).clamp(1, 8).min(n_layers.max(1));
        let layers: Vec<Layer<'w>> = if workers <= 1 || n_layers < 4 {
            (0..n_layers).map(build_layer).collect::<Result<Vec<_>, _>>()?
        } else {
            let chunk = n_layers.div_ceil(workers);
            std::thread::scope(|s| -> Result<Vec<Layer<'w>>, ModelError> {
                let mut handles = Vec::with_capacity(workers);
                for start in (0..n_layers).step_by(chunk) {
                    let end = (start + chunk).min(n_layers);
                    let f = &build_layer;
                    handles.push(s.spawn(move || (start..end).map(f).collect::<Result<Vec<_>, _>>()));
                }
                let mut out = Vec::with_capacity(n_layers);
                for h in handles {
                    let part = h.join().map_err(|_| ModelError::Device("layer load worker panicked".into()))??;
                    out.extend(part);
                }
                Ok(out)
            })?
        };
        let final_mixer = mixer(w, &format!("{m}.hyper_connection_mixer"), false)?;
        let embed = w.bytes(&format!("{m}.embed_tokens.weight"))?;
        let unembed = w.bytes("lm_head.weight")?;
        let mtp = if cfg.mtp_num_hidden_layers == 1 {
            let p = "mtp.layers.0";
            let sa = format!("{p}.self_attn");
            let mlp = format!("{p}.mlp");
            let mtp_layer = Layer {
                attention: Attention::Full(QsaWeights {
                    q_proj: widen(w, &format!("{sa}.q_proj.weight"))?,
                    k_proj: widen(w, &format!("{sa}.k_proj.weight"))?,
                    v_proj: widen(w, &format!("{sa}.v_proj.weight"))?,
                    o_proj: widen(w, &format!("{sa}.o_proj.weight"))?,
                    q_norm: widen(w, &format!("{sa}.q_norm.weight"))?,
                    k_norm: widen(w, &format!("{sa}.k_norm.weight"))?,
                    index_qk_proj: widen(w, &format!("{sa}.indexer.index_qk_proj.weight"))?,
                    index_q_norm: widen(w, &format!("{sa}.indexer.q_layernorm.weight"))?,
                    index_k_norm: widen(w, &format!("{sa}.indexer.k_layernorm.weight"))?,
                }),
                ple: None,
                attn_mixer: mixer(w, &format!("{p}.attn_hyper_connection"), true)?,
                mlp_mixer: mixer(w, &format!("{p}.mlp_hyper_connection"), true)?,
                moe: Moe {
                    gate: w.bytes(&format!("{mlp}.gate.weight"))?,
                    routed: RoutedExperts::Bf16 {
                        gate_up: w.bytes(&format!("{mlp}.experts.gate_up_proj"))?,
                        down: w.bytes(&format!("{mlp}.experts.down_proj"))?,
                    },
                    shared_gate: w.bytes(&format!("{mlp}.shared_expert.gate_proj.weight"))?,
                    shared_up: w.bytes(&format!("{mlp}.shared_expert.up_proj.weight"))?,
                    shared_down: w.bytes(&format!("{mlp}.shared_expert.down_proj.weight"))?,
                    shared_expert_gate: w.bytes(&format!("{mlp}.shared_expert_gate.weight"))?,
                },
            };
            let mtp_weights = MtpWeights {
                pre_fc_norm_embedding: widen(w, "mtp.pre_fc_norm_embedding.weight")?,
                pre_fc_norm_hidden: widen(w, "mtp.pre_fc_norm_hidden.weight")?,
                fc_embedding: widen(w, "mtp.fc_embedding.weight")?,
                fc_hidden: widen(w, "mtp.fc_hidden.weight")?,
                layer: mtp_layer,
                final_mixer: mixer(w, "mtp.hyper_connection_mixer", false)?,
            };
            Some(mtp_weights)
        } else {
            None
        };
        let mut slots = Vec::with_capacity(max_slots);
        for slot_idx in 0..max_slots {
            let mut passes = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                passes.push(ops.new_pass(&cfg, i, max_seq)?);
            }
            let mtp_pass = if slot_idx == 0 && mtp.is_some() { Some(ops.new_full_pass(&cfg, max_seq)?) } else { None };
            slots.push(Qwen4Slot {
                passes,
                mtp_pass,
                mtp_cached: 0,
                history: Vec::with_capacity(cfg.ngram_size),
                pos_thw: Vec::new(),
                rope_delta: 0,
                uniform_mrope_from: 0,
                last: None,
                last_streams: None,
                deferred_mtp: None,
                cached: 0,
            });
        }
        Ok(Qwen4 {
            cfg,
            embed,
            unembed,
            final_mixer,
            layers,
            slots,
            mtp,
            mtp_active: false,
            dflash: None,
            dflash_active: false,
            max_seq,
            ops,
        })
    }

    /// Number of independent sequence slots held by this model.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    fn check_slot(&self, slot: usize) -> Result<(), ModelError> {
        if slot >= self.slots.len() {
            return Err(ModelError::Capacity(format!("slot {slot} is outside the model's {} slots", self.slots.len())));
        }
        Ok(())
    }

    /// Whether the checkpoint includes a built-in Multi-Token Prediction (MTP) head.
    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    /// Whether the built-in MTP head is currently kept in step for speculative drafting.
    pub fn mtp_active(&self) -> bool {
        self.mtp_active
    }

    /// Whether an external DFlash2 drafter is currently attached.
    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Whether the attached DFlash2 drafter is currently kept in step for speculative drafting.
    pub fn dflash_active(&self) -> bool {
        self.dflash_active
    }

    /// Maximum proposals per sweep supported by the attached DFlash2 drafter, if any.
    pub fn dflash_max_proposals(&self) -> Option<usize> {
        self.dflash.as_deref().map(|d| d.max_proposals())
    }

    /// Attaches or detaches a DFlash2 parallel block-diffusion drafter. Must be called while
    /// the sequence is empty (`next_position() == 0`). Attaching a DFlash2 drafter disables
    /// the built-in MTP head so only one drafter runs.
    pub fn set_dflash(&mut self, drafter: Option<Box<dyn Qwen4DFlash<O::Tapped> + 'w>>) -> Result<(), ModelError> {
        if self.slots[0].cached != 0 {
            return Err(ModelError::Capacity("cannot change DFlash2 drafter mid-sequence; call reset() first".into()));
        }
        if let Some(ref d) = drafter {
            if d.tap_layers().is_empty() {
                return Err(ModelError::Format("DFlash2 drafter has no tap layers".into()));
            }
            for &layer in d.tap_layers() {
                if layer >= self.layers.len() {
                    return Err(ModelError::Unsupported(format!(
                        "DFlash2 tap layer {layer} is outside model's {} layers",
                        self.layers.len()
                    )));
                }
            }
            self.mtp_active = false;
        }
        self.dflash_active = drafter.is_some();
        self.dflash = drafter;
        Ok(())
    }

    /// Enables or disables keeping the attached DFlash2 drafter in step on slot 0. Disabling
    /// mid-sequence is allowed so slot 0 can join multi-slot batched decode; enabling requires
    /// slot 0 to be empty (`next_position() == 0`).
    pub fn set_dflash_active(&mut self, active: bool) -> Result<(), ModelError> {
        if active && self.dflash.is_none() {
            return Err(ModelError::Unsupported("this model has no DFlash2 drafter".into()));
        }
        if active && !self.dflash_active && self.slots[0].cached != 0 {
            return Err(ModelError::Capacity("cannot enable DFlash2 mid-sequence; call reset() first".into()));
        }
        if active {
            self.mtp_active = false;
            self.slots[0].deferred_mtp = None;
        }
        self.dflash_active = active;
        Ok(())
    }

    /// Enables or disables maintaining the MTP KV cache during `feed` and speculative drafting.
    /// Disabling mid-sequence is allowed so slot 0 can join multi-slot batched decode; enabling
    /// requires slot 0 to be empty (`next_position() == 0`).
    pub fn set_mtp_active(&mut self, active: bool) -> Result<(), ModelError> {
        if active && self.mtp.is_none() {
            return Err(ModelError::Unsupported("this checkpoint has no MTP head".into()));
        }
        if active && !self.mtp_active && self.slots[0].cached != 0 {
            return Err(ModelError::Capacity("cannot enable MTP mid-sequence; call reset() first".into()));
        }
        if active {
            self.dflash_active = false;
        } else {
            self.slots[0].deferred_mtp = None;
        }
        self.mtp_active = active;
        Ok(())
    }

    /// Forgets every token fed so far in slot 0.
    pub fn reset(&mut self) -> Result<(), ModelError> {
        self.reset_slot(0)
    }

    /// Forgets every token fed so far in `slot`.
    pub fn reset_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        let ops = &mut self.ops;
        let s = &mut self.slots[slot];
        for pass in s.passes.iter_mut() {
            ops.reset_pass(pass)?;
        }
        if let Some(mtp_pass) = s.mtp_pass.as_mut() {
            ops.reset_pass(mtp_pass)?;
        }
        if slot == 0 {
            if let Some(dflash) = self.dflash.as_deref_mut() {
                dflash.reset()?;
            }
        }
        s.history.clear();
        s.pos_thw.clear();
        s.rope_delta = 0;
        s.uniform_mrope_from = 0;
        s.cached = 0;
        s.mtp_cached = 0;
        s.last = None;
        s.last_streams = None;
        s.deferred_mtp = None;
        Ok(())
    }

    /// Captures slot 0's full self-contained recurrent, conv1d, PLE, and KV state so a
    /// saved conversation can be restored even after another sequence overwrites live caches.
    pub fn snapshot(&mut self) -> Result<Qwen4Snapshot<O>, ModelError> {
        self.snapshot_slot(0)
    }

    /// Captures `slot`'s full self-contained recurrent, conv1d, PLE, and KV state.
    pub fn snapshot_slot(&mut self, slot: usize) -> Result<Qwen4Snapshot<O>, ModelError> {
        self.check_slot(slot)?;
        if slot == 0 {
            self.flush_deferred_mtp_slot0()?;
        }
        let (ops, cfg) = (&mut self.ops, &self.cfg);
        let s = &self.slots[slot];
        let mut saved = Vec::with_capacity(s.passes.len());
        for pass in &s.passes {
            saved.push(ops.snapshot_pass_full(cfg, pass)?);
        }
        let mtp_pass = match (slot == 0 && self.mtp_active, s.mtp_pass.as_ref()) {
            (true, Some(pass)) => Some(ops.snapshot_pass_full(cfg, pass)?),
            _ => None,
        };
        let last_streams = match s.last_streams.as_ref() {
            Some(st) => Some(ops.snapshot_streams(st)?),
            None => None,
        };
        let dflash = if slot == 0 && self.dflash_active {
            match self.dflash.as_deref_mut() {
                Some(df) => Some(df.snapshot()?),
                None => None,
            }
        } else {
            None
        };
        Ok(Qwen4Snapshot {
            passes: saved,
            mtp_pass,
            mtp_cached: if slot == 0 && self.mtp_active { s.mtp_cached } else { 0 },
            last_streams,
            dflash,
            history: s.history.clone(),
            pos_thw: s.pos_thw.clone(),
            rope_delta: s.rope_delta,
            cached: s.cached,
        })
    }

    /// Restores slot 0 to a previously saved turn-boundary snapshot.
    pub fn restore(&mut self, snapshot: &Qwen4Snapshot<O>) -> Result<(), ModelError> {
        self.restore_slot(0, snapshot)
    }

    /// Restores `slot` to a previously saved turn-boundary snapshot. Snapshots captured on
    /// slot 0 can be restored onto any slot; slots above 0 ignore optional MTP/DFlash2 fields.
    pub fn restore_slot(&mut self, slot: usize, snapshot: &Qwen4Snapshot<O>) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        if snapshot.passes.len() != self.slots[slot].passes.len()
            || snapshot.cached > self.max_seq
            || (!snapshot.pos_thw.is_empty() && snapshot.pos_thw.len() != snapshot.cached)
        {
            return Err(ModelError::Capacity("snapshot does not match this model".into()));
        }
        if slot == 0 && self.mtp_active && snapshot.mtp_pass.is_none() {
            return Err(ModelError::Capacity("snapshot has no MTP state while MTP is active".into()));
        }
        if slot == 0 && self.dflash_active && snapshot.dflash.is_none() {
            return Err(ModelError::Capacity("snapshot has no DFlash2 state while DFlash2 is active".into()));
        }
        let mut restored_streams = None;
        let mut restored_last = None;
        let result = (|| -> Result<(), ModelError> {
            let (ops, cfg) = (&mut self.ops, &self.cfg);
            let s = &mut self.slots[slot];
            for (pass, saved) in s.passes.iter_mut().zip(&snapshot.passes) {
                ops.restore_pass(cfg, pass, saved)?;
            }
            if slot == 0 && self.mtp_active {
                if let (Some(pass), Some(saved)) = (s.mtp_pass.as_mut(), snapshot.mtp_pass.as_ref()) {
                    ops.restore_pass(cfg, pass, saved)?;
                }
            }
            if let Some(data) = snapshot.last_streams.as_deref() {
                let streams = ops.restore_streams(data)?;
                restored_last = Some(ops.final_mix(cfg, &self.final_mixer, &streams)?);
                restored_streams = Some(streams);
            }
            if slot == 0 && self.dflash_active {
                if let (Some(df), Some(saved)) = (self.dflash.as_deref_mut(), snapshot.dflash.as_deref()) {
                    df.restore(saved)?;
                }
            }
            Ok(())
        })();
        if result.is_err() {
            self.forget_slot(slot);
            return result;
        }
        let s = &mut self.slots[slot];
        s.history = snapshot.history.clone();
        s.pos_thw = snapshot.pos_thw.clone();
        s.rope_delta = snapshot.rope_delta;
        s.uniform_mrope_from = Self::compute_uniform_mrope_from(&s.pos_thw, s.rope_delta);
        s.cached = snapshot.cached;
        s.mtp_cached = if slot == 0 && self.mtp_active { snapshot.mtp_cached } else { 0 };
        s.last_streams = restored_streams;
        s.last = restored_last;
        s.deferred_mtp = None;
        Ok(())
    }

    /// Computes the smallest index `p` such that every `k >= p` in `pos_thw` has uniform
    /// coordinates `[k + rope_delta; 3]`.
    fn compute_uniform_mrope_from(pos_thw: &[[u32; 3]], rope_delta: i64) -> usize {
        for idx in (0..pos_thw.len()).rev() {
            let want = (idx as i64).checked_add(rope_delta).and_then(|v| u32::try_from(v).ok());
            if want.is_none_or(|w| pos_thw[idx] != [w; 3]) {
                return idx + 1;
            }
        }
        0
    }

    /// Runs one token at `pos` through every layer on slot 0. Position 0 starts a new sequence.
    fn advance(&mut self, token: u32, pos: usize) -> Result<(), ModelError> {
        self.advance_slot(0, token, pos)
    }

    /// Runs one token at `pos` through every layer on `slot`. Position 0 starts a new sequence.
    fn advance_slot(&mut self, slot: usize, token: u32, pos: usize) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        if token as usize >= self.cfg.vocab_size {
            return Err(ModelError::Capacity(format!(
                "token id {token} is outside the vocabulary of {}",
                self.cfg.vocab_size
            )));
        }
        if pos >= self.max_seq {
            return Err(ModelError::Capacity(format!(
                "position {pos} is outside the history of {} positions",
                self.max_seq
            )));
        }
        if pos == 0 {
            self.reset_slot(slot)?;
        } else if pos != self.slots[slot].cached {
            return Err(ModelError::Capacity(format!(
                "position {pos} is out of order: the next position is {}, and only position 0 starts over",
                self.slots[slot].cached
            )));
        }
        if slot == 0 {
            self.flush_deferred_mtp_slot0()?;
        }
        let use_mrope = !self.slots[slot].pos_thw.is_empty();
        let rope_pos = if use_mrope { self.slots[slot].effective_text_pos(pos)? as usize } else { pos };
        let next_coord = if use_mrope { Some([rope_pos as u32; 3]) } else { None };
        let can_shift = self.slots[slot].can_use_shifted_rope(pos, self.cfg.indexer_compress_ratio);
        let can_shift_mtp = pos > 0 && self.slots[slot].can_use_shifted_rope(pos - 1, self.cfg.indexer_compress_ratio);
        let mtp_rope_pos = if use_mrope && pos > 0 {
            self.slots[slot].effective_text_pos(pos - 1)? as usize
        } else {
            pos.saturating_sub(1)
        };
        let result = (|| -> Result<(), ModelError> {
            let cfg = &self.cfg;
            let embed = self.embed;
            let final_mixer = &self.final_mixer;
            let layers = &self.layers;
            let ops = &mut self.ops;
            let s = &mut self.slots[slot];
            let passes = &mut s.passes;
            let history = &mut s.history;
            let pos_thw = &mut s.pos_thw;

            if let Some(coord) = next_coord {
                pos_thw.push(coord);
            }
            history.push(token);
            let tap_layers: Vec<usize> = if slot == 0 && self.dflash_active {
                self.dflash.as_deref().map_or_else(Vec::new, |d| d.tap_layers().to_vec())
            } else {
                Vec::new()
            };
            let fast = if can_shift && slot == 0 {
                ops.step_one(cfg, embed, layers, final_mixer, passes, history, token, pos, rope_pos, &tap_layers)
            } else {
                None
            };
            let (last, streams, tapped) = if let Some(res) = fast {
                res?
            } else {
                let mut streams = ops.embed(embed, token, cfg)?;
                let mut captured: Vec<Option<O::V>> = vec![None; tap_layers.len()];
                for i in 0..layers.len() {
                    let layer = &layers[i];
                    let pass = &mut passes[i];
                    if let Some(ple) = &layer.ple {
                        ops.ple_step(cfg, ple, pass, history, &mut streams)?;
                    }
                    let x = ops.hc_mix(cfg, &layer.attn_mixer, &streams)?;
                    let y = match &layer.attention {
                        Attention::Linear(w) => ops.linear_attention_step(cfg, w, pass, &x)?,
                        Attention::Full(w) if use_mrope => {
                            ops.full_attention_step_mrope(cfg, w, pass, &x, pos, pos_thw)?
                        }
                        Attention::Full(w) => ops.full_attention_step(cfg, w, pass, &x, pos)?,
                    };
                    for (tap_slot, &target_l) in tap_layers.iter().enumerate() {
                        if target_l == i {
                            captured[tap_slot] = Some(x.clone());
                        }
                    }
                    streams = ops.hc_inject(cfg, &layer.attn_mixer, &streams, &y)?;
                    let x = ops.hc_mix(cfg, &layer.mlp_mixer, &streams)?;
                    let y = ops.moe_step(cfg, &layer.moe, &x)?;
                    streams = ops.hc_inject(cfg, &layer.mlp_mixer, &streams, &y)?;
                }
                let tapped = if tap_layers.is_empty() {
                    None
                } else {
                    let ordered: Vec<O::V> = captured.into_iter().map(|v| v.expect("tapped layer ran")).collect();
                    Some(ops.pack_tapped(&ordered)?)
                };
                let last = ops.final_mix(cfg, final_mixer, &streams)?;
                (last, streams, tapped)
            };
            if slot == 0 {
                if self.dflash_active {
                    if let (Some(df), Some(t)) = (self.dflash.as_deref_mut(), tapped.as_ref()) {
                        df.ingest_context(t, pos, 1)?;
                    }
                }
                if self.mtp_active {
                    if let (Some(prev), Some(mtp_w), Some(mtp_p)) =
                        (s.last_streams.as_ref(), self.mtp.as_ref(), s.mtp_pass.as_mut())
                    {
                        if use_mrope {
                            if let Some(res) = can_shift_mtp
                                .then(|| {
                                    ops.mtp_step_one_shifted(
                                        cfg,
                                        embed,
                                        mtp_w,
                                        mtp_p,
                                        prev,
                                        token,
                                        pos - 1,
                                        mtp_rope_pos,
                                    )
                                })
                                .flatten()
                            {
                                let _ = res?;
                            } else {
                                let _ =
                                    ops.mtp_step_one_mrope(cfg, embed, mtp_w, mtp_p, prev, token, pos - 1, pos_thw)?;
                            }
                        } else {
                            let _ = ops.mtp_step_one(cfg, embed, mtp_w, mtp_p, prev, token, pos - 1)?;
                        }
                        s.mtp_cached = pos;
                    }
                }
            }
            let keep = cfg.ngram_size.saturating_sub(1);
            if history.len() > keep {
                let drop = history.len() - keep;
                history.drain(..drop);
            }
            s.last = Some(last);
            s.last_streams = Some(streams);
            s.cached = pos + 1;
            Ok(())
        })();
        if result.is_err() {
            self.forget_slot(slot);
        }
        result
    }

    /// Forgets `slot`'s sequence after a failed token: `ModelError::Device` says a half-finished
    /// position must not be reused, and a half-finished pass must not be extended.
    fn forget_slot(&mut self, slot: usize) {
        let ops = &mut self.ops;
        let s = &mut self.slots[slot];
        s.history.clear();
        s.pos_thw.clear();
        s.rope_delta = 0;
        s.uniform_mrope_from = 0;
        s.cached = 0;
        s.mtp_cached = 0;
        s.last = None;
        s.last_streams = None;
        s.deferred_mtp = None;
        for pass in s.passes.iter_mut() {
            let _ = ops.reset_pass(pass);
        }
        if let Some(mtp_pass) = s.mtp_pass.as_mut() {
            let _ = ops.reset_pass(mtp_pass);
        }
        if slot == 0 {
            if let Some(df) = self.dflash.as_deref_mut() {
                let _ = df.reset();
            }
        }
    }

    fn forget(&mut self) {
        self.forget_slot(0);
    }

    /// Ensures `slot.last` is populated from `slot.last_streams` when needed (for instance
    /// immediately after a verified speculative batch).
    fn ensure_last_slot(&mut self, slot: usize) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        if self.slots[slot].last.is_none() {
            let Some(streams) = self.slots[slot].last_streams.as_ref() else {
                return Err(ModelError::Capacity("no token has been fed yet".into()));
            };
            self.slots[slot].last = Some(self.ops.final_mix(&self.cfg, &self.final_mixer, streams)?);
        }
        Ok(())
    }

    /// Scores every token of the vocabulary from `slot`'s last hidden state.
    fn logits_slot(&mut self, slot: usize) -> Result<Vec<f32>, ModelError> {
        self.ensure_last_slot(slot)?;
        let last = self.slots[slot].last.as_ref().expect("set by ensure_last_slot");
        self.ops.lm_head(&self.cfg, self.unembed, last)
    }

    fn logits(&mut self) -> Result<Vec<f32>, ModelError> {
        self.logits_slot(0)
    }

    /// Picks the next token on `slot` using `sampler`, preferring device-side argmax or
    /// top-`k` extraction when `sampler` does not need the full vocabulary.
    pub fn sample_next_slot(&mut self, slot: usize, sampler: &mut Sampler) -> Result<u32, ModelError> {
        self.ensure_last_slot(slot)?;
        let last = self.slots[slot].last.as_ref().expect("set by ensure_last_slot");
        if sampler.is_greedy() {
            return self.ops.lm_head_argmax(&self.cfg, self.unembed, last);
        }
        if let Some(k) = sampler.penalized_top_k() {
            let presence = sampler.presence_penalty_state();
            if let Some(pairs) = self.ops.lm_head_topk(&self.cfg, self.unembed, last, k, presence)? {
                return Ok(sampler.pick_from_adjusted_top(&pairs));
            }
        }
        let scores = self.ops.lm_head(&self.cfg, self.unembed, last)?;
        Ok(sampler.pick(&scores))
    }

    fn sample_next(&mut self, sampler: &mut Sampler) -> Result<u32, ModelError> {
        self.sample_next_slot(0, sampler)
    }

    /// Feeds a batch of consecutive tokens on slot 0 without scoring anything.
    pub fn feed(&mut self, tokens: &[u32], pos: usize) -> Result<(), ModelError> {
        self.feed_slot(0, tokens, pos)
    }

    /// Feeds a batch of consecutive tokens on `slot` without scoring anything.
    pub fn feed_slot(&mut self, slot: usize, tokens: &[u32], pos: usize) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        if tokens.is_empty() {
            return Err(ModelError::Capacity("an empty batch of tokens".into()));
        }
        if pos >= self.max_seq || tokens.len() > self.max_seq - pos {
            return Err(ModelError::Capacity(format!(
                "position {} is outside the history of {} positions",
                pos + tokens.len() - 1,
                self.max_seq
            )));
        }
        // Reject the whole batch before any token advances, so a bad tail leaves the
        // sequence where it was.
        if pos != 0 && pos != self.slots[slot].cached {
            return Err(ModelError::Capacity(format!(
                "position {pos} is out of order: the next position is {}, and only position 0 starts over",
                self.slots[slot].cached
            )));
        }
        for &token in tokens {
            if token as usize >= self.cfg.vocab_size {
                return Err(ModelError::Capacity(format!(
                    "token id {token} is outside the vocabulary of {}",
                    self.cfg.vocab_size
                )));
            }
        }
        if tokens.len() > 1 {
            if pos == 0 {
                self.reset_slot(slot)?;
            } else if slot == 0 {
                self.flush_deferred_mtp_slot0()?;
            }
            if self.slots[slot].pos_thw.is_empty() {
                let s = &mut self.slots[slot];
                let mtp_arg = if slot == 0 && self.mtp_active {
                    match (self.mtp.as_ref(), s.mtp_pass.as_mut()) {
                        (Some(weights), Some(pass)) => {
                            Some(MtpFeed { weights, pass, prev_streams: s.last_streams.as_ref(), pos: s.mtp_cached })
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let dflash_arg = if slot == 0 && self.dflash_active { self.dflash.as_deref_mut() } else { None };
                if let Some(res) = self.ops.feed_batch(
                    &self.cfg,
                    self.embed,
                    &self.layers,
                    &self.final_mixer,
                    &mut s.passes,
                    &s.history,
                    tokens,
                    pos,
                    mtp_arg,
                    dflash_arg,
                ) {
                    match res {
                        Ok((last, last_streams)) => {
                            Self::push_history(&mut s.history, tokens, self.cfg.ngram_size.saturating_sub(1));
                            s.last = Some(last);
                            s.last_streams = Some(last_streams);
                            s.cached = pos + tokens.len();
                            if slot == 0 && self.mtp_active {
                                s.mtp_cached = s.cached.saturating_sub(1);
                            }
                            return Ok(());
                        }
                        Err(e) => {
                            self.forget_slot(slot);
                            return Err(e);
                        }
                    }
                }
            }
        }
        for (i, &token) in tokens.iter().enumerate() {
            self.advance_slot(slot, token, pos + i)?;
        }
        Ok(())
    }

    /// Feeds a batch of consecutive tokens containing image and/or video placeholder tokens
    /// starting at `pos` on slot 0.
    pub fn feed_multimodal(
        &mut self,
        tokens: &[u32],
        pos: usize,
        image_embeds: &[f32],
        image_grids: &[GridThw],
        video_embeds: &[f32],
        video_grids: &[GridThw],
    ) -> Result<(), ModelError> {
        self.feed_slot_multimodal(0, tokens, pos, image_embeds, image_grids, video_embeds, video_grids)
    }

    /// Feeds a batch of consecutive tokens containing image and/or video placeholder tokens
    /// starting at `pos` on `slot`.
    #[allow(clippy::too_many_arguments)]
    pub fn feed_slot_multimodal(
        &mut self,
        slot: usize,
        tokens: &[u32],
        pos: usize,
        image_embeds: &[f32],
        image_grids: &[GridThw],
        video_embeds: &[f32],
        video_grids: &[GridThw],
    ) -> Result<(), ModelError> {
        self.check_slot(slot)?;
        let Some(vis) = self.cfg.vision else {
            return Err(ModelError::Unsupported("this model has no vision configuration".into()));
        };
        if tokens.is_empty() {
            return Err(ModelError::Capacity("an empty batch of tokens".into()));
        }
        if pos >= self.max_seq || tokens.len() > self.max_seq - pos {
            return Err(ModelError::Capacity(format!(
                "position {} is outside the history of {} positions",
                pos + tokens.len() - 1,
                self.max_seq
            )));
        }
        if pos != 0 && pos != self.slots[slot].cached {
            return Err(ModelError::Capacity(format!(
                "position {pos} is out of order: the next position is {}, and only position 0 starts over",
                self.slots[slot].cached
            )));
        }
        for &token in tokens {
            if token as usize >= self.cfg.vocab_size {
                return Err(ModelError::Capacity(format!(
                    "token id {token} is outside the vocabulary of {}",
                    self.cfg.vocab_size
                )));
            }
        }
        let start_rope_pos = if pos == 0 { 0 } else { self.slots[slot].effective_text_pos(pos)? };
        let rope_index = compute_rope_index(tokens, &vis, image_grids, video_grids, start_rope_pos)?;
        let hidden = self.cfg.hidden_size;
        let expected_img = rope_index
            .image_tokens
            .checked_mul(hidden)
            .ok_or_else(|| ModelError::Format("image embedding length overflows".into()))?;
        if image_embeds.len() != expected_img {
            return Err(ModelError::Format(format!(
                "image_embeds has {} floats, expected {expected_img} ({} image tokens x {hidden})",
                image_embeds.len(),
                rope_index.image_tokens
            )));
        }
        let expected_vid = rope_index
            .video_tokens
            .checked_mul(hidden)
            .ok_or_else(|| ModelError::Format("video embedding length overflows".into()))?;
        if video_embeds.len() != expected_vid {
            return Err(ModelError::Format(format!(
                "video_embeds has {} floats, expected {expected_vid} ({} video tokens x {hidden})",
                video_embeds.len(),
                rope_index.video_tokens
            )));
        }
        if pos == 0 {
            self.reset_slot(slot)?;
        } else if slot == 0 {
            self.flush_deferred_mtp_slot0()?;
        }
        let result = (|| -> Result<(), ModelError> {
            let cfg = &self.cfg;
            let embed = self.embed;
            let final_mixer = &self.final_mixer;
            let layers = &self.layers;
            let ops = &mut self.ops;
            let s = &mut self.slots[slot];
            let passes = &mut s.passes;
            let history = &mut s.history;
            let pos_thw = &mut s.pos_thw;

            if pos_thw.len() < pos {
                pos_thw.try_reserve(pos - pos_thw.len() + tokens.len()).map_err(|_| {
                    ModelError::Capacity(format!("out of memory allocating {} mRoPE positions", pos + tokens.len()))
                })?;
                for p in pos_thw.len()..pos {
                    pos_thw.push([p as u32; 3]);
                }
            } else {
                pos_thw.try_reserve(tokens.len()).map_err(|_| {
                    ModelError::Capacity(format!("out of memory reserving {} mRoPE positions", tokens.len()))
                })?;
            }

            if tokens.len() > 1 {
                let before_len = pos_thw.len();
                pos_thw.extend_from_slice(&rope_index.positions);
                let mtp_arg = if slot == 0 && self.mtp_active {
                    match (self.mtp.as_ref(), s.mtp_pass.as_mut()) {
                        (Some(weights), Some(pass)) => {
                            Some(MtpFeed { weights, pass, prev_streams: s.last_streams.as_ref(), pos: s.mtp_cached })
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let dflash_arg = if slot == 0 && self.dflash_active { self.dflash.as_deref_mut() } else { None };
                if let Some(res) = ops.feed_multimodal_batch(
                    cfg,
                    embed,
                    layers,
                    final_mixer,
                    passes,
                    history,
                    tokens,
                    pos,
                    pos_thw,
                    image_embeds,
                    video_embeds,
                    mtp_arg,
                    dflash_arg,
                ) {
                    let (last, last_streams) = res?;
                    Self::push_history(history, tokens, cfg.ngram_size.saturating_sub(1));
                    s.last = Some(last);
                    s.last_streams = Some(last_streams);
                    s.cached = pos + tokens.len();
                    if slot == 0 && self.mtp_active {
                        s.mtp_cached = s.cached.saturating_sub(1);
                    }
                    s.rope_delta = (rope_index.max_pos as i64 + 1) - (s.cached as i64);
                    s.uniform_mrope_from = Self::compute_uniform_mrope_from(pos_thw, s.rope_delta);
                    return Ok(());
                }
                pos_thw.truncate(before_len);
            }

            let tap_layers: Vec<usize> = if slot == 0 && self.dflash_active {
                self.dflash.as_deref().map_or_else(Vec::new, |d| d.tap_layers().to_vec())
            } else {
                Vec::new()
            };
            let keep = cfg.ngram_size.saturating_sub(1);
            let mut img_cursor = 0usize;
            let mut vid_cursor = 0usize;

            for (i, &token) in tokens.iter().enumerate() {
                let cur_pos = pos + i;
                pos_thw.push(rope_index.positions[i]);
                history.push(token);

                let mut streams = if token == vis.image_token_id {
                    let row = &image_embeds[img_cursor * hidden..(img_cursor + 1) * hidden];
                    img_cursor += 1;
                    ops.embed_vector(row, cfg)?
                } else if token == vis.video_token_id {
                    let row = &video_embeds[vid_cursor * hidden..(vid_cursor + 1) * hidden];
                    vid_cursor += 1;
                    ops.embed_vector(row, cfg)?
                } else {
                    ops.embed(embed, token, cfg)?
                };

                let mut captured: Vec<Option<O::V>> = vec![None; tap_layers.len()];
                for l in 0..layers.len() {
                    let layer = &layers[l];
                    let pass = &mut passes[l];
                    if let Some(ple) = &layer.ple {
                        ops.ple_step(cfg, ple, pass, history, &mut streams)?;
                    }
                    let x = ops.hc_mix(cfg, &layer.attn_mixer, &streams)?;
                    let y = match &layer.attention {
                        Attention::Linear(w) => ops.linear_attention_step(cfg, w, pass, &x)?,
                        Attention::Full(w) => ops.full_attention_step_mrope(cfg, w, pass, &x, cur_pos, pos_thw)?,
                    };
                    for (tap_slot, &target_l) in tap_layers.iter().enumerate() {
                        if target_l == l {
                            captured[tap_slot] = Some(x.clone());
                        }
                    }
                    streams = ops.hc_inject(cfg, &layer.attn_mixer, &streams, &y)?;
                    let x = ops.hc_mix(cfg, &layer.mlp_mixer, &streams)?;
                    let y = ops.moe_step(cfg, &layer.moe, &x)?;
                    streams = ops.hc_inject(cfg, &layer.mlp_mixer, &streams, &y)?;
                }
                if slot == 0 {
                    if self.dflash_active {
                        if let Some(df) = self.dflash.as_deref_mut() {
                            let ordered: Vec<O::V> =
                                captured.into_iter().map(|v| v.expect("tapped layer ran")).collect();
                            let tapped = ops.pack_tapped(&ordered)?;
                            df.ingest_context(&tapped, cur_pos, 1)?;
                        }
                    }
                    if self.mtp_active {
                        if let (Some(prev), Some(mtp_w), Some(mtp_p)) =
                            (s.last_streams.as_ref(), self.mtp.as_ref(), s.mtp_pass.as_mut())
                        {
                            let _ =
                                ops.mtp_step_one_mrope(cfg, embed, mtp_w, mtp_p, prev, token, cur_pos - 1, pos_thw)?;
                            s.mtp_cached = cur_pos;
                        }
                    }
                }
                if history.len() > keep {
                    let drop = history.len() - keep;
                    history.drain(..drop);
                }
                if i + 1 == tokens.len() {
                    s.last = Some(ops.final_mix(cfg, final_mixer, &streams)?);
                } else {
                    s.last = None;
                }
                s.last_streams = Some(streams);
                s.cached = cur_pos + 1;
            }
            s.rope_delta = (rope_index.max_pos as i64 + 1) - (s.cached as i64);
            s.uniform_mrope_from = Self::compute_uniform_mrope_from(pos_thw, s.rope_delta);
            Ok(())
        })();
        if result.is_err() {
            self.forget_slot(slot);
        }
        result
    }

    /// Advances each `(slot, token)` pair by one decode step at that slot's current
    /// `slot_next_position(slot)`, leaving each slot's last hidden state ready for
    /// `next_scores_slot` or `sample_next_slot`.
    ///
    /// When `steps.len() > 1` and every participating slot is in the uniform scalar-RoPE
    /// regime, delegates to `Qwen4Ops::step_batch_slots` so GPU backends read the model
    /// weights once across the entire batch; otherwise falls back to stepping each slot
    /// sequentially (the CPU oracle path).
    pub fn decode_slots_advance(&mut self, steps: &[(usize, u32)]) -> Result<(), ModelError> {
        if steps.is_empty() {
            return Err(ModelError::Capacity("decode_slots requires at least one slot".into()));
        }
        let mut seen = vec![false; self.slots.len()];
        let mut meta: Vec<(usize, u32, usize, usize, bool)> = Vec::with_capacity(steps.len());
        let mut all_uniform = true;
        for &(slot, token) in steps {
            self.check_slot(slot)?;
            if seen[slot] {
                return Err(ModelError::Capacity(format!("duplicate slot {slot} in decode_slots batch")));
            }
            seen[slot] = true;
            if token as usize >= self.cfg.vocab_size {
                return Err(ModelError::Capacity(format!(
                    "token id {token} is outside the vocabulary of {}",
                    self.cfg.vocab_size
                )));
            }
            if slot == 0 && self.mtp_active && steps.len() > 1 {
                return Err(ModelError::Unsupported(
                    "decode_slots requires MTP to be inactive when decoding multiple slots".into(),
                ));
            }
            let s = &self.slots[slot];
            let pos = s.cached;
            if pos >= self.max_seq {
                return Err(ModelError::Capacity(format!(
                    "position {pos} is outside the history of {} positions",
                    self.max_seq
                )));
            }
            let use_mrope = !s.pos_thw.is_empty();
            let rope_pos = if use_mrope { s.effective_text_pos(pos)? as usize } else { pos };
            if !s.can_use_shifted_rope(pos, self.cfg.indexer_compress_ratio) || (slot == 0 && self.dflash_active) {
                all_uniform = false;
            }
            meta.push((slot, token, pos, rope_pos, use_mrope));
        }

        if steps.len() > 1 && all_uniform {
            // Prepare PLE windows per requested step before borrowing disjoint slot passes.
            let mut order: Vec<usize> = (0..meta.len()).collect();
            order.sort_unstable_by_key(|&i| meta[i].0);
            let windows: Vec<Vec<u32>> = order
                .iter()
                .map(|&orig_i| {
                    let (slot, token, _, _, _) = meta[orig_i];
                    let mut w = Vec::with_capacity(self.slots[slot].history.len() + 1);
                    w.extend_from_slice(&self.slots[slot].history);
                    w.push(token);
                    w
                })
                .collect();

            // Borrow disjoint `&mut [O::Pass]` slices in ascending slot order using safe `split_at_mut`.
            let batch_res = {
                let mut rest = self.slots.as_mut_slice();
                let mut base = 0usize;
                let mut slot_steps: Vec<SlotStep<'_, O::Pass>> = Vec::with_capacity(order.len());
                for (sorted_i, &orig_i) in order.iter().enumerate() {
                    let (slot, token, pos, rope_pos, _) = meta[orig_i];
                    let rel = slot - base;
                    let (_, tail) = rest.split_at_mut(rel);
                    let (head, after) = tail.split_first_mut().expect("validated unique sorted slot index");
                    rest = after;
                    base = slot + 1;
                    slot_steps.push(SlotStep {
                        passes: &mut head.passes,
                        window: &windows[sorted_i],
                        token,
                        pos,
                        rope_pos,
                    });
                }
                self.ops.step_batch_slots(&self.cfg, self.embed, &self.layers, &self.final_mixer, &mut slot_steps)
            };

            if let Some(res) = batch_res {
                match res {
                    Ok(outputs) => {
                        if outputs.len() != order.len() {
                            for &(slot, _, _, _, _) in &meta {
                                self.forget_slot(slot);
                            }
                            return Err(ModelError::Device(format!(
                                "step_batch_slots returned {} outputs for {} slots",
                                outputs.len(),
                                order.len()
                            )));
                        }
                        let keep = self.cfg.ngram_size.saturating_sub(1);
                        for (orig_i, (last, streams)) in order.into_iter().zip(outputs) {
                            let (slot, token, pos, rope_pos, use_mrope) = meta[orig_i];
                            let s = &mut self.slots[slot];
                            if use_mrope {
                                s.pos_thw.push([rope_pos as u32; 3]);
                            }
                            Self::push_history(&mut s.history, &[token], keep);
                            s.last = Some(last);
                            s.last_streams = Some(streams);
                            s.cached = pos + 1;
                        }
                        return Ok(());
                    }
                    Err(e) => {
                        for &(slot, _, _, _, _) in &meta {
                            self.forget_slot(slot);
                        }
                        return Err(e);
                    }
                }
            }
        }

        for &(slot, token, pos, _, _) in &meta {
            self.advance_slot(slot, token, pos)?;
        }
        Ok(())
    }

    /// Picks the next token on each `(slot, sampler)` pair, sharing one batched `lm_head`
    /// read across all slots when the backend supports `Qwen4Ops::lm_head_batch`.
    pub fn sample_slots(&mut self, targets: &mut [(usize, &mut Sampler)]) -> Result<Vec<u32>, ModelError> {
        if targets.is_empty() {
            return Ok(Vec::new());
        }
        if targets.len() == 1 {
            let (slot, ref mut sampler) = targets[0];
            return Ok(vec![self.sample_next_slot(slot, sampler)?]);
        }
        for &(slot, _) in targets.iter() {
            self.ensure_last_slot(slot)?;
        }
        let batch_out = {
            let xs: Vec<&O::V> = targets
                .iter()
                .map(|&(slot, _)| self.slots[slot].last.as_ref().expect("set by ensure_last_slot"))
                .collect();
            let reqs: Vec<LmHeadReq<'_>> = targets
                .iter()
                .map(|(_, s)| {
                    if s.is_greedy() {
                        LmHeadReq::Argmax
                    } else if let Some(k) = s.penalized_top_k() {
                        LmHeadReq::TopK { k, presence: s.presence_penalty_state() }
                    } else {
                        LmHeadReq::Full
                    }
                })
                .collect();
            self.ops.lm_head_batch(&self.cfg, self.unembed, &xs, &reqs)
        };
        if let Some(res) = batch_out {
            let outputs = res?;
            if outputs.len() != targets.len() {
                return Err(ModelError::Device(format!(
                    "lm_head_batch returned {} outputs for {} slots",
                    outputs.len(),
                    targets.len()
                )));
            }
            let mut picked = Vec::with_capacity(targets.len());
            for ((_, sampler), out) in targets.iter_mut().zip(outputs) {
                let tok = match out {
                    LmHeadOut::Argmax(id) => id,
                    LmHeadOut::TopK(pairs) => sampler.pick_from_adjusted_top(&pairs),
                    LmHeadOut::Full(scores) => sampler.pick(&scores),
                };
                picked.push(tok);
            }
            return Ok(picked);
        }
        let mut picked = Vec::with_capacity(targets.len());
        for (slot, sampler) in targets.iter_mut() {
            picked.push(self.sample_next_slot(*slot, sampler)?);
        }
        Ok(picked)
    }

    /// Advances each `(slot, token)` pair by one decode step and returns each slot's
    /// vocabulary logits in the same order as `steps`.
    pub fn decode_slots(&mut self, steps: &[(usize, u32)]) -> Result<Vec<Vec<f32>>, ModelError> {
        self.decode_slots_advance(steps)?;
        if steps.len() >= 2 {
            for &(slot, _) in steps {
                self.ensure_last_slot(slot)?;
            }
            let xs: Vec<&O::V> = steps
                .iter()
                .map(|&(slot, _)| self.slots[slot].last.as_ref().expect("set by ensure_last_slot"))
                .collect();
            let reqs: Vec<LmHeadReq<'_>> = (0..steps.len()).map(|_| LmHeadReq::Full).collect();
            if let Some(res) = self.ops.lm_head_batch(&self.cfg, self.unembed, &xs, &reqs) {
                let outputs = res?;
                if outputs.len() != steps.len() {
                    return Err(ModelError::Device(format!(
                        "lm_head_batch returned {} outputs for {} slots",
                        outputs.len(),
                        steps.len()
                    )));
                }
                let mut out = Vec::with_capacity(steps.len());
                for item in outputs {
                    match item {
                        LmHeadOut::Full(scores) => out.push(scores),
                        _ => {
                            return Err(ModelError::Device(
                                "lm_head_batch returned non-Full output for LmHeadReq::Full".into(),
                            ));
                        }
                    }
                }
                return Ok(out);
            }
        }
        let mut out = Vec::with_capacity(steps.len());
        for &(slot, _) in steps {
            out.push(self.logits_slot(slot)?);
        }
        Ok(out)
    }

    fn push_history(history: &mut Vec<u32>, tokens: &[u32], keep: usize) {
        if keep == 0 {
            history.clear();
        } else if tokens.len() >= keep {
            history.clear();
            history.extend_from_slice(&tokens[tokens.len() - keep..]);
        } else {
            history.extend_from_slice(tokens);
            if history.len() > keep {
                let drop = history.len() - keep;
                history.drain(..drop);
            }
        }
    }

    /// Proposes `k` (`1..=MAX_DRAFT`) greedy draft tokens using the built-in MTP head after
    /// `next` (which will be fed at `pos`). If `deferred_catchup` holds accepted `(streams, tokens)`
    /// from the immediately preceding verify sweep, folds them into a single batched MTP pass
    /// together with `(prev_streams, next)`. Leaves `mtp_pass` advanced through `(streams[pos-1], next)`
    /// at position `pos - 1` (`mtp_cached == pos`), with any tentative drafts beyond `pos` unwound.
    fn draft_mtp(
        &mut self,
        next: u32,
        pos: usize,
        k: usize,
        deferred_catchup: Option<(Vec<O::Streams>, Vec<u32>, usize)>,
    ) -> Result<Vec<u32>, ModelError> {
        let Some(prev_streams) = self.slots[0].last_streams.clone() else {
            return Err(ModelError::Capacity("MTP drafting requires a fed token".into()));
        };
        let use_mrope = !self.slots[0].pos_thw.is_empty();
        let mtp_start_pos = deferred_catchup.as_ref().map_or(pos - 1, |(_, _, c_pos)| *c_pos);
        let can_shift_mtp = self.slots[0].can_use_shifted_rope(mtp_start_pos, self.cfg.indexer_compress_ratio);
        let mtp_rope_pos = if use_mrope { self.slots[0].effective_text_pos(pos - 1)? as usize } else { pos - 1 };
        let c_rope_pos =
            if use_mrope { self.slots[0].effective_text_pos(mtp_start_pos)? as usize } else { mtp_start_pos };
        let mtp_pos = if use_mrope && !can_shift_mtp {
            let mut v = self.slots[0].pos_thw.clone();
            for j in 0..k {
                let eff = self.slots[0].effective_text_pos(pos + j)?;
                v.push([eff; 3]);
            }
            v
        } else {
            Vec::new()
        };
        let slot0 = &mut self.slots[0];
        let (Some(mtp_w), Some(mtp_pass)) = (self.mtp.as_ref(), slot0.mtp_pass.as_mut()) else {
            return Err(ModelError::Unsupported("this model has no MTP head".into()));
        };
        let slot_pos_thw = &slot0.pos_thw;
        let slot_rope_delta = slot0.rope_delta;
        let slot_mtp_cached = &mut slot0.mtp_cached;
        let result = (|| -> Result<Vec<u32>, ModelError> {
            let mut drafts = Vec::with_capacity(k);
            // Step 0 uses true main-model streams[pos-1] and the already-accepted `next`:
            // this slot in `mtp_pass` stays valid even if every draft is rejected.
            let mut used_fast_mtp = !use_mrope;
            let mut cur_streams = if use_mrope {
                let fast = if can_shift_mtp {
                    match &deferred_catchup {
                        Some((c_streams, c_tokens, c_pos)) if !c_tokens.is_empty() => {
                            let mut all_s = c_streams.clone();
                            let mut all_t = c_tokens.clone();
                            all_s.push(prev_streams.clone());
                            all_t.push(next);
                            self.ops.mtp_catchup_and_step_shifted(
                                &self.cfg, self.embed, mtp_w, mtp_pass, &all_s, &all_t, *c_pos, c_rope_pos,
                            )
                        }
                        _ => self.ops.mtp_step_one_shifted(
                            &self.cfg,
                            self.embed,
                            mtp_w,
                            mtp_pass,
                            &prev_streams,
                            next,
                            pos - 1,
                            mtp_rope_pos,
                        ),
                    }
                } else {
                    None
                };
                if let Some(res) = fast {
                    used_fast_mtp = true;
                    res?
                } else {
                    let full_mtp_pos = if mtp_pos.is_empty() {
                        let mut v = slot_pos_thw.clone();
                        for j in 0..k {
                            let eff = (pos + j) as i64 + slot_rope_delta;
                            v.push([eff as u32; 3]);
                        }
                        v
                    } else {
                        mtp_pos.clone()
                    };
                    if let Some((c_streams, c_tokens, c_pos)) = deferred_catchup {
                        for (i, (s, &tok)) in c_streams.iter().zip(&c_tokens).enumerate() {
                            let _ = self.ops.mtp_step_one_mrope(
                                &self.cfg,
                                self.embed,
                                mtp_w,
                                mtp_pass,
                                s,
                                tok,
                                c_pos + i,
                                &full_mtp_pos,
                            )?;
                        }
                    }
                    self.ops.mtp_step_one_mrope(
                        &self.cfg,
                        self.embed,
                        mtp_w,
                        mtp_pass,
                        &prev_streams,
                        next,
                        pos - 1,
                        &full_mtp_pos,
                    )?
                }
            } else {
                match deferred_catchup {
                    Some((mut c_streams, mut c_tokens, c_pos)) if !c_tokens.is_empty() => {
                        c_streams.push(prev_streams);
                        c_tokens.push(next);
                        self.ops.mtp_catchup_and_step(
                            &self.cfg, self.embed, mtp_w, mtp_pass, &c_streams, &c_tokens, c_pos,
                        )?
                    }
                    _ => self.ops.mtp_step_one(&self.cfg, self.embed, mtp_w, mtp_pass, &prev_streams, next, pos - 1)?,
                }
            };
            *slot_mtp_cached = pos;
            let snap = if k > 1 { Some(self.ops.snapshot_pass(&self.cfg, mtp_pass)?) } else { None };
            let h0 = self.ops.final_mix(&self.cfg, &mtp_w.final_mixer, &cur_streams)?;
            let mut d = self.ops.lm_head_argmax(&self.cfg, self.unembed, &h0)?;
            drafts.push(d);
            for j in 1..k {
                cur_streams = if use_mrope {
                    if used_fast_mtp {
                        if let Some(res) = self.ops.mtp_step_one_shifted(
                            &self.cfg,
                            self.embed,
                            mtp_w,
                            mtp_pass,
                            &cur_streams,
                            d,
                            pos - 1 + j,
                            mtp_rope_pos + j,
                        ) {
                            res?
                        } else {
                            let mut v = slot_pos_thw.clone();
                            for m in 0..k {
                                v.push([((pos + m) as i64 + slot_rope_delta) as u32; 3]);
                            }
                            self.ops.mtp_step_one_mrope(
                                &self.cfg,
                                self.embed,
                                mtp_w,
                                mtp_pass,
                                &cur_streams,
                                d,
                                pos - 1 + j,
                                &v,
                            )?
                        }
                    } else {
                        let full_mtp_pos = if mtp_pos.is_empty() {
                            let mut v = slot_pos_thw.clone();
                            for m in 0..k {
                                v.push([((pos + m) as i64 + slot_rope_delta) as u32; 3]);
                            }
                            v
                        } else {
                            mtp_pos.clone()
                        };
                        self.ops.mtp_step_one_mrope(
                            &self.cfg,
                            self.embed,
                            mtp_w,
                            mtp_pass,
                            &cur_streams,
                            d,
                            pos - 1 + j,
                            &full_mtp_pos,
                        )?
                    }
                } else {
                    self.ops.mtp_step_one(&self.cfg, self.embed, mtp_w, mtp_pass, &cur_streams, d, pos - 1 + j)?
                };
                let hj = self.ops.final_mix(&self.cfg, &mtp_w.final_mixer, &cur_streams)?;
                d = self.ops.lm_head_argmax(&self.cfg, self.unembed, &hj)?;
                drafts.push(d);
            }
            if let Some(snap) = snap {
                self.ops.restore_pass(&self.cfg, mtp_pass, &snap)?;
            }
            Ok(drafts)
        })();
        if result.is_err() {
            self.forget();
        }
        result
    }

    /// Runs `batch` (`2..=MAX_DRAFT + 1` tokens) at `pos`, invokes `decide(&logits)` which
    /// returns `keep` (`1..=batch.len()`), and commits the first `keep` tokens while rolling
    /// back all mutable layer state for the rejected tail. When `return_catchup` is true and
    /// `keep > 1`, returns the accepted `(streams[..keep-1], batch[1..keep], pos)` so the caller
    /// can combine MTP catchup with the next draft step in one pass.
    #[allow(clippy::type_complexity)]
    fn verify_and_commit(
        &mut self,
        batch: &[u32],
        pos: usize,
        top_k: usize,
        picker: &mut TokenPicker<'_>,
        return_catchup: bool,
        decide: impl FnOnce(&mut TokenPicker<'_>, &VerifyLogits) -> usize,
    ) -> Result<Option<(Vec<O::Streams>, Vec<u32>, usize)>, ModelError> {
        debug_assert!(batch.len() >= 2 && batch.len() <= MAX_DRAFT + 1);
        let use_mrope = !self.slots[0].pos_thw.is_empty();
        let can_shift = self.slots[0].can_use_shifted_rope(pos, self.cfg.indexer_compress_ratio);
        let rope_pos = if use_mrope { self.slots[0].effective_text_pos(pos)? as usize } else { pos };
        let batch_coords = if use_mrope {
            let mut v = Vec::with_capacity(batch.len());
            for i in 0..batch.len() {
                v.push([self.slots[0].effective_text_pos(pos + i)?; 3]);
            }
            v
        } else {
            Vec::new()
        };
        let result = (|| -> Result<Option<(Vec<O::Streams>, Vec<u32>, usize)>, ModelError> {
            let keep_len = self.cfg.ngram_size.saturating_sub(1);
            let tap_layers: Vec<usize> = if self.dflash_active {
                self.dflash.as_deref().map_or_else(Vec::new, |d| d.tap_layers().to_vec())
            } else {
                Vec::new()
            };
            let presence = picker.presence();
            let maybe = if can_shift {
                let s = &mut self.slots[0];
                self.ops.verify_batch(
                    &self.cfg,
                    self.embed,
                    self.unembed,
                    &self.layers,
                    &self.final_mixer,
                    &mut s.passes,
                    &s.history,
                    batch,
                    pos,
                    rope_pos,
                    &tap_layers,
                    top_k,
                    presence,
                )
            } else {
                None
            };
            let (keep, streams, tapped) = match maybe {
                Some(res) => {
                    let verified = res?;
                    let keep = decide(picker, &verified.logits);
                    if keep == 0 || keep > batch.len() {
                        return Err(ModelError::Device(format!("verify keep {keep} outside 1..={}", batch.len())));
                    }
                    self.ops.commit_verify(&self.cfg, &mut self.slots[0].passes, keep)?;
                    if use_mrope {
                        self.slots[0].pos_thw.extend_from_slice(&batch_coords[..keep]);
                    }
                    (keep, verified.streams, verified.tapped)
                }
                None => {
                    // CPU oracle path: step one token at a time, saving a snapshot after each
                    // non-final token so rollback restores exact layer state.
                    let mut logits = Vec::with_capacity(batch.len() * self.cfg.vocab_size);
                    let mut streams_all = Vec::with_capacity(batch.len());
                    let mut tapped_rows = Vec::with_capacity(batch.len());
                    let mut snaps: Vec<Vec<O::Snapshot>> = Vec::with_capacity(batch.len() - 1);
                    let slot0 = &mut self.slots[0];
                    let mut cur_history = slot0.history.clone();
                    for (i, &tok) in batch.iter().enumerate() {
                        if use_mrope {
                            slot0.pos_thw.push(batch_coords[i]);
                        }
                        cur_history.push(tok);
                        let mut s = self.ops.embed(self.embed, tok, &self.cfg)?;
                        let mut captured: Vec<Option<O::V>> = vec![None; tap_layers.len()];
                        for (layer_idx, (layer, pass)) in self.layers.iter().zip(slot0.passes.iter_mut()).enumerate() {
                            if let Some(ple) = &layer.ple {
                                self.ops.ple_step(&self.cfg, ple, pass, &cur_history, &mut s)?;
                            }
                            let x = self.ops.hc_mix(&self.cfg, &layer.attn_mixer, &s)?;
                            let y = match &layer.attention {
                                Attention::Linear(w) => self.ops.linear_attention_step(&self.cfg, w, pass, &x)?,
                                Attention::Full(w) if use_mrope => self.ops.full_attention_step_mrope(
                                    &self.cfg,
                                    w,
                                    pass,
                                    &x,
                                    pos + i,
                                    &slot0.pos_thw,
                                )?,
                                Attention::Full(w) => self.ops.full_attention_step(&self.cfg, w, pass, &x, pos + i)?,
                            };
                            for (tap_slot, &target_l) in tap_layers.iter().enumerate() {
                                if target_l == layer_idx {
                                    captured[tap_slot] = Some(x.clone());
                                }
                            }
                            s = self.ops.hc_inject(&self.cfg, &layer.attn_mixer, &s, &y)?;
                            let x = self.ops.hc_mix(&self.cfg, &layer.mlp_mixer, &s)?;
                            let y = self.ops.moe_step(&self.cfg, &layer.moe, &x)?;
                            s = self.ops.hc_inject(&self.cfg, &layer.mlp_mixer, &s, &y)?;
                        }
                        if !tap_layers.is_empty() {
                            let ordered: Vec<O::V> =
                                captured.into_iter().map(|v| v.expect("tapped layer ran")).collect();
                            tapped_rows.push(self.ops.pack_tapped(&ordered)?);
                        }
                        if cur_history.len() > keep_len {
                            let drop = cur_history.len() - keep_len;
                            cur_history.drain(..drop);
                        }
                        let final_v = self.ops.final_mix(&self.cfg, &self.final_mixer, &s)?;
                        logits.extend_from_slice(&self.ops.lm_head(&self.cfg, self.unembed, &final_v)?);
                        streams_all.push(s);
                        if i + 1 < batch.len() {
                            let mut snap_row = Vec::with_capacity(slot0.passes.len());
                            for pass in &slot0.passes {
                                snap_row.push(self.ops.snapshot_pass(&self.cfg, pass)?);
                            }
                            snaps.push(snap_row);
                        }
                    }
                    let full = VerifyLogits::Full(logits);
                    let keep = decide(picker, &full);
                    if keep == 0 || keep > batch.len() {
                        return Err(ModelError::Device(format!("verify keep {keep} outside 1..={}", batch.len())));
                    }
                    if keep < batch.len() {
                        for (pass, saved) in slot0.passes.iter_mut().zip(&snaps[keep - 1]) {
                            self.ops.restore_pass(&self.cfg, pass, saved)?;
                        }
                        if use_mrope {
                            slot0.pos_thw.truncate(pos + keep);
                        }
                    }
                    let tapped =
                        if tap_layers.is_empty() { None } else { Some(self.ops.concat_tapped(&tapped_rows[..keep])?) };
                    (keep, streams_all, tapped)
                }
            };
            if self.dflash_active {
                if let (Some(df), Some(t)) = (self.dflash.as_deref_mut(), tapped.as_ref()) {
                    df.ingest_context(t, pos, keep)?;
                }
            }
            Self::push_history(&mut self.slots[0].history, &batch[..keep], keep_len);
            self.slots[0].cached = pos + keep;
            self.slots[0].last = None;
            self.slots[0].last_streams = Some(streams[keep - 1].clone());
            if return_catchup && self.mtp_active && keep > 1 {
                return Ok(Some((streams[..keep - 1].to_vec(), batch[1..keep].to_vec(), pos)));
            }
            Ok(None)
        })();
        if result.is_err() {
            self.forget();
        }
        result
    }

    /// Generates up to `max_new` tokens continuing `text`, using DFlash2 or the built-in MTP
    /// head when `guesses > 0`.
    ///
    /// Every draft token is checked against `pick`, so the generated token sequence matches
    /// single-token decoding for any deterministic or seeded `pick`. On return, the model has
    /// been fed all of `text` except its last token (unless `max_new == 0`).
    #[allow(clippy::too_many_arguments)]
    pub fn continue_drafted(
        &mut self,
        text: &mut Vec<u32>,
        max_new: usize,
        eos: u32,
        guesses: usize,
        pick: &mut dyn FnMut(&[f32]) -> u32,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Qwen4DraftStats, ModelError> {
        self.continue_drafted_inner(text, max_new, eos, guesses, None, TokenPicker::Closure(pick), on_token)
    }

    /// Like `continue_drafted`, drawing with `sampler` so backends can extract top-`k` or
    /// argmax on the device instead of transferring full-vocabulary logits to the host.
    #[allow(clippy::too_many_arguments)]
    pub fn continue_drafted_sampled(
        &mut self,
        text: &mut Vec<u32>,
        max_new: usize,
        eos: u32,
        guesses: usize,
        sampler: &mut Sampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Qwen4DraftStats, ModelError> {
        self.continue_drafted_inner(text, max_new, eos, guesses, None, TokenPicker::Sampler(sampler), on_token)
    }

    /// Like `continue_drafted`, with a custom draft callback proposing up to `room` tokens.
    /// Useful for testing exact verify-and-rollback parity independently of MTP weights.
    #[allow(clippy::too_many_arguments)]
    pub fn continue_with_proposer(
        &mut self,
        text: &mut Vec<u32>,
        max_new: usize,
        eos: u32,
        guesses: usize,
        propose: &mut dyn FnMut(&[u32], usize) -> Vec<u32>,
        pick: &mut dyn FnMut(&[f32]) -> u32,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Qwen4DraftStats, ModelError> {
        self.continue_drafted_inner(text, max_new, eos, guesses, Some(propose), TokenPicker::Closure(pick), on_token)
    }

    /// Like `continue_with_proposer`, drawing with `sampler` to exercise device-side top-`k`
    /// and argmax extraction against full-vocabulary sampling.
    #[allow(clippy::too_many_arguments)]
    pub fn continue_with_proposer_sampled(
        &mut self,
        text: &mut Vec<u32>,
        max_new: usize,
        eos: u32,
        guesses: usize,
        propose: &mut dyn FnMut(&[u32], usize) -> Vec<u32>,
        sampler: &mut Sampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Qwen4DraftStats, ModelError> {
        self.continue_drafted_inner(text, max_new, eos, guesses, Some(propose), TokenPicker::Sampler(sampler), on_token)
    }

    /// Flushes any accepted MTP catchup tokens queued on slot 0 so `mtp_cached == cached - 1`
    /// holds before a snapshot or non-speculative step.
    fn flush_deferred_mtp_slot0(&mut self) -> Result<(), ModelError> {
        let Some((c_streams, c_tokens, c_pos)) = self.slots[0].deferred_mtp.take() else {
            return Ok(());
        };
        if !self.mtp_active {
            return Ok(());
        }
        let can_shift_c = self.slots[0].can_use_shifted_rope(c_pos, self.cfg.indexer_compress_ratio);
        let c_rope_pos =
            if !self.slots[0].pos_thw.is_empty() { self.slots[0].effective_text_pos(c_pos)? as usize } else { c_pos };
        let slot0 = &mut self.slots[0];
        if let (Some(mtp_w), Some(mtp_pass)) = (self.mtp.as_ref(), slot0.mtp_pass.as_mut()) {
            if slot0.pos_thw.is_empty() {
                self.ops.mtp_catchup_batch(&self.cfg, self.embed, mtp_w, mtp_pass, &c_streams, &c_tokens, c_pos)?;
            } else if let Some(res) = can_shift_c
                .then(|| {
                    self.ops.mtp_catchup_batch_shifted(
                        &self.cfg, self.embed, mtp_w, mtp_pass, &c_streams, &c_tokens, c_pos, c_rope_pos,
                    )
                })
                .flatten()
            {
                res?;
            } else {
                for (i, (s, &tok)) in c_streams.iter().zip(&c_tokens).enumerate() {
                    let _ = self.ops.mtp_step_one_mrope(
                        &self.cfg,
                        self.embed,
                        mtp_w,
                        mtp_pass,
                        s,
                        tok,
                        c_pos + i,
                        &slot0.pos_thw,
                    )?;
                }
            }
            slot0.mtp_cached = c_pos + c_tokens.len();
        }
        Ok(())
    }

    /// Runs a single speculative draft-and-verify sweep on slot 0 starting from the already-
    /// emitted pending token `next` at `slot_next_position(0)`. Emits `1..=max_steps` new tokens
    /// through `on_token` (stopping early when `on_token` returns `false`, `max_steps` is hit,
    /// or a draft mismatches). Used by continuous-batching schedulers when slot 0 is the only
    /// active session so solo throughput keeps full DFlash2/MTP speed while yielding every sweep.
    pub fn step_drafted_sweep_slot0(
        &mut self,
        next: u32,
        max_steps: usize,
        guesses: usize,
        sampler: &mut Sampler,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Qwen4SweepStep, ModelError> {
        if max_steps == 0 {
            return Ok(Qwen4SweepStep::default());
        }
        let pos = self.slots[0].cached;
        if pos == 0 || pos >= self.max_seq {
            return Err(ModelError::Capacity(format!(
                "step_drafted_sweep_slot0 position {pos} is outside 1..{}",
                self.max_seq
            )));
        }
        let vocab = self.cfg.vocab_size;
        let room = (max_steps - 1).min(guesses).min(MAX_DRAFT).min(self.max_seq - pos - 1);
        let mut picker = TokenPicker::Sampler(sampler);
        let top_k = picker.top_k();
        let mut batch = vec![next];
        if room > 0 {
            if self.dflash_active {
                if let Some(df) = self.dflash.as_deref_mut() {
                    let proposed = df.draft_with_penalty(next, pos, room.min(df.max_proposals()), picker.presence())?;
                    batch.extend(proposed.into_iter().take(room).take_while(|&g| (g as usize) < vocab));
                }
            } else if self.mtp_active {
                let deferred = self.slots[0].deferred_mtp.take();
                let proposed = self.draft_mtp(next, pos, room, deferred)?;
                batch.extend(proposed.into_iter().take(room).take_while(|&g| (g as usize) < vocab));
            }
        }
        let guessed = batch.len() - 1;
        if guessed == 0 {
            self.advance(next, pos)?;
            let tok = picker.pick_single(self)?;
            let _ = on_token(tok);
            return Ok(Qwen4SweepStep {
                tokens: vec![tok],
                stats: Qwen4DraftStats { sweeps: 1, drafted: 0, accepted: 0 },
            });
        }
        let mut emitted = Vec::with_capacity(batch.len());
        let mut kept = 0usize;
        let use_mtp = self.mtp_active;
        let deferred = self.verify_and_commit(&batch, pos, top_k, &mut picker, use_mtp, |picker, logits| {
            for i in 0..batch.len() {
                let tok = picker.pick_verify(logits, i, vocab);
                kept = i + 1;
                emitted.push(tok);
                let go_on = on_token(tok);
                if !go_on || emitted.len() == max_steps || batch.get(i + 1) != Some(&tok) {
                    break;
                }
            }
            kept
        })?;
        self.slots[0].deferred_mtp = deferred;
        Ok(Qwen4SweepStep {
            tokens: emitted,
            stats: Qwen4DraftStats { sweeps: 1, drafted: guessed, accepted: kept - 1 },
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn continue_drafted_inner(
        &mut self,
        text: &mut Vec<u32>,
        max_new: usize,
        eos: u32,
        guesses: usize,
        mut custom_propose: Option<DraftProposer<'_>>,
        mut picker: TokenPicker<'_>,
        on_token: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Qwen4DraftStats, ModelError> {
        let mut stats = Qwen4DraftStats::default();
        if max_new == 0 {
            return Ok(stats);
        }
        let mut pos = text.len();
        if pos == 0 || pos != self.slots[0].cached {
            return Err(ModelError::Capacity(format!(
                "generation continues a text of {pos} tokens, and the model has been fed {}",
                self.slots[0].cached
            )));
        }
        if max_new > self.max_seq - pos {
            return Err(ModelError::Capacity(format!(
                "a text of {pos} tokens plus {max_new} new tokens exceeds the history of {} positions",
                self.max_seq
            )));
        }
        let vocab = self.cfg.vocab_size;
        let top_k = picker.top_k();
        let mut generated = 1usize;
        let mut next = picker.pick_single(self)?;
        text.push(next);
        let mut go_on = on_token(next);
        while go_on && next != eos && generated < max_new {
            let room = (max_new - generated - 1).min(guesses).min(MAX_DRAFT).min(self.max_seq - pos - 1);
            let mut batch = vec![next];
            if room > 0 {
                if let Some(propose) = custom_propose.as_deref_mut() {
                    let proposed = propose(text, room);
                    batch.extend(proposed.into_iter().take(room).take_while(|&g| (g as usize) < vocab));
                } else if self.dflash_active {
                    if let Some(df) = self.dflash.as_deref_mut() {
                        let proposed =
                            df.draft_with_penalty(next, pos, room.min(df.max_proposals()), picker.presence())?;
                        batch.extend(proposed.into_iter().take(room).take_while(|&g| (g as usize) < vocab));
                    }
                } else if self.mtp_active {
                    let deferred = self.slots[0].deferred_mtp.take();
                    let proposed = self.draft_mtp(next, pos, room, deferred)?;
                    batch.extend(proposed.into_iter().take(room).take_while(|&g| (g as usize) < vocab));
                }
            }
            let guessed = batch.len() - 1;
            if guessed == 0 {
                self.advance(next, pos)?;
                pos += 1;
                stats.sweeps += 1;
                next = picker.pick_single(self)?;
                generated += 1;
                text.push(next);
                go_on = on_token(next);
                continue;
            }
            stats.sweeps += 1;
            stats.drafted += guessed;
            let mut kept = 0usize;
            let use_mtp = custom_propose.is_none() && self.mtp_active;
            self.slots[0].deferred_mtp =
                self.verify_and_commit(&batch, pos, top_k, &mut picker, use_mtp, |picker, logits| {
                    for i in 0..batch.len() {
                        next = picker.pick_verify(logits, i, vocab);
                        kept = i + 1;
                        generated += 1;
                        text.push(next);
                        go_on = on_token(next);
                        if !go_on || next == eos || generated == max_new || batch.get(i + 1) != Some(&next) {
                            break;
                        }
                    }
                    kept
                })?;
            stats.accepted += kept - 1;
            pos += kept;
        }
        // Flush any pending MTP catchup so `mtp_cached == cached - 1` holds on exit
        // (including before `snapshot()`).
        self.flush_deferred_mtp_slot0()?;
        Ok(stats)
    }

    /// The scores for the token after the last one fed in slot 0.
    pub fn next_scores(&mut self) -> Result<Vec<f32>, ModelError> {
        self.logits_slot(0)
    }

    /// The scores for the token after the last one fed in `slot`.
    pub fn next_scores_slot(&mut self, slot: usize) -> Result<Vec<f32>, ModelError> {
        self.logits_slot(slot)
    }

    /// Feeds one token at position `pos` in slot 0 and returns the scores for the token after it.
    pub fn forward_token(&mut self, token: u32, pos: usize) -> Result<Vec<f32>, ModelError> {
        self.forward_token_slot(0, token, pos)
    }

    /// Feeds one token at position `pos` in `slot` and returns the scores for the token after it.
    pub fn forward_token_slot(&mut self, slot: usize, token: u32, pos: usize) -> Result<Vec<f32>, ModelError> {
        self.advance_slot(slot, token, pos)?;
        self.logits_slot(slot)
    }

    /// Greedy generation: feed the prompt, then repeatedly take the highest-scoring token.
    /// Stops after `max_new` tokens, after producing `eos`, or after producing the model's
    /// own end token (which is included).
    pub fn generate_greedy_with(
        &mut self,
        prompt_ids: &[u32],
        max_new: usize,
        eos: u32,
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        if prompt_ids.is_empty() {
            return Err(ModelError::Capacity("empty prompt: generation needs at least one token".into()));
        }
        if prompt_ids.len() > self.max_seq || max_new > self.max_seq - prompt_ids.len() {
            return Err(ModelError::Capacity(format!(
                "prompt of {} tokens plus {max_new} new tokens exceeds the history of {} positions",
                prompt_ids.len(),
                self.max_seq
            )));
        }
        self.feed(prompt_ids, 0)?;
        self.greedy_decode_loop(prompt_ids.len(), max_new, eos, on_token)
    }

    /// Greedy generation from a multimodal prompt (images and/or videos).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_multimodal_with(
        &mut self,
        prompt_ids: &[u32],
        image_embeds: &[f32],
        image_grids: &[GridThw],
        video_embeds: &[f32],
        video_grids: &[GridThw],
        max_new: usize,
        eos: u32,
        on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        if prompt_ids.is_empty() {
            return Err(ModelError::Capacity("empty prompt: generation needs at least one token".into()));
        }
        if prompt_ids.len() > self.max_seq || max_new > self.max_seq - prompt_ids.len() {
            return Err(ModelError::Capacity(format!(
                "prompt of {} tokens plus {max_new} new tokens exceeds the history of {} positions",
                prompt_ids.len(),
                self.max_seq
            )));
        }
        self.feed_multimodal(prompt_ids, 0, image_embeds, image_grids, video_embeds, video_grids)?;
        self.greedy_decode_loop(prompt_ids.len(), max_new, eos, on_token)
    }

    fn greedy_decode_loop(
        &mut self,
        start_pos: usize,
        max_new: usize,
        eos: u32,
        mut on_token: impl FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        let mut pos = start_pos;
        let mut generated = Vec::with_capacity(max_new);
        while generated.len() < max_new {
            let next = argmax(&self.logits()?);
            generated.push(next);
            on_token(next);
            if next == eos || next == self.cfg.eos_token_id || generated.len() == max_new {
                break;
            }
            self.advance(next, pos)?;
            pos += 1;
        }
        Ok(generated)
    }

    /// The position the next token fed in slot 0 must have.
    pub fn next_position(&self) -> usize {
        self.slots[0].cached
    }

    /// The position the next token fed in `slot` must have.
    pub fn slot_next_position(&self, slot: usize) -> Result<usize, ModelError> {
        self.check_slot(slot)?;
        Ok(self.slots[slot].cached)
    }

    /// Current mRoPE offset added to scalar positions during text continuation in slot 0
    /// (`0` for text-only).
    pub fn rope_delta(&self) -> i64 {
        self.slots[0].rope_delta
    }

    /// Current mRoPE offset for `slot` (`0` for text-only).
    pub fn slot_rope_delta(&self, slot: usize) -> Result<i64, ModelError> {
        self.check_slot(slot)?;
        Ok(self.slots[slot].rope_delta)
    }

    /// 3D `[t, h, w]` mRoPE coordinates for every cached token in slot 0 when multimodal
    /// mode is active (empty for pure-text sequences).
    pub fn pos_thw(&self) -> &[[u32; 3]] {
        &self.slots[0].pos_thw
    }

    /// How many positions a sequence can have.
    pub fn capacity(&self) -> usize {
        self.max_seq
    }

    /// The model's configuration.
    pub fn config(&self) -> &Qwen4Config {
        &self.cfg
    }

    /// The operations this model computes with.
    pub fn ops(&self) -> &O {
        &self.ops
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ple_layer_on_a_full_attention_layer_reserves_its_window() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(fixture.join("config.json")).unwrap()).unwrap();
        let text = &mut json["text_config"];
        let full =
            text["layer_types"].as_array().unwrap().iter().position(|t| t == "full_attention").expect("a full layer")
                + 1;
        text["ple_layer_ids"] = serde_json::json!([full]);
        let dir = crate::testutil::TempDir::new();
        std::fs::write(dir.path().join("config.json"), json.to_string()).unwrap();
        let cfg = crate::qwen4::load_config(dir.path()).unwrap();
        let layer = full - 1;
        assert!(cfg.is_full(layer) && cfg.ple_layer_index(layer).is_some());
        let pass = CpuQwen4Ops.new_pass(&cfg, layer, 16).unwrap();
        assert!(pass.ple.is_some(), "a PLE layer must reserve its convolution state whatever its attention");
    }

    #[test]
    fn ple_metadata_outside_the_table_is_refused() {
        let rows = 100;
        assert!(check_ple_metadata(1, 2, 3, rows, &[1, 1, 1], &[0, 10], &[10, 90]).is_ok());
        for (offsets, vocab_sizes) in
            [(vec![0, 10], vec![10, 91]), (vec![0, -1], vec![10, 10]), (vec![0, 10], vec![0, 10])]
        {
            let e = check_ple_metadata(1, 2, 3, rows, &[1, 1, 1], &offsets, &vocab_sizes).unwrap_err();
            assert!(matches!(e, ModelError::Format(_)), "{e:?}");
        }
        assert!(matches!(check_ple_metadata(1, 2, 3, rows, &[1, 1], &[0, 10], &[10, 90]), Err(ModelError::Format(_))));
    }

    /// Wraps `CpuQwen4Ops` to simulate a GPU backend that implements `lm_head_topk` and
    /// `verify_batch` returning `VerifyLogits::TopK` when `1 <= top_k <= 32`.
    struct TopKCpuOps {
        inner: CpuQwen4Ops,
        pending: Vec<Vec<<CpuQwen4Ops as Qwen4Ops>::Snapshot>>,
        topk_verify_calls: usize,
        topk_single_calls: usize,
        argmax_calls: usize,
    }

    impl TopKCpuOps {
        fn new() -> Self {
            TopKCpuOps {
                inner: CpuQwen4Ops,
                pending: Vec::new(),
                topk_verify_calls: 0,
                topk_single_calls: 0,
                argmax_calls: 0,
            }
        }

        fn extract_topk(
            scores: &[f32],
            k: usize,
            presence: Option<PresencePenalty<'_>>,
            draft_prefix: &[u32],
        ) -> Vec<(u32, f32)> {
            let mut all: Vec<(u32, f32)> = scores
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let v = if v.is_nan() {
                        f32::NEG_INFINITY
                    } else if let Some(p) = presence {
                        if p.row_is_seen(draft_prefix, i) {
                            v - p.penalty
                        } else {
                            v
                        }
                    } else {
                        v
                    };
                    (i as u32, v)
                })
                .collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            all.truncate(k);
            all
        }
    }

    impl Qwen4Ops for TopKCpuOps {
        type V = Vec1;
        type Streams = Vec1;
        type Pass = <CpuQwen4Ops as Qwen4Ops>::Pass;
        type Snapshot = <CpuQwen4Ops as Qwen4Ops>::Snapshot;
        type Tapped = Vec1;

        fn new_pass(&mut self, cfg: &Qwen4Config, layer: usize, max_seq: usize) -> Result<Self::Pass, ModelError> {
            self.inner.new_pass(cfg, layer, max_seq)
        }
        fn new_full_pass(&mut self, cfg: &Qwen4Config, max_seq: usize) -> Result<Self::Pass, ModelError> {
            self.inner.new_full_pass(cfg, max_seq)
        }
        fn reset_pass(&mut self, pass: &mut Self::Pass) -> Result<(), ModelError> {
            self.inner.reset_pass(pass)
        }
        fn snapshot_pass(&mut self, cfg: &Qwen4Config, pass: &Self::Pass) -> Result<Self::Snapshot, ModelError> {
            self.inner.snapshot_pass(cfg, pass)
        }
        fn snapshot_pass_full(&mut self, cfg: &Qwen4Config, pass: &Self::Pass) -> Result<Self::Snapshot, ModelError> {
            self.inner.snapshot_pass_full(cfg, pass)
        }
        fn restore_pass(
            &mut self,
            cfg: &Qwen4Config,
            pass: &mut Self::Pass,
            snap: &Self::Snapshot,
        ) -> Result<(), ModelError> {
            self.inner.restore_pass(cfg, pass, snap)
        }
        fn snapshot_bytes(snap: &Self::Snapshot) -> usize {
            CpuQwen4Ops::snapshot_bytes(snap)
        }
        fn snapshot_streams(&mut self, streams: &Self::Streams) -> Result<Vec<f32>, ModelError> {
            self.inner.snapshot_streams(streams)
        }
        fn restore_streams(&mut self, data: &[f32]) -> Result<Self::Streams, ModelError> {
            self.inner.restore_streams(data)
        }
        fn pack_tapped(&mut self, taps: &[Self::V]) -> Result<Self::Tapped, ModelError> {
            self.inner.pack_tapped(taps)
        }
        fn concat_tapped(&mut self, rows: &[Self::Tapped]) -> Result<Self::Tapped, ModelError> {
            self.inner.concat_tapped(rows)
        }
        fn mtp_fuse(
            &mut self,
            cfg: &Qwen4Config,
            embed: &[u8],
            w: &MtpWeights<'_>,
            streams: &Self::Streams,
            token: u32,
        ) -> Result<Self::Streams, ModelError> {
            self.inner.mtp_fuse(cfg, embed, w, streams, token)
        }
        fn embed(&mut self, table: &[u8], token: u32, cfg: &Qwen4Config) -> Result<Self::Streams, ModelError> {
            self.inner.embed(table, token, cfg)
        }
        fn ple_step(
            &mut self,
            cfg: &Qwen4Config,
            w: &PleWeights,
            pass: &mut Self::Pass,
            window: &[u32],
            streams: &mut Self::Streams,
        ) -> Result<(), ModelError> {
            self.inner.ple_step(cfg, w, pass, window, streams)
        }
        fn hc_mix(&mut self, cfg: &Qwen4Config, mixer: &Mixer, streams: &Self::Streams) -> Result<Self::V, ModelError> {
            self.inner.hc_mix(cfg, mixer, streams)
        }
        fn hc_inject(
            &mut self,
            cfg: &Qwen4Config,
            mixer: &Mixer,
            streams: &Self::Streams,
            y: &Self::V,
        ) -> Result<Self::Streams, ModelError> {
            self.inner.hc_inject(cfg, mixer, streams, y)
        }
        fn linear_attention_step(
            &mut self,
            cfg: &Qwen4Config,
            w: &GdnWeights,
            pass: &mut Self::Pass,
            x: &Self::V,
        ) -> Result<Self::V, ModelError> {
            self.inner.linear_attention_step(cfg, w, pass, x)
        }
        fn full_attention_step(
            &mut self,
            cfg: &Qwen4Config,
            w: &QsaWeights,
            pass: &mut Self::Pass,
            x: &Self::V,
            pos: usize,
        ) -> Result<Self::V, ModelError> {
            self.inner.full_attention_step(cfg, w, pass, x, pos)
        }
        fn moe_step(&mut self, cfg: &Qwen4Config, w: &Moe, x: &Self::V) -> Result<Self::V, ModelError> {
            self.inner.moe_step(cfg, w, x)
        }
        fn final_mix(
            &mut self,
            cfg: &Qwen4Config,
            mixer: &Mixer,
            streams: &Self::Streams,
        ) -> Result<Self::V, ModelError> {
            self.inner.final_mix(cfg, mixer, streams)
        }
        fn lm_head(&mut self, cfg: &Qwen4Config, unembed: &[u8], x: &Self::V) -> Result<Vec<f32>, ModelError> {
            self.inner.lm_head(cfg, unembed, x)
        }
        fn lm_head_argmax(&mut self, cfg: &Qwen4Config, unembed: &[u8], x: &Self::V) -> Result<u32, ModelError> {
            self.argmax_calls += 1;
            self.inner.lm_head_argmax(cfg, unembed, x)
        }
        fn lm_head_topk(
            &mut self,
            cfg: &Qwen4Config,
            unembed: &[u8],
            x: &Self::V,
            k: usize,
            presence: Option<PresencePenalty<'_>>,
        ) -> Result<Option<Vec<(u32, f32)>>, ModelError> {
            if !(1..=32).contains(&k) || k > cfg.vocab_size {
                return Ok(None);
            }
            self.topk_single_calls += 1;
            let scores = self.inner.lm_head(cfg, unembed, x)?;
            Ok(Some(Self::extract_topk(&scores, k, presence, &[])))
        }
        fn verify_batch(
            &mut self,
            cfg: &Qwen4Config,
            embed: &[u8],
            unembed: &[u8],
            layers: &[Layer<'_>],
            final_mixer: &Mixer,
            passes: &mut [Self::Pass],
            history: &[u32],
            tokens: &[u32],
            pos: usize,
            _rope_pos: usize,
            _tap_layers: &[usize],
            top_k: usize,
            presence: Option<PresencePenalty<'_>>,
        ) -> VerifyBatchResult<Self::Streams, Self::Tapped> {
            let effective_k = if (1..=32).contains(&top_k) && top_k <= cfg.vocab_size { top_k } else { 0 };
            let keep_len = cfg.ngram_size.saturating_sub(1);
            Some((|| -> Result<VerifyBatch<Self::Streams, Self::Tapped>, ModelError> {
                let mut full_logits = Vec::new();
                let mut top_pairs = Vec::new();
                let mut streams_all = Vec::with_capacity(tokens.len());
                self.pending.clear();
                let mut cur_history = history.to_vec();
                for (i, &tok) in tokens.iter().enumerate() {
                    cur_history.push(tok);
                    let mut s = self.inner.embed(embed, tok, cfg)?;
                    for (layer, pass) in layers.iter().zip(passes.iter_mut()) {
                        if let Some(ple) = &layer.ple {
                            self.inner.ple_step(cfg, ple, pass, &cur_history, &mut s)?;
                        }
                        let x = self.inner.hc_mix(cfg, &layer.attn_mixer, &s)?;
                        let y = match &layer.attention {
                            Attention::Linear(w) => self.inner.linear_attention_step(cfg, w, pass, &x)?,
                            Attention::Full(w) => self.inner.full_attention_step(cfg, w, pass, &x, pos + i)?,
                        };
                        s = self.inner.hc_inject(cfg, &layer.attn_mixer, &s, &y)?;
                        let x = self.inner.hc_mix(cfg, &layer.mlp_mixer, &s)?;
                        let y = self.inner.moe_step(cfg, &layer.moe, &x)?;
                        s = self.inner.hc_inject(cfg, &layer.mlp_mixer, &s, &y)?;
                    }
                    if cur_history.len() > keep_len {
                        let drop = cur_history.len() - keep_len;
                        cur_history.drain(..drop);
                    }
                    let final_v = self.inner.final_mix(cfg, final_mixer, &s)?;
                    let scores = self.inner.lm_head(cfg, unembed, &final_v)?;
                    if effective_k > 0 {
                        top_pairs.extend(Self::extract_topk(&scores, effective_k, presence, &tokens[1..=i]));
                    } else {
                        full_logits.extend_from_slice(&scores);
                    }
                    streams_all.push(s);
                    if i + 1 < tokens.len() {
                        let mut row = Vec::with_capacity(passes.len());
                        for p in passes.iter() {
                            row.push(self.inner.snapshot_pass(cfg, p)?);
                        }
                        self.pending.push(row);
                    }
                }
                let logits = if effective_k > 0 {
                    self.topk_verify_calls += 1;
                    VerifyLogits::TopK { k: effective_k, pairs: top_pairs }
                } else {
                    VerifyLogits::Full(full_logits)
                };
                Ok(VerifyBatch { logits, streams: streams_all, tapped: None })
            })())
        }
        fn commit_verify(
            &mut self,
            cfg: &Qwen4Config,
            passes: &mut [Self::Pass],
            keep: usize,
        ) -> Result<(), ModelError> {
            if keep <= self.pending.len() {
                for (pass, snap) in passes.iter_mut().zip(&self.pending[keep - 1]) {
                    self.inner.restore_pass(cfg, pass, snap)?;
                }
            }
            self.pending.clear();
            Ok(())
        }
    }

    #[test]
    fn verify_topk_and_lm_head_topk_match_full_logits_bit_for_bit() {
        use crate::inkling::sample::Sampling;

        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen4");
        let cfg = crate::qwen4::load_config(&fixture).unwrap();
        let weights = Weights::open_dir(&fixture).unwrap();
        let prompt = [1u32, 2, 3, 4];

        for sampling in [
            Sampling::greedy(),
            Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 1.5, seed: 0 },
            Sampling { temperature: 1.0, top_p: 1.0, top_k: 1, presence_penalty: 0.0, seed: 7 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 0.0, seed: 19 },
            Sampling { temperature: 0.7, top_p: 0.8, top_k: 5, presence_penalty: 0.0, seed: 42 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 0, presence_penalty: 0.0, seed: 99 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 0, presence_penalty: 1.5, seed: 99 },
            Sampling { temperature: 1.0, top_p: 0.95, top_k: 20, presence_penalty: 1.5, seed: 19 },
            Sampling { temperature: 0.7, top_p: 0.8, top_k: 5, presence_penalty: -0.6, seed: 42 },
        ] {
            let mut full_model = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
            let mut topk_model = Qwen4::with_ops(cfg.clone(), &weights, 64, TopKCpuOps::new()).unwrap();
            full_model.feed(&prompt, 0).unwrap();
            topk_model.feed(&prompt, 0).unwrap();

            let mut want_text = prompt.to_vec();
            let mut got_text = prompt.to_vec();
            let mut full_sampler = Sampler::new(sampling);
            let mut topk_sampler = Sampler::new(sampling);

            let want_stats = full_model
                .continue_with_proposer(
                    &mut want_text,
                    12,
                    u32::MAX,
                    3,
                    &mut |cur, room| (0..room).map(|j| (cur[cur.len() - 1] + j as u32) % 17).collect(),
                    &mut |scores| full_sampler.pick(scores),
                    &mut |_| true,
                )
                .unwrap();
            let got_stats = topk_model
                .continue_with_proposer_sampled(
                    &mut got_text,
                    12,
                    u32::MAX,
                    3,
                    &mut |cur, room| (0..room).map(|j| (cur[cur.len() - 1] + j as u32) % 17).collect(),
                    &mut topk_sampler,
                    &mut |_| true,
                )
                .unwrap();

            assert_eq!(got_text, want_text, "tokens diverged for {sampling:?}");
            assert_eq!(got_stats, want_stats, "stats diverged for {sampling:?}");
            if sampling.temperature == 0.0 && sampling.presence_penalty == 0.0 {
                assert!(topk_model.ops().argmax_calls > 0 && topk_model.ops().topk_verify_calls > 0);
            } else if sampling.temperature == 0.0 || sampling.top_k > 0 {
                assert_eq!(topk_model.ops().argmax_calls, 0);
                assert!(topk_model.ops().topk_single_calls > 0 && topk_model.ops().topk_verify_calls > 0);
            } else {
                assert_eq!(topk_model.ops().topk_single_calls, 0);
                assert_eq!(topk_model.ops().topk_verify_calls, 0);
            }
        }

        // Oracle proposer that yields exact future tokens (so every draft is accepted), with a
        // mid-batch `reset_seen_on` token and negative `presence_penalty` (boosts seen tokens) so
        // ignoring the reset on the post-reset verify row changes the sampled token.
        let mut found = None;
        for pen in [-0.01f32, -0.02, -0.04, -0.06, -0.08, -0.12, -0.16, -0.20, -0.30, -0.5] {
            let s = Sampling { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: pen, seed: 0 };
            let mut m = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
            m.feed(&prompt, 0).unwrap();
            let mut no_reset = prompt.to_vec();
            let mut samp = Sampler::new(s);
            m.continue_drafted(&mut no_reset, 12, u32::MAX, 0, &mut |sc| samp.pick(sc), &mut |_| true).unwrap();
            let first = no_reset[prompt.len()];
            if let Some(rt) = no_reset[prompt.len() + 1..prompt.len() + 4].iter().copied().find(|&t| t != first) {
                let mut m2 = Qwen4Cpu::new(cfg.clone(), &weights, 64).unwrap();
                m2.feed(&prompt, 0).unwrap();
                let mut with_reset = prompt.to_vec();
                let mut samp2 = Sampler::new(s);
                samp2.reset_seen_on(Some(rt));
                m2.continue_drafted(&mut with_reset, 12, u32::MAX, 0, &mut |sc| samp2.pick(sc), &mut |_| true).unwrap();
                if with_reset != no_reset {
                    found = Some((s, rt, with_reset));
                    break;
                }
            }
        }
        let (sampling, reset_tok, want_text) =
            found.expect("tiny fixture must have a mid-batch reset token that changes post-reset tokens");

        let mut topk_model = Qwen4::with_ops(cfg.clone(), &weights, 64, TopKCpuOps::new()).unwrap();
        topk_model.feed(&prompt, 0).unwrap();
        let mut got_text = prompt.to_vec();
        let mut topk_sampler = Sampler::new(sampling);
        topk_sampler.reset_seen_on(Some(reset_tok));
        let got_stats = topk_model
            .continue_with_proposer_sampled(
                &mut got_text,
                12,
                u32::MAX,
                5,
                &mut |cur, room| {
                    let start = cur.len();
                    want_text.get(start..(start + room).min(want_text.len())).unwrap_or(&[]).to_vec()
                },
                &mut topk_sampler,
                &mut |_| true,
            )
            .unwrap();
        assert_eq!(got_text, want_text, "mid-batch reset_seen_on diverged from full-vocab sampling");
        assert!(got_stats.accepted >= 5, "expected accepted multi-token verify batch across reset, got {got_stats:?}");
        assert!(topk_model.ops().topk_verify_calls > 0);
    }
}

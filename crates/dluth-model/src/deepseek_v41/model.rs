//! DeepSeek-V4.1-Flash CPU reference forward pass.
//!
//! Serves as the bit-accurate oracle that the `sm_121a` CUDA kernels and 3-Spark RoCE `EP=3`
//! runtime are verified against. Supports both `Fp8Mxfp4` (released mixed-precision) and `Bf16`
//! checkpoints, plus an optional multi-rank `EP` collective callback so `EP=3` sharding can be
//! verified directly on the CPU.

use crate::comm::{Comm, SingleRankComm};
use crate::deepseek_v41::config::{
    validate_dspark_weights, validate_weights, DeepseekV41Config, DeepseekV41WeightFormat, ScoringFunc,
};
use crate::deepseek_v41::engram::build_compressed_token_map;
use crate::error::ModelError;
use crate::inkling::sample::{
    sample_residual_gumbel, sample_softmax_gumbel, sample_softmax_token, softmax_stats, splitmix64_next,
};
use crate::tokenizer::Tokenizer;
use crate::weights::Weights;
use dluth_core::{bf16_to_f32, f32_to_bf16, DType};
use dluth_kernels::{
    blockfloat, cpu,
    deepseek_attn::{self, CompressorState},
    deepseek_engram::{self, EngramLayout},
    deepseek_hc,
    moe::{self, DeepseekMxfp4Expert, DeepseekMxfp4Weights, Fp8Block2dWeight},
    router,
};
use std::collections::HashMap;
use std::sync::Arc;

fn load_f32_vec(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let info = w.info(name)?;
    let bytes = w.bytes(name)?;
    Ok(match info.dtype {
        DType::F32 => bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        DType::BF16 => bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect(),
        other => return Err(ModelError::Format(format!("{name}: unexpected dtype {other:?}"))),
    })
}

/// A linear weight stored either as 2D `[32, 32]` FP8+UE8M0 or unquantized BF16.
enum LinearRef<'a> {
    Fp8 { values: &'a [u8], scales: &'a [u8] },
    Bf16(&'a [u8]),
}

impl<'a> LinearRef<'a> {
    fn load(w: &'a Weights, prefix: &str, fmt: DeepseekV41WeightFormat) -> Result<Self, ModelError> {
        Ok(match fmt {
            DeepseekV41WeightFormat::Fp8Mxfp4 => LinearRef::Fp8 {
                values: w.bytes(&format!("{prefix}.weight"))?,
                scales: w.bytes(&format!("{prefix}.scale"))?,
            },
            DeepseekV41WeightFormat::Bf16 => LinearRef::Bf16(w.bytes(&format!("{prefix}.weight"))?),
        })
    }

    fn matvec(&self, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
        match *self {
            LinearRef::Fp8 { values, scales } => blockfloat::matvec_fp8_block2d(values, scales, rows, cols, x, out),
            LinearRef::Bf16(bytes) => cpu::matvec_bf16(bytes, rows, cols, x, out),
        }
    }
}

struct CompressorWeights<'a> {
    norm: Vec<f32>,
    wkv: &'a [u8],
    wgate: Option<&'a [u8]>,
}

struct IndexerWeights<'a> {
    wq_b: LinearRef<'a>,
    weights_proj: &'a [u8],
    wk: Option<&'a [u8]>,
    k_norm: Option<Vec<f32>>,
}

struct EngramLayerWeights<'a> {
    layer_hash_idx: usize,
    embed_values: &'a [u8],
    embed_scales: Option<&'a [u8]>,
    wkv: LinearRef<'a>,
    q_weight: Vec<f32>,
    k_weight: Vec<f32>,
}

enum RoutedExperts<'a> {
    Mxfp4(Vec<DeepseekMxfp4Expert<'a>>),
    Bf16(Vec<(&'a [u8], &'a [u8], &'a [u8])>),
}

struct LayerWeights<'a> {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    attn_sink: Vec<f32>,
    q_norm: Vec<f32>,
    kv_norm: Vec<f32>,
    wq_a: LinearRef<'a>,
    wq_b: LinearRef<'a>,
    wkv: LinearRef<'a>,
    /// Pre-dequantized to BF16-rounded f32 once at load, matching `convert.py:157-173`.
    wo_a_f32: Vec<f32>,
    wo_b: LinearRef<'a>,
    compressor: Option<CompressorWeights<'a>>,
    indexer: Option<IndexerWeights<'a>>,
    gate_weight: &'a [u8],
    gate_bias: Vec<f32>,
    gate_bias_vl: Option<Vec<f32>>,
    shared_w1: LinearRef<'a>,
    shared_w2: LinearRef<'a>,
    shared_w3: LinearRef<'a>,
    routed: RoutedExperts<'a>,
    hc_attn_fn: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_attn_scale: [f32; 3],
    hc_ffn_fn: Vec<f32>,
    hc_ffn_base: Vec<f32>,
    hc_ffn_scale: [f32; 3],
    engram: Option<EngramLayerWeights<'a>>,
}

struct DsparkWeights<'a> {
    main_proj: LinearRef<'a>,
    main_norm: Vec<f32>,
    layers: Vec<LayerWeights<'a>>,
    expert_offset: usize,
    norm: Vec<f32>,
    markov_embed: &'a [u8],
    markov_head: &'a [u8],
    confidence_proj: Vec<f32>,
}

struct PendingVerify {
    base_pos: usize,
    /// Snapshot captured after each verified token `0..n` so `commit_verified(keep)` restores `keep - 1`.
    post_step_snaps: Vec<DeepseekV41Snapshot>,
    /// Captured `main_hidden` per verified token `0..n` for seeding `mtp_window_kv` on commit.
    main_hiddens: Vec<Vec<f32>>,
}

struct SampledDraftCache {
    draft_ids: Vec<u32>,
    temperature: f32,
    logits: Vec<Vec<f32>>,
    max_q: Vec<f32>,
    sum_q: Vec<f64>,
    prob_q: Vec<f64>,
}

struct KvState {
    /// `[window_size * head_dim]` sliding-window ring buffer per layer.
    window_kv: Vec<Vec<f32>>,
    /// `[window_size * head_dim]` sliding-window ring buffer per DSpark stage.
    mtp_window_kv: Vec<Vec<f32>>,
    /// Per `kv_source_layer`: compressor group state, compressed KV cache, and indexer key cache.
    compressors: HashMap<usize, CompressorState>,
    compress_kv: HashMap<usize, Vec<f32>>,
    index_k: HashMap<usize, Vec<f32>>,
    /// Compressed token id history for Engram n-gram hashing.
    history: Vec<i64>,
    pos: usize,
    pending_verify: Option<PendingVerify>,
    sampled_drafts: Option<SampledDraftCache>,
}

/// Host-side snapshot of a DeepSeek-V4.1 conversation prefix (sliding-window KV ring buffers,
/// DSpark MTP window buffers, compressed KV caches in raw BF16, indexer key caches in raw BF16,
/// compressor partial groups, and Engram token history).
///
/// Both `compress_kv` (FP4-E4M3 quantized) and `index_k` (FP4-UE8M0 quantized) are bit-exact in
/// BF16 (`u16`), halving host snapshot memory and avoiding BF16/F32 conversions on GPU capture
/// and restore.
#[derive(Clone, Debug)]
pub struct DeepseekV41Snapshot {
    /// Coordinator-assigned ID for multi-rank host snapshot lookup (`0` for single-rank).
    pub id: u64,
    pub pos: usize,
    pub window_kv: Vec<Vec<f32>>,
    pub mtp_window_kv: Vec<Vec<f32>>,
    pub compressors: HashMap<usize, CompressorState>,
    pub compress_kv: HashMap<usize, Vec<u16>>,
    pub index_k: HashMap<usize, Vec<u16>>,
    pub history: Vec<i64>,
}

impl DeepseekV41Snapshot {
    /// Approximate heap bytes occupied by this snapshot, used by `PrefixCache` for LRU eviction.
    pub fn byte_size(&self) -> usize {
        let f32_bytes = std::mem::size_of::<f32>();
        let bf16_bytes = std::mem::size_of::<u16>();
        let win: usize = self.window_kv.iter().map(|v| v.len() * f32_bytes).sum();
        let mtp: usize = self.mtp_window_kv.iter().map(|v| v.len() * f32_bytes).sum();
        let comp: usize = self.compressors.values().map(|c| (c.kv_state.len() + c.score_state.len()) * f32_bytes).sum();
        let ckv: usize = self.compress_kv.values().map(|v| v.len() * bf16_bytes).sum();
        let ik: usize = self.index_k.values().map(|v| v.len() * bf16_bytes).sum();
        let hist = self.history.len() * std::mem::size_of::<i64>();
        win + mtp + comp + ckv + ik + hist
    }
}

/// Returns freed glibc heap pages to the operating system on Linux so evicted prefix snapshots
/// do not stay counted against unified-memory headroom on GB10 nodes.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
pub fn trim_host_heap() {
    extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: `malloc_trim(0)` is a thread-safe glibc allocator hint taking no pointers.
    unsafe {
        let _ = malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
pub fn trim_host_heap() {}

/// Model-execution interface shared by the CPU reference (`DeepseekV41Cpu`) and the CUDA /
/// multi-node RoCE backend so `DeepseekV41Engine` in `dluth-serve` works identically on both.
pub trait DeepseekV41Model {
    fn vocab_size(&self) -> usize;
    fn capacity(&self) -> usize;
    fn next_position(&self) -> usize;
    fn reset(&mut self);
    fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError>;
    /// Advances through `tokens` in order, returning the final token's logits when `compute_logits`
    /// is true (or an empty vector when false, allowing backends to skip `lm_head` on intermediate chunks).
    fn prefill_tokens(&mut self, tokens: &[u32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        let mut last = Vec::new();
        for &tok in tokens {
            last = self.step_token(tok)?;
        }
        if !compute_logits {
            last.clear();
        }
        Ok(last)
    }
    /// Like [`prefill_tokens`](Self::prefill_tokens), also supplying the upcoming chunk's
    /// `lookahead` tokens so backends with disk-backed Engram tables can overlap NVMe reads for
    /// the next chunk with the current chunk's GPU forward pass.
    fn prefill_tokens_with_lookahead(
        &mut self,
        tokens: &[u32],
        _lookahead: &[u32],
        compute_logits: bool,
    ) -> Result<Vec<f32>, ModelError> {
        self.prefill_tokens(tokens, compute_logits)
    }
    /// Prefills a contiguous image span of `embeds.len() / hidden_size` precomputed image-span
    /// embeddings (`image_mask = true`: pushes `DEAD_TOKEN` into Engram history, skips Engram
    /// injection, and routes using `gate.bias_vl`), returning the final token's logits when
    /// `compute_logits` is true.
    fn prefill_image_embeddings(&mut self, _embeds: &[f32], _compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        Err(ModelError::Unsupported("image embeddings are not supported by this backend".into()))
    }
    /// Number of tokens the checkpoint's DSpark draft stack proposes per cycle (`0` when absent).
    fn dspark_block_size(&self) -> usize {
        0
    }
    /// Maximum number of speculative draft tokens `verify_tokens*` can verify in a single
    /// batched forward pass (for example, up to 15 n-gram suffix drafts). Defaults to
    /// [`dspark_block_size`](Self::dspark_block_size).
    fn max_verify_guesses(&self) -> usize {
        self.dspark_block_size()
    }
    /// Proposes up to `max_drafts` greedy draft tokens from the DSpark MTP stack conditioned on
    /// `last_token` and the already-seeded DSpark window KV cache.
    fn dspark_draft(&mut self, _last_token: u32, _max_drafts: usize) -> Result<Vec<u32>, ModelError> {
        Ok(Vec::new())
    }
    /// Proposes up to `max_drafts` probabilistic draft tokens sampled from `softmax(q / temperature)`
    /// using `seed`, retaining the draft distributions for exact rejection sampling in
    /// `verify_tokens_sampled`.
    fn dspark_draft_sampled(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        _temperature: f32,
        _seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        self.dspark_draft(last_token, max_drafts)
    }
    /// Verifies `tokens = [last_token, draft_1, ..., draft_k]` in one pass, returning one
    /// `[vocab_size]` logit vector per input token. Must be followed by `commit_verified(keep)`.
    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        let mut out = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            out.push(self.step_token(tok)?);
        }
        Ok(out)
    }
    /// Verifies `tokens = [last_token, draft_1, ..., draft_k]` in one pass and returns the greedy
    /// argmax token (lowest token id on tie) for each input token. Must be followed by
    /// `commit_verified(keep)`.
    fn verify_tokens_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        let logits = self.verify_tokens(tokens)?;
        Ok(logits
            .iter()
            .map(|row| {
                let mut best = 0usize;
                for (i, &v) in row.iter().enumerate() {
                    if v > row[best] {
                        best = i;
                    }
                }
                best as u32
            })
            .collect())
    }
    /// Verifies `tokens = [last_token, draft_1, ..., draft_k]` in one pass and returns, for each
    /// token, every `(token_id, logit)` pair within `delta` of that row's maximum logit so
    /// [`Sampler::pick_from_top`](crate::inkling::sample::Sampler::pick_from_top) reproduces
    /// `Sampler::pick` bit-for-bit without transferring full vocab logits. Returns `Ok(None)` when
    /// the backend prefers falling back to [`verify_tokens`](Self::verify_tokens).
    /// When `Ok(Some(_))` is returned, it must be followed by `commit_verified(keep)`.
    #[allow(clippy::type_complexity)]
    fn verify_tokens_near(&mut self, _tokens: &[u32], _delta: f32) -> Result<Option<Vec<Vec<(u32, f32)>>>, ModelError> {
        Ok(None)
    }
    /// Verifies `tokens = [last_token, draft_1, ..., draft_k]` using exact lossless speculative
    /// rejection sampling against the draft distributions saved by `dspark_draft_sampled` at
    /// `temperature > 0` and `seed`. Returns `[accepted_drafts..., next_token]` of length
    /// `1..=tokens.len()`. Must be followed by `commit_verified(keep)`.
    fn verify_tokens_sampled(
        &mut self,
        tokens: &[u32],
        temperature: f32,
        mut seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        let logits = self.verify_tokens(tokens)?;
        let mut emitted = Vec::with_capacity(tokens.len());
        for (i, row) in logits.iter().enumerate() {
            let u = splitmix64_next(&mut seed);
            let next = sample_softmax_token(row, temperature, u).0;
            emitted.push(next);
            if i + 1 >= tokens.len() || next != tokens[i + 1] {
                break;
            }
        }
        Ok(emitted)
    }
    /// Commits the first `keep` tokens (`1 <= keep <= tokens.len()`) from the preceding
    /// `verify_tokens` call and rolls back any rejected trailing tokens.
    fn commit_verified(&mut self, _keep: usize) -> Result<(), ModelError> {
        Ok(())
    }
    /// Estimated host heap bytes that [`snapshot`](Self::snapshot) would allocate at the current
    /// sequence position, allowing callers to evict older cached snapshots before allocating a
    /// new one. Returns `0` when unknown.
    fn estimate_snapshot_bytes(&self) -> usize {
        0
    }
    fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError>;
    fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError>;
    /// Releases any backend-side state held for a previously captured snapshot `id`
    /// (for instance, worker-rank copies in multi-node expert-parallel serving).
    fn evict_snapshot(&mut self, _id: u64) -> Result<(), ModelError> {
        Ok(())
    }
}

/// CPU reference implementation of DeepSeek-V4.1-Flash (text backbone + Engram + DSpark MTP).
pub struct DeepseekV41Cpu<'a> {
    cfg: DeepseekV41Config,
    max_seq: usize,
    comm: Arc<dyn Comm>,
    expert_offset: usize,
    embed: &'a [u8],
    norm: Vec<f32>,
    head: &'a [u8],
    layers: Vec<LayerWeights<'a>>,
    dspark: Option<DsparkWeights<'a>>,
    freqs_base: Vec<f32>,
    freqs_compress: Vec<f32>,
    engram_layout: Option<EngramLayout>,
    token_map: Vec<i64>,
    pad_compressed_id: i64,
    state: KvState,
}

impl<'a> DeepseekV41Cpu<'a> {
    /// Builds a validated single-rank CPU forward pass for `cfg`, `weights`, and `tokenizer`,
    /// with KV caches sized for up to `max_seq` tokens.
    pub fn new(
        cfg: DeepseekV41Config,
        weights: &'a Weights,
        tokenizer: &Tokenizer,
        max_seq: usize,
    ) -> Result<Self, ModelError> {
        Self::new_with_comm(cfg, weights, tokenizer, max_seq, Arc::new(SingleRankComm))
    }

    /// Builds a validated CPU forward pass sharded across `comm.world_size()` expert-parallel
    /// ranks. Rank `r` loads only routed experts `[r * per_rank .. (r + 1) * per_rank)` and
    /// synchronizes each layer's MoE output via `comm.allreduce_sum_f32`.
    pub fn new_with_comm(
        cfg: DeepseekV41Config,
        weights: &'a Weights,
        tokenizer: &Tokenizer,
        max_seq: usize,
        comm: Arc<dyn Comm>,
    ) -> Result<Self, ModelError> {
        let world_size = comm.world_size();
        let rank = comm.rank();
        if world_size == 0 || rank >= world_size {
            return Err(ModelError::Format(format!("invalid comm rank {rank} for world_size {world_size}")));
        }
        if !cfg.n_routed_experts.is_multiple_of(world_size) {
            return Err(ModelError::Format(format!(
                "world_size {world_size} does not divide n_routed_experts {}",
                cfg.n_routed_experts
            )));
        }
        let per_rank = cfg.n_routed_experts / world_size;
        let expert_offset = rank * per_rank;
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Format(format!(
                "max_seq {max_seq} out of range 1..={}",
                cfg.max_position_embeddings
            )));
        }
        validate_weights(weights, &cfg)?;

        let fmt = cfg.weight_format;
        let d = cfg.head_dim;
        let wo_a_rows = cfg.o_groups * cfg.o_lora_rank;
        let wo_a_cols = cfg.heads_per_o_group() * d;

        let (engram_layout, token_map, pad_compressed_id) = if !cfg.engram_layer_ids.is_empty() {
            let (map, _) = build_compressed_token_map(tokenizer, cfg.engram_compressed_vocab_size)?;
            let layout = EngramLayout::build(
                &cfg.engram_layer_ids,
                cfg.engram_max_ngram_size,
                cfg.engram_n_heads,
                cfg.engram_head_dim,
                cfg.engram_vocab_size,
                cfg.engram_compressed_vocab_size,
            );
            if layout.total_rows != cfg.engram_num_embeddings {
                return Err(ModelError::Format(format!(
                    "engram prime layout rows {:?} != config engram_num_embeddings {:?}",
                    layout.total_rows, cfg.engram_num_embeddings
                )));
            }
            let pad = map[cfg.engram_pad_token_id as usize];
            (Some(layout), map, pad)
        } else {
            (None, Vec::new(), 0)
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut compressors = HashMap::new();
        let mut compress_kv = HashMap::new();
        let mut index_k = HashMap::new();

        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            // Pre-dequantize wo_a to BF16-rounded f32 once at load (matches convert.py:157-173).
            let wo_a_f32 = match fmt {
                DeepseekV41WeightFormat::Fp8Mxfp4 => {
                    let mut raw = vec![0.0f32; wo_a_rows * wo_a_cols];
                    blockfloat::decode_fp8_block2d(
                        weights.bytes(&format!("{p}.attn.wo_a.weight"))?,
                        weights.bytes(&format!("{p}.attn.wo_a.scale"))?,
                        wo_a_rows,
                        wo_a_cols,
                        &mut raw,
                    );
                    for v in &mut raw {
                        *v = bf16_to_f32(f32_to_bf16(*v));
                    }
                    raw
                }
                DeepseekV41WeightFormat::Bf16 => load_f32_vec(weights, &format!("{p}.attn.wo_a.weight"))?,
            };

            let is_kv_src = cfg.kv_source_layer_ids.contains(&l);
            let is_idx_src = cfg.index_source_layer_ids.contains(&l);
            let ratio = cfg.compress_ratios[l];

            let compressor = if is_kv_src {
                compressors.insert(l, CompressorState::new(ratio, d));
                compress_kv.insert(l, vec![0.0f32; (max_seq / ratio).max(1) * d]);
                index_k.insert(l, vec![0.0f32; (max_seq / ratio).max(1) * cfg.index_head_dim]);
                Some(CompressorWeights {
                    norm: load_f32_vec(weights, &format!("{p}.attn.compressor.norm.weight"))?,
                    wkv: weights.bytes(&format!("{p}.attn.compressor.wkv.weight"))?,
                    wgate: if ratio > 1 {
                        Some(weights.bytes(&format!("{p}.attn.compressor.wgate.weight"))?)
                    } else {
                        None
                    },
                })
            } else {
                None
            };

            let indexer = if is_idx_src {
                Some(IndexerWeights {
                    wq_b: LinearRef::load(weights, &format!("{p}.attn.indexer.wq_b"), fmt)?,
                    weights_proj: weights.bytes(&format!("{p}.attn.indexer.weights_proj.weight"))?,
                    wk: if is_kv_src { Some(weights.bytes(&format!("{p}.attn.indexer.wk.weight"))?) } else { None },
                    k_norm: if is_kv_src {
                        Some(load_f32_vec(weights, &format!("{p}.attn.indexer.k_norm.weight"))?)
                    } else {
                        None
                    },
                })
            } else {
                None
            };

            let routed = match fmt {
                DeepseekV41WeightFormat::Fp8Mxfp4 => {
                    let mut exps = Vec::with_capacity(per_rank);
                    for e in expert_offset..expert_offset + per_rank {
                        let ep = format!("{p}.ffn.experts.{e}");
                        exps.push(DeepseekMxfp4Expert {
                            w1_codes: weights.bytes(&format!("{ep}.w1.weight"))?,
                            w1_scales: weights.bytes(&format!("{ep}.w1.scale"))?,
                            w2_codes: weights.bytes(&format!("{ep}.w2.weight"))?,
                            w2_scales: weights.bytes(&format!("{ep}.w2.scale"))?,
                            w3_codes: weights.bytes(&format!("{ep}.w3.weight"))?,
                            w3_scales: weights.bytes(&format!("{ep}.w3.scale"))?,
                        });
                    }
                    RoutedExperts::Mxfp4(exps)
                }
                DeepseekV41WeightFormat::Bf16 => {
                    let mut exps = Vec::with_capacity(per_rank);
                    for e in expert_offset..expert_offset + per_rank {
                        let ep = format!("{p}.ffn.experts.{e}");
                        exps.push((
                            weights.bytes(&format!("{ep}.w1.weight"))?,
                            weights.bytes(&format!("{ep}.w2.weight"))?,
                            weights.bytes(&format!("{ep}.w3.weight"))?,
                        ));
                    }
                    RoutedExperts::Bf16(exps)
                }
            };

            let engram = cfg.engram_layer_ids.iter().position(|&id| id == l).map(|layer_hash_idx| {
                let ep = format!("{p}.engram");
                Ok::<_, ModelError>(EngramLayerWeights {
                    layer_hash_idx,
                    embed_values: weights.bytes(&format!("{ep}.embed.weight"))?,
                    embed_scales: if fmt == DeepseekV41WeightFormat::Fp8Mxfp4 {
                        Some(weights.bytes(&format!("{ep}.embed.scale"))?)
                    } else {
                        None
                    },
                    wkv: LinearRef::load(weights, &format!("{ep}.wkv"), fmt)?,
                    q_weight: load_f32_vec(weights, &format!("{ep}.q_weight"))?,
                    k_weight: load_f32_vec(weights, &format!("{ep}.k_weight"))?,
                })
            });
            let engram = engram.transpose()?;

            let attn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_attn_scale"))?
                .try_into()
                .map_err(|_| ModelError::Format(format!("{p}.hc_attn_scale len")))?;
            let ffn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_ffn_scale"))?
                .try_into()
                .map_err(|_| ModelError::Format(format!("{p}.hc_ffn_scale len")))?;

            layers.push(LayerWeights {
                attn_norm: load_f32_vec(weights, &format!("{p}.attn_norm.weight"))?,
                ffn_norm: load_f32_vec(weights, &format!("{p}.ffn_norm.weight"))?,
                attn_sink: load_f32_vec(weights, &format!("{p}.attn.attn_sink"))?,
                q_norm: load_f32_vec(weights, &format!("{p}.attn.q_norm.weight"))?,
                kv_norm: load_f32_vec(weights, &format!("{p}.attn.kv_norm.weight"))?,
                wq_a: LinearRef::load(weights, &format!("{p}.attn.wq_a"), fmt)?,
                wq_b: LinearRef::load(weights, &format!("{p}.attn.wq_b"), fmt)?,
                wkv: LinearRef::load(weights, &format!("{p}.attn.wkv"), fmt)?,
                wo_a_f32,
                wo_b: LinearRef::load(weights, &format!("{p}.attn.wo_b"), fmt)?,
                compressor,
                indexer,
                gate_weight: weights.bytes(&format!("{p}.ffn.gate.weight"))?,
                gate_bias: load_f32_vec(weights, &format!("{p}.ffn.gate.bias"))?,
                gate_bias_vl: if cfg.vision.is_some() {
                    Some(load_f32_vec(weights, &format!("{p}.ffn.gate.bias_vl"))?)
                } else {
                    None
                },
                shared_w1: LinearRef::load(weights, &format!("{p}.ffn.shared_experts.w1"), fmt)?,
                shared_w2: LinearRef::load(weights, &format!("{p}.ffn.shared_experts.w2"), fmt)?,
                shared_w3: LinearRef::load(weights, &format!("{p}.ffn.shared_experts.w3"), fmt)?,
                routed,
                hc_attn_fn: load_f32_vec(weights, &format!("{p}.hc_attn_fn"))?,
                hc_attn_base: load_f32_vec(weights, &format!("{p}.hc_attn_base"))?,
                hc_attn_scale: attn_scale,
                hc_ffn_fn: load_f32_vec(weights, &format!("{p}.hc_ffn_fn"))?,
                hc_ffn_base: load_f32_vec(weights, &format!("{p}.hc_ffn_base"))?,
                hc_ffn_scale: ffn_scale,
                engram,
            });
        }

        let freqs_base = deepseek_attn::yarn_inv_freqs(cfg.qk_rope_head_dim, 0, cfg.rope_theta, 1.0, 32.0, 1.0);
        let freqs_compress = match cfg.rope_scaling {
            Some(rs) => deepseek_attn::yarn_inv_freqs(
                cfg.qk_rope_head_dim,
                rs.original_max_position_embeddings,
                cfg.compress_rope_theta,
                rs.factor,
                rs.beta_fast,
                rs.beta_slow,
            ),
            None => deepseek_attn::yarn_inv_freqs(cfg.qk_rope_head_dim, 0, cfg.compress_rope_theta, 1.0, 32.0, 1.0),
        };

        let window_kv = (0..cfg.num_hidden_layers).map(|_| vec![0.0f32; cfg.sliding_window * d]).collect();

        // Load optional 3-layer DSpark speculative draft stack (`mtp.0..num_nextn_predict_layers`).
        let dspark = if cfg.num_nextn_predict_layers > 0 && cfg.dspark_block_size > 0 {
            validate_dspark_weights(weights, &cfg)?;
            let base_e = cfg.dspark_n_routed_experts / world_size;
            let rem_e = cfg.dspark_n_routed_experts % world_size;
            let mtp_expert_offset = rank * base_e + rank.min(rem_e);
            let mtp_per_rank = base_e + usize::from(rank < rem_e);
            let mut mtp_layers = Vec::with_capacity(cfg.num_nextn_predict_layers);
            for m in 0..cfg.num_nextn_predict_layers {
                let p = format!("mtp.{m}");
                let wo_a_f32 = match fmt {
                    DeepseekV41WeightFormat::Fp8Mxfp4 => {
                        let mut raw = vec![0.0f32; wo_a_rows * wo_a_cols];
                        blockfloat::decode_fp8_block2d(
                            weights.bytes(&format!("{p}.attn.wo_a.weight"))?,
                            weights.bytes(&format!("{p}.attn.wo_a.scale"))?,
                            wo_a_rows,
                            wo_a_cols,
                            &mut raw,
                        );
                        for v in &mut raw {
                            *v = bf16_to_f32(f32_to_bf16(*v));
                        }
                        raw
                    }
                    DeepseekV41WeightFormat::Bf16 => load_f32_vec(weights, &format!("{p}.attn.wo_a.weight"))?,
                };
                let routed = match fmt {
                    DeepseekV41WeightFormat::Fp8Mxfp4 => {
                        let mut exps = Vec::with_capacity(mtp_per_rank);
                        for e in mtp_expert_offset..mtp_expert_offset + mtp_per_rank {
                            let ep = format!("{p}.ffn.experts.{e}");
                            exps.push(DeepseekMxfp4Expert {
                                w1_codes: weights.bytes(&format!("{ep}.w1.weight"))?,
                                w1_scales: weights.bytes(&format!("{ep}.w1.scale"))?,
                                w2_codes: weights.bytes(&format!("{ep}.w2.weight"))?,
                                w2_scales: weights.bytes(&format!("{ep}.w2.scale"))?,
                                w3_codes: weights.bytes(&format!("{ep}.w3.weight"))?,
                                w3_scales: weights.bytes(&format!("{ep}.w3.scale"))?,
                            });
                        }
                        RoutedExperts::Mxfp4(exps)
                    }
                    DeepseekV41WeightFormat::Bf16 => {
                        let mut exps = Vec::with_capacity(mtp_per_rank);
                        for e in mtp_expert_offset..mtp_expert_offset + mtp_per_rank {
                            let ep = format!("{p}.ffn.experts.{e}");
                            exps.push((
                                weights.bytes(&format!("{ep}.w1.weight"))?,
                                weights.bytes(&format!("{ep}.w2.weight"))?,
                                weights.bytes(&format!("{ep}.w3.weight"))?,
                            ));
                        }
                        RoutedExperts::Bf16(exps)
                    }
                };
                let attn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_attn_scale"))?
                    .try_into()
                    .map_err(|_| ModelError::Format(format!("{p}.hc_attn_scale len")))?;
                let ffn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_ffn_scale"))?
                    .try_into()
                    .map_err(|_| ModelError::Format(format!("{p}.hc_ffn_scale len")))?;
                mtp_layers.push(LayerWeights {
                    attn_norm: load_f32_vec(weights, &format!("{p}.attn_norm.weight"))?,
                    ffn_norm: load_f32_vec(weights, &format!("{p}.ffn_norm.weight"))?,
                    attn_sink: load_f32_vec(weights, &format!("{p}.attn.attn_sink"))?,
                    q_norm: load_f32_vec(weights, &format!("{p}.attn.q_norm.weight"))?,
                    kv_norm: load_f32_vec(weights, &format!("{p}.attn.kv_norm.weight"))?,
                    wq_a: LinearRef::load(weights, &format!("{p}.attn.wq_a"), fmt)?,
                    wq_b: LinearRef::load(weights, &format!("{p}.attn.wq_b"), fmt)?,
                    wkv: LinearRef::load(weights, &format!("{p}.attn.wkv"), fmt)?,
                    wo_a_f32,
                    wo_b: LinearRef::load(weights, &format!("{p}.attn.wo_b"), fmt)?,
                    compressor: None,
                    indexer: None,
                    gate_weight: weights.bytes(&format!("{p}.ffn.gate.weight"))?,
                    gate_bias: load_f32_vec(weights, &format!("{p}.ffn.gate.bias"))?,
                    gate_bias_vl: None,
                    shared_w1: LinearRef::load(weights, &format!("{p}.ffn.shared_experts.w1"), fmt)?,
                    shared_w2: LinearRef::load(weights, &format!("{p}.ffn.shared_experts.w2"), fmt)?,
                    shared_w3: LinearRef::load(weights, &format!("{p}.ffn.shared_experts.w3"), fmt)?,
                    routed,
                    hc_attn_fn: load_f32_vec(weights, &format!("{p}.hc_attn_fn"))?,
                    hc_attn_base: load_f32_vec(weights, &format!("{p}.hc_attn_base"))?,
                    hc_attn_scale: attn_scale,
                    hc_ffn_fn: load_f32_vec(weights, &format!("{p}.hc_ffn_fn"))?,
                    hc_ffn_base: load_f32_vec(weights, &format!("{p}.hc_ffn_base"))?,
                    hc_ffn_scale: ffn_scale,
                    engram: None,
                });
            }
            let lp = format!("mtp.{}", cfg.num_nextn_predict_layers - 1);
            Some(DsparkWeights {
                main_proj: LinearRef::load(weights, "mtp.0.main_proj", fmt)?,
                main_norm: load_f32_vec(weights, "mtp.0.main_norm.weight")?,
                layers: mtp_layers,
                expert_offset: mtp_expert_offset,
                norm: load_f32_vec(weights, &format!("{lp}.norm.weight"))?,
                markov_embed: weights.bytes(&format!("{lp}.markov_head.embed.weight"))?,
                markov_head: weights.bytes(&format!("{lp}.markov_head.head.weight"))?,
                confidence_proj: load_f32_vec(weights, &format!("{lp}.confidence_head.proj.weight"))?,
            })
        } else {
            None
        };
        let mtp_window_kv = (0..dspark.as_ref().map_or(0, |ds| ds.layers.len()))
            .map(|_| vec![0.0f32; cfg.sliding_window * d])
            .collect();

        Ok(Self {
            embed: weights.bytes("embed.weight")?,
            norm: load_f32_vec(weights, "norm.weight")?,
            head: weights.bytes("head.weight")?,
            layers,
            dspark,
            freqs_base,
            freqs_compress,
            engram_layout,
            token_map,
            pad_compressed_id,
            state: KvState {
                window_kv,
                mtp_window_kv,
                compressors,
                compress_kv,
                index_k,
                history: Vec::with_capacity(max_seq),
                pos: 0,
                pending_verify: None,
                sampled_drafts: None,
            },
            cfg,
            max_seq,
            comm,
            expert_offset,
        })
    }

    pub fn config(&self) -> &DeepseekV41Config {
        &self.cfg
    }

    pub fn pos(&self) -> usize {
        self.state.pos
    }

    pub fn reset(&mut self) {
        self.state.pos = 0;
        self.state.history.clear();
        self.state.pending_verify = None;
        self.state.sampled_drafts = None;
        for w in &mut self.state.window_kv {
            w.fill(0.0);
        }
        for w in &mut self.state.mtp_window_kv {
            w.fill(0.0);
        }
        for c in self.state.compressors.values_mut() {
            c.reset();
        }
        for c in self.state.compress_kv.values_mut() {
            c.fill(0.0);
        }
        for k in self.state.index_k.values_mut() {
            k.fill(0.0);
        }
    }

    /// Vocabulary size (`logits.len()`).
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    /// Maximum sequence length this instance was allocated for.
    pub fn capacity(&self) -> usize {
        self.max_seq
    }

    /// Number of tokens currently committed in the KV / Engram state.
    pub fn next_position(&self) -> usize {
        self.state.pos
    }

    /// Exact host heap bytes that [`snapshot`](Self::snapshot) would allocate at the current position.
    pub fn estimate_snapshot_bytes(&self) -> usize {
        let pos = self.state.pos;
        let d = self.cfg.head_dim;
        let idim = self.cfg.index_head_dim;
        let f32_bytes = std::mem::size_of::<f32>();
        let bf16_bytes = std::mem::size_of::<u16>();
        let win: usize = self.state.window_kv.iter().map(|v| v.len() * f32_bytes).sum();
        let mtp: usize = self.state.mtp_window_kv.iter().map(|v| v.len() * f32_bytes).sum();
        let comp: usize =
            self.state.compressors.values().map(|c| (c.kv_state.len() + c.score_state.len()) * f32_bytes).sum();
        let ckv: usize = self
            .state
            .compress_kv
            .keys()
            .map(|&owner| pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0) * d * bf16_bytes)
            .sum();
        let ik: usize = self
            .state
            .index_k
            .keys()
            .map(|&owner| pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0) * idim * bf16_bytes)
            .sum();
        let hist = self.state.history.len() * std::mem::size_of::<i64>();
        win + mtp + comp + ckv + ik + hist
    }

    /// Captures only the live prefix of the KV caches, compressors, and Engram history.
    pub fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
        let pos = self.state.pos;
        let d = self.cfg.head_dim;
        let idim = self.cfg.index_head_dim;
        let mut compress_kv = HashMap::with_capacity(self.state.compress_kv.len());
        let mut index_k = HashMap::with_capacity(self.state.index_k.len());
        for (&owner, buf) in &self.state.compress_kv {
            let used = pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0);
            compress_kv.insert(owner, buf[..used * d].iter().map(|&v| f32_to_bf16(v)).collect());
        }
        for (&owner, buf) in &self.state.index_k {
            let used = pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0);
            index_k.insert(owner, buf[..used * idim].iter().map(|&v| f32_to_bf16(v)).collect());
        }
        Ok(DeepseekV41Snapshot {
            id: 0,
            pos,
            window_kv: self.state.window_kv.clone(),
            mtp_window_kv: self.state.mtp_window_kv.clone(),
            compressors: self.state.compressors.clone(),
            compress_kv,
            index_k,
            history: self.state.history.clone(),
        })
    }

    /// Restores KV caches, compressors, and Engram history from a previously captured snapshot.
    pub fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError> {
        if snap.pos > self.max_seq {
            return Err(ModelError::Capacity(format!("snapshot pos {} exceeds max_seq {}", snap.pos, self.max_seq)));
        }
        if snap.window_kv.len() != self.state.window_kv.len() {
            return Err(ModelError::Format("snapshot layer count mismatch".into()));
        }
        self.reset();
        self.state.pos = snap.pos;
        self.state.history = snap.history.clone();
        for (dst, src) in self.state.window_kv.iter_mut().zip(&snap.window_kv) {
            if dst.len() != src.len() {
                return Err(ModelError::Format("snapshot window_kv length mismatch".into()));
            }
            dst.copy_from_slice(src);
        }
        if !snap.mtp_window_kv.is_empty() {
            if snap.mtp_window_kv.len() != self.state.mtp_window_kv.len() {
                return Err(ModelError::Format("snapshot mtp_window_kv layer count mismatch".into()));
            }
            for (dst, src) in self.state.mtp_window_kv.iter_mut().zip(&snap.mtp_window_kv) {
                if dst.len() != src.len() {
                    return Err(ModelError::Format("snapshot mtp_window_kv length mismatch".into()));
                }
                dst.copy_from_slice(src);
            }
        }
        for (&owner, src) in &snap.compressors {
            let dst = self
                .state
                .compressors
                .get_mut(&owner)
                .ok_or_else(|| ModelError::Format(format!("snapshot compressor owner {owner} missing")))?;
            *dst = src.clone();
        }
        for (&owner, src) in &snap.compress_kv {
            let dst = self
                .state
                .compress_kv
                .get_mut(&owner)
                .ok_or_else(|| ModelError::Format(format!("snapshot compress_kv owner {owner} missing")))?;
            if src.len() > dst.len() {
                return Err(ModelError::Capacity(format!("snapshot compress_kv owner {owner} exceeds capacity")));
            }
            for (d, &bits) in dst[..src.len()].iter_mut().zip(src) {
                *d = bf16_to_f32(bits);
            }
        }
        for (&owner, src) in &snap.index_k {
            let dst = self
                .state
                .index_k
                .get_mut(&owner)
                .ok_or_else(|| ModelError::Format(format!("snapshot index_k owner {owner} missing")))?;
            if src.len() > dst.len() {
                return Err(ModelError::Capacity(format!("snapshot index_k owner {owner} exceeds capacity")));
            }
            for (d, &bits) in dst[..src.len()].iter_mut().zip(src) {
                *d = bf16_to_f32(bits);
            }
        }
        Ok(())
    }

    /// Runs one token through the full 40-layer backbone + Engram and returns `[vocab_size]` logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        self.step_with_ep(token, 1)
    }

    /// Runs one token while executing routed MoE across `ep_size` simulated EP ranks (summing
    /// rank partials per layer). `ep_size == 1` is plain single-rank execution; `ep_size == 3`
    /// mirrors the `ahazidgx1/2/3` `EP=3` partitioning.
    pub fn step_with_ep(&mut self, token: u32, ep_size: usize) -> Result<Vec<f32>, ModelError> {
        self.state.pending_verify = None;
        self.state.sampled_drafts = None;
        let (logits, _) = self.step_inner(Some(token), None, ep_size, true)?;
        Ok(logits)
    }

    /// Runs one image-span token (`image_mask = true`, `engram_mask = false`) using its precomputed
    /// `[hidden_size]` embedding and `gate.bias_vl` for MoE routing.
    pub fn step_image_embedding(&mut self, embed: &[f32]) -> Result<Vec<f32>, ModelError> {
        self.state.pending_verify = None;
        self.state.sampled_drafts = None;
        let (logits, _) = self.step_inner(None, Some(embed), 1, true)?;
        Ok(logits)
    }

    /// Prefills a contiguous image span of `embeds.len() / hidden_size` embeddings.
    pub fn prefill_image_embeddings(&mut self, embeds: &[f32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden_size;
        if embeds.is_empty() {
            return Ok(Vec::new());
        }
        if !embeds.len().is_multiple_of(h) {
            return Err(ModelError::Format(format!(
                "image embeddings len {} not divisible by hidden_size {h}",
                embeds.len()
            )));
        }
        let mut last = Vec::new();
        for chunk in embeds.chunks_exact(h) {
            last = self.step_image_embedding(chunk)?;
        }
        if !compute_logits {
            last.clear();
        }
        Ok(last)
    }

    fn step_inner(
        &mut self,
        token: Option<u32>,
        image_embed: Option<&[f32]>,
        ep_size: usize,
        seed_mtp: bool,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>), ModelError> {
        let is_image = image_embed.is_some();
        if let Some(tok) = token {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(ModelError::Format(format!("token id {tok} >= vocab_size {}", self.cfg.vocab_size)));
            }
        }
        if let Some(emb) = image_embed {
            if emb.len() != self.cfg.hidden_size {
                return Err(ModelError::Format(format!(
                    "image embed len {} != hidden_size {}",
                    emb.len(),
                    self.cfg.hidden_size
                )));
            }
        }
        if self.state.pos >= self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} reached max_seq {}",
                self.state.pos, self.max_seq
            )));
        }
        if ep_size == 0 || !self.cfg.n_routed_experts.is_multiple_of(ep_size) {
            return Err(ModelError::Format(format!(
                "ep_size {ep_size} does not divide n_routed_experts {}",
                self.cfg.n_routed_experts
            )));
        }

        let pos = self.state.pos;
        let h = self.cfg.hidden_size;
        let d = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let nh = self.cfg.num_attention_heads;
        let hc = self.cfg.hc_mult;
        let eps = self.cfg.rms_norm_eps;
        let win = self.cfg.sliding_window;

        let engram_hashes = if let Some(layout) = &self.engram_layout {
            if is_image {
                self.state.history.push(deepseek_engram::DEAD_TOKEN);
                None
            } else {
                let tok = token.expect("text step has token");
                self.state.history.push(self.token_map[tok as usize]);
                Some(layout.hash_at(&self.state.history, pos, self.pad_compressed_id))
            }
        } else {
            None
        };

        // Token or image-span embedding replicated across `hc_mult` streams.
        let mut streams = vec![0.0f32; hc * h];
        if let Some(emb) = image_embed {
            for s in 0..hc {
                streams[s * h..(s + 1) * h].copy_from_slice(emb);
            }
        } else {
            let tok = token.expect("text step has token") as usize;
            let emb_bytes = &self.embed[tok * h * 2..(tok + 1) * h * 2];
            let emb: Vec<f32> =
                emb_bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect();
            for s in 0..hc {
                streams[s * h..(s + 1) * h].copy_from_slice(&emb);
            }
        }
        let mut pre_mix = deepseek_hc::identity_pre_mix(hc);

        let mut shared_kv_owner: Option<usize> = None;
        let mut shared_topk: Vec<i32> = Vec::new();
        let mut shared_candidates: Option<Vec<bool>> = None;

        let mut collapsed = vec![0.0f32; h];
        let mut normed = vec![0.0f32; h];
        let mut qr_raw = vec![0.0f32; self.cfg.q_lora_rank];
        let mut qr = vec![0.0f32; self.cfg.q_lora_rank];
        let mut q = vec![0.0f32; nh * d];
        let mut wkv_raw = vec![0.0f32; d];
        let mut wkv = vec![0.0f32; d];
        let mut attn_o = vec![0.0f32; nh * d];
        let mut wo_mid = vec![0.0f32; self.cfg.o_groups * self.cfg.o_lora_rank];
        let mut attn_out = vec![0.0f32; h];
        let mut next_streams = vec![0.0f32; hc * h];
        let mut gate_logits = vec![0.0f32; self.cfg.n_routed_experts];
        let mut main_hidden = self.dspark.as_ref().map(|_| vec![0.0f32; self.cfg.dspark_target_layer_ids.len() * h]);

        for l in 0..self.cfg.num_hidden_layers {
            let layer = &self.layers[l];

            // 1. Optional Engram injection (before attention).
            if let (Some(eg), Some(hashes)) = (&layer.engram, &engram_hashes) {
                let ids = &hashes[eg.layer_hash_idx];
                let e_dim = self.cfg.engram_head_dim;
                let mut gathered = vec![0.0f32; ids.len() * e_dim];
                if let Some(scales) = eg.embed_scales {
                    deepseek_engram::gather_mxfp8_rows(eg.embed_values, scales, e_dim, ids, &mut gathered);
                } else {
                    for (slot, &row) in ids.iter().enumerate() {
                        let bytes = &eg.embed_values[row * e_dim * 2..(row + 1) * e_dim * 2];
                        for (o, &c) in
                            gathered[slot * e_dim..(slot + 1) * e_dim].iter_mut().zip(bytes.as_chunks::<2>().0)
                        {
                            *o = bf16_to_f32(u16::from_le_bytes(c));
                        }
                    }
                }
                let mut kv = vec![0.0f32; self.cfg.engram_out_dim()];
                eg.wkv.matvec(self.cfg.engram_out_dim(), self.cfg.engram_in_dim(), &gathered, &mut kv);
                deepseek_engram::inject(&streams, &kv, &eg.q_weight, &eg.k_weight, hc, h, eps, true, &mut next_streams);
                std::mem::swap(&mut streams, &mut next_streams);
            }

            // DSpark reads the attention input of its target layers (`h.mean(dim=2)` before the block).
            if let Some(mh) = main_hidden.as_mut() {
                if let Some(slot) = self.cfg.dspark_target_layer_ids.iter().position(|&id| id == l) {
                    let inv_hc = 1.0 / (hc as f32);
                    let dst = &mut mh[slot * h..(slot + 1) * h];
                    for (j, out_v) in dst.iter_mut().enumerate() {
                        let mut acc = 0.0f32;
                        for s in 0..hc {
                            acc += streams[s * h + j];
                        }
                        *out_v = acc * inv_hc;
                    }
                }
            }

            // 2. Attention sub-block with lagged mHC.
            let attn_mix = deepseek_hc::hc_mixes(
                &streams,
                &layer.hc_attn_fn,
                &layer.hc_attn_scale,
                &layer.hc_attn_base,
                hc,
                h,
                eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
            );
            deepseek_hc::hc_pre(&streams, &pre_mix, h, &mut collapsed);
            cpu::rmsnorm(&collapsed, &layer.attn_norm, eps, &mut normed);

            let ratio = self.cfg.compress_ratios[l];
            let freqs = if ratio > 0 { &self.freqs_compress } else { &self.freqs_base };

            layer.wq_a.matvec(self.cfg.q_lora_rank, h, &normed, &mut qr_raw);
            cpu::rmsnorm(&qr_raw, &layer.q_norm, eps, &mut qr);
            layer.wq_b.matvec(nh * d, self.cfg.q_lora_rank, &qr, &mut q);
            deepseek_attn::apply_interleaved_rope_inplace(&mut q, nh, d, rd, pos, freqs, false);

            layer.wkv.matvec(d, h, &normed, &mut wkv_raw);
            cpu::rmsnorm(&wkv_raw, &layer.kv_norm, eps, &mut wkv);
            deepseek_attn::apply_interleaved_rope_inplace(&mut wkv, 1, d, rd, pos, freqs, false);
            blockfloat::act_quant_fp8_ue8m0_inplace(&mut wkv);
            let win_slot = pos % win;
            self.state.window_kv[l][win_slot * d..(win_slot + 1) * d].copy_from_slice(&wkv);
            let mut all_idxs = deepseek_attn::window_slot_indices(win, pos);

            // Compressed KV + two-level Indexer when compress_ratio > 0.
            let kv_buf: Vec<f32>;
            let kv_slice: &[f32] = if let Some(nz_ratio) = std::num::NonZeroUsize::new(ratio) {
                let comp_len = (pos + 1) / nz_ratio;
                let mut latent: Option<Vec<f32>> = None;
                if let Some(comp_w) = &layer.compressor {
                    let mut ckv = vec![0.0f32; d];
                    cpu::matvec_bf16(comp_w.wkv, d, h, &normed, &mut ckv);
                    let cscore = comp_w.wgate.map(|wg| {
                        let mut s = vec![0.0f32; d];
                        cpu::matvec_bf16(wg, d, h, &normed, &mut s);
                        s
                    });
                    latent = self.state.compressors.get_mut(&l).unwrap().push_token(
                        pos,
                        &ckv,
                        cscore.as_deref(),
                        &comp_w.norm,
                        eps,
                    );
                    shared_kv_owner = Some(l);
                }

                let owner = shared_kv_owner.expect("kv_source layer precedes compressed layer");
                if let Some(idx_w) = &layer.indexer {
                    let idim = self.cfg.index_head_dim;
                    let ih = self.cfg.index_n_heads;
                    if let (Some(wk), Some(kn), Some(lat)) = (idx_w.wk, &idx_w.k_norm, &latent) {
                        let mut k_raw = vec![0.0f32; idim];
                        cpu::matvec_bf16(wk, idim, d, lat, &mut k_raw);
                        let mut k_idx = vec![0.0f32; idim];
                        cpu::rmsnorm(&k_raw, kn, eps, &mut k_idx);
                        let fpos = pos + 1 - ratio;
                        deepseek_attn::apply_interleaved_rope_inplace(&mut k_idx, 1, idim, rd, fpos, freqs, false);
                        blockfloat::act_quant_fp4_ue8m0_inplace(&mut k_idx);
                        let slot = pos / nz_ratio;
                        self.state.index_k.get_mut(&owner).unwrap()[slot * idim..(slot + 1) * idim]
                            .copy_from_slice(&k_idx);
                    }
                    if comp_len == 0 {
                        shared_topk.clear();
                    } else {
                        let mut iq = vec![0.0f32; ih * idim];
                        idx_w.wq_b.matvec(ih * idim, self.cfg.q_lora_rank, &qr, &mut iq);
                        deepseek_attn::apply_interleaved_rope_inplace(&mut iq, ih, idim, rd, pos, freqs, false);
                        blockfloat::act_quant_fp4_ue8m0_inplace(&mut iq);

                        let mut iw = vec![0.0f32; ih];
                        cpu::matvec_bf16(idx_w.weights_proj, ih, h, &normed, &mut iw);
                        let wscale = (idim as f32).powf(-0.5) * (ih as f32).powf(-0.5);
                        for v in &mut iw {
                            *v *= wscale;
                        }
                        let mut scores = vec![0.0f32; comp_len];
                        let ik = &self.state.index_k[&owner][..comp_len * idim];
                        deepseek_attn::indexer_scores(&iq, ik, &iw, ih, idim, comp_len, &mut scores);

                        if self.cfg.candidate_source_layer_id == Some(l) {
                            shared_candidates = Some(deepseek_attn::select_candidate_blocks(
                                &scores,
                                comp_len,
                                self.cfg.candidate_topk_blocks,
                                self.cfg.candidate_block_size,
                            ));
                        }
                        let mask =
                            self.cfg.candidate_source_layer_id.filter(|&src| l > src).and(shared_candidates.as_deref());
                        shared_topk =
                            deepseek_attn::select_topk_compressed(&scores, comp_len, mask, self.cfg.index_topk, win);
                    }
                }

                if let Some(mut lat) = latent {
                    let fpos = pos + 1 - ratio;
                    deepseek_attn::apply_interleaved_rope_inplace(&mut lat, 1, d, rd, fpos, freqs, false);
                    blockfloat::act_quant_fp4_e4m3_inplace(&mut lat);
                    let slot = pos / nz_ratio;
                    self.state.compress_kv.get_mut(&owner).unwrap()[slot * d..(slot + 1) * d].copy_from_slice(&lat);
                }

                all_idxs.extend_from_slice(&shared_topk);
                kv_buf = [self.state.window_kv[l].as_slice(), &self.state.compress_kv[&owner][..comp_len * d]].concat();
                &kv_buf
            } else {
                &self.state.window_kv[l]
            };

            deepseek_attn::sparse_attn_token(&q, kv_slice, &layer.attn_sink, &all_idxs, nh, d, &mut attn_o);
            deepseek_attn::apply_interleaved_rope_inplace(&mut attn_o, nh, d, rd, pos, freqs, true);
            deepseek_attn::grouped_wo_a(
                &mut attn_o,
                &layer.wo_a_f32,
                self.cfg.o_groups,
                self.cfg.heads_per_o_group() * d,
                self.cfg.o_lora_rank,
                &mut wo_mid,
            );
            layer.wo_b.matvec(h, self.cfg.o_groups * self.cfg.o_lora_rank, &wo_mid, &mut attn_out);

            deepseek_hc::hc_post(&attn_out, &streams, &attn_mix.post, &attn_mix.comb, h, &mut next_streams);
            std::mem::swap(&mut streams, &mut next_streams);

            // 3. FFN / MoE sub-block with lagged mHC.
            let ffn_mix = deepseek_hc::hc_mixes(
                &streams,
                &layer.hc_ffn_fn,
                &layer.hc_ffn_scale,
                &layer.hc_ffn_base,
                hc,
                h,
                eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
            );
            deepseek_hc::hc_pre(&streams, &attn_mix.pre, h, &mut collapsed);
            cpu::rmsnorm(&collapsed, &layer.ffn_norm, eps, &mut normed);

            cpu::matvec_bf16(layer.gate_weight, self.cfg.n_routed_experts, h, &normed, &mut gate_logits);
            let gate_bias =
                if is_image { layer.gate_bias_vl.as_deref().unwrap_or(&layer.gate_bias) } else { &layer.gate_bias };
            let chosen = match self.cfg.scoring_func {
                ScoringFunc::SqrtSoftplus => router::choose_sqrtsoftplus(
                    &gate_logits,
                    gate_bias,
                    self.cfg.num_experts_per_tok,
                    self.cfg.norm_topk_prob,
                    self.cfg.routed_scaling_factor,
                ),
                ScoringFunc::Sigmoid => router::choose(
                    &gate_logits,
                    gate_bias,
                    self.cfg.num_experts_per_tok,
                    self.cfg.routed_scaling_factor,
                ),
                ScoringFunc::Softmax => router::softmax_topk(&gate_logits, self.cfg.num_experts_per_tok),
            };

            let ffn_out = self.run_moe_layer(layer, &normed, &chosen, ep_size, self.expert_offset)?;
            deepseek_hc::hc_post(&ffn_out, &streams, &ffn_mix.post, &ffn_mix.comb, h, &mut next_streams);
            std::mem::swap(&mut streams, &mut next_streams);
            pre_mix = ffn_mix.pre;
        }

        self.state.pos += 1;
        if seed_mtp {
            if let Some(mh) = main_hidden.as_deref() {
                self.seed_mtp_kv(pos, mh);
            }
        }

        deepseek_hc::hc_pre(&streams, &pre_mix, h, &mut collapsed);
        cpu::rmsnorm(&collapsed, &self.norm, eps, &mut normed);
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        cpu::matvec_bf16(self.head, self.cfg.vocab_size, h, &normed, &mut logits);
        Ok((logits, main_hidden))
    }

    /// Projects `main_hidden` at position `pos` through `mtp.0.main_proj` + `main_norm` and seeds
    /// every DSpark stage's sliding-window KV ring buffer at `pos % sliding_window`.
    fn seed_mtp_kv(&mut self, pos: usize, main_hidden: &[f32]) {
        let Some(ds) = &self.dspark else { return };
        let h = self.cfg.hidden_size;
        let d = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let eps = self.cfg.rms_norm_eps;
        let win = self.cfg.sliding_window;

        let mut main_raw = vec![0.0f32; h];
        let mut main_x = vec![0.0f32; h];
        ds.main_proj.matvec(h, main_hidden.len(), main_hidden, &mut main_raw);
        cpu::rmsnorm(&main_raw, &ds.main_norm, eps, &mut main_x);

        let mut wkv_raw = vec![0.0f32; d];
        let mut wkv = vec![0.0f32; d];
        let win_slot = pos % win;
        for (m, layer) in ds.layers.iter().enumerate() {
            layer.wkv.matvec(d, h, &main_x, &mut wkv_raw);
            cpu::rmsnorm(&wkv_raw, &layer.kv_norm, eps, &mut wkv);
            deepseek_attn::apply_interleaved_rope_inplace(&mut wkv, 1, d, rd, pos, &self.freqs_base, false);
            blockfloat::act_quant_fp8_ue8m0_inplace(&mut wkv);
            self.state.mtp_window_kv[m][win_slot * d..(win_slot + 1) * d].copy_from_slice(&wkv);
        }
    }

    /// Runs the 3-layer DSpark speculative draft stack conditioned on `last_token` and the
    /// already-seeded `mtp_window_kv`, returning `(draft_tokens, confidence_scores)`.
    pub fn dspark_draft_with_confidence(
        &mut self,
        last_token: u32,
        max_drafts: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        self.dspark_draft_inner(last_token, max_drafts, None)
    }

    pub fn dspark_draft_sampled(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        if !(temperature > 0.0 && temperature.is_finite()) {
            return Err(ModelError::Format(format!(
                "dspark_draft_sampled requires temperature > 0, got {temperature}"
            )));
        }
        Ok(self.dspark_draft_inner(last_token, max_drafts, Some((temperature, seed)))?.0)
    }

    fn dspark_draft_inner(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        sampled: Option<(f32, u64)>,
    ) -> Result<(Vec<u32>, Vec<f32>), ModelError> {
        self.state.sampled_drafts = None;
        let Some(ds) = &self.dspark else {
            return Ok((Vec::new(), Vec::new()));
        };
        let block = self.cfg.dspark_block_size;
        let pos = self.state.pos;
        if block == 0 || max_drafts == 0 || pos == 0 || pos + block > self.max_seq {
            return Ok((Vec::new(), Vec::new()));
        }
        if (last_token as usize) >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("draft token {last_token} >= vocab_size {}", self.cfg.vocab_size)));
        }

        let h = self.cfg.hidden_size;
        let d = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let nh = self.cfg.num_attention_heads;
        let hc = self.cfg.hc_mult;
        let eps = self.cfg.rms_norm_eps;
        let win = self.cfg.sliding_window;
        let noise = self.cfg.dspark_noise_token_id;

        // Build [last_token, noise, ..., noise] embeddings expanded across `hc_mult` streams.
        let mut streams: Vec<Vec<f32>> = Vec::with_capacity(block);
        for b in 0..block {
            let tok = if b == 0 { last_token } else { noise } as usize;
            let emb_bytes = &self.embed[tok * h * 2..(tok + 1) * h * 2];
            let emb: Vec<f32> =
                emb_bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect();
            let mut sbuf = vec![0.0f32; hc * h];
            for s in 0..hc {
                sbuf[s * h..(s + 1) * h].copy_from_slice(&emb);
            }
            streams.push(sbuf);
        }
        let mut pre_mixes: Vec<Vec<f32>> = (0..block).map(|_| deepseek_hc::identity_pre_mix(hc)).collect();

        // Bidirectional DSpark attention index list: committed window slots + all `block` draft slots.
        let mut topk_idxs: Vec<i32> = Vec::with_capacity(win.min(pos) + block);
        for i in 0..win.min(pos) {
            topk_idxs.push(i as i32);
        }
        for b in 0..block {
            topk_idxs.push((win + b) as i32);
        }

        let mut collapsed = vec![0.0f32; h];
        let mut normed = vec![0.0f32; h];
        let mut qr_raw = vec![0.0f32; self.cfg.q_lora_rank];
        let mut qr = vec![0.0f32; self.cfg.q_lora_rank];
        let mut qs = vec![vec![0.0f32; nh * d]; block];
        let mut wkv_raw = vec![0.0f32; d];
        let mut draft_kv = vec![0.0f32; block * d];
        let mut attn_o = vec![0.0f32; nh * d];
        let mut wo_mid = vec![0.0f32; self.cfg.o_groups * self.cfg.o_lora_rank];
        let mut attn_out = vec![0.0f32; h];
        let mut next_streams = vec![0.0f32; hc * h];
        let mut gate_logits = vec![0.0f32; self.cfg.dspark_n_routed_experts];

        for (m, layer) in ds.layers.iter().enumerate() {
            let mut attn_mixes = Vec::with_capacity(block);
            for b in 0..block {
                let mix = deepseek_hc::hc_mixes(
                    &streams[b],
                    &layer.hc_attn_fn,
                    &layer.hc_attn_scale,
                    &layer.hc_attn_base,
                    hc,
                    h,
                    eps,
                    self.cfg.hc_sinkhorn_iters,
                    self.cfg.hc_eps,
                );
                deepseek_hc::hc_pre(&streams[b], &pre_mixes[b], h, &mut collapsed);
                cpu::rmsnorm(&collapsed, &layer.attn_norm, eps, &mut normed);

                layer.wq_a.matvec(self.cfg.q_lora_rank, h, &normed, &mut qr_raw);
                cpu::rmsnorm(&qr_raw, &layer.q_norm, eps, &mut qr);
                layer.wq_b.matvec(nh * d, self.cfg.q_lora_rank, &qr, &mut qs[b]);
                deepseek_attn::apply_interleaved_rope_inplace(&mut qs[b], nh, d, rd, pos + b, &self.freqs_base, false);

                layer.wkv.matvec(d, h, &normed, &mut wkv_raw);
                let kv_slot = &mut draft_kv[b * d..(b + 1) * d];
                cpu::rmsnorm(&wkv_raw, &layer.kv_norm, eps, kv_slot);
                deepseek_attn::apply_interleaved_rope_inplace(kv_slot, 1, d, rd, pos + b, &self.freqs_base, false);
                blockfloat::act_quant_fp8_ue8m0_inplace(kv_slot);
                attn_mixes.push(mix);
            }

            let kv_buf = [self.state.mtp_window_kv[m].as_slice(), draft_kv.as_slice()].concat();
            for b in 0..block {
                deepseek_attn::sparse_attn_token(&qs[b], &kv_buf, &layer.attn_sink, &topk_idxs, nh, d, &mut attn_o);
                deepseek_attn::apply_interleaved_rope_inplace(&mut attn_o, nh, d, rd, pos + b, &self.freqs_base, true);
                deepseek_attn::grouped_wo_a(
                    &mut attn_o,
                    &layer.wo_a_f32,
                    self.cfg.o_groups,
                    self.cfg.heads_per_o_group() * d,
                    self.cfg.o_lora_rank,
                    &mut wo_mid,
                );
                layer.wo_b.matvec(h, self.cfg.o_groups * self.cfg.o_lora_rank, &wo_mid, &mut attn_out);
                deepseek_hc::hc_post(
                    &attn_out,
                    &streams[b],
                    &attn_mixes[b].post,
                    &attn_mixes[b].comb,
                    h,
                    &mut next_streams,
                );
                std::mem::swap(&mut streams[b], &mut next_streams);

                let ffn_mix = deepseek_hc::hc_mixes(
                    &streams[b],
                    &layer.hc_ffn_fn,
                    &layer.hc_ffn_scale,
                    &layer.hc_ffn_base,
                    hc,
                    h,
                    eps,
                    self.cfg.hc_sinkhorn_iters,
                    self.cfg.hc_eps,
                );
                deepseek_hc::hc_pre(&streams[b], &attn_mixes[b].pre, h, &mut collapsed);
                cpu::rmsnorm(&collapsed, &layer.ffn_norm, eps, &mut normed);

                cpu::matvec_bf16(layer.gate_weight, self.cfg.dspark_n_routed_experts, h, &normed, &mut gate_logits);
                let chosen = match self.cfg.scoring_func {
                    ScoringFunc::SqrtSoftplus => router::choose_sqrtsoftplus(
                        &gate_logits,
                        &layer.gate_bias,
                        self.cfg.dspark_num_experts_per_tok,
                        self.cfg.norm_topk_prob,
                        self.cfg.routed_scaling_factor,
                    ),
                    ScoringFunc::Sigmoid => router::choose(
                        &gate_logits,
                        &layer.gate_bias,
                        self.cfg.dspark_num_experts_per_tok,
                        self.cfg.routed_scaling_factor,
                    ),
                    ScoringFunc::Softmax => router::softmax_topk(&gate_logits, self.cfg.dspark_num_experts_per_tok),
                };

                let ffn_out = self.run_moe_layer(layer, &normed, &chosen, 1, ds.expert_offset)?;
                deepseek_hc::hc_post(&ffn_out, &streams[b], &ffn_mix.post, &ffn_mix.comb, h, &mut next_streams);
                std::mem::swap(&mut streams[b], &mut next_streams);
                pre_mixes[b] = ffn_mix.pre;
            }
        }

        // Markov head + confidence head (matches `DSparkBlock.forward_head`).
        let vocab = self.cfg.vocab_size;
        let rank_m = self.cfg.dspark_markov_rank;
        let mut logits = vec![0.0f32; vocab];
        let mut bias = vec![0.0f32; vocab];
        let mut markov_emb = vec![0.0f32; rank_m];
        let mut drafts = Vec::with_capacity(block);
        let mut confs = Vec::with_capacity(block);
        let mut prev_tok = last_token as usize;
        let keep = max_drafts.min(block);
        let mut cache_logits = Vec::with_capacity(if sampled.is_some() { keep } else { 0 });
        let mut cache_max = Vec::with_capacity(if sampled.is_some() { keep } else { 0 });
        let mut cache_sum = Vec::with_capacity(if sampled.is_some() { keep } else { 0 });
        let mut cache_prob = Vec::with_capacity(if sampled.is_some() { keep } else { 0 });
        for b in 0..keep {
            deepseek_hc::hc_pre(&streams[b], &pre_mixes[b], h, &mut collapsed);
            cpu::rmsnorm(&collapsed, &ds.norm, eps, &mut normed);
            cpu::matvec_bf16(self.head, vocab, h, &normed, &mut logits);

            let me_bytes = &ds.markov_embed[prev_tok * rank_m * 2..(prev_tok + 1) * rank_m * 2];
            for (dst, &c) in markov_emb.iter_mut().zip(me_bytes.as_chunks::<2>().0) {
                *dst = bf16_to_f32(u16::from_le_bytes(c));
            }
            cpu::matvec_bf16(ds.markov_head, vocab, rank_m, &markov_emb, &mut bias);
            for (l, &bi) in logits.iter_mut().zip(&bias) {
                *l += bi;
            }
            let next_tok = if let Some((temp, base_seed)) = sampled {
                let step_seed = base_seed.wrapping_add((b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let (tok, prob, max_l, sum_e) = sample_softmax_gumbel(&logits, temp, step_seed);
                cache_logits.push(logits.clone());
                cache_max.push(max_l);
                cache_sum.push(sum_e);
                cache_prob.push(prob);
                tok
            } else {
                logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(0)
            };
            let conf: f32 =
                collapsed.iter().chain(markov_emb.iter()).zip(&ds.confidence_proj).map(|(&a, &w)| a * w).sum();
            drafts.push(next_tok);
            confs.push(conf);
            prev_tok = next_tok as usize;
        }
        if let Some((temp, _)) = sampled {
            self.state.sampled_drafts = Some(SampledDraftCache {
                draft_ids: drafts.clone(),
                temperature: temp,
                logits: cache_logits,
                max_q: cache_max,
                sum_q: cache_sum,
                prob_q: cache_prob,
            });
        }
        Ok((drafts, confs))
    }

    pub fn verify_tokens_sampled(
        &mut self,
        tokens: &[u32],
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_tokens_sampled called with empty slice".into()));
        }
        if !(temperature > 0.0 && temperature.is_finite()) {
            return Err(ModelError::Format(format!(
                "verify_tokens_sampled requires temperature > 0, got {temperature}"
            )));
        }
        let cache = self.state.sampled_drafts.take().ok_or_else(|| {
            ModelError::Format("verify_tokens_sampled called without preceding dspark_draft_sampled".into())
        })?;
        if tokens.len() != 1 + cache.draft_ids.len()
            || tokens[1..] != cache.draft_ids[..]
            || cache.temperature != temperature
        {
            return Err(ModelError::Format(
                "verify_tokens_sampled tokens or temperature do not match dspark_draft_sampled".into(),
            ));
        }
        let p_logits = self.verify_tokens(tokens)?;
        let k = cache.draft_ids.len();
        let inv_t = 1.0 / (temperature as f64);
        let mut emitted = Vec::with_capacity(tokens.len());
        let mut rejected_at: Option<(usize, f32, f64)> = None;
        let mut acc_rng = seed;
        for (i, row) in p_logits.iter().enumerate().take(k) {
            let (p_max, p_sum) = softmax_stats(row, temperature);
            let d = cache.draft_ids[i] as usize;
            let p_prob =
                if p_sum > 0.0 && p_max.is_finite() { (((row[d] - p_max) as f64) * inv_t).exp() / p_sum } else { 0.0 };
            let u_acc = splitmix64_next(&mut acc_rng);
            if cache.prob_q[i] > 0.0 && u_acc * cache.prob_q[i] <= p_prob {
                emitted.push(cache.draft_ids[i]);
            } else {
                rejected_at = Some((i, p_max, p_sum));
                break;
            }
        }
        if let Some((r, p_max, p_sum)) = rejected_at {
            let pos_seed = seed.wrapping_add(((r + 1) as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
            let res_seed = seed.wrapping_add(((r + 1) as u64).wrapping_mul(0xA076_1D64_78BD_642F));
            let fallback = sample_softmax_gumbel(&p_logits[r], temperature, pos_seed).0;
            let tok = sample_residual_gumbel(
                &p_logits[r],
                p_max,
                p_sum,
                &cache.logits[r],
                cache.max_q[r],
                cache.sum_q[r],
                temperature,
                res_seed,
                fallback,
            );
            emitted.push(tok);
        } else {
            let bonus_seed = seed.wrapping_add(((k + 1) as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93));
            let (bonus, _, _, _) = sample_softmax_gumbel(&p_logits[k], temperature, bonus_seed);
            emitted.push(bonus);
        }
        Ok(emitted)
    }

    pub fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_tokens called with empty slice".into()));
        }
        self.state.pending_verify = None;
        self.state.sampled_drafts = None;
        let base_pos = self.state.pos;
        let mut out = Vec::with_capacity(tokens.len());
        let mut post_step_snaps = Vec::with_capacity(tokens.len());
        let mut main_hiddens = Vec::with_capacity(tokens.len());
        for &tok in tokens {
            let (logits, mh) = self.step_inner(Some(tok), None, 1, false)?;
            out.push(logits);
            post_step_snaps.push(self.snapshot()?);
            if let Some(m) = mh {
                main_hiddens.push(m);
            }
        }
        self.state.pending_verify = Some(PendingVerify { base_pos, post_step_snaps, main_hiddens });
        Ok(out)
    }

    pub fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        let pending = self
            .state
            .pending_verify
            .take()
            .ok_or_else(|| ModelError::Format("commit_verified called without pending verify_tokens".into()))?;
        if keep == 0 || keep > pending.post_step_snaps.len() {
            return Err(ModelError::Format(format!(
                "commit_verified keep {keep} out of range 1..={}",
                pending.post_step_snaps.len()
            )));
        }
        if keep < pending.post_step_snaps.len() {
            self.restore(&pending.post_step_snaps[keep - 1])?;
        }
        for (i, mh) in pending.main_hiddens.iter().take(keep).enumerate() {
            self.seed_mtp_kv(pending.base_pos + i, mh);
        }
        Ok(())
    }

    fn run_moe_layer(
        &self,
        layer: &LayerWeights<'a>,
        x: &[f32],
        chosen: &[(usize, f32)],
        ep_size: usize,
        expert_offset: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden_size;
        let inter = self.cfg.moe_intermediate_size;
        let rank = self.comm.rank();
        let world_size = self.comm.world_size();
        match (&layer.routed, &layer.shared_w1, &layer.shared_w2, &layer.shared_w3) {
            (
                RoutedExperts::Mxfp4(exps),
                LinearRef::Fp8 { values: s1v, scales: s1s },
                LinearRef::Fp8 { values: s2v, scales: s2s },
                LinearRef::Fp8 { values: s3v, scales: s3s },
            ) => {
                let sw1 = Fp8Block2dWeight { values: s1v, scales: s1s };
                let sw2 = Fp8Block2dWeight { values: s2v, scales: s2s };
                let sw3 = Fp8Block2dWeight { values: s3v, scales: s3s };
                if world_size > 1 {
                    let mut out = vec![0.0f32; h];
                    let mut g = vec![0.0f32; inter];
                    let mut u = vec![0.0f32; inter];
                    let mut act = vec![0.0f32; inter];
                    let mut down = vec![0.0f32; h];
                    for &(ei, weight) in chosen {
                        if ei < expert_offset || ei >= expert_offset + exps.len() {
                            continue;
                        }
                        let exp = &exps[ei - expert_offset];
                        blockfloat::matvec_mxfp4_quant_act(exp.w1_codes, exp.w1_scales, inter, h, x, &mut g);
                        blockfloat::matvec_mxfp4_quant_act(exp.w3_codes, exp.w3_scales, inter, h, x, &mut u);
                        moe::silu_mul_clamped(&g, &u, self.cfg.swiglu_limit, &mut act);
                        for v in &mut act {
                            *v *= weight;
                        }
                        blockfloat::matvec_mxfp4_quant_act(exp.w2_codes, exp.w2_scales, h, inter, &act, &mut down);
                        for (o, &dv) in out.iter_mut().zip(&down) {
                            *o += dv;
                        }
                    }
                    if rank == 0 {
                        blockfloat::matvec_fp8_block2d(sw1.values, sw1.scales, inter, h, x, &mut g);
                        blockfloat::matvec_fp8_block2d(sw3.values, sw3.scales, inter, h, x, &mut u);
                        moe::silu_mul_clamped(&g, &u, self.cfg.swiglu_limit, &mut act);
                        blockfloat::matvec_fp8_block2d(sw2.values, sw2.scales, h, inter, &act, &mut down);
                        for (o, &dv) in out.iter_mut().zip(&down) {
                            *o += dv;
                        }
                    }
                    self.comm.allreduce_sum_f32(&mut out)?;
                    return Ok(out);
                }
                if ep_size == 1 {
                    let w = DeepseekMxfp4Weights {
                        expert_offset: 0,
                        experts: exps,
                        shared_w1: sw1,
                        shared_w2: sw2,
                        shared_w3: sw3,
                    };
                    return Ok(moe::deepseek_step_mxfp4_with_routing(
                        x,
                        &w,
                        h,
                        inter,
                        inter,
                        self.cfg.swiglu_limit,
                        chosen,
                    ));
                }
                // Simulated EP across `ep_size` ranks: each rank computes its routed slice,
                // rank 0 adds the shared expert, and partials are summed (AllReduce).
                let per_rank = exps.len() / ep_size;
                let zero_v = vec![0u8; inter * h];
                let zero_s = vec![127u8; (inter / 32) * (h / 32)];
                let zero_sw = Fp8Block2dWeight { values: &zero_v, scales: &zero_s };
                let mut sum = vec![0.0f32; h];
                for rank in 0..ep_size {
                    let w = DeepseekMxfp4Weights {
                        expert_offset: rank * per_rank,
                        experts: &exps[rank * per_rank..(rank + 1) * per_rank],
                        shared_w1: if rank == 0 { sw1 } else { zero_sw },
                        shared_w2: if rank == 0 { sw2 } else { zero_sw },
                        shared_w3: if rank == 0 { sw3 } else { zero_sw },
                    };
                    let partial =
                        moe::deepseek_step_mxfp4_with_routing(x, &w, h, inter, inter, self.cfg.swiglu_limit, chosen);
                    for (a, &b) in sum.iter_mut().zip(&partial) {
                        *a += b;
                    }
                }
                Ok(sum)
            }
            (RoutedExperts::Bf16(exps), LinearRef::Bf16(s1), LinearRef::Bf16(s2), LinearRef::Bf16(s3)) => {
                let mut out = vec![0.0f32; h];
                let mut g = vec![0.0f32; inter];
                let mut u = vec![0.0f32; inter];
                let mut act = vec![0.0f32; inter];
                let mut down = vec![0.0f32; h];
                for &(ei, weight) in chosen {
                    if ei < expert_offset || ei >= expert_offset + exps.len() {
                        continue;
                    }
                    let (w1, w2, w3) = exps[ei - expert_offset];
                    cpu::matvec_bf16(w1, inter, h, x, &mut g);
                    cpu::matvec_bf16(w3, inter, h, x, &mut u);
                    moe::silu_mul_clamped(&g, &u, self.cfg.swiglu_limit, &mut act);
                    for v in &mut act {
                        *v *= weight;
                    }
                    cpu::matvec_bf16(w2, h, inter, &act, &mut down);
                    for (o, &dv) in out.iter_mut().zip(&down) {
                        *o += dv;
                    }
                }
                if rank == 0 {
                    cpu::matvec_bf16(s1, inter, h, x, &mut g);
                    cpu::matvec_bf16(s3, inter, h, x, &mut u);
                    moe::silu_mul_clamped(&g, &u, self.cfg.swiglu_limit, &mut act);
                    cpu::matvec_bf16(s2, h, inter, &act, &mut down);
                    for (o, &dv) in out.iter_mut().zip(&down) {
                        *o += dv;
                    }
                }
                if world_size > 1 {
                    self.comm.allreduce_sum_f32(&mut out)?;
                }
                Ok(out)
            }
            _ => unreachable!("validate_weights ensures consistent weight format"),
        }
    }

    /// Greedy generation from `prompt`, stopping after `max_new` tokens or when `eos` is generated.
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        on_token: &mut impl FnMut(u32),
    ) -> Result<Vec<u32>, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Format("prompt is empty".into()));
        }
        if prompt.len() + max_new > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "prompt ({}) + max_new ({max_new}) exceeds max_seq ({})",
                prompt.len(),
                self.max_seq
            )));
        }
        let mut logits = Vec::new();
        for &tok in prompt {
            logits = self.step(tok)?;
        }
        let mut out = Vec::with_capacity(max_new);
        for _ in 0..max_new {
            let next =
                logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(eos);
            out.push(next);
            on_token(next);
            if next == eos {
                break;
            }
            if out.len() < max_new {
                logits = self.step(next)?;
            }
        }
        Ok(out)
    }
}

impl DeepseekV41Model for DeepseekV41Cpu<'_> {
    fn vocab_size(&self) -> usize {
        self.vocab_size()
    }

    fn capacity(&self) -> usize {
        self.capacity()
    }

    fn next_position(&self) -> usize {
        self.next_position()
    }

    fn reset(&mut self) {
        DeepseekV41Cpu::reset(self)
    }

    fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        self.step(token)
    }

    fn prefill_image_embeddings(&mut self, embeds: &[f32], compute_logits: bool) -> Result<Vec<f32>, ModelError> {
        DeepseekV41Cpu::prefill_image_embeddings(self, embeds, compute_logits)
    }

    fn dspark_block_size(&self) -> usize {
        if self.dspark.is_some() {
            self.cfg.dspark_block_size
        } else {
            0
        }
    }

    fn max_verify_guesses(&self) -> usize {
        if self.dspark.is_some() {
            self.cfg.dspark_block_size.max(15)
        } else {
            0
        }
    }

    fn dspark_draft(&mut self, last_token: u32, max_drafts: usize) -> Result<Vec<u32>, ModelError> {
        Ok(self.dspark_draft_with_confidence(last_token, max_drafts)?.0)
    }

    fn dspark_draft_sampled(
        &mut self,
        last_token: u32,
        max_drafts: usize,
        temperature: f32,
        seed: u64,
    ) -> Result<Vec<u32>, ModelError> {
        DeepseekV41Cpu::dspark_draft_sampled(self, last_token, max_drafts, temperature, seed)
    }

    fn verify_tokens(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        DeepseekV41Cpu::verify_tokens(self, tokens)
    }

    fn verify_tokens_sampled(&mut self, tokens: &[u32], temperature: f32, seed: u64) -> Result<Vec<u32>, ModelError> {
        DeepseekV41Cpu::verify_tokens_sampled(self, tokens, temperature, seed)
    }

    fn commit_verified(&mut self, keep: usize) -> Result<(), ModelError> {
        DeepseekV41Cpu::commit_verified(self, keep)
    }

    fn estimate_snapshot_bytes(&self) -> usize {
        DeepseekV41Cpu::estimate_snapshot_bytes(self)
    }

    fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
        DeepseekV41Cpu::snapshot(self)
    }

    fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError> {
        DeepseekV41Cpu::restore(self, snap)
    }
}

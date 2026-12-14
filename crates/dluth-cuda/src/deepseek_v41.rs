//! CUDA (Blackwell `sm_121a`) backend for DeepSeek-V4.1-Flash.
//!
//! Supports both single-GPU (`world_size == 1`) and multi-node expert-parallel (`EP = world_size`,
//! e.g. `EP=3` across `ahazidgx1/2/3` over pure-Rust `libibverbs` RoCE v2 or TCP):
//! - Each rank uploads ONLY its local routed expert slice `[r * per_rank .. (r + 1) * per_rank)`
//!   (`89.65 GiB/Spark` at `EP=3` for `DeepSeek-V4.1-Flash-1214`),
//! - The 188.83 GiB MXFP8 Engram tables stay on NVMe via [`EngramTable`] (~0 GiB RAM),
//! - Every layer synchronizes its `[hidden_size]` MoE partial sum (20 KiB) via `Comm::allreduce_sum_f32`,
//! - Implements [`DeepseekV41Model`] so `dluth-serve`'s `DeepseekV41Engine` runs unchanged on GPU.

use crate::device::CudaDevice;
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, f32_to_bf16, Backend, Buffer};
use dluth_kernels::{
    blockfloat,
    deepseek_attn::{self, CompressorState},
    deepseek_engram::EngramLayout,
    deepseek_hc, router,
};
use dluth_model::comm::{Comm, SingleRankComm};
use dluth_model::deepseek_v41::config::{validate_weights, DeepseekV41Config, DeepseekV41WeightFormat, ScoringFunc};
use dluth_model::deepseek_v41::engram::build_compressed_token_map;
use dluth_model::deepseek_v41::engram_io::{EngramOpts, EngramTable};
use dluth_model::deepseek_v41::model::{DeepseekV41Model, DeepseekV41Snapshot};
use dluth_model::tokenizer::Tokenizer;
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::Arc;

fn cuda_err(e: impl std::fmt::Display) -> ModelError {
    ModelError::Device(e.to_string())
}

fn f32_as_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no padding bytes and any bit pattern is valid as `u8`; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn f32_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    // SAFETY: `f32` has no padding bytes and `s` is exclusively borrowed; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn i32_as_bytes(s: &[i32]) -> &[u8] {
    // SAFETY: `i32` has no padding bytes; lifetime matches `s`.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn load_f32_vec(w: &Weights, name: &str) -> Result<Vec<f32>, ModelError> {
    let info = w.info(name)?;
    let bytes = w.bytes(name)?;
    Ok(match info.dtype {
        dluth_core::DType::F32 => bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect(),
        dluth_core::DType::BF16 => {
            bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect()
        }
        other => return Err(ModelError::Format(format!("{name}: unexpected dtype {other:?}"))),
    })
}

fn alloc_upload(dev: &CudaDevice, bytes: &[u8]) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(bytes.len()).map_err(cuda_err)?;
    if let Err(e) = dev.upload(&buf, bytes) {
        let _ = dev.free(buf);
        return Err(cuda_err(e));
    }
    Ok(buf)
}

fn alloc_upload_f32(dev: &CudaDevice, data: &[f32]) -> Result<Buffer, ModelError> {
    alloc_upload(dev, f32_as_bytes(data))
}

fn alloc_zeroed(dev: &CudaDevice, bytes: usize) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(bytes).map_err(cuda_err)?;
    let zeros = vec![0u8; bytes];
    if let Err(e) = dev.upload(&buf, &zeros) {
        let _ = dev.free(buf);
        return Err(cuda_err(e));
    }
    Ok(buf)
}

/// Estimates total CUDA device bytes required per rank at `world_size` and `max_seq`.
pub fn estimate_device_bytes(cfg: &DeepseekV41Config, max_seq: usize, world_size: usize) -> usize {
    let h = cfg.hidden_size;
    let d = cfg.head_dim;
    let nh = cfg.num_attention_heads;
    let inter = cfg.moe_intermediate_size;
    let per_rank = cfg.n_routed_experts / world_size.max(1);
    let n_layers = cfg.num_hidden_layers;

    let expert_bytes = match cfg.weight_format {
        DeepseekV41WeightFormat::Fp8Mxfp4 => {
            let mat = inter * (h / 2) + inter * (h / 32);
            let down = h * (inter / 2) + h * (inter / 32);
            n_layers * per_rank * (2 * mat + down)
        }
        DeepseekV41WeightFormat::Bf16 => n_layers * per_rank * 3 * inter * h * 2,
    };
    let attn_per_layer = (cfg.q_lora_rank * h + nh * d * cfg.q_lora_rank + d * h + h * cfg.o_groups * cfg.o_lora_rank)
        + cfg.o_groups * cfg.o_lora_rank * cfg.heads_per_o_group() * d * 4;
    let shared_per_layer = 3 * inter * h;
    let head_bytes = cfg.vocab_size * h * 2;
    let win_kv = n_layers * cfg.sliding_window * d * 4;
    let comp_kv: usize = cfg
        .kv_source_layer_ids
        .iter()
        .map(|&l| {
            let slots = max_seq / cfg.compress_ratios[l].max(1) + 1;
            slots * (d + cfg.index_head_dim) * 4
        })
        .sum();
    expert_bytes + n_layers * (attn_per_layer + shared_per_layer) + head_bytes + win_kv + comp_kv
}

enum DevLinear {
    Fp8 { values: Buffer, scales: Buffer },
    Bf16(Buffer),
}

impl DevLinear {
    fn load(dev: &CudaDevice, w: &Weights, prefix: &str, fmt: DeepseekV41WeightFormat) -> Result<Self, ModelError> {
        Ok(match fmt {
            DeepseekV41WeightFormat::Fp8Mxfp4 => DevLinear::Fp8 {
                values: alloc_upload(dev, w.bytes(&format!("{prefix}.weight"))?)?,
                scales: alloc_upload(dev, w.bytes(&format!("{prefix}.scale"))?)?,
            },
            DeepseekV41WeightFormat::Bf16 => DevLinear::Bf16(alloc_upload(dev, w.bytes(&format!("{prefix}.weight"))?)?),
        })
    }

    fn free(self, dev: &CudaDevice) {
        match self {
            DevLinear::Fp8 { values, scales } => {
                let _ = dev.free(values);
                let _ = dev.free(scales);
            }
            DevLinear::Bf16(b) => {
                let _ = dev.free(b);
            }
        }
    }
}

struct DevMxfp4Expert {
    w1_codes: Buffer,
    w1_scales: Buffer,
    w2_codes: Buffer,
    w2_scales: Buffer,
    w3_codes: Buffer,
    w3_scales: Buffer,
}

enum DevRoutedExperts {
    Mxfp4(Vec<DevMxfp4Expert>),
    Bf16(Vec<(Buffer, Buffer, Buffer)>),
}

struct DevCompressor {
    norm: Vec<f32>,
    wkv: Buffer,
    wgate: Option<Buffer>,
}

struct DevIndexer {
    wq_b: DevLinear,
    weights_proj: Buffer,
    wk: Option<Buffer>,
    k_norm: Option<Buffer>,
}

struct DevEngramLayer {
    layer_hash_idx: usize,
    table: EngramTable,
    wkv: DevLinear,
    q_weight: Buffer,
    k_weight: Buffer,
}

struct DevLayer {
    attn_norm: Buffer,
    ffn_norm: Buffer,
    attn_sink: Buffer,
    q_norm: Buffer,
    kv_norm: Buffer,
    wq_a: DevLinear,
    wq_b: DevLinear,
    wkv: DevLinear,
    wo_a_f32: Buffer,
    wo_b: DevLinear,
    compressor: Option<DevCompressor>,
    indexer: Option<DevIndexer>,
    gate_weight: Buffer,
    gate_bias: Vec<f32>,
    shared_w1: DevLinear,
    shared_w2: DevLinear,
    shared_w3: DevLinear,
    routed: DevRoutedExperts,
    hc_attn_fn: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_attn_scale: [f32; 3],
    hc_ffn_fn: Vec<f32>,
    hc_ffn_base: Vec<f32>,
    hc_ffn_scale: [f32; 3],
    engram: Option<DevEngramLayer>,
}

struct Kernels<'m> {
    act_quant_fp8_ue8m0: Kernel<'m>,
    act_quant_fp4_ue8m0: Kernel<'m>,
    act_quant_fp4_e4m3: Kernel<'m>,
    mxfp4_matvec: Kernel<'m>,
    fp8_block2d_matvec: Kernel<'m>,
    bf16_matvec: Kernel<'m>,
    rmsnorm: Kernel<'m>,
    silu_mul_clamped_scale: Kernel<'m>,
    rope_interleaved: Kernel<'m>,
    hc_pre: Kernel<'m>,
    hc_post: Kernel<'m>,
    indexer_scores: Kernel<'m>,
    sparse_attn_token: Kernel<'m>,
    grouped_wo_a: Kernel<'m>,
    engram_inject: Kernel<'m>,
}

impl<'m> Kernels<'m> {
    fn load(module: &'m Module<'_>) -> Result<Self, ModelError> {
        let k = |name: &str| module.kernel(name).map_err(cuda_err);
        Ok(Self {
            act_quant_fp8_ue8m0: k("ds_act_quant_fp8_ue8m0")?,
            act_quant_fp4_ue8m0: k("ds_act_quant_fp4_ue8m0")?,
            act_quant_fp4_e4m3: k("ds_act_quant_fp4_e4m3")?,
            mxfp4_matvec: k("ds_mxfp4_matvec")?,
            fp8_block2d_matvec: k("ds_fp8_block2d_matvec")?,
            bf16_matvec: k("ds_bf16_matvec")?,
            rmsnorm: k("ds_rmsnorm")?,
            silu_mul_clamped_scale: k("ds_silu_mul_clamped_scale")?,
            rope_interleaved: k("ds_rope_interleaved")?,
            hc_pre: k("ds_hc_pre")?,
            hc_post: k("ds_hc_post")?,
            indexer_scores: k("ds_indexer_scores")?,
            sparse_attn_token: k("ds_sparse_attn_token")?,
            grouped_wo_a: k("ds_grouped_wo_a")?,
            engram_inject: k("ds_engram_inject")?,
        })
    }
}

struct Scratch {
    streams: Buffer,
    next_streams: Buffer,
    collapsed: Buffer,
    normed: Buffer,
    quant_tmp: Buffer,
    qr_raw: Buffer,
    qr: Buffer,
    q: Buffer,
    wkv_raw: Buffer,
    wkv: Buffer,
    attn_o: Buffer,
    wo_mid: Buffer,
    attn_out: Buffer,
    gate_logits: Buffer,
    moe_g: Buffer,
    moe_u: Buffer,
    moe_act: Buffer,
    moe_out: Buffer,
    hc_pre_w: Buffer,
    hc_post_w: Buffer,
    hc_comb_w: Buffer,
    iq: Buffer,
    iw: Buffer,
    ik_tmp: Buffer,
    comp_kv_tmp: Buffer,
    comp_score_tmp: Buffer,
    comp_lat_tmp: Buffer,
    scores: Buffer,
    all_idxs: Buffer,
    kv_gather: Buffer,
    engram_in: Buffer,
    engram_kv: Buffer,
    logits: Buffer,
}

/// Blackwell `sm_121a` CUDA implementation of DeepSeek-V4.1-Flash with disk-backed MXFP8 Engram
/// and optional multi-node `EP=N` sharding via `Comm`.
pub struct DeepseekV41Cuda<'d, 'm> {
    dev: &'d CudaDevice,
    k: Kernels<'m>,
    cfg: DeepseekV41Config,
    max_seq: usize,
    comm: Arc<dyn Comm>,
    expert_offset: usize,
    embed_host: Vec<u8>,
    norm: Buffer,
    head: Buffer,
    freqs_base: Buffer,
    freqs_compress: Buffer,
    layers: Vec<DevLayer>,
    engram_layout: Option<EngramLayout>,
    token_map: Vec<i64>,
    pad_compressed_id: i64,
    // Mutable KV + compressor + Engram state.
    window_kv: Vec<Buffer>,
    compressors: HashMap<usize, CompressorState>,
    compress_kv: HashMap<usize, Buffer>,
    index_k: HashMap<usize, Buffer>,
    history: Vec<i64>,
    pos: usize,
    scratch: Scratch,
}

impl<'d, 'm> DeepseekV41Cuda<'d, 'm> {
    /// Opens a single-rank DeepSeek-V4.1 model on `dev`.
    pub fn load(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        dir: &Path,
        cfg: DeepseekV41Config,
        weights: &Weights,
        tokenizer: &Tokenizer,
        max_seq: usize,
    ) -> Result<Self, ModelError> {
        Self::load_with_comm(
            dev,
            module,
            dir,
            cfg,
            weights,
            tokenizer,
            max_seq,
            Arc::new(SingleRankComm),
            EngramOpts::default(),
        )
    }

    /// Opens a DeepSeek-V4.1 model on `dev` sharded across `comm.world_size()` expert-parallel
    /// ranks. Only this rank's routed experts are uploaded to GPU; Engram tables stay on disk
    /// according to `engram_opts`.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_comm(
        dev: &'d CudaDevice,
        module: &'m Module<'d>,
        dir: &Path,
        cfg: DeepseekV41Config,
        weights: &Weights,
        tokenizer: &Tokenizer,
        max_seq: usize,
        comm: Arc<dyn Comm>,
        engram_opts: EngramOpts,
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
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Format(format!(
                "max_seq {max_seq} out of range 1..={}",
                cfg.max_position_embeddings
            )));
        }
        validate_weights(weights, &cfg)?;
        let k = Kernels::load(module)?;

        let per_rank = cfg.n_routed_experts / world_size;
        let expert_offset = rank * per_rank;
        let fmt = cfg.weight_format;
        let h = cfg.hidden_size;
        let d = cfg.head_dim;
        let nh = cfg.num_attention_heads;
        let inter = cfg.moe_intermediate_size;
        let hc = cfg.hc_mult;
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
            let pad_id = map.get(cfg.engram_pad_token_id as usize).copied().unwrap_or(0);
            (Some(layout), map, pad_id)
        } else {
            (None, Vec::new(), 0)
        };

        let freqs_base_vec = deepseek_attn::yarn_inv_freqs(cfg.qk_rope_head_dim, 0, cfg.rope_theta, 1.0, 32.0, 1.0);
        let freqs_comp_vec = match cfg.rope_scaling {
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
        let freqs_base = alloc_upload_f32(dev, &freqs_base_vec)?;
        let freqs_compress = alloc_upload_f32(dev, &freqs_comp_vec)?;

        let embed_host = weights.bytes("embed.weight")?.to_vec();
        let norm = alloc_upload_f32(dev, &load_f32_vec(weights, "norm.weight")?)?;
        let head = alloc_upload(dev, weights.bytes("head.weight")?)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut window_kv = Vec::with_capacity(cfg.num_hidden_layers);
        let mut compressors = HashMap::new();
        let mut compress_kv = HashMap::new();
        let mut index_k = HashMap::new();

        for l in 0..cfg.num_hidden_layers {
            let p = format!("layers.{l}");
            let wo_a_host = match fmt {
                DeepseekV41WeightFormat::Fp8Mxfp4 => {
                    let v = weights.bytes(&format!("{p}.attn.wo_a.weight"))?;
                    let s = weights.bytes(&format!("{p}.attn.wo_a.scale"))?;
                    let mut dec = vec![0.0f32; wo_a_rows * wo_a_cols];
                    blockfloat::decode_fp8_block2d(v, s, wo_a_rows, wo_a_cols, &mut dec);
                    for x in &mut dec {
                        *x = bf16_to_f32(f32_to_bf16(*x));
                    }
                    dec
                }
                DeepseekV41WeightFormat::Bf16 => load_f32_vec(weights, &format!("{p}.attn.wo_a.weight"))?,
            };
            let wo_a_f32 = alloc_upload_f32(dev, &wo_a_host)?;

            let compressor = if cfg.kv_source_layer_ids.contains(&l) {
                let ratio = cfg.compress_ratios[l];
                let comp_slots = max_seq / ratio + 1;
                compressors.insert(l, CompressorState::new(ratio, d));
                compress_kv.insert(l, alloc_zeroed(dev, comp_slots * d * 4)?);
                index_k.insert(l, alloc_zeroed(dev, comp_slots * cfg.index_head_dim * 4)?);
                Some(DevCompressor {
                    norm: load_f32_vec(weights, &format!("{p}.attn.compressor.norm.weight"))?,
                    wkv: alloc_upload(dev, weights.bytes(&format!("{p}.attn.compressor.wkv.weight"))?)?,
                    wgate: if ratio > 1 {
                        Some(alloc_upload(dev, weights.bytes(&format!("{p}.attn.compressor.wgate.weight"))?)?)
                    } else {
                        None
                    },
                })
            } else {
                None
            };

            let indexer = if cfg.index_source_layer_ids.contains(&l) {
                let has_wk = cfg.kv_source_layer_ids.contains(&l);
                Some(DevIndexer {
                    wq_b: DevLinear::load(dev, weights, &format!("{p}.attn.indexer.wq_b"), fmt)?,
                    weights_proj: alloc_upload(dev, weights.bytes(&format!("{p}.attn.indexer.weights_proj.weight"))?)?,
                    wk: if has_wk {
                        Some(alloc_upload(dev, weights.bytes(&format!("{p}.attn.indexer.wk.weight"))?)?)
                    } else {
                        None
                    },
                    k_norm: if has_wk {
                        Some(alloc_upload_f32(
                            dev,
                            &load_f32_vec(weights, &format!("{p}.attn.indexer.k_norm.weight"))?,
                        )?)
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
                        exps.push(DevMxfp4Expert {
                            w1_codes: alloc_upload(dev, weights.bytes(&format!("{ep}.w1.weight"))?)?,
                            w1_scales: alloc_upload(dev, weights.bytes(&format!("{ep}.w1.scale"))?)?,
                            w2_codes: alloc_upload(dev, weights.bytes(&format!("{ep}.w2.weight"))?)?,
                            w2_scales: alloc_upload(dev, weights.bytes(&format!("{ep}.w2.scale"))?)?,
                            w3_codes: alloc_upload(dev, weights.bytes(&format!("{ep}.w3.weight"))?)?,
                            w3_scales: alloc_upload(dev, weights.bytes(&format!("{ep}.w3.scale"))?)?,
                        });
                    }
                    DevRoutedExperts::Mxfp4(exps)
                }
                DeepseekV41WeightFormat::Bf16 => {
                    let mut exps = Vec::with_capacity(per_rank);
                    for e in expert_offset..expert_offset + per_rank {
                        let ep = format!("{p}.ffn.experts.{e}");
                        exps.push((
                            alloc_upload(dev, weights.bytes(&format!("{ep}.w1.weight"))?)?,
                            alloc_upload(dev, weights.bytes(&format!("{ep}.w2.weight"))?)?,
                            alloc_upload(dev, weights.bytes(&format!("{ep}.w3.weight"))?)?,
                        ));
                    }
                    DevRoutedExperts::Bf16(exps)
                }
            };

            let engram = cfg
                .engram_layer_ids
                .iter()
                .position(|&id| id == l)
                .map(|layer_hash_idx| {
                    let ep = format!("{p}.engram");
                    let table = EngramTable::open(dir, l, &cfg, engram_opts)?;
                    Ok::<_, ModelError>(DevEngramLayer {
                        layer_hash_idx,
                        table,
                        wkv: DevLinear::load(dev, weights, &format!("{ep}.wkv"), fmt)?,
                        q_weight: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{ep}.q_weight"))?)?,
                        k_weight: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{ep}.k_weight"))?)?,
                    })
                })
                .transpose()?;

            let attn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_attn_scale"))?
                .try_into()
                .map_err(|_| ModelError::Format(format!("{p}.hc_attn_scale len")))?;
            let ffn_scale: [f32; 3] = load_f32_vec(weights, &format!("{p}.hc_ffn_scale"))?
                .try_into()
                .map_err(|_| ModelError::Format(format!("{p}.hc_ffn_scale len")))?;

            window_kv.push(alloc_zeroed(dev, cfg.sliding_window * d * 4)?);
            layers.push(DevLayer {
                attn_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn_norm.weight"))?)?,
                ffn_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.ffn_norm.weight"))?)?,
                attn_sink: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn.attn_sink"))?)?,
                q_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn.q_norm.weight"))?)?,
                kv_norm: alloc_upload_f32(dev, &load_f32_vec(weights, &format!("{p}.attn.kv_norm.weight"))?)?,
                wq_a: DevLinear::load(dev, weights, &format!("{p}.attn.wq_a"), fmt)?,
                wq_b: DevLinear::load(dev, weights, &format!("{p}.attn.wq_b"), fmt)?,
                wkv: DevLinear::load(dev, weights, &format!("{p}.attn.wkv"), fmt)?,
                wo_a_f32,
                wo_b: DevLinear::load(dev, weights, &format!("{p}.attn.wo_b"), fmt)?,
                compressor,
                indexer,
                gate_weight: alloc_upload(dev, weights.bytes(&format!("{p}.ffn.gate.weight"))?)?,
                gate_bias: load_f32_vec(weights, &format!("{p}.ffn.gate.bias"))?,
                shared_w1: DevLinear::load(dev, weights, &format!("{p}.ffn.shared_experts.w1"), fmt)?,
                shared_w2: DevLinear::load(dev, weights, &format!("{p}.ffn.shared_experts.w2"), fmt)?,
                shared_w3: DevLinear::load(dev, weights, &format!("{p}.ffn.shared_experts.w3"), fmt)?,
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

        let max_engram_in = engram_layout.as_ref().map_or(1, |el| el.n_hash_cols() * cfg.engram_head_dim);
        let max_quant_len = h.max(inter).max(cfg.q_lora_rank).max(nh * d).max(wo_a_rows).max(max_engram_in);
        let max_kv_slots = cfg.sliding_window + max_seq;
        let scratch = Scratch {
            streams: alloc_zeroed(dev, hc * h * 4)?,
            next_streams: alloc_zeroed(dev, hc * h * 4)?,
            collapsed: alloc_zeroed(dev, h * 4)?,
            normed: alloc_zeroed(dev, h * 4)?,
            quant_tmp: alloc_zeroed(dev, max_quant_len * 4)?,
            qr_raw: alloc_zeroed(dev, cfg.q_lora_rank * 4)?,
            qr: alloc_zeroed(dev, cfg.q_lora_rank * 4)?,
            q: alloc_zeroed(dev, nh * d * 4)?,
            wkv_raw: alloc_zeroed(dev, d * 4)?,
            wkv: alloc_zeroed(dev, d * 4)?,
            attn_o: alloc_zeroed(dev, nh * d * 4)?,
            wo_mid: alloc_zeroed(dev, wo_a_rows * 4)?,
            attn_out: alloc_zeroed(dev, h * 4)?,
            gate_logits: alloc_zeroed(dev, cfg.n_routed_experts * 4)?,
            moe_g: alloc_zeroed(dev, inter * 4)?,
            moe_u: alloc_zeroed(dev, inter * 4)?,
            moe_act: alloc_zeroed(dev, inter * 4)?,
            moe_out: alloc_zeroed(dev, h * 4)?,
            hc_pre_w: alloc_zeroed(dev, hc * 4)?,
            hc_post_w: alloc_zeroed(dev, hc * 4)?,
            hc_comb_w: alloc_zeroed(dev, hc * hc * 4)?,
            iq: alloc_zeroed(dev, cfg.index_n_heads * cfg.index_head_dim * 4)?,
            iw: alloc_zeroed(dev, cfg.index_n_heads * 4)?,
            ik_tmp: alloc_zeroed(dev, cfg.index_head_dim * 4)?,
            comp_kv_tmp: alloc_zeroed(dev, d * 4)?,
            comp_score_tmp: alloc_zeroed(dev, d * 4)?,
            comp_lat_tmp: alloc_zeroed(dev, d * 4)?,
            scores: alloc_zeroed(dev, (max_seq + 1) * 4)?,
            all_idxs: alloc_zeroed(dev, (cfg.sliding_window + cfg.index_topk + 1) * 4)?,
            kv_gather: alloc_zeroed(dev, max_kv_slots * d * 4)?,
            engram_in: alloc_zeroed(dev, max_engram_in * 4)?,
            engram_kv: alloc_zeroed(dev, (hc + 1) * h * 4)?,
            logits: alloc_zeroed(dev, cfg.vocab_size * 4)?,
        };

        Ok(Self {
            dev,
            k,
            cfg,
            max_seq,
            comm,
            expert_offset,
            embed_host,
            norm,
            head,
            freqs_base,
            freqs_compress,
            layers,
            engram_layout,
            token_map,
            pad_compressed_id,
            window_kv,
            compressors,
            compress_kv,
            index_k,
            history: Vec::with_capacity(max_seq),
            pos: 0,
            scratch,
        })
    }

    fn launch_linear(
        &self,
        lin: &DevLinear,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        accumulate: bool,
    ) -> Result<(), ModelError> {
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut acc = u32::from(accumulate);
        match lin {
            DevLinear::Fp8 { values, scales } => {
                self.dev.copy_dto_d(&self.scratch.quant_tmp, 0, x, 0, cols * 4).map_err(cuda_err)?;
                let mut qptr = self.scratch.quant_tmp.handle;
                let mut qargs: [*mut c_void; 2] = [&mut qptr as *mut _ as *mut c_void, &mut c as *mut _ as *mut c_void];
                // SAFETY: `quant_tmp` holds at least `cols` f32s and `cols` is a multiple of 32.
                unsafe { self.k.act_quant_fp8_ue8m0.launch((c / 32, 1, 1), (32, 1, 1), &mut qargs) }
                    .map_err(cuda_err)?;
                let mut vptr = values.handle;
                let mut sptr = scales.handle;
                let mut optr = out.handle;
                let mut args: [*mut c_void; 7] = [
                    &mut vptr as *mut _ as *mut c_void,
                    &mut sptr as *mut _ as *mut c_void,
                    &mut qptr as *mut _ as *mut c_void,
                    &mut optr as *mut _ as *mut c_void,
                    &mut r as *mut _ as *mut c_void,
                    &mut c as *mut _ as *mut c_void,
                    &mut acc as *mut _ as *mut c_void,
                ];
                // SAFETY: `values` is `[rows, cols]`, `scales` is `[rows/32, cols/32]`, `quant_tmp` is `[cols]`, `out` is `[rows]`.
                unsafe { self.k.fp8_block2d_matvec.launch((r, 1, 1), (32, 1, 1), &mut args) }.map_err(cuda_err)
            }
            DevLinear::Bf16(w) => self.launch_bf16_matvec(w, x, out, rows, cols, accumulate),
        }
    }

    fn launch_bf16_matvec(
        &self,
        w: &Buffer,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        accumulate: bool,
    ) -> Result<(), ModelError> {
        let mut wptr = w.handle;
        let mut xptr = x.handle;
        let mut optr = out.handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut acc = u32::from(accumulate);
        let mut args: [*mut c_void; 6] = [
            &mut wptr as *mut _ as *mut c_void,
            &mut xptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: `w` holds `[rows, cols]` BF16 elements, `x` holds `[cols]` f32, `out` holds `[rows]` f32.
        unsafe { self.k.bf16_matvec.launch((r, 1, 1), (32, 1, 1), &mut args) }.map_err(cuda_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_mxfp4_matvec(
        &self,
        codes: &Buffer,
        scales: &Buffer,
        x_q: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        accumulate: bool,
    ) -> Result<(), ModelError> {
        let mut cptr = codes.handle;
        let mut sptr = scales.handle;
        let mut xptr = x_q.handle;
        let mut optr = out.handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut acc = u32::from(accumulate);
        let mut args: [*mut c_void; 7] = [
            &mut cptr as *mut _ as *mut c_void,
            &mut sptr as *mut _ as *mut c_void,
            &mut xptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut r as *mut _ as *mut c_void,
            &mut c as *mut _ as *mut c_void,
            &mut acc as *mut _ as *mut c_void,
        ];
        // SAFETY: `codes` is `[rows, cols/2]`, `scales` is `[rows, cols/32]`, `x_q` is `[cols]`, `out` is `[rows]`.
        unsafe { self.k.mxfp4_matvec.launch((r, 1, 1), (32, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_rmsnorm(&self, x: &Buffer, w: &Buffer, out: &Buffer, n: usize, eps: f32) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut wptr = w.handle;
        let mut optr = out.handle;
        let mut nu = n as u32;
        let mut e = eps;
        let mut args: [*mut c_void; 5] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut wptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut nu as *mut _ as *mut c_void,
            &mut e as *mut _ as *mut c_void,
        ];
        // SAFETY: `x`, `w`, and `out` all hold `n` f32 elements.
        unsafe { self.k.rmsnorm.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_rope(
        &self,
        x: &Buffer,
        freqs: &Buffer,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        pos: usize,
        inverse: bool,
    ) -> Result<(), ModelError> {
        let mut xptr = x.handle;
        let mut fptr = freqs.handle;
        let mut nh = n_heads as u32;
        let mut hd = head_dim as u32;
        let mut rd = rope_dim as u32;
        let mut p = pos as u32;
        let mut inv = u32::from(inverse);
        let mut args: [*mut c_void; 7] = [
            &mut xptr as *mut _ as *mut c_void,
            &mut fptr as *mut _ as *mut c_void,
            &mut nh as *mut _ as *mut c_void,
            &mut hd as *mut _ as *mut c_void,
            &mut rd as *mut _ as *mut c_void,
            &mut p as *mut _ as *mut c_void,
            &mut inv as *mut _ as *mut c_void,
        ];
        // SAFETY: `x` holds `[n_heads, head_dim]` f32 and `freqs` holds `rope_dim / 2` f32.
        unsafe { self.k.rope_interleaved.launch((nh, 1, 1), (rd / 2, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_hc_pre(&self, pre: &[f32]) -> Result<(), ModelError> {
        self.dev.upload(&self.scratch.hc_pre_w, f32_as_bytes(pre)).map_err(cuda_err)?;
        let mut sptr = self.scratch.streams.handle;
        let mut pptr = self.scratch.hc_pre_w.handle;
        let mut optr = self.scratch.collapsed.handle;
        let mut hc = self.cfg.hc_mult as u32;
        let mut h = self.cfg.hidden_size as u32;
        let mut args: [*mut c_void; 5] = [
            &mut sptr as *mut _ as *mut c_void,
            &mut pptr as *mut _ as *mut c_void,
            &mut optr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        // SAFETY: `streams` holds `[hc, h]`, `hc_pre_w` holds `[hc]`, `collapsed` holds `[h]`.
        unsafe { self.k.hc_pre.launch((h.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)
    }

    fn launch_hc_post(&mut self, sub_out: &Buffer, post: &[f32], comb: &[f32]) -> Result<(), ModelError> {
        self.dev.upload(&self.scratch.hc_post_w, f32_as_bytes(post)).map_err(cuda_err)?;
        self.dev.upload(&self.scratch.hc_comb_w, f32_as_bytes(comb)).map_err(cuda_err)?;
        let mut sub_ptr = sub_out.handle;
        let mut sptr = self.scratch.streams.handle;
        let mut post_ptr = self.scratch.hc_post_w.handle;
        let mut comb_ptr = self.scratch.hc_comb_w.handle;
        let mut nptr = self.scratch.next_streams.handle;
        let mut hc = self.cfg.hc_mult as u32;
        let mut h = self.cfg.hidden_size as u32;
        let mut args: [*mut c_void; 7] = [
            &mut sub_ptr as *mut _ as *mut c_void,
            &mut sptr as *mut _ as *mut c_void,
            &mut post_ptr as *mut _ as *mut c_void,
            &mut comb_ptr as *mut _ as *mut c_void,
            &mut nptr as *mut _ as *mut c_void,
            &mut hc as *mut _ as *mut c_void,
            &mut h as *mut _ as *mut c_void,
        ];
        // SAFETY: `sub_out` holds `[h]`, `streams` and `next_streams` hold `[hc, h]`, `post` holds `[hc]`, `comb` holds `[hc, hc]`.
        unsafe { self.k.hc_post.launch((h.div_ceil(256), hc, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
        std::mem::swap(&mut self.scratch.streams, &mut self.scratch.next_streams);
        Ok(())
    }

    fn download_f32(&self, buf: &Buffer, dst: &mut [f32]) -> Result<(), ModelError> {
        self.dev.download(buf, f32_as_bytes_mut(dst)).map_err(cuda_err)
    }

    /// Runs one token on GPU (and synchronizes MoE partials over `self.comm`), returning `[vocab_size]` logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        if (token as usize) >= self.cfg.vocab_size {
            return Err(ModelError::Format(format!("token id {token} >= vocab_size {}", self.cfg.vocab_size)));
        }
        if self.pos >= self.max_seq {
            return Err(ModelError::Capacity(format!("sequence length {} reached max_seq {}", self.pos, self.max_seq)));
        }
        let pos = self.pos;
        let h = self.cfg.hidden_size;
        let d = self.cfg.head_dim;
        let rd = self.cfg.qk_rope_head_dim;
        let nh = self.cfg.num_attention_heads;
        let hc = self.cfg.hc_mult;
        let inter = self.cfg.moe_intermediate_size;
        let eps = self.cfg.rms_norm_eps;
        let win = self.cfg.sliding_window;
        let rank = self.comm.rank();
        let world_size = self.comm.world_size();

        let engram_hashes = if let Some(layout) = &self.engram_layout {
            self.history.push(self.token_map[token as usize]);
            Some(layout.hash_at(&self.history, pos, self.pad_compressed_id))
        } else {
            None
        };

        // Upload token embedding replicated across `hc_mult` streams.
        let emb_bytes = &self.embed_host[token as usize * h * 2..(token as usize + 1) * h * 2];
        let emb: Vec<f32> = emb_bytes.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect();
        let mut streams_host = vec![0.0f32; hc * h];
        for s in 0..hc {
            streams_host[s * h..(s + 1) * h].copy_from_slice(&emb);
        }
        self.dev.upload(&self.scratch.streams, f32_as_bytes(&streams_host)).map_err(cuda_err)?;
        let mut pre_mix = deepseek_hc::identity_pre_mix(hc);

        let mut shared_kv_owner: Option<usize> = None;
        let mut shared_topk: Vec<i32> = Vec::new();
        let mut shared_candidates: Option<Vec<bool>> = None;
        let mut gate_logits_host = vec![0.0f32; self.cfg.n_routed_experts];
        let mut moe_out_host = vec![0.0f32; h];

        for l in 0..self.cfg.num_hidden_layers {
            // 1. Optional disk-backed Engram injection.
            if self.layers[l].engram.is_some() {
                if let Some(hashes) = &engram_hashes {
                    let (ids_len, e_dim, gathered) = {
                        let eg = self.layers[l].engram.as_mut().expect("checked");
                        let ids = &hashes[eg.layer_hash_idx];
                        let e_dim = self.cfg.engram_head_dim;
                        let mut g = vec![0.0f32; ids.len() * e_dim];
                        eg.table.gather_rows(ids, &mut g)?;
                        (ids.len(), e_dim, g)
                    };
                    self.dev.upload(&self.scratch.engram_in, f32_as_bytes(&gathered)).map_err(cuda_err)?;
                    let eg = self.layers[l].engram.as_ref().expect("checked");
                    self.launch_linear(
                        &eg.wkv,
                        &self.scratch.engram_in,
                        &self.scratch.engram_kv,
                        (hc + 1) * h,
                        ids_len * e_dim,
                        false,
                    )?;
                    let mut sptr = self.scratch.streams.handle;
                    let mut kvptr = self.scratch.engram_kv.handle;
                    let mut qwptr = eg.q_weight.handle;
                    let mut kwptr = eg.k_weight.handle;
                    let mut hcu = hc as u32;
                    let mut hu = h as u32;
                    let mut e = eps;
                    let mut args: [*mut c_void; 7] = [
                        &mut sptr as *mut _ as *mut c_void,
                        &mut kvptr as *mut _ as *mut c_void,
                        &mut qwptr as *mut _ as *mut c_void,
                        &mut kwptr as *mut _ as *mut c_void,
                        &mut hcu as *mut _ as *mut c_void,
                        &mut hu as *mut _ as *mut c_void,
                        &mut e as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `streams` holds `[hc, h]`, `engram_kv` holds `[hc + 1, h]`, `q_weight` and `k_weight` hold `[hc, h]`.
                    unsafe { self.k.engram_inject.launch((hcu, 1, 1), (256, 1, 1), &mut args) }.map_err(cuda_err)?;
                }
            }

            // 2. Attention sub-block with lagged mHC.
            self.download_f32(&self.scratch.streams, &mut streams_host)?;
            let attn_mix = deepseek_hc::hc_mixes(
                &streams_host,
                &self.layers[l].hc_attn_fn,
                &self.layers[l].hc_attn_scale,
                &self.layers[l].hc_attn_base,
                hc,
                h,
                eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
            );
            self.launch_hc_pre(&pre_mix)?;
            self.launch_rmsnorm(&self.scratch.collapsed, &self.layers[l].attn_norm, &self.scratch.normed, h, eps)?;

            let ratio = self.cfg.compress_ratios[l];
            let freqs = if ratio > 0 { &self.freqs_compress } else { &self.freqs_base };

            self.launch_linear(
                &self.layers[l].wq_a,
                &self.scratch.normed,
                &self.scratch.qr_raw,
                self.cfg.q_lora_rank,
                h,
                false,
            )?;
            self.launch_rmsnorm(
                &self.scratch.qr_raw,
                &self.layers[l].q_norm,
                &self.scratch.qr,
                self.cfg.q_lora_rank,
                eps,
            )?;
            self.launch_linear(
                &self.layers[l].wq_b,
                &self.scratch.qr,
                &self.scratch.q,
                nh * d,
                self.cfg.q_lora_rank,
                false,
            )?;
            self.launch_rope(&self.scratch.q, freqs, nh, d, rd, pos, false)?;

            self.launch_linear(&self.layers[l].wkv, &self.scratch.normed, &self.scratch.wkv_raw, d, h, false)?;
            self.launch_rmsnorm(&self.scratch.wkv_raw, &self.layers[l].kv_norm, &self.scratch.wkv, d, eps)?;
            self.launch_rope(&self.scratch.wkv, freqs, 1, d, rd, pos, false)?;
            {
                let mut ptr = self.scratch.wkv.handle;
                let mut du = d as u32;
                let mut args: [*mut c_void; 2] = [&mut ptr as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void];
                // SAFETY: `wkv` holds `d` f32s and `d` is divisible by 32.
                unsafe { self.k.act_quant_fp8_ue8m0.launch((du / 32, 1, 1), (32, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            let win_slot = pos % win;
            self.dev.copy_dto_d(&self.window_kv[l], win_slot * d * 4, &self.scratch.wkv, 0, d * 4).map_err(cuda_err)?;
            let mut all_idxs = deepseek_attn::window_slot_indices(win, pos);

            let kv_buf_for_attn: &Buffer = if let Some(nz_ratio) = std::num::NonZeroUsize::new(ratio) {
                let comp_len = (pos + 1) / nz_ratio;
                let mut latent_host: Option<Vec<f32>> = None;
                if let Some(comp_w) = &self.layers[l].compressor {
                    self.launch_bf16_matvec(&comp_w.wkv, &self.scratch.normed, &self.scratch.comp_kv_tmp, d, h, false)?;
                    let mut ckv = vec![0.0f32; d];
                    self.download_f32(&self.scratch.comp_kv_tmp, &mut ckv)?;
                    let cscore = if let Some(wg) = &comp_w.wgate {
                        self.launch_bf16_matvec(wg, &self.scratch.normed, &self.scratch.comp_score_tmp, d, h, false)?;
                        let mut s = vec![0.0f32; d];
                        self.download_f32(&self.scratch.comp_score_tmp, &mut s)?;
                        Some(s)
                    } else {
                        None
                    };
                    latent_host = self.compressors.get_mut(&l).expect("compressor state").push_token(
                        pos,
                        &ckv,
                        cscore.as_deref(),
                        &comp_w.norm,
                        eps,
                    );
                    shared_kv_owner = Some(l);
                }

                let owner = shared_kv_owner.expect("kv_source precedes compressed layer");
                if let Some(idx_w) = &self.layers[l].indexer {
                    let idim = self.cfg.index_head_dim;
                    let ih = self.cfg.index_n_heads;
                    if let (Some(wk), Some(kn), Some(lat)) = (&idx_w.wk, &idx_w.k_norm, &latent_host) {
                        self.dev.upload(&self.scratch.comp_lat_tmp, f32_as_bytes(lat)).map_err(cuda_err)?;
                        self.launch_bf16_matvec(
                            wk,
                            &self.scratch.comp_lat_tmp,
                            &self.scratch.comp_kv_tmp,
                            idim,
                            d,
                            false,
                        )?;
                        self.launch_rmsnorm(&self.scratch.comp_kv_tmp, kn, &self.scratch.ik_tmp, idim, eps)?;
                        let fpos = pos + 1 - ratio;
                        self.launch_rope(&self.scratch.ik_tmp, freqs, 1, idim, rd, fpos, false)?;
                        let mut ptr = self.scratch.ik_tmp.handle;
                        let mut nu = idim as u32;
                        let mut args: [*mut c_void; 2] =
                            [&mut ptr as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
                        // SAFETY: `ik_tmp` holds `idim` f32s (divisible by 32).
                        unsafe { self.k.act_quant_fp4_ue8m0.launch((nu / 32, 1, 1), (32, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                        let slot = pos / nz_ratio;
                        self.dev
                            .copy_dto_d(&self.index_k[&owner], slot * idim * 4, &self.scratch.ik_tmp, 0, idim * 4)
                            .map_err(cuda_err)?;
                    }
                    if comp_len == 0 {
                        shared_topk.clear();
                    } else {
                        self.launch_linear(
                            &idx_w.wq_b,
                            &self.scratch.qr,
                            &self.scratch.iq,
                            ih * idim,
                            self.cfg.q_lora_rank,
                            false,
                        )?;
                        self.launch_rope(&self.scratch.iq, freqs, ih, idim, rd, pos, false)?;
                        {
                            let mut ptr = self.scratch.iq.handle;
                            let mut nu = (ih * idim) as u32;
                            let mut args: [*mut c_void; 2] =
                                [&mut ptr as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
                            // SAFETY: `iq` holds `ih * idim` f32s (divisible by 32).
                            unsafe { self.k.act_quant_fp4_ue8m0.launch((nu / 32, 1, 1), (32, 1, 1), &mut args) }
                                .map_err(cuda_err)?;
                        }
                        self.launch_bf16_matvec(
                            &idx_w.weights_proj,
                            &self.scratch.normed,
                            &self.scratch.iw,
                            ih,
                            h,
                            false,
                        )?;
                        let mut iw_host = vec![0.0f32; ih];
                        self.download_f32(&self.scratch.iw, &mut iw_host)?;
                        let wscale = (idim as f32).powf(-0.5) * (ih as f32).powf(-0.5);
                        for v in &mut iw_host {
                            *v *= wscale;
                        }
                        self.dev.upload(&self.scratch.iw, f32_as_bytes(&iw_host)).map_err(cuda_err)?;
                        {
                            let mut iq_ptr = self.scratch.iq.handle;
                            let mut ik_ptr = self.index_k[&owner].handle;
                            let mut iw_ptr = self.scratch.iw.handle;
                            let mut sc_ptr = self.scratch.scores.handle;
                            let mut ihu = ih as u32;
                            let mut idu = idim as u32;
                            let mut clu = comp_len as u32;
                            let mut args: [*mut c_void; 7] = [
                                &mut iq_ptr as *mut _ as *mut c_void,
                                &mut ik_ptr as *mut _ as *mut c_void,
                                &mut iw_ptr as *mut _ as *mut c_void,
                                &mut sc_ptr as *mut _ as *mut c_void,
                                &mut ihu as *mut _ as *mut c_void,
                                &mut idu as *mut _ as *mut c_void,
                                &mut clu as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `iq` is `[ih, idim]`, `index_k` is `[>=comp_len, idim]`, `iw` is `[ih]`, `scores` is `[>=comp_len]`.
                            unsafe { self.k.indexer_scores.launch((clu, 1, 1), (32, 1, 1), &mut args) }
                                .map_err(cuda_err)?;
                        }
                        let mut scores = vec![0.0f32; comp_len];
                        self.download_f32(&self.scratch.scores, &mut scores)?;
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

                if let Some(lat) = latent_host {
                    self.dev.upload(&self.scratch.comp_lat_tmp, f32_as_bytes(&lat)).map_err(cuda_err)?;
                    let fpos = pos + 1 - ratio;
                    self.launch_rope(&self.scratch.comp_lat_tmp, freqs, 1, d, rd, fpos, false)?;
                    let mut ptr = self.scratch.comp_lat_tmp.handle;
                    let mut du = d as u32;
                    let mut args: [*mut c_void; 2] =
                        [&mut ptr as *mut _ as *mut c_void, &mut du as *mut _ as *mut c_void];
                    // SAFETY: `comp_lat_tmp` holds `d` f32s (divisible by 16).
                    unsafe { self.k.act_quant_fp4_e4m3.launch((du / 16, 1, 1), (16, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                    let slot = pos / nz_ratio;
                    self.dev
                        .copy_dto_d(&self.compress_kv[&owner], slot * d * 4, &self.scratch.comp_lat_tmp, 0, d * 4)
                        .map_err(cuda_err)?;
                }

                self.dev
                    .copy_dto_d(&self.scratch.kv_gather, 0, &self.window_kv[l], 0, win * d * 4)
                    .map_err(cuda_err)?;
                if comp_len > 0 {
                    self.dev
                        .copy_dto_d(
                            &self.scratch.kv_gather,
                            win * d * 4,
                            &self.compress_kv[&owner],
                            0,
                            comp_len * d * 4,
                        )
                        .map_err(cuda_err)?;
                }
                all_idxs.extend_from_slice(&shared_topk);
                &self.scratch.kv_gather
            } else {
                &self.window_kv[l]
            };

            self.dev.upload(&self.scratch.all_idxs, i32_as_bytes(&all_idxs)).map_err(cuda_err)?;
            {
                let mut qptr = self.scratch.q.handle;
                let mut kvptr = kv_buf_for_attn.handle;
                let mut sink_ptr = self.layers[l].attn_sink.handle;
                let mut idx_ptr = self.scratch.all_idxs.handle;
                let mut optr = self.scratch.attn_o.handle;
                let mut nhu = nh as u32;
                let mut du = d as u32;
                let mut nsu = all_idxs.len() as u32;
                let mut inv_sd = (d as f32).powf(-0.5);
                let mut args: [*mut c_void; 9] = [
                    &mut qptr as *mut _ as *mut c_void,
                    &mut kvptr as *mut _ as *mut c_void,
                    &mut sink_ptr as *mut _ as *mut c_void,
                    &mut idx_ptr as *mut _ as *mut c_void,
                    &mut optr as *mut _ as *mut c_void,
                    &mut nhu as *mut _ as *mut c_void,
                    &mut du as *mut _ as *mut c_void,
                    &mut nsu as *mut _ as *mut c_void,
                    &mut inv_sd as *mut _ as *mut c_void,
                ];
                // SAFETY: `q` and `attn_o` hold `[nh, d]`, `attn_sink` holds `[nh]`, `all_idxs` holds `n_slots` indices within `kv_buf_for_attn`.
                unsafe { self.k.sparse_attn_token.launch((nhu, 1, 1), (32, 1, 1), &mut args) }.map_err(cuda_err)?;
            }

            self.launch_rope(&self.scratch.attn_o, freqs, nh, d, rd, pos, true)?;
            {
                let mut ptr = self.scratch.attn_o.handle;
                let mut nu = (nh * d) as u32;
                let mut args: [*mut c_void; 2] = [&mut ptr as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
                // SAFETY: `attn_o` holds `nh * d` f32s (divisible by 32).
                unsafe { self.k.act_quant_fp8_ue8m0.launch((nu / 32, 1, 1), (32, 1, 1), &mut args) }
                    .map_err(cuda_err)?;
            }
            {
                let mut optr = self.scratch.attn_o.handle;
                let mut wptr = self.layers[l].wo_a_f32.handle;
                let mut mptr = self.scratch.wo_mid.handle;
                let mut og = self.cfg.o_groups as u32;
                let mut gin = (self.cfg.heads_per_o_group() * d) as u32;
                let mut olr = self.cfg.o_lora_rank as u32;
                let mut args: [*mut c_void; 6] = [
                    &mut optr as *mut _ as *mut c_void,
                    &mut wptr as *mut _ as *mut c_void,
                    &mut mptr as *mut _ as *mut c_void,
                    &mut og as *mut _ as *mut c_void,
                    &mut gin as *mut _ as *mut c_void,
                    &mut olr as *mut _ as *mut c_void,
                ];
                // SAFETY: `attn_o` is `[og * gin]`, `wo_a_f32` is `[og * olr, gin]`, `wo_mid` is `[og * olr]`.
                unsafe { self.k.grouped_wo_a.launch((og * olr, 1, 1), (32, 1, 1), &mut args) }.map_err(cuda_err)?;
            }
            self.launch_linear(
                &self.layers[l].wo_b,
                &self.scratch.wo_mid,
                &self.scratch.attn_out,
                h,
                self.cfg.o_groups * self.cfg.o_lora_rank,
                false,
            )?;
            let attn_out_ptr = self.scratch.attn_out;
            self.launch_hc_post(&attn_out_ptr, &attn_mix.post, &attn_mix.comb)?;

            // 3. FFN / MoE sub-block with lagged mHC + EP=N AllReduce.
            self.download_f32(&self.scratch.streams, &mut streams_host)?;
            let ffn_mix = deepseek_hc::hc_mixes(
                &streams_host,
                &self.layers[l].hc_ffn_fn,
                &self.layers[l].hc_ffn_scale,
                &self.layers[l].hc_ffn_base,
                hc,
                h,
                eps,
                self.cfg.hc_sinkhorn_iters,
                self.cfg.hc_eps,
            );
            self.launch_hc_pre(&attn_mix.pre)?;
            self.launch_rmsnorm(&self.scratch.collapsed, &self.layers[l].ffn_norm, &self.scratch.normed, h, eps)?;

            self.launch_bf16_matvec(
                &self.layers[l].gate_weight,
                &self.scratch.normed,
                &self.scratch.gate_logits,
                self.cfg.n_routed_experts,
                h,
                false,
            )?;
            self.download_f32(&self.scratch.gate_logits, &mut gate_logits_host)?;
            let chosen = match self.cfg.scoring_func {
                ScoringFunc::SqrtSoftplus => router::choose_sqrtsoftplus(
                    &gate_logits_host,
                    &self.layers[l].gate_bias,
                    self.cfg.num_experts_per_tok,
                    self.cfg.norm_topk_prob,
                    self.cfg.routed_scaling_factor,
                ),
                ScoringFunc::Sigmoid => router::choose(
                    &gate_logits_host,
                    &self.layers[l].gate_bias,
                    self.cfg.num_experts_per_tok,
                    self.cfg.routed_scaling_factor,
                ),
                ScoringFunc::Softmax => router::softmax_topk(&gate_logits_host, self.cfg.num_experts_per_tok),
            };

            moe_out_host.fill(0.0);
            self.dev.upload(&self.scratch.moe_out, f32_as_bytes(&moe_out_host)).map_err(cuda_err)?;
            let limit = self.cfg.swiglu_limit;
            match &self.layers[l].routed {
                DevRoutedExperts::Mxfp4(exps) => {
                    // Quantize `normed` once (block-32 FP8 UE8M0, W4A8) for all active routed experts on this rank.
                    self.dev
                        .copy_dto_d(&self.scratch.quant_tmp, 0, &self.scratch.normed, 0, h * 4)
                        .map_err(cuda_err)?;
                    {
                        let mut ptr = self.scratch.quant_tmp.handle;
                        let mut hu = h as u32;
                        let mut args: [*mut c_void; 2] =
                            [&mut ptr as *mut _ as *mut c_void, &mut hu as *mut _ as *mut c_void];
                        // SAFETY: `quant_tmp` holds `h` f32s (divisible by 32).
                        unsafe { self.k.act_quant_fp8_ue8m0.launch((hu / 32, 1, 1), (32, 1, 1), &mut args) }
                            .map_err(cuda_err)?;
                    }
                    for &(ei, weight) in &chosen {
                        if ei < self.expert_offset || ei >= self.expert_offset + exps.len() {
                            continue;
                        }
                        let exp = &exps[ei - self.expert_offset];
                        self.launch_mxfp4_matvec(
                            &exp.w1_codes,
                            &exp.w1_scales,
                            &self.scratch.quant_tmp,
                            &self.scratch.moe_g,
                            inter,
                            h,
                            false,
                        )?;
                        self.launch_mxfp4_matvec(
                            &exp.w3_codes,
                            &exp.w3_scales,
                            &self.scratch.quant_tmp,
                            &self.scratch.moe_u,
                            inter,
                            h,
                            false,
                        )?;
                        {
                            let mut gptr = self.scratch.moe_g.handle;
                            let mut uptr = self.scratch.moe_u.handle;
                            let mut aptr = self.scratch.moe_act.handle;
                            let mut nu = inter as u32;
                            let mut lim = limit;
                            let mut sc = weight;
                            let mut args: [*mut c_void; 6] = [
                                &mut gptr as *mut _ as *mut c_void,
                                &mut uptr as *mut _ as *mut c_void,
                                &mut aptr as *mut _ as *mut c_void,
                                &mut nu as *mut _ as *mut c_void,
                                &mut lim as *mut _ as *mut c_void,
                                &mut sc as *mut _ as *mut c_void,
                            ];
                            // SAFETY: `moe_g`, `moe_u`, and `moe_act` hold `inter` f32s.
                            unsafe {
                                self.k.silu_mul_clamped_scale.launch((nu.div_ceil(256), 1, 1), (256, 1, 1), &mut args)
                            }
                            .map_err(cuda_err)?;
                            let mut qargs: [*mut c_void; 2] =
                                [&mut aptr as *mut _ as *mut c_void, &mut nu as *mut _ as *mut c_void];
                            // SAFETY: `moe_act` holds `inter` f32s (divisible by 32).
                            unsafe { self.k.act_quant_fp8_ue8m0.launch((nu / 32, 1, 1), (32, 1, 1), &mut qargs) }
                                .map_err(cuda_err)?;
                        }
                        self.launch_mxfp4_matvec(
                            &exp.w2_codes,
                            &exp.w2_scales,
                            &self.scratch.moe_act,
                            &self.scratch.moe_out,
                            h,
                            inter,
                            true,
                        )?;
                    }
                }
                DevRoutedExperts::Bf16(exps) => {
                    for &(ei, weight) in &chosen {
                        if ei < self.expert_offset || ei >= self.expert_offset + exps.len() {
                            continue;
                        }
                        let (w1, w2, w3) = &exps[ei - self.expert_offset];
                        self.launch_bf16_matvec(w1, &self.scratch.normed, &self.scratch.moe_g, inter, h, false)?;
                        self.launch_bf16_matvec(w3, &self.scratch.normed, &self.scratch.moe_u, inter, h, false)?;
                        let mut gptr = self.scratch.moe_g.handle;
                        let mut uptr = self.scratch.moe_u.handle;
                        let mut aptr = self.scratch.moe_act.handle;
                        let mut nu = inter as u32;
                        let mut lim = limit;
                        let mut sc = weight;
                        let mut args: [*mut c_void; 6] = [
                            &mut gptr as *mut _ as *mut c_void,
                            &mut uptr as *mut _ as *mut c_void,
                            &mut aptr as *mut _ as *mut c_void,
                            &mut nu as *mut _ as *mut c_void,
                            &mut lim as *mut _ as *mut c_void,
                            &mut sc as *mut _ as *mut c_void,
                        ];
                        // SAFETY: `moe_g`, `moe_u`, and `moe_act` hold `inter` f32s.
                        unsafe {
                            self.k.silu_mul_clamped_scale.launch((nu.div_ceil(256), 1, 1), (256, 1, 1), &mut args)
                        }
                        .map_err(cuda_err)?;
                        self.launch_bf16_matvec(w2, &self.scratch.moe_act, &self.scratch.moe_out, h, inter, true)?;
                    }
                }
            }

            if rank == 0 {
                self.launch_linear(
                    &self.layers[l].shared_w1,
                    &self.scratch.normed,
                    &self.scratch.moe_g,
                    inter,
                    h,
                    false,
                )?;
                self.launch_linear(
                    &self.layers[l].shared_w3,
                    &self.scratch.normed,
                    &self.scratch.moe_u,
                    inter,
                    h,
                    false,
                )?;
                {
                    let mut gptr = self.scratch.moe_g.handle;
                    let mut uptr = self.scratch.moe_u.handle;
                    let mut aptr = self.scratch.moe_act.handle;
                    let mut nu = inter as u32;
                    let mut lim = limit;
                    let mut sc = 1.0f32;
                    let mut args: [*mut c_void; 6] = [
                        &mut gptr as *mut _ as *mut c_void,
                        &mut uptr as *mut _ as *mut c_void,
                        &mut aptr as *mut _ as *mut c_void,
                        &mut nu as *mut _ as *mut c_void,
                        &mut lim as *mut _ as *mut c_void,
                        &mut sc as *mut _ as *mut c_void,
                    ];
                    // SAFETY: `moe_g`, `moe_u`, and `moe_act` hold `inter` f32s.
                    unsafe { self.k.silu_mul_clamped_scale.launch((nu.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                        .map_err(cuda_err)?;
                }
                self.launch_linear(
                    &self.layers[l].shared_w2,
                    &self.scratch.moe_act,
                    &self.scratch.moe_out,
                    h,
                    inter,
                    true,
                )?;
            }

            if world_size > 1 {
                self.download_f32(&self.scratch.moe_out, &mut moe_out_host)?;
                self.comm.allreduce_sum_f32(&mut moe_out_host)?;
                self.dev.upload(&self.scratch.moe_out, f32_as_bytes(&moe_out_host)).map_err(cuda_err)?;
            }

            let moe_out_ptr = self.scratch.moe_out;
            self.launch_hc_post(&moe_out_ptr, &ffn_mix.post, &ffn_mix.comb)?;
            pre_mix = ffn_mix.pre;
        }

        self.pos += 1;

        self.launch_hc_pre(&pre_mix)?;
        self.launch_rmsnorm(&self.scratch.collapsed, &self.norm, &self.scratch.normed, h, eps)?;
        self.launch_bf16_matvec(&self.head, &self.scratch.normed, &self.scratch.logits, self.cfg.vocab_size, h, false)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.download_f32(&self.scratch.logits, &mut logits)?;
        Ok(logits)
    }
}

impl DeepseekV41Model for DeepseekV41Cuda<'_, '_> {
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    fn capacity(&self) -> usize {
        self.max_seq
    }

    fn next_position(&self) -> usize {
        self.pos
    }

    fn reset(&mut self) {
        self.pos = 0;
        self.history.clear();
        for c in self.compressors.values_mut() {
            c.reset();
        }
        let win_zeros = vec![0u8; self.cfg.sliding_window * self.cfg.head_dim * 4];
        for w in &self.window_kv {
            let _ = self.dev.upload(w, &win_zeros);
        }
    }

    fn step_token(&mut self, token: u32) -> Result<Vec<f32>, ModelError> {
        self.step(token)
    }

    fn snapshot(&self) -> Result<DeepseekV41Snapshot, ModelError> {
        let d = self.cfg.head_dim;
        let idim = self.cfg.index_head_dim;
        let win = self.cfg.sliding_window;
        let mut window_kv = Vec::with_capacity(self.window_kv.len());
        for w in &self.window_kv {
            let mut buf = vec![0.0f32; win * d];
            self.download_f32(w, &mut buf)?;
            window_kv.push(buf);
        }
        let mut compress_kv = HashMap::with_capacity(self.compress_kv.len());
        for (&owner, b) in &self.compress_kv {
            let used = self.pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0);
            let mut host = vec![0.0f32; used * d];
            if !host.is_empty() {
                self.dev.download(b, f32_as_bytes_mut(&mut host)).map_err(cuda_err)?;
            }
            compress_kv.insert(owner, host);
        }
        let mut index_k = HashMap::with_capacity(self.index_k.len());
        for (&owner, b) in &self.index_k {
            let used = self.pos.checked_div(self.cfg.compress_ratios[owner]).unwrap_or(0);
            let mut host = vec![0.0f32; used * idim];
            if !host.is_empty() {
                self.dev.download(b, f32_as_bytes_mut(&mut host)).map_err(cuda_err)?;
            }
            index_k.insert(owner, host);
        }
        Ok(DeepseekV41Snapshot {
            pos: self.pos,
            window_kv,
            compressors: self.compressors.clone(),
            compress_kv,
            index_k,
            history: self.history.clone(),
        })
    }

    fn restore(&mut self, snap: &DeepseekV41Snapshot) -> Result<(), ModelError> {
        if snap.pos > self.max_seq {
            return Err(ModelError::Capacity(format!("snapshot pos {} exceeds max_seq {}", snap.pos, self.max_seq)));
        }
        if snap.window_kv.len() != self.window_kv.len() {
            return Err(ModelError::Format("snapshot layer count mismatch".into()));
        }
        self.reset();
        self.pos = snap.pos;
        self.history = snap.history.clone();
        for (dst, src) in self.window_kv.iter().zip(&snap.window_kv) {
            self.dev.upload(dst, f32_as_bytes(src)).map_err(cuda_err)?;
        }
        for (&owner, src) in &snap.compressors {
            let dst = self
                .compressors
                .get_mut(&owner)
                .ok_or_else(|| ModelError::Format(format!("snapshot compressor owner {owner} missing")))?;
            *dst = src.clone();
        }
        for (&owner, src) in &snap.compress_kv {
            let dst = self
                .compress_kv
                .get(&owner)
                .ok_or_else(|| ModelError::Format(format!("snapshot compress_kv owner {owner} missing")))?;
            if !src.is_empty() {
                self.dev.upload(dst, f32_as_bytes(src)).map_err(cuda_err)?;
            }
        }
        for (&owner, src) in &snap.index_k {
            let dst = self
                .index_k
                .get(&owner)
                .ok_or_else(|| ModelError::Format(format!("snapshot index_k owner {owner} missing")))?;
            if !src.is_empty() {
                self.dev.upload(dst, f32_as_bytes(src)).map_err(cuda_err)?;
            }
        }
        Ok(())
    }
}

impl Drop for DeepseekV41Cuda<'_, '_> {
    fn drop(&mut self) {
        let _ = self.dev.free(self.norm);
        let _ = self.dev.free(self.head);
        let _ = self.dev.free(self.freqs_base);
        let _ = self.dev.free(self.freqs_compress);
        for w in self.window_kv.drain(..) {
            let _ = self.dev.free(w);
        }
        for (_, b) in self.compress_kv.drain() {
            let _ = self.dev.free(b);
        }
        for (_, b) in self.index_k.drain() {
            let _ = self.dev.free(b);
        }
        for l in self.layers.drain(..) {
            let _ = self.dev.free(l.attn_norm);
            let _ = self.dev.free(l.ffn_norm);
            let _ = self.dev.free(l.attn_sink);
            let _ = self.dev.free(l.q_norm);
            let _ = self.dev.free(l.kv_norm);
            l.wq_a.free(self.dev);
            l.wq_b.free(self.dev);
            l.wkv.free(self.dev);
            let _ = self.dev.free(l.wo_a_f32);
            l.wo_b.free(self.dev);
            if let Some(c) = l.compressor {
                let _ = self.dev.free(c.wkv);
                if let Some(g) = c.wgate {
                    let _ = self.dev.free(g);
                }
            }
            if let Some(idx) = l.indexer {
                idx.wq_b.free(self.dev);
                let _ = self.dev.free(idx.weights_proj);
                if let Some(wk) = idx.wk {
                    let _ = self.dev.free(wk);
                }
                if let Some(kn) = idx.k_norm {
                    let _ = self.dev.free(kn);
                }
            }
            let _ = self.dev.free(l.gate_weight);
            l.shared_w1.free(self.dev);
            l.shared_w2.free(self.dev);
            l.shared_w3.free(self.dev);
            match l.routed {
                DevRoutedExperts::Mxfp4(exps) => {
                    for e in exps {
                        let _ = self.dev.free(e.w1_codes);
                        let _ = self.dev.free(e.w1_scales);
                        let _ = self.dev.free(e.w2_codes);
                        let _ = self.dev.free(e.w2_scales);
                        let _ = self.dev.free(e.w3_codes);
                        let _ = self.dev.free(e.w3_scales);
                    }
                }
                DevRoutedExperts::Bf16(exps) => {
                    for (w1, w2, w3) in exps {
                        let _ = self.dev.free(w1);
                        let _ = self.dev.free(w2);
                        let _ = self.dev.free(w3);
                    }
                }
            }
            if let Some(eg) = l.engram {
                eg.wkv.free(self.dev);
                let _ = self.dev.free(eg.q_weight);
                let _ = self.dev.free(eg.k_weight);
            }
        }
        let s = &self.scratch;
        for b in [
            s.streams,
            s.next_streams,
            s.collapsed,
            s.normed,
            s.quant_tmp,
            s.qr_raw,
            s.qr,
            s.q,
            s.wkv_raw,
            s.wkv,
            s.attn_o,
            s.wo_mid,
            s.attn_out,
            s.gate_logits,
            s.moe_g,
            s.moe_u,
            s.moe_act,
            s.moe_out,
            s.hc_pre_w,
            s.hc_post_w,
            s.hc_comb_w,
            s.iq,
            s.iw,
            s.ik_tmp,
            s.comp_kv_tmp,
            s.comp_score_tmp,
            s.comp_lat_tmp,
            s.scores,
            s.all_idxs,
            s.kv_gather,
            s.engram_in,
            s.engram_kv,
            s.logits,
        ] {
            let _ = self.dev.free(b);
        }
    }
}

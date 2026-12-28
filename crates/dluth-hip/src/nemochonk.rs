//! AMD Strix Halo (`gfx1151`) HIP implementation of `NemoChonkOps`.
//!
//! Runs the entire 72-sublayer NemoChonk forward pass on the GPU with zero per-layer host
//! synchronizations:
//! - Wide Residual read+RMSNorm and write (`nemochonk_wide_read_rmsnorm`, `nemochonk_wide_write`);
//! - Wave32 coalesced BF16 GEMV (`nemochonk_matvec_bf16`);
//! - Fused GDP causal conv1d+SiLU and Householder-3 delta-rule + Mamba2 post-gate RMSNorm
//!   (`nemochonk_gdp_conv1d_silu`, `nemochonk_gdp_recurrent_norm`);
//! - DSA lightning indexer + NoPE sparse MQA (`nemochonk_layernorm`, `nemochonk_fp8_roundtrip_128`,
//!   `nemochonk_dsa_indexer_scores`, `nemochonk_dsa_select_topk`, `nemochonk_sparse_mqa`);
//! - Device-side `NORMALIZED_SIGMOID` + score-bias router and packed `top_k`-batched MXFP4/BF16
//!   routed experts (`nemochonk_sigmoid_score_bias_route`, `nemochonk_moe_mxfp4_matvec`,
//!   `nemochonk_moe_bf16_matvec`, `nemochonk_moe_reduce_rmsnorm`).

use crate::device::HipDevice;
use crate::error::HipError;
use crate::module::{Kernel, Module};
use dluth_core::{bf16_to_f32, Backend, Buffer, CoreError, DType};
use dluth_model::nemochonk::{
    validate_weights, NemoChonk, NemoChonkBlockKind, NemoChonkConfig, NemoChonkOps, NemoChonkWeightFormat,
};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;

const INDEXER_AMAX_FLOOR: f32 = 1e-10;
const FP8_CACHE_GROUP: usize = 128;

fn hip_err(e: HipError) -> ModelError {
    ModelError::Device(e.to_string())
}

fn core_err(e: CoreError) -> ModelError {
    ModelError::Device(e.to_string())
}

fn upload_bytes(dev: &HipDevice, data: &[u8]) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(data.len()).map_err(core_err)?;
    dev.upload(&buf, data).map_err(core_err)?;
    Ok(buf)
}

fn upload_f32_slice(dev: &HipDevice, vals: &[f32]) -> Result<Buffer, ModelError> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_bytes(dev, &bytes)
}

fn upload_f32_tensor(dev: &HipDevice, w: &Weights, name: &str) -> Result<Buffer, ModelError> {
    let info = w.info(name)?;
    let raw = w.bytes(name)?;
    match info.dtype {
        DType::F32 => upload_bytes(dev, raw),
        DType::BF16 => {
            let vals: Vec<f32> = raw.as_chunks::<2>().0.iter().map(|&c| bf16_to_f32(u16::from_le_bytes(c))).collect();
            upload_f32_slice(dev, &vals)
        }
        other => Err(ModelError::Format(format!("{name}: unexpected dtype {other:?}"))),
    }
}

fn alloc_zero_f32(dev: &HipDevice, elems: usize) -> Result<Buffer, ModelError> {
    let buf = dev.alloc(elems * 4).map_err(core_err)?;
    dev.zero_async(&buf).map_err(core_err)?;
    Ok(buf)
}

struct WideConnDev {
    read_logit: Buffer,
    write_logit: Buffer,
    retention_logit: Buffer,
}

impl WideConnDev {
    fn upload(dev: &HipDevice, w: &Weights, prefix: &str) -> Result<Self, ModelError> {
        Ok(Self {
            read_logit: upload_f32_tensor(dev, w, &format!("{prefix}.reader.read_logit"))?,
            write_logit: upload_f32_tensor(dev, w, &format!("{prefix}.writer.write_logit"))?,
            retention_logit: upload_f32_tensor(dev, w, &format!("{prefix}.writer.discount.retention_logit"))?,
        })
    }
}

struct GdpDevWeights {
    norm: Buffer,
    conn: WideConnDev,
    wq: Buffer,
    wk: Buffer,
    wv: Buffer,
    wo: Buffer,
    wo_gate: Buffer,
    o_norm: Buffer,
    q_conv: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    w_beta: Buffer,
    w_decay: Buffer,
    a_log: Buffer,
    dt_bias: Buffer,
}

impl GdpDevWeights {
    fn upload(dev: &HipDevice, w: &Weights, p: &str) -> Result<Self, ModelError> {
        Ok(Self {
            norm: upload_f32_tensor(dev, w, &format!("{p}.attention_norm.weight"))?,
            conn: WideConnDev::upload(dev, w, &format!("{p}.attention_connection"))?,
            wq: upload_bytes(dev, w.bytes(&format!("{p}.attention.wq.weight"))?)?,
            wk: upload_bytes(dev, w.bytes(&format!("{p}.attention.wk.weight"))?)?,
            wv: upload_bytes(dev, w.bytes(&format!("{p}.attention.wv.weight"))?)?,
            wo: upload_bytes(dev, w.bytes(&format!("{p}.attention.wo.weight"))?)?,
            wo_gate: upload_bytes(dev, w.bytes(&format!("{p}.attention.wo_gate.weight"))?)?,
            o_norm: upload_f32_tensor(dev, w, &format!("{p}.attention.o_norm.weight"))?,
            q_conv: upload_f32_tensor(dev, w, &format!("{p}.attention.q_conv1d.weight"))?,
            k_conv: upload_f32_tensor(dev, w, &format!("{p}.attention.k_conv1d.weight"))?,
            v_conv: upload_f32_tensor(dev, w, &format!("{p}.attention.v_conv1d.weight"))?,
            w_beta: upload_bytes(dev, w.bytes(&format!("{p}.attention.w_beta.weight"))?)?,
            w_decay: upload_bytes(dev, w.bytes(&format!("{p}.attention.w_decay.weight"))?)?,
            a_log: upload_f32_tensor(dev, w, &format!("{p}.attention.decay.A_log"))?,
            dt_bias: upload_f32_tensor(dev, w, &format!("{p}.attention.decay.dt_bias"))?,
        })
    }
}

struct DsaDevWeights {
    norm: Buffer,
    conn: WideConnDev,
    wq: Buffer,
    wk: Buffer,
    wv: Buffer,
    wo: Buffer,
    q_input_norm_w: Buffer,
    q_input_norm_b: Buffer,
    k_norm_w: Buffer,
    k_norm_b: Buffer,
    idx_wq_b: Buffer,
    idx_wk: Buffer,
    idx_weights_proj: Buffer,
}

impl DsaDevWeights {
    fn upload(dev: &HipDevice, w: &Weights, p: &str) -> Result<Self, ModelError> {
        Ok(Self {
            norm: upload_f32_tensor(dev, w, &format!("{p}.attention_norm.weight"))?,
            conn: WideConnDev::upload(dev, w, &format!("{p}.attention_connection"))?,
            wq: upload_bytes(dev, w.bytes(&format!("{p}.attention.wq.weight"))?)?,
            wk: upload_bytes(dev, w.bytes(&format!("{p}.attention.wk.weight"))?)?,
            wv: upload_bytes(dev, w.bytes(&format!("{p}.attention.wv.weight"))?)?,
            wo: upload_bytes(dev, w.bytes(&format!("{p}.attention.wo.weight"))?)?,
            q_input_norm_w: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.q_input_norm.weight"))?,
            q_input_norm_b: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.q_input_norm.bias"))?,
            k_norm_w: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.k_norm.weight"))?,
            k_norm_b: upload_f32_tensor(dev, w, &format!("{p}.attention.indexer.k_norm.bias"))?,
            idx_wq_b: upload_bytes(dev, w.bytes(&format!("{p}.attention.indexer.wq_b.weight"))?)?,
            idx_wk: upload_bytes(dev, w.bytes(&format!("{p}.attention.indexer.wk.weight"))?)?,
            idx_weights_proj: upload_bytes(dev, w.bytes(&format!("{p}.attention.indexer.weights_proj.weight"))?)?,
        })
    }
}

struct DenseFfnDevWeights {
    norm: Buffer,
    conn: WideConnDev,
    w1: Buffer,
    w2: Buffer,
}

impl DenseFfnDevWeights {
    fn upload(dev: &HipDevice, w: &Weights, p: &str) -> Result<Self, ModelError> {
        Ok(Self {
            norm: upload_f32_tensor(dev, w, &format!("{p}.ffn_norm.weight"))?,
            conn: WideConnDev::upload(dev, w, &format!("{p}.ffn_connection"))?,
            w1: upload_bytes(dev, w.bytes(&format!("{p}.ffn.ffn.w1.weight"))?)?,
            w2: upload_bytes(dev, w.bytes(&format!("{p}.ffn.ffn.w2.weight"))?)?,
        })
    }
}

enum DevExperts {
    Mxfp4 { w1_codes: Buffer, w1_scales: Buffer, w2_codes: Buffer, w2_scales: Buffer },
    Bf16 { w1: Buffer, w2: Buffer },
}

struct MoeDevWeights {
    ffn_norm: Buffer,
    ffn_conn: WideConnDev,
    shortcut_norm: Buffer,
    shortcut_read_logit: Buffer,
    gate: Buffer,
    router_biases: Buffer,
    down_proj: Buffer,
    latent_norm: Buffer,
    up_proj: Buffer,
    shared_w1: Buffer,
    shared_w2: Buffer,
    experts: DevExperts,
}

impl MoeDevWeights {
    fn upload(dev: &HipDevice, w: &Weights, p: &str, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        let m = &cfg.moe;
        let experts = match cfg.weight_format {
            NemoChonkWeightFormat::Fp8Mxfp4 => {
                let bs = cfg.quant.expect("quant present for Fp8Mxfp4").block_size_in;
                let w1_code_stride = m.expert_hidden_dim * (m.expert_latent_dim / 2);
                let w1_scale_stride = m.expert_hidden_dim * (m.expert_latent_dim / bs);
                let w2_code_stride = m.expert_latent_dim * (m.expert_hidden_dim / 2);
                let w2_scale_stride = m.expert_latent_dim * (m.expert_hidden_dim / bs);

                let w1_codes = dev.alloc(m.num_experts * w1_code_stride).map_err(core_err)?;
                let w1_scales = dev.alloc(m.num_experts * w1_scale_stride).map_err(core_err)?;
                let w2_codes = dev.alloc(m.num_experts * w2_code_stride).map_err(core_err)?;
                let w2_scales = dev.alloc(m.num_experts * w2_scale_stride).map_err(core_err)?;

                for e in 0..m.num_experts {
                    let ep = format!("{p}.experts.{e}");
                    dev.upload_at_async(&w1_codes, e * w1_code_stride, w.bytes(&format!("{ep}.w1.weight"))?)
                        .map_err(core_err)?;
                    dev.upload_at_async(&w1_scales, e * w1_scale_stride, w.bytes(&format!("{ep}.w1.weight_scale"))?)
                        .map_err(core_err)?;
                    dev.upload_at_async(&w2_codes, e * w2_code_stride, w.bytes(&format!("{ep}.w2.weight"))?)
                        .map_err(core_err)?;
                    dev.upload_at_async(&w2_scales, e * w2_scale_stride, w.bytes(&format!("{ep}.w2.weight_scale"))?)
                        .map_err(core_err)?;
                }
                dev.synchronize().map_err(core_err)?;
                DevExperts::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales }
            }
            NemoChonkWeightFormat::Bf16 => {
                let w1_stride = m.expert_hidden_dim * m.expert_latent_dim * 2;
                let w2_stride = m.expert_latent_dim * m.expert_hidden_dim * 2;
                let w1 = dev.alloc(m.num_experts * w1_stride).map_err(core_err)?;
                let w2 = dev.alloc(m.num_experts * w2_stride).map_err(core_err)?;
                for e in 0..m.num_experts {
                    let ep = format!("{p}.experts.{e}");
                    dev.upload_at_async(&w1, e * w1_stride, w.bytes(&format!("{ep}.w1.weight"))?).map_err(core_err)?;
                    dev.upload_at_async(&w2, e * w2_stride, w.bytes(&format!("{ep}.w2.weight"))?).map_err(core_err)?;
                }
                dev.synchronize().map_err(core_err)?;
                DevExperts::Bf16 { w1, w2 }
            }
        };

        Ok(Self {
            ffn_norm: upload_f32_tensor(dev, w, &format!("{p}.ffn_norm.weight"))?,
            ffn_conn: WideConnDev::upload(dev, w, &format!("{p}.ffn_connection"))?,
            shortcut_norm: upload_f32_tensor(dev, w, &format!("{p}.shortcut_moe_pre_norm.weight"))?,
            shortcut_read_logit: upload_f32_tensor(dev, w, &format!("{p}.shortcut_moe_reader.read_logit"))?,
            gate: upload_bytes(dev, w.bytes(&format!("{p}.gate.weight"))?)?,
            router_biases: upload_f32_tensor(dev, w, &format!("{p}.router_biases"))?,
            down_proj: upload_bytes(dev, w.bytes(&format!("{p}.routed_expert_down_proj.weight"))?)?,
            latent_norm: upload_f32_tensor(dev, w, &format!("{p}.routed_expert_norm.weight"))?,
            up_proj: upload_bytes(dev, w.bytes(&format!("{p}.routed_expert_up_proj.weight"))?)?,
            shared_w1: upload_bytes(dev, w.bytes(&format!("{p}.shared_experts.w1.weight"))?)?,
            shared_w2: upload_bytes(dev, w.bytes(&format!("{p}.shared_experts.w2.weight"))?)?,
            experts,
        })
    }
}

enum DevBlock {
    GdpOnly { gdp: GdpDevWeights, gdp_slot: usize },
    DsaOnly { dsa: DsaDevWeights, dsa_slot: usize },
    DenseFfn { ffn: DenseFfnDevWeights },
    GdpMoe { gdp: GdpDevWeights, gdp_slot: usize, moe: MoeDevWeights },
    DsaMoe { dsa: DsaDevWeights, dsa_slot: usize, moe: MoeDevWeights },
}

struct DevGdpState {
    q_conv: Buffer,
    k_conv: Buffer,
    v_conv: Buffer,
    recurrent: Buffer,
}

impl DevGdpState {
    fn new(dev: &HipDevice, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        let g = &cfg.gdp;
        let taps = (g.conv_kernel_size - 1).max(1);
        Ok(Self {
            q_conv: alloc_zero_f32(dev, g.q_dim() * taps)?,
            k_conv: alloc_zero_f32(dev, g.k_dim() * taps)?,
            v_conv: alloc_zero_f32(dev, g.v_dim() * taps)?,
            recurrent: alloc_zero_f32(dev, g.n_v_heads * g.v_head_dim * g.qk_head_dim)?,
        })
    }

    fn reset(&self, dev: &HipDevice) -> Result<(), ModelError> {
        dev.zero_async(&self.q_conv).map_err(core_err)?;
        dev.zero_async(&self.k_conv).map_err(core_err)?;
        dev.zero_async(&self.v_conv).map_err(core_err)?;
        dev.zero_async(&self.recurrent).map_err(core_err)?;
        Ok(())
    }
}

struct DevDsaCache {
    k: Buffer,
    v: Buffer,
    idx_k: Buffer,
}

impl DevDsaCache {
    fn new(dev: &HipDevice, max_seq: usize, kv_dim: usize, idx_dim: usize) -> Result<Self, ModelError> {
        Ok(Self {
            k: alloc_zero_f32(dev, max_seq * kv_dim)?,
            v: alloc_zero_f32(dev, max_seq * kv_dim)?,
            idx_k: alloc_zero_f32(dev, max_seq * idx_dim)?,
        })
    }

    fn reset(&self, dev: &HipDevice) -> Result<(), ModelError> {
        dev.zero_async(&self.k).map_err(core_err)?;
        dev.zero_async(&self.v).map_err(core_err)?;
        dev.zero_async(&self.idx_k).map_err(core_err)?;
        Ok(())
    }
}

struct Scratch {
    streams: Buffer,
    attn_in: Buffer,
    shortcut_in: Buffer,
    ffn_in: Buffer,
    update: Buffer,
    extra_update: Buffer,
    // GDP scratch
    gdp_q_raw: Buffer,
    gdp_k_raw: Buffer,
    gdp_v_raw: Buffer,
    gdp_q: Buffer,
    gdp_k: Buffer,
    gdp_v: Buffer,
    gdp_gate: Buffer,
    gdp_decay: Buffer,
    gdp_beta: Buffer,
    gdp_normed: Buffer,
    // DSA scratch
    dsa_q: Buffer,
    dsa_k: Buffer,
    dsa_v: Buffer,
    dsa_ctx: Buffer,
    dsa_q_in_ln: Buffer,
    dsa_idx_q: Buffer,
    dsa_idx_k_raw: Buffer,
    dsa_idx_k: Buffer,
    dsa_idx_w: Buffer,
    dsa_scores: Buffer,
    dsa_selected: Buffer,
    // FFN / MoE scratch
    dense_mid: Buffer,
    shared_mid: Buffer,
    router_logits: Buffer,
    topk_ids: Buffer,
    topk_weights: Buffer,
    latent: Buffer,
    exp_mid: Buffer,
    exp_out: Buffer,
    routed_latent: Buffer,
    // Logits & greedy token
    final_h: Buffer,
    logits: Buffer,
    argmax_tok: Buffer,
}

impl Scratch {
    fn new(dev: &HipDevice, cfg: &NemoChonkConfig, max_seq: usize) -> Result<Self, ModelError> {
        let d = cfg.dim;
        let g = &cfg.gdp;
        let m = &cfg.moe;
        let top_k = m.num_experts_per_tok;
        Ok(Self {
            streams: alloc_zero_f32(dev, cfg.wide_residual.num_residuals * d)?,
            attn_in: alloc_zero_f32(dev, d)?,
            shortcut_in: alloc_zero_f32(dev, d)?,
            ffn_in: alloc_zero_f32(dev, d)?,
            update: alloc_zero_f32(dev, d)?,
            extra_update: alloc_zero_f32(dev, d)?,
            gdp_q_raw: alloc_zero_f32(dev, g.q_dim())?,
            gdp_k_raw: alloc_zero_f32(dev, g.k_dim())?,
            gdp_v_raw: alloc_zero_f32(dev, g.v_dim())?,
            gdp_q: alloc_zero_f32(dev, g.q_dim())?,
            gdp_k: alloc_zero_f32(dev, g.k_dim())?,
            gdp_v: alloc_zero_f32(dev, g.v_dim())?,
            gdp_gate: alloc_zero_f32(dev, g.o_dim())?,
            gdp_decay: alloc_zero_f32(dev, g.n_v_heads)?,
            gdp_beta: alloc_zero_f32(dev, g.beta_dim())?,
            gdp_normed: alloc_zero_f32(dev, g.o_dim())?,
            dsa_q: alloc_zero_f32(dev, cfg.attn_q_dim())?,
            dsa_k: alloc_zero_f32(dev, cfg.attn_kv_dim())?,
            dsa_v: alloc_zero_f32(dev, cfg.attn_kv_dim())?,
            dsa_ctx: alloc_zero_f32(dev, cfg.attn_q_dim())?,
            dsa_q_in_ln: alloc_zero_f32(dev, d)?,
            dsa_idx_q: alloc_zero_f32(dev, cfg.dsa.q_dim())?,
            dsa_idx_k_raw: alloc_zero_f32(dev, cfg.dsa.head_dim)?,
            dsa_idx_k: alloc_zero_f32(dev, cfg.dsa.head_dim)?,
            dsa_idx_w: alloc_zero_f32(dev, cfg.dsa.n_heads)?,
            dsa_scores: alloc_zero_f32(dev, max_seq)?,
            dsa_selected: alloc_zero_f32(dev, cfg.dsa.topk.min(max_seq).max(1))?,
            dense_mid: alloc_zero_f32(dev, cfg.hidden_dim)?,
            shared_mid: alloc_zero_f32(dev, m.expert_hidden_dim)?,
            router_logits: alloc_zero_f32(dev, m.num_experts)?,
            topk_ids: alloc_zero_f32(dev, top_k)?,
            topk_weights: alloc_zero_f32(dev, top_k)?,
            latent: alloc_zero_f32(dev, m.expert_latent_dim)?,
            exp_mid: alloc_zero_f32(dev, top_k * m.expert_hidden_dim)?,
            exp_out: alloc_zero_f32(dev, top_k * m.expert_latent_dim)?,
            routed_latent: alloc_zero_f32(dev, m.expert_latent_dim)?,
            final_h: alloc_zero_f32(dev, d)?,
            logits: alloc_zero_f32(dev, cfg.vocab_size)?,
            argmax_tok: alloc_zero_f32(dev, 1)?,
        })
    }
}

struct Kernels<'m> {
    embed_broadcast: Kernel<'m>,
    wide_read_rmsnorm: Kernel<'m>,
    wide_write: Kernel<'m>,
    matvec_bf16: Kernel<'m>,
    gdp_conv1d_silu: Kernel<'m>,
    gdp_recurrent_norm: Kernel<'m>,
    layernorm: Kernel<'m>,
    fp8_roundtrip_128: Kernel<'m>,
    dsa_indexer_scores: Kernel<'m>,
    dsa_select_topk: Kernel<'m>,
    sparse_mqa: Kernel<'m>,
    sigmoid_route: Kernel<'m>,
    moe_mxfp4_matvec: Kernel<'m>,
    moe_bf16_matvec: Kernel<'m>,
    moe_reduce_rmsnorm: Kernel<'m>,
    argmax: Kernel<'m>,
}

impl<'m> Kernels<'m> {
    fn load(module: &'m Module<'_>) -> Result<Self, ModelError> {
        Ok(Self {
            embed_broadcast: module.kernel("nemochonk_embed_broadcast_bf16").map_err(hip_err)?,
            wide_read_rmsnorm: module.kernel("nemochonk_wide_read_rmsnorm").map_err(hip_err)?,
            wide_write: module.kernel("nemochonk_wide_write").map_err(hip_err)?,
            matvec_bf16: module.kernel("nemochonk_matvec_bf16").map_err(hip_err)?,
            gdp_conv1d_silu: module.kernel("nemochonk_gdp_conv1d_silu").map_err(hip_err)?,
            gdp_recurrent_norm: module.kernel("nemochonk_gdp_recurrent_norm").map_err(hip_err)?,
            layernorm: module.kernel("nemochonk_layernorm").map_err(hip_err)?,
            fp8_roundtrip_128: module.kernel("nemochonk_fp8_roundtrip_128").map_err(hip_err)?,
            dsa_indexer_scores: module.kernel("nemochonk_dsa_indexer_scores").map_err(hip_err)?,
            dsa_select_topk: module.kernel("nemochonk_dsa_select_topk").map_err(hip_err)?,
            sparse_mqa: module.kernel("nemochonk_sparse_mqa").map_err(hip_err)?,
            sigmoid_route: module.kernel("nemochonk_sigmoid_score_bias_route").map_err(hip_err)?,
            moe_mxfp4_matvec: module.kernel("nemochonk_moe_mxfp4_matvec").map_err(hip_err)?,
            moe_bf16_matvec: module.kernel("nemochonk_moe_bf16_matvec").map_err(hip_err)?,
            moe_reduce_rmsnorm: module.kernel("nemochonk_moe_reduce_rmsnorm").map_err(hip_err)?,
            argmax: module.kernel("nemochonk_argmax").map_err(hip_err)?,
        })
    }
}

/// GPU implementation of `NemoChonkOps` for AMD Strix Halo (`gfx1151`).
pub struct HipNemoChonkOps<'d, 'm> {
    dev: &'d HipDevice,
    k: Kernels<'m>,
    cfg: NemoChonkConfig,
    max_seq: usize,
    pos: usize,
    tok_embeddings: Buffer,
    final_norm: Buffer,
    wide_readout: Buffer,
    output_weight: Buffer,
    blocks: Vec<DevBlock>,
    gdp_states: Vec<DevGdpState>,
    dsa_caches: Vec<DevDsaCache>,
    scratch: Scratch,
}

/// NemoChonk decoder running on an AMD HIP device.
pub type HipNemoChonk<'d, 'm> = NemoChonk<HipNemoChonkOps<'d, 'm>>;

fn ptr_arg(val: &mut u64) -> *mut c_void {
    val as *mut u64 as *mut c_void
}

fn u32_arg(val: &mut u32) -> *mut c_void {
    val as *mut u32 as *mut c_void
}

fn f32_arg(val: &mut f32) -> *mut c_void {
    val as *mut f32 as *mut c_void
}

impl<'d, 'm> HipNemoChonkOps<'d, 'm> {
    /// Validates `weights`, uploads all text-backbone weights to `dev` (periodically dropping
    /// host mmap page cache so unified-memory systems never double-count weights), and allocates
    /// device state for sequences up to `max_seq`.
    pub fn load(
        dev: &'d HipDevice,
        module: &'m Module<'d>,
        cfg: NemoChonkConfig,
        weights: &Weights,
        max_seq: usize,
    ) -> Result<Self, ModelError> {
        if max_seq == 0 || max_seq > cfg.max_position_embeddings {
            return Err(ModelError::Capacity(format!(
                "max_seq {max_seq} must be in 1..={}",
                cfg.max_position_embeddings
            )));
        }
        if cfg.gdp.qk_head_dim > 256 || cfg.gdp.v_head_dim > 256 || cfg.head_dim > 256 {
            return Err(ModelError::Unsupported(
                "HIP NemoChonk kernels require gdp.qk_head_dim, gdp.v_head_dim, and head_dim <= 256".into(),
            ));
        }
        validate_weights(weights, &cfg)?;
        let k = Kernels::load(module)?;

        let tok_embeddings = upload_bytes(dev, weights.bytes("tok_embeddings.weight")?)?;
        let final_norm = upload_f32_tensor(dev, weights, "norm.weight")?;
        let wide_readout = upload_f32_tensor(dev, weights, "wide_residual_readout.read_logit")?;
        let output_weight = upload_bytes(dev, weights.bytes("output.weight")?)?;
        weights.advise_dontneed_all();

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        let mut gdp_states = Vec::new();
        let mut dsa_caches = Vec::new();

        for (i, b) in cfg.blocks.iter().enumerate() {
            let p = format!("layers.{}", b.layer_idx);
            let blk = match b.kind {
                NemoChonkBlockKind::GdpOnly => {
                    let gdp_slot = gdp_states.len();
                    gdp_states.push(DevGdpState::new(dev, &cfg)?);
                    DevBlock::GdpOnly { gdp: GdpDevWeights::upload(dev, weights, &p)?, gdp_slot }
                }
                NemoChonkBlockKind::DsaOnly => {
                    let dsa_slot = dsa_caches.len();
                    dsa_caches.push(DevDsaCache::new(dev, max_seq, cfg.attn_kv_dim(), cfg.dsa.head_dim)?);
                    DevBlock::DsaOnly { dsa: DsaDevWeights::upload(dev, weights, &p)?, dsa_slot }
                }
                NemoChonkBlockKind::DenseFfn => {
                    DevBlock::DenseFfn { ffn: DenseFfnDevWeights::upload(dev, weights, &p)? }
                }
                NemoChonkBlockKind::GdpMoe => {
                    let gdp_slot = gdp_states.len();
                    gdp_states.push(DevGdpState::new(dev, &cfg)?);
                    DevBlock::GdpMoe {
                        gdp: GdpDevWeights::upload(dev, weights, &p)?,
                        gdp_slot,
                        moe: MoeDevWeights::upload(dev, weights, &p, &cfg)?,
                    }
                }
                NemoChonkBlockKind::DsaMoe => {
                    let dsa_slot = dsa_caches.len();
                    dsa_caches.push(DevDsaCache::new(dev, max_seq, cfg.attn_kv_dim(), cfg.dsa.head_dim)?);
                    DevBlock::DsaMoe {
                        dsa: DsaDevWeights::upload(dev, weights, &p)?,
                        dsa_slot,
                        moe: MoeDevWeights::upload(dev, weights, &p, &cfg)?,
                    }
                }
            };
            blocks.push(blk);
            // Release host page cache periodically so unified-memory pods stay well within limits.
            if (i + 1) % 4 == 0 {
                weights.advise_dontneed_all();
            }
        }
        weights.advise_dontneed_all();

        let scratch = Scratch::new(dev, &cfg, max_seq)?;
        dev.synchronize().map_err(core_err)?;

        Ok(Self {
            dev,
            k,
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
            scratch,
        })
    }

    fn launch_wide_read_norm(&self, read_logit: &Buffer, norm_w: &Buffer, out: &Buffer) -> Result<(), ModelError> {
        let mut streams = self.scratch.streams.handle;
        let mut rl = read_logit.handle;
        let mut nw = norm_w.handle;
        let mut out_p = out.handle;
        let mut ns = self.cfg.wide_residual.num_residuals as u32;
        let mut dim = self.cfg.dim as u32;
        let mut eps = self.cfg.norm_eps;
        let mut args = [
            ptr_arg(&mut streams),
            ptr_arg(&mut rl),
            ptr_arg(&mut nw),
            ptr_arg(&mut out_p),
            u32_arg(&mut ns),
            u32_arg(&mut dim),
            f32_arg(&mut eps),
        ];
        // SAFETY: `nemochonk_wide_read_rmsnorm` reads `streams[ns, dim]`, `read_logit[ns]`,
        // `norm_w[dim]` and writes `out[dim]`; all buffers were allocated to these exact sizes.
        unsafe { self.k.wide_read_rmsnorm.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_wide_write(&self, update: &Buffer, extra: Option<&Buffer>, conn: &WideConnDev) -> Result<(), ModelError> {
        let mut streams = self.scratch.streams.handle;
        let mut upd = update.handle;
        let mut ext = extra.map_or(0u64, |b| b.handle);
        let mut wl = conn.write_logit.handle;
        let mut rl = conn.retention_logit.handle;
        let mut max_f = self.cfg.wide_residual.retention_max_forget;
        let mut ns = self.cfg.wide_residual.num_residuals as u32;
        let mut dim = self.cfg.dim as u32;
        let mut args = [
            ptr_arg(&mut streams),
            ptr_arg(&mut upd),
            ptr_arg(&mut ext),
            ptr_arg(&mut wl),
            ptr_arg(&mut rl),
            f32_arg(&mut max_f),
            u32_arg(&mut ns),
            u32_arg(&mut dim),
        ];
        let blocks = dim.div_ceil(256);
        // SAFETY: `streams[ns, dim]`, `update[dim]`, optional `extra[dim]`, and `conn` logits[ns]
        // all cover the launched thread indices `0..dim`.
        unsafe { self.k.wide_write.launch((blocks, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_matvec_bf16(
        &self,
        weight: &Buffer,
        x: &Buffer,
        out: &Buffer,
        rows: usize,
        cols: usize,
        relu2: bool,
    ) -> Result<(), ModelError> {
        let mut w_p = weight.handle;
        let mut x_p = x.handle;
        let mut o_p = out.handle;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut apply = u32::from(relu2);
        let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
        let mut args = [
            ptr_arg(&mut w_p),
            ptr_arg(&mut x_p),
            ptr_arg(&mut o_p),
            u32_arg(&mut r),
            u32_arg(&mut c),
            u32_arg(&mut apply),
            f32_arg(&mut clamp),
        ];
        let grid_x = r.div_ceil(4);
        // SAFETY: `weight` has `rows * cols` BF16 values, `x` has `cols` f32s, `out` has `rows` f32s.
        unsafe { self.k.matvec_bf16.launch((grid_x, 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_conv1d_silu(
        &self,
        history: &Buffer,
        x: &Buffer,
        weight: &Buffer,
        out: &Buffer,
        channels: usize,
    ) -> Result<(), ModelError> {
        let mut h_p = history.handle;
        let mut x_p = x.handle;
        let mut w_p = weight.handle;
        let mut o_p = out.handle;
        let mut ch = channels as u32;
        let mut ksz = self.cfg.gdp.conv_kernel_size as u32;
        let mut args = [
            ptr_arg(&mut h_p),
            ptr_arg(&mut x_p),
            ptr_arg(&mut w_p),
            ptr_arg(&mut o_p),
            u32_arg(&mut ch),
            u32_arg(&mut ksz),
        ];
        let grid_x = ch.div_ceil(256);
        // SAFETY: `history[ch, ksz-1]`, `x[ch]`, `weight[ch, ksz]`, and `out[ch]` match `channels`.
        unsafe { self.k.gdp_conv1d_silu.launch((grid_x, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_layernorm(
        &self,
        x: &Buffer,
        w: &Buffer,
        b: &Buffer,
        out: &Buffer,
        dim: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        let mut x_p = x.handle;
        let mut w_p = w.handle;
        let mut b_p = b.handle;
        let mut o_p = out.handle;
        let mut d = dim as u32;
        let mut e = eps;
        let mut args = [
            ptr_arg(&mut x_p),
            ptr_arg(&mut w_p),
            ptr_arg(&mut b_p),
            ptr_arg(&mut o_p),
            u32_arg(&mut d),
            f32_arg(&mut e),
        ];
        // SAFETY: all 4 buffers have `dim` f32 elements.
        unsafe { self.k.layernorm.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_fp8_roundtrip_128(
        &self,
        src: u64,
        dst: u64,
        total_elems: usize,
        amax_floor: f32,
    ) -> Result<(), ModelError> {
        let mut s_p = src;
        let mut d_p = dst;
        let mut ng = (total_elems / FP8_CACHE_GROUP) as u32;
        let mut fl = amax_floor;
        let mut args = [ptr_arg(&mut s_p), ptr_arg(&mut d_p), u32_arg(&mut ng), f32_arg(&mut fl)];
        // SAFETY: `src` and `dst` each cover `ng * 128` f32 elements inside live allocations.
        unsafe { self.k.fp8_roundtrip_128.launch((ng, 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn run_gdp(&self, gdp: &GdpDevWeights, gdp_slot: usize) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let g = &self.cfg.gdp;
        let st = &self.gdp_states[gdp_slot];

        self.launch_wide_read_norm(&gdp.conn.read_logit, &gdp.norm, &self.scratch.attn_in)?;
        self.launch_matvec_bf16(&gdp.wq, &self.scratch.attn_in, &self.scratch.gdp_q_raw, g.q_dim(), d, false)?;
        self.launch_matvec_bf16(&gdp.wk, &self.scratch.attn_in, &self.scratch.gdp_k_raw, g.k_dim(), d, false)?;
        self.launch_matvec_bf16(&gdp.wv, &self.scratch.attn_in, &self.scratch.gdp_v_raw, g.v_dim(), d, false)?;
        self.launch_matvec_bf16(&gdp.wo_gate, &self.scratch.attn_in, &self.scratch.gdp_gate, g.o_dim(), d, false)?;
        self.launch_matvec_bf16(&gdp.w_decay, &self.scratch.attn_in, &self.scratch.gdp_decay, g.n_v_heads, d, false)?;
        self.launch_matvec_bf16(&gdp.w_beta, &self.scratch.attn_in, &self.scratch.gdp_beta, g.beta_dim(), d, false)?;

        self.launch_conv1d_silu(&st.q_conv, &self.scratch.gdp_q_raw, &gdp.q_conv, &self.scratch.gdp_q, g.q_dim())?;
        self.launch_conv1d_silu(&st.k_conv, &self.scratch.gdp_k_raw, &gdp.k_conv, &self.scratch.gdp_k, g.k_dim())?;
        self.launch_conv1d_silu(&st.v_conv, &self.scratch.gdp_v_raw, &gdp.v_conv, &self.scratch.gdp_v, g.v_dim())?;

        let mut rec = st.recurrent.handle;
        let mut q = self.scratch.gdp_q.handle;
        let mut k = self.scratch.gdp_k.handle;
        let mut v = self.scratch.gdp_v.handle;
        let mut gate = self.scratch.gdp_gate.handle;
        let mut decay = self.scratch.gdp_decay.handle;
        let mut beta = self.scratch.gdp_beta.handle;
        let mut a_log = gdp.a_log.handle;
        let mut dt_bias = gdp.dt_bias.handle;
        let mut o_norm = gdp.o_norm.handle;
        let mut normed = self.scratch.gdp_normed.handle;
        let mut hqk = g.n_qk_heads as u32;
        let mut hv = g.n_v_heads as u32;
        let mut qkd = g.qk_head_dim as u32;
        let mut vd = g.v_head_dim as u32;
        let mut nh = g.num_householder as u32;
        let mut eps = self.cfg.norm_eps;
        let mut args = [
            ptr_arg(&mut rec),
            ptr_arg(&mut q),
            ptr_arg(&mut k),
            ptr_arg(&mut v),
            ptr_arg(&mut gate),
            ptr_arg(&mut decay),
            ptr_arg(&mut beta),
            ptr_arg(&mut a_log),
            ptr_arg(&mut dt_bias),
            ptr_arg(&mut o_norm),
            ptr_arg(&mut normed),
            u32_arg(&mut hqk),
            u32_arg(&mut hv),
            u32_arg(&mut qkd),
            u32_arg(&mut vd),
            u32_arg(&mut nh),
            f32_arg(&mut eps),
        ];
        // SAFETY: all GDP state, projection, and parameter buffers match `cfg.gdp` dimensions
        // (verified `qk_head_dim <= 256` and `v_head_dim <= 256` in `load`).
        unsafe { self.k.gdp_recurrent_norm.launch((hv, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;

        self.launch_matvec_bf16(&gdp.wo, &self.scratch.gdp_normed, &self.scratch.update, d, g.o_dim(), false)?;
        self.launch_wide_write(&self.scratch.update, None, &gdp.conn)
    }

    fn run_dsa(&self, dsa: &DsaDevWeights, dsa_slot: usize, pos: usize) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let q_dim = self.cfg.attn_q_dim();
        let kv_dim = self.cfg.attn_kv_dim();
        let dcfg = &self.cfg.dsa;
        let cache = &self.dsa_caches[dsa_slot];

        self.launch_wide_read_norm(&dsa.conn.read_logit, &dsa.norm, &self.scratch.attn_in)?;
        self.launch_matvec_bf16(&dsa.wq, &self.scratch.attn_in, &self.scratch.dsa_q, q_dim, d, false)?;
        self.launch_matvec_bf16(&dsa.wk, &self.scratch.attn_in, &self.scratch.dsa_k, kv_dim, d, false)?;
        self.launch_matvec_bf16(&dsa.wv, &self.scratch.attn_in, &self.scratch.dsa_v, kv_dim, d, false)?;

        // Write K and V into cache at `pos` (with optional per-128 FP8 round-trip).
        let kv_byte_off = pos * kv_dim * 4;
        if dcfg.fp8_kv_cache && kv_dim.is_multiple_of(FP8_CACHE_GROUP) {
            self.launch_fp8_roundtrip_128(self.scratch.dsa_k.handle, cache.k.handle + kv_byte_off as u64, kv_dim, 0.0)?;
            self.launch_fp8_roundtrip_128(self.scratch.dsa_v.handle, cache.v.handle + kv_byte_off as u64, kv_dim, 0.0)?;
        } else {
            self.dev.copy_dto_d(&cache.k, kv_byte_off, &self.scratch.dsa_k, 0, kv_dim * 4).map_err(core_err)?;
            self.dev.copy_dto_d(&cache.v, kv_byte_off, &self.scratch.dsa_v, 0, kv_dim * 4).map_err(core_err)?;
        }

        // Indexer K projection + LayerNorm + cache write (always needed for future positions).
        self.launch_matvec_bf16(
            &dsa.idx_wk,
            &self.scratch.attn_in,
            &self.scratch.dsa_idx_k_raw,
            dcfg.head_dim,
            d,
            false,
        )?;
        self.launch_layernorm(
            &self.scratch.dsa_idx_k_raw,
            &dsa.k_norm_w,
            &dsa.k_norm_b,
            &self.scratch.dsa_idx_k,
            dcfg.head_dim,
            dcfg.norm_eps,
        )?;
        let idx_byte_off = pos * dcfg.head_dim * 4;
        if dcfg.fp8_indexer && dcfg.head_dim.is_multiple_of(FP8_CACHE_GROUP) {
            self.launch_fp8_roundtrip_128(
                self.scratch.dsa_idx_k.handle,
                cache.idx_k.handle + idx_byte_off as u64,
                dcfg.head_dim,
                INDEXER_AMAX_FLOOR,
            )?;
        } else {
            self.dev
                .copy_dto_d(&cache.idx_k, idx_byte_off, &self.scratch.dsa_idx_k, 0, dcfg.head_dim * 4)
                .map_err(core_err)?;
        }

        let seq_len = pos + 1;
        let n_sel = seq_len.min(dcfg.topk);
        if seq_len > dcfg.topk {
            self.launch_layernorm(
                &self.scratch.attn_in,
                &dsa.q_input_norm_w,
                &dsa.q_input_norm_b,
                &self.scratch.dsa_q_in_ln,
                d,
                dcfg.norm_eps,
            )?;
            self.launch_matvec_bf16(
                &dsa.idx_wq_b,
                &self.scratch.dsa_q_in_ln,
                &self.scratch.dsa_idx_q,
                dcfg.q_dim(),
                d,
                false,
            )?;
            if dcfg.fp8_indexer && dcfg.head_dim.is_multiple_of(FP8_CACHE_GROUP) {
                self.launch_fp8_roundtrip_128(
                    self.scratch.dsa_idx_q.handle,
                    self.scratch.dsa_idx_q.handle,
                    dcfg.q_dim(),
                    INDEXER_AMAX_FLOOR,
                )?;
            }
            self.launch_matvec_bf16(
                &dsa.idx_weights_proj,
                &self.scratch.attn_in,
                &self.scratch.dsa_idx_w,
                dcfg.n_heads,
                d,
                false,
            )?;

            let mut iq = self.scratch.dsa_idx_q.handle;
            let mut iw = self.scratch.dsa_idx_w.handle;
            let mut ikc = cache.idx_k.handle;
            let mut sc = self.scratch.dsa_scores.handle;
            let mut sl = seq_len as u32;
            let mut nh = dcfg.n_heads as u32;
            let mut hd = dcfg.head_dim as u32;
            let mut w_scale = (dcfg.head_dim as f32).powf(-0.5) * (dcfg.n_heads as f32).powf(-0.5);
            let mut args = [
                ptr_arg(&mut iq),
                ptr_arg(&mut iw),
                ptr_arg(&mut ikc),
                ptr_arg(&mut sc),
                u32_arg(&mut sl),
                u32_arg(&mut nh),
                u32_arg(&mut hd),
                f32_arg(&mut w_scale),
            ];
            let grid_x = sl.div_ceil(4);
            // SAFETY: `idx_k_cache` has `max_seq >= seq_len` rows of `head_dim`, and `scores` has `max_seq` f32s.
            unsafe { self.k.dsa_indexer_scores.launch((grid_x, 1, 1), (128, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        // Select `0..seq_len` or top-`topk` indices into `dsa_selected`.
        {
            let mut sc = self.scratch.dsa_scores.handle;
            let mut sel = self.scratch.dsa_selected.handle;
            let mut sl = seq_len as u32;
            let mut tk = dcfg.topk as u32;
            let mut args = [ptr_arg(&mut sc), ptr_arg(&mut sel), u32_arg(&mut sl), u32_arg(&mut tk)];
            // SAFETY: `dsa_selected` holds at least `min(seq_len, topk)` u32s.
            unsafe { self.k.dsa_select_topk.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        // Sparse MQA attention over `dsa_selected[0..n_sel]`.
        {
            let mut q = self.scratch.dsa_q.handle;
            let mut kc = cache.k.handle;
            let mut vc = cache.v.handle;
            let mut sel = self.scratch.dsa_selected.handle;
            let mut out = self.scratch.dsa_ctx.handle;
            let mut ns = n_sel as u32;
            let mut nh = self.cfg.n_heads as u32;
            let mut nkv = self.cfg.n_kv_heads as u32;
            let mut hd = self.cfg.head_dim as u32;
            let mut args = [
                ptr_arg(&mut q),
                ptr_arg(&mut kc),
                ptr_arg(&mut vc),
                ptr_arg(&mut sel),
                ptr_arg(&mut out),
                u32_arg(&mut ns),
                u32_arg(&mut nh),
                u32_arg(&mut nkv),
                u32_arg(&mut hd),
            ];
            // SAFETY: all selected indices lie in `0..seq_len <= max_seq` and `head_dim <= 256`.
            unsafe { self.k.sparse_mqa.launch((nh, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        self.launch_matvec_bf16(&dsa.wo, &self.scratch.dsa_ctx, &self.scratch.update, d, q_dim, false)?;
        self.launch_wide_write(&self.scratch.update, None, &dsa.conn)
    }

    fn run_dense_ffn(&self, ffn: &DenseFfnDevWeights) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let h = self.cfg.hidden_dim;
        self.launch_wide_read_norm(&ffn.conn.read_logit, &ffn.norm, &self.scratch.ffn_in)?;
        self.launch_matvec_bf16(&ffn.w1, &self.scratch.ffn_in, &self.scratch.dense_mid, h, d, true)?;
        self.launch_matvec_bf16(&ffn.w2, &self.scratch.dense_mid, &self.scratch.update, d, h, false)?;
        self.launch_wide_write(&self.scratch.update, None, &ffn.conn)
    }

    fn run_moe(&self, moe: &MoeDevWeights) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let m = &self.cfg.moe;
        let top_k = m.num_experts_per_tok as u32;

        // Shared expert runs on post-attention ffn_in.
        self.launch_wide_read_norm(&moe.ffn_conn.read_logit, &moe.ffn_norm, &self.scratch.ffn_in)?;
        self.launch_matvec_bf16(
            &moe.shared_w1,
            &self.scratch.ffn_in,
            &self.scratch.shared_mid,
            m.expert_hidden_dim,
            d,
            true,
        )?;
        self.launch_matvec_bf16(
            &moe.shared_w2,
            &self.scratch.shared_mid,
            &self.scratch.update,
            d,
            m.expert_hidden_dim,
            false,
        )?;

        // Router & routed experts run on pre-attention shortcut_in (already computed before mixer).
        self.launch_matvec_bf16(
            &moe.gate,
            &self.scratch.shortcut_in,
            &self.scratch.router_logits,
            m.num_experts,
            d,
            false,
        )?;
        {
            let mut rl = self.scratch.router_logits.handle;
            let mut rb = moe.router_biases.handle;
            let mut ids = self.scratch.topk_ids.handle;
            let mut ws = self.scratch.topk_weights.handle;
            let mut ne = m.num_experts as u32;
            let mut tk = top_k;
            let mut rs = m.routed_scale;
            let mut args = [
                ptr_arg(&mut rl),
                ptr_arg(&mut rb),
                ptr_arg(&mut ids),
                ptr_arg(&mut ws),
                u32_arg(&mut ne),
                u32_arg(&mut tk),
                f32_arg(&mut rs),
            ];
            // SAFETY: router logits/biases have `num_experts` f32s; topk_ids/weights have `top_k` entries.
            unsafe { self.k.sigmoid_route.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        self.launch_matvec_bf16(
            &moe.down_proj,
            &self.scratch.shortcut_in,
            &self.scratch.latent,
            m.expert_latent_dim,
            d,
            false,
        )?;

        // Launch all `top_k` experts for w1 + clamped_relu2, then w2 in two batched grid launches.
        match &moe.experts {
            DevExperts::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales } => {
                // w1: [expert_hidden_dim, expert_latent_dim]
                {
                    let mut c = w1_codes.handle;
                    let mut s = w1_scales.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.latent.handle;
                    let mut out = self.scratch.exp_mid.handle;
                    let mut rows = m.expert_hidden_dim as u32;
                    let mut cols = m.expert_latent_dim as u32;
                    let mut per_slot = 0u32;
                    let mut relu2 = 1u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut c),
                        ptr_arg(&mut s),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked expert tables hold `num_experts` matrices; `topk_ids` are in `0..num_experts`.
                    unsafe { self.k.moe_mxfp4_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
                // w2: [expert_latent_dim, expert_hidden_dim]
                {
                    let mut c = w2_codes.handle;
                    let mut s = w2_scales.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.exp_mid.handle;
                    let mut out = self.scratch.exp_out.handle;
                    let mut rows = m.expert_latent_dim as u32;
                    let mut cols = m.expert_hidden_dim as u32;
                    let mut per_slot = 1u32;
                    let mut relu2 = 0u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut c),
                        ptr_arg(&mut s),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `exp_mid` has `top_k * expert_hidden_dim` and `exp_out` has `top_k * expert_latent_dim` f32s.
                    unsafe { self.k.moe_mxfp4_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
            }
            DevExperts::Bf16 { w1, w2 } => {
                {
                    let mut w = w1.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.latent.handle;
                    let mut out = self.scratch.exp_mid.handle;
                    let mut rows = m.expert_hidden_dim as u32;
                    let mut cols = m.expert_latent_dim as u32;
                    let mut per_slot = 0u32;
                    let mut relu2 = 1u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut w),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked BF16 expert table holds `num_experts` matrices.
                    unsafe { self.k.moe_bf16_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
                {
                    let mut w = w2.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.exp_mid.handle;
                    let mut out = self.scratch.exp_out.handle;
                    let mut rows = m.expert_latent_dim as u32;
                    let mut cols = m.expert_hidden_dim as u32;
                    let mut per_slot = 1u32;
                    let mut relu2 = 0u32;
                    let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
                    let mut args = [
                        ptr_arg(&mut w),
                        ptr_arg(&mut ids),
                        ptr_arg(&mut x),
                        ptr_arg(&mut out),
                        u32_arg(&mut rows),
                        u32_arg(&mut cols),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked BF16 expert table holds `num_experts` matrices.
                    unsafe { self.k.moe_bf16_matvec.launch((rows.div_ceil(4), top_k, 1), (128, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }
            }
        }

        // Weighted sum across `top_k` slots + latent RMSNorm.
        {
            let mut so = self.scratch.exp_out.handle;
            let mut ws = self.scratch.topk_weights.handle;
            let mut nw = moe.latent_norm.handle;
            let mut out = self.scratch.routed_latent.handle;
            let mut tk = top_k;
            let mut ld = m.expert_latent_dim as u32;
            let mut eps = self.cfg.norm_eps;
            let mut args = [
                ptr_arg(&mut so),
                ptr_arg(&mut ws),
                ptr_arg(&mut nw),
                ptr_arg(&mut out),
                u32_arg(&mut tk),
                u32_arg(&mut ld),
                f32_arg(&mut eps),
            ];
            // SAFETY: `exp_out[top_k, latent_dim]`, `topk_weights[top_k]`, `latent_norm[latent_dim]`, `routed_latent[latent_dim]`.
            unsafe { self.k.moe_reduce_rmsnorm.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        self.launch_matvec_bf16(
            &moe.up_proj,
            &self.scratch.routed_latent,
            &self.scratch.extra_update,
            d,
            m.expert_latent_dim,
            false,
        )?;
        self.launch_wide_write(&self.scratch.update, Some(&self.scratch.extra_update), &moe.ffn_conn)
    }

    fn enqueue_step(&mut self, token: u32, want_logits: bool) -> Result<(), ModelError> {
        if (token as usize) >= self.cfg.vocab_size {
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
        let d = self.cfg.dim as u32;
        let ns = self.cfg.wide_residual.num_residuals as u32;

        // Embed + broadcast across streams.
        {
            let mut tbl = self.tok_embeddings.handle;
            let mut st = self.scratch.streams.handle;
            let mut tid = token;
            let mut n_s = ns;
            let mut dim = d;
            let mut args =
                [ptr_arg(&mut tbl), ptr_arg(&mut st), u32_arg(&mut tid), u32_arg(&mut n_s), u32_arg(&mut dim)];
            // SAFETY: `token < vocab_size` was checked above; `streams` has `num_residuals * dim` f32s.
            unsafe { self.k.embed_broadcast.launch((d.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                .map_err(hip_err)?;
        }

        for blk in &self.blocks {
            match blk {
                DevBlock::GdpOnly { gdp, gdp_slot } => {
                    self.run_gdp(gdp, *gdp_slot)?;
                }
                DevBlock::DsaOnly { dsa, dsa_slot } => {
                    self.run_dsa(dsa, *dsa_slot, pos)?;
                }
                DevBlock::DenseFfn { ffn } => {
                    self.run_dense_ffn(ffn)?;
                }
                DevBlock::GdpMoe { gdp, gdp_slot, moe } => {
                    self.launch_wide_read_norm(
                        &moe.shortcut_read_logit,
                        &moe.shortcut_norm,
                        &self.scratch.shortcut_in,
                    )?;
                    self.run_gdp(gdp, *gdp_slot)?;
                    self.run_moe(moe)?;
                }
                DevBlock::DsaMoe { dsa, dsa_slot, moe } => {
                    self.launch_wide_read_norm(
                        &moe.shortcut_read_logit,
                        &moe.shortcut_norm,
                        &self.scratch.shortcut_in,
                    )?;
                    self.run_dsa(dsa, *dsa_slot, pos)?;
                    self.run_moe(moe)?;
                }
            }
        }

        self.pos += 1;
        if want_logits {
            self.launch_wide_read_norm(&self.wide_readout, &self.final_norm, &self.scratch.final_h)?;
            self.launch_matvec_bf16(
                &self.output_weight,
                &self.scratch.final_h,
                &self.scratch.logits,
                self.cfg.vocab_size,
                self.cfg.dim,
                false,
            )?;
        }
        Ok(())
    }

    /// Runs one decode step and returns only the greedy argmax token ID (4-byte D2H copy instead
    /// of copying all `vocab_size * 4` logit bytes to the host).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32, ModelError> {
        self.enqueue_step(token, true)?;
        let mut lg = self.scratch.logits.handle;
        let mut out = self.scratch.argmax_tok.handle;
        let mut vs = self.cfg.vocab_size as u32;
        let mut args = [ptr_arg(&mut lg), ptr_arg(&mut out), u32_arg(&mut vs)];
        // SAFETY: `logits` has `vocab_size` f32s and `argmax_tok` holds 1 u32.
        unsafe { self.k.argmax.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        let mut bytes = [0u8; 4];
        self.dev.download(&self.scratch.argmax_tok, &mut bytes).map_err(core_err)?;
        Ok(u32::from_le_bytes(bytes))
    }
}

impl NemoChonkOps for HipNemoChonkOps<'_, '_> {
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
        for st in &self.gdp_states {
            let _ = st.reset(self.dev);
        }
        for c in &self.dsa_caches {
            let _ = c.reset(self.dev);
        }
        let _ = self.dev.synchronize();
    }

    fn step_token_inner(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        self.enqueue_step(token, want_logits)?;
        if !want_logits {
            return Ok(None);
        }
        let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
        self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
        let logits: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
    }
}

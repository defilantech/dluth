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
const MAX_GPU_BATCH: usize = 32;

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

impl DevExperts {
    fn upload(dev: &HipDevice, w: &Weights, p: &str, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        let m = &cfg.moe;
        match cfg.weight_format {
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

                let mut w1c = Vec::with_capacity(m.num_experts);
                let mut w1s = Vec::with_capacity(m.num_experts);
                let mut w2c = Vec::with_capacity(m.num_experts);
                let mut w2s = Vec::with_capacity(m.num_experts);
                for e in 0..m.num_experts {
                    let ep = format!("{p}.experts.{e}");
                    w1c.push(w.bytes(&format!("{ep}.w1.weight"))?);
                    w1s.push(w.bytes(&format!("{ep}.w1.weight_scale"))?);
                    w2c.push(w.bytes(&format!("{ep}.w2.weight"))?);
                    w2s.push(w.bytes(&format!("{ep}.w2.weight_scale"))?);
                }
                dev.upload_staged_slices(&w1_codes, &w1c).map_err(core_err)?;
                dev.upload_staged_slices(&w1_scales, &w1s).map_err(core_err)?;
                dev.upload_staged_slices(&w2_codes, &w2c).map_err(core_err)?;
                dev.upload_staged_slices(&w2_scales, &w2s).map_err(core_err)?;
                Ok(DevExperts::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales })
            }
            NemoChonkWeightFormat::Bf16 => {
                let w1_stride = m.expert_hidden_dim * m.expert_latent_dim * 2;
                let w2_stride = m.expert_latent_dim * m.expert_hidden_dim * 2;
                let w1 = dev.alloc(m.num_experts * w1_stride).map_err(core_err)?;
                let w2 = dev.alloc(m.num_experts * w2_stride).map_err(core_err)?;
                let mut w1s = Vec::with_capacity(m.num_experts);
                let mut w2s = Vec::with_capacity(m.num_experts);
                for e in 0..m.num_experts {
                    let ep = format!("{p}.experts.{e}");
                    w1s.push(w.bytes(&format!("{ep}.w1.weight"))?);
                    w2s.push(w.bytes(&format!("{ep}.w2.weight"))?);
                }
                dev.upload_staged_slices(&w1, &w1s).map_err(core_err)?;
                dev.upload_staged_slices(&w2, &w2s).map_err(core_err)?;
                Ok(DevExperts::Bf16 { w1, w2 })
            }
        }
    }
}

impl MoeDevWeights {
    fn upload(dev: &HipDevice, w: &Weights, p: &str, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        let experts = DevExperts::upload(dev, w, p, cfg)?;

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

    fn copy_from(&self, dev: &HipDevice, src: &Self) -> Result<(), ModelError> {
        dev.copy_dto_d(&self.q_conv, 0, &src.q_conv, 0, src.q_conv.bytes).map_err(core_err)?;
        dev.copy_dto_d(&self.k_conv, 0, &src.k_conv, 0, src.k_conv.bytes).map_err(core_err)?;
        dev.copy_dto_d(&self.v_conv, 0, &src.v_conv, 0, src.v_conv.bytes).map_err(core_err)?;
        dev.copy_dto_d(&self.recurrent, 0, &src.recurrent, 0, src.recurrent.bytes).map_err(core_err)?;
        Ok(())
    }
}

struct MtpLayerDev {
    attn_norm: Buffer,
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
    ffn_norm: Buffer,
    shortcut_norm: Buffer,
    gate: Buffer,
    router_biases: Buffer,
    down_proj: Buffer,
    latent_norm: Buffer,
    up_proj: Buffer,
    shared_w1: Buffer,
    shared_w2: Buffer,
    experts: DevExperts,
}

impl MtpLayerDev {
    fn upload(dev: &HipDevice, w: &Weights, p: &str, cfg: &NemoChonkConfig) -> Result<Self, ModelError> {
        let experts = DevExperts::upload(dev, w, p, cfg)?;

        Ok(Self {
            attn_norm: upload_f32_tensor(dev, w, &format!("{p}.attention_norm.weight"))?,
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
            ffn_norm: upload_f32_tensor(dev, w, &format!("{p}.ffn_norm.weight"))?,
            shortcut_norm: upload_f32_tensor(dev, w, &format!("{p}.shortcut_moe_pre_norm.weight"))?,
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

struct MtpDev {
    norm_e: Buffer,
    norm_h: Buffer,
    linear: Buffer,
    final_norm: Buffer,
    layers: Vec<MtpLayerDev>,
    caches: Vec<DevDsaCache>,
    // Persistent target hidden states for MTP sync & rollback.
    last_target_hidden: Buffer,
    prev_target_hidden_verify: Buffer,
    verify_hiddens: Buffer,
    // Scratch buffers for batched MTP execution & multi-step drafting.
    concat: Buffer,
    residual: Buffer,
    prev_h_batch: Buffer,
    next_h_a: Buffer,
    next_h_b: Buffer,
    draft_toks: Buffer,
    // GDP snapshots for speculative verification rollback (`depth` snapshots x `num_gdp_layers`).
    gdp_snapshots: Vec<Vec<DevGdpState>>,
}

impl MtpDev {
    fn upload(
        dev: &HipDevice,
        w: &Weights,
        cfg: &NemoChonkConfig,
        max_seq: usize,
        num_gdp: usize,
    ) -> Result<Option<Self>, ModelError> {
        let Some(mtp) = cfg.mtp else {
            return Ok(None);
        };
        let d = cfg.dim;
        let max_verify = (mtp.depth + 1).min(MAX_GPU_BATCH);
        let mut layers = Vec::with_capacity(mtp.n_layers);
        let mut caches = Vec::with_capacity(mtp.n_layers);
        for i in 0..mtp.n_layers {
            layers.push(MtpLayerDev::upload(dev, w, &format!("mtp_layers.{i}"), cfg)?);
            caches.push(DevDsaCache::new(dev, max_seq, cfg.attn_kv_dim(), mtp.dsa.head_dim)?);
        }
        let mut gdp_snapshots = Vec::with_capacity(mtp.depth);
        for _ in 0..mtp.depth {
            let mut snap = Vec::with_capacity(num_gdp);
            for _ in 0..num_gdp {
                snap.push(DevGdpState::new(dev, cfg)?);
            }
            gdp_snapshots.push(snap);
        }
        let norm_e = upload_f32_tensor(dev, w, "mtp_norm_e.weight")?;
        let norm_h = upload_f32_tensor(dev, w, "mtp_norm_h.weight")?;
        let linear = upload_bytes(dev, w.bytes("mtp_linear.weight")?)?;
        let final_norm = upload_f32_tensor(dev, w, "mtp_norm.weight")?;
        w.advise_dontneed_all();

        Ok(Some(Self {
            norm_e,
            norm_h,
            linear,
            final_norm,
            layers,
            caches,
            last_target_hidden: alloc_zero_f32(dev, d)?,
            prev_target_hidden_verify: alloc_zero_f32(dev, d)?,
            verify_hiddens: alloc_zero_f32(dev, max_verify * d)?,
            concat: alloc_zero_f32(dev, MAX_GPU_BATCH * 2 * d)?,
            residual: alloc_zero_f32(dev, MAX_GPU_BATCH * d)?,
            prev_h_batch: alloc_zero_f32(dev, MAX_GPU_BATCH * d)?,
            next_h_a: alloc_zero_f32(dev, d)?,
            next_h_b: alloc_zero_f32(dev, d)?,
            draft_toks: alloc_zero_f32(dev, mtp.depth + 2)?,
            gdp_snapshots,
        }))
    }

    fn reset(&mut self, dev: &HipDevice) -> Result<(), ModelError> {
        dev.zero_async(&self.last_target_hidden).map_err(core_err)?;
        for c in &self.caches {
            c.reset(dev)?;
        }
        Ok(())
    }
}

struct PendingVerifyDev {
    start_pos: usize,
    tokens: Vec<u32>,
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
    token_ids: Buffer,
    img_slot_ids: Buffer,
    mixed_img_embeds: Buffer,
    flat_embeds: Buffer,
    streams: Buffer,
    attn_in: Buffer,
    shortcut_in: Buffer,
    ffn_in: Buffer,
    update: Buffer,
    extra_update: Buffer,
    // GDP scratch (batched to MAX_GPU_BATCH)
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
    // DSA scratch (batched to MAX_GPU_BATCH)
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
    // FFN / MoE scratch (batched to MAX_GPU_BATCH)
    dense_mid: Buffer,
    shared_mid: Buffer,
    router_logits: Buffer,
    topk_ids: Buffer,
    topk_weights: Buffer,
    latent: Buffer,
    exp_mid: Buffer,
    exp_out: Buffer,
    routed_latent: Buffer,
    // Logits & greedy tokens
    final_h: Buffer,
    logits: Buffer,
    logits_verify: Buffer,
    argmax_tok: Buffer,
}

impl Scratch {
    fn new(dev: &HipDevice, cfg: &NemoChonkConfig, max_seq: usize) -> Result<Self, ModelError> {
        let b = MAX_GPU_BATCH;
        let max_verify = cfg.mtp.map_or(1, |m| m.depth + 1).min(b);
        let d = cfg.dim;
        let g = &cfg.gdp;
        let m = &cfg.moe;
        let top_k = m.num_experts_per_tok;
        let idx_q_dim = cfg.dsa.q_dim().max(cfg.mtp.map_or(0, |mt| mt.dsa.q_dim()));
        let idx_hd = cfg.dsa.head_dim.max(cfg.mtp.map_or(0, |mt| mt.dsa.head_dim));
        let idx_nh = cfg.dsa.n_heads.max(cfg.mtp.map_or(0, |mt| mt.dsa.n_heads));
        let topk_cap = cfg.dsa.topk.max(cfg.mtp.map_or(0, |mt| mt.dsa.topk)).min(max_seq).max(1);
        Ok(Self {
            token_ids: alloc_zero_f32(dev, b)?,
            img_slot_ids: alloc_zero_f32(dev, b)?,
            mixed_img_embeds: alloc_zero_f32(dev, b * d)?,
            flat_embeds: alloc_zero_f32(dev, b * d)?,
            streams: alloc_zero_f32(dev, b * cfg.wide_residual.num_residuals * d)?,
            attn_in: alloc_zero_f32(dev, b * d)?,
            shortcut_in: alloc_zero_f32(dev, b * d)?,
            ffn_in: alloc_zero_f32(dev, b * d)?,
            update: alloc_zero_f32(dev, b * d)?,
            extra_update: alloc_zero_f32(dev, b * d)?,
            gdp_q_raw: alloc_zero_f32(dev, b * g.q_dim())?,
            gdp_k_raw: alloc_zero_f32(dev, b * g.k_dim())?,
            gdp_v_raw: alloc_zero_f32(dev, b * g.v_dim())?,
            gdp_q: alloc_zero_f32(dev, g.q_dim())?,
            gdp_k: alloc_zero_f32(dev, g.k_dim())?,
            gdp_v: alloc_zero_f32(dev, g.v_dim())?,
            gdp_gate: alloc_zero_f32(dev, b * g.o_dim())?,
            gdp_decay: alloc_zero_f32(dev, b * g.n_v_heads)?,
            gdp_beta: alloc_zero_f32(dev, b * g.beta_dim())?,
            gdp_normed: alloc_zero_f32(dev, b * g.o_dim())?,
            dsa_q: alloc_zero_f32(dev, b * cfg.attn_q_dim())?,
            dsa_k: alloc_zero_f32(dev, b * cfg.attn_kv_dim())?,
            dsa_v: alloc_zero_f32(dev, b * cfg.attn_kv_dim())?,
            dsa_ctx: alloc_zero_f32(dev, b * cfg.attn_q_dim())?,
            dsa_q_in_ln: alloc_zero_f32(dev, b * d)?,
            dsa_idx_q: alloc_zero_f32(dev, b * idx_q_dim)?,
            dsa_idx_k_raw: alloc_zero_f32(dev, b * idx_hd)?,
            dsa_idx_k: alloc_zero_f32(dev, b * idx_hd)?,
            dsa_idx_w: alloc_zero_f32(dev, b * idx_nh)?,
            dsa_scores: alloc_zero_f32(dev, max_seq)?,
            dsa_selected: alloc_zero_f32(dev, topk_cap)?,
            dense_mid: alloc_zero_f32(dev, b * cfg.hidden_dim)?,
            shared_mid: alloc_zero_f32(dev, b * m.expert_hidden_dim)?,
            router_logits: alloc_zero_f32(dev, b * m.num_experts)?,
            topk_ids: alloc_zero_f32(dev, b * top_k)?,
            topk_weights: alloc_zero_f32(dev, b * top_k)?,
            latent: alloc_zero_f32(dev, b * m.expert_latent_dim)?,
            exp_mid: alloc_zero_f32(dev, b * top_k * m.expert_hidden_dim)?,
            exp_out: alloc_zero_f32(dev, b * top_k * m.expert_latent_dim)?,
            routed_latent: alloc_zero_f32(dev, b * m.expert_latent_dim)?,
            final_h: alloc_zero_f32(dev, b * d)?,
            logits: alloc_zero_f32(dev, cfg.vocab_size)?,
            logits_verify: alloc_zero_f32(dev, max_verify * cfg.vocab_size)?,
            argmax_tok: alloc_zero_f32(dev, max_verify)?,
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
    // Batched & MTP kernels
    embed_broadcast_batch: Kernel<'m>,
    wide_read_rmsnorm_batch: Kernel<'m>,
    wide_write_batch: Kernel<'m>,
    matmul_bf16: Kernel<'m>,
    layernorm_batch: Kernel<'m>,
    sigmoid_route_batch: Kernel<'m>,
    moe_mxfp4_matvec_batch: Kernel<'m>,
    moe_bf16_matvec_batch: Kernel<'m>,
    moe_reduce_rmsnorm_batch: Kernel<'m>,
    mtp_fuse_norm: Kernel<'m>,
    rmsnorm_batch: Kernel<'m>,
    add_inplace: Kernel<'m>,
    argmax_batch: Kernel<'m>,
    embed_mixed_batch: Kernel<'m>,
    mtp_fuse_norm_f32: Kernel<'m>,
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
            embed_broadcast_batch: module.kernel("nemochonk_embed_broadcast_bf16_batch").map_err(hip_err)?,
            wide_read_rmsnorm_batch: module.kernel("nemochonk_wide_read_rmsnorm_batch").map_err(hip_err)?,
            wide_write_batch: module.kernel("nemochonk_wide_write_batch").map_err(hip_err)?,
            matmul_bf16: module.kernel("nemochonk_matmul_bf16").map_err(hip_err)?,
            layernorm_batch: module.kernel("nemochonk_layernorm_batch").map_err(hip_err)?,
            sigmoid_route_batch: module.kernel("nemochonk_sigmoid_score_bias_route_batch").map_err(hip_err)?,
            moe_mxfp4_matvec_batch: module.kernel("nemochonk_moe_mxfp4_matvec_batch").map_err(hip_err)?,
            moe_bf16_matvec_batch: module.kernel("nemochonk_moe_bf16_matvec_batch").map_err(hip_err)?,
            moe_reduce_rmsnorm_batch: module.kernel("nemochonk_moe_reduce_rmsnorm_batch").map_err(hip_err)?,
            mtp_fuse_norm: module.kernel("nemochonk_mtp_fuse_norm").map_err(hip_err)?,
            rmsnorm_batch: module.kernel("nemochonk_rmsnorm_batch").map_err(hip_err)?,
            add_inplace: module.kernel("nemochonk_add_inplace").map_err(hip_err)?,
            argmax_batch: module.kernel("nemochonk_argmax_batch").map_err(hip_err)?,
            embed_mixed_batch: module.kernel("nemochonk_embed_mixed_batch").map_err(hip_err)?,
            mtp_fuse_norm_f32: module.kernel("nemochonk_mtp_fuse_norm_f32").map_err(hip_err)?,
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
    mtp: Option<MtpDev>,
    mtp_pos: usize,
    mtp_slot0_synced: Option<(usize, u32)>,
    pending_verify: Option<PendingVerifyDev>,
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
            if (i + 1) % 2 == 0 {
                weights.advise_dontneed_all();
            }
        }
        weights.advise_dontneed_all();

        let mtp = MtpDev::upload(dev, weights, &cfg, max_seq, gdp_states.len())?;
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
            mtp,
            mtp_pos: 0,
            mtp_slot0_synced: None,
            pending_verify: None,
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
        let need_final_h = want_logits || self.mtp.is_some();
        if need_final_h {
            self.launch_wide_read_norm(&self.wide_readout, &self.final_norm, &self.scratch.final_h)?;
            if let Some(mtp) = &self.mtp {
                self.dev
                    .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, 0, self.cfg.dim * 4)
                    .map_err(core_err)?;
            }
        }
        if want_logits {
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

    fn upload_u32s(&self, buf: &Buffer, vals: &[u32]) -> Result<(), ModelError> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.dev.upload(buf, &bytes).map_err(core_err)
    }

    fn upload_f32s(&self, buf: &Buffer, vals: &[f32]) -> Result<(), ModelError> {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.dev.upload(buf, &bytes).map_err(core_err)
    }

    fn launch_wide_read_norm_batch(
        &self,
        read_logit: &Buffer,
        norm_w: &Buffer,
        out: &Buffer,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut streams = self.scratch.streams.handle;
        let mut rl = read_logit.handle;
        let mut nw = norm_w.handle;
        let mut out_p = out.handle;
        let mut b = batch as u32;
        let mut ns = self.cfg.wide_residual.num_residuals as u32;
        let mut dim = self.cfg.dim as u32;
        let mut eps = self.cfg.norm_eps;
        let mut args = [
            ptr_arg(&mut streams),
            ptr_arg(&mut rl),
            ptr_arg(&mut nw),
            ptr_arg(&mut out_p),
            u32_arg(&mut b),
            u32_arg(&mut ns),
            u32_arg(&mut dim),
            f32_arg(&mut eps),
        ];
        // SAFETY: `streams[b, ns, dim]` and `out[b, dim]` were allocated for `MAX_GPU_BATCH >= batch`.
        unsafe { self.k.wide_read_rmsnorm_batch.launch((b, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_wide_write_batch(
        &self,
        update: &Buffer,
        extra: Option<&Buffer>,
        conn: &WideConnDev,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut streams = self.scratch.streams.handle;
        let mut upd = update.handle;
        let mut ext = extra.map_or(0u64, |b| b.handle);
        let mut wl = conn.write_logit.handle;
        let mut rl = conn.retention_logit.handle;
        let mut max_f = self.cfg.wide_residual.retention_max_forget;
        let mut b = batch as u32;
        let mut ns = self.cfg.wide_residual.num_residuals as u32;
        let mut dim = self.cfg.dim as u32;
        let mut args = [
            ptr_arg(&mut streams),
            ptr_arg(&mut upd),
            ptr_arg(&mut ext),
            ptr_arg(&mut wl),
            ptr_arg(&mut rl),
            f32_arg(&mut max_f),
            u32_arg(&mut b),
            u32_arg(&mut ns),
            u32_arg(&mut dim),
        ];
        // SAFETY: `streams[b, ns, dim]`, `update[b, dim]`, and optional `extra[b, dim]` fit `batch <= MAX_GPU_BATCH`.
        unsafe { self.k.wide_write_batch.launch((dim.div_ceil(256), b, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_matmul_bf16_ptr(
        &self,
        weight: &Buffer,
        x_ptr: u64,
        out_ptr: u64,
        rows: usize,
        cols: usize,
        batch: usize,
        relu2: bool,
    ) -> Result<(), ModelError> {
        if batch == 1 {
            let mut w_p = weight.handle;
            let mut x_p = x_ptr;
            let mut o_p = out_ptr;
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
            // SAFETY: caller guarantees `x_ptr[cols]` and `out_ptr[rows]` are valid inside live device buffers.
            return unsafe { self.k.matvec_bf16.launch((r.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }
                .map_err(hip_err);
        }
        let mut w_p = weight.handle;
        let mut x_p = x_ptr;
        let mut o_p = out_ptr;
        let mut r = rows as u32;
        let mut c = cols as u32;
        let mut b = batch as u32;
        let mut apply = u32::from(relu2);
        let mut clamp = self.cfg.squared_relu_tanh_clamp_scale;
        let mut args = [
            ptr_arg(&mut w_p),
            ptr_arg(&mut x_p),
            ptr_arg(&mut o_p),
            u32_arg(&mut r),
            u32_arg(&mut c),
            u32_arg(&mut b),
            u32_arg(&mut apply),
            f32_arg(&mut clamp),
        ];
        // SAFETY: `weight[rows, cols]` BF16, `x_ptr[batch, cols]` f32, `out_ptr[batch, rows]` f32.
        unsafe { self.k.matmul_bf16.launch((r.div_ceil(4), b.div_ceil(16), 1), (128, 1, 1), &mut args) }
            .map_err(hip_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_layernorm_batch(
        &self,
        x_ptr: u64,
        w: &Buffer,
        b_buf: &Buffer,
        out_ptr: u64,
        batch: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        let mut x_p = x_ptr;
        let mut w_p = w.handle;
        let mut b_p = b_buf.handle;
        let mut o_p = out_ptr;
        let mut nb = batch as u32;
        let mut d = dim as u32;
        let mut e = eps;
        let mut args = [
            ptr_arg(&mut x_p),
            ptr_arg(&mut w_p),
            ptr_arg(&mut b_p),
            ptr_arg(&mut o_p),
            u32_arg(&mut nb),
            u32_arg(&mut d),
            f32_arg(&mut e),
        ];
        // SAFETY: `x_ptr[batch, dim]`, `out_ptr[batch, dim]`, `w[dim]`, `b_buf[dim]` are valid device allocations.
        unsafe { self.k.layernorm_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_rmsnorm_batch_ptr(
        &self,
        x_ptr: u64,
        norm_w: &Buffer,
        out_ptr: u64,
        batch: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        let mut x_p = x_ptr;
        let mut nw = norm_w.handle;
        let mut o_p = out_ptr;
        let mut nb = batch as u32;
        let mut d = dim as u32;
        let mut e = eps;
        let mut args = [
            ptr_arg(&mut x_p),
            ptr_arg(&mut nw),
            ptr_arg(&mut o_p),
            u32_arg(&mut nb),
            u32_arg(&mut d),
            f32_arg(&mut e),
        ];
        // SAFETY: `x_ptr[batch, dim]`, `out_ptr[batch, dim]`, and `norm_w[dim]` are valid device allocations.
        unsafe { self.k.rmsnorm_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn launch_add_inplace_ptr(&self, dst: u64, a: u64, b: u64, n: usize) -> Result<(), ModelError> {
        let mut d_p = dst;
        let mut a_p = a;
        let mut b_p = b;
        let mut len = n as u32;
        let mut args = [ptr_arg(&mut d_p), ptr_arg(&mut a_p), ptr_arg(&mut b_p), u32_arg(&mut len)];
        // SAFETY: `dst`, `a`, and optional non-zero `b` each cover at least `n` f32 elements.
        unsafe { self.k.add_inplace.launch((len.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)
    }

    fn run_gdp_batch(
        &self,
        gdp: &GdpDevWeights,
        gdp_slot: usize,
        batch: usize,
        save_snapshots: bool,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let g = &self.cfg.gdp;
        let st = &self.gdp_states[gdp_slot];

        self.launch_wide_read_norm_batch(&gdp.conn.read_logit, &gdp.norm, &self.scratch.attn_in, batch)?;
        self.launch_matmul_bf16_ptr(
            &gdp.wq,
            self.scratch.attn_in.handle,
            self.scratch.gdp_q_raw.handle,
            g.q_dim(),
            d,
            batch,
            false,
        )?;
        self.launch_matmul_bf16_ptr(
            &gdp.wk,
            self.scratch.attn_in.handle,
            self.scratch.gdp_k_raw.handle,
            g.k_dim(),
            d,
            batch,
            false,
        )?;
        self.launch_matmul_bf16_ptr(
            &gdp.wv,
            self.scratch.attn_in.handle,
            self.scratch.gdp_v_raw.handle,
            g.v_dim(),
            d,
            batch,
            false,
        )?;
        self.launch_matmul_bf16_ptr(
            &gdp.wo_gate,
            self.scratch.attn_in.handle,
            self.scratch.gdp_gate.handle,
            g.o_dim(),
            d,
            batch,
            false,
        )?;
        self.launch_matmul_bf16_ptr(
            &gdp.w_decay,
            self.scratch.attn_in.handle,
            self.scratch.gdp_decay.handle,
            g.n_v_heads,
            d,
            batch,
            false,
        )?;
        self.launch_matmul_bf16_ptr(
            &gdp.w_beta,
            self.scratch.attn_in.handle,
            self.scratch.gdp_beta.handle,
            g.beta_dim(),
            d,
            batch,
            false,
        )?;

        for b in 0..batch {
            // Conv1d + SiLU on token `b`'s projected slice.
            for (hist, x_base, stride, w_conv, out_buf) in [
                (&st.q_conv, self.scratch.gdp_q_raw.handle, g.q_dim(), &gdp.q_conv, &self.scratch.gdp_q),
                (&st.k_conv, self.scratch.gdp_k_raw.handle, g.k_dim(), &gdp.k_conv, &self.scratch.gdp_k),
                (&st.v_conv, self.scratch.gdp_v_raw.handle, g.v_dim(), &gdp.v_conv, &self.scratch.gdp_v),
            ] {
                let mut h_p = hist.handle;
                let mut x_p = x_base + (b * stride * 4) as u64;
                let mut w_p = w_conv.handle;
                let mut o_p = out_buf.handle;
                let mut ch = stride as u32;
                let mut ksz = g.conv_kernel_size as u32;
                let mut args = [
                    ptr_arg(&mut h_p),
                    ptr_arg(&mut x_p),
                    ptr_arg(&mut w_p),
                    ptr_arg(&mut o_p),
                    u32_arg(&mut ch),
                    u32_arg(&mut ksz),
                ];
                // SAFETY: `x_base + b * stride * 4` lies inside the `[MAX_GPU_BATCH, stride]` scratch buffer.
                unsafe { self.k.gdp_conv1d_silu.launch((ch.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
                    .map_err(hip_err)?;
            }

            let mut rec = st.recurrent.handle;
            let mut q = self.scratch.gdp_q.handle;
            let mut k = self.scratch.gdp_k.handle;
            let mut v = self.scratch.gdp_v.handle;
            let mut gate = self.scratch.gdp_gate.handle + (b * g.o_dim() * 4) as u64;
            let mut decay = self.scratch.gdp_decay.handle + (b * g.n_v_heads * 4) as u64;
            let mut beta = self.scratch.gdp_beta.handle + (b * g.beta_dim() * 4) as u64;
            let mut a_log = gdp.a_log.handle;
            let mut dt_bias = gdp.dt_bias.handle;
            let mut o_norm = gdp.o_norm.handle;
            let mut normed = self.scratch.gdp_normed.handle + (b * g.o_dim() * 4) as u64;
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
            // SAFETY: all per-token offsets lie inside the `[MAX_GPU_BATCH, ...]` scratch buffers.
            unsafe { self.k.gdp_recurrent_norm.launch((hv, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;

            if save_snapshots && b + 1 < batch {
                if let Some(mtp) = &self.mtp {
                    mtp.gdp_snapshots[b][gdp_slot].copy_from(self.dev, st)?;
                }
            }
        }

        self.launch_matmul_bf16_ptr(
            &gdp.wo,
            self.scratch.gdp_normed.handle,
            self.scratch.update.handle,
            d,
            g.o_dim(),
            batch,
            false,
        )?;
        self.launch_wide_write_batch(&self.scratch.update, None, &gdp.conn, batch)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_dsa_core_batch(
        &self,
        attn_in_ptr: u64,
        wq: &Buffer,
        wk: &Buffer,
        wv: &Buffer,
        wo: &Buffer,
        q_input_norm_w: &Buffer,
        q_input_norm_b: &Buffer,
        k_norm_w: &Buffer,
        k_norm_b: &Buffer,
        idx_wq_b: &Buffer,
        idx_wk: &Buffer,
        idx_weights_proj: &Buffer,
        dcfg: &dluth_model::nemochonk::NemoChonkDsaConfig,
        cache: &DevDsaCache,
        start_pos: usize,
        batch: usize,
        out_ptr: u64,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let q_dim = self.cfg.attn_q_dim();
        let kv_dim = self.cfg.attn_kv_dim();

        self.launch_matmul_bf16_ptr(wq, attn_in_ptr, self.scratch.dsa_q.handle, q_dim, d, batch, false)?;
        self.launch_matmul_bf16_ptr(wk, attn_in_ptr, self.scratch.dsa_k.handle, kv_dim, d, batch, false)?;
        self.launch_matmul_bf16_ptr(wv, attn_in_ptr, self.scratch.dsa_v.handle, kv_dim, d, batch, false)?;

        let kv_byte_off = start_pos * kv_dim * 4;
        if dcfg.fp8_kv_cache && kv_dim.is_multiple_of(FP8_CACHE_GROUP) {
            self.launch_fp8_roundtrip_128(
                self.scratch.dsa_k.handle,
                cache.k.handle + kv_byte_off as u64,
                batch * kv_dim,
                0.0,
            )?;
            self.launch_fp8_roundtrip_128(
                self.scratch.dsa_v.handle,
                cache.v.handle + kv_byte_off as u64,
                batch * kv_dim,
                0.0,
            )?;
        } else {
            self.dev.copy_dto_d(&cache.k, kv_byte_off, &self.scratch.dsa_k, 0, batch * kv_dim * 4).map_err(core_err)?;
            self.dev.copy_dto_d(&cache.v, kv_byte_off, &self.scratch.dsa_v, 0, batch * kv_dim * 4).map_err(core_err)?;
        }

        // Indexer K projection + LayerNorm + cache write for all `batch` tokens.
        self.launch_matmul_bf16_ptr(
            idx_wk,
            attn_in_ptr,
            self.scratch.dsa_idx_k_raw.handle,
            dcfg.head_dim,
            d,
            batch,
            false,
        )?;
        self.launch_layernorm_batch(
            self.scratch.dsa_idx_k_raw.handle,
            k_norm_w,
            k_norm_b,
            self.scratch.dsa_idx_k.handle,
            batch,
            dcfg.head_dim,
            dcfg.norm_eps,
        )?;
        let idx_byte_off = start_pos * dcfg.head_dim * 4;
        if dcfg.fp8_indexer && dcfg.head_dim.is_multiple_of(FP8_CACHE_GROUP) {
            self.launch_fp8_roundtrip_128(
                self.scratch.dsa_idx_k.handle,
                cache.idx_k.handle + idx_byte_off as u64,
                batch * dcfg.head_dim,
                INDEXER_AMAX_FLOOR,
            )?;
        } else {
            self.dev
                .copy_dto_d(&cache.idx_k, idx_byte_off, &self.scratch.dsa_idx_k, 0, batch * dcfg.head_dim * 4)
                .map_err(core_err)?;
        }

        // Only compute indexer Q + weights if at least one position in the batch exceeds `topk`.
        let max_seq_len = start_pos + batch;
        if max_seq_len > dcfg.topk {
            self.launch_layernorm_batch(
                attn_in_ptr,
                q_input_norm_w,
                q_input_norm_b,
                self.scratch.dsa_q_in_ln.handle,
                batch,
                d,
                dcfg.norm_eps,
            )?;
            self.launch_matmul_bf16_ptr(
                idx_wq_b,
                self.scratch.dsa_q_in_ln.handle,
                self.scratch.dsa_idx_q.handle,
                dcfg.q_dim(),
                d,
                batch,
                false,
            )?;
            if dcfg.fp8_indexer && dcfg.head_dim.is_multiple_of(FP8_CACHE_GROUP) {
                self.launch_fp8_roundtrip_128(
                    self.scratch.dsa_idx_q.handle,
                    self.scratch.dsa_idx_q.handle,
                    batch * dcfg.q_dim(),
                    INDEXER_AMAX_FLOOR,
                )?;
            }
            self.launch_matmul_bf16_ptr(
                idx_weights_proj,
                attn_in_ptr,
                self.scratch.dsa_idx_w.handle,
                dcfg.n_heads,
                d,
                batch,
                false,
            )?;
        }

        for b in 0..batch {
            let seq_len = start_pos + b + 1;
            let n_sel = seq_len.min(dcfg.topk);
            if seq_len > dcfg.topk {
                let mut iq = self.scratch.dsa_idx_q.handle + (b * dcfg.q_dim() * 4) as u64;
                let mut iw = self.scratch.dsa_idx_w.handle + (b * dcfg.n_heads * 4) as u64;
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
                // SAFETY: per-token indexer slices lie inside `[MAX_GPU_BATCH, ...]` scratch buffers.
                unsafe { self.k.dsa_indexer_scores.launch((sl.div_ceil(4), 1, 1), (128, 1, 1), &mut args) }
                    .map_err(hip_err)?;
            }
            {
                let mut sc = self.scratch.dsa_scores.handle;
                let mut sel = self.scratch.dsa_selected.handle;
                let mut sl = seq_len as u32;
                let mut tk = dcfg.topk as u32;
                let mut args = [ptr_arg(&mut sc), ptr_arg(&mut sel), u32_arg(&mut sl), u32_arg(&mut tk)];
                // SAFETY: `dsa_selected` holds at least `min(seq_len, topk)` u32s.
                unsafe { self.k.dsa_select_topk.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
            }
            {
                let mut q = self.scratch.dsa_q.handle + (b * q_dim * 4) as u64;
                let mut kc = cache.k.handle;
                let mut vc = cache.v.handle;
                let mut sel = self.scratch.dsa_selected.handle;
                let mut out = self.scratch.dsa_ctx.handle + (b * q_dim * 4) as u64;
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
                // SAFETY: all selected indices lie in `0..seq_len <= max_seq` and per-token q/out slices fit scratch.
                unsafe { self.k.sparse_mqa.launch((nh, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
            }
        }

        self.launch_matmul_bf16_ptr(wo, self.scratch.dsa_ctx.handle, out_ptr, d, q_dim, batch, false)
    }

    fn run_dsa_batch(
        &self,
        dsa: &DsaDevWeights,
        dsa_slot: usize,
        start_pos: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        self.launch_wide_read_norm_batch(&dsa.conn.read_logit, &dsa.norm, &self.scratch.attn_in, batch)?;
        self.run_dsa_core_batch(
            self.scratch.attn_in.handle,
            &dsa.wq,
            &dsa.wk,
            &dsa.wv,
            &dsa.wo,
            &dsa.q_input_norm_w,
            &dsa.q_input_norm_b,
            &dsa.k_norm_w,
            &dsa.k_norm_b,
            &dsa.idx_wq_b,
            &dsa.idx_wk,
            &dsa.idx_weights_proj,
            &self.cfg.dsa,
            &self.dsa_caches[dsa_slot],
            start_pos,
            batch,
            self.scratch.update.handle,
        )?;
        self.launch_wide_write_batch(&self.scratch.update, None, &dsa.conn, batch)
    }

    fn run_dense_ffn_batch(&self, ffn: &DenseFfnDevWeights, batch: usize) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let h = self.cfg.hidden_dim;
        self.launch_wide_read_norm_batch(&ffn.conn.read_logit, &ffn.norm, &self.scratch.ffn_in, batch)?;
        self.launch_matmul_bf16_ptr(
            &ffn.w1,
            self.scratch.ffn_in.handle,
            self.scratch.dense_mid.handle,
            h,
            d,
            batch,
            true,
        )?;
        self.launch_matmul_bf16_ptr(
            &ffn.w2,
            self.scratch.dense_mid.handle,
            self.scratch.update.handle,
            d,
            h,
            batch,
            false,
        )?;
        self.launch_wide_write_batch(&self.scratch.update, None, &ffn.conn, batch)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_moe_core_batch(
        &self,
        ffn_in_ptr: u64,
        shortcut_in_ptr: u64,
        shared_w1: &Buffer,
        shared_w2: &Buffer,
        gate: &Buffer,
        router_biases: &Buffer,
        down_proj: &Buffer,
        latent_norm: &Buffer,
        up_proj: &Buffer,
        experts: &DevExperts,
        batch: usize,
        shared_out_ptr: u64,
        routed_out_ptr: u64,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;
        let m = &self.cfg.moe;
        let top_k = m.num_experts_per_tok as u32;
        let nb = batch as u32;

        self.launch_matmul_bf16_ptr(
            shared_w1,
            ffn_in_ptr,
            self.scratch.shared_mid.handle,
            m.expert_hidden_dim,
            d,
            batch,
            true,
        )?;
        self.launch_matmul_bf16_ptr(
            shared_w2,
            self.scratch.shared_mid.handle,
            shared_out_ptr,
            d,
            m.expert_hidden_dim,
            batch,
            false,
        )?;

        self.launch_matmul_bf16_ptr(
            gate,
            shortcut_in_ptr,
            self.scratch.router_logits.handle,
            m.num_experts,
            d,
            batch,
            false,
        )?;
        {
            let mut rl = self.scratch.router_logits.handle;
            let mut rb = router_biases.handle;
            let mut ids = self.scratch.topk_ids.handle;
            let mut ws = self.scratch.topk_weights.handle;
            let mut b = nb;
            let mut ne = m.num_experts as u32;
            let mut tk = top_k;
            let mut rs = m.routed_scale;
            let mut args = [
                ptr_arg(&mut rl),
                ptr_arg(&mut rb),
                ptr_arg(&mut ids),
                ptr_arg(&mut ws),
                u32_arg(&mut b),
                u32_arg(&mut ne),
                u32_arg(&mut tk),
                f32_arg(&mut rs),
            ];
            // SAFETY: router scratch buffers were allocated for `MAX_GPU_BATCH >= batch`.
            unsafe { self.k.sigmoid_route_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        self.launch_matmul_bf16_ptr(
            down_proj,
            shortcut_in_ptr,
            self.scratch.latent.handle,
            m.expert_latent_dim,
            d,
            batch,
            false,
        )?;

        match experts {
            DevExperts::Mxfp4 { w1_codes, w1_scales, w2_codes, w2_scales } => {
                {
                    let mut c = w1_codes.handle;
                    let mut s = w1_scales.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.latent.handle;
                    let mut out = self.scratch.exp_mid.handle;
                    let mut rows = m.expert_hidden_dim as u32;
                    let mut cols = m.expert_latent_dim as u32;
                    let mut tk = top_k;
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
                        u32_arg(&mut tk),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked expert tables cover `0..num_experts` and scratch buffers hold `batch * top_k`.
                    unsafe {
                        self.k.moe_mxfp4_matvec_batch.launch((rows.div_ceil(4), top_k, nb), (128, 1, 1), &mut args)
                    }
                    .map_err(hip_err)?;
                }
                {
                    let mut c = w2_codes.handle;
                    let mut s = w2_scales.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.exp_mid.handle;
                    let mut out = self.scratch.exp_out.handle;
                    let mut rows = m.expert_latent_dim as u32;
                    let mut cols = m.expert_hidden_dim as u32;
                    let mut tk = top_k;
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
                        u32_arg(&mut tk),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `exp_mid` and `exp_out` hold `batch * top_k` slots.
                    unsafe {
                        self.k.moe_mxfp4_matvec_batch.launch((rows.div_ceil(4), top_k, nb), (128, 1, 1), &mut args)
                    }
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
                    let mut tk = top_k;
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
                        u32_arg(&mut tk),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: stacked BF16 expert table covers `0..num_experts` and scratch holds `batch * top_k`.
                    unsafe {
                        self.k.moe_bf16_matvec_batch.launch((rows.div_ceil(4), top_k, nb), (128, 1, 1), &mut args)
                    }
                    .map_err(hip_err)?;
                }
                {
                    let mut w = w2.handle;
                    let mut ids = self.scratch.topk_ids.handle;
                    let mut x = self.scratch.exp_mid.handle;
                    let mut out = self.scratch.exp_out.handle;
                    let mut rows = m.expert_latent_dim as u32;
                    let mut cols = m.expert_hidden_dim as u32;
                    let mut tk = top_k;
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
                        u32_arg(&mut tk),
                        u32_arg(&mut per_slot),
                        u32_arg(&mut relu2),
                        f32_arg(&mut clamp),
                    ];
                    // SAFETY: `exp_mid` and `exp_out` hold `batch * top_k` slots.
                    unsafe {
                        self.k.moe_bf16_matvec_batch.launch((rows.div_ceil(4), top_k, nb), (128, 1, 1), &mut args)
                    }
                    .map_err(hip_err)?;
                }
            }
        }

        {
            let mut so = self.scratch.exp_out.handle;
            let mut ws = self.scratch.topk_weights.handle;
            let mut nw = latent_norm.handle;
            let mut out = self.scratch.routed_latent.handle;
            let mut b = nb;
            let mut tk = top_k;
            let mut ld = m.expert_latent_dim as u32;
            let mut eps = self.cfg.norm_eps;
            let mut args = [
                ptr_arg(&mut so),
                ptr_arg(&mut ws),
                ptr_arg(&mut nw),
                ptr_arg(&mut out),
                u32_arg(&mut b),
                u32_arg(&mut tk),
                u32_arg(&mut ld),
                f32_arg(&mut eps),
            ];
            // SAFETY: batched reduce buffers were allocated for `MAX_GPU_BATCH >= batch`.
            unsafe { self.k.moe_reduce_rmsnorm_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        self.launch_matmul_bf16_ptr(
            up_proj,
            self.scratch.routed_latent.handle,
            routed_out_ptr,
            d,
            m.expert_latent_dim,
            batch,
            false,
        )
    }

    fn run_moe_batch(&self, moe: &MoeDevWeights, batch: usize) -> Result<(), ModelError> {
        self.launch_wide_read_norm_batch(&moe.ffn_conn.read_logit, &moe.ffn_norm, &self.scratch.ffn_in, batch)?;
        self.run_moe_core_batch(
            self.scratch.ffn_in.handle,
            self.scratch.shortcut_in.handle,
            &moe.shared_w1,
            &moe.shared_w2,
            &moe.gate,
            &moe.router_biases,
            &moe.down_proj,
            &moe.latent_norm,
            &moe.up_proj,
            &moe.experts,
            batch,
            self.scratch.update.handle,
            self.scratch.extra_update.handle,
        )?;
        self.launch_wide_write_batch(&self.scratch.update, Some(&self.scratch.extra_update), &moe.ffn_conn, batch)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_batch(
        &self,
        mtp: &MtpDev,
        mtp_start_pos: usize,
        tokens_ptr: u64,
        prev_h_ptr: u64,
        batch: usize,
        out_h_ptr: u64,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        if self.cfg.mtp.is_none() {
            return Err(ModelError::Format("checkpoint has no MTP head".into()));
        }
        if mtp_start_pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "MTP batch ({} + {}) exceeds cache of {}",
                mtp_start_pos, batch, self.max_seq
            )));
        }
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let nb = batch as u32;

        // Fuse `[rmsnorm(emb[tok], norm_e), rmsnorm(prev_h, norm_h)]` -> `mtp.concat[batch, 2*d]`.
        {
            let mut emb = self.tok_embeddings.handle;
            let mut toks = tokens_ptr;
            let mut ph = prev_h_ptr;
            let mut ne = mtp.norm_e.handle;
            let mut nh = mtp.norm_h.handle;
            let mut out = mtp.concat.handle;
            let mut b = nb;
            let mut dim = d as u32;
            let mut e = eps;
            let mut args = [
                ptr_arg(&mut emb),
                ptr_arg(&mut toks),
                ptr_arg(&mut ph),
                ptr_arg(&mut ne),
                ptr_arg(&mut nh),
                ptr_arg(&mut out),
                u32_arg(&mut b),
                u32_arg(&mut dim),
                f32_arg(&mut e),
            ];
            // SAFETY: `tokens_ptr[batch]`, `prev_h_ptr[batch, dim]`, and `mtp.concat[batch, 2*dim]` are valid.
            unsafe { self.k.mtp_fuse_norm.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }

        // `mtp.residual[batch, d] = mtp_linear @ mtp.concat`.
        self.enqueue_mtp_after_fuse(mtp, mtp_start_pos, batch, out_h_ptr, want_last_logits)
    }

    #[allow(clippy::too_many_arguments)]
    fn enqueue_mtp_batch_f32(
        &self,
        mtp: &MtpDev,
        mtp_start_pos: usize,
        flat_embeds_ptr: u64,
        prev_h_ptr: u64,
        batch: usize,
        out_h_ptr: u64,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        if mtp_start_pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "MTP batch ({} + {}) exceeds cache of {}",
                mtp_start_pos, batch, self.max_seq
            )));
        }
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        let nb = batch as u32;
        {
            let mut fe = flat_embeds_ptr;
            let mut ph = prev_h_ptr;
            let mut ne = mtp.norm_e.handle;
            let mut nh = mtp.norm_h.handle;
            let mut out = mtp.concat.handle;
            let mut b = nb;
            let mut dim = d as u32;
            let mut e = eps;
            let mut args = [
                ptr_arg(&mut fe),
                ptr_arg(&mut ph),
                ptr_arg(&mut ne),
                ptr_arg(&mut nh),
                ptr_arg(&mut out),
                u32_arg(&mut b),
                u32_arg(&mut dim),
                f32_arg(&mut e),
            ];
            // SAFETY: `flat_embeds_ptr[batch, dim]`, `prev_h_ptr[batch, dim]`, and `mtp.concat[batch, 2*dim]` are valid.
            unsafe { self.k.mtp_fuse_norm_f32.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;
        }
        self.enqueue_mtp_after_fuse(mtp, mtp_start_pos, batch, out_h_ptr, want_last_logits)
    }

    fn enqueue_mtp_after_fuse(
        &self,
        mtp: &MtpDev,
        mtp_start_pos: usize,
        batch: usize,
        out_h_ptr: u64,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        let mtp_cfg = self.cfg.mtp.ok_or_else(|| ModelError::Format("checkpoint has no MTP head".into()))?;
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps;
        self.launch_matmul_bf16_ptr(&mtp.linear, mtp.concat.handle, mtp.residual.handle, d, 2 * d, batch, false)?;

        for (l_idx, layer) in mtp.layers.iter().enumerate() {
            self.launch_rmsnorm_batch_ptr(
                mtp.residual.handle,
                &layer.attn_norm,
                self.scratch.attn_in.handle,
                batch,
                d,
                eps,
            )?;
            self.launch_rmsnorm_batch_ptr(
                mtp.residual.handle,
                &layer.shortcut_norm,
                self.scratch.shortcut_in.handle,
                batch,
                d,
                eps,
            )?;

            self.run_dsa_core_batch(
                self.scratch.attn_in.handle,
                &layer.wq,
                &layer.wk,
                &layer.wv,
                &layer.wo,
                &layer.q_input_norm_w,
                &layer.q_input_norm_b,
                &layer.k_norm_w,
                &layer.k_norm_b,
                &layer.idx_wq_b,
                &layer.idx_wk,
                &layer.idx_weights_proj,
                &mtp_cfg.dsa,
                &mtp.caches[l_idx],
                mtp_start_pos,
                batch,
                self.scratch.update.handle,
            )?;
            self.launch_add_inplace_ptr(mtp.residual.handle, self.scratch.update.handle, 0, batch * d)?;

            self.launch_rmsnorm_batch_ptr(
                mtp.residual.handle,
                &layer.ffn_norm,
                self.scratch.ffn_in.handle,
                batch,
                d,
                eps,
            )?;
            self.run_moe_core_batch(
                self.scratch.ffn_in.handle,
                self.scratch.shortcut_in.handle,
                &layer.shared_w1,
                &layer.shared_w2,
                &layer.gate,
                &layer.router_biases,
                &layer.down_proj,
                &layer.latent_norm,
                &layer.up_proj,
                &layer.experts,
                batch,
                self.scratch.update.handle,
                self.scratch.extra_update.handle,
            )?;
            self.launch_add_inplace_ptr(
                mtp.residual.handle,
                self.scratch.update.handle,
                self.scratch.extra_update.handle,
                batch * d,
            )?;
        }

        if out_h_ptr != 0 {
            self.launch_rmsnorm_batch_ptr(mtp.residual.handle, &mtp.final_norm, out_h_ptr, batch, d, eps)?;
        }
        if want_last_logits {
            let last_h_ptr = out_h_ptr + ((batch - 1) * d * 4) as u64;
            self.launch_matmul_bf16_ptr(
                &self.output_weight,
                last_h_ptr,
                self.scratch.logits.handle,
                self.cfg.vocab_size,
                d,
                1,
                false,
            )?;
        }
        Ok(())
    }

    fn enqueue_target_batch(
        &mut self,
        tokens: &[u32],
        save_gdp_snapshots: bool,
        want_all_logits: bool,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        let batch = tokens.len();
        if batch == 0 || batch > MAX_GPU_BATCH {
            return Err(ModelError::Format(format!("target batch {batch} must be in 1..={MAX_GPU_BATCH}")));
        }
        for &tok in tokens {
            if (tok as usize) >= self.cfg.vocab_size {
                return Err(ModelError::Format(format!("token id {tok} out of range 0..{}", self.cfg.vocab_size)));
            }
        }
        if self.pos + batch > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds the cache of {}",
                self.pos + batch,
                self.max_seq
            )));
        }

        let start_pos = self.pos;
        let d = self.cfg.dim;
        self.upload_u32s(&self.scratch.token_ids, tokens)?;

        {
            let mut tbl = self.tok_embeddings.handle;
            let mut tids = self.scratch.token_ids.handle;
            let mut st = self.scratch.streams.handle;
            let mut nb = batch as u32;
            let mut ns = self.cfg.wide_residual.num_residuals as u32;
            let mut dim = d as u32;
            let mut args = [
                ptr_arg(&mut tbl),
                ptr_arg(&mut tids),
                ptr_arg(&mut st),
                u32_arg(&mut nb),
                u32_arg(&mut ns),
                u32_arg(&mut dim),
            ];
            // SAFETY: all token ids were checked `< vocab_size` and `streams` fits `MAX_GPU_BATCH`.
            unsafe { self.k.embed_broadcast_batch.launch((dim.div_ceil(256), nb, 1), (256, 1, 1), &mut args) }
                .map_err(hip_err)?;
        }

        self.enqueue_target_batch_from_streams(start_pos, batch, save_gdp_snapshots, want_all_logits, want_last_logits)
    }

    fn enqueue_target_batch_from_streams(
        &mut self,
        start_pos: usize,
        batch: usize,
        save_gdp_snapshots: bool,
        want_all_logits: bool,
        want_last_logits: bool,
    ) -> Result<(), ModelError> {
        let d = self.cfg.dim;

        for blk in &self.blocks {
            match blk {
                DevBlock::GdpOnly { gdp, gdp_slot } => {
                    self.run_gdp_batch(gdp, *gdp_slot, batch, save_gdp_snapshots)?;
                }
                DevBlock::DsaOnly { dsa, dsa_slot } => {
                    self.run_dsa_batch(dsa, *dsa_slot, start_pos, batch)?;
                }
                DevBlock::DenseFfn { ffn } => {
                    self.run_dense_ffn_batch(ffn, batch)?;
                }
                DevBlock::GdpMoe { gdp, gdp_slot, moe } => {
                    self.launch_wide_read_norm_batch(
                        &moe.shortcut_read_logit,
                        &moe.shortcut_norm,
                        &self.scratch.shortcut_in,
                        batch,
                    )?;
                    self.run_gdp_batch(gdp, *gdp_slot, batch, save_gdp_snapshots)?;
                    self.run_moe_batch(moe, batch)?;
                }
                DevBlock::DsaMoe { dsa, dsa_slot, moe } => {
                    self.launch_wide_read_norm_batch(
                        &moe.shortcut_read_logit,
                        &moe.shortcut_norm,
                        &self.scratch.shortcut_in,
                        batch,
                    )?;
                    self.run_dsa_batch(dsa, *dsa_slot, start_pos, batch)?;
                    self.run_moe_batch(moe, batch)?;
                }
            }
        }

        self.pos += batch;
        let need_final_h = want_all_logits || want_last_logits || self.mtp.is_some();
        if need_final_h {
            self.launch_wide_read_norm_batch(&self.wide_readout, &self.final_norm, &self.scratch.final_h, batch)?;
        }
        if want_all_logits {
            self.launch_matmul_bf16_ptr(
                &self.output_weight,
                self.scratch.final_h.handle,
                self.scratch.logits_verify.handle,
                self.cfg.vocab_size,
                d,
                batch,
                false,
            )?;
        } else if want_last_logits {
            let last_h_ptr = self.scratch.final_h.handle + ((batch - 1) * d * 4) as u64;
            self.launch_matmul_bf16_ptr(
                &self.output_weight,
                last_h_ptr,
                self.scratch.logits.handle,
                self.cfg.vocab_size,
                d,
                1,
                false,
            )?;
        }
        Ok(())
    }

    fn step_greedy_target_only(&mut self, token: u32) -> Result<u32, ModelError> {
        self.pending_verify = None;
        self.mtp_slot0_synced = None;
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

    /// Runs one decode step and returns only the greedy argmax token ID (4-byte D2H copy instead
    /// of copying all `vocab_size * 4` logit bytes to the host).
    pub fn step_greedy(&mut self, token: u32) -> Result<u32, ModelError> {
        self.pending_verify = None;
        self.mtp_slot0_synced = None;
        if self.pos > 0 {
            if let Some(mtp) = &self.mtp {
                self.upload_u32s(&self.scratch.token_ids, &[token])?;
                self.enqueue_mtp_batch(
                    mtp,
                    self.mtp_pos,
                    self.scratch.token_ids.handle,
                    mtp.last_target_hidden.handle,
                    1,
                    0,
                    false,
                )?;
                self.mtp_pos += 1;
            }
        }
        self.step_greedy_target_only(token)
    }

    /// Runs a batched target verification pass over `tokens` (`1 + K`) and returns only the `1 + K`
    /// greedy argmax token IDs (4*(1+K) bytes D2H instead of transferring full FP32 logits).
    /// Must be followed by `commit_verified(accepted)`.
    pub fn verify_batch_greedy(&mut self, tokens: &[u32]) -> Result<Vec<u32>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_batch_greedy requires at least one token".into()));
        }
        let max_verify = self.cfg.mtp.map_or(1, |m| m.depth + 1).min(MAX_GPU_BATCH);
        if tokens.len() > max_verify {
            return Err(ModelError::Format(format!(
                "verify_batch_greedy length {} exceeds maximum {max_verify}",
                tokens.len()
            )));
        }
        let start_pos = self.pos;
        if let Some(mtp) = &self.mtp {
            self.dev
                .copy_dto_d(&mtp.prev_target_hidden_verify, 0, &mtp.last_target_hidden, 0, self.cfg.dim * 4)
                .map_err(core_err)?;
        }
        self.enqueue_target_batch(tokens, true, true, false)?;
        if let Some(mtp) = &self.mtp {
            self.dev
                .copy_dto_d(&mtp.verify_hiddens, 0, &self.scratch.final_h, 0, tokens.len() * self.cfg.dim * 4)
                .map_err(core_err)?;
        }
        self.pending_verify = Some(PendingVerifyDev { start_pos, tokens: tokens.to_vec() });

        let mut lg = self.scratch.logits_verify.handle;
        let mut out = self.scratch.argmax_tok.handle;
        let mut nb = tokens.len() as u32;
        let mut vs = self.cfg.vocab_size as u32;
        let mut args = [ptr_arg(&mut lg), ptr_arg(&mut out), u32_arg(&mut nb), u32_arg(&mut vs)];
        // SAFETY: `logits_verify[nb, vocab_size]` and `argmax_tok[nb]` cover `tokens.len() <= max_verify`.
        unsafe { self.k.argmax_batch.launch((nb, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;

        let mut bytes = vec![0u8; tokens.len() * 4];
        self.dev.download(&self.scratch.argmax_tok, &mut bytes).map_err(core_err)?;
        Ok(bytes.as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect())
    }

    /// Runs a batched prompt prefill and returns the greedy argmax of the final prompt token.
    pub fn prefill_greedy(&mut self, prompt: &[u32]) -> Result<u32, ModelError> {
        if prompt.is_empty() {
            return Err(ModelError::Format("prefill_greedy requires at least one token".into()));
        }
        self.pending_verify = None;
        let total = prompt.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + MAX_GPU_BATCH).min(total);
            let is_last = end == total;
            self.prefill_chunk_inner(&prompt[offset..end], is_last)?;
            offset = end;
        }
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

    /// Runs greedy MTP speculative decoding entirely on GPU (zero logit transfers to host).
    pub fn generate_greedy_speculative(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        eos: u32,
        guesses: usize,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<dluth_model::nemochonk::SpecStats, ModelError> {
        self.generate_greedy_speculative_mixed(prompt, None, max_new, eos, guesses, on_token)
    }

    /// Runs greedy MTP speculative decoding entirely on GPU from a text or mixed text+image prompt.
    pub fn generate_greedy_speculative_mixed(
        &mut self,
        prompt: &[u32],
        image: Option<(u32, &[f32])>,
        max_new: usize,
        eos: u32,
        guesses: usize,
        on_token: &mut dyn FnMut(u32),
    ) -> Result<dluth_model::nemochonk::SpecStats, ModelError> {
        let mut stats = dluth_model::nemochonk::SpecStats::default();
        if prompt.is_empty() {
            return Err(ModelError::Format("prompt must contain at least one token".into()));
        }
        if prompt.len() + max_new > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "prompt ({}) + max_new ({max_new}) exceeds the cache of {}",
                prompt.len(),
                self.max_seq
            )));
        }
        self.reset();
        if max_new == 0 {
            return Ok(stats);
        }

        let mut anchor = if let Some((image_token_id, image_embeds)) = image {
            let logits = self
                .prefill_mixed(prompt, image_token_id, image_embeds, true)?
                .ok_or_else(|| ModelError::Format("prefill_mixed returned no logits".into()))?;
            logits.iter().enumerate().max_by(|(_, a), (_, b)| a.total_cmp(b)).map(|(i, _)| i as u32).unwrap_or(eos)
        } else {
            self.prefill_greedy(prompt)?
        };
        on_token(anchor);
        stats.produced += 1;
        stats.sweeps += 1;
        if anchor == eos || stats.produced == max_new {
            return Ok(stats);
        }

        let use_mtp = guesses > 0 && self.has_mtp();
        if !use_mtp {
            while stats.produced < max_new {
                anchor = self.step_greedy_target_only(anchor)?;
                on_token(anchor);
                stats.produced += 1;
                stats.sweeps += 1;
                if anchor == eos {
                    break;
                }
            }
            return Ok(stats);
        }

        let depth = guesses.min(self.mtp_depth());
        while stats.produced < max_new {
            let remaining = max_new - stats.produced;
            let want = depth.min(remaining.saturating_sub(1));
            if want == 0 {
                anchor = self.step_greedy(anchor)?;
                on_token(anchor);
                stats.produced += 1;
                stats.sweeps += 1;
                break;
            }
            let (drafts, _) = self.draft_mtp(anchor, want, false)?;
            if drafts.is_empty() {
                anchor = self.step_greedy(anchor)?;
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
            let verified = self.verify_batch_greedy(&verify_tokens)?;
            stats.sweeps += 1;
            stats.drafted += drafts.len();

            let mut accepted = 0usize;
            for (j, &d) in drafts.iter().enumerate() {
                if verified[j] == d {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let bonus = verified[accepted];
            stats.accepted += accepted;
            self.commit_verified(accepted)?;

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

    fn prefill_chunk_inner(&mut self, chunk: &[u32], want_last_logits: bool) -> Result<(), ModelError> {
        let b = chunk.len();
        let d = self.cfg.dim;
        let start_pos = self.pos;
        if b == 1 {
            if start_pos > 0 {
                if let Some(mtp) = &self.mtp {
                    self.upload_u32s(&self.scratch.token_ids, chunk)?;
                    self.enqueue_mtp_batch(
                        mtp,
                        self.mtp_pos,
                        self.scratch.token_ids.handle,
                        mtp.last_target_hidden.handle,
                        1,
                        0,
                        false,
                    )?;
                    self.mtp_pos += 1;
                }
            }
            return self.enqueue_step(chunk[0], want_last_logits);
        }

        // Save previous `last_target_hidden` before target overwrites `final_h` when `start_pos > 0`.
        if let Some(mtp) = &self.mtp {
            if start_pos > 0 {
                self.dev.copy_dto_d(&mtp.prev_h_batch, 0, &mtp.last_target_hidden, 0, d * 4).map_err(core_err)?;
            }
        }

        self.enqueue_target_batch(chunk, false, false, want_last_logits)?;

        if let Some(mtp) = &self.mtp {
            if start_pos == 0 {
                let count = b - 1;
                if count > 0 {
                    self.dev
                        .copy_dto_d(&mtp.prev_h_batch, 0, &self.scratch.final_h, 0, count * d * 4)
                        .map_err(core_err)?;
                    self.dev
                        .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, (b - 1) * d * 4, d * 4)
                        .map_err(core_err)?;
                    self.enqueue_mtp_batch(
                        mtp,
                        self.mtp_pos,
                        self.scratch.token_ids.handle + 4,
                        mtp.prev_h_batch.handle,
                        count,
                        0,
                        false,
                    )?;
                    self.mtp_pos += count;
                }
            } else {
                self.dev
                    .copy_dto_d(&mtp.prev_h_batch, d * 4, &self.scratch.final_h, 0, (b - 1) * d * 4)
                    .map_err(core_err)?;
                self.dev
                    .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, (b - 1) * d * 4, d * 4)
                    .map_err(core_err)?;
                self.enqueue_mtp_batch(
                    mtp,
                    self.mtp_pos,
                    self.scratch.token_ids.handle,
                    mtp.prev_h_batch.handle,
                    b,
                    0,
                    false,
                )?;
                self.mtp_pos += b;
            }
        }
        Ok(())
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
        self.mtp_pos = 0;
        self.mtp_slot0_synced = None;
        self.pending_verify = None;
        for st in &self.gdp_states {
            let _ = st.reset(self.dev);
        }
        for c in &self.dsa_caches {
            let _ = c.reset(self.dev);
        }
        if let Some(mtp) = &mut self.mtp {
            let _ = mtp.reset(self.dev);
        }
        let _ = self.dev.synchronize();
    }

    fn step_token_inner(&mut self, token: u32, want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        self.pending_verify = None;
        self.mtp_slot0_synced = None;
        if self.pos > 0 {
            if let Some(mtp) = &self.mtp {
                self.upload_u32s(&self.scratch.token_ids, &[token])?;
                self.enqueue_mtp_batch(
                    mtp,
                    self.mtp_pos,
                    self.scratch.token_ids.handle,
                    mtp.last_target_hidden.handle,
                    1,
                    0,
                    false,
                )?;
                self.mtp_pos += 1;
            }
        }
        self.enqueue_step(token, want_logits)?;
        if !want_logits {
            return Ok(None);
        }
        let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
        self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
        let logits: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
    }

    fn prefill_batch(&mut self, tokens: &[u32], want_last_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("prefill_batch requires at least one token".into()));
        }
        self.pending_verify = None;
        let total = tokens.len();
        let mut offset = 0usize;
        while offset < total {
            let end = (offset + MAX_GPU_BATCH).min(total);
            let is_last = end == total;
            self.prefill_chunk_inner(&tokens[offset..end], is_last && want_last_logits)?;
            offset = end;
        }
        if !want_last_logits {
            return Ok(None);
        }
        let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
        self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
        let logits: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
    }

    fn step_embed_inner(&mut self, embed: &[f32], want_logits: bool) -> Result<Option<Vec<f32>>, ModelError> {
        let d = self.cfg.dim;
        if embed.len() != d {
            return Err(ModelError::Format(format!("embed length {} != dim {d}", embed.len())));
        }
        self.prefill_mixed(&[0], 0, embed, want_logits)
    }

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
        let d = self.cfg.dim;
        let n_img = tokens.iter().filter(|&&t| t == image_token_id).count();
        if image_embeds.len() != n_img * d {
            return Err(ModelError::Format(format!(
                "prefill_mixed: {n_img} image tokens require {} floats, got {}",
                n_img * d,
                image_embeds.len()
            )));
        }
        if self.pos + tokens.len() > self.max_seq {
            return Err(ModelError::Capacity(format!(
                "sequence length {} exceeds the cache of {}",
                self.pos + tokens.len(),
                self.max_seq
            )));
        }
        self.pending_verify = None;
        self.mtp_slot0_synced = None;

        let total = tokens.len();
        let mut offset = 0usize;
        let mut img_cursor = 0usize;
        while offset < total {
            let end = (offset + MAX_GPU_BATCH).min(total);
            let chunk = &tokens[offset..end];
            let b = chunk.len();
            let is_last = end == total;
            let start_pos = self.pos;

            let mut slots = Vec::with_capacity(b);
            let mut chunk_imgs = Vec::new();
            let mut local_slot = 0u32;
            for &tok in chunk {
                if tok == image_token_id {
                    slots.push(local_slot);
                    local_slot += 1;
                    chunk_imgs.extend_from_slice(&image_embeds[img_cursor * d..(img_cursor + 1) * d]);
                    img_cursor += 1;
                } else {
                    if (tok as usize) >= self.cfg.vocab_size {
                        return Err(ModelError::Format(format!(
                            "token id {tok} out of range 0..{}",
                            self.cfg.vocab_size
                        )));
                    }
                    slots.push(u32::MAX);
                }
            }

            if local_slot == 0 {
                self.prefill_chunk_inner(chunk, is_last && want_last_logits)?;
            } else {
                if let Some(mtp) = &self.mtp {
                    if start_pos > 0 {
                        self.dev
                            .copy_dto_d(&mtp.prev_h_batch, 0, &mtp.last_target_hidden, 0, d * 4)
                            .map_err(core_err)?;
                    }
                }
                self.upload_u32s(&self.scratch.token_ids, chunk)?;
                self.upload_u32s(&self.scratch.img_slot_ids, &slots)?;
                self.upload_f32s(&self.scratch.mixed_img_embeds, &chunk_imgs)?;

                {
                    let mut tbl = self.tok_embeddings.handle;
                    let mut tids = self.scratch.token_ids.handle;
                    let mut sl = self.scratch.img_slot_ids.handle;
                    let mut ie = self.scratch.mixed_img_embeds.handle;
                    let mut st = self.scratch.streams.handle;
                    let mut fe = if self.mtp.is_some() { self.scratch.flat_embeds.handle } else { 0u64 };
                    let mut nb = b as u32;
                    let mut ns = self.cfg.wide_residual.num_residuals as u32;
                    let mut dim = d as u32;
                    let mut args = [
                        ptr_arg(&mut tbl),
                        ptr_arg(&mut tids),
                        ptr_arg(&mut sl),
                        ptr_arg(&mut ie),
                        ptr_arg(&mut st),
                        ptr_arg(&mut fe),
                        u32_arg(&mut nb),
                        u32_arg(&mut ns),
                        u32_arg(&mut dim),
                    ];
                    // SAFETY: all text token ids < vocab_size, image slots < local_slot, and scratch holds `MAX_GPU_BATCH`.
                    unsafe { self.k.embed_mixed_batch.launch((dim.div_ceil(256), nb, 1), (256, 1, 1), &mut args) }
                        .map_err(hip_err)?;
                }

                self.enqueue_target_batch_from_streams(start_pos, b, false, false, is_last && want_last_logits)?;

                if let Some(mtp) = &self.mtp {
                    if start_pos == 0 {
                        let count = b.saturating_sub(1);
                        self.dev
                            .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, (b - 1) * d * 4, d * 4)
                            .map_err(core_err)?;
                        if count > 0 {
                            self.dev
                                .copy_dto_d(&mtp.prev_h_batch, 0, &self.scratch.final_h, 0, count * d * 4)
                                .map_err(core_err)?;
                            self.enqueue_mtp_batch_f32(
                                mtp,
                                self.mtp_pos,
                                self.scratch.flat_embeds.handle + (d * 4) as u64,
                                mtp.prev_h_batch.handle,
                                count,
                                0,
                                false,
                            )?;
                            self.mtp_pos += count;
                        }
                    } else {
                        if b > 1 {
                            self.dev
                                .copy_dto_d(&mtp.prev_h_batch, d * 4, &self.scratch.final_h, 0, (b - 1) * d * 4)
                                .map_err(core_err)?;
                        }
                        self.dev
                            .copy_dto_d(&mtp.last_target_hidden, 0, &self.scratch.final_h, (b - 1) * d * 4, d * 4)
                            .map_err(core_err)?;
                        self.enqueue_mtp_batch_f32(
                            mtp,
                            self.mtp_pos,
                            self.scratch.flat_embeds.handle,
                            mtp.prev_h_batch.handle,
                            b,
                            0,
                            false,
                        )?;
                        self.mtp_pos += b;
                    }
                }
            }
            offset = end;
        }

        if !want_last_logits {
            return Ok(None);
        }
        let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
        self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
        let logits: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
        Ok(Some(logits))
    }

    fn draft_mtp(
        &mut self,
        anchor_token: u32,
        num_drafts: usize,
        return_logits: bool,
    ) -> Result<(Vec<u32>, Vec<Vec<f32>>), ModelError> {
        let Some(mtp_cfg) = self.cfg.mtp else {
            return Ok((Vec::new(), Vec::new()));
        };
        if num_drafts == 0 || self.pos == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let Some(mtp) = &self.mtp else {
            return Ok((Vec::new(), Vec::new()));
        };
        let base_mtp_pos = self.mtp_pos;
        let room_target = self.max_seq.saturating_sub(self.pos + 1);
        let room_mtp = self.max_seq.saturating_sub(base_mtp_pos);
        let steps = num_drafts.min(mtp_cfg.depth).min(room_target).min(room_mtp);
        if steps == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        // Write `anchor_token` into `mtp.draft_toks[0]`; each step `d` reads `draft_toks[d]` and
        // writes its argmax into `draft_toks[d + 1]` with zero host sync between steps!
        self.upload_u32s(&mtp.draft_toks, &[anchor_token])?;
        let mut all_logits = if return_logits { Vec::with_capacity(steps) } else { Vec::new() };

        for d in 0..steps {
            let in_tok_ptr = mtp.draft_toks.handle + (d * 4) as u64;
            let out_tok_ptr = mtp.draft_toks.handle + ((d + 1) * 4) as u64;
            let (in_h_ptr, out_h_ptr) = if d == 0 {
                (mtp.last_target_hidden.handle, mtp.next_h_a.handle)
            } else if d % 2 == 1 {
                (mtp.next_h_a.handle, mtp.next_h_b.handle)
            } else {
                (mtp.next_h_b.handle, mtp.next_h_a.handle)
            };
            self.enqueue_mtp_batch(mtp, base_mtp_pos + d, in_tok_ptr, in_h_ptr, 1, out_h_ptr, true)?;

            let mut lg = self.scratch.logits.handle;
            let mut out = out_tok_ptr;
            let mut vs = self.cfg.vocab_size as u32;
            let mut args = [ptr_arg(&mut lg), ptr_arg(&mut out), u32_arg(&mut vs)];
            // SAFETY: `logits[vocab_size]` and `out_tok_ptr` (u32 slot `d + 1` in `mtp.draft_toks`) are valid.
            unsafe { self.k.argmax.launch((1, 1, 1), (256, 1, 1), &mut args) }.map_err(hip_err)?;

            if return_logits {
                let mut bytes = vec![0u8; self.cfg.vocab_size * 4];
                self.dev.download(&self.scratch.logits, &mut bytes).map_err(core_err)?;
                let l: Vec<f32> = bytes.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect();
                all_logits.push(l);
            }
        }

        let mut raw_toks = vec![0u8; (steps + 1) * 4];
        self.dev.download(&mtp.draft_toks, &mut raw_toks).map_err(core_err)?;
        let drafts: Vec<u32> = raw_toks[4..].as_chunks::<4>().0.iter().map(|&c| u32::from_le_bytes(c)).collect();
        // Step d=0 already populated MTP KV cache slot `base_mtp_pos` with `(anchor_token, last_target_hidden)`.
        self.mtp_slot0_synced = Some((self.pos, anchor_token));
        Ok((drafts, all_logits))
    }

    fn verify_batch(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Format("verify_batch requires at least one token".into()));
        }
        let max_verify = self.cfg.mtp.map_or(1, |m| m.depth + 1).min(MAX_GPU_BATCH);
        if tokens.len() > max_verify {
            return Err(ModelError::Format(format!(
                "verify_batch length {} exceeds maximum {max_verify}",
                tokens.len()
            )));
        }
        let start_pos = self.pos;
        if let Some(mtp) = &self.mtp {
            self.dev
                .copy_dto_d(&mtp.prev_target_hidden_verify, 0, &mtp.last_target_hidden, 0, self.cfg.dim * 4)
                .map_err(core_err)?;
        }
        self.enqueue_target_batch(tokens, true, true, false)?;
        if let Some(mtp) = &self.mtp {
            self.dev
                .copy_dto_d(&mtp.verify_hiddens, 0, &self.scratch.final_h, 0, tokens.len() * self.cfg.dim * 4)
                .map_err(core_err)?;
        }
        self.pending_verify = Some(PendingVerifyDev { start_pos, tokens: tokens.to_vec() });

        let vocab = self.cfg.vocab_size;
        let mut bytes = vec![0u8; tokens.len() * vocab * 4];
        self.dev.download(&self.scratch.logits_verify, &mut bytes).map_err(core_err)?;
        let mut out = Vec::with_capacity(tokens.len());
        for b in 0..tokens.len() {
            let slice = &bytes[b * vocab * 4..(b + 1) * vocab * 4];
            out.push(slice.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect());
        }
        Ok(out)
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
        let d = self.cfg.dim;
        if let Some(mtp) = &self.mtp {
            if accepted < k {
                for (slot, st) in self.gdp_states.iter().enumerate() {
                    st.copy_from(self.dev, &mtp.gdp_snapshots[accepted][slot])?;
                }
            }
            self.dev
                .copy_dto_d(&mtp.last_target_hidden, 0, &mtp.verify_hiddens, accepted * d * 4, d * 4)
                .map_err(core_err)?;
        }
        self.pos = pending.start_pos + accepted + 1;

        let slot0_already_synced = self.mtp_slot0_synced.take() == Some((pending.start_pos, pending.tokens[0]));
        if let Some(mtp) = &self.mtp {
            let base_mtp_pos = pending.start_pos.saturating_sub(1);
            let skip_first = usize::from(pending.start_pos == 0 || slot0_already_synced);
            let mtp_write_start = base_mtp_pos + usize::from(slot0_already_synced && pending.start_pos > 0);
            let count = (accepted + 1).saturating_sub(skip_first);
            if count > 0 {
                self.upload_u32s(&self.scratch.token_ids, &pending.tokens[skip_first..=accepted])?;
                if skip_first == 0 {
                    // Slot 0 uses `prev_target_hidden_verify`; slots `1..count` use `verify_hiddens[0..count-1]`.
                    self.dev
                        .copy_dto_d(&mtp.prev_h_batch, 0, &mtp.prev_target_hidden_verify, 0, d * 4)
                        .map_err(core_err)?;
                    if count > 1 {
                        self.dev
                            .copy_dto_d(&mtp.prev_h_batch, d * 4, &mtp.verify_hiddens, 0, (count - 1) * d * 4)
                            .map_err(core_err)?;
                    }
                } else {
                    self.dev
                        .copy_dto_d(&mtp.prev_h_batch, 0, &mtp.verify_hiddens, 0, count * d * 4)
                        .map_err(core_err)?;
                }
                self.enqueue_mtp_batch(
                    mtp,
                    mtp_write_start,
                    self.scratch.token_ids.handle,
                    mtp.prev_h_batch.handle,
                    count,
                    0,
                    false,
                )?;
            }
            self.mtp_pos = base_mtp_pos + (accepted + 1).saturating_sub(usize::from(pending.start_pos == 0));
        }
        Ok(())
    }
}

//! Native CUDA implementation of the DFlash2 parallel block-diffusion drafter.
//!
//! Keeps all weights, sliding-window BF16 context KV rings, intermediate activations,
//! vocabulary top-k selection, and low-rank bilinear path walking on the device. Only the
//! anchor token's single embedding row (`hidden * 4` bytes) is uploaded per draft step and
//! only the `block_size - 1` drafted `u32` token IDs are downloaded back to the host.
//!
//! CPU oracle: `dluth_model::qwen4::dflash2::CpuDFlash2Drafter`.

use crate::bf16_tiles::Bf16Tiles;
use crate::device::{CudaDevice, CudaGraphExec};
use crate::floats::Floats;
use crate::matmat::{Bf16Matrix, Matmat, MAX_BATCH as MATMAT_MAX_BATCH};
use crate::module::{Kernel, Module};
use crate::qwen4::DevVec;
use dluth_core::{bf16_to_f32, Backend, Buffer};
use dluth_model::inkling::sample::PresencePenalty;
use dluth_model::qwen4::dflash2::{validate_dflash2_weights, DFlash2Config, Qwen4DFlash};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::ffi::c_void;

const TOPK_CHUNK: usize = 2048;
const TOPK_MAX: usize = 32;
/// Maximum `head_dim` supported by `dflash2_attend_split` / `dflash2_attend_reduce`.
const ATTEND_SPLIT_MAX_HD: usize = 128;
/// Q heads processed per block in `dflash2_attend_split` (`DFLASH_ATTEND_WARPS`).
const ATTEND_WARPS: usize = 8;
/// Metadata words per proposal slot in `penalty_meta` (`DFLASH_PENALTY_ROW_WORDS`).
const PENALTY_ROW_WORDS: usize = 10;

fn failed(e: impl std::fmt::Display) -> ModelError {
    ModelError::Device(e.to_string())
}

fn ptr(p: &mut u64) -> *mut c_void {
    p as *mut u64 as *mut c_void
}
fn num(p: &mut u32) -> *mut c_void {
    p as *mut u32 as *mut c_void
}
fn real(p: &mut f32) -> *mut c_void {
    p as *mut f32 as *mut c_void
}

fn matmat_segs(cols: usize) -> u32 {
    if cols >= 256 {
        32
    } else {
        16
    }
}

struct CudaConvWeights {
    base: Buffer,
    kernel_proj: Buffer,
}

struct CudaLayerWeights {
    input_norm: Buffer,
    post_norm: Buffer,
    qkv_proj: Buffer,
    k_offset: usize,
    v_offset: usize,
    o_proj: Buffer,
    q_norm: Buffer,
    k_norm: Buffer,
    attn_conv: CudaConvWeights,
    gate_up_proj: Buffer,
    down_proj: Buffer,
    mlp_conv: CudaConvWeights,
}

/// GPU-resident DFlash2 drafter sharing the target model's host `embed_tokens` slice and
/// device `lm_head` BF16 buffer.
pub struct CudaDFlash2Drafter<'m, 'w> {
    dev: &'m CudaDevice,
    cfg: DFlash2Config,
    target_embed: &'w [u8],
    /// Borrowed handle to the target model's BF16 `lm_head.weight` on the device (not freed here).
    unembed_dev: Buffer,
    matmat: Matmat<'m>,
    tiles: Bf16Tiles<'m>,
    rmsnorm: Kernel<'m>,
    grouped_conv: Kernel<'m>,
    qk_norm_rope: Kernel<'m>,
    ring_write: Kernel<'m>,
    attend: Kernel<'m>,
    attend_split: Kernel<'m>,
    attend_reduce: Kernel<'m>,
    split_qkv: Kernel<'m>,
    silu_mul_packed: Kernel<'m>,
    topk_stage1: Kernel<'m>,
    topk_stage2: Kernel<'m>,
    candidate_select: Kernel<'m>,

    // Owned draft weights (tracked in `owned` for guaranteed leak-free Drop).
    fc: Buffer,
    hidden_norm: Buffer,
    norm: Buffer,
    layers: Vec<CudaLayerWeights>,
    hidden_proj: Buffer,
    pred_codebook: Buffer,
    succ_codebook: Buffer,

    // Per-layer BF16 sliding-window context KV rings (`[sliding_window, kv_width]` BF16).
    k_rings: Vec<Buffer>,
    v_rings: Vec<Buffer>,

    // Fixed scratch buffers for one `draft()` block (`block_size` rows).
    embed_in: Buffer,
    h_cur: Buffer,
    normed: Buffer,
    conv_proj: Buffer,
    pre_sub: Buffer,
    qkv_buf: Buffer,
    q_buf: Buffer,
    k_draft: Buffer,
    v_draft: Buffer,
    attn_raw: Buffer,
    attend_part_m: Buffer,
    attend_part_l: Buffer,
    attend_part_o: Buffer,
    attend_splits: usize,
    attn_proj: Buffer,
    gate_up_buf: Buffer,
    gate_buf: Buffer,
    mlp_out: Buffer,
    final_hidden: Buffer,
    pred_hidden: Buffer,
    logits_buf: Buffer,
    part_ids: Buffer,
    part_vals: Buffer,
    cand_ids: Buffer,
    unary_logits: Buffer,
    h_proj_buf: Buffer,
    out_tokens: Buffer,
    d_pos: Buffer,
    d_anchor: Buffer,
    seen_words: Buffer,
    penalty_meta: Buffer,

    // Fixed scratch buffers for `ingest_context` (chunks up to `MATMAT_MAX_BATCH = 8`).
    ing_tapped: Buffer,
    ing_proj: Buffer,
    ing_ctx: Buffer,
    ing_k: Buffer,
    ing_v: Buffer,

    /// Every device buffer owned by this drafter (freed on `Drop`).
    owned: Vec<Buffer>,
    weight_bytes: usize,
    written: usize,
    staging: Vec<u8>,
    draft_warm: bool,
    draft_graph: Option<CudaGraphExec>,
}

impl<'m, 'w> CudaDFlash2Drafter<'m, 'w> {
    /// Loads and uploads a validated `DFlash2DraftModel` checkpoint onto `dev`.
    ///
    /// `target_embed` is the host BF16 embedding table (`[vocab, hidden]`) and `unembed_dev` is
    /// the target's already-uploaded BF16 `lm_head.weight` device buffer (not owned/freed here).
    pub fn new(
        dev: &'m CudaDevice,
        module: &'m Module<'m>,
        cfg: DFlash2Config,
        draft_weights: &Weights,
        target_embed: &'w [u8],
        unembed_dev: Buffer,
    ) -> Result<Self, ModelError> {
        validate_dflash2_weights(draft_weights, &cfg)?;
        if cfg.selector_top_k > TOPK_MAX {
            return Err(ModelError::Unsupported(format!(
                "CUDA dflash2 selector_top_k {} exceeds {TOPK_MAX}",
                cfg.selector_top_k
            )));
        }
        if cfg.head_dim > 256 {
            return Err(ModelError::Unsupported(format!("CUDA dflash2 head_dim {} exceeds 256", cfg.head_dim)));
        }
        let expected_embed_bytes = cfg.vocab_size * cfg.hidden_size * 2;
        if target_embed.len() != expected_embed_bytes {
            return Err(ModelError::Format("dflash2 target_embed byte length mismatch".into()));
        }
        let unembed_have = dev.size_of(&unembed_dev).map_err(failed)?;
        if unembed_have < expected_embed_bytes {
            return Err(ModelError::Format(format!(
                "dflash2 unembed_dev has {unembed_have} bytes, need {expected_embed_bytes}"
            )));
        }

        let matmat = Matmat::new(dev, module).map_err(failed)?;
        let tiles = Bf16Tiles::new(dev, module).map_err(failed)?;
        let rmsnorm = module.kernel("dflash2_rmsnorm").map_err(failed)?;
        let grouped_conv = module.kernel("dflash2_grouped_conv").map_err(failed)?;
        let qk_norm_rope = module.kernel("dflash2_qk_norm_rope").map_err(failed)?;
        let ring_write = module.kernel("dflash2_ring_write").map_err(failed)?;
        let attend = module.kernel("dflash2_attend").map_err(failed)?;
        let attend_split = module.kernel("dflash2_attend_split").map_err(failed)?;
        let attend_reduce = module.kernel("dflash2_attend_reduce").map_err(failed)?;
        let split_qkv = module.kernel("dflash2_split_qkv").map_err(failed)?;
        let silu_mul_packed = module.kernel("dflash2_silu_mul_packed").map_err(failed)?;
        let topk_stage1 = module.kernel("dflash2_topk_stage1").map_err(failed)?;
        let topk_stage2 = module.kernel("dflash2_topk_stage2").map_err(failed)?;
        let candidate_select = module.kernel("dflash2_candidate_select").map_err(failed)?;

        struct Builder<'a> {
            dev: &'a CudaDevice,
            owned: Vec<Buffer>,
            weight_bytes: usize,
        }
        impl<'a> Builder<'a> {
            fn alloc(&mut self, bytes: usize) -> Result<Buffer, ModelError> {
                let b = self.dev.alloc(bytes.max(4)).map_err(failed)?;
                self.owned.push(b);
                Ok(b)
            }
            fn upload_bf16(&mut self, bytes: &[u8]) -> Result<Buffer, ModelError> {
                let b = self.alloc(bytes.len())?;
                self.dev.upload(&b, bytes).map_err(failed)?;
                self.weight_bytes += b.bytes;
                Ok(b)
            }
            fn upload_bf16_concat(&mut self, parts: &[&[u8]]) -> Result<Buffer, ModelError> {
                let total: usize = parts.iter().map(|p| p.len()).sum();
                let mut raw = Vec::with_capacity(total);
                for p in parts {
                    raw.extend_from_slice(p);
                }
                let b = self.alloc(raw.len())?;
                self.dev.upload(&b, &raw).map_err(failed)?;
                self.weight_bytes += b.bytes;
                Ok(b)
            }
            fn upload_f32_from_bf16(&mut self, bytes: &[u8]) -> Result<Buffer, ModelError> {
                let raw: Vec<u8> = bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .flat_map(|c| bf16_to_f32(u16::from_le_bytes(*c)).to_le_bytes())
                    .collect();
                let b = self.alloc(raw.len())?;
                self.dev.upload(&b, &raw).map_err(failed)?;
                self.weight_bytes += b.bytes;
                Ok(b)
            }
        }
        impl Drop for Builder<'_> {
            fn drop(&mut self) {
                if !self.owned.is_empty() {
                    let _ = self.dev.synchronize();
                    for b in self.owned.drain(..) {
                        let _ = self.dev.free(b);
                    }
                }
            }
        }

        let mut b = Builder { dev, owned: Vec::new(), weight_bytes: 0 };

        let fc = b.upload_bf16(draft_weights.bytes("fc.weight")?)?;
        let hidden_norm = b.upload_f32_from_bf16(draft_weights.bytes("hidden_norm.weight")?)?;
        let norm = b.upload_f32_from_bf16(draft_weights.bytes("norm.weight")?)?;
        let hidden_proj = b.upload_bf16(draft_weights.bytes("candidate_selector.hidden_projection.weight")?)?;
        let pred_codebook = b.upload_bf16(draft_weights.bytes("candidate_selector.predecessor_codebook")?)?;
        let succ_codebook = b.upload_bf16(draft_weights.bytes("candidate_selector.successor_codebook")?)?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("layers.{i}");
            let q_bytes = draft_weights.bytes(&format!("{p}.self_attn.q_proj.weight"))?;
            let k_bytes = draft_weights.bytes(&format!("{p}.self_attn.k_proj.weight"))?;
            let v_bytes = draft_weights.bytes(&format!("{p}.self_attn.v_proj.weight"))?;
            let gate_bytes = draft_weights.bytes(&format!("{p}.mlp.gate_proj.weight"))?;
            let up_bytes = draft_weights.bytes(&format!("{p}.mlp.up_proj.weight"))?;
            layers.push(CudaLayerWeights {
                input_norm: b.upload_f32_from_bf16(draft_weights.bytes(&format!("{p}.input_layernorm.weight"))?)?,
                post_norm: b
                    .upload_f32_from_bf16(draft_weights.bytes(&format!("{p}.post_attention_layernorm.weight"))?)?,
                qkv_proj: b.upload_bf16_concat(&[q_bytes, k_bytes, v_bytes])?,
                k_offset: q_bytes.len(),
                v_offset: q_bytes.len() + k_bytes.len(),
                o_proj: b.upload_bf16(draft_weights.bytes(&format!("{p}.self_attn.o_proj.weight"))?)?,
                q_norm: b.upload_f32_from_bf16(draft_weights.bytes(&format!("{p}.self_attn.q_norm.weight"))?)?,
                k_norm: b.upload_f32_from_bf16(draft_weights.bytes(&format!("{p}.self_attn.k_norm.weight"))?)?,
                attn_conv: CudaConvWeights {
                    base: b.upload_f32_from_bf16(draft_weights.bytes(&format!("{p}.attention_conv.base_kernel"))?)?,
                    kernel_proj: b
                        .upload_bf16(draft_weights.bytes(&format!("{p}.attention_conv.kernel_projection.weight"))?)?,
                },
                gate_up_proj: b.upload_bf16_concat(&[gate_bytes, up_bytes])?,
                down_proj: b.upload_bf16(draft_weights.bytes(&format!("{p}.mlp.down_proj.weight"))?)?,
                mlp_conv: CudaConvWeights {
                    base: b.upload_f32_from_bf16(draft_weights.bytes(&format!("{p}.mlp_conv.base_kernel"))?)?,
                    kernel_proj: b
                        .upload_bf16(draft_weights.bytes(&format!("{p}.mlp_conv.kernel_projection.weight"))?)?,
                },
            });
        }

        let bs = cfg.block_size;
        let num_pred = cfg.max_proposals();
        let h = cfg.hidden_size;
        let q_w = cfg.num_attention_heads * cfg.head_dim;
        let kv_w = cfg.num_key_value_heads * cfg.head_dim;
        let conv_out = 2 * cfg.conv_kernel_size * cfg.num_conv_groups();
        let ring_bytes = cfg.sliding_window * kv_w * 2;
        let zeros_ring = vec![0u8; ring_bytes];
        let mut k_rings = Vec::with_capacity(cfg.num_hidden_layers);
        let mut v_rings = Vec::with_capacity(cfg.num_hidden_layers);
        for _ in 0..cfg.num_hidden_layers {
            let kr = b.alloc(ring_bytes)?;
            dev.upload(&kr, &zeros_ring).map_err(failed)?;
            let vr = b.alloc(ring_bytes)?;
            dev.upload(&vr, &zeros_ring).map_err(failed)?;
            k_rings.push(kr);
            v_rings.push(vr);
        }

        // Pre-populate `embed_in[1..block_size]` with the constant `mask_token_id` embedding.
        let embed_in = b.alloc(bs * h * 4)?;
        let mask_start = (cfg.mask_token_id as usize) * h * 2;
        let mask_row_f32: Vec<u8> = target_embed[mask_start..mask_start + h * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|c| bf16_to_f32(u16::from_le_bytes(*c)).to_le_bytes())
            .collect();
        let mut init_emb = Vec::with_capacity(bs * h * 4);
        for _ in 0..bs {
            init_emb.extend_from_slice(&mask_row_f32);
        }
        dev.upload(&embed_in, &init_emb).map_err(failed)?;

        let blocks_per_row = cfg.vocab_size.div_ceil(TOPK_CHUNK);
        let h_cur = b.alloc(bs * h * 4)?;
        let normed = b.alloc(bs * h * 4)?;
        let conv_proj = b.alloc(bs * conv_out * 4)?;
        let pre_sub = b.alloc(bs * h * 4)?;
        let qkv_buf = b.alloc(bs * (q_w + 2 * kv_w) * 4)?;
        let q_buf = b.alloc(bs * q_w * 4)?;
        let k_draft = b.alloc(bs * kv_w * 4)?;
        let v_draft = b.alloc(bs * kv_w * 4)?;
        let attend_splits = if cfg.head_dim <= ATTEND_SPLIT_MAX_HD {
            if cfg.sliding_window >= 64 {
                cfg.sliding_window.div_ceil(64).clamp(1, 32)
            } else {
                cfg.sliding_window.div_ceil(4).clamp(1, 4)
            }
        } else {
            1
        };
        let attn_raw = b.alloc(bs * q_w * 4)?;
        let attend_part_m = b.alloc(bs * cfg.num_attention_heads * attend_splits * 4)?;
        let attend_part_l = b.alloc(bs * cfg.num_attention_heads * attend_splits * 4)?;
        let attend_part_o = b.alloc(bs * q_w * attend_splits * 4)?;
        let attn_proj = b.alloc(bs * h * 4)?;
        let gate_up_buf = b.alloc(bs * 2 * cfg.intermediate_size * 4)?;
        let gate_buf = b.alloc(bs * cfg.intermediate_size * 4)?;
        let mlp_out = b.alloc(bs * h * 4)?;
        let final_hidden = b.alloc(bs * h * 4)?;
        let pred_hidden = b.alloc(num_pred * h * 4)?;
        let logits_buf = b.alloc(num_pred * cfg.vocab_size * 4)?;
        let part_ids = b.alloc(num_pred * blocks_per_row * cfg.selector_top_k * 4)?;
        let part_vals = b.alloc(num_pred * blocks_per_row * cfg.selector_top_k * 4)?;
        let cand_ids = b.alloc(num_pred * cfg.selector_top_k * 4)?;
        let unary_logits = b.alloc(num_pred * cfg.selector_top_k * 4)?;
        let h_proj_buf = b.alloc(num_pred * cfg.selector_rank * 4)?;
        let out_tokens = b.alloc(num_pred * 4)?;
        let d_pos = b.alloc(8)?;
        let d_anchor = b.alloc(4)?;
        let seen_words = b.alloc(cfg.vocab_size.div_ceil(32).max(1) * 4)?;
        let penalty_meta = b.alloc((1 + num_pred * PENALTY_ROW_WORDS) * 4)?;
        dev.upload(&penalty_meta, &0.0f32.to_le_bytes()).map_err(failed)?;

        let ing_batch = MATMAT_MAX_BATCH;
        let in_width = cfg.target_layer_ids.len() * h;
        let ing_tapped = b.alloc(ing_batch * in_width * 4)?;
        let ing_proj = b.alloc(ing_batch * h * 4)?;
        let ing_ctx = b.alloc(ing_batch * h * 4)?;
        let ing_k = b.alloc(ing_batch * kv_w * 4)?;
        let ing_v = b.alloc(ing_batch * kv_w * 4)?;

        let owned = std::mem::take(&mut b.owned);
        let weight_bytes = b.weight_bytes;
        Ok(Self {
            dev,
            cfg,
            target_embed,
            unembed_dev,
            matmat,
            tiles,
            rmsnorm,
            grouped_conv,
            qk_norm_rope,
            ring_write,
            attend,
            attend_split,
            attend_reduce,
            split_qkv,
            silu_mul_packed,
            topk_stage1,
            topk_stage2,
            candidate_select,
            fc,
            hidden_norm,
            norm,
            layers,
            hidden_proj,
            pred_codebook,
            succ_codebook,
            k_rings,
            v_rings,
            embed_in,
            h_cur,
            normed,
            conv_proj,
            pre_sub,
            qkv_buf,
            q_buf,
            k_draft,
            v_draft,
            attn_raw,
            attend_part_m,
            attend_part_l,
            attend_part_o,
            attend_splits,
            attn_proj,
            gate_up_buf,
            gate_buf,
            mlp_out,
            final_hidden,
            pred_hidden,
            logits_buf,
            part_ids,
            part_vals,
            cand_ids,
            unary_logits,
            h_proj_buf,
            out_tokens,
            d_pos,
            d_anchor,
            seen_words,
            penalty_meta,
            ing_tapped,
            ing_proj,
            ing_ctx,
            ing_k,
            ing_v,
            owned,
            weight_bytes,
            written: 0,
            staging: Vec::with_capacity(h * 4),
            draft_warm: false,
            draft_graph: None,
        })
    }

    pub fn config(&self) -> &DFlash2Config {
        &self.cfg
    }

    /// Bytes of draft weights resident on the device.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    fn launch_rmsnorm(&self, x: &Buffer, w: &Buffer, out: &Buffer, batch: usize) -> Result<(), ModelError> {
        let (mut px, mut pw, mut po) = (x.handle, w.handle, out.handle);
        let (mut h, mut eps) = (self.cfg.hidden_size as u32, self.cfg.rms_norm_eps);
        let mut args = [ptr(&mut px), ptr(&mut pw), ptr(&mut po), num(&mut h), real(&mut eps)];
        // SAFETY: arguments match dflash2_rmsnorm(const float*, const float*, float*, unsigned, float).
        // Every buffer holds `batch * hidden` (or `hidden` for `w`) floats, allocated in `new`.
        unsafe { self.rmsnorm.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }.map_err(failed)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_grouped_conv(
        &self,
        x: &Buffer,
        proj: &Buffer,
        base: &Buffer,
        residual: Option<&Buffer>,
        out: &Buffer,
        side: u32,
    ) -> Result<(), ModelError> {
        let (mut px, mut pp, mut pb, mut po) = (x.handle, proj.handle, base.handle, out.handle);
        let mut pr = residual.map_or(0u64, |b| b.handle);
        let (mut bs, mut h, mut ks, mut gs, mut s) = (
            self.cfg.block_size as u32,
            self.cfg.hidden_size as u32,
            self.cfg.conv_kernel_size as u32,
            self.cfg.conv_group_size as u32,
            side,
        );
        let mut args = [
            ptr(&mut px),
            ptr(&mut pp),
            ptr(&mut pb),
            ptr(&mut pr),
            ptr(&mut po),
            num(&mut bs),
            num(&mut h),
            num(&mut ks),
            num(&mut gs),
            num(&mut s),
        ];
        let total = (self.cfg.block_size * self.cfg.hidden_size) as u32;
        // SAFETY: arguments match dflash2_grouped_conv(...). All buffers are pre-allocated in `new`.
        unsafe { self.grouped_conv.launch((total.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(failed)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_qk_norm_rope(
        &self,
        q: Option<&Buffer>,
        k: &Buffer,
        q_norm: &Buffer,
        k_norm: &Buffer,
        pos: u64,
        d_pos: Option<&Buffer>,
        batch: usize,
    ) -> Result<(), ModelError> {
        let mut pq = q.map_or(0u64, |b| b.handle);
        let (mut pk, mut pqn, mut pkn) = (k.handle, q_norm.handle, k_norm.handle);
        let (mut heads, mut kv_heads, mut hd) =
            (self.cfg.num_attention_heads as u32, self.cfg.num_key_value_heads as u32, self.cfg.head_dim as u32);
        let (mut theta, mut eps, mut p) = (self.cfg.rope_theta, self.cfg.rms_norm_eps, pos);
        let mut pdp = d_pos.map_or(0u64, |b| b.handle);
        let mut args = [
            ptr(&mut pq),
            ptr(&mut pk),
            ptr(&mut pqn),
            ptr(&mut pkn),
            num(&mut heads),
            num(&mut kv_heads),
            num(&mut hd),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut p),
            ptr(&mut pdp),
        ];
        let grid_x = if q.is_some() { heads + kv_heads } else { kv_heads };
        // SAFETY: arguments match dflash2_qk_norm_rope(...). `head_dim <= 256` was checked in `new`.
        unsafe { self.qk_norm_rope.launch((grid_x, batch as u32, 1), (128, 1, 1), &mut args) }.map_err(failed)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_ring_write(
        &self,
        k: &Buffer,
        v: &Buffer,
        k_ring: &Buffer,
        v_ring: &Buffer,
        pos: u64,
        batch: usize,
    ) -> Result<(), ModelError> {
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let (mut pk, mut pv, mut pkr, mut pvr) = (k.handle, v.handle, k_ring.handle, v_ring.handle);
        let (mut kvw, mut win, mut p, mut pdp, mut b) =
            (kv_w as u32, self.cfg.sliding_window as u32, pos, 0u64, batch as u32);
        let mut args = [
            ptr(&mut pk),
            ptr(&mut pv),
            ptr(&mut pkr),
            ptr(&mut pvr),
            num(&mut kvw),
            num(&mut win),
            ptr(&mut p),
            ptr(&mut pdp),
            num(&mut b),
        ];
        let total = (batch * kv_w) as u32;
        // SAFETY: arguments match dflash2_ring_write(...). All buffers are sized in `new`.
        unsafe { self.ring_write.launch((total.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(failed)
    }

    fn run_draft_body(&self, pos: usize, anchor: u32, use_dpos: bool) -> Result<(), ModelError> {
        let bs = self.cfg.block_size;
        let num_pred = self.cfg.max_proposals();
        let h = self.cfg.hidden_size;
        let q_w = self.cfg.num_attention_heads * self.cfg.head_dim;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let conv_out = 2 * self.cfg.conv_kernel_size * self.cfg.num_conv_groups();
        let inter = self.cfg.intermediate_size;
        let dpos_opt = if use_dpos { Some(&self.d_pos) } else { None };
        let pdpos = if use_dpos { self.d_pos.handle } else { 0u64 };

        self.dev.copy_dto_d(&self.h_cur, 0, &self.embed_in, 0, bs * h * 4).map_err(failed)?;

        for (li, layer) in self.layers.iter().enumerate() {
            self.launch_rmsnorm(&self.h_cur, &layer.input_norm, &self.normed, bs)?;
            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &layer.attn_conv.kernel_proj, offset: 0, rows: conv_out, cols: h },
                    &self.normed,
                    bs,
                    &self.conv_proj,
                    matmat_segs(h),
                )
                .map_err(failed)?;
            self.launch_grouped_conv(&self.normed, &self.conv_proj, &layer.attn_conv.base, None, &self.pre_sub, 0)?;

            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &layer.qkv_proj, offset: 0, rows: q_w + 2 * kv_w, cols: h },
                    &self.pre_sub,
                    bs,
                    &self.qkv_buf,
                    matmat_segs(h),
                )
                .map_err(failed)?;
            let (mut pqkv, mut pq, mut pk, mut pv) =
                (self.qkv_buf.handle, self.q_buf.handle, self.k_draft.handle, self.v_draft.handle);
            let (mut bs_u, mut qw_u, mut kvw_u) = (bs as u32, q_w as u32, kv_w as u32);
            let mut split_args = [
                ptr(&mut pqkv),
                ptr(&mut pq),
                ptr(&mut pk),
                ptr(&mut pv),
                num(&mut bs_u),
                num(&mut qw_u),
                num(&mut kvw_u),
            ];
            let qkv_elems = (bs * (q_w + 2 * kv_w)) as u32;
            // SAFETY: arguments match dflash2_split_qkv(const float*, float* x3, unsigned x3).
            unsafe { self.split_qkv.launch((qkv_elems.div_ceil(256), 1, 1), (256, 1, 1), &mut split_args) }
                .map_err(failed)?;
            self.launch_qk_norm_rope(
                Some(&self.q_buf),
                &self.k_draft,
                &layer.q_norm,
                &layer.k_norm,
                pos as u64,
                dpos_opt,
                bs,
            )?;

            // Causal sliding-window attention over [k_ring, k_draft].
            let (mut pq, mut pkr, mut pvr) = (self.q_buf.handle, self.k_rings[li].handle, self.v_rings[li].handle);
            let (mut pkd, mut pvd, mut po) = (self.k_draft.handle, self.v_draft.handle, self.attn_raw.handle);
            let (mut heads, mut kv_heads, mut hd, mut win) = (
                self.cfg.num_attention_heads as u32,
                self.cfg.num_key_value_heads as u32,
                self.cfg.head_dim as u32,
                self.cfg.sliding_window as u32,
            );
            let (mut p_u, mut pdp) = (pos as u64, pdpos);
            if self.cfg.head_dim <= ATTEND_SPLIT_MAX_HD {
                let (mut pm, mut pl, mut ppo) =
                    (self.attend_part_m.handle, self.attend_part_l.handle, self.attend_part_o.handle);
                let mut splits_u = self.attend_splits as u32;
                let mut split_args = [
                    ptr(&mut pq),
                    ptr(&mut pkr),
                    ptr(&mut pvr),
                    ptr(&mut pkd),
                    ptr(&mut pvd),
                    ptr(&mut pm),
                    ptr(&mut pl),
                    ptr(&mut ppo),
                    num(&mut heads),
                    num(&mut kv_heads),
                    num(&mut hd),
                    num(&mut win),
                    num(&mut splits_u),
                    ptr(&mut p_u),
                    ptr(&mut pdp),
                ];
                let group = self.cfg.num_attention_heads / self.cfg.num_key_value_heads;
                let g_blocks = group.div_ceil(ATTEND_WARPS) as u32;
                // SAFETY: arguments match dflash2_attend_split(...). `head_dim <= 128` and all
                // ring, draft, and partial buffers were sized for `(bs, heads, attend_splits)` in `new`.
                unsafe {
                    self.attend_split.launch((kv_heads * g_blocks, bs as u32, splits_u), (256, 1, 1), &mut split_args)
                }
                .map_err(failed)?;
                let mut red_args = [
                    ptr(&mut pm),
                    ptr(&mut pl),
                    ptr(&mut ppo),
                    ptr(&mut po),
                    num(&mut heads),
                    num(&mut hd),
                    num(&mut splits_u),
                ];
                // SAFETY: arguments match dflash2_attend_reduce(...). Partial and output buffers
                // were sized for `(bs, heads, attend_splits, head_dim)` in `new`.
                unsafe { self.attend_reduce.launch((heads, bs as u32, 1), (32, 1, 1), &mut red_args) }
                    .map_err(failed)?;
            } else {
                let mut attn_args = [
                    ptr(&mut pq),
                    ptr(&mut pkr),
                    ptr(&mut pvr),
                    ptr(&mut pkd),
                    ptr(&mut pvd),
                    ptr(&mut po),
                    num(&mut heads),
                    num(&mut kv_heads),
                    num(&mut hd),
                    num(&mut win),
                    ptr(&mut p_u),
                    ptr(&mut pdp),
                ];
                // SAFETY: arguments match dflash2_attend(...). All buffers are pre-allocated in `new`.
                unsafe { self.attend.launch((heads, bs as u32, 1), (32, 1, 1), &mut attn_args) }.map_err(failed)?;
            }

            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &layer.o_proj, offset: 0, rows: h, cols: q_w },
                    &self.attn_raw,
                    bs,
                    &self.attn_proj,
                    matmat_segs(q_w),
                )
                .map_err(failed)?;
            // Fused post-attention conv + residual add back into `h_cur`.
            self.launch_grouped_conv(
                &self.attn_proj,
                &self.conv_proj,
                &layer.attn_conv.base,
                Some(&self.h_cur),
                &self.h_cur,
                1,
            )?;

            self.launch_rmsnorm(&self.h_cur, &layer.post_norm, &self.normed, bs)?;
            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &layer.mlp_conv.kernel_proj, offset: 0, rows: conv_out, cols: h },
                    &self.normed,
                    bs,
                    &self.conv_proj,
                    matmat_segs(h),
                )
                .map_err(failed)?;
            self.launch_grouped_conv(&self.normed, &self.conv_proj, &layer.mlp_conv.base, None, &self.pre_sub, 0)?;

            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &layer.gate_up_proj, offset: 0, rows: 2 * inter, cols: h },
                    &self.pre_sub,
                    bs,
                    &self.gate_up_buf,
                    matmat_segs(h),
                )
                .map_err(failed)?;
            let (mut pgu, mut po) = (self.gate_up_buf.handle, self.gate_buf.handle);
            let (mut bs_u, mut inter_u) = (bs as u32, inter as u32);
            let mut act_args = [ptr(&mut pgu), ptr(&mut po), num(&mut bs_u), num(&mut inter_u)];
            let n = (bs * inter) as u32;
            // SAFETY: arguments match dflash2_silu_mul_packed(const float*, float*, unsigned, unsigned).
            unsafe { self.silu_mul_packed.launch((n.div_ceil(256), 1, 1), (256, 1, 1), &mut act_args) }
                .map_err(failed)?;

            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &layer.down_proj, offset: 0, rows: h, cols: inter },
                    &self.gate_buf,
                    bs,
                    &self.mlp_out,
                    matmat_segs(inter),
                )
                .map_err(failed)?;
            // Fused post-MLP conv + residual add back into `h_cur`.
            self.launch_grouped_conv(
                &self.mlp_out,
                &self.conv_proj,
                &layer.mlp_conv.base,
                Some(&self.h_cur),
                &self.h_cur,
                1,
            )?;
        }

        self.launch_rmsnorm(&self.h_cur, &self.norm, &self.final_hidden, bs)?;
        // Copy proposal slots `1..block_size` into contiguous `pred_hidden`.
        self.dev.copy_dto_d(&self.pred_hidden, 0, &self.final_hidden, h * 4, num_pred * h * 4).map_err(failed)?;

        // Compute unary logits (`[num_pred, vocab]`) via the shared target BF16 `lm_head`.
        self.matmat
            .bf16(
                Bf16Matrix { buffer: &self.unembed_dev, offset: 0, rows: self.cfg.vocab_size, cols: h },
                &self.pred_hidden,
                num_pred,
                &self.logits_buf,
                matmat_segs(h),
            )
            .map_err(failed)?;

        // Project `pred_hidden` to `selector_rank` (`[num_pred, rank]`).
        self.matmat
            .bf16(
                Bf16Matrix { buffer: &self.hidden_proj, offset: 0, rows: self.cfg.selector_rank, cols: h },
                &self.pred_hidden,
                num_pred,
                &self.h_proj_buf,
                matmat_segs(h),
            )
            .map_err(failed)?;

        // Deterministic per-row top-k (`[num_pred, selector_top_k]`), applying any uploaded
        // `presence_penalty` bitset before ranking so drafts stay aligned with the target sampler.
        let bpr = self.cfg.vocab_size.div_ceil(TOPK_CHUNK) as u32;
        let (mut plog, mut ppid, mut ppval) = (self.logits_buf.handle, self.part_ids.handle, self.part_vals.handle);
        let (mut vocab_u, mut k_u, mut bpr_u) = (self.cfg.vocab_size as u32, self.cfg.selector_top_k as u32, bpr);
        let (mut pseen, mut pmeta) = (self.seen_words.handle, self.penalty_meta.handle);
        let mut s1_args = [
            ptr(&mut plog),
            ptr(&mut ppid),
            ptr(&mut ppval),
            num(&mut vocab_u),
            num(&mut k_u),
            num(&mut bpr_u),
            ptr(&mut pseen),
            ptr(&mut pmeta),
        ];
        // SAFETY: arguments match dflash2_topk_stage1(const float*, unsigned*, float*, unsigned x3,
        // const unsigned*, const unsigned*). Buffers are sized for `num_pred * bpr * k`,
        // `ceil(vocab / 32)` u32s, and `1 + num_pred * PENALTY_ROW_WORDS` u32s.
        unsafe { self.topk_stage1.launch((bpr, num_pred as u32, 1), (256, 1, 1), &mut s1_args) }.map_err(failed)?;

        let (mut pcid, mut puv) = (self.cand_ids.handle, self.unary_logits.handle);
        let mut total_parts = bpr * k_u;
        let mut s2_args =
            [ptr(&mut ppid), ptr(&mut ppval), ptr(&mut pcid), ptr(&mut puv), num(&mut total_parts), num(&mut k_u)];
        // SAFETY: arguments match dflash2_topk_stage2(...). `k <= TOPK_MAX` was validated in `new`.
        unsafe { self.topk_stage2.launch((num_pred as u32, 1, 1), (256, 1, 1), &mut s2_args) }.map_err(failed)?;

        // Sequential low-rank bilinear candidate selector starting from `anchor`.
        let (mut php, mut ppred, mut psucc, mut pout) =
            (self.h_proj_buf.handle, self.pred_codebook.handle, self.succ_codebook.handle, self.out_tokens.handle);
        let mut anc_u = anchor;
        let mut pdanc = if use_dpos { self.d_anchor.handle } else { 0u64 };
        let (mut slots_u, mut rank_u) = (num_pred as u32, self.cfg.selector_rank as u32);
        let mut sel_args = [
            ptr(&mut pcid),
            ptr(&mut puv),
            ptr(&mut php),
            ptr(&mut ppred),
            ptr(&mut psucc),
            ptr(&mut pout),
            num(&mut anc_u),
            ptr(&mut pdanc),
            num(&mut slots_u),
            num(&mut k_u),
            num(&mut rank_u),
        ];
        // SAFETY: arguments match dflash2_candidate_select(...). Codebooks and buffers were checked in `new`.
        unsafe { self.candidate_select.launch((1, 1, 1), (256, 1, 1), &mut sel_args) }.map_err(failed)
    }

    /// Runs `forward_block_hidden` and downloads `[block_size, hidden]` floats for unit testing
    /// parity against `CpuDFlash2Drafter::forward_block_hidden`.
    pub fn debug_forward_block_hidden(&mut self, anchor: u32, pos: usize) -> Result<Vec<f32>, ModelError> {
        let h = self.cfg.hidden_size;
        let start = (anchor as usize) * h * 2;
        self.staging.clear();
        for c in self.target_embed[start..start + h * 2].as_chunks::<2>().0 {
            self.staging.extend_from_slice(&bf16_to_f32(u16::from_le_bytes(*c)).to_le_bytes());
        }
        self.dev.upload(&self.embed_in, &self.staging).map_err(failed)?;
        self.run_draft_body(pos, anchor, false)?;
        let mut raw = vec![0u8; self.cfg.block_size * h * 4];
        self.dev.download(&self.final_hidden, &mut raw).map_err(failed)?;
        Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }
}

impl Qwen4DFlash<DevVec<'_>> for CudaDFlash2Drafter<'_, '_> {
    fn tap_layers(&self) -> &[usize] {
        &self.cfg.tap_layers
    }

    fn sliding_window(&self) -> usize {
        self.cfg.sliding_window
    }

    fn max_proposals(&self) -> usize {
        self.cfg.max_proposals()
    }

    fn ingest_context(&mut self, tapped: &DevVec<'_>, pos: usize, count: usize) -> Result<(), ModelError> {
        if count == 0 {
            return Ok(());
        }
        let h = self.cfg.hidden_size;
        let in_width = self.cfg.target_layer_ids.len() * h;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        if tapped.len() < count * in_width {
            return Err(ModelError::Format(format!(
                "CUDA dflash2 tapped buffer has {} floats, need {} for {count} tokens",
                tapped.len(),
                count * in_width
            )));
        }

        // Only the last `sliding_window` rows of a prefill chunk survive in the ring.
        let win = self.cfg.sliding_window;
        let skip = count.saturating_sub(win);
        let keep = count - skip;
        let start_pos = pos + skip;

        if keep > MATMAT_MAX_BATCH && Bf16Tiles::takes(in_width) && Bf16Tiles::takes(h) {
            // Fast tensor-core path for large prompt prefill chunks (up to 256 tokens).
            let packed_in_bytes = Bf16Tiles::packed_bytes(in_width, keep);
            let packed_ctx_bytes = Bf16Tiles::packed_bytes(h, keep);
            let sizes =
                [packed_in_bytes, keep * h * 4, keep * h * 4, packed_ctx_bytes, keep * kv_w * 4, keep * kv_w * 4];
            let mut tmp = Vec::with_capacity(sizes.len());
            for &sz in &sizes {
                match self.dev.alloc(sz) {
                    Ok(b) => tmp.push(b),
                    Err(e) => {
                        for b in tmp {
                            let _ = self.dev.free(b);
                        }
                        return Err(failed(e));
                    }
                }
            }
            let [packed_in, proj_b, ctx_b, packed_ctx, k_b, v_b] = [tmp[0], tmp[1], tmp[2], tmp[3], tmp[4], tmp[5]];
            let run = (|| -> Result<(), ModelError> {
                let src = Floats { buffer: tapped.buffer(), at: skip * in_width, len: keep * in_width };
                self.tiles.pack(src, in_width, keep, &packed_in).map_err(failed)?;
                self.tiles
                    .product_wide(
                        Bf16Matrix { buffer: &self.fc, offset: 0, rows: h, cols: in_width },
                        &packed_in,
                        keep,
                        Floats::first(&proj_b, keep * h),
                    )
                    .map_err(failed)?;
                self.launch_rmsnorm(&proj_b, &self.hidden_norm, &ctx_b, keep)?;
                self.tiles.pack(Floats::first(&ctx_b, keep * h), h, keep, &packed_ctx).map_err(failed)?;
                for (li, layer) in self.layers.iter().enumerate() {
                    self.tiles
                        .product_wide(
                            Bf16Matrix { buffer: &layer.qkv_proj, offset: layer.k_offset, rows: kv_w, cols: h },
                            &packed_ctx,
                            keep,
                            Floats::first(&k_b, keep * kv_w),
                        )
                        .map_err(failed)?;
                    self.tiles
                        .product_wide(
                            Bf16Matrix { buffer: &layer.qkv_proj, offset: layer.v_offset, rows: kv_w, cols: h },
                            &packed_ctx,
                            keep,
                            Floats::first(&v_b, keep * kv_w),
                        )
                        .map_err(failed)?;
                    self.launch_qk_norm_rope(None, &k_b, &layer.q_norm, &layer.k_norm, start_pos as u64, None, keep)?;
                    self.launch_ring_write(&k_b, &v_b, &self.k_rings[li], &self.v_rings[li], start_pos as u64, keep)?;
                }
                Ok(())
            })();
            let _ = self.dev.synchronize();
            for b in tmp {
                let _ = self.dev.free(b);
            }
            run?;
            self.written = pos + count;
            return Ok(());
        }

        // Zero-allocation `Matmat` path for decode/verify (`keep <= 8`) or tiny fallback shapes.
        let mut done = 0usize;
        while done < keep {
            let chunk = (keep - done).min(MATMAT_MAX_BATCH);
            let cur_p = start_pos + done;
            let src_off = (skip + done) * in_width * 4;
            let src_buf = if src_off == 0 && chunk == count {
                tapped.buffer()
            } else {
                self.dev
                    .copy_dto_d(&self.ing_tapped, 0, tapped.buffer(), src_off, chunk * in_width * 4)
                    .map_err(failed)?;
                &self.ing_tapped
            };
            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &self.fc, offset: 0, rows: h, cols: in_width },
                    src_buf,
                    chunk,
                    &self.ing_proj,
                    matmat_segs(in_width),
                )
                .map_err(failed)?;
            self.launch_rmsnorm(&self.ing_proj, &self.hidden_norm, &self.ing_ctx, chunk)?;
            for (li, layer) in self.layers.iter().enumerate() {
                self.matmat
                    .bf16(
                        Bf16Matrix { buffer: &layer.qkv_proj, offset: layer.k_offset, rows: kv_w, cols: h },
                        &self.ing_ctx,
                        chunk,
                        &self.ing_k,
                        matmat_segs(h),
                    )
                    .map_err(failed)?;
                self.matmat
                    .bf16(
                        Bf16Matrix { buffer: &layer.qkv_proj, offset: layer.v_offset, rows: kv_w, cols: h },
                        &self.ing_ctx,
                        chunk,
                        &self.ing_v,
                        matmat_segs(h),
                    )
                    .map_err(failed)?;
                self.launch_qk_norm_rope(None, &self.ing_k, &layer.q_norm, &layer.k_norm, cur_p as u64, None, chunk)?;
                self.launch_ring_write(
                    &self.ing_k,
                    &self.ing_v,
                    &self.k_rings[li],
                    &self.v_rings[li],
                    cur_p as u64,
                    chunk,
                )?;
            }
            done += chunk;
        }
        self.written = pos + count;
        Ok(())
    }

    fn draft(&mut self, anchor: u32, pos: usize, k: usize) -> Result<Vec<u32>, ModelError> {
        self.draft_with_penalty(anchor, pos, k, None)
    }

    fn draft_with_penalty(
        &mut self,
        anchor: u32,
        pos: usize,
        k: usize,
        presence: Option<PresencePenalty<'_>>,
    ) -> Result<Vec<u32>, ModelError> {
        if pos != self.written {
            return Err(ModelError::Capacity(format!(
                "CUDA dflash2 draft at pos {pos}, expected context written {}",
                self.written
            )));
        }
        let want = k.min(self.cfg.max_proposals());
        if want == 0 {
            return Ok(Vec::new());
        }
        let h = self.cfg.hidden_size;
        let start = (anchor as usize) * h * 2;
        if start + h * 2 > self.target_embed.len() {
            return Err(ModelError::Capacity(format!("dflash2 anchor token {anchor} outside vocab")));
        }
        if let Some(p) = presence.filter(|p| p.penalty != 0.0 && !p.seen_bits.is_empty()) {
            let need_bytes = self.cfg.vocab_size.div_ceil(32).max(1) * 4;
            self.staging.clear();
            self.staging.resize(need_bytes, 0);
            let mut off = 0usize;
            for &word in p.seen_bits {
                if off >= need_bytes {
                    break;
                }
                let bytes = word.to_le_bytes();
                let take = (need_bytes - off).min(8);
                self.staging[off..off + take].copy_from_slice(&bytes[..take]);
                off += take;
            }
            self.dev.upload(&self.seen_words, &self.staging).map_err(failed)?;

            let num_pred = self.cfg.max_proposals();
            self.staging.clear();
            self.staging.reserve((1 + num_pred * PENALTY_ROW_WORDS) * 4);
            self.staging.extend_from_slice(&p.penalty.to_bits().to_le_bytes());
            for _ in 0..num_pred {
                self.staging.extend_from_slice(&1u32.to_le_bytes());
                for _ in 1..PENALTY_ROW_WORDS {
                    self.staging.extend_from_slice(&0u32.to_le_bytes());
                }
            }
            self.dev.upload(&self.penalty_meta, &self.staging).map_err(failed)?;
        } else {
            self.dev.upload(&self.penalty_meta, &0.0f32.to_le_bytes()).map_err(failed)?;
        }
        self.staging.clear();
        for c in self.target_embed[start..start + h * 2].as_chunks::<2>().0 {
            self.staging.extend_from_slice(&bf16_to_f32(u16::from_le_bytes(*c)).to_le_bytes());
        }
        // Only slot 0 changes; slots `1..block_size` keep the pre-populated mask embedding.
        self.dev.upload(&self.embed_in, &self.staging).map_err(failed)?;
        self.dev.upload(&self.d_pos, &(pos as u64).to_le_bytes()).map_err(failed)?;
        self.dev.upload(&self.d_anchor, &anchor.to_le_bytes()).map_err(failed)?;

        if self.dev.timing() {
            self.run_draft_body(pos, anchor, true)?;
        } else if let Some(exec) = self.draft_graph.as_ref() {
            self.dev.launch_graph(exec).map_err(failed)?;
        } else if self.draft_warm {
            self.dev.begin_capture().map_err(failed)?;
            if let Err(e) = self.run_draft_body(pos, anchor, true) {
                self.dev.abort_capture();
                return Err(e);
            }
            let exec = self.dev.end_capture().map_err(failed)?;
            self.dev.launch_graph(&exec).map_err(failed)?;
            self.draft_graph = Some(exec);
        } else {
            self.run_draft_body(pos, anchor, true)?;
            self.draft_warm = true;
        }

        let mut raw = vec![0u8; self.cfg.max_proposals() * 4];
        self.dev.download(&self.out_tokens, &mut raw).map_err(failed)?;
        let mut tokens: Vec<u32> = raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
        tokens.truncate(want);
        Ok(tokens)
    }

    fn reset(&mut self) -> Result<(), ModelError> {
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let zeros = vec![0u8; self.cfg.sliding_window * kv_w * 2];
        for (kr, vr) in self.k_rings.iter().zip(&self.v_rings) {
            self.dev.upload(kr, &zeros).map_err(failed)?;
            self.dev.upload(vr, &zeros).map_err(failed)?;
        }
        self.written = 0;
        Ok(())
    }

    fn snapshot(&mut self) -> Result<Vec<u8>, ModelError> {
        self.dev.synchronize().map_err(failed)?;
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let ring_bytes = self.cfg.sliding_window * kv_w * 2;
        let mut out = Vec::with_capacity(8 + 2 * self.cfg.num_hidden_layers * ring_bytes);
        out.extend_from_slice(&(self.written as u64).to_le_bytes());
        let mut tmp = vec![0u8; ring_bytes];
        for r in self.k_rings.iter().chain(self.v_rings.iter()) {
            self.dev.download(r, &mut tmp).map_err(failed)?;
            out.extend_from_slice(&tmp);
        }
        Ok(out)
    }

    fn restore(&mut self, data: &[u8]) -> Result<(), ModelError> {
        let kv_w = self.cfg.num_key_value_heads * self.cfg.head_dim;
        let ring_bytes = self.cfg.sliding_window * kv_w * 2;
        let expected = 8 + 2 * self.cfg.num_hidden_layers * ring_bytes;
        if data.len() != expected {
            return Err(ModelError::Capacity(format!(
                "CUDA dflash2 snapshot has {} bytes, expected {expected}",
                data.len()
            )));
        }
        self.written = u64::from_le_bytes(data[..8].try_into().unwrap()) as usize;
        let mut off = 8;
        for r in self.k_rings.iter().chain(self.v_rings.iter()) {
            self.dev.upload(r, &data[off..off + ring_bytes]).map_err(failed)?;
            off += ring_bytes;
        }
        Ok(())
    }
}

impl Drop for CudaDFlash2Drafter<'_, '_> {
    fn drop(&mut self) {
        let _ = self.dev.synchronize();
        if let Some(exec) = self.draft_graph.take() {
            let _ = self.dev.destroy_graph(exec);
        }
        for b in self.owned.drain(..) {
            let _ = self.dev.free(b);
        }
    }
}

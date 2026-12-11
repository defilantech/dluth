//! The whole Qwen4 forward pass on a CUDA device.
//!
//! `CudaQwen4Ops` implements the model crate's `Qwen4Ops` trait. The pass stays the one
//! written and checked on the CPU (`crates/dluth-model/src/qwen4/model.rs`); here each of its
//! operations is a few kernel launches on values that never leave the device. The model
//! calls one position at a time (`Qwen4::feed`), so every product this file issues is
//! `Matmat`'s, for one vector; the five QSA projections of a full layer are packed onto
//! `Bf16Tiles` inside `qsa::step`, which is where that sublayer has always run them.
//!
//! A token's transfers are: its embedding row in, its PLE row in (on a PLE layer), and the
//! vocabulary's scores back at `lm_head`. Router selection (`router_softmax_topk`), expert
//! projections, and every layer's state stay on the device between launches.
//!
//! Weights are copied once. The matrices the model keeps as stored BF16 bytes (the experts and
//! `lm_head`) are uploaded from the checkpoint's mapping when the operations are made, in
//! model order, and the pages they were read through are given back as each one lands,
//! followed by the page cache at the end of the pass: on a GB10 the page cache and the
//! device's allocations draw on the same memory. The embedding is not uploaded: the model
//! hands `embed` its own bytes and only one row is converted per token. The matrices the model widened to `f32` (the attention, GDN, PLE and mixer
//! weights) are re-encoded to BF16 the first time an operation is given them; the widening
//! was exact (`bf16_to_f32`), so the re-encoding is too. A pointer is the key, so a weight
//! handed over twice is copied once.

use crate::bf16_tiles::Bf16Tiles;
use crate::device::{CudaDevice, CudaGraphExec};
use crate::floats::Floats;
use crate::gdn::{self, Gdn};
use crate::hyperconn::Hyper;
use crate::matmat::{Bf16Matrix, Matmat, MAX_BATCH as MATMAT_MAX_BATCH};
use crate::module::{Kernel, Module};
use crate::moe_bf16::{self, Moe as MoeKernels};
use crate::moe_nvfp4::{self, MoeNvfp4};
use crate::ple_io::{self, PleIo, PleOpts};
use crate::qsa::{self, Qsa};
use crate::small::Small;
use dluth_core::{bf16_to_f32, f32_to_bf16, Backend, Buffer};
use dluth_kernels::{moe as moe_ref, ple, router};
use dluth_model::inkling::sample::PresencePenalty;
use dluth_model::qwen4::config::{Qwen4Config, Qwen4WeightFormat};
use dluth_model::qwen4::dflash2::Qwen4DFlash;
use dluth_model::qwen4::model::{
    Attention, FeedBatchResult, GdnWeights, Layer, LmHeadBatchResult, LmHeadOut, LmHeadReq, Mixer, Moe as MoeWeights,
    MtpFeed, MtpWeights, Nvfp4Expert, PleWeights, QsaWeights, Qwen4Ops, RoutedExperts, SlotStep, StepBatchSlotsResult,
    StepOneResult, VerifyBatch, VerifyBatchResult, VerifyLogits, MAX_DRAFT,
};
use dluth_model::weights::Weights;
use dluth_model::ModelError;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::rc::Rc;

/// Threads per row for the BF16 `Matmat` kernels: 32 (one full warp = 512-byte contiguous
/// burst) for wide rows (`cols >= 256`), 16 for narrow toy matrices.
const SEGS: u32 = 32;

fn matmat_segs(cols: usize) -> u32 {
    if cols >= 256 {
        SEGS
    } else {
        16
    }
}

/// Maximum tokens processed in one batched GPU prompt sweep.
const PREFILL_SWEEP: usize = 1024;
/// Maximum `k` supported by `dflash2_topk_stage1` / `dflash2_topk_stage2` (`DFLASH_TOPK_MAX`).
const VERIFY_TOPK_MAX: usize = 32;
/// Elements scanned per CTA in `dflash2_topk_stage1` (`DFLASH_TOPK_CHUNK`).
const VERIFY_TOPK_CHUNK: usize = 2048;
/// Metadata words per row in `penalty_meta` (`DFLASH_PENALTY_ROW_WORDS`: `use_base`, `extra_len`, `extra[8]`).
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

/// How often the device was waited for and how much was copied, for tests and for a caller
/// that wants to see that a token's work stayed on the device.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub waits: usize,
    pub copies_in: usize,
    pub copies_out: usize,
    /// Matrix products this backend started on `Matmat`.
    pub matmat: usize,
}

/// Device buffers that are free to be used again, by size. It holds the device so that a
/// buffer handed back after the operations are gone is still freed: a pooled buffer outlives
/// the operations only if a value that borrowed one does.
struct Pool<'m> {
    free: HashMap<usize, Vec<Buffer>>,
    dev: &'m CudaDevice,
}

/// Topology and allocation key for a captured decode/verify CUDA graph. Any change in batch
/// size, QSA sparsity/split count, or backing buffer set invalidates and recaptures the graph.
#[derive(Clone, Copy, PartialEq, Eq)]
struct GraphKey {
    batch: usize,
    layers_ptr: usize,
    final_ptr: usize,
    unembed_ptr: usize,
    sparse: bool,
    score_blocks_cap: usize,
    splits: usize,
    tap_hash: u64,
    top_k: usize,
    qsa_gen: u64,
    weights_gen: u64,
}

fn hash_taps(taps: &[usize]) -> u64 {
    let mut h = taps.len() as u64;
    for &l in taps {
        h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(l as u64 + 1);
    }
    h
}

/// Owned device I/O buffers, private intermediate pool, and instantiated `CUgraphExec` for
/// one batch size (`1` for `step_one`, `2..=MAX_DRAFT+1` for `verify_batch`).
type QsaNorms = Vec<(usize, qsa::Config, Buffer)>;

struct GraphSlot<'m> {
    key: GraphKey,
    warm: bool,
    pool: Rc<RefCell<Pool<'m>>>,
    embed_in: Buffer,
    ple_ins: Vec<Buffer>,
    d_pos: Buffer,
    d_rope_pos: Buffer,
    streams_out: Buffer,
    last_out: Option<Buffer>,
    logits_out: Option<Buffer>,
    topk_ids_out: Option<Buffer>,
    topk_vals_out: Option<Buffer>,
    tapped_out: Option<Buffer>,
    tap_count: usize,
    exec: Option<CudaGraphExec>,
    qsa_norms: QsaNorms,
    matmat_count: usize,
}

impl GraphSlot<'_> {
    fn free(mut self, dev: &CudaDevice) {
        if let Some(exec) = self.exec.take() {
            let _ = dev.destroy_graph(exec);
        }
        let _ = dev.free(self.embed_in);
        for b in self.ple_ins.drain(..) {
            let _ = dev.free(b);
        }
        let _ = dev.free(self.d_pos);
        let _ = dev.free(self.d_rope_pos);
        let _ = dev.free(self.streams_out);
        if let Some(b) = self.last_out.take() {
            let _ = dev.free(b);
        }
        if let Some(b) = self.logits_out.take() {
            let _ = dev.free(b);
        }
        if let Some(b) = self.topk_ids_out.take() {
            let _ = dev.free(b);
        }
        if let Some(b) = self.topk_vals_out.take() {
            let _ = dev.free(b);
        }
        if let Some(b) = self.tapped_out.take() {
            let _ = dev.free(b);
        }
        // `self.pool` drops here and frees every pooled scratch buffer it owns.
    }
}

/// Topology and per-slot buffer key for a captured multi-slot decode CUDA graph (`2..=MATMAT_MAX_BATCH`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct MultiSlotGraphKey {
    batch: usize,
    layers_ptr: usize,
    final_ptr: usize,
    slots_hash: u64,
    weights_gen: u64,
}

/// Owned fixed device I/O buffers, pointer tables, private intermediate pool, and instantiated
/// `CUgraphExec` for one multi-slot decode batch size (`2..=MATMAT_MAX_BATCH`).
struct MultiSlotGraphSlot<'m> {
    key: MultiSlotGraphKey,
    warm: bool,
    pool: Rc<RefCell<Pool<'m>>>,
    embed_in: Buffer,
    ple_ins: Vec<Buffer>,
    ple_conv_ptrs: Vec<Buffer>,
    gdn_ring_ptrs: Vec<Buffer>,
    gdn_state_ptrs: Vec<Buffer>,
    d_pos: Buffer,
    d_rope_pos: Buffer,
    streams_out: Buffer,
    last_out: Buffer,
    exec: Option<CudaGraphExec>,
    matmat_count: usize,
}

impl MultiSlotGraphSlot<'_> {
    fn free(mut self, dev: &CudaDevice) {
        if let Some(exec) = self.exec.take() {
            let _ = dev.destroy_graph(exec);
        }
        let _ = dev.free(self.embed_in);
        for b in self.ple_ins.drain(..) {
            let _ = dev.free(b);
        }
        for b in self.ple_conv_ptrs.drain(..) {
            let _ = dev.free(b);
        }
        for b in self.gdn_ring_ptrs.drain(..) {
            let _ = dev.free(b);
        }
        for b in self.gdn_state_ptrs.drain(..) {
            let _ = dev.free(b);
        }
        let _ = dev.free(self.d_pos);
        let _ = dev.free(self.d_rope_pos);
        let _ = dev.free(self.streams_out);
        let _ = dev.free(self.last_out);
        // `self.pool` drops here and frees every pooled scratch buffer it owns.
    }
}

impl Drop for Pool<'_> {
    fn drop(&mut self) {
        let _ = self.dev.synchronize();
        for buffer in self.free.values().flatten() {
            let _ = self.dev.free(*buffer);
        }
    }
}

struct Slot<'m> {
    buffer: Buffer,
    len: usize,
    pool: Rc<RefCell<Pool<'m>>>,
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        // Back to the pool, not to the device: a kernel that has not run yet may still read
        // it, and whoever takes it next can only be a kernel started later or a copy made
        // after a wait.
        self.pool.borrow_mut().free.entry(self.buffer.bytes).or_default().push(self.buffer);
    }
}

/// Gives back the file pages a slice of the checkpoint's mapping was read through.
///
/// `posix_fadvise(DONTNEED)` skips pages that are mapped into a process's page tables, and
/// reading through the weight mapping is exactly what leaves them mapped, so the advice alone
/// frees nothing. `madvise(MADV_DONTNEED)` unmaps the same range, after which the advice can
/// drop the pages. The mapping is read-only, so its bytes are unchanged and the next read
/// faults the same content back from the file.
#[cfg(target_os = "linux")]
fn release_mapped_pages(bytes: &[u8]) {
    let page = crate::ple_io::page_size() as usize;
    let start = bytes.as_ptr() as usize & !(page - 1);
    // Round the end down, so the range never reaches past the mapping's last page.
    let end = (bytes.as_ptr() as usize + bytes.len()) & !(page - 1);
    if end > start {
        // SAFETY: the range lies inside the model's read-only mapping of a checkpoint shard,
        // which outlives this call, and the call only asks for its pages to be given back.
        unsafe {
            libc::madvise(start as *mut libc::c_void, end - start, libc::MADV_DONTNEED);
        }
    }
}

#[cfg(not(target_os = "linux"))]
fn release_mapped_pages(_bytes: &[u8]) {}

/// A run of floats on the device. Cloning it shares the same values; nothing writes to a
/// value after the operation that made it has been started.
#[derive(Clone)]
pub struct DevVec<'m>(Rc<Slot<'m>>);

impl<'m> DevVec<'m> {
    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    pub(crate) fn buffer(&self) -> &Buffer {
        &self.0.buffer
    }

    pub(crate) fn floats(&self) -> Floats<'_> {
        Floats::first(&self.0.buffer, self.0.len)
    }
}

/// What one layer remembers between tokens: where its key cache or recurrent state lives in
/// the operations, and the PLE table and convolution history on a PLE layer.
pub struct CudaPass {
    cache: Option<(usize, qsa::Config)>,
    state: Option<(usize, gdn::Dims)>,
    ple: Option<PleState>,
    /// Positions this layer has stepped through since the last reset. A linear layer's
    /// convolution ring is indexed by the absolute position, and the trait's
    /// `linear_attention_step` is given none, so the pass counts its own.
    positions: usize,
}

/// A PLE layer's per-sequence convolution history and the shared table layer index.
struct PleState {
    /// Layer index into `CudaQwen4Ops::ple_tables` (shared across all sequence slots).
    layer: usize,
    /// The index of this slot's convolution state in `CudaQwen4Ops::ple_convs`, so that
    /// the buffer is freed even if the pass outlives the operations.
    conv: usize,
    channels: usize,
    taps: usize,
}

/// Saved device layer state at a turn boundary.
pub struct CudaPassSnapshot {
    cache: Option<qsa::Snapshot>,
    state: Option<(Vec<u8>, Vec<u8>)>,
    ple: Option<Vec<u8>>,
    positions: usize,
}

/// Device buffers saved during one `verify_batch` call so `commit_verify` can roll back
/// mutable layer state on the device with zero host syncs.
struct PendingVerify {
    pos: usize,
    rope_pos: usize,
    batch: usize,
    /// `(cache_idx, config, index_k_norm_buffer)` for every full-attention layer touched in the batch.
    qsa_norms: Vec<(usize, qsa::Config, Buffer)>,
}

/// The operations of a Qwen4 forward pass on a CUDA device.
pub struct CudaQwen4Ops<'m> {
    dev: &'m CudaDevice,
    matmat: Matmat<'m>,
    tiles: Bf16Tiles<'m>,
    qsa: Qsa<'m>,
    gdn: Gdn<'m>,
    hyper: Hyper<'m>,
    moe: MoeKernels<'m>,
    moe_nvfp4: MoeNvfp4<'m>,
    small: Small<'m>,
    ple_gate: Kernel<'m>,
    ple_conv: Kernel<'m>,
    ple_conv_batch: Kernel<'m>,
    ple_conv_slots: Kernel<'m>,
    group_norm: Kernel<'m>,
    dflash2_scatter_tap: Kernel<'m>,
    dflash2_topk_stage1: Kernel<'m>,
    dflash2_topk_stage2: Kernel<'m>,
    /// BF16 matrices on the device, by where their bytes start in the model's memory.
    weights: HashMap<usize, Buffer>,
    /// Packed ModelOpt NVFP4 routed-expert layers on the device, keyed by the layer's router
    /// gate pointer.
    nvfp4_layers: HashMap<usize, moe_nvfp4::PackedLayer>,
    /// `f32` parameters on the device (norms, convolution taps, mixers), by pointer.
    params: HashMap<usize, Buffer>,
    /// BF16 re-encodings of the matrices the model widened to `f32`, by pointer.
    converted: HashMap<usize, Buffer>,
    /// Contiguous packed BF16 matrices for fused projections (HyperConn, GDN, QSA), by lead pointer.
    fused_matrices: HashMap<usize, Buffer>,
    /// Precomputed HyperConn `block_inject` logits from `hc_mix_batch`, keyed by
    /// `(streams_handle, mixer_norm_ptr, batch)`, reused by the paired `hc_inject_batch`.
    last_hc_logits: Option<(u64, usize, usize, DevVec<'m>)>,
    weight_bytes: usize,
    eager_bytes: usize,
    dir: PathBuf,
    pool: Rc<RefCell<Pool<'m>>>,
    /// Key caches, recurrent states and PLE convolution histories, by the index each pass
    /// carries. They live here so that the operations, which own the only way to free them,
    /// free them on drop whatever order the model's fields go in.
    caches: Vec<qsa::Cache>,
    states: Vec<gdn::State>,
    ple_convs: Vec<Buffer>,
    /// Lazily allocated device rollback slots for `verify_batch`, indexed by state/ple/cache id.
    /// Compact per-position `(decay, kn, delta)` replay buffers for GDN speculative verify commit.
    /// The conv ring has `kernel - 1 + MAX_CHUNK` slots, so a verify batch (`<= MAX_DRAFT + 1`)
    /// never overwrites the pre-batch history slots and needs no conv checkpoint copy.
    verify_gdn: HashMap<usize, gdn::VerifyReplay>,
    verify_ple: HashMap<usize, Vec<Buffer>>,
    verify_qsa: HashMap<usize, Buffer>,
    pending_verify: Option<PendingVerify>,
    /// Captured CUDA graphs keyed by batch size (`1` for `step_one`, `2..=MAX_DRAFT+1` for `verify_batch`).
    graphs: HashMap<usize, GraphSlot<'m>>,
    /// Captured multi-slot decode CUDA graphs keyed by active slot count (`2..=MATMAT_MAX_BATCH`).
    multi_graphs: HashMap<usize, MultiSlotGraphSlot<'m>>,
    /// Fixed device bitset (`ceil(vocab / 32)` `u32` words) for GPU-side `presence_penalty`.
    seen_words: Buffer,
    /// Fixed device metadata (`1 + (MAX_DRAFT + 1) * PENALTY_ROW_WORDS` `u32` words) for GPU-side `presence_penalty`.
    penalty_meta: Buffer,
    /// Reusable device buffer holding `[seq, 3]` `u32` 3D mRoPE coordinates for multimodal runs.
    mrope_pos: Option<Buffer>,
    /// Bumped whenever a lazy weight/param/matrix/NVFP4 buffer is allocated.
    weights_gen: u64,
    /// Shared PLE table readers keyed by layer index, opened in parallel during
    /// `CudaQwen4Ops::new` or lazily on first `new_pass`, and reused across all sequence slots.
    ple_tables: HashMap<usize, PleIo>,
    staging: Vec<u8>,
    stats: Rc<RefCell<Stats>>,
}

/// Every tensor the forward pass reads from the device as stored BF16 bytes: the unembedding
/// and each layer's router, experts and shared expert. The embedding row is read from the
/// model's own bytes one token at a time, and the PLE shards and the matrices the model
/// widens are uploaded when first used, so neither is named by a list like this.
pub fn lm_tensor_names(cfg: &Qwen4Config) -> Vec<String> {
    let m = "model.language_model";
    let mut names = vec!["lm_head.weight".to_string()];
    for i in 0..cfg.num_hidden_layers {
        let p = format!("{m}.layers.{i}.mlp");
        names.push(format!("{p}.gate.weight"));
        if cfg.weight_format == Qwen4WeightFormat::Bf16 {
            names.push(format!("{p}.experts.gate_up_proj"));
            names.push(format!("{p}.experts.down_proj"));
        }
        names.push(format!("{p}.shared_expert.gate_proj.weight"));
        names.push(format!("{p}.shared_expert.up_proj.weight"));
        names.push(format!("{p}.shared_expert.down_proj.weight"));
        names.push(format!("{p}.shared_expert_gate.weight"));
    }
    if cfg.mtp_num_hidden_layers == 1 {
        let p = "mtp.layers.0.mlp";
        names.push(format!("{p}.gate.weight"));
        names.push(format!("{p}.experts.gate_up_proj"));
        names.push(format!("{p}.experts.down_proj"));
        names.push(format!("{p}.shared_expert.gate_proj.weight"));
        names.push(format!("{p}.shared_expert.up_proj.weight"));
        names.push(format!("{p}.shared_expert.down_proj.weight"));
        names.push(format!("{p}.shared_expert_gate.weight"));
    }
    names
}

/// Estimates the device bytes a Qwen4 model needs for `context` tokens: every LM weight
/// kept on the device (excluding PLE n-gram shards streamed from disk), the fixed GDN and
/// PLE states, and the full paged BF16 KV cache plus indexer slabs at `context` positions.
pub fn estimate_device_bytes(cfg: &Qwen4Config, context: usize) -> Result<usize, ModelError> {
    let mul = |a: usize, b: usize| {
        a.checked_mul(b).ok_or_else(|| ModelError::Capacity("estimated device memory overflows".into()))
    };
    let add = |a: usize, b: usize| {
        a.checked_add(b).ok_or_else(|| ModelError::Capacity("estimated device memory overflows".into()))
    };
    let h = cfg.hidden_size;
    let hc = mul(cfg.hc_count, h)?;
    let q = mul(cfg.num_attention_heads, cfg.head_dim)?;
    let kv = mul(cfg.num_key_value_heads, cfg.head_dim)?;
    let linear_key = mul(cfg.linear_num_key_heads, cfg.linear_key_head_dim)?;
    let linear_value = mul(cfg.linear_num_value_heads, cfg.linear_value_head_dim)?;
    let conv_dim = add(mul(linear_key, 2)?, linear_value)?;
    let idx_w = mul(add(cfg.indexer_n_heads, cfg.indexer_kv_heads)?, cfg.indexer_head_dim)?;

    // lm_head (BF16) + final mixer (f32: norm + down + up).
    let mut total = mul(mul(cfg.vocab_size, h)?, 2)?;
    let final_mixer_elems = add(hc, mul(mul(hc, cfg.hc_lowrank)?, 2)?)?;
    total = add(total, mul(final_mixer_elems, 4)?)?;

    // Per-layer mixers (2 per layer: norm + down + up + block, all f32).
    let layer_mixer_elems = add(final_mixer_elems, mul(cfg.hc_count, hc)?)?;
    let mixers_per_layer = mul(mul(layer_mixer_elems, 2)?, 4)?;

    // Per-layer MoE weights.
    let gate = mul(mul(cfg.num_experts, h)?, 2)?;
    let routed = match cfg.weight_format {
        Qwen4WeightFormat::Bf16 => {
            let gate_up = mul(mul(mul(cfg.num_experts, mul(cfg.moe_intermediate_size, 2)?)?, h)?, 2)?;
            let down = mul(mul(mul(cfg.num_experts, h)?, cfg.moe_intermediate_size)?, 2)?;
            add(gate_up, down)?
        }
        Qwen4WeightFormat::ModelOptNvfp4 => {
            let gu_codes = mul(mul(cfg.num_experts, cfg.moe_intermediate_size)?, h / 2)?;
            let gu_scales = mul(mul(cfg.num_experts, cfg.moe_intermediate_size)?, h / 16)?;
            let dn_codes = mul(mul(cfg.num_experts, h)?, cfg.moe_intermediate_size / 2)?;
            let dn_scales = mul(mul(cfg.num_experts, h)?, cfg.moe_intermediate_size / 16)?;
            let scale2 = mul(mul(cfg.num_experts, 3)?, 4)?;
            add(add(mul(add(gu_codes, gu_scales)?, 2)?, add(dn_codes, dn_scales)?)?, scale2)?
        }
    };
    let shared = mul(mul(mul(cfg.shared_expert_intermediate_size, 3)?, h)?, 2)?;
    let shared_gate = mul(h, 2)?;
    let moe_per_layer = add(add(gate, routed)?, add(shared, shared_gate)?)?;

    // Full-attention KV cache worst-case bytes at `context` tokens.
    let pages = context.div_ceil(qsa::PAGE_TOKENS);
    let page_bytes = mul(mul(mul(mul(2, cfg.num_key_value_heads)?, qsa::PAGE_TOKENS)?, cfg.head_dim)?, 2)?;
    let kv_pages = mul(pages, page_bytes)?;
    let slabs = context.div_ceil(cfg.indexer_compress_ratio).div_ceil(qsa::SLAB_BLOCKS).max(1);
    let slab_bytes = mul(qsa::SLAB_BLOCKS, add(cfg.indexer_head_dim, 4)?)?;
    let idx_slabs = mul(slabs, slab_bytes)?;
    let tables = add(mul(add(pages, slabs)?, 8)?, mul(mul(cfg.indexer_compress_ratio, cfg.indexer_head_dim)?, 4)?)?;
    let kv_per_full_layer = add(add(kv_pages, idx_slabs)?, tables)?;

    // Full-attention projections (BF16) + norms (f32).
    let full_proj_rows = add(add(mul(q, 2)?, mul(kv, 2)?)?, add(q, idx_w)?)?;
    let full_weights =
        add(mul(mul(full_proj_rows, h)?, 2)?, mul(add(mul(cfg.head_dim, 2)?, mul(cfg.indexer_head_dim, 2)?)?, 4)?)?;

    // Linear-attention projections (BF16) + params (f32) + state (f32).
    let lin_proj_rows = add(add(conv_dim, mul(linear_value, 2)?)?, mul(cfg.linear_num_value_heads, 2)?)?;
    let lin_params = add(
        add(mul(conv_dim, cfg.linear_conv_kernel_dim)?, mul(cfg.linear_num_value_heads, 2)?)?,
        cfg.linear_value_head_dim,
    )?;
    let lin_state = add(
        mul(conv_dim, cfg.linear_conv_kernel_dim.saturating_sub(1))?,
        mul(mul(cfg.linear_num_value_heads, cfg.linear_key_head_dim)?, cfg.linear_value_head_dim)?,
    )?;
    let lin_total = add(mul(mul(lin_proj_rows, h)?, 2)?, mul(add(lin_params, lin_state)?, 4)?)?;

    // PLE projections (BF16) + norms/conv (f32) + dilated conv state (f32).
    let ple_proj = mul(mul(add(hc, h)?, cfg.ple_embed_dim)?, 2)?;
    let ple_params = mul(add(mul(hc, 3)?, mul(hc, cfg.ple_conv_kernel_size)?)?, 4)?;
    let ple_state = mul(mul(mul(hc, cfg.ple_conv_kernel_size.saturating_sub(1))?, cfg.ngram_size)?, 4)?;
    let ple_per_layer = add(add(ple_proj, ple_params)?, ple_state)?;

    for i in 0..cfg.num_hidden_layers {
        total = add(total, mixers_per_layer)?;
        total = add(total, moe_per_layer)?;
        if cfg.is_full(i) {
            total = add(total, full_weights)?;
            total = add(total, kv_per_full_layer)?;
        } else {
            total = add(total, lin_total)?;
        }
        if cfg.ple_layer_index(i).is_some() {
            total = add(total, ple_per_layer)?;
        }
    }
    if cfg.mtp_num_hidden_layers == 1 {
        // MTP pre-fusion projections (2 x [H, H] BF16) + norms (f32) + final mixer +
        // 1 full-attention BF16-MoE layer + 1 full-attention KV cache.
        let mtp_proj = mul(mul(mul(h, h)?, 2)?, 2)?;
        let mtp_norms = mul(add(h, hc)?, 4)?;
        let mtp_final_mixer = mul(final_mixer_elems, 4)?;
        let bf16_gate_up = mul(mul(mul(cfg.num_experts, mul(cfg.moe_intermediate_size, 2)?)?, h)?, 2)?;
        let bf16_down = mul(mul(mul(cfg.num_experts, h)?, cfg.moe_intermediate_size)?, 2)?;
        let mtp_moe = add(add(gate, add(bf16_gate_up, bf16_down)?)?, add(shared, shared_gate)?)?;
        total = add(total, mtp_proj)?;
        total = add(total, mtp_norms)?;
        total = add(total, mtp_final_mixer)?;
        total = add(total, mixers_per_layer)?;
        total = add(total, full_weights)?;
        total = add(total, kv_per_full_layer)?;
        total = add(total, mtp_moe)?;
    }
    if let Some(vis) = cfg.vision {
        total = add(total, crate::vision::estimate_vision_bytes(&vis)?)?;
    }
    Ok(total)
}

impl<'m> CudaQwen4Ops<'m> {
    /// Checks the checkpoint, then copies the stored BF16 weights to the device in model
    /// order and gives back the page cache they were read through. `dir` is where the shard
    /// files are, for the PLE table the pass reads a row at a time.
    pub fn new(
        dev: &'m CudaDevice,
        module: &'m Module<'m>,
        weights: &Weights,
        cfg: &Qwen4Config,
        dir: &Path,
    ) -> Result<Self, ModelError> {
        dluth_model::qwen4::validate_weights(cfg, weights)?;
        let matmat = Matmat::new(dev, module).map_err(failed)?;
        let tiles = Bf16Tiles::new(dev, module).map_err(failed)?;
        let qsa = Qsa::new(dev, module).map_err(failed)?;
        let gdn = Gdn::new(dev, module).map_err(failed)?;
        let hyper = Hyper::new(dev, module).map_err(failed)?;
        let moe = MoeKernels::new(dev, module).map_err(failed)?;
        let moe_nvfp4 = MoeNvfp4::new(dev, module).map_err(failed)?;
        let small = Small::new(dev, module).map_err(failed)?;
        let ple_gate = module.kernel("ple_gate").map_err(failed)?;
        let ple_conv = module.kernel("ple_conv_step").map_err(failed)?;
        let ple_conv_batch = module.kernel("ple_conv_batch").map_err(failed)?;
        let ple_conv_slots = module.kernel("ple_conv_slots").map_err(failed)?;
        // The same image holds hyperconn's group norm; hyperconn keeps it private, so it
        // is fetched by name.
        let group_norm = module.kernel("hc_group_norm").map_err(failed)?;
        let dflash2_scatter_tap = module.kernel("dflash2_scatter_tap").map_err(failed)?;
        let dflash2_topk_stage1 = module.kernel("dflash2_topk_stage1").map_err(failed)?;
        let dflash2_topk_stage2 = module.kernel("dflash2_topk_stage2").map_err(failed)?;
        let seen_bytes = cfg.vocab_size.div_ceil(32).max(1) * 4;
        let seen_words = dev.alloc(seen_bytes).map_err(failed)?;
        let meta_bytes = (1 + (MAX_DRAFT + 1) * PENALTY_ROW_WORDS) * 4;
        let penalty_meta = match dev.alloc(meta_bytes) {
            Ok(b) => b,
            Err(e) => {
                let _ = dev.free(seen_words);
                return Err(failed(e));
            }
        };
        if let Err(e) = dev.upload(&penalty_meta, &0.0f32.to_le_bytes()) {
            let _ = dev.free(seen_words);
            let _ = dev.free(penalty_meta);
            return Err(failed(e));
        }
        let mut ops = CudaQwen4Ops {
            dev,
            matmat,
            tiles,
            qsa,
            gdn,
            hyper,
            moe,
            moe_nvfp4,
            small,
            ple_gate,
            ple_conv,
            ple_conv_batch,
            ple_conv_slots,
            group_norm,
            dflash2_scatter_tap,
            dflash2_topk_stage1,
            dflash2_topk_stage2,
            weights: HashMap::new(),
            nvfp4_layers: HashMap::new(),
            params: HashMap::new(),
            converted: HashMap::new(),
            fused_matrices: HashMap::new(),
            last_hc_logits: None,
            weight_bytes: 0,
            eager_bytes: 0,
            dir: dir.to_path_buf(),
            pool: Rc::new(RefCell::new(Pool { free: HashMap::new(), dev })),
            caches: Vec::new(),
            states: Vec::new(),
            ple_convs: Vec::new(),
            verify_gdn: HashMap::new(),
            verify_ple: HashMap::new(),
            verify_qsa: HashMap::new(),
            pending_verify: None,
            graphs: HashMap::new(),
            multi_graphs: HashMap::new(),
            seen_words,
            penalty_meta,
            mrope_pos: None,
            weights_gen: 0,
            ple_tables: HashMap::new(),
            staging: Vec::new(),
            stats: Rc::default(),
        };
        let ple_layers: Vec<usize> = (0..cfg.num_hidden_layers).filter(|&i| cfg.ple_layer_index(i).is_some()).collect();
        let resident_budget = if !ple_layers.is_empty() && cfg.weight_format == Qwen4WeightFormat::ModelOptNvfp4 {
            const HEADROOM: usize = 16 << 30;
            let est_weights = estimate_device_bytes(cfg, 0).unwrap_or(0);
            dev.memory_info()
                .ok()
                .map(|(free, _)| free.saturating_sub(est_weights).saturating_sub(HEADROOM) as u64)
                .unwrap_or(0)
        } else {
            0
        };
        // Overlap resident PLE disk reads in a background thread with GPU weight upload so cold
        // start is bounded by max(PLE I/O, GPU weight upload) instead of their sum.
        let preloaded = std::thread::scope(|s| -> Result<Vec<(usize, PleIo)>, ModelError> {
            let ple_handle = (!ple_layers.is_empty()).then(|| {
                let ple_layers_ref = &ple_layers;
                s.spawn(move || {
                    PleIo::open_batch_with_budget(dir, cfg, ple_layers_ref, PleOpts::default(), resident_budget)
                })
            });
            let upload_res = ops.upload_manifest(weights, cfg);
            let ple_res = match ple_handle {
                Some(h) => h.join().map_err(|_| ModelError::Device("PLE preloader thread panicked".into()))?,
                None => Ok(Vec::new()),
            };
            upload_res?;
            ple_res
        })?;
        for (layer, io) in preloaded {
            ops.ple_tables.insert(layer, io);
        }
        // The stored weights are on the device now and their pages are clean, so the page
        // cache is worth more to the device's own allocations.
        for path in PleIo::shard_paths(dir)? {
            ple_io::advise_dont_need(&path);
        }
        Ok(ops)
    }

    /// A handle on the running totals, readable after the operations have gone into a model.
    pub fn stats(&self) -> Rc<RefCell<Stats>> {
        self.stats.clone()
    }

    /// Bytes of weights copied to the device so far.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// Bytes the eager pass copied, before any operation asked for a weight of its own.
    pub fn eager_bytes(&self) -> usize {
        self.eager_bytes
    }

    /// Returns the device buffer holding a checkpoint BF16 weight slice (uploading it once
    /// if not already resident). Used by `CudaDFlash2Drafter` to share `lm_head.weight`
    /// without duplicating it.
    pub fn device_weight(&mut self, bytes: &[u8]) -> Result<Buffer, ModelError> {
        self.on_device(bytes)
    }

    fn scatter_tap(
        &self,
        src: &Buffer,
        dst: &Buffer,
        batch: usize,
        hidden: usize,
        num_taps: usize,
        tap_slot: usize,
    ) -> Result<(), ModelError> {
        let (mut ps, mut pd) = (src.handle, dst.handle);
        let (mut b, mut h, mut nt, mut slot) = (batch as u32, hidden as u32, num_taps as u32, tap_slot as u32);
        let mut args = [ptr(&mut ps), ptr(&mut pd), num(&mut b), num(&mut h), num(&mut nt), num(&mut slot)];
        let total = (batch * hidden) as u32;
        // SAFETY: arguments match dflash2_scatter_tap(const float*, float*, unsigned x4).
        // `src` holds `batch * hidden` floats and `dst` holds `batch * num_taps * hidden` floats.
        unsafe { self.dflash2_scatter_tap.launch((total.div_ceil(256), 1, 1), (256, 1, 1), &mut args) }.map_err(failed)
    }

    fn upload_staging(&mut self, eager: bool) -> Result<Buffer, ModelError> {
        let buffer = self.dev.alloc(self.staging.len()).map_err(failed)?;
        if let Err(e) = self.dev.upload(&buffer, &self.staging) {
            let _ = self.dev.free(buffer);
            return Err(failed(e));
        }
        self.weight_bytes += buffer.bytes;
        if eager {
            self.eager_bytes += buffer.bytes;
        }
        Ok(buffer)
    }

    fn pack_nvfp4_from_weights(
        &mut self,
        w: &Weights,
        cfg: &Qwen4Config,
        layer: usize,
        alt_staging: &mut Vec<u8>,
        use_alt: &mut bool,
        staging_busy: &mut [bool; 2],
    ) -> Result<moe_nvfp4::PackedLayer, ModelError> {
        let mut allocated: Vec<Buffer> = Vec::with_capacity(9);
        let mut pack_one = |ops: &mut Self,
                            alt_staging: &mut Vec<u8>,
                            use_alt: &mut bool,
                            staging_busy: &mut [bool; 2],
                            proj: &str,
                            suffix: &str,
                            per_expert: usize|
         -> Result<Buffer, ModelError> {
            let total = cfg.num_experts * per_expert;
            let mut slices: Vec<&[u8]> = Vec::with_capacity(cfg.num_experts);
            for e in 0..cfg.num_experts {
                let name = format!("model.language_model.layers.{layer}.mlp.experts.{e}.{proj}.{suffix}");
                let bytes = w.bytes(&name)?;
                if bytes.len() != per_expert {
                    return Err(ModelError::Format(format!("{name}: {} bytes, expected {per_expert}", bytes.len())));
                }
                slices.push(bytes);
            }
            let buf = ops.dev.alloc(total).map_err(failed)?;
            let slot_idx = usize::from(*use_alt);
            *use_alt = !*use_alt;
            if staging_busy[slot_idx] {
                ops.dev.synchronize().map_err(failed)?;
                *staging_busy = [false, false];
            }
            let staging = if slot_idx == 1 { alt_staging } else { &mut ops.staging };
            if staging.len() < total {
                staging.resize(total, 0);
            }
            let dst = &mut staging[..total];
            if total >= (4 << 20) && cfg.num_experts >= 8 {
                let workers = std::thread::available_parallelism().map(usize::from).unwrap_or(1).clamp(1, 8);
                let chunk_experts = cfg.num_experts.div_ceil(workers);
                std::thread::scope(|s| {
                    for (src_chunk, dst_chunk) in
                        slices.chunks(chunk_experts).zip(dst.chunks_mut(chunk_experts * per_expert))
                    {
                        s.spawn(move || {
                            for (src, slot) in src_chunk.iter().zip(dst_chunk.chunks_exact_mut(per_expert)) {
                                slot.copy_from_slice(src);
                            }
                        });
                    }
                });
            } else {
                for (src, slot) in slices.iter().zip(dst.chunks_exact_mut(per_expert)) {
                    slot.copy_from_slice(src);
                }
            }
            if let Err(e) = ops.dev.upload_async(&buf, &staging[..total]) {
                let _ = ops.dev.free(buf);
                return Err(failed(e));
            }
            staging_busy[slot_idx] = true;
            ops.weight_bytes += buf.bytes;
            ops.eager_bytes += buf.bytes;
            allocated.push(buf);
            Ok(buf)
        };
        let gu_codes = cfg.moe_intermediate_size * (cfg.hidden_size / 2);
        let gu_scales = cfg.moe_intermediate_size * (cfg.hidden_size / 16);
        let dn_codes = cfg.hidden_size * (cfg.moe_intermediate_size / 2);
        let dn_scales = cfg.hidden_size * (cfg.moe_intermediate_size / 16);
        let result = (|| -> Result<moe_nvfp4::PackedLayer, ModelError> {
            let gate_codes = pack_one(self, alt_staging, use_alt, staging_busy, "gate_proj", "weight", gu_codes)?;
            let gate_scales =
                pack_one(self, alt_staging, use_alt, staging_busy, "gate_proj", "weight_scale", gu_scales)?;
            let gate_scale2 = pack_one(self, alt_staging, use_alt, staging_busy, "gate_proj", "weight_scale_2", 4)?;
            let up_codes = pack_one(self, alt_staging, use_alt, staging_busy, "up_proj", "weight", gu_codes)?;
            let up_scales = pack_one(self, alt_staging, use_alt, staging_busy, "up_proj", "weight_scale", gu_scales)?;
            let up_scale2 = pack_one(self, alt_staging, use_alt, staging_busy, "up_proj", "weight_scale_2", 4)?;
            let down_codes = pack_one(self, alt_staging, use_alt, staging_busy, "down_proj", "weight", dn_codes)?;
            let down_scales =
                pack_one(self, alt_staging, use_alt, staging_busy, "down_proj", "weight_scale", dn_scales)?;
            let down_scale2 = pack_one(self, alt_staging, use_alt, staging_busy, "down_proj", "weight_scale_2", 4)?;
            Ok(moe_nvfp4::PackedLayer {
                gate_codes,
                gate_scales,
                gate_scale2,
                up_codes,
                up_scales,
                up_scale2,
                down_codes,
                down_scales,
                down_scale2,
            })
        })();
        if result.is_err() {
            for buf in allocated {
                let _ = self.dev.free(buf);
            }
        }
        result
    }

    fn pack_nvfp4_experts<'a>(
        &mut self,
        cfg: &Qwen4Config,
        experts: &[Nvfp4Expert<'a>],
    ) -> Result<moe_nvfp4::PackedLayer, ModelError> {
        let mut allocated: Vec<Buffer> = Vec::with_capacity(9);
        let pack_bytes = |ops: &mut Self,
                          allocated: &mut Vec<Buffer>,
                          f: fn(&Nvfp4Expert<'a>) -> &'a [u8],
                          cap: usize|
         -> Result<Buffer, ModelError> {
            ops.staging.clear();
            ops.staging.reserve(cap);
            for e in experts {
                let bytes = f(e);
                ops.staging.extend_from_slice(bytes);
                release_mapped_pages(bytes);
            }
            let buf = ops.upload_staging(false)?;
            allocated.push(buf);
            Ok(buf)
        };
        let pack_scales2 = |ops: &mut Self,
                            allocated: &mut Vec<Buffer>,
                            f: fn(&Nvfp4Expert<'a>) -> f32|
         -> Result<Buffer, ModelError> {
            ops.staging.clear();
            ops.staging.reserve(experts.len() * 4);
            for e in experts {
                ops.staging.extend_from_slice(&f(e).to_le_bytes());
            }
            let buf = ops.upload_staging(false)?;
            allocated.push(buf);
            Ok(buf)
        };
        let gu_codes = cfg.num_experts * cfg.moe_intermediate_size * (cfg.hidden_size / 2);
        let gu_scales = cfg.num_experts * cfg.moe_intermediate_size * (cfg.hidden_size / 16);
        let dn_codes = cfg.num_experts * cfg.hidden_size * (cfg.moe_intermediate_size / 2);
        let dn_scales = cfg.num_experts * cfg.hidden_size * (cfg.moe_intermediate_size / 16);
        let result = (|| -> Result<moe_nvfp4::PackedLayer, ModelError> {
            let gate_codes = pack_bytes(self, &mut allocated, |e| e.gate_codes, gu_codes)?;
            let gate_scales = pack_bytes(self, &mut allocated, |e| e.gate_scales, gu_scales)?;
            let gate_scale2 = pack_scales2(self, &mut allocated, |e| e.gate_scale2)?;
            let up_codes = pack_bytes(self, &mut allocated, |e| e.up_codes, gu_codes)?;
            let up_scales = pack_bytes(self, &mut allocated, |e| e.up_scales, gu_scales)?;
            let up_scale2 = pack_scales2(self, &mut allocated, |e| e.up_scale2)?;
            let down_codes = pack_bytes(self, &mut allocated, |e| e.down_codes, dn_codes)?;
            let down_scales = pack_bytes(self, &mut allocated, |e| e.down_scales, dn_scales)?;
            let down_scale2 = pack_scales2(self, &mut allocated, |e| e.down_scale2)?;
            Ok(moe_nvfp4::PackedLayer {
                gate_codes,
                gate_scales,
                gate_scale2,
                up_codes,
                up_scales,
                up_scale2,
                down_codes,
                down_scales,
                down_scale2,
            })
        })();
        if result.is_err() {
            for buf in allocated {
                let _ = self.dev.free(buf);
            }
        }
        result
    }

    fn upload_manifest(&mut self, w: &Weights, cfg: &Qwen4Config) -> Result<(), ModelError> {
        let mut mapped_slices: Vec<&[u8]> = Vec::new();
        for name in lm_tensor_names(cfg) {
            let bytes = w.bytes(&name)?;
            let key = bytes.as_ptr() as usize;
            // Two manifest tensors that start at the same byte would share one key, and the
            // second copy would be shadowed by the first and never freed.
            if let Some(existing) = self.weights.get(&key) {
                if existing.bytes == bytes.len() {
                    continue;
                }
                return Err(ModelError::Format(format!("{name} starts where a tensor of another size starts")));
            }
            let buffer = self.dev.alloc(bytes.len()).map_err(failed)?;
            if let Err(e) = self.dev.upload_async(&buffer, bytes) {
                let _ = self.dev.free(buffer);
                return Err(failed(e));
            }
            self.weights.insert(key, buffer);
            self.weight_bytes += bytes.len();
            self.eager_bytes += bytes.len();
            mapped_slices.push(bytes);
        }
        self.dev.synchronize().map_err(failed)?;
        for bytes in mapped_slices {
            release_mapped_pages(bytes);
        }
        if cfg.weight_format == Qwen4WeightFormat::ModelOptNvfp4 {
            let mut alt_staging = Vec::new();
            let mut use_alt = false;
            let mut staging_busy = [false, false];
            let pack_res = (|| -> Result<(), ModelError> {
                for i in 0..cfg.num_hidden_layers {
                    let gate_name = format!("model.language_model.layers.{i}.mlp.gate.weight");
                    let key = w.bytes(&gate_name)?.as_ptr() as usize;
                    if self.nvfp4_layers.contains_key(&key) {
                        continue;
                    }
                    let packed =
                        self.pack_nvfp4_from_weights(w, cfg, i, &mut alt_staging, &mut use_alt, &mut staging_busy)?;
                    self.nvfp4_layers.insert(key, packed);
                    self.weights_gen += 1;
                }
                Ok(())
            })();
            // Always synchronize before dropping `alt_staging` or clearing `self.staging`.
            let sync_res = self.dev.synchronize().map_err(failed);
            // Drop the packing staging buffers so host RAM does not retain 100+ MB scratch vecs.
            self.staging.clear();
            self.staging.shrink_to_fit();
            drop(alt_staging);
            pack_res?;
            sync_res?;
        }
        Ok(())
    }

    /// `len` floats from the pool, contents unspecified.
    fn vec(&self, len: usize) -> Result<DevVec<'m>, ModelError> {
        if len == 0 {
            return Err(ModelError::Device("an empty device vector".into()));
        }
        // Sizes are rounded up to a power of two so the pool holds a few dozen sizes at most.
        let bytes = (len * 4).next_power_of_two();
        let reused = self.pool.borrow_mut().free.get_mut(&bytes).and_then(Vec::pop);
        let buffer = match reused {
            Some(buffer) => buffer,
            None => self.dev.alloc(bytes).map_err(failed)?,
        };
        Ok(DevVec(Rc::new(Slot { buffer, len, pool: self.pool.clone() })))
    }

    /// Copies floats into a pooled buffer and returns it, counted as a copy in. The buffer is
    /// a pooled one, so a token neither allocates nor frees device memory, and the copy runs
    /// in order behind every kernel already started on the same stream.
    fn upload_floats(&mut self, values: &[f32]) -> Result<DevVec<'m>, ModelError> {
        let out = self.vec(values.len())?;
        self.staging.clear();
        self.staging.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        self.stats.borrow_mut().copies_in += 1;
        self.dev.upload(out.buffer(), &self.staging).map_err(failed)?;
        Ok(out)
    }

    /// Waits for the device and copies `len` floats back, counted as a copy out.
    fn fetch(&mut self, buffer: &Buffer, len: usize) -> Result<Vec<f32>, ModelError> {
        self.dev.synchronize().map_err(failed)?;
        self.stats.borrow_mut().waits += 1;
        self.staging.clear();
        self.staging.resize(len * 4, 0);
        self.dev.download(buffer, &mut self.staging).map_err(failed)?;
        self.stats.borrow_mut().copies_out += 1;
        Ok(self.staging.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    /// Uploads the presence-penalty bitset and per-row speculative delta table into the fixed
    /// device buffers read by `dflash2_topk_stage1` (including inside captured CUDA graphs).
    fn upload_presence(
        &mut self,
        vocab: usize,
        tokens: &[u32],
        presence: Option<PresencePenalty<'_>>,
    ) -> Result<(), ModelError> {
        debug_assert!(!tokens.is_empty() && tokens.len() <= MAX_DRAFT + 1);
        let Some(p) = presence.filter(|p| p.penalty != 0.0) else {
            self.dev.upload(&self.penalty_meta, &0.0f32.to_le_bytes()).map_err(failed)?;
            return Ok(());
        };
        let has_base = !p.seen_bits.is_empty();
        if has_base {
            let need_bytes = vocab.div_ceil(32).max(1) * 4;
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
        }
        let meta_words = 1 + tokens.len() * PENALTY_ROW_WORDS;
        self.staging.clear();
        self.staging.reserve(meta_words * 4);
        self.staging.extend_from_slice(&p.penalty.to_bits().to_le_bytes());
        let mut use_base = u32::from(has_base);
        let mut extra = [0u32; MAX_DRAFT];
        let mut extra_len = 0usize;
        for (row, &tok) in tokens.iter().enumerate() {
            if row > 0 {
                if p.reset_on == Some(tok) {
                    use_base = 0;
                    extra_len = 0;
                } else if extra_len < MAX_DRAFT {
                    extra[extra_len] = tok;
                    extra_len += 1;
                }
            }
            self.staging.extend_from_slice(&use_base.to_le_bytes());
            self.staging.extend_from_slice(&(extra_len as u32).to_le_bytes());
            for (j, &e) in extra.iter().enumerate() {
                let id = if j < extra_len { e } else { 0 };
                self.staging.extend_from_slice(&id.to_le_bytes());
            }
        }
        self.dev.upload(&self.penalty_meta, &self.staging).map_err(failed)?;
        Ok(())
    }

    /// Runs deterministic two-stage top-`k` extraction over `[rows, vocab]` device `logits`,
    /// writing `[rows, k]` sorted `(token_id, adjusted_score)` outputs into `out_ids` and `out_vals`.
    fn launch_topk_rows(
        &self,
        logits: &Buffer,
        rows: usize,
        vocab: usize,
        k: usize,
        out_ids: &Buffer,
        out_vals: &Buffer,
    ) -> Result<(), ModelError> {
        self.launch_topk_addr(logits.handle, rows, vocab, k, out_ids, out_vals)
    }

    /// Runs deterministic two-stage top-`k` extraction starting at device address `logits_addr`
    /// (`[rows, vocab]` floats), writing `[rows, k]` sorted `(token_id, adjusted_score)` pairs.
    fn launch_topk_addr(
        &self,
        logits_addr: u64,
        rows: usize,
        vocab: usize,
        k: usize,
        out_ids: &Buffer,
        out_vals: &Buffer,
    ) -> Result<(), ModelError> {
        debug_assert!((1..=VERIFY_TOPK_MAX).contains(&k) && k <= vocab);
        let bpr = vocab.div_ceil(VERIFY_TOPK_CHUNK);
        let part_ids = self.vec(rows * bpr * k)?;
        let part_vals = self.vec(rows * bpr * k)?;
        let (mut plog, mut ppid, mut ppval) = (logits_addr, part_ids.buffer().handle, part_vals.buffer().handle);
        let (mut vocab_u, mut k_u, mut bpr_u) = (vocab as u32, k as u32, bpr as u32);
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
        // const unsigned*, const unsigned*). `logits_addr` points to `rows * vocab` floats,
        // `part_ids`/`part_vals` hold `rows * bpr * k` elements, `seen_words` holds `ceil(vocab / 32)` u32s,
        // and `penalty_meta` holds `1 + (MAX_DRAFT + 1) * PENALTY_ROW_WORDS` u32s.
        unsafe { self.dflash2_topk_stage1.launch((bpr_u, rows as u32, 1), (256, 1, 1), &mut s1_args) }
            .map_err(failed)?;
        let (mut poid, mut poval) = (out_ids.handle, out_vals.handle);
        let mut total_parts = bpr_u * k_u;
        let mut s2_args =
            [ptr(&mut ppid), ptr(&mut ppval), ptr(&mut poid), ptr(&mut poval), num(&mut total_parts), num(&mut k_u)];
        // SAFETY: arguments match dflash2_topk_stage2(const unsigned*, const float*, unsigned*, float*, unsigned x2).
        // `1 <= k <= VERIFY_TOPK_MAX` and `out_ids`/`out_vals` hold at least `rows * k` elements.
        unsafe { self.dflash2_topk_stage2.launch((rows as u32, 1, 1), (256, 1, 1), &mut s2_args) }.map_err(failed)
    }

    /// Waits for the device and copies `count` `(token_id, logit)` pairs back from two device
    /// buffers, counted as copies out.
    fn fetch_topk(&mut self, ids_buf: &Buffer, vals_buf: &Buffer, count: usize) -> Result<Vec<(u32, f32)>, ModelError> {
        self.dev.synchronize().map_err(failed)?;
        self.stats.borrow_mut().waits += 1;
        let bytes = count * 4;
        self.staging.clear();
        self.staging.resize(bytes * 2, 0);
        let (ids_raw, vals_raw) = self.staging.split_at_mut(bytes);
        self.dev.download(ids_buf, ids_raw).map_err(failed)?;
        self.dev.download(vals_buf, vals_raw).map_err(failed)?;
        self.stats.borrow_mut().copies_out += 2;
        Ok(ids_raw
            .as_chunks::<4>()
            .0
            .iter()
            .zip(vals_raw.as_chunks::<4>().0.iter())
            .map(|(ic, vc)| (u32::from_le_bytes(*ic), f32::from_le_bytes(*vc)))
            .collect())
    }

    /// The device copy of `bytes`, made on first use. A pointer is the key, so the same
    /// slice must always be passed with the same length.
    fn on_device(&mut self, bytes: &[u8]) -> Result<Buffer, ModelError> {
        let key = bytes.as_ptr() as usize;
        if let Some(&buffer) = self.weights.get(&key) {
            if buffer.bytes != bytes.len() {
                return Err(ModelError::Device(format!(
                    "a weight slice of {} bytes was first used with {} bytes",
                    bytes.len(),
                    buffer.bytes
                )));
            }
            return Ok(buffer);
        }
        let buffer = self.dev.alloc(bytes.len()).map_err(failed)?;
        if let Err(e) = self.dev.upload(&buffer, bytes) {
            let _ = self.dev.free(buffer);
            return Err(failed(e));
        }
        self.weights.insert(key, buffer);
        self.weights_gen += 1;
        self.weight_bytes += bytes.len();
        release_mapped_pages(bytes);
        Ok(buffer)
    }

    /// The device copy of a small `f32` parameter, made on first use.
    fn param(&mut self, values: &[f32]) -> Result<Buffer, ModelError> {
        let key = values.as_ptr() as usize;
        if let Some(&buffer) = self.params.get(&key) {
            if buffer.bytes != values.len() * 4 {
                return Err(ModelError::Device(format!(
                    "a parameter of {} floats was first used with {} bytes",
                    values.len(),
                    buffer.bytes
                )));
            }
            return Ok(buffer);
        }
        if values.is_empty() {
            return Err(ModelError::Device("an empty parameter".into()));
        }
        let buffer = self.dev.alloc(values.len() * 4).map_err(failed)?;
        self.staging.clear();
        self.staging.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        if let Err(e) = self.dev.upload(&buffer, &self.staging) {
            let _ = self.dev.free(buffer);
            return Err(failed(e));
        }
        self.params.insert(key, buffer);
        self.weights_gen += 1;
        self.weight_bytes += buffer.bytes;
        Ok(buffer)
    }

    /// The device copy of a matrix the model widened to `f32`, as BF16: the model's `f32`
    /// values came from the checkpoint's BF16 bytes, so the re-encoding is exact and the
    /// product is the reference's to within the order of its additions.
    fn matrix(&mut self, values: &[f32], rows: usize, cols: usize) -> Result<Buffer, ModelError> {
        if rows == 0 || cols == 0 || values.len() != rows * cols {
            return Err(ModelError::Device(format!("{} values for a matrix of {rows} by {cols}", values.len())));
        }
        let key = values.as_ptr() as usize;
        if let Some(&buffer) = self.converted.get(&key) {
            if buffer.bytes != values.len() * 2 {
                return Err(ModelError::Device(format!(
                    "a matrix of {} values was first used with {} bytes",
                    values.len(),
                    buffer.bytes
                )));
            }
            return Ok(buffer);
        }
        self.staging.clear();
        self.staging.reserve(values.len() * 2);
        for &v in values {
            self.staging.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let buffer = self.dev.alloc(self.staging.len()).map_err(failed)?;
        if let Err(e) = self.dev.upload(&buffer, &self.staging) {
            let _ = self.dev.free(buffer);
            return Err(failed(e));
        }
        self.converted.insert(key, buffer);
        self.weights_gen += 1;
        self.weight_bytes += buffer.bytes;
        Ok(buffer)
    }

    /// Uploads the row-wise concatenation of `parts` (`(values, rows)` slices, each of `cols`
    /// columns) as one contiguous BF16 device buffer, keyed by `key`.
    fn fused_matrix(&mut self, key: usize, parts: &[(&[f32], usize)], cols: usize) -> Result<Buffer, ModelError> {
        let total_elems: usize = parts.iter().map(|&(v, _)| v.len()).sum();
        let expected_rows: usize = parts.iter().map(|&(_, r)| r).sum();
        if cols == 0 || expected_rows == 0 || total_elems != expected_rows * cols {
            return Err(ModelError::Device(format!(
                "{total_elems} values for fused matrix of {expected_rows} by {cols}"
            )));
        }
        if let Some(&buffer) = self.fused_matrices.get(&key) {
            if buffer.bytes != total_elems * 2 {
                return Err(ModelError::Device(format!(
                    "fused matrix of {total_elems} values was first used with {} bytes",
                    buffer.bytes
                )));
            }
            return Ok(buffer);
        }
        self.staging.clear();
        self.staging.reserve(total_elems * 2);
        for &(values, rows) in parts {
            if values.len() != rows * cols {
                return Err(ModelError::Device(format!("{} values for slice of {rows} by {cols}", values.len())));
            }
            for &v in values {
                self.staging.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        let buffer = self.dev.alloc(self.staging.len()).map_err(failed)?;
        if let Err(e) = self.dev.upload(&buffer, &self.staging) {
            let _ = self.dev.free(buffer);
            return Err(failed(e));
        }
        self.fused_matrices.insert(key, buffer);
        self.weights_gen += 1;
        self.weight_bytes += buffer.bytes;
        Ok(buffer)
    }

    /// `y = w * x` for one vector, on `Matmat`.
    fn product(&mut self, w: Buffer, rows: usize, cols: usize, x: &DevVec<'m>) -> Result<DevVec<'m>, ModelError> {
        let y = self.vec(rows)?;
        self.matmat
            .bf16(Bf16Matrix { buffer: &w, offset: 0, rows, cols }, x.buffer(), 1, y.buffer(), matmat_segs(cols))
            .map_err(failed)?;
        self.stats.borrow_mut().matmat += 1;
        Ok(y)
    }

    /// The grouped `1 + w` root-mean-square normalization over `hc` streams of `hidden`,
    /// through hyperconn's kernel.
    #[allow(clippy::too_many_arguments)]
    fn group_norm(
        &self,
        x: Floats,
        w: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), ModelError> {
        if hc == 0 || hidden == 0 || batch == 0 || eps < 0.0 || !eps.is_finite() {
            return Err(ModelError::Device(format!("{hc} streams of {hidden} for {batch} positions, eps {eps}")));
        }
        x.check(self.dev, "hc_group_norm", batch * hc * hidden).map_err(failed)?;
        w.check(self.dev, "hc_group_norm", hc * hidden).map_err(failed)?;
        out.check(self.dev, "hc_group_norm", batch * hc * hidden).map_err(failed)?;
        if x.overlaps(&out) || w.overlaps(&out) {
            return Err(ModelError::Device("hc_group_norm: the output overlaps an input".into()));
        }
        let (mut px, mut pw, mut po) = (x.address(), w.address(), out.address());
        let (mut s, mut h, mut e, mut b) = (hc as u32, hidden as u32, eps, batch as u32);
        let mut args = [ptr(&mut px), ptr(&mut pw), ptr(&mut po), num(&mut s), num(&mut h), real(&mut e), num(&mut b)];
        // SAFETY: the arguments match hc_group_norm(const float*, const float*, float*,
        // unsigned, unsigned, float, unsigned). One block of 256 threads per (position,
        // stream) reads `hidden` floats of `x` and of `w` and writes `hidden` to `out`, all
        // checked above.
        unsafe { self.group_norm.launch(((batch * hc) as u32, 1, 1), (256, 1, 1), &mut args) }
            .map_err(|e| ModelError::Device(e.to_string()))
    }

    /// `y = w * x` for `batch` vectors using a `Bf16Matrix` view (supports sub-slices of fused
    /// weight buffers with zero duplication).
    fn product_matrix_batch(
        &mut self,
        w: Bf16Matrix<'_>,
        x: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        let (rows, cols) = (w.rows, w.cols);
        let y = self.vec(batch * rows)?;
        if batch <= MATMAT_MAX_BATCH || !Bf16Tiles::takes(cols) {
            let mut done = 0usize;
            while done < batch {
                let step = (batch - done).min(MATMAT_MAX_BATCH);
                if done == 0 && step == batch {
                    self.matmat.bf16(w, x.buffer(), batch, y.buffer(), matmat_segs(cols)).map_err(failed)?;
                    self.stats.borrow_mut().matmat += 1;
                } else {
                    let sub_x = self.vec(step * cols)?;
                    let sub_y = self.vec(step * rows)?;
                    self.small
                        .copy(Floats { buffer: x.buffer(), at: done * cols, len: step * cols }, sub_x.floats())
                        .map_err(failed)?;
                    self.matmat.bf16(w, sub_x.buffer(), step, sub_y.buffer(), matmat_segs(cols)).map_err(failed)?;
                    self.stats.borrow_mut().matmat += 1;
                    self.small
                        .copy(sub_y.floats(), Floats { buffer: y.buffer(), at: done * rows, len: step * rows })
                        .map_err(failed)?;
                }
                done += step;
            }
            return Ok(y);
        }
        let packed = self.vec(Bf16Tiles::packed_bytes(cols, batch).div_ceil(4))?;
        self.tiles.pack(x.floats(), cols, batch, packed.buffer()).map_err(failed)?;
        self.tiles.product_wide(w, packed.buffer(), batch, y.floats()).map_err(failed)?;
        Ok(y)
    }

    /// `y = w * x` for `batch` vectors: uses `Matmat` up to `MATMAT_MAX_BATCH` and `Bf16Tiles`
    /// tensor cores for wider batches when `cols` is a multiple of 16.
    fn product_batch(
        &mut self,
        w: Buffer,
        rows: usize,
        cols: usize,
        x: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        self.product_matrix_batch(Bf16Matrix { buffer: &w, offset: 0, rows, cols }, x, batch)
    }

    /// Packs `batch` vectors of `cols` floats once for reuse across multiple `Bf16Tiles` products.
    fn pack_tiles(&self, x: &DevVec<'m>, cols: usize, batch: usize) -> Result<DevVec<'m>, ModelError> {
        let packed = self.vec(Bf16Tiles::packed_bytes(cols, batch).div_ceil(4))?;
        self.tiles.pack(x.floats(), cols, batch, packed.buffer()).map_err(failed)?;
        Ok(packed)
    }

    /// Multiplies a `Bf16Matrix` view by pre-packed `Bf16Tiles` inputs.
    fn product_matrix_packed(
        &self,
        w: Bf16Matrix<'_>,
        packed: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        let y = self.vec(batch * w.rows)?;
        self.tiles.product_wide(w, packed.buffer(), batch, y.floats()).map_err(failed)?;
        Ok(y)
    }

    /// Multiplies `w` by pre-packed `Bf16Tiles` inputs.
    fn product_packed(
        &self,
        w: Buffer,
        rows: usize,
        cols: usize,
        packed: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        self.product_matrix_packed(Bf16Matrix { buffer: &w, offset: 0, rows, cols }, packed, batch)
    }

    /// The PLE gate for `batch` tokens: one sigmoid weight per (stream, token), applied to `value`.
    #[allow(clippy::too_many_arguments)]
    fn gate_batch(
        &self,
        key: Floats,
        query: Floats,
        value: Floats,
        gated: Floats,
        hc: usize,
        hidden: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let what = "ple_gate";
        if hc == 0 || hidden == 0 || batch == 0 {
            return Err(ModelError::Device(format!("{hc} streams of {hidden} for {batch} tokens")));
        }
        key.check(self.dev, what, batch * hc * hidden).map_err(failed)?;
        query.check(self.dev, what, batch * hc * hidden).map_err(failed)?;
        value.check(self.dev, what, batch * hidden).map_err(failed)?;
        gated.check(self.dev, what, batch * hc * hidden).map_err(failed)?;
        if key.overlaps(&gated) || query.overlaps(&gated) || value.overlaps(&gated) {
            return Err(ModelError::Device(format!("{what}: the output overlaps an input")));
        }
        let (mut pk, mut pq, mut pv, mut po) = (key.address(), query.address(), value.address(), gated.address());
        let (mut s, mut h) = (hc as u32, hidden as u32);
        let mut args = [ptr(&mut pk), ptr(&mut pq), ptr(&mut pv), ptr(&mut po), num(&mut s), num(&mut h)];
        // SAFETY: the arguments match ple_gate(const float*, const float*, const float*,
        // float*, unsigned, unsigned). One block of 256 threads per (stream, token) reads
        // `hidden` floats of each input and writes `hidden` floats, all checked above.
        unsafe { self.ple_gate.launch((hc as u32, batch as u32, 1), (256, 1, 1), &mut args) }
            .map_err(|e| ModelError::Device(e.to_string()))
    }

    /// The PLE causal convolution for `batch` consecutive tokens, with its dilation and SiLU.
    #[allow(clippy::too_many_arguments)]
    fn conv_batch(
        &self,
        x: Floats,
        state: &Buffer,
        weight: Floats,
        out: Floats,
        channels: usize,
        kernel: usize,
        dilation: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let what = "ple_conv_batch";
        if channels == 0 || kernel == 0 || dilation == 0 || batch == 0 {
            return Err(ModelError::Device(format!(
                "{channels} channels, kernel {kernel}, dilation {dilation}, batch {batch}"
            )));
        }
        let taps = (kernel - 1) * dilation;
        x.check(self.dev, what, batch * channels).map_err(failed)?;
        weight.check(self.dev, what, channels * kernel).map_err(failed)?;
        out.check(self.dev, what, batch * channels).map_err(failed)?;
        let have = self.dev.size_of(state).map_err(failed)?;
        if have / 4 < channels * taps {
            return Err(ModelError::Device(format!(
                "{what}: a state of {have} bytes for {channels} channels of {taps} taps"
            )));
        }
        if x.overlaps(&out) || weight.overlaps(&out) {
            return Err(ModelError::Device(format!("{what}: the output overlaps an input")));
        }
        let (mut px, mut ps, mut pw, mut po) = (x.address(), state.handle, weight.address(), out.address());
        let (mut c, mut k, mut d, mut b) = (channels as u32, kernel as u32, dilation as u32, batch as u32);
        let mut args = [
            ptr(&mut px),
            ptr(&mut ps),
            ptr(&mut pw),
            ptr(&mut po),
            num(&mut c),
            num(&mut k),
            num(&mut d),
            num(&mut b),
        ];
        // SAFETY: the arguments match ple_conv_batch(const float*, float*, const float*,
        // float*, unsigned x4). One thread per channel reads `batch` values of `x`, `kernel`
        // weights, reads/updates its `taps` state floats, and writes `batch` outputs.
        unsafe { self.ple_conv_batch.launch(((channels as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
            .map_err(|e| ModelError::Device(e.to_string()))
    }

    /// The PLE gate: one sigmoid weight per stream, applied to the shared value.
    fn gate(
        &self,
        key: Floats,
        query: Floats,
        value: Floats,
        gated: Floats,
        hc: usize,
        hidden: usize,
    ) -> Result<(), ModelError> {
        self.gate_batch(key, query, value, gated, hc, hidden, 1)
    }

    /// The PLE causal convolution for one token, with its dilation and SiLU.
    #[allow(clippy::too_many_arguments)]
    fn conv_step(
        &self,
        x: Floats,
        state: &Buffer,
        weight: Floats,
        out: Floats,
        channels: usize,
        kernel: usize,
        dilation: usize,
    ) -> Result<(), ModelError> {
        let what = "ple_conv_step";
        if channels == 0 || kernel == 0 || dilation == 0 {
            return Err(ModelError::Device(format!("{channels} channels, kernel {kernel}, dilation {dilation}")));
        }
        let taps = (kernel - 1) * dilation;
        x.check(self.dev, what, channels).map_err(failed)?;
        weight.check(self.dev, what, channels * kernel).map_err(failed)?;
        out.check(self.dev, what, channels).map_err(failed)?;
        let have = self.dev.size_of(state).map_err(failed)?;
        if have / 4 < channels * taps {
            return Err(ModelError::Device(format!(
                "{what}: a state of {have} bytes for {} channels of {taps} taps",
                channels
            )));
        }
        if x.overlaps(&out) || weight.overlaps(&out) {
            return Err(ModelError::Device(format!("{what}: the output overlaps an input")));
        }
        let (mut px, mut ps, mut pw, mut po) = (x.address(), state.handle, weight.address(), out.address());
        let (mut c, mut k, mut d) = (channels as u32, kernel as u32, dilation as u32);
        let mut args = [ptr(&mut px), ptr(&mut ps), ptr(&mut pw), ptr(&mut po), num(&mut c), num(&mut k), num(&mut d)];
        // SAFETY: the arguments match ple_conv_step(const float*, float*, const float*,
        // float*, unsigned, unsigned, unsigned). One thread per channel reads one float of
        // `x`, `kernel` taps of its own channel, reads and writes its own `taps` floats of
        // the state (checked to hold `channels * taps`), and writes one float of `out`.
        unsafe { self.ple_conv.launch(((channels as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
            .map_err(|e| ModelError::Device(e.to_string()))
    }

    /// Multi-slot PLE causal convolution across `batch` independent sequence slots in one launch.
    #[allow(clippy::too_many_arguments)]
    fn conv_slots(
        &self,
        x: Floats,
        state_ptrs: &Buffer,
        weight: Floats,
        out: Floats,
        channels: usize,
        kernel: usize,
        dilation: usize,
        batch: usize,
    ) -> Result<(), ModelError> {
        let what = "ple_conv_slots";
        if channels == 0 || kernel == 0 || dilation == 0 || batch == 0 {
            return Err(ModelError::Device(format!(
                "{channels} channels, kernel {kernel}, dilation {dilation}, batch {batch}"
            )));
        }
        x.check(self.dev, what, batch * channels).map_err(failed)?;
        weight.check(self.dev, what, channels * kernel).map_err(failed)?;
        out.check(self.dev, what, batch * channels).map_err(failed)?;
        let have = self.dev.size_of(state_ptrs).map_err(failed)?;
        if have < batch * 8 {
            return Err(ModelError::Device(format!("{what}: state_ptrs has {have} bytes for {batch} slots")));
        }
        if x.overlaps(&out) || weight.overlaps(&out) {
            return Err(ModelError::Device(format!("{what}: the output overlaps an input")));
        }
        let (mut px, mut ps, mut pw, mut po) = (x.address(), state_ptrs.handle, weight.address(), out.address());
        let (mut c, mut k, mut d, mut b) = (channels as u32, kernel as u32, dilation as u32, batch as u32);
        let mut args = [
            ptr(&mut px),
            ptr(&mut ps),
            ptr(&mut pw),
            ptr(&mut po),
            num(&mut c),
            num(&mut k),
            num(&mut d),
            num(&mut b),
        ];
        // SAFETY: arguments match ple_conv_slots(const float*, const unsigned long long*, const float*,
        // float*, unsigned x4). Input, weight, output, and pointer table sizes are checked above;
        // caller guarantees each `state_ptrs[b]` points to a valid PLE conv buffer for `channels`.
        unsafe {
            self.ple_conv_slots.launch(((channels as u32).div_ceil(256), batch as u32, 1), (256, 1, 1), &mut args)
        }
        .map_err(|e| ModelError::Device(e.to_string()))
    }

    fn config(cfg: &Qwen4Config) -> qsa::Config {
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

    fn dims(cfg: &Qwen4Config) -> gdn::Dims {
        gdn::Dims {
            hidden: cfg.hidden_size,
            heads_k: cfg.linear_num_key_heads,
            heads_v: cfg.linear_num_value_heads,
            k_dim: cfg.linear_key_head_dim,
            v_dim: cfg.linear_value_head_dim,
            kernel: cfg.linear_conv_kernel_dim,
        }
    }

    /// One Gated DeltaNet layer for one position, in the order `dluth_kernels::gdn::layer`
    /// computes it: one fused input projection (`qkv + z + b + a`), the convolution, the
    /// delta-rule step, the gated normalization, and the output projection.
    fn gdn_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        state: usize,
        pos: usize,
        x: &DevVec<'m>,
    ) -> Result<DevVec<'m>, ModelError> {
        self.gdn_step_inner(cfg, w, state, pos, x, None)
    }

    fn gdn_step_inner(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        state: usize,
        pos: usize,
        x: &DevVec<'m>,
        d_pos: Option<&Buffer>,
    ) -> Result<DevVec<'m>, ModelError> {
        let d = Self::dims(cfg);
        let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
        let total_rows = conv_dim + value_dim + 2 * d.heads_v;
        let fused_in = self.fused_matrix(
            w.in_qkv.as_ptr() as usize,
            &[(&w.in_qkv, conv_dim), (&w.in_z, value_dim), (&w.in_b, d.heads_v), (&w.in_a, d.heads_v)],
            cfg.hidden_size,
        )?;
        let out_proj = self.matrix(&w.out_proj, cfg.hidden_size, value_dim)?;
        let conv_w = self.param(&w.conv)?;
        let a_log = self.param(&w.a_log)?;
        let dt_bias = self.param(&w.dt_bias)?;
        let norm = self.param(&w.norm)?;

        let packed_in = self.product(fused_in, total_rows, cfg.hidden_size, x)?;
        let qkv_f = Floats { buffer: packed_in.buffer(), at: 0, len: conv_dim };
        let z_f = Floats { buffer: packed_in.buffer(), at: conv_dim, len: value_dim };
        let b_f = Floats { buffer: packed_in.buffer(), at: conv_dim + value_dim, len: d.heads_v };
        let a_f = Floats { buffer: packed_in.buffer(), at: conv_dim + value_dim + d.heads_v, len: d.heads_v };
        let mixed = self.vec(conv_dim)?;
        if let Some(dp) = d_pos {
            self.gdn
                .conv_dpos(
                    &self.states[state],
                    qkv_f,
                    Floats::first(&conv_w, conv_dim * d.kernel),
                    mixed.floats(),
                    d,
                    dp,
                    0,
                    1,
                )
                .map_err(failed)?;
        } else {
            self.gdn
                .conv(
                    &self.states[state],
                    qkv_f,
                    Floats::first(&conv_w, conv_dim * d.kernel),
                    mixed.floats(),
                    d,
                    pos as u64,
                    1,
                )
                .map_err(failed)?;
        }
        let normed = self.vec(value_dim)?;
        self.gdn
            .recurrent_gated_norm(
                &self.states[state],
                mixed.floats(),
                a_f,
                b_f,
                z_f,
                total_rows,
                total_rows,
                Floats::first(&a_log, d.heads_v),
                Floats::first(&dt_bias, d.heads_v),
                Floats::first(&norm, d.v_dim),
                &[],
                normed.floats(),
                d,
                cfg.rms_norm_eps,
            )
            .map_err(failed)?;
        self.product(out_proj, cfg.hidden_size, value_dim, &normed)
    }

    fn embed_batch(&mut self, table: &[u8], tokens: &[u32], cfg: &Qwen4Config) -> Result<DevVec<'m>, ModelError> {
        let h = cfg.hidden_size;
        let row_bytes =
            h.checked_mul(2).ok_or_else(|| ModelError::Capacity(format!("a row of {h} values is too wide")))?;
        let batch = tokens.len();
        let mut values = Vec::with_capacity(batch * h);
        for &token in tokens {
            let start = (token as usize)
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
            let end = start
                .checked_add(row_bytes)
                .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
            let row = table.get(start..end).ok_or_else(|| {
                ModelError::Capacity(format!(
                    "token {token} is outside the embedding table of {} rows",
                    table.len() / row_bytes
                ))
            })?;
            for c in row.as_chunks::<2>().0 {
                values.push(bf16_to_f32(u16::from_le_bytes(*c)));
            }
        }
        let emb = self.upload_floats(&values)?;
        let out = self.vec(batch * cfg.hc_count * h)?;
        self.hyper
            .init_streams(Floats::first(emb.buffer(), batch * h), out.floats(), cfg.hc_count, batch)
            .map_err(failed)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn embed_batch_multimodal(
        &mut self,
        table: &[u8],
        tokens: &[u32],
        cfg: &Qwen4Config,
        image_embeds: &[f32],
        video_embeds: &[f32],
        img_cursor: &mut usize,
        vid_cursor: &mut usize,
    ) -> Result<DevVec<'m>, ModelError> {
        let Some(vis) = cfg.vision else {
            return Err(ModelError::Unsupported("this model has no vision configuration".into()));
        };
        let h = cfg.hidden_size;
        let row_bytes =
            h.checked_mul(2).ok_or_else(|| ModelError::Capacity(format!("a row of {h} values is too wide")))?;
        let batch = tokens.len();
        let mut values = Vec::with_capacity(batch * h);
        for &token in tokens {
            if token == vis.image_token_id {
                let row = &image_embeds[*img_cursor * h..(*img_cursor + 1) * h];
                *img_cursor += 1;
                values.extend_from_slice(row);
            } else if token == vis.video_token_id {
                let row = &video_embeds[*vid_cursor * h..(*vid_cursor + 1) * h];
                *vid_cursor += 1;
                values.extend_from_slice(row);
            } else {
                let start = (token as usize)
                    .checked_mul(row_bytes)
                    .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
                let end = start
                    .checked_add(row_bytes)
                    .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
                let row = table.get(start..end).ok_or_else(|| {
                    ModelError::Capacity(format!(
                        "token {token} is outside the embedding table of {} rows",
                        table.len() / row_bytes
                    ))
                })?;
                for c in row.as_chunks::<2>().0 {
                    values.push(bf16_to_f32(u16::from_le_bytes(*c)));
                }
            }
        }
        let emb = self.upload_floats(&values)?;
        let out = self.vec(batch * cfg.hc_count * h)?;
        self.hyper
            .init_streams(Floats::first(emb.buffer(), batch * h), out.floats(), cfg.hc_count, batch)
            .map_err(failed)?;
        Ok(out)
    }

    fn upload_mrope_pos(&mut self, pos_thw: &[[u32; 3]]) -> Result<Buffer, ModelError> {
        let bytes_len = pos_thw
            .len()
            .checked_mul(12)
            .ok_or_else(|| ModelError::Capacity("mRoPE position buffer overflows".into()))?;
        let alloc_len = bytes_len.max(12);
        let buf = match self.mrope_pos {
            Some(b) if b.bytes >= alloc_len => b,
            old => {
                if let Some(b) = old {
                    self.dev.synchronize().map_err(failed)?;
                    let _ = self.dev.free(b);
                }
                let cap = alloc_len.next_power_of_two().max(4096);
                let b = self.dev.alloc(cap).map_err(|e| ModelError::Capacity(e.to_string()))?;
                self.mrope_pos = Some(b);
                b
            }
        };
        let mut raw = Vec::with_capacity(bytes_len);
        for &[t, h, w] in pos_thw {
            raw.extend_from_slice(&t.to_le_bytes());
            raw.extend_from_slice(&h.to_le_bytes());
            raw.extend_from_slice(&w.to_le_bytes());
        }
        self.dev.upload(&buf, &raw).map_err(failed)?;
        self.stats.borrow_mut().copies_in += 1;
        Ok(buf)
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_step_batch(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights<'_>,
        pass: &mut CudaPass,
        window: &[u32],
        batch: usize,
        streams: &mut DevVec<'m>,
    ) -> Result<(), ModelError> {
        let Some(ple) = pass.ple.as_mut() else {
            return Err(ModelError::Device("a PLE layer has no convolution state".into()));
        };
        let heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
        if heads == 0 || !cfg.ple_embed_dim.is_multiple_of(heads) {
            return Err(ModelError::Device(format!("{} PLE columns for {heads} n-gram heads", cfg.ple_embed_dim)));
        }
        let width = cfg.ple_embed_dim / heads;
        let n = ple::Ngram {
            size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos_token_id,
            vocab_sizes: &w.vocab_sizes,
            offsets: &w.offsets,
            multipliers: &w.multipliers,
        };
        let mut ids = vec![0usize; window.len() * heads];
        ple::rows(window, &n, &mut ids);
        let start_id = (window.len() - batch) * heads;
        let batch_ids = &ids[start_id..];
        let mut embedding = vec![0f32; batch * cfg.ple_embed_dim];
        let Some(io) = self.ple_tables.get_mut(&ple.layer) else {
            return Err(ModelError::Device(format!("missing shared PLE table for layer {}", ple.layer)));
        };
        match io.mode() {
            crate::ple_io::PleMode::Mapped => match w.fp8_scale {
                None => ple::gather(&w.shards, w.rows_per_shard, width, batch_ids, &mut embedding),
                Some(scale) => ple::gather_fp8(&w.shards, w.rows_per_shard, width, scale, batch_ids, &mut embedding),
            },
            _ => io.gather(batch_ids, &mut embedding)?,
        }
        io.advise_if_due()?;

        let (conv_state, channels) = (self.ple_convs[ple.conv], ple.channels);
        let (hc, hidden, ple_dim) = (cfg.hc_count, cfg.hidden_size, cfg.ple_embed_dim);
        let (kernel, dilation) = (cfg.ple_conv_kernel_size, cfg.ngram_size);
        let hc_hidden = hc * hidden;
        let uploaded = self.upload_floats(&embedding)?;
        let key_proj = self.matrix(&w.key_proj, hc_hidden, ple_dim)?;
        let value_proj = self.matrix(&w.value_proj, hidden, ple_dim)?;
        let key_norm_w = self.param(&w.norm_key)?;
        let query_norm_w = self.param(&w.norm_query)?;
        let conv_norm_w = self.param(&w.norm_conv)?;
        let conv_w = self.param(&w.conv)?;

        let (key, value) = if batch > MATMAT_MAX_BATCH && Bf16Tiles::takes(ple_dim) {
            let packed = self.pack_tiles(&uploaded, ple_dim, batch)?;
            (
                self.product_packed(key_proj, hc_hidden, ple_dim, &packed, batch)?,
                self.product_packed(value_proj, hidden, ple_dim, &packed, batch)?,
            )
        } else {
            (
                self.product_batch(key_proj, hc_hidden, ple_dim, &uploaded, batch)?,
                self.product_batch(value_proj, hidden, ple_dim, &uploaded, batch)?,
            )
        };
        let key_normed = self.vec(batch * hc_hidden)?;
        let query_normed = self.vec(batch * hc_hidden)?;
        self.group_norm(
            key.floats(),
            Floats::first(&key_norm_w, hc_hidden),
            key_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        self.group_norm(
            streams.floats(),
            Floats::first(&query_norm_w, hc_hidden),
            query_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        let gated = self.vec(batch * hc_hidden)?;
        self.gate_batch(key_normed.floats(), query_normed.floats(), value.floats(), gated.floats(), hc, hidden, batch)?;
        let gated_normed = self.vec(batch * hc_hidden)?;
        self.group_norm(
            gated.floats(),
            Floats::first(&conv_norm_w, hc_hidden),
            gated_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        let convolved = self.vec(batch * hc_hidden)?;
        self.conv_batch(
            gated_normed.floats(),
            &conv_state,
            Floats::first(&conv_w, channels * kernel),
            convolved.floats(),
            channels,
            kernel,
            dilation,
            batch,
        )?;
        let out = self.vec(batch * channels)?;
        self.small.add(gated.floats(), convolved.floats(), out.floats()).map_err(failed)?;
        let sum = self.vec(batch * channels)?;
        self.small.add(streams.floats(), out.floats(), sum.floats()).map_err(failed)?;
        *streams = sum;
        Ok(())
    }

    fn gather_ple_slots(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights<'_>,
        steps: &[SlotStep<'_, CudaPass>],
        layer_idx: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let batch = steps.len();
        let heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
        if heads == 0 || !cfg.ple_embed_dim.is_multiple_of(heads) {
            return Err(ModelError::Device(format!("{} PLE columns for {heads} n-gram heads", cfg.ple_embed_dim)));
        }
        let width = cfg.ple_embed_dim / heads;
        let n = ple::Ngram {
            size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos_token_id,
            vocab_sizes: &w.vocab_sizes,
            offsets: &w.offsets,
            multipliers: &w.multipliers,
        };
        let mut batch_ids = Vec::with_capacity(batch * heads);
        let mut ple_layer = None;
        for step in steps {
            let Some(ple_state) = step.passes[layer_idx].ple.as_ref() else {
                return Err(ModelError::Device("a PLE layer has no convolution state".into()));
            };
            if step.window.is_empty() {
                return Err(ModelError::Device("a PLE layer was stepped with no window".into()));
            }
            ple_layer = Some(ple_state.layer);
            let mut ids = vec![0usize; step.window.len() * heads];
            ple::rows(step.window, &n, &mut ids);
            batch_ids.extend_from_slice(&ids[(step.window.len() - 1) * heads..]);
        }
        let ple_layer = ple_layer.expect("batch >= 2");
        let mut embedding = vec![0f32; batch * cfg.ple_embed_dim];
        let Some(io) = self.ple_tables.get_mut(&ple_layer) else {
            return Err(ModelError::Device(format!("missing shared PLE table for layer {ple_layer}")));
        };
        match io.mode() {
            crate::ple_io::PleMode::Mapped => match w.fp8_scale {
                None => ple::gather(&w.shards, w.rows_per_shard, width, &batch_ids, &mut embedding),
                Some(scale) => ple::gather_fp8(&w.shards, w.rows_per_shard, width, scale, &batch_ids, &mut embedding),
            },
            _ => io.gather(&batch_ids, &mut embedding)?,
        }
        io.advise_if_due()?;
        Ok(embedding)
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_step_batch_slots_from_buf(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights<'_>,
        batch: usize,
        uploaded: &Buffer,
        state_ptrs: &Buffer,
        streams: &mut DevVec<'m>,
    ) -> Result<(), ModelError> {
        let (hc, hidden, ple_dim) = (cfg.hc_count, cfg.hidden_size, cfg.ple_embed_dim);
        let (kernel, dilation) = (cfg.ple_conv_kernel_size, cfg.ngram_size);
        let hc_hidden = hc * hidden;
        let channels = hc_hidden;
        let key_proj = self.matrix(&w.key_proj, hc_hidden, ple_dim)?;
        let value_proj = self.matrix(&w.value_proj, hidden, ple_dim)?;
        let key_norm_w = self.param(&w.norm_key)?;
        let query_norm_w = self.param(&w.norm_query)?;
        let conv_norm_w = self.param(&w.norm_conv)?;
        let conv_w = self.param(&w.conv)?;

        let (key, value) = if batch > MATMAT_MAX_BATCH && Bf16Tiles::takes(ple_dim) {
            let packed = self.vec(Bf16Tiles::packed_bytes(ple_dim, batch).div_ceil(4))?;
            self.tiles
                .pack(Floats::first(uploaded, batch * ple_dim), ple_dim, batch, packed.buffer())
                .map_err(failed)?;
            (
                self.product_packed(key_proj, hc_hidden, ple_dim, &packed, batch)?,
                self.product_packed(value_proj, hidden, ple_dim, &packed, batch)?,
            )
        } else {
            let key = self.vec(batch * hc_hidden)?;
            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &key_proj, offset: 0, rows: hc_hidden, cols: ple_dim },
                    uploaded,
                    batch,
                    key.buffer(),
                    matmat_segs(ple_dim),
                )
                .map_err(failed)?;
            let value = self.vec(batch * hidden)?;
            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &value_proj, offset: 0, rows: hidden, cols: ple_dim },
                    uploaded,
                    batch,
                    value.buffer(),
                    matmat_segs(ple_dim),
                )
                .map_err(failed)?;
            self.stats.borrow_mut().matmat += 2;
            (key, value)
        };
        let key_normed = self.vec(batch * hc_hidden)?;
        let query_normed = self.vec(batch * hc_hidden)?;
        self.group_norm(
            key.floats(),
            Floats::first(&key_norm_w, hc_hidden),
            key_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        self.group_norm(
            streams.floats(),
            Floats::first(&query_norm_w, hc_hidden),
            query_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        let gated = self.vec(batch * hc_hidden)?;
        self.gate_batch(key_normed.floats(), query_normed.floats(), value.floats(), gated.floats(), hc, hidden, batch)?;
        let gated_normed = self.vec(batch * hc_hidden)?;
        self.group_norm(
            gated.floats(),
            Floats::first(&conv_norm_w, hc_hidden),
            gated_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        let convolved = self.vec(batch * hc_hidden)?;
        self.conv_slots(
            gated_normed.floats(),
            state_ptrs,
            Floats::first(&conv_w, channels * kernel),
            convolved.floats(),
            channels,
            kernel,
            dilation,
            batch,
        )?;
        let out = self.vec(batch * channels)?;
        self.small.add(gated.floats(), convolved.floats(), out.floats()).map_err(failed)?;
        let sum = self.vec(batch * channels)?;
        self.small.add(streams.floats(), out.floats(), sum.floats()).map_err(failed)?;
        *streams = sum;
        Ok(())
    }

    /// Runs a PLE layer across `steps.len()` independent sequence slots, sharing one
    /// `key_proj` / `value_proj` weight read across the batch and updating every slot's
    /// causal convolution state in a single `ple_conv_slots` launch.
    #[allow(clippy::too_many_arguments)]
    fn ple_step_batch_slots(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights<'_>,
        steps: &mut [SlotStep<'_, CudaPass>],
        layer_idx: usize,
        streams: &mut DevVec<'m>,
    ) -> Result<(), ModelError> {
        let batch = steps.len();
        let embedding = self.gather_ple_slots(cfg, w, steps, layer_idx)?;
        let uploaded = self.upload_floats(&embedding)?;
        let state_ptrs_buf = self.vec(batch * 2)?;
        self.staging.clear();
        self.staging.reserve(batch * 8);
        for step in steps.iter() {
            let Some(ple_state) = step.passes[layer_idx].ple.as_ref() else {
                return Err(ModelError::Device("a PLE layer has no convolution state".into()));
            };
            self.staging.extend_from_slice(&self.ple_convs[ple_state.conv].handle.to_le_bytes());
        }
        self.dev.upload(state_ptrs_buf.buffer(), &self.staging).map_err(failed)?;
        self.ple_step_batch_slots_from_buf(cfg, w, batch, uploaded.buffer(), state_ptrs_buf.buffer(), streams)
    }

    fn hc_mix_batch(
        &mut self,
        cfg: &Qwen4Config,
        mixer: &Mixer,
        streams: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        let (hc, hidden, lowrank) = (cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank);
        let hc_hidden = hc * hidden;
        let norm = self.param(&mixer.norm)?;
        let up = self.matrix(&mixer.up, hc_hidden, lowrank)?;
        let normed = self.vec(batch * hc_hidden)?;
        self.group_norm(
            streams.floats(),
            Floats::first(&norm, hc_hidden),
            normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        let has_block = !mixer.block.is_empty();
        let down_bytes = lowrank * hc_hidden * 2;
        let fused_down_block = if has_block && down_bytes.is_multiple_of(32) {
            Some(self.fused_matrix(
                mixer.down.as_ptr() as usize,
                &[(&mixer.down, lowrank), (&mixer.block, hc)],
                hc_hidden,
            )?)
        } else {
            None
        };
        if batch <= MATMAT_MAX_BATCH && hc <= 8 {
            let block_rows = if has_block { hc } else { 0 };
            let down_block = match fused_down_block {
                Some(b) => b,
                None if has_block => self.fused_matrix(
                    mixer.down.as_ptr() as usize,
                    &[(&mixer.down, lowrank), (&mixer.block, hc)],
                    hc_hidden,
                )?,
                None => self.matrix(&mixer.down, lowrank, hc_hidden)?,
            };
            let low = self.vec(batch * lowrank)?;
            let logits = if has_block { Some(self.vec(batch * hc)?) } else { None };
            self.hyper
                .down_block_silu_bf16(
                    &down_block,
                    normed.floats(),
                    low.floats(),
                    logits.as_ref().map(|v| v.floats()),
                    lowrank,
                    block_rows,
                    hc_hidden,
                    hc,
                    batch,
                )
                .map_err(failed)?;
            self.last_hc_logits = logits.map(|l| (streams.buffer().handle, mixer.norm.as_ptr() as usize, batch, l));
            let out = self.vec(batch * hidden)?;
            self.hyper
                .up_sigmoid_mean_bf16(&up, low.floats(), normed.floats(), out.floats(), hc, hidden, lowrank, batch)
                .map_err(failed)?;
            return Ok(out);
        }
        let low = match fused_down_block {
            Some(ref db) => {
                let total_rows = lowrank + hc;
                let fused_out = self.product_matrix_batch(
                    Bf16Matrix { buffer: db, offset: 0, rows: total_rows, cols: hc_hidden },
                    &normed,
                    batch,
                )?;
                let low = self.vec(batch * lowrank)?;
                let logits = self.vec(batch * hc)?;
                self.hyper
                    .split_down_block_silu(fused_out.floats(), low.floats(), logits.floats(), lowrank, hc, hc, batch)
                    .map_err(failed)?;
                self.last_hc_logits = Some((streams.buffer().handle, mixer.norm.as_ptr() as usize, batch, logits));
                low
            }
            None => {
                let down = self.matrix(&mixer.down, lowrank, hc_hidden)?;
                let low = self.product_batch(down, lowrank, hc_hidden, &normed, batch)?;
                self.hyper.apply_act_inplace(low.floats(), 1.0 / hc as f32, 1).map_err(failed)?;
                low
            }
        };
        let out = self.vec(batch * hidden)?;
        if hidden.is_multiple_of(16) && lowrank.is_multiple_of(16) && up.handle.is_multiple_of(16) {
            self.hyper
                .up_sigmoid_mean_bf16_wide(&up, low.floats(), normed.floats(), out.floats(), hc, hidden, lowrank, batch)
                .map_err(failed)?;
            return Ok(out);
        }
        let weights = self.product_batch(up, hc_hidden, lowrank, &low, batch)?;
        self.hyper.apply_act_inplace(weights.floats(), 1.0, 2).map_err(failed)?;
        self.hyper.mean(weights.floats(), normed.floats(), out.floats(), hc, hidden, batch).map_err(failed)?;
        Ok(out)
    }

    fn hc_inject_batch(
        &mut self,
        cfg: &Qwen4Config,
        mixer: &Mixer,
        streams: &DevVec<'m>,
        y: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        let (hc, hidden, lowrank) = (cfg.hc_count, cfg.hidden_size, cfg.hc_lowrank);
        let hc_hidden = hc * hidden;
        let cached = self.last_hc_logits.take();
        let logits = match cached {
            Some((h, norm_ptr, b, logits))
                if h == streams.buffer().handle && norm_ptr == mixer.norm.as_ptr() as usize && b == batch =>
            {
                logits
            }
            _ => {
                let norm = self.param(&mixer.norm)?;
                let normed = self.vec(batch * hc_hidden)?;
                self.group_norm(
                    streams.floats(),
                    Floats::first(&norm, hc_hidden),
                    normed.floats(),
                    hc,
                    hidden,
                    batch,
                    cfg.rms_norm_eps,
                )?;
                let down_bytes = lowrank * hc_hidden * 2;
                if down_bytes.is_multiple_of(32) {
                    let db = self.fused_matrix(
                        mixer.down.as_ptr() as usize,
                        &[(&mixer.down, lowrank), (&mixer.block, hc)],
                        hc_hidden,
                    )?;
                    self.product_matrix_batch(
                        Bf16Matrix { buffer: &db, offset: down_bytes, rows: hc, cols: hc_hidden },
                        &normed,
                        batch,
                    )?
                } else {
                    let block = self.matrix(&mixer.block, hc, hc_hidden)?;
                    self.product_batch(block, hc, hc_hidden, &normed, batch)?
                }
            }
        };
        let out = self.vec(batch * hc_hidden)?;
        self.hyper
            .inject_logits(streams.floats(), y.floats(), logits.floats(), out.floats(), hc, hidden, batch)
            .map_err(failed)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_step_batch(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        state: usize,
        pos: usize,
        x: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        let d = Self::dims(cfg);
        let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
        let qkv_bytes = conv_dim * cfg.hidden_size * 2;
        let z_bytes = value_dim * cfg.hidden_size * 2;
        let b_bytes = d.heads_v * cfg.hidden_size * 2;
        let pack_aligned = qkv_bytes.is_multiple_of(32) && z_bytes.is_multiple_of(32) && b_bytes.is_multiple_of(32);
        let out_proj = self.matrix(&w.out_proj, cfg.hidden_size, value_dim)?;
        let conv_w = self.param(&w.conv)?;
        let a_log = self.param(&w.a_log)?;
        let dt_bias = self.param(&w.dt_bias)?;
        let norm = self.param(&w.norm)?;

        let (qkv, z, b, a) = if pack_aligned {
            let total_rows = conv_dim + value_dim + 2 * d.heads_v;
            let fused_in = self.fused_matrix(
                w.in_qkv.as_ptr() as usize,
                &[(&w.in_qkv, conv_dim), (&w.in_z, value_dim), (&w.in_b, d.heads_v), (&w.in_a, d.heads_v)],
                cfg.hidden_size,
            )?;
            let fused_out = self.product_batch(fused_in, total_rows, cfg.hidden_size, x, batch)?;
            let qkv = self.vec(batch * conv_dim)?;
            let z = self.vec(batch * value_dim)?;
            let b = self.vec(batch * d.heads_v)?;
            let a = self.vec(batch * d.heads_v)?;
            self.gdn
                .split_in(fused_out.floats(), qkv.floats(), z.floats(), b.floats(), a.floats(), d, batch)
                .map_err(failed)?;
            (qkv, z, b, a)
        } else {
            let in_qkv = self.matrix(&w.in_qkv, conv_dim, cfg.hidden_size)?;
            let in_z = self.matrix(&w.in_z, value_dim, cfg.hidden_size)?;
            let in_b = self.matrix(&w.in_b, d.heads_v, cfg.hidden_size)?;
            let in_a = self.matrix(&w.in_a, d.heads_v, cfg.hidden_size)?;
            if batch > MATMAT_MAX_BATCH && Bf16Tiles::takes(cfg.hidden_size) {
                let packed = self.pack_tiles(x, cfg.hidden_size, batch)?;
                (
                    self.product_packed(in_qkv, conv_dim, cfg.hidden_size, &packed, batch)?,
                    self.product_packed(in_z, value_dim, cfg.hidden_size, &packed, batch)?,
                    self.product_packed(in_b, d.heads_v, cfg.hidden_size, &packed, batch)?,
                    self.product_packed(in_a, d.heads_v, cfg.hidden_size, &packed, batch)?,
                )
            } else {
                (
                    self.product_batch(in_qkv, conv_dim, cfg.hidden_size, x, batch)?,
                    self.product_batch(in_z, value_dim, cfg.hidden_size, x, batch)?,
                    self.product_batch(in_b, d.heads_v, cfg.hidden_size, x, batch)?,
                    self.product_batch(in_a, d.heads_v, cfg.hidden_size, x, batch)?,
                )
            }
        };
        let mixed = self.vec(batch * conv_dim)?;
        self.gdn
            .conv_long(
                &self.states[state],
                qkv.floats(),
                Floats::first(&conv_w, conv_dim * d.kernel),
                mixed.floats(),
                d,
                pos as u64,
                batch,
            )
            .map_err(failed)?;
        let core = self.vec(batch * value_dim)?;
        self.gdn
            .recurrent_chunked(
                &self.states[state],
                mixed.floats(),
                a.floats(),
                b.floats(),
                Floats::first(&a_log, d.heads_v),
                Floats::first(&dt_bias, d.heads_v),
                core.floats(),
                d,
            )
            .map_err(failed)?;
        let normed = self.vec(batch * value_dim)?;
        self.gdn
            .gated_norm(
                core.floats(),
                z.floats(),
                Floats::first(&norm, d.v_dim),
                normed.floats(),
                d.heads_v,
                d.v_dim,
                cfg.rms_norm_eps,
            )
            .map_err(failed)?;
        self.product_batch(out_proj, cfg.hidden_size, value_dim, &normed, batch)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_step_batch_slots_inner(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        steps: &mut [SlotStep<'_, CudaPass>],
        layer_idx: usize,
        x: &DevVec<'m>,
        ring_ptrs: &Buffer,
        state_ptrs: &Buffer,
        d_pos: &Buffer,
    ) -> Result<DevVec<'m>, ModelError> {
        let batch = steps.len();
        let d = Self::dims(cfg);
        let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
        let total_rows = conv_dim + value_dim + 2 * d.heads_v;
        let fused_in = self.fused_matrix(
            w.in_qkv.as_ptr() as usize,
            &[(&w.in_qkv, conv_dim), (&w.in_z, value_dim), (&w.in_b, d.heads_v), (&w.in_a, d.heads_v)],
            cfg.hidden_size,
        )?;
        let out_proj = self.matrix(&w.out_proj, cfg.hidden_size, value_dim)?;
        let conv_w = self.param(&w.conv)?;
        let a_log = self.param(&w.a_log)?;
        let dt_bias = self.param(&w.dt_bias)?;
        let norm = self.param(&w.norm)?;

        let packed_in = self.product_batch(fused_in, total_rows, cfg.hidden_size, x, batch)?;
        let mixed = self.vec(batch * conv_dim)?;
        let normed = self.vec(batch * value_dim)?;
        let qkv_span = (batch - 1) * total_rows + conv_dim;
        self.gdn
            .conv_slots(
                ring_ptrs,
                d_pos,
                Floats { buffer: packed_in.buffer(), at: 0, len: qkv_span },
                total_rows,
                Floats::first(&conv_w, conv_dim * d.kernel),
                mixed.floats(),
                d,
                batch,
            )
            .map_err(failed)?;
        let ab_span = (batch - 1) * total_rows + d.heads_v;
        let z_span = (batch - 1) * total_rows + value_dim;
        self.gdn
            .recurrent_gated_norm_slots(
                state_ptrs,
                mixed.floats(),
                Floats { buffer: packed_in.buffer(), at: conv_dim + value_dim + d.heads_v, len: ab_span },
                Floats { buffer: packed_in.buffer(), at: conv_dim + value_dim, len: ab_span },
                Floats { buffer: packed_in.buffer(), at: conv_dim, len: z_span },
                total_rows,
                total_rows,
                Floats::first(&a_log, d.heads_v),
                Floats::first(&dt_bias, d.heads_v),
                Floats::first(&norm, d.v_dim),
                normed.floats(),
                d,
                batch,
                cfg.rms_norm_eps,
            )
            .map_err(failed)?;
        for step in steps.iter_mut() {
            step.passes[layer_idx].positions += 1;
        }
        self.product_batch(out_proj, cfg.hidden_size, value_dim, &normed, batch)
    }

    /// Runs a GDN linear-attention layer across `steps.len()` independent sequence slots,
    /// sharing one input projection and one output projection weight read across the batch
    /// and advancing every slot's conv1d ring and recurrent state in two fused launches.
    fn gdn_step_batch_slots(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        steps: &mut [SlotStep<'_, CudaPass>],
        layer_idx: usize,
        x: &DevVec<'m>,
    ) -> Result<DevVec<'m>, ModelError> {
        let batch = steps.len();
        let ring_ptrs = self.vec(batch * 2)?;
        let state_ptrs = self.vec(batch * 2)?;
        let d_pos = self.vec(batch * 2)?;
        let mut ring_raw = Vec::with_capacity(batch * 8);
        let mut state_raw = Vec::with_capacity(batch * 8);
        let mut pos_raw = Vec::with_capacity(batch * 8);
        for step in steps.iter() {
            let pass = &step.passes[layer_idx];
            let Some((state, _)) = pass.state else {
                return Err(ModelError::Device("a linear layer has no recurrent state".into()));
            };
            ring_raw.extend_from_slice(&self.states[state].conv.handle.to_le_bytes());
            state_raw.extend_from_slice(&self.states[state].recurrent.handle.to_le_bytes());
            pos_raw.extend_from_slice(&(pass.positions as u64).to_le_bytes());
        }
        self.dev.upload(ring_ptrs.buffer(), &ring_raw).map_err(failed)?;
        self.dev.upload(state_ptrs.buffer(), &state_raw).map_err(failed)?;
        self.dev.upload(d_pos.buffer(), &pos_raw).map_err(failed)?;
        self.gdn_step_batch_slots_inner(
            cfg,
            w,
            steps,
            layer_idx,
            x,
            ring_ptrs.buffer(),
            state_ptrs.buffer(),
            d_pos.buffer(),
        )
    }

    /// Runs a QSA full-attention layer across `steps.len()` independent sequence slots,
    /// sharing one fused QKV+indexer input projection and one `o_proj` weight read across the
    /// batch while attending each slot against its own paged KV cache and sparse indexer.
    fn full_attention_batch_slots(
        &mut self,
        w: &QsaWeights,
        steps: &mut [SlotStep<'_, CudaPass>],
        layer_idx: usize,
        x: &DevVec<'m>,
    ) -> Result<DevVec<'m>, ModelError> {
        self.full_attention_batch_slots_inner(w, steps, layer_idx, x, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attention_batch_slots_inner(
        &mut self,
        w: &QsaWeights,
        steps: &mut [SlotStep<'_, CudaPass>],
        layer_idx: usize,
        x: &DevVec<'m>,
        d_pos: Option<&Buffer>,
        d_rope_pos: Option<&Buffer>,
        slot_caps: Option<&[usize]>,
    ) -> Result<DevVec<'m>, ModelError> {
        let batch = steps.len();
        let Some((_, c)) = steps[0].passes[layer_idx].cache else {
            return Err(ModelError::Device("a full layer has no key cache".into()));
        };
        let q_width = c.heads * c.head_dim;
        let kv_width = c.kv_heads * c.head_dim;
        let qk_width = (c.indexer_heads + 1) * c.indexer_head_dim;
        let total_rows = 2 * q_width + 2 * kv_width + qk_width;
        let q_bytes = 2 * q_width * c.hidden * 2;
        let kv_bytes = kv_width * c.hidden * 2;
        let packed = self.fused_matrix(
            w.q_proj.as_ptr() as usize,
            &[(&w.q_proj, 2 * q_width), (&w.k_proj, kv_width), (&w.v_proj, kv_width), (&w.index_qk_proj, qk_width)],
            c.hidden,
        )?;
        let o_proj = self.matrix(&w.o_proj, c.hidden, q_width)?;
        let q_norm = self.param(&w.q_norm)?;
        let k_norm = self.param(&w.k_norm)?;
        let index_q_norm = self.param(&w.index_q_norm)?;
        let index_k_norm = self.param(&w.index_k_norm)?;

        let fused_out = self.product_batch(packed, total_rows, c.hidden, x, batch)?;
        let weights = qsa::Weights {
            q_proj: Bf16Matrix { buffer: &packed, offset: 0, rows: 2 * q_width, cols: c.hidden },
            k_proj: Bf16Matrix { buffer: &packed, offset: q_bytes, rows: kv_width, cols: c.hidden },
            v_proj: Bf16Matrix { buffer: &packed, offset: q_bytes + kv_bytes, rows: kv_width, cols: c.hidden },
            o_proj: Bf16Matrix { buffer: &o_proj, offset: 0, rows: c.hidden, cols: q_width },
            index_qk_proj: Bf16Matrix {
                buffer: &packed,
                offset: q_bytes + 2 * kv_bytes,
                rows: qk_width,
                cols: c.hidden,
            },
            q_norm: &q_norm,
            k_norm: &k_norm,
            index_q_norm: &index_q_norm,
            index_k_norm: &index_k_norm,
        };

        let attended = self.vec(batch * q_width)?;
        for (b, step) in steps.iter().enumerate() {
            let Some((cache_idx, slot_cfg)) = step.passes[layer_idx].cache else {
                return Err(ModelError::Device("a full layer has no key cache".into()));
            };
            let row_off = b * total_rows;
            let qg = Floats { buffer: fused_out.buffer(), at: row_off, len: 2 * q_width };
            let k_raw = Floats { buffer: fused_out.buffer(), at: row_off + 2 * q_width, len: kv_width };
            let v_raw = Floats { buffer: fused_out.buffer(), at: row_off + 2 * q_width + kv_width, len: kv_width };
            let qk = Floats { buffer: fused_out.buffer(), at: row_off + 2 * q_width + 2 * kv_width, len: qk_width };
            let att_row = Floats { buffer: attended.buffer(), at: b * q_width, len: q_width };
            let dpos_addr = d_pos.map_or(0, |buf| buf.handle + (b * 8) as u64);
            let drope_addr = d_rope_pos.map_or(0, |buf| buf.handle + (b * 8) as u64);
            let cap = slot_caps.map(|caps| caps[b]);
            self.qsa
                .attend_one_projected_dpos(
                    &mut self.caches[cache_idx],
                    qg,
                    k_raw,
                    v_raw,
                    qk,
                    &weights,
                    slot_cfg,
                    step.pos,
                    step.rope_pos,
                    att_row,
                    dpos_addr,
                    drope_addr,
                    cap,
                )
                .map_err(failed)?;
        }
        self.product_batch(o_proj, c.hidden, q_width, &attended, batch)
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attention_batch(
        &mut self,
        w: &QsaWeights,
        pass: &mut CudaPass,
        x: &DevVec<'m>,
        pos: usize,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        self.full_attention_batch_inner(w, pass, x, pos, pos, batch, None, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attention_batch_shifted(
        &mut self,
        w: &QsaWeights,
        pass: &mut CudaPass,
        x: &DevVec<'m>,
        pos: usize,
        rope_pos: usize,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        self.full_attention_batch_inner(w, pass, x, pos, rope_pos, batch, None, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attention_batch_mrope(
        &mut self,
        w: &QsaWeights,
        pass: &mut CudaPass,
        x: &DevVec<'m>,
        pos: usize,
        batch: usize,
        mrope: qsa::MropeArgs<'_>,
    ) -> Result<DevVec<'m>, ModelError> {
        self.full_attention_batch_inner(w, pass, x, pos, pos, batch, None, None, None, Some(mrope))
    }

    #[allow(clippy::too_many_arguments)]
    fn full_attention_batch_inner(
        &mut self,
        w: &QsaWeights,
        pass: &mut CudaPass,
        x: &DevVec<'m>,
        pos: usize,
        rope_pos: usize,
        batch: usize,
        d_pos: Option<&Buffer>,
        d_rope_pos: Option<&Buffer>,
        score_blocks_cap: Option<usize>,
        mrope: Option<qsa::MropeArgs<'_>>,
    ) -> Result<DevVec<'m>, ModelError> {
        let Some((cache, config)) = pass.cache else {
            return Err(ModelError::Device("a full layer has no key cache".into()));
        };
        let c = config;
        let q_width = c.heads * c.head_dim;
        let kv_width = c.kv_heads * c.head_dim;
        let qk_width = (c.indexer_heads + 1) * c.indexer_head_dim;
        let q_bytes = 2 * q_width * c.hidden * 2;
        let kv_bytes = kv_width * c.hidden * 2;
        let pack_aligned = q_bytes.is_multiple_of(32) && kv_bytes.is_multiple_of(32);
        let o_proj = self.matrix(&w.o_proj, c.hidden, q_width)?;
        let q_norm = self.param(&w.q_norm)?;
        let k_norm = self.param(&w.k_norm)?;
        let index_q_norm = self.param(&w.index_q_norm)?;
        let index_k_norm = self.param(&w.index_k_norm)?;
        let out = self.vec(batch * c.hidden)?;
        if pack_aligned {
            let packed = self.fused_matrix(
                w.q_proj.as_ptr() as usize,
                &[(&w.q_proj, 2 * q_width), (&w.k_proj, kv_width), (&w.v_proj, kv_width), (&w.index_qk_proj, qk_width)],
                c.hidden,
            )?;
            let weights = qsa::Weights {
                q_proj: Bf16Matrix { buffer: &packed, offset: 0, rows: 2 * q_width, cols: c.hidden },
                k_proj: Bf16Matrix { buffer: &packed, offset: q_bytes, rows: kv_width, cols: c.hidden },
                v_proj: Bf16Matrix { buffer: &packed, offset: q_bytes + kv_bytes, rows: kv_width, cols: c.hidden },
                o_proj: Bf16Matrix { buffer: &o_proj, offset: 0, rows: c.hidden, cols: q_width },
                index_qk_proj: Bf16Matrix {
                    buffer: &packed,
                    offset: q_bytes + 2 * kv_bytes,
                    rows: qk_width,
                    cols: c.hidden,
                },
                q_norm: &q_norm,
                k_norm: &k_norm,
                index_q_norm: &index_q_norm,
                index_k_norm: &index_k_norm,
            };
            if let Some(m) = mrope {
                self.qsa
                    .step_mrope(&mut self.caches[cache], x.floats(), &weights, config, pos, batch, out.floats(), m)
                    .map_err(failed)?;
            } else {
                self.qsa
                    .step_with_dpos_shifted(
                        &mut self.caches[cache],
                        x.floats(),
                        &weights,
                        config,
                        pos,
                        rope_pos,
                        batch,
                        out.floats(),
                        d_pos,
                        d_rope_pos,
                        score_blocks_cap,
                    )
                    .map_err(failed)?;
            }
        } else {
            let q_proj = self.matrix(&w.q_proj, 2 * q_width, c.hidden)?;
            let k_proj = self.matrix(&w.k_proj, kv_width, c.hidden)?;
            let v_proj = self.matrix(&w.v_proj, kv_width, c.hidden)?;
            let index_qk = self.matrix(&w.index_qk_proj, qk_width, c.hidden)?;
            let weights = qsa::Weights {
                q_proj: Bf16Matrix { buffer: &q_proj, offset: 0, rows: 2 * q_width, cols: c.hidden },
                k_proj: Bf16Matrix { buffer: &k_proj, offset: 0, rows: kv_width, cols: c.hidden },
                v_proj: Bf16Matrix { buffer: &v_proj, offset: 0, rows: kv_width, cols: c.hidden },
                o_proj: Bf16Matrix { buffer: &o_proj, offset: 0, rows: c.hidden, cols: q_width },
                index_qk_proj: Bf16Matrix { buffer: &index_qk, offset: 0, rows: qk_width, cols: c.hidden },
                q_norm: &q_norm,
                k_norm: &k_norm,
                index_q_norm: &index_q_norm,
                index_k_norm: &index_k_norm,
            };
            if let Some(m) = mrope {
                self.qsa
                    .step_mrope(&mut self.caches[cache], x.floats(), &weights, config, pos, batch, out.floats(), m)
                    .map_err(failed)?;
            } else {
                self.qsa
                    .step_with_dpos_shifted(
                        &mut self.caches[cache],
                        x.floats(),
                        &weights,
                        config,
                        pos,
                        rope_pos,
                        batch,
                        out.floats(),
                        d_pos,
                        d_rope_pos,
                        score_blocks_cap,
                    )
                    .map_err(failed)?;
            }
        }
        Ok(out)
    }

    fn moe_batch(
        &mut self,
        cfg: &Qwen4Config,
        w: &MoeWeights,
        x: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        let dims = moe_ref::Dims {
            hidden: cfg.hidden_size,
            experts: cfg.num_experts,
            intermediate: cfg.moe_intermediate_size,
            shared_intermediate: cfg.shared_expert_intermediate_size,
        };
        let gate = self.on_device(w.gate)?;
        let shared_gate = self.on_device(w.shared_gate)?;
        let shared_up = self.on_device(w.shared_up)?;
        let shared_down = self.on_device(w.shared_down)?;
        let shared_expert_gate = self.on_device(w.shared_expert_gate)?;

        let use_tiles = batch > MATMAT_MAX_BATCH && Bf16Tiles::takes(cfg.hidden_size);
        let packed_x = if use_tiles { Some(self.pack_tiles(x, cfg.hidden_size, batch)?) } else { None };
        let logits = match packed_x.as_ref() {
            Some(px) => self.product_packed(gate, cfg.num_experts, cfg.hidden_size, px, batch)?,
            None => self.product_batch(gate, cfg.num_experts, cfg.hidden_size, x, batch)?,
        };

        let out = self.vec(batch * cfg.hidden_size)?;
        match &w.routed {
            RoutedExperts::Bf16 { gate_up, down } => {
                let scores = self.fetch(logits.buffer(), batch * cfg.num_experts)?;
                let mut chosen: Vec<Vec<(u32, f32)>> = Vec::with_capacity(batch);
                for t in 0..batch {
                    let row = &scores[t * cfg.num_experts..(t + 1) * cfg.num_experts];
                    chosen.push(
                        router::softmax_topk(row, cfg.num_experts_per_tok)
                            .into_iter()
                            .map(|(e, p)| (e as u32, p))
                            .collect(),
                    );
                }
                let gate_up = self.on_device(gate_up)?;
                let down = self.on_device(down)?;
                let weights = moe_bf16::Weights {
                    dims,
                    gate: Bf16Matrix { buffer: &gate, offset: 0, rows: cfg.num_experts, cols: cfg.hidden_size },
                    gate_up: moe_bf16::Stacked {
                        buffer: &gate_up,
                        at: 0,
                        experts: cfg.num_experts,
                        rows: 2 * cfg.moe_intermediate_size,
                        cols: cfg.hidden_size,
                    },
                    down: moe_bf16::Stacked {
                        buffer: &down,
                        at: 0,
                        experts: cfg.num_experts,
                        rows: cfg.hidden_size,
                        cols: cfg.moe_intermediate_size,
                    },
                    shared_gate: Bf16Matrix {
                        buffer: &shared_gate,
                        offset: 0,
                        rows: cfg.shared_expert_intermediate_size,
                        cols: cfg.hidden_size,
                    },
                    shared_up: Bf16Matrix {
                        buffer: &shared_up,
                        offset: 0,
                        rows: cfg.shared_expert_intermediate_size,
                        cols: cfg.hidden_size,
                    },
                    shared_down: Bf16Matrix {
                        buffer: &shared_down,
                        offset: 0,
                        rows: cfg.hidden_size,
                        cols: cfg.shared_expert_intermediate_size,
                    },
                    shared_expert_gate: Bf16Matrix {
                        buffer: &shared_expert_gate,
                        offset: 0,
                        rows: 1,
                        cols: cfg.hidden_size,
                    },
                };
                self.moe.prefill(&weights, x.floats(), &chosen, out.floats()).map_err(failed)?;
            }
            RoutedExperts::Nvfp4(experts) => {
                let key = w.gate.as_ptr() as usize;
                if !self.nvfp4_layers.contains_key(&key) {
                    let packed = self.pack_nvfp4_experts(cfg, experts)?;
                    self.nvfp4_layers.insert(key, packed);
                    self.weights_gen += 1;
                }
                let can_dev_mma = dims.hidden.is_multiple_of(64)
                    && dims.intermediate.is_multiple_of(64)
                    && dims.experts <= 256
                    && cfg.num_experts_per_tok <= 16
                    && batch * cfg.num_experts_per_tok <= 8192;
                if can_dev_mma {
                    let packed = &self.nvfp4_layers[&key];
                    self.moe_nvfp4
                        .prefill_routed_device(
                            dims,
                            packed,
                            x.floats(),
                            logits.floats(),
                            cfg.num_experts_per_tok,
                            batch,
                            out.floats(),
                        )
                        .map_err(failed)?;
                } else {
                    let scores = self.fetch(logits.buffer(), batch * cfg.num_experts)?;
                    let mut chosen: Vec<Vec<(u32, f32)>> = Vec::with_capacity(batch);
                    for t in 0..batch {
                        let row = &scores[t * cfg.num_experts..(t + 1) * cfg.num_experts];
                        chosen.push(
                            router::softmax_topk(row, cfg.num_experts_per_tok)
                                .into_iter()
                                .map(|(e, p)| (e as u32, p))
                                .collect(),
                        );
                    }
                    let packed = &self.nvfp4_layers[&key];
                    self.moe_nvfp4.prefill_routed(dims, packed, x.floats(), &chosen, out.floats()).map_err(failed)?;
                }
                // Shared expert on tensor cores (`Bf16Tiles` for batch > 16, `Matmat` otherwise),
                // reusing `packed_x` that was already packed for the router gate.
                let si = cfg.shared_expert_intermediate_size;
                let (sg, su, ss) = match packed_x.as_ref() {
                    Some(px) => (
                        self.product_packed(shared_gate, si, cfg.hidden_size, px, batch)?,
                        self.product_packed(shared_up, si, cfg.hidden_size, px, batch)?,
                        self.product_packed(shared_expert_gate, 1, cfg.hidden_size, px, batch)?,
                    ),
                    None => (
                        self.product_batch(shared_gate, si, cfg.hidden_size, x, batch)?,
                        self.product_batch(shared_up, si, cfg.hidden_size, x, batch)?,
                        self.product_batch(shared_expert_gate, 1, cfg.hidden_size, x, batch)?,
                    ),
                };
                self.moe.silu_mul(sg.floats(), su.floats(), sg.floats()).map_err(failed)?;
                let sd = self.product_batch(shared_down, cfg.hidden_size, si, &sg, batch)?;
                self.moe.scale_add(ss.floats(), sd.floats(), out.floats(), cfg.hidden_size, batch).map_err(failed)?;
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sweep(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        passes: &mut [CudaPass],
        window: &[u32],
        tokens: &[u32],
        pos: usize,
        tap_layers: &[usize],
    ) -> Result<(DevVec<'m>, Option<DevVec<'m>>), ModelError> {
        let streams = self.embed_batch(embed, tokens, cfg)?;
        self.run_sweep_streams(cfg, layers, passes, window, tokens.len(), pos, tap_layers, streams, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_sweep_streams(
        &mut self,
        cfg: &Qwen4Config,
        layers: &[Layer<'_>],
        passes: &mut [CudaPass],
        window: &[u32],
        batch: usize,
        pos: usize,
        tap_layers: &[usize],
        mut streams: DevVec<'m>,
        mrope: Option<qsa::MropeArgs<'_>>,
    ) -> Result<(DevVec<'m>, Option<DevVec<'m>>), ModelError> {
        let tapped =
            if tap_layers.is_empty() { None } else { Some(self.vec(batch * tap_layers.len() * cfg.hidden_size)?) };
        for (layer_idx, (layer, pass)) in layers.iter().zip(passes.iter_mut()).enumerate() {
            if let Some(ple) = &layer.ple {
                self.ple_step_batch(cfg, ple, pass, window, batch, &mut streams)?;
            }
            let x = self.hc_mix_batch(cfg, &layer.attn_mixer, &streams, batch)?;
            if let Some(ref tap_buf) = tapped {
                for (slot, &target_l) in tap_layers.iter().enumerate() {
                    if target_l == layer_idx {
                        self.scatter_tap(x.buffer(), tap_buf.buffer(), batch, cfg.hidden_size, tap_layers.len(), slot)?;
                    }
                }
            }
            let y = match &layer.attention {
                Attention::Linear(w) => {
                    let Some((state, _)) = pass.state else {
                        return Err(ModelError::Device("a linear layer has no recurrent state".into()));
                    };
                    let y = self.gdn_step_batch(cfg, w, state, pass.positions, &x, batch)?;
                    pass.positions += batch;
                    y
                }
                Attention::Full(w) => match mrope {
                    Some(m) => self.full_attention_batch_mrope(w, pass, &x, pos, batch, m)?,
                    None => self.full_attention_batch(w, pass, &x, pos, batch)?,
                },
            };
            streams = self.hc_inject_batch(cfg, &layer.attn_mixer, &streams, &y, batch)?;
            let x = self.hc_mix_batch(cfg, &layer.mlp_mixer, &streams, batch)?;
            let y = self.moe_batch(cfg, &layer.moe, &x, batch)?;
            streams = self.hc_inject_batch(cfg, &layer.mlp_mixer, &streams, &y, batch)?;
        }
        Ok((streams, tapped))
    }

    fn upload_embeddings(&mut self, table: &[u8], tokens: &[u32], cfg: &Qwen4Config) -> Result<DevVec<'m>, ModelError> {
        let h = cfg.hidden_size;
        let row_bytes =
            h.checked_mul(2).ok_or_else(|| ModelError::Capacity(format!("a row of {h} values is too wide")))?;
        let mut values = Vec::with_capacity(tokens.len() * h);
        for &token in tokens {
            let start = (token as usize)
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
            let end = start
                .checked_add(row_bytes)
                .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
            let row = table.get(start..end).ok_or_else(|| {
                ModelError::Capacity(format!(
                    "token {token} is outside the embedding table of {} rows",
                    table.len() / row_bytes
                ))
            })?;
            for c in row.as_chunks::<2>().0 {
                values.push(bf16_to_f32(u16::from_le_bytes(*c)));
            }
        }
        self.upload_floats(&values)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_fuse_batch(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        streams: &DevVec<'m>,
        tokens: &[u32],
    ) -> Result<DevVec<'m>, ModelError> {
        let batch = tokens.len();
        let (hc, h) = (cfg.hc_count, cfg.hidden_size);
        let hc_hidden = hc * h;
        let emb = self.upload_embeddings(embed, tokens, cfg)?;
        let norm_e_w = self.param(&w.pre_fc_norm_embedding)?;
        let norm_h_w = self.param(&w.pre_fc_norm_hidden)?;
        let fc_e = self.matrix(&w.fc_embedding, h, h)?;
        let fc_h = self.matrix(&w.fc_hidden, h, h)?;

        let e_norm = self.vec(batch * h)?;
        self.group_norm(emb.floats(), Floats::first(&norm_e_w, h), e_norm.floats(), 1, h, batch, cfg.rms_norm_eps)?;
        let e_proj = self.product_batch(fc_e, h, h, &e_norm, batch)?;

        let h_norm = self.vec(batch * hc_hidden)?;
        self.group_norm(
            streams.floats(),
            Floats::first(&norm_h_w, hc_hidden),
            h_norm.floats(),
            hc,
            h,
            batch,
            cfg.rms_norm_eps,
        )?;
        let h_proj = self.product_batch(fc_h, h, h, &h_norm, batch * hc)?;

        let out = self.vec(batch * hc_hidden)?;
        self.hyper.mtp_add_embed(h_proj.floats(), e_proj.floats(), out.floats(), hc, h, batch).map_err(failed)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn mtp_run_sweep(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut CudaPass,
        streams: &DevVec<'m>,
        tokens: &[u32],
        pos: usize,
        rope_pos: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        self.mtp_run_sweep_impl(cfg, embed, w, pass, streams, tokens, pos, rope_pos, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_run_sweep_mrope(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut CudaPass,
        streams: &DevVec<'m>,
        tokens: &[u32],
        pos: usize,
        mrope: qsa::MropeArgs<'_>,
    ) -> Result<DevVec<'m>, ModelError> {
        self.mtp_run_sweep_impl(cfg, embed, w, pass, streams, tokens, pos, pos, Some(mrope))
    }

    #[allow(clippy::too_many_arguments)]
    fn mtp_run_sweep_impl(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut CudaPass,
        streams: &DevVec<'m>,
        tokens: &[u32],
        pos: usize,
        rope_pos: usize,
        mrope: Option<qsa::MropeArgs<'_>>,
    ) -> Result<DevVec<'m>, ModelError> {
        let batch = tokens.len();
        let fused = self.mtp_fuse_batch(cfg, embed, w, streams, tokens)?;
        let x = self.hc_mix_batch(cfg, &w.layer.attn_mixer, &fused, batch)?;
        let y = match &w.layer.attention {
            Attention::Full(qsa) => match mrope {
                Some(m) => self.full_attention_batch_mrope(qsa, pass, &x, pos, batch, m)?,
                None => self.full_attention_batch_shifted(qsa, pass, &x, pos, rope_pos, batch)?,
            },
            Attention::Linear(_) => return Err(ModelError::Unsupported("MTP layer must use full attention".into())),
        };
        let s = self.hc_inject_batch(cfg, &w.layer.attn_mixer, &fused, &y, batch)?;
        let x = self.hc_mix_batch(cfg, &w.layer.mlp_mixer, &s, batch)?;
        let y = if batch == 1 {
            self.moe_step(cfg, &w.layer.moe, &x)?
        } else if batch <= MAX_DRAFT + 1 {
            self.moe_verify(cfg, &w.layer.moe, &x, batch)?
        } else {
            self.moe_batch(cfg, &w.layer.moe, &x, batch)?
        };
        self.hc_inject_batch(cfg, &w.layer.mlp_mixer, &s, &y, batch)
    }

    /// Ensures lazily allocated device rollback buffers exist for `slots` (`batch - 1`)
    /// intermediate token states across every layer in `passes`.
    fn ensure_verify_checkpoints(
        &mut self,
        cfg: &Qwen4Config,
        passes: &[CudaPass],
        slots: usize,
    ) -> Result<(), ModelError> {
        let gdn_dims = Self::dims(cfg);
        let max_verify_positions = MAX_DRAFT + 1;
        for pass in passes {
            if let Some((state_idx, _)) = pass.state {
                if let std::collections::hash_map::Entry::Vacant(e) = self.verify_gdn.entry(state_idx) {
                    let replay = self.gdn.alloc_verify_replay(gdn_dims, max_verify_positions).map_err(failed)?;
                    e.insert(replay);
                }
            }
            if let Some(ple) = pass.ple.as_ref() {
                let bytes = self.ple_convs[ple.conv].bytes;
                let entry = self.verify_ple.entry(ple.conv).or_default();
                while entry.len() < slots {
                    entry.push(self.dev.alloc(bytes).map_err(failed)?);
                }
            }
            if let Some((cache_idx, config)) = pass.cache {
                if let std::collections::hash_map::Entry::Vacant(e) = self.verify_qsa.entry(cache_idx) {
                    let bytes = Qsa::staging_bytes(config).max(4);
                    e.insert(self.dev.alloc(bytes).map_err(failed)?);
                }
            }
        }
        Ok(())
    }

    fn gather_ple_embedding(
        cfg: &Qwen4Config,
        w: &PleWeights<'_>,
        io: &mut PleIo,
        window: &[u32],
        batch: usize,
    ) -> Result<Vec<f32>, ModelError> {
        let heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
        if heads == 0 || !cfg.ple_embed_dim.is_multiple_of(heads) {
            return Err(ModelError::Device(format!("{} PLE columns for {heads} n-gram heads", cfg.ple_embed_dim)));
        }
        let width = cfg.ple_embed_dim / heads;
        let n = ple::Ngram {
            size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos_token_id,
            vocab_sizes: &w.vocab_sizes,
            offsets: &w.offsets,
            multipliers: &w.multipliers,
        };
        let mut ids = vec![0usize; window.len() * heads];
        ple::rows(window, &n, &mut ids);
        let start_id = (window.len() - batch) * heads;
        let batch_ids = &ids[start_id..];
        let mut embedding = vec![0f32; batch * cfg.ple_embed_dim];
        match io.mode() {
            crate::ple_io::PleMode::Mapped => match w.fp8_scale {
                None => ple::gather(&w.shards, w.rows_per_shard, width, batch_ids, &mut embedding),
                Some(scale) => ple::gather_fp8(&w.shards, w.rows_per_shard, width, scale, batch_ids, &mut embedding),
            },
            _ => io.gather(batch_ids, &mut embedding)?,
        }
        io.advise_if_due()?;
        Ok(embedding)
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_step_from_buf(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights<'_>,
        pass: &mut CudaPass,
        uploaded: &Buffer,
        batch: usize,
        save_ckpts: bool,
        streams: &mut DevVec<'m>,
    ) -> Result<(), ModelError> {
        let Some(ple) = pass.ple.as_ref() else {
            return Err(ModelError::Device("a PLE layer has no convolution state".into()));
        };
        let (conv_idx, conv_state, channels) = (ple.conv, self.ple_convs[ple.conv], ple.channels);
        let (hc, hidden, ple_dim) = (cfg.hc_count, cfg.hidden_size, cfg.ple_embed_dim);
        let (kernel, dilation) = (cfg.ple_conv_kernel_size, cfg.ngram_size);
        let hc_hidden = hc * hidden;
        let key_proj = self.matrix(&w.key_proj, hc_hidden, ple_dim)?;
        let value_proj = self.matrix(&w.value_proj, hidden, ple_dim)?;
        let key_norm_w = self.param(&w.norm_key)?;
        let query_norm_w = self.param(&w.norm_query)?;
        let conv_norm_w = self.param(&w.norm_conv)?;
        let conv_w = self.param(&w.conv)?;

        let key = self.vec(batch * hc_hidden)?;
        self.matmat
            .bf16(
                Bf16Matrix { buffer: &key_proj, offset: 0, rows: hc_hidden, cols: ple_dim },
                uploaded,
                batch,
                key.buffer(),
                matmat_segs(ple_dim),
            )
            .map_err(failed)?;
        let value = self.vec(batch * hidden)?;
        self.matmat
            .bf16(
                Bf16Matrix { buffer: &value_proj, offset: 0, rows: hidden, cols: ple_dim },
                uploaded,
                batch,
                value.buffer(),
                matmat_segs(ple_dim),
            )
            .map_err(failed)?;
        self.stats.borrow_mut().matmat += 2;
        let key_normed = self.vec(batch * hc_hidden)?;
        let query_normed = self.vec(batch * hc_hidden)?;
        self.group_norm(
            key.floats(),
            Floats::first(&key_norm_w, hc_hidden),
            key_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        self.group_norm(
            streams.floats(),
            Floats::first(&query_norm_w, hc_hidden),
            query_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        let gated = self.vec(batch * hc_hidden)?;
        self.gate_batch(key_normed.floats(), query_normed.floats(), value.floats(), gated.floats(), hc, hidden, batch)?;
        let gated_normed = self.vec(batch * hc_hidden)?;
        self.group_norm(
            gated.floats(),
            Floats::first(&conv_norm_w, hc_hidden),
            gated_normed.floats(),
            hc,
            hidden,
            batch,
            cfg.rms_norm_eps,
        )?;
        let convolved = self.vec(batch * hc_hidden)?;
        if batch == 1 {
            self.conv_step(
                gated_normed.floats(),
                &conv_state,
                Floats::first(&conv_w, channels * kernel),
                convolved.floats(),
                channels,
                kernel,
                dilation,
            )?;
        } else {
            let ckpts = if save_ckpts { self.verify_ple.get(&conv_idx) } else { None };
            for t in 0..batch {
                let x_row = Floats { buffer: gated_normed.buffer(), at: t * hc_hidden, len: hc_hidden };
                let out_row = Floats { buffer: convolved.buffer(), at: t * hc_hidden, len: hc_hidden };
                self.conv_step(
                    x_row,
                    &conv_state,
                    Floats::first(&conv_w, channels * kernel),
                    out_row,
                    channels,
                    kernel,
                    dilation,
                )?;
                if t + 1 < batch {
                    if let Some(ckpt) = ckpts.and_then(|c| c.get(t)) {
                        self.dev.copy_dto_d(ckpt, 0, &conv_state, 0, conv_state.bytes).map_err(failed)?;
                    }
                }
            }
        }
        let out = self.vec(batch * channels)?;
        self.small.add(gated.floats(), convolved.floats(), out.floats()).map_err(failed)?;
        let sum = self.vec(batch * channels)?;
        self.small.add(streams.floats(), out.floats(), sum.floats()).map_err(failed)?;
        *streams = sum;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn ple_step_verify(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights<'_>,
        pass: &mut CudaPass,
        window: &[u32],
        batch: usize,
        streams: &mut DevVec<'m>,
    ) -> Result<(), ModelError> {
        let Some(ple_layer) = pass.ple.as_ref().map(|p| p.layer) else {
            return Err(ModelError::Device("a PLE layer has no convolution state".into()));
        };
        let Some(io) = self.ple_tables.get_mut(&ple_layer) else {
            return Err(ModelError::Device(format!("missing shared PLE table for layer {ple_layer}")));
        };
        let embedding = Self::gather_ple_embedding(cfg, w, io, window, batch)?;
        let uploaded = self.upload_floats(&embedding)?;
        self.ple_step_from_buf(cfg, w, pass, uploaded.buffer(), batch, true, streams)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_step_verify(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        state: usize,
        pos: usize,
        x: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        self.gdn_step_verify_inner(cfg, w, state, pos, x, batch, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_step_verify_inner(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        state: usize,
        pos: usize,
        x: &DevVec<'m>,
        batch: usize,
        d_pos: Option<&Buffer>,
    ) -> Result<DevVec<'m>, ModelError> {
        let d = Self::dims(cfg);
        let (conv_dim, value_dim) = (d.conv_dim(), d.value_dim());
        let total_rows = conv_dim + value_dim + 2 * d.heads_v;
        let fused_in = self.fused_matrix(
            w.in_qkv.as_ptr() as usize,
            &[(&w.in_qkv, conv_dim), (&w.in_z, value_dim), (&w.in_b, d.heads_v), (&w.in_a, d.heads_v)],
            cfg.hidden_size,
        )?;
        let out_proj = self.matrix(&w.out_proj, cfg.hidden_size, value_dim)?;
        let conv_w = self.param(&w.conv)?;
        let a_log = self.param(&w.a_log)?;
        let dt_bias = self.param(&w.dt_bias)?;
        let norm = self.param(&w.norm)?;

        let packed_in = self.product_batch(fused_in, total_rows, cfg.hidden_size, x, batch)?;
        let mixed = self.vec(batch * conv_dim)?;
        let normed = self.vec(batch * value_dim)?;
        let live = &self.states[state];
        let replay = &self.verify_gdn[&state];
        let qkv_span = (batch - 1) * total_rows + conv_dim;
        self.gdn
            .conv_strided(
                live,
                Floats { buffer: packed_in.buffer(), at: 0, len: qkv_span },
                total_rows,
                Floats::first(&conv_w, conv_dim * d.kernel),
                mixed.floats(),
                d,
                pos as u64,
                batch,
                d_pos,
            )
            .map_err(failed)?;
        let ab_span = (batch - 1) * total_rows + d.heads_v;
        let z_span = (batch - 1) * total_rows + value_dim;
        self.gdn
            .recurrent_verify_replay(
                live,
                mixed.floats(),
                Floats { buffer: packed_in.buffer(), at: conv_dim + value_dim + d.heads_v, len: ab_span },
                Floats { buffer: packed_in.buffer(), at: conv_dim + value_dim, len: ab_span },
                Floats { buffer: packed_in.buffer(), at: conv_dim, len: z_span },
                total_rows,
                total_rows,
                Floats::first(&a_log, d.heads_v),
                Floats::first(&dt_bias, d.heads_v),
                Floats::first(&norm, d.v_dim),
                replay,
                normed.floats(),
                d,
                cfg.rms_norm_eps,
            )
            .map_err(failed)?;
        self.product_batch(out_proj, cfg.hidden_size, value_dim, &normed, batch)
    }

    /// Runs MoE for a small speculative verify batch (`2..=MAX_DRAFT + 1`) with zero host
    /// syncs and zero per-layer allocations: routes and evaluates routed experts per token
    /// on the device (matching single-token `decode_routed` bit-for-bit) and batches the
    /// shared expert through `Matmat`.
    fn moe_verify(
        &mut self,
        cfg: &Qwen4Config,
        w: &MoeWeights,
        x: &DevVec<'m>,
        batch: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        let dims = moe_ref::Dims {
            hidden: cfg.hidden_size,
            experts: cfg.num_experts,
            intermediate: cfg.moe_intermediate_size,
            shared_intermediate: cfg.shared_expert_intermediate_size,
        };
        let gate = self.on_device(w.gate)?;
        let shared_gate = self.on_device(w.shared_gate)?;
        let shared_up = self.on_device(w.shared_up)?;
        let shared_down = self.on_device(w.shared_down)?;
        let shared_expert_gate = self.on_device(w.shared_expert_gate)?;

        let logits = self.product_batch(gate, cfg.num_experts, cfg.hidden_size, x, batch)?;
        let top_k = cfg.num_experts_per_tok;
        let out = self.vec(batch * cfg.hidden_size)?;

        match &w.routed {
            RoutedExperts::Nvfp4(experts) => {
                let key = w.gate.as_ptr() as usize;
                if !self.nvfp4_layers.contains_key(&key) {
                    let packed = self.pack_nvfp4_experts(cfg, experts)?;
                    self.nvfp4_layers.insert(key, packed);
                    self.weights_gen += 1;
                }
                let packed = &self.nvfp4_layers[&key];
                let token_ids = self.vec(batch * top_k)?;
                let expert_ids = self.vec(batch * top_k)?;
                let expert_weights = self.vec(batch * top_k)?;
                let gated = self.vec(batch * top_k * cfg.moe_intermediate_size)?;
                self.moe_nvfp4
                    .route_topk_batch(
                        logits.floats(),
                        token_ids.buffer(),
                        expert_ids.buffer(),
                        expert_weights.buffer(),
                        cfg.num_experts,
                        top_k,
                        batch,
                    )
                    .map_err(failed)?;
                if (2..=8).contains(&batch) {
                    let jobs = self.vec(MoeNvfp4::verify_jobs_bytes(batch, top_k) / 4)?;
                    let num_jobs = self.vec(1)?;
                    let down_out = self.vec(batch * top_k * cfg.hidden_size)?;
                    self.moe_nvfp4
                        .verify_routed_grouped(
                            dims,
                            packed,
                            x.floats(),
                            expert_ids.buffer(),
                            expert_weights.buffer(),
                            jobs.buffer(),
                            num_jobs.buffer(),
                            gated.buffer(),
                            down_out.buffer(),
                            top_k,
                            out.floats(),
                            batch,
                        )
                        .map_err(failed)?;
                } else {
                    self.moe_nvfp4
                        .decode_routed_batch(
                            dims,
                            packed,
                            x.floats(),
                            expert_ids.buffer(),
                            expert_weights.buffer(),
                            gated.buffer(),
                            top_k,
                            out.floats(),
                            batch,
                        )
                        .map_err(failed)?;
                }
                let si = cfg.shared_expert_intermediate_size;
                if batch <= 8 {
                    let sg = self.vec(batch * si)?;
                    let ss = self.vec(batch)?;
                    self.moe
                        .shared_batch(
                            dims,
                            Bf16Matrix { buffer: &shared_gate, offset: 0, rows: si, cols: cfg.hidden_size },
                            Bf16Matrix { buffer: &shared_up, offset: 0, rows: si, cols: cfg.hidden_size },
                            Bf16Matrix { buffer: &shared_down, offset: 0, rows: cfg.hidden_size, cols: si },
                            Bf16Matrix { buffer: &shared_expert_gate, offset: 0, rows: 1, cols: cfg.hidden_size },
                            x.floats(),
                            sg.buffer(),
                            ss.buffer(),
                            out.floats(),
                            batch,
                        )
                        .map_err(failed)?;
                } else {
                    let sg = self.product_batch(shared_gate, si, cfg.hidden_size, x, batch)?;
                    let su = self.product_batch(shared_up, si, cfg.hidden_size, x, batch)?;
                    let ss = self.product_batch(shared_expert_gate, 1, cfg.hidden_size, x, batch)?;
                    self.moe.silu_mul(sg.floats(), su.floats(), sg.floats()).map_err(failed)?;
                    let sd = self.product_batch(shared_down, cfg.hidden_size, si, &sg, batch)?;
                    self.moe
                        .scale_add(ss.floats(), sd.floats(), out.floats(), cfg.hidden_size, batch)
                        .map_err(failed)?;
                }
                Ok(out)
            }
            RoutedExperts::Bf16 { gate_up, down } => {
                let gate_up = self.on_device(gate_up)?;
                let down = self.on_device(down)?;
                let weights = moe_bf16::Weights {
                    dims,
                    gate: Bf16Matrix { buffer: &gate, offset: 0, rows: cfg.num_experts, cols: cfg.hidden_size },
                    gate_up: moe_bf16::Stacked {
                        buffer: &gate_up,
                        at: 0,
                        experts: cfg.num_experts,
                        rows: 2 * cfg.moe_intermediate_size,
                        cols: cfg.hidden_size,
                    },
                    down: moe_bf16::Stacked {
                        buffer: &down,
                        at: 0,
                        experts: cfg.num_experts,
                        rows: cfg.hidden_size,
                        cols: cfg.moe_intermediate_size,
                    },
                    shared_gate: Bf16Matrix {
                        buffer: &shared_gate,
                        offset: 0,
                        rows: cfg.shared_expert_intermediate_size,
                        cols: cfg.hidden_size,
                    },
                    shared_up: Bf16Matrix {
                        buffer: &shared_up,
                        offset: 0,
                        rows: cfg.shared_expert_intermediate_size,
                        cols: cfg.hidden_size,
                    },
                    shared_down: Bf16Matrix {
                        buffer: &shared_down,
                        offset: 0,
                        rows: cfg.hidden_size,
                        cols: cfg.shared_expert_intermediate_size,
                    },
                    shared_expert_gate: Bf16Matrix {
                        buffer: &shared_expert_gate,
                        offset: 0,
                        rows: 1,
                        cols: cfg.hidden_size,
                    },
                };
                let token_ids = self.vec(top_k)?;
                let expert_ids = self.vec(top_k)?;
                let expert_weights = self.vec(top_k)?;
                let gated = self.vec(top_k * cfg.moe_intermediate_size)?;
                let sg = self.vec(cfg.shared_expert_intermediate_size)?;
                let su = self.vec(cfg.shared_expert_intermediate_size)?;
                let sd = self.vec(cfg.hidden_size)?;
                let ss = self.vec(1)?;
                for t in 0..batch {
                    self.moe_nvfp4
                        .route_topk(
                            Floats { buffer: logits.buffer(), at: t * cfg.num_experts, len: cfg.num_experts },
                            token_ids.buffer(),
                            expert_ids.buffer(),
                            expert_weights.buffer(),
                            cfg.num_experts,
                            top_k,
                        )
                        .map_err(failed)?;
                    self.moe
                        .decode_routed(
                            &weights,
                            Floats { buffer: x.buffer(), at: t * cfg.hidden_size, len: cfg.hidden_size },
                            token_ids.buffer(),
                            expert_ids.buffer(),
                            expert_weights.buffer(),
                            gated.buffer(),
                            sg.buffer(),
                            su.buffer(),
                            sd.buffer(),
                            ss.buffer(),
                            top_k,
                            Floats { buffer: out.buffer(), at: t * cfg.hidden_size, len: cfg.hidden_size },
                        )
                        .map_err(failed)?;
                }
                Ok(out)
            }
        }
    }

    fn graph_qsa_shape(cfg: &Qwen4Config, pos: usize, batch: usize) -> (bool, usize, usize) {
        let end = pos + batch;
        let sparse = end > cfg.indexer_budget;
        let score_blocks_cap = if sparse {
            (end / cfg.indexer_compress_ratio).max(1).div_ceil(qsa::SLAB_BLOCKS) * qsa::SLAB_BLOCKS
        } else {
            0
        };
        (sparse, score_blocks_cap, qsa::GRAPH_SPLITS)
    }

    fn qsa_scratch_gen(&self, passes: &[CudaPass]) -> u64 {
        let mut h = 0u64;
        for pass in passes {
            if let Some((cache_idx, _)) = pass.cache {
                h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(self.caches[cache_idx].scratch_generation());
            }
        }
        h
    }

    fn prepare_qsa_for_graph(
        &mut self,
        passes: &[CudaPass],
        pos: usize,
        batch: usize,
        score_blocks_cap: usize,
        splits: usize,
    ) -> Result<u64, ModelError> {
        for pass in passes {
            if let Some((cache_idx, config)) = pass.cache {
                self.qsa
                    .prepare_step(&mut self.caches[cache_idx], config, pos, batch, score_blocks_cap, splits)
                    .map_err(failed)?;
            }
        }
        Ok(self.qsa_scratch_gen(passes))
    }

    fn alloc_graph_slot(
        &self,
        cfg: &Qwen4Config,
        layers: &[Layer<'_>],
        batch: usize,
        with_logits: bool,
        tap_count: usize,
        key: GraphKey,
    ) -> Result<GraphSlot<'m>, ModelError> {
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let ple_count = layers.iter().filter(|l| l.ple.is_some()).count();
        let mut allocated: Vec<Buffer> = Vec::new();
        let mut alloc_one = |bytes: usize| -> Result<Buffer, ModelError> {
            let b = self.dev.alloc(bytes.max(4)).map_err(failed)?;
            allocated.push(b);
            Ok(b)
        };
        let res = (|| -> Result<GraphSlot<'m>, ModelError> {
            let embed_in = alloc_one(batch * cfg.hidden_size * 4)?;
            let mut ple_ins = Vec::with_capacity(ple_count);
            for _ in 0..ple_count {
                ple_ins.push(alloc_one(batch * cfg.ple_embed_dim * 4)?);
            }
            let d_pos = alloc_one(8)?;
            let d_rope_pos = alloc_one(8)?;
            let streams_out = alloc_one(batch * hc_hidden * 4)?;
            let last_out = if with_logits { None } else { Some(alloc_one(batch * cfg.hidden_size * 4)?) };
            let logits_out = if with_logits { Some(alloc_one(batch * cfg.vocab_size * 4)?) } else { None };
            let topk_ids_out = if with_logits { Some(alloc_one(batch * VERIFY_TOPK_MAX * 4)?) } else { None };
            let topk_vals_out = if with_logits { Some(alloc_one(batch * VERIFY_TOPK_MAX * 4)?) } else { None };
            let tapped_out =
                if tap_count > 0 { Some(alloc_one(batch * tap_count * cfg.hidden_size * 4)?) } else { None };
            Ok(GraphSlot {
                key,
                warm: false,
                pool: Rc::new(RefCell::new(Pool { free: HashMap::new(), dev: self.dev })),
                embed_in,
                ple_ins,
                d_pos,
                d_rope_pos,
                streams_out,
                last_out,
                logits_out,
                topk_ids_out,
                topk_vals_out,
                tapped_out,
                tap_count,
                exec: None,
                qsa_norms: Vec::new(),
                matmat_count: 0,
            })
        })();
        if res.is_err() {
            for b in allocated {
                let _ = self.dev.free(b);
            }
        }
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_graph_inputs(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        passes: &mut [CudaPass],
        window: &[u32],
        tokens: &[u32],
        pos: usize,
        rope_pos: usize,
        embed_in: &Buffer,
        ple_ins: &[Buffer],
        d_pos: &Buffer,
        d_rope_pos: &Buffer,
    ) -> Result<(), ModelError> {
        let h = cfg.hidden_size;
        let row_bytes =
            h.checked_mul(2).ok_or_else(|| ModelError::Capacity(format!("a row of {h} values is too wide")))?;
        self.staging.clear();
        self.staging.reserve(tokens.len() * h * 4);
        for &token in tokens {
            let start = (token as usize)
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
            let end = start
                .checked_add(row_bytes)
                .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
            let row = embed.get(start..end).ok_or_else(|| {
                ModelError::Capacity(format!(
                    "token {token} is outside the embedding table of {} rows",
                    embed.len() / row_bytes
                ))
            })?;
            for c in row.as_chunks::<2>().0 {
                self.staging.extend_from_slice(&bf16_to_f32(u16::from_le_bytes(*c)).to_le_bytes());
            }
        }
        self.stats.borrow_mut().copies_in += 1;
        self.dev.upload(embed_in, &self.staging).map_err(failed)?;

        let mut ple_idx = 0usize;
        for (layer, pass) in layers.iter().zip(passes.iter_mut()) {
            if let Some(ple_w) = &layer.ple {
                let Some(ple_layer) = pass.ple.as_ref().map(|p| p.layer) else {
                    return Err(ModelError::Device("a PLE layer has no convolution state".into()));
                };
                let Some(io) = self.ple_tables.get_mut(&ple_layer) else {
                    return Err(ModelError::Device(format!("missing shared PLE table for layer {ple_layer}")));
                };
                let emb = Self::gather_ple_embedding(cfg, ple_w, io, window, tokens.len())?;
                self.staging.clear();
                self.staging.extend(emb.iter().flat_map(|v| v.to_le_bytes()));
                self.stats.borrow_mut().copies_in += 1;
                self.dev.upload(&ple_ins[ple_idx], &self.staging).map_err(failed)?;
                ple_idx += 1;
            }
        }
        let pos_bytes = (pos as u64).to_le_bytes();
        self.dev.upload(d_pos, &pos_bytes).map_err(failed)?;
        let rope_bytes = (rope_pos as u64).to_le_bytes();
        self.dev.upload(d_rope_pos, &rope_bytes).map_err(failed)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_step_one_body(
        &mut self,
        cfg: &Qwen4Config,
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        passes: &mut [CudaPass],
        pos: usize,
        rope_pos: usize,
        score_blocks_cap: usize,
        embed_in: &Buffer,
        ple_ins: &[Buffer],
        d_pos: &Buffer,
        d_rope_pos: &Buffer,
        streams_out: &Buffer,
        last_out: &Buffer,
        tap_layers: &[usize],
        tapped_out: Option<&Buffer>,
    ) -> Result<(), ModelError> {
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let mut streams = self.vec(hc_hidden)?;
        self.hyper
            .init_streams(Floats::first(embed_in, cfg.hidden_size), streams.floats(), cfg.hc_count, 1)
            .map_err(failed)?;
        let mut ple_idx = 0usize;
        for (layer_idx, (layer, pass)) in layers.iter().zip(passes.iter_mut()).enumerate() {
            if let Some(ple_w) = &layer.ple {
                self.ple_step_from_buf(cfg, ple_w, pass, &ple_ins[ple_idx], 1, false, &mut streams)?;
                ple_idx += 1;
            }
            let x = self.hc_mix_batch(cfg, &layer.attn_mixer, &streams, 1)?;
            if let Some(tap_buf) = tapped_out {
                for (slot, &target_l) in tap_layers.iter().enumerate() {
                    if target_l == layer_idx {
                        self.scatter_tap(x.buffer(), tap_buf, 1, cfg.hidden_size, tap_layers.len(), slot)?;
                    }
                }
            }
            let y = match &layer.attention {
                Attention::Linear(w) => {
                    let Some((state, _)) = pass.state else {
                        return Err(ModelError::Device("a linear layer has no recurrent state".into()));
                    };
                    let y = self.gdn_step_inner(cfg, w, state, pass.positions, &x, Some(d_pos))?;
                    pass.positions += 1;
                    y
                }
                Attention::Full(w) => self.full_attention_batch_inner(
                    w,
                    pass,
                    &x,
                    pos,
                    rope_pos,
                    1,
                    Some(d_pos),
                    Some(d_rope_pos),
                    Some(score_blocks_cap),
                    None,
                )?,
            };
            streams = self.hc_inject_batch(cfg, &layer.attn_mixer, &streams, &y, 1)?;
            let x = self.hc_mix_batch(cfg, &layer.mlp_mixer, &streams, 1)?;
            let y = self.moe_step(cfg, &layer.moe, &x)?;
            streams = self.hc_inject_batch(cfg, &layer.mlp_mixer, &streams, &y, 1)?;
        }
        let last = self.hc_mix_batch(cfg, final_mixer, &streams, 1)?;
        self.dev.copy_dto_d(streams_out, 0, streams.buffer(), 0, hc_hidden * 4).map_err(failed)?;
        self.dev.copy_dto_d(last_out, 0, last.buffer(), 0, cfg.hidden_size * 4).map_err(failed)?;
        self.last_hc_logits = None;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_verify_body(
        &mut self,
        cfg: &Qwen4Config,
        unembed: &[u8],
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        passes: &mut [CudaPass],
        pos: usize,
        rope_pos: usize,
        batch: usize,
        score_blocks_cap: usize,
        embed_in: &Buffer,
        ple_ins: &[Buffer],
        d_pos: &Buffer,
        d_rope_pos: &Buffer,
        streams_out: &Buffer,
        logits_out: &Buffer,
        top_k: usize,
        topk_ids_out: &Buffer,
        topk_vals_out: &Buffer,
        tap_layers: &[usize],
        tapped_out: Option<&Buffer>,
    ) -> Result<Vec<(usize, qsa::Config, Buffer)>, ModelError> {
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let mut streams = self.vec(batch * hc_hidden)?;
        self.hyper
            .init_streams(Floats::first(embed_in, batch * cfg.hidden_size), streams.floats(), cfg.hc_count, batch)
            .map_err(failed)?;
        let mut qsa_norms = Vec::new();
        let mut ple_idx = 0usize;
        for (layer_idx, (layer, pass)) in layers.iter().zip(passes.iter_mut()).enumerate() {
            if let Some(ple_w) = &layer.ple {
                self.ple_step_from_buf(cfg, ple_w, pass, &ple_ins[ple_idx], batch, true, &mut streams)?;
                ple_idx += 1;
            }
            let x = self.hc_mix_batch(cfg, &layer.attn_mixer, &streams, batch)?;
            if let Some(tap_buf) = tapped_out {
                for (slot, &target_l) in tap_layers.iter().enumerate() {
                    if target_l == layer_idx {
                        self.scatter_tap(x.buffer(), tap_buf, batch, cfg.hidden_size, tap_layers.len(), slot)?;
                    }
                }
            }
            let y = match &layer.attention {
                Attention::Linear(w) => {
                    let Some((state, _)) = pass.state else {
                        return Err(ModelError::Device("a linear layer has no recurrent state".into()));
                    };
                    let y = self.gdn_step_verify_inner(cfg, w, state, pass.positions, &x, batch, Some(d_pos))?;
                    pass.positions += batch;
                    y
                }
                Attention::Full(w) => {
                    let Some((cache_idx, config)) = pass.cache else {
                        return Err(ModelError::Device("a full layer has no key cache".into()));
                    };
                    let staging_before = self.verify_qsa[&cache_idx];
                    self.qsa.save_staging(&self.caches[cache_idx], &staging_before, config).map_err(failed)?;
                    let index_k_norm = self.param(&w.index_k_norm)?;
                    qsa_norms.push((cache_idx, config, index_k_norm));
                    self.full_attention_batch_inner(
                        w,
                        pass,
                        &x,
                        pos,
                        rope_pos,
                        batch,
                        Some(d_pos),
                        Some(d_rope_pos),
                        Some(score_blocks_cap),
                        None,
                    )?
                }
            };
            streams = self.hc_inject_batch(cfg, &layer.attn_mixer, &streams, &y, batch)?;
            let x = self.hc_mix_batch(cfg, &layer.mlp_mixer, &streams, batch)?;
            let y = self.moe_verify(cfg, &layer.moe, &x, batch)?;
            streams = self.hc_inject_batch(cfg, &layer.mlp_mixer, &streams, &y, batch)?;
        }
        self.dev.copy_dto_d(streams_out, 0, streams.buffer(), 0, batch * hc_hidden * 4).map_err(failed)?;
        let final_h = self.hc_mix_batch(cfg, final_mixer, &streams, batch)?;
        let unembed_buf = self.on_device(unembed)?;
        self.matmat
            .bf16(
                Bf16Matrix { buffer: &unembed_buf, offset: 0, rows: cfg.vocab_size, cols: cfg.hidden_size },
                final_h.buffer(),
                batch,
                logits_out,
                matmat_segs(cfg.hidden_size),
            )
            .map_err(failed)?;
        self.stats.borrow_mut().matmat += 1;
        if top_k > 0 {
            self.launch_topk_rows(logits_out, batch, cfg.vocab_size, top_k, topk_ids_out, topk_vals_out)?;
        }
        self.last_hc_logits = None;
        Ok(qsa_norms)
    }

    fn clear_graphs(&mut self) {
        let graphs = std::mem::take(&mut self.graphs);
        for (_, slot) in graphs {
            slot.free(self.dev);
        }
        let multi = std::mem::take(&mut self.multi_graphs);
        for (_, slot) in multi {
            slot.free(self.dev);
        }
    }

    fn multi_slots_hash(&self, cfg: &Qwen4Config, steps: &[SlotStep<'_, CudaPass>]) -> u64 {
        let mut h = steps.len() as u64;
        let mix = |h: &mut u64, v: u64| {
            *h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15).wrapping_add(v ^ (v >> 30));
        };
        for step in steps {
            let (sparse, cap, _) = Self::graph_qsa_shape(cfg, step.pos, 1);
            mix(&mut h, u64::from(sparse));
            mix(&mut h, cap as u64);
            for pass in step.passes.iter() {
                if let Some(ple) = pass.ple.as_ref() {
                    mix(&mut h, self.ple_convs[ple.conv].handle);
                }
                if let Some((state, _)) = pass.state {
                    mix(&mut h, self.states[state].conv.handle);
                    mix(&mut h, self.states[state].recurrent.handle);
                }
                if let Some((cache_idx, _)) = pass.cache {
                    mix(&mut h, cache_idx as u64 + 1);
                    mix(&mut h, self.caches[cache_idx].scratch_generation());
                }
            }
        }
        h
    }

    fn prepare_multi_qsa_for_graph(
        &mut self,
        cfg: &Qwen4Config,
        steps: &[SlotStep<'_, CudaPass>],
    ) -> Result<(Vec<usize>, u64), ModelError> {
        let mut slot_caps = Vec::with_capacity(steps.len());
        for step in steps {
            let (_, score_blocks_cap, splits) = Self::graph_qsa_shape(cfg, step.pos, 1);
            for pass in step.passes.iter() {
                if let Some((cache_idx, config)) = pass.cache {
                    self.qsa
                        .prepare_step(&mut self.caches[cache_idx], config, step.pos, 1, score_blocks_cap, splits)
                        .map_err(failed)?;
                }
            }
            slot_caps.push(score_blocks_cap);
        }
        Ok((slot_caps, self.multi_slots_hash(cfg, steps)))
    }

    fn alloc_multi_graph_slot(
        &self,
        cfg: &Qwen4Config,
        layers: &[Layer<'_>],
        batch: usize,
        key: MultiSlotGraphKey,
    ) -> Result<MultiSlotGraphSlot<'m>, ModelError> {
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let ple_count = layers.iter().filter(|l| l.ple.is_some()).count();
        let gdn_count = layers.iter().filter(|l| matches!(l.attention, Attention::Linear(_))).count();
        let mut allocated: Vec<Buffer> = Vec::new();
        let mut alloc_one = |bytes: usize| -> Result<Buffer, ModelError> {
            let b = self.dev.alloc(bytes.max(8)).map_err(failed)?;
            allocated.push(b);
            Ok(b)
        };
        let res = (|| -> Result<MultiSlotGraphSlot<'m>, ModelError> {
            let embed_in = alloc_one(batch * cfg.hidden_size * 4)?;
            let mut ple_ins = Vec::with_capacity(ple_count);
            let mut ple_conv_ptrs = Vec::with_capacity(ple_count);
            for _ in 0..ple_count {
                ple_ins.push(alloc_one(batch * cfg.ple_embed_dim * 4)?);
                ple_conv_ptrs.push(alloc_one(batch * 8)?);
            }
            let mut gdn_ring_ptrs = Vec::with_capacity(gdn_count);
            let mut gdn_state_ptrs = Vec::with_capacity(gdn_count);
            for _ in 0..gdn_count {
                gdn_ring_ptrs.push(alloc_one(batch * 8)?);
                gdn_state_ptrs.push(alloc_one(batch * 8)?);
            }
            let d_pos = alloc_one(batch * 8)?;
            let d_rope_pos = alloc_one(batch * 8)?;
            let streams_out = alloc_one(batch * hc_hidden * 4)?;
            let last_out = alloc_one(batch * cfg.hidden_size * 4)?;
            Ok(MultiSlotGraphSlot {
                key,
                warm: false,
                pool: Rc::new(RefCell::new(Pool { free: HashMap::new(), dev: self.dev })),
                embed_in,
                ple_ins,
                ple_conv_ptrs,
                gdn_ring_ptrs,
                gdn_state_ptrs,
                d_pos,
                d_rope_pos,
                streams_out,
                last_out,
                exec: None,
                matmat_count: 0,
            })
        })();
        if res.is_err() {
            for b in allocated {
                let _ = self.dev.free(b);
            }
        }
        res
    }

    fn upload_multi_graph_ptrs(
        &mut self,
        layers: &[Layer<'_>],
        steps: &[SlotStep<'_, CudaPass>],
        ple_conv_ptrs: &[Buffer],
        gdn_ring_ptrs: &[Buffer],
        gdn_state_ptrs: &[Buffer],
    ) -> Result<(), ModelError> {
        let batch = steps.len();
        let mut ple_idx = 0usize;
        let mut gdn_idx = 0usize;
        for (layer_idx, layer) in layers.iter().enumerate() {
            if layer.ple.is_some() {
                self.staging.clear();
                self.staging.reserve(batch * 8);
                for step in steps {
                    let Some(ple) = step.passes[layer_idx].ple.as_ref() else {
                        return Err(ModelError::Device("a PLE layer has no convolution state".into()));
                    };
                    self.staging.extend_from_slice(&self.ple_convs[ple.conv].handle.to_le_bytes());
                }
                self.dev.upload(&ple_conv_ptrs[ple_idx], &self.staging).map_err(failed)?;
                ple_idx += 1;
            }
            if matches!(layer.attention, Attention::Linear(_)) {
                let mut ring_raw = Vec::with_capacity(batch * 8);
                let mut state_raw = Vec::with_capacity(batch * 8);
                for step in steps {
                    let Some((state, _)) = step.passes[layer_idx].state else {
                        return Err(ModelError::Device("a linear layer has no recurrent state".into()));
                    };
                    ring_raw.extend_from_slice(&self.states[state].conv.handle.to_le_bytes());
                    state_raw.extend_from_slice(&self.states[state].recurrent.handle.to_le_bytes());
                }
                self.dev.upload(&gdn_ring_ptrs[gdn_idx], &ring_raw).map_err(failed)?;
                self.dev.upload(&gdn_state_ptrs[gdn_idx], &state_raw).map_err(failed)?;
                gdn_idx += 1;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_multi_graph_inputs(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        steps: &[SlotStep<'_, CudaPass>],
        embed_in: &Buffer,
        ple_ins: &[Buffer],
        d_pos: &Buffer,
        d_rope_pos: &Buffer,
    ) -> Result<(), ModelError> {
        let h = cfg.hidden_size;
        let row_bytes =
            h.checked_mul(2).ok_or_else(|| ModelError::Capacity(format!("a row of {h} values is too wide")))?;
        self.staging.clear();
        self.staging.reserve(steps.len() * h * 4);
        for step in steps {
            let token = step.token;
            let start = (token as usize)
                .checked_mul(row_bytes)
                .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
            let end = start
                .checked_add(row_bytes)
                .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
            let row = embed.get(start..end).ok_or_else(|| {
                ModelError::Capacity(format!(
                    "token {token} is outside the embedding table of {} rows",
                    embed.len() / row_bytes
                ))
            })?;
            for c in row.as_chunks::<2>().0 {
                self.staging.extend_from_slice(&bf16_to_f32(u16::from_le_bytes(*c)).to_le_bytes());
            }
        }
        self.stats.borrow_mut().copies_in += 1;
        self.dev.upload(embed_in, &self.staging).map_err(failed)?;

        let mut ple_idx = 0usize;
        for (layer_idx, layer) in layers.iter().enumerate() {
            if let Some(ple_w) = &layer.ple {
                let emb = self.gather_ple_slots(cfg, ple_w, steps, layer_idx)?;
                self.staging.clear();
                self.staging.extend(emb.iter().flat_map(|v| v.to_le_bytes()));
                self.stats.borrow_mut().copies_in += 1;
                self.dev.upload(&ple_ins[ple_idx], &self.staging).map_err(failed)?;
                ple_idx += 1;
            }
        }
        let mut pos_raw = Vec::with_capacity(steps.len() * 8);
        let mut rope_raw = Vec::with_capacity(steps.len() * 8);
        for step in steps {
            pos_raw.extend_from_slice(&(step.pos as u64).to_le_bytes());
            rope_raw.extend_from_slice(&(step.rope_pos as u64).to_le_bytes());
        }
        self.dev.upload(d_pos, &pos_raw).map_err(failed)?;
        self.dev.upload(d_rope_pos, &rope_raw).map_err(failed)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_batch_slots_body(
        &mut self,
        cfg: &Qwen4Config,
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        steps: &mut [SlotStep<'_, CudaPass>],
        slot_caps: &[usize],
        embed_in: &Buffer,
        ple_ins: &[Buffer],
        ple_conv_ptrs: &[Buffer],
        gdn_ring_ptrs: &[Buffer],
        gdn_state_ptrs: &[Buffer],
        d_pos: &Buffer,
        d_rope_pos: &Buffer,
        streams_out: &Buffer,
        last_out: &Buffer,
    ) -> Result<(), ModelError> {
        let batch = steps.len();
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let mut streams = self.vec(batch * hc_hidden)?;
        self.hyper
            .init_streams(Floats::first(embed_in, batch * cfg.hidden_size), streams.floats(), cfg.hc_count, batch)
            .map_err(failed)?;
        let mut ple_idx = 0usize;
        let mut gdn_idx = 0usize;
        for (layer_idx, layer) in layers.iter().enumerate() {
            if let Some(ple_w) = &layer.ple {
                self.ple_step_batch_slots_from_buf(
                    cfg,
                    ple_w,
                    batch,
                    &ple_ins[ple_idx],
                    &ple_conv_ptrs[ple_idx],
                    &mut streams,
                )?;
                ple_idx += 1;
            }
            let x = self.hc_mix_batch(cfg, &layer.attn_mixer, &streams, batch)?;
            let y = match &layer.attention {
                Attention::Linear(w) => {
                    let y = self.gdn_step_batch_slots_inner(
                        cfg,
                        w,
                        steps,
                        layer_idx,
                        &x,
                        &gdn_ring_ptrs[gdn_idx],
                        &gdn_state_ptrs[gdn_idx],
                        d_pos,
                    )?;
                    gdn_idx += 1;
                    y
                }
                Attention::Full(w) => self.full_attention_batch_slots_inner(
                    w,
                    steps,
                    layer_idx,
                    &x,
                    Some(d_pos),
                    Some(d_rope_pos),
                    Some(slot_caps),
                )?,
            };
            streams = self.hc_inject_batch(cfg, &layer.attn_mixer, &streams, &y, batch)?;
            let x = self.hc_mix_batch(cfg, &layer.mlp_mixer, &streams, batch)?;
            let y = self.moe_verify(cfg, &layer.moe, &x, batch)?;
            streams = self.hc_inject_batch(cfg, &layer.mlp_mixer, &streams, &y, batch)?;
        }
        let final_h = self.hc_mix_batch(cfg, final_mixer, &streams, batch)?;
        self.dev.copy_dto_d(streams_out, 0, streams.buffer(), 0, batch * hc_hidden * 4).map_err(failed)?;
        self.dev.copy_dto_d(last_out, 0, final_h.buffer(), 0, batch * cfg.hidden_size * 4).map_err(failed)?;
        self.last_hc_logits = None;
        Ok(())
    }
}

impl<'m> Qwen4Ops for CudaQwen4Ops<'m> {
    type V = DevVec<'m>;
    type Streams = DevVec<'m>;
    type Pass = CudaPass;
    type Snapshot = CudaPassSnapshot;
    type Tapped = DevVec<'m>;

    fn pack_tapped(&mut self, taps: &[DevVec<'m>]) -> Result<DevVec<'m>, ModelError> {
        let total: usize = taps.iter().map(DevVec::len).sum();
        let out = self.vec(total)?;
        let mut off = 0usize;
        for v in taps {
            let bytes = v.len() * 4;
            self.dev.copy_dto_d(out.buffer(), off, v.buffer(), 0, bytes).map_err(failed)?;
            off += bytes;
        }
        Ok(out)
    }

    fn concat_tapped(&mut self, rows: &[DevVec<'m>]) -> Result<DevVec<'m>, ModelError> {
        self.pack_tapped(rows)
    }

    fn new_pass(&mut self, cfg: &Qwen4Config, layer: usize, max_seq: usize) -> Result<CudaPass, ModelError> {
        let mut pass = CudaPass { cache: None, state: None, ple: None, positions: 0 };
        if cfg.is_full(layer) {
            let cache = self.qsa.cache(Self::config(cfg), max_seq).map_err(failed)?;
            self.caches.push(cache);
            pass.cache = Some((self.caches.len() - 1, Self::config(cfg)));
        } else {
            let state = self.gdn.zeros(Self::dims(cfg)).map_err(failed)?;
            self.states.push(state);
            pass.state = Some((self.states.len() - 1, Self::dims(cfg)));
        }
        if cfg.ple_layer_index(layer).is_some() {
            if !self.ple_tables.contains_key(&layer) {
                let resident_max = if cfg.weight_format == Qwen4WeightFormat::ModelOptNvfp4 {
                    // Keep the FP8 PLE table resident when unified memory has at least 16 GiB left
                    // after holding it, avoiding per-token pread syscalls and page-cache churn.
                    const HEADROOM: usize = 16 << 30;
                    self.dev.memory_info().ok().map(|(free, _)| free.saturating_sub(HEADROOM) as u64).unwrap_or(0)
                } else {
                    0
                };
                let io = PleIo::open_with_budget(&self.dir, cfg, layer, PleOpts::default(), resident_max)?;
                self.ple_tables.insert(layer, io);
            }
            let channels = cfg.hc_count * cfg.hidden_size;
            let taps = channels * cfg.ple_conv_kernel_size.saturating_sub(1) * cfg.ngram_size;
            let conv = self.dev.alloc(taps.max(1) * 4).map_err(failed)?;
            if let Err(e) = self.dev.upload(&conv, &vec![0u8; taps.max(1) * 4]) {
                let _ = self.dev.free(conv);
                return Err(failed(e));
            }
            self.ple_convs.push(conv);
            pass.ple = Some(PleState { layer, conv: self.ple_convs.len() - 1, channels, taps });
        }
        Ok(pass)
    }

    fn new_full_pass(&mut self, cfg: &Qwen4Config, max_seq: usize) -> Result<CudaPass, ModelError> {
        let config = Self::config(cfg);
        let cache = self.qsa.cache(config, max_seq).map_err(failed)?;
        self.caches.push(cache);
        Ok(CudaPass { cache: Some((self.caches.len() - 1, config)), state: None, ple: None, positions: 0 })
    }

    fn mtp_fuse(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        streams: &DevVec<'m>,
        token: u32,
    ) -> Result<DevVec<'m>, ModelError> {
        self.mtp_fuse_batch(cfg, embed, w, streams, &[token])
    }

    fn mtp_catchup_and_step(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut CudaPass,
        streams: &[DevVec<'m>],
        tokens: &[u32],
        pos: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        if tokens.is_empty() {
            return Err(ModelError::Capacity("mtp_catchup_and_step requires at least one token".into()));
        }
        if tokens.len() == 1 {
            return self.mtp_step_one(cfg, embed, w, pass, &streams[0], tokens[0], pos);
        }
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let packed = self.vec(tokens.len() * hc_hidden)?;
        for (i, s) in streams.iter().enumerate() {
            self.dev.copy_dto_d(packed.buffer(), i * hc_hidden * 4, s.buffer(), 0, hc_hidden * 4).map_err(failed)?;
        }
        let all = self.mtp_run_sweep(cfg, embed, w, pass, &packed, tokens, pos, pos)?;
        let last = self.vec(hc_hidden)?;
        self.dev
            .copy_dto_d(last.buffer(), 0, all.buffer(), (tokens.len() - 1) * hc_hidden * 4, hc_hidden * 4)
            .map_err(failed)?;
        Ok(last)
    }

    fn mtp_catchup_batch(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut CudaPass,
        streams: &[DevVec<'m>],
        tokens: &[u32],
        pos: usize,
    ) -> Result<(), ModelError> {
        if tokens.is_empty() {
            return Ok(());
        }
        if tokens.len() == 1 {
            let _ = self.mtp_step_one(cfg, embed, w, pass, &streams[0], tokens[0], pos)?;
            return Ok(());
        }
        let hc_hidden = cfg.hc_count * cfg.hidden_size;
        let packed = self.vec(tokens.len() * hc_hidden)?;
        for (i, s) in streams.iter().enumerate() {
            self.dev.copy_dto_d(packed.buffer(), i * hc_hidden * 4, s.buffer(), 0, hc_hidden * 4).map_err(failed)?;
        }
        let _ = self.mtp_run_sweep(cfg, embed, w, pass, &packed, tokens, pos, pos)?;
        Ok(())
    }

    fn mtp_step_one_shifted(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut CudaPass,
        streams: &DevVec<'m>,
        token: u32,
        pos: usize,
        rope_pos: usize,
    ) -> Option<Result<DevVec<'m>, ModelError>> {
        Some(self.mtp_run_sweep(cfg, embed, w, pass, streams, &[token], pos, rope_pos))
    }

    fn mtp_catchup_and_step_shifted(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut CudaPass,
        streams: &[DevVec<'m>],
        tokens: &[u32],
        pos: usize,
        rope_pos: usize,
    ) -> Option<Result<DevVec<'m>, ModelError>> {
        Some((|| -> Result<DevVec<'m>, ModelError> {
            if tokens.is_empty() {
                return Err(ModelError::Capacity("mtp_catchup_and_step_shifted requires at least one token".into()));
            }
            if tokens.len() == 1 {
                return self.mtp_run_sweep(cfg, embed, w, pass, &streams[0], tokens, pos, rope_pos);
            }
            let hc_hidden = cfg.hc_count * cfg.hidden_size;
            let packed = self.vec(tokens.len() * hc_hidden)?;
            for (i, s) in streams.iter().enumerate() {
                self.dev
                    .copy_dto_d(packed.buffer(), i * hc_hidden * 4, s.buffer(), 0, hc_hidden * 4)
                    .map_err(failed)?;
            }
            let all = self.mtp_run_sweep(cfg, embed, w, pass, &packed, tokens, pos, rope_pos)?;
            let last = self.vec(hc_hidden)?;
            self.dev
                .copy_dto_d(last.buffer(), 0, all.buffer(), (tokens.len() - 1) * hc_hidden * 4, hc_hidden * 4)
                .map_err(failed)?;
            Ok(last)
        })())
    }

    fn mtp_catchup_batch_shifted(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        w: &MtpWeights<'_>,
        pass: &mut CudaPass,
        streams: &[DevVec<'m>],
        tokens: &[u32],
        pos: usize,
        rope_pos: usize,
    ) -> Option<Result<(), ModelError>> {
        Some((|| -> Result<(), ModelError> {
            if tokens.is_empty() {
                return Ok(());
            }
            if tokens.len() == 1 {
                let _ = self.mtp_run_sweep(cfg, embed, w, pass, &streams[0], tokens, pos, rope_pos)?;
                return Ok(());
            }
            let hc_hidden = cfg.hc_count * cfg.hidden_size;
            let packed = self.vec(tokens.len() * hc_hidden)?;
            for (i, s) in streams.iter().enumerate() {
                self.dev
                    .copy_dto_d(packed.buffer(), i * hc_hidden * 4, s.buffer(), 0, hc_hidden * 4)
                    .map_err(failed)?;
            }
            let _ = self.mtp_run_sweep(cfg, embed, w, pass, &packed, tokens, pos, rope_pos)?;
            Ok(())
        })())
    }

    fn reset_pass(&mut self, pass: &mut CudaPass) -> Result<(), ModelError> {
        self.pending_verify = None;
        self.last_hc_logits = None;
        if let Some((i, config)) = pass.cache {
            self.qsa.reset(&mut self.caches[i], config).map_err(failed)?;
        }
        if let Some((i, dims)) = pass.state {
            self.gdn.reset(&self.states[i], dims).map_err(failed)?;
        }
        if let Some(ple) = pass.ple.as_ref() {
            self.dev.upload(&self.ple_convs[ple.conv], &vec![0u8; ple.taps.max(1) * 4]).map_err(failed)?;
        }
        pass.positions = 0;
        Ok(())
    }

    fn snapshot_pass(&mut self, _cfg: &Qwen4Config, pass: &CudaPass) -> Result<CudaPassSnapshot, ModelError> {
        let cache = match pass.cache {
            Some((i, config)) => {
                let (written, staging) = self.qsa.snapshot(&self.caches[i], config).map_err(failed)?;
                Some(qsa::Snapshot { written, staging, pages: Vec::new(), slabs: Vec::new() })
            }
            None => None,
        };
        let state = match pass.state {
            Some((i, dims)) => Some(self.gdn.snapshot(&self.states[i], dims).map_err(failed)?),
            None => None,
        };
        let ple = match pass.ple.as_ref() {
            Some(ple) => {
                self.dev.synchronize().map_err(failed)?;
                let mut buf = vec![0u8; ple.taps.max(1) * 4];
                self.dev.download(&self.ple_convs[ple.conv], &mut buf).map_err(failed)?;
                Some(buf)
            }
            None => None,
        };
        Ok(CudaPassSnapshot { cache, state, ple, positions: pass.positions })
    }

    fn snapshot_pass_full(&mut self, _cfg: &Qwen4Config, pass: &CudaPass) -> Result<CudaPassSnapshot, ModelError> {
        let cache = match pass.cache {
            Some((i, config)) => Some(self.qsa.snapshot_full(&self.caches[i], config).map_err(failed)?),
            None => None,
        };
        let state = match pass.state {
            Some((i, dims)) => Some(self.gdn.snapshot(&self.states[i], dims).map_err(failed)?),
            None => None,
        };
        let ple = match pass.ple.as_ref() {
            Some(ple) => {
                self.dev.synchronize().map_err(failed)?;
                let mut buf = vec![0u8; ple.taps.max(1) * 4];
                self.dev.download(&self.ple_convs[ple.conv], &mut buf).map_err(failed)?;
                Some(buf)
            }
            None => None,
        };
        Ok(CudaPassSnapshot { cache, state, ple, positions: pass.positions })
    }

    fn snapshot_bytes(snapshot: &CudaPassSnapshot) -> usize {
        let mut bytes = 0usize;
        if let Some(c) = &snapshot.cache {
            bytes += c.byte_size();
        }
        if let Some((conv, rec)) = &snapshot.state {
            bytes += conv.len() + rec.len();
        }
        if let Some(ple) = &snapshot.ple {
            bytes += ple.len();
        }
        bytes
    }

    fn restore_pass(
        &mut self,
        _cfg: &Qwen4Config,
        pass: &mut CudaPass,
        snapshot: &CudaPassSnapshot,
    ) -> Result<(), ModelError> {
        self.pending_verify = None;
        self.last_hc_logits = None;
        if let (Some((i, config)), Some(saved)) = (pass.cache, &snapshot.cache) {
            self.qsa.restore_snapshot(&mut self.caches[i], config, saved).map_err(failed)?;
        }
        if let (Some((i, dims)), Some((conv, rec))) = (pass.state, &snapshot.state) {
            self.gdn.restore(&self.states[i], dims, conv, rec).map_err(failed)?;
        }
        if let (Some(ple), Some(buf)) = (pass.ple.as_ref(), &snapshot.ple) {
            self.dev.upload(&self.ple_convs[ple.conv], buf).map_err(failed)?;
        }
        pass.positions = snapshot.positions;
        Ok(())
    }

    fn snapshot_streams(&mut self, streams: &DevVec<'m>) -> Result<Vec<f32>, ModelError> {
        self.fetch(streams.buffer(), streams.len())
    }

    fn restore_streams(&mut self, data: &[f32]) -> Result<DevVec<'m>, ModelError> {
        self.upload_floats(data)
    }

    fn feed_batch<'d>(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        passes: &mut [CudaPass],
        history: &[u32],
        tokens: &[u32],
        pos: usize,
        mut mtp: Option<MtpFeed<'_, '_, CudaPass, DevVec<'m>>>,
        mut dflash: Option<&mut (dyn Qwen4DFlash<DevVec<'m>> + 'd)>,
    ) -> FeedBatchResult<DevVec<'m>, DevVec<'m>> {
        if tokens.len() <= 1 {
            return None;
        }
        Some((|| -> Result<(DevVec<'m>, DevVec<'m>), ModelError> {
            let keep = cfg.ngram_size.saturating_sub(1);
            let hc_hidden = cfg.hc_count * cfg.hidden_size;
            let mut win_hist = history.to_vec();
            let mut cur_pos = pos;
            let mut prev_tail: Option<DevVec<'m>> = mtp.as_ref().and_then(|m| m.prev_streams.cloned());
            let mut mtp_pos = mtp.as_ref().map_or(0, |m| m.pos);
            let mut last_streams: Option<(DevVec<'m>, usize)> = None;
            let total_end = pos + tokens.len();
            let (df_taps, df_min_pos) = match dflash.as_deref() {
                Some(df) => (df.tap_layers().to_vec(), total_end.saturating_sub(df.sliding_window())),
                None => (Vec::new(), usize::MAX),
            };

            for chunk in tokens.chunks(PREFILL_SWEEP) {
                let mut window = Vec::with_capacity(win_hist.len() + chunk.len());
                window.extend_from_slice(&win_hist);
                window.extend_from_slice(chunk);
                let chunk_needs_taps = !df_taps.is_empty() && cur_pos + chunk.len() > df_min_pos;
                let chunk_taps: &[usize] = if chunk_needs_taps { &df_taps } else { &[] };

                let (streams, tapped) = if chunk.len() == 1 {
                    let mut s = self.embed(embed, chunk[0], cfg)?;
                    let mut captured: Vec<Option<DevVec<'m>>> = vec![None; chunk_taps.len()];
                    for (layer_idx, (layer, pass)) in layers.iter().zip(passes.iter_mut()).enumerate() {
                        if let Some(ple) = &layer.ple {
                            self.ple_step(cfg, ple, pass, &window, &mut s)?;
                        }
                        let x = self.hc_mix(cfg, &layer.attn_mixer, &s)?;
                        for (slot, &target_l) in chunk_taps.iter().enumerate() {
                            if target_l == layer_idx {
                                captured[slot] = Some(x.clone());
                            }
                        }
                        let y = match &layer.attention {
                            Attention::Linear(w) => self.linear_attention_step(cfg, w, pass, &x)?,
                            Attention::Full(w) => self.full_attention_step(cfg, w, pass, &x, cur_pos)?,
                        };
                        s = self.hc_inject(cfg, &layer.attn_mixer, &s, &y)?;
                        let x = self.hc_mix(cfg, &layer.mlp_mixer, &s)?;
                        let y = self.moe_step(cfg, &layer.moe, &x)?;
                        s = self.hc_inject(cfg, &layer.mlp_mixer, &s, &y)?;
                    }
                    let tap = if chunk_taps.is_empty() {
                        None
                    } else {
                        let ordered: Vec<DevVec<'m>> =
                            captured.into_iter().map(|v| v.expect("tapped layer ran")).collect();
                        Some(self.pack_tapped(&ordered)?)
                    };
                    (s, tap)
                } else {
                    self.run_sweep(cfg, embed, layers, passes, &window, chunk, cur_pos, chunk_taps)?
                };

                if let (Some(df), Some(t)) = (dflash.as_deref_mut(), tapped.as_ref()) {
                    df.ingest_context(t, cur_pos, chunk.len())?;
                }

                if let Some(mtp_feed) = mtp.as_mut() {
                    if let Some(prev) = prev_tail.as_ref() {
                        let in_streams = self.vec(chunk.len() * hc_hidden)?;
                        self.dev.copy_dto_d(in_streams.buffer(), 0, prev.buffer(), 0, hc_hidden * 4).map_err(failed)?;
                        if chunk.len() > 1 {
                            self.dev
                                .copy_dto_d(
                                    in_streams.buffer(),
                                    hc_hidden * 4,
                                    streams.buffer(),
                                    0,
                                    (chunk.len() - 1) * hc_hidden * 4,
                                )
                                .map_err(failed)?;
                        }
                        let _ = self.mtp_run_sweep(
                            cfg,
                            embed,
                            mtp_feed.weights,
                            mtp_feed.pass,
                            &in_streams,
                            chunk,
                            mtp_pos,
                            mtp_pos,
                        )?;
                        mtp_pos += chunk.len();
                    } else if chunk.len() > 1 {
                        let n = chunk.len() - 1;
                        let in_streams = self.vec(n * hc_hidden)?;
                        self.dev
                            .copy_dto_d(in_streams.buffer(), 0, streams.buffer(), 0, n * hc_hidden * 4)
                            .map_err(failed)?;
                        let _ = self.mtp_run_sweep(
                            cfg,
                            embed,
                            mtp_feed.weights,
                            mtp_feed.pass,
                            &in_streams,
                            &chunk[1..],
                            mtp_pos,
                            mtp_pos,
                        )?;
                        mtp_pos += n;
                    }
                    let tail = if chunk.len() == 1 {
                        streams.clone()
                    } else {
                        let t = self.vec(hc_hidden)?;
                        self.dev
                            .copy_dto_d(
                                t.buffer(),
                                0,
                                streams.buffer(),
                                (chunk.len() - 1) * hc_hidden * 4,
                                hc_hidden * 4,
                            )
                            .map_err(failed)?;
                        t
                    };
                    prev_tail = Some(tail);
                }

                if keep == 0 {
                    win_hist.clear();
                } else if window.len() >= keep {
                    win_hist.clear();
                    win_hist.extend_from_slice(&window[window.len() - keep..]);
                } else {
                    win_hist = window;
                }
                cur_pos += chunk.len();
                last_streams = Some((streams, chunk.len()));
            }

            let (streams, batch) = last_streams.expect("non-empty tokens");
            let final_s = if let Some(tail) = prev_tail {
                tail
            } else if batch == 1 {
                streams
            } else {
                let tail = self.vec(hc_hidden)?;
                self.small
                    .copy(
                        Floats { buffer: streams.buffer(), at: (batch - 1) * hc_hidden, len: hc_hidden },
                        tail.floats(),
                    )
                    .map_err(failed)?;
                tail
            };
            let last = self.final_mix(cfg, final_mixer, &final_s)?;
            Ok((last, final_s))
        })())
    }

    fn feed_multimodal_batch<'d>(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        passes: &mut [CudaPass],
        history: &[u32],
        tokens: &[u32],
        pos: usize,
        pos_thw: &[[u32; 3]],
        image_embeds: &[f32],
        video_embeds: &[f32],
        mut mtp: Option<MtpFeed<'_, '_, CudaPass, DevVec<'m>>>,
        mut dflash: Option<&mut (dyn Qwen4DFlash<DevVec<'m>> + 'd)>,
    ) -> FeedBatchResult<DevVec<'m>, DevVec<'m>> {
        if tokens.len() <= 1 {
            return None;
        }
        Some((|| -> Result<(DevVec<'m>, DevVec<'m>), ModelError> {
            let keep = cfg.ngram_size.saturating_sub(1);
            let hc_hidden = cfg.hc_count * cfg.hidden_size;
            let pos_buf = self.upload_mrope_pos(pos_thw)?;
            let mrope = qsa::MropeArgs { pos_thw: &pos_buf, section: cfg.mrope_section_array() };
            let mut win_hist = history.to_vec();
            let mut cur_pos = pos;
            let mut img_cursor = 0usize;
            let mut vid_cursor = 0usize;
            let mut prev_tail: Option<DevVec<'m>> = mtp.as_ref().and_then(|m| m.prev_streams.cloned());
            let mut mtp_pos = mtp.as_ref().map_or(0, |m| m.pos);
            let mut last_streams: Option<(DevVec<'m>, usize)> = None;
            let total_end = pos + tokens.len();
            let (df_taps, df_min_pos) = match dflash.as_deref() {
                Some(df) => (df.tap_layers().to_vec(), total_end.saturating_sub(df.sliding_window())),
                None => (Vec::new(), usize::MAX),
            };

            for chunk in tokens.chunks(PREFILL_SWEEP) {
                let mut window = Vec::with_capacity(win_hist.len() + chunk.len());
                window.extend_from_slice(&win_hist);
                window.extend_from_slice(chunk);
                let chunk_needs_taps = !df_taps.is_empty() && cur_pos + chunk.len() > df_min_pos;
                let chunk_taps: &[usize] = if chunk_needs_taps { &df_taps } else { &[] };

                let init_streams = self.embed_batch_multimodal(
                    embed,
                    chunk,
                    cfg,
                    image_embeds,
                    video_embeds,
                    &mut img_cursor,
                    &mut vid_cursor,
                )?;
                let (streams, tapped) = self.run_sweep_streams(
                    cfg,
                    layers,
                    passes,
                    &window,
                    chunk.len(),
                    cur_pos,
                    chunk_taps,
                    init_streams,
                    Some(mrope),
                )?;

                if let (Some(df), Some(t)) = (dflash.as_deref_mut(), tapped.as_ref()) {
                    df.ingest_context(t, cur_pos, chunk.len())?;
                }

                if let Some(mtp_feed) = mtp.as_mut() {
                    if let Some(prev) = prev_tail.as_ref() {
                        let in_streams = self.vec(chunk.len() * hc_hidden)?;
                        self.dev.copy_dto_d(in_streams.buffer(), 0, prev.buffer(), 0, hc_hidden * 4).map_err(failed)?;
                        if chunk.len() > 1 {
                            self.dev
                                .copy_dto_d(
                                    in_streams.buffer(),
                                    hc_hidden * 4,
                                    streams.buffer(),
                                    0,
                                    (chunk.len() - 1) * hc_hidden * 4,
                                )
                                .map_err(failed)?;
                        }
                        let _ = self.mtp_run_sweep_mrope(
                            cfg,
                            embed,
                            mtp_feed.weights,
                            mtp_feed.pass,
                            &in_streams,
                            chunk,
                            mtp_pos,
                            mrope,
                        )?;
                        mtp_pos += chunk.len();
                    } else if chunk.len() > 1 {
                        let n = chunk.len() - 1;
                        let in_streams = self.vec(n * hc_hidden)?;
                        self.dev
                            .copy_dto_d(in_streams.buffer(), 0, streams.buffer(), 0, n * hc_hidden * 4)
                            .map_err(failed)?;
                        let _ = self.mtp_run_sweep_mrope(
                            cfg,
                            embed,
                            mtp_feed.weights,
                            mtp_feed.pass,
                            &in_streams,
                            &chunk[1..],
                            mtp_pos,
                            mrope,
                        )?;
                        mtp_pos += n;
                    }
                    let tail = if chunk.len() == 1 {
                        streams.clone()
                    } else {
                        let t = self.vec(hc_hidden)?;
                        self.dev
                            .copy_dto_d(
                                t.buffer(),
                                0,
                                streams.buffer(),
                                (chunk.len() - 1) * hc_hidden * 4,
                                hc_hidden * 4,
                            )
                            .map_err(failed)?;
                        t
                    };
                    prev_tail = Some(tail);
                }

                if keep == 0 {
                    win_hist.clear();
                } else if window.len() >= keep {
                    win_hist.clear();
                    win_hist.extend_from_slice(&window[window.len() - keep..]);
                } else {
                    win_hist = window;
                }
                cur_pos += chunk.len();
                last_streams = Some((streams, chunk.len()));
            }

            let (streams, batch) = last_streams.expect("non-empty tokens");
            let final_s = if let Some(tail) = prev_tail {
                tail
            } else if batch == 1 {
                streams
            } else {
                let tail = self.vec(hc_hidden)?;
                self.small
                    .copy(
                        Floats { buffer: streams.buffer(), at: (batch - 1) * hc_hidden, len: hc_hidden },
                        tail.floats(),
                    )
                    .map_err(failed)?;
                tail
            };
            let last = self.final_mix(cfg, final_mixer, &final_s)?;
            Ok((last, final_s))
        })())
    }

    fn step_one(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        passes: &mut [CudaPass],
        history: &[u32],
        token: u32,
        pos: usize,
        rope_pos: usize,
        tap_layers: &[usize],
    ) -> StepOneResult<DevVec<'m>, DevVec<'m>, DevVec<'m>> {
        if self.dev.timing() || !passes.iter().all(|p| p.state.is_none() || p.positions == pos) {
            return None;
        }
        Some((|| -> Result<(DevVec<'m>, DevVec<'m>, Option<DevVec<'m>>), ModelError> {
            let (sparse, score_blocks_cap, splits) = Self::graph_qsa_shape(cfg, pos, 1);
            let qsa_gen = self.prepare_qsa_for_graph(passes, pos, 1, score_blocks_cap, splits)?;
            let tap_count = tap_layers.len();
            let key = GraphKey {
                batch: 1,
                layers_ptr: layers.as_ptr() as usize,
                final_ptr: final_mixer.norm.as_ptr() as usize,
                unembed_ptr: 0,
                sparse,
                score_blocks_cap,
                splits,
                tap_hash: hash_taps(tap_layers),
                top_k: 0,
                qsa_gen,
                weights_gen: self.weights_gen,
            };
            let hc_hidden = cfg.hc_count * cfg.hidden_size;
            let ple_count = layers.iter().filter(|l| l.ple.is_some()).count();
            let mut slot = match self.graphs.remove(&1) {
                Some(s) if s.ple_ins.len() == ple_count && s.last_out.is_some() && s.tap_count == tap_count => s,
                Some(old) => {
                    old.free(self.dev);
                    self.alloc_graph_slot(cfg, layers, 1, false, tap_count, key)?
                }
                None => self.alloc_graph_slot(cfg, layers, 1, false, tap_count, key)?,
            };

            let res = (|| -> Result<(DevVec<'m>, DevVec<'m>, Option<DevVec<'m>>), ModelError> {
                self.upload_graph_inputs(
                    cfg,
                    embed,
                    layers,
                    passes,
                    history,
                    &[token],
                    pos,
                    rope_pos,
                    &slot.embed_in,
                    &slot.ple_ins,
                    &slot.d_pos,
                    &slot.d_rope_pos,
                )?;
                let last_out = slot.last_out.expect("step_one slot has last_out");
                let tapped_out = slot.tapped_out;
                if slot.warm && slot.key == key {
                    if let Some(exec) = slot.exec.as_ref() {
                        self.dev.launch_graph(exec).map_err(failed)?;
                        for pass in passes.iter_mut() {
                            if pass.state.is_some() {
                                pass.positions += 1;
                            }
                            if let Some((cache_idx, _)) = pass.cache {
                                self.qsa.advance_written(&mut self.caches[cache_idx], pos + 1);
                            }
                        }
                        self.stats.borrow_mut().matmat += slot.matmat_count;
                    } else {
                        self.last_hc_logits = None;
                        std::mem::swap(&mut self.pool, &mut slot.pool);
                        let matmat_before = self.stats.borrow().matmat;
                        let cap_res = (|| -> Result<CudaGraphExec, ModelError> {
                            self.dev.begin_capture().map_err(failed)?;
                            let body_res = self.run_step_one_body(
                                cfg,
                                layers,
                                final_mixer,
                                passes,
                                pos,
                                rope_pos,
                                score_blocks_cap,
                                &slot.embed_in,
                                &slot.ple_ins,
                                &slot.d_pos,
                                &slot.d_rope_pos,
                                &slot.streams_out,
                                &last_out,
                                tap_layers,
                                tapped_out.as_ref(),
                            );
                            if let Err(e) = body_res {
                                self.dev.abort_capture();
                                return Err(e);
                            }
                            self.dev.end_capture().map_err(failed)
                        })();
                        self.last_hc_logits = None;
                        std::mem::swap(&mut self.pool, &mut slot.pool);
                        let exec = cap_res?;
                        slot.matmat_count = self.stats.borrow().matmat - matmat_before;
                        self.dev.launch_graph(&exec).map_err(failed)?;
                        slot.exec = Some(exec);
                    }
                } else {
                    if let Some(old_exec) = slot.exec.take() {
                        let _ = self.dev.destroy_graph(old_exec);
                    }
                    self.last_hc_logits = None;
                    std::mem::swap(&mut self.pool, &mut slot.pool);
                    let body_res = self.run_step_one_body(
                        cfg,
                        layers,
                        final_mixer,
                        passes,
                        pos,
                        rope_pos,
                        score_blocks_cap,
                        &slot.embed_in,
                        &slot.ple_ins,
                        &slot.d_pos,
                        &slot.d_rope_pos,
                        &slot.streams_out,
                        &last_out,
                        tap_layers,
                        tapped_out.as_ref(),
                    );
                    self.last_hc_logits = None;
                    std::mem::swap(&mut self.pool, &mut slot.pool);
                    body_res?;
                    slot.key = GraphKey { qsa_gen: self.qsa_scratch_gen(passes), weights_gen: self.weights_gen, ..key };
                    slot.warm = true;
                }
                let last = self.vec(cfg.hidden_size)?;
                let streams = self.vec(hc_hidden)?;
                self.dev.copy_dto_d(last.buffer(), 0, &last_out, 0, cfg.hidden_size * 4).map_err(failed)?;
                self.dev.copy_dto_d(streams.buffer(), 0, &slot.streams_out, 0, hc_hidden * 4).map_err(failed)?;
                let tapped = match tapped_out {
                    Some(tb) => {
                        let out = self.vec(tap_count * cfg.hidden_size)?;
                        self.dev
                            .copy_dto_d(out.buffer(), 0, &tb, 0, tap_count * cfg.hidden_size * 4)
                            .map_err(failed)?;
                        Some(out)
                    }
                    None => None,
                };
                Ok((last, streams, tapped))
            })();

            match res {
                Ok(out) => {
                    self.graphs.insert(1, slot);
                    Ok(out)
                }
                Err(e) => {
                    slot.free(self.dev);
                    Err(e)
                }
            }
        })())
    }

    fn step_batch_slots(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        steps: &mut [SlotStep<'_, CudaPass>],
    ) -> StepBatchSlotsResult<DevVec<'m>, DevVec<'m>> {
        let batch = steps.len();
        if batch < 2 {
            return None;
        }
        Some((|| -> Result<Vec<(DevVec<'m>, DevVec<'m>)>, ModelError> {
            let hidden = cfg.hidden_size;
            let hc_hidden = cfg.hc_count * hidden;
            let can_graph = (2..=MATMAT_MAX_BATCH).contains(&batch)
                && !self.dev.timing()
                && steps.iter().all(|s| s.passes.iter().all(|p| p.state.is_none() || p.positions == s.pos));
            if can_graph {
                let (slot_caps, slots_hash) = self.prepare_multi_qsa_for_graph(cfg, steps)?;
                let key = MultiSlotGraphKey {
                    batch,
                    layers_ptr: layers.as_ptr() as usize,
                    final_ptr: final_mixer.norm.as_ptr() as usize,
                    slots_hash,
                    weights_gen: self.weights_gen,
                };
                let ple_count = layers.iter().filter(|l| l.ple.is_some()).count();
                let gdn_count = layers.iter().filter(|l| matches!(l.attention, Attention::Linear(_))).count();
                let mut slot = match self.multi_graphs.remove(&batch) {
                    Some(s) if s.ple_ins.len() == ple_count && s.gdn_ring_ptrs.len() == gdn_count => s,
                    Some(old) => {
                        old.free(self.dev);
                        self.alloc_multi_graph_slot(cfg, layers, batch, key)?
                    }
                    None => self.alloc_multi_graph_slot(cfg, layers, batch, key)?,
                };

                let res = (|| -> Result<Vec<(DevVec<'m>, DevVec<'m>)>, ModelError> {
                    self.upload_multi_graph_inputs(
                        cfg,
                        embed,
                        layers,
                        steps,
                        &slot.embed_in,
                        &slot.ple_ins,
                        &slot.d_pos,
                        &slot.d_rope_pos,
                    )?;
                    if slot.warm && slot.key == key {
                        if let Some(exec) = slot.exec.as_ref() {
                            self.dev.launch_graph(exec).map_err(failed)?;
                            for step in steps.iter_mut() {
                                for pass in step.passes.iter_mut() {
                                    if pass.state.is_some() {
                                        pass.positions += 1;
                                    }
                                    if let Some((cache_idx, _)) = pass.cache {
                                        self.qsa.advance_written(&mut self.caches[cache_idx], step.pos + 1);
                                    }
                                }
                            }
                            self.stats.borrow_mut().matmat += slot.matmat_count;
                        } else {
                            self.last_hc_logits = None;
                            std::mem::swap(&mut self.pool, &mut slot.pool);
                            let matmat_before = self.stats.borrow().matmat;
                            let cap_res = (|| -> Result<CudaGraphExec, ModelError> {
                                self.dev.begin_capture().map_err(failed)?;
                                let body_res = self.run_batch_slots_body(
                                    cfg,
                                    layers,
                                    final_mixer,
                                    steps,
                                    &slot_caps,
                                    &slot.embed_in,
                                    &slot.ple_ins,
                                    &slot.ple_conv_ptrs,
                                    &slot.gdn_ring_ptrs,
                                    &slot.gdn_state_ptrs,
                                    &slot.d_pos,
                                    &slot.d_rope_pos,
                                    &slot.streams_out,
                                    &slot.last_out,
                                );
                                if let Err(e) = body_res {
                                    self.dev.abort_capture();
                                    return Err(e);
                                }
                                self.dev.end_capture().map_err(failed)
                            })();
                            self.last_hc_logits = None;
                            std::mem::swap(&mut self.pool, &mut slot.pool);
                            let exec = cap_res?;
                            slot.matmat_count = self.stats.borrow().matmat - matmat_before;
                            self.dev.launch_graph(&exec).map_err(failed)?;
                            slot.exec = Some(exec);
                        }
                    } else {
                        if let Some(old_exec) = slot.exec.take() {
                            let _ = self.dev.destroy_graph(old_exec);
                        }
                        self.upload_multi_graph_ptrs(
                            layers,
                            steps,
                            &slot.ple_conv_ptrs,
                            &slot.gdn_ring_ptrs,
                            &slot.gdn_state_ptrs,
                        )?;
                        self.last_hc_logits = None;
                        std::mem::swap(&mut self.pool, &mut slot.pool);
                        let body_res = self.run_batch_slots_body(
                            cfg,
                            layers,
                            final_mixer,
                            steps,
                            &slot_caps,
                            &slot.embed_in,
                            &slot.ple_ins,
                            &slot.ple_conv_ptrs,
                            &slot.gdn_ring_ptrs,
                            &slot.gdn_state_ptrs,
                            &slot.d_pos,
                            &slot.d_rope_pos,
                            &slot.streams_out,
                            &slot.last_out,
                        );
                        self.last_hc_logits = None;
                        std::mem::swap(&mut self.pool, &mut slot.pool);
                        body_res?;
                        slot.key = MultiSlotGraphKey {
                            slots_hash: self.multi_slots_hash(cfg, steps),
                            weights_gen: self.weights_gen,
                            ..key
                        };
                        slot.warm = true;
                    }
                    let mut out = Vec::with_capacity(batch);
                    for b in 0..batch {
                        let last_b = self.vec(hidden)?;
                        self.dev
                            .copy_dto_d(last_b.buffer(), 0, &slot.last_out, b * hidden * 4, hidden * 4)
                            .map_err(failed)?;
                        let streams_b = self.vec(hc_hidden)?;
                        self.dev
                            .copy_dto_d(streams_b.buffer(), 0, &slot.streams_out, b * hc_hidden * 4, hc_hidden * 4)
                            .map_err(failed)?;
                        out.push((last_b, streams_b));
                    }
                    Ok(out)
                })();

                return match res {
                    Ok(out) => {
                        self.multi_graphs.insert(batch, slot);
                        Ok(out)
                    }
                    Err(e) => {
                        slot.free(self.dev);
                        Err(e)
                    }
                };
            }

            self.last_hc_logits = None;
            let tokens: Vec<u32> = steps.iter().map(|s| s.token).collect();
            let mut streams = self.embed_batch(embed, &tokens, cfg)?;
            for (layer_idx, layer) in layers.iter().enumerate() {
                if let Some(ple) = &layer.ple {
                    self.ple_step_batch_slots(cfg, ple, steps, layer_idx, &mut streams)?;
                }
                let x = self.hc_mix_batch(cfg, &layer.attn_mixer, &streams, batch)?;
                let y = match &layer.attention {
                    Attention::Linear(w) => self.gdn_step_batch_slots(cfg, w, steps, layer_idx, &x)?,
                    Attention::Full(w) => self.full_attention_batch_slots(w, steps, layer_idx, &x)?,
                };
                streams = self.hc_inject_batch(cfg, &layer.attn_mixer, &streams, &y, batch)?;
                let x = self.hc_mix_batch(cfg, &layer.mlp_mixer, &streams, batch)?;
                let y = if batch <= 8 {
                    self.moe_verify(cfg, &layer.moe, &x, batch)?
                } else {
                    self.moe_batch(cfg, &layer.moe, &x, batch)?
                };
                streams = self.hc_inject_batch(cfg, &layer.mlp_mixer, &streams, &y, batch)?;
            }
            let final_h = self.hc_mix_batch(cfg, final_mixer, &streams, batch)?;
            self.last_hc_logits = None;
            let mut out = Vec::with_capacity(batch);
            for b in 0..batch {
                let last_b = self.vec(hidden)?;
                self.dev
                    .copy_dto_d(last_b.buffer(), 0, final_h.buffer(), b * hidden * 4, hidden * 4)
                    .map_err(failed)?;
                let streams_b = self.vec(hc_hidden)?;
                self.dev
                    .copy_dto_d(streams_b.buffer(), 0, streams.buffer(), b * hc_hidden * 4, hc_hidden * 4)
                    .map_err(failed)?;
                out.push((last_b, streams_b));
            }
            Ok(out)
        })())
    }

    fn verify_batch(
        &mut self,
        cfg: &Qwen4Config,
        embed: &[u8],
        unembed: &[u8],
        layers: &[Layer<'_>],
        final_mixer: &Mixer,
        passes: &mut [CudaPass],
        history: &[u32],
        tokens: &[u32],
        pos: usize,
        rope_pos: usize,
        tap_layers: &[usize],
        top_k: usize,
        presence: Option<PresencePenalty<'_>>,
    ) -> VerifyBatchResult<DevVec<'m>, DevVec<'m>> {
        let batch = tokens.len();
        if !(2..=MAX_DRAFT + 1).contains(&batch) {
            return None;
        }
        let effective_k = if (1..=VERIFY_TOPK_MAX).contains(&top_k) && top_k <= cfg.vocab_size { top_k } else { 0 };
        Some((|| -> Result<VerifyBatch<DevVec<'m>, DevVec<'m>>, ModelError> {
            self.ensure_verify_checkpoints(cfg, passes, batch - 1)?;
            if effective_k > 0 {
                self.upload_presence(cfg.vocab_size, tokens, presence)?;
            }
            let mut window = Vec::with_capacity(history.len() + batch);
            window.extend_from_slice(history);
            window.extend_from_slice(tokens);
            let tap_count = tap_layers.len();

            let can_graph = !self.dev.timing() && passes.iter().all(|p| p.state.is_none() || p.positions == pos);
            if can_graph {
                let (sparse, score_blocks_cap, splits) = Self::graph_qsa_shape(cfg, pos, batch);
                let qsa_gen = self.prepare_qsa_for_graph(passes, pos, batch, score_blocks_cap, splits)?;
                let key = GraphKey {
                    batch,
                    layers_ptr: layers.as_ptr() as usize,
                    final_ptr: final_mixer.norm.as_ptr() as usize,
                    unembed_ptr: unembed.as_ptr() as usize,
                    sparse,
                    score_blocks_cap,
                    splits,
                    tap_hash: hash_taps(tap_layers),
                    top_k: effective_k,
                    qsa_gen,
                    weights_gen: self.weights_gen,
                };
                let hc_hidden = cfg.hc_count * cfg.hidden_size;
                let ple_count = layers.iter().filter(|l| l.ple.is_some()).count();
                let mut slot = match self.graphs.remove(&batch) {
                    Some(s)
                        if s.ple_ins.len() == ple_count
                            && s.logits_out.is_some()
                            && s.topk_ids_out.is_some()
                            && s.topk_vals_out.is_some()
                            && s.tap_count == tap_count =>
                    {
                        s
                    }
                    Some(old) => {
                        old.free(self.dev);
                        self.alloc_graph_slot(cfg, layers, batch, true, tap_count, key)?
                    }
                    None => self.alloc_graph_slot(cfg, layers, batch, true, tap_count, key)?,
                };

                let res = (|| -> Result<VerifyBatch<DevVec<'m>, DevVec<'m>>, ModelError> {
                    self.upload_graph_inputs(
                        cfg,
                        embed,
                        layers,
                        passes,
                        &window,
                        tokens,
                        pos,
                        rope_pos,
                        &slot.embed_in,
                        &slot.ple_ins,
                        &slot.d_pos,
                        &slot.d_rope_pos,
                    )?;
                    let logits_out = slot.logits_out.expect("verify slot has logits_out");
                    let topk_ids_out = slot.topk_ids_out.expect("verify slot has topk_ids_out");
                    let topk_vals_out = slot.topk_vals_out.expect("verify slot has topk_vals_out");
                    let tapped_out = slot.tapped_out;
                    if slot.warm && slot.key == key {
                        if let Some(exec) = slot.exec.as_ref() {
                            self.dev.launch_graph(exec).map_err(failed)?;
                            for pass in passes.iter_mut() {
                                if pass.state.is_some() {
                                    pass.positions += batch;
                                }
                                if let Some((cache_idx, _)) = pass.cache {
                                    self.qsa.advance_written(&mut self.caches[cache_idx], pos + batch);
                                }
                            }
                            self.stats.borrow_mut().matmat += slot.matmat_count;
                        } else {
                            self.last_hc_logits = None;
                            std::mem::swap(&mut self.pool, &mut slot.pool);
                            let matmat_before = self.stats.borrow().matmat;
                            let cap_res = (|| -> Result<(CudaGraphExec, QsaNorms), ModelError> {
                                self.dev.begin_capture().map_err(failed)?;
                                let qsa_norms = match self.run_verify_body(
                                    cfg,
                                    unembed,
                                    layers,
                                    final_mixer,
                                    passes,
                                    pos,
                                    rope_pos,
                                    batch,
                                    score_blocks_cap,
                                    &slot.embed_in,
                                    &slot.ple_ins,
                                    &slot.d_pos,
                                    &slot.d_rope_pos,
                                    &slot.streams_out,
                                    &logits_out,
                                    effective_k,
                                    &topk_ids_out,
                                    &topk_vals_out,
                                    tap_layers,
                                    tapped_out.as_ref(),
                                ) {
                                    Ok(n) => n,
                                    Err(e) => {
                                        self.dev.abort_capture();
                                        return Err(e);
                                    }
                                };
                                let exec = self.dev.end_capture().map_err(failed)?;
                                Ok((exec, qsa_norms))
                            })();
                            self.last_hc_logits = None;
                            std::mem::swap(&mut self.pool, &mut slot.pool);
                            let (exec, qsa_norms) = cap_res?;
                            slot.matmat_count = self.stats.borrow().matmat - matmat_before;
                            slot.qsa_norms = qsa_norms;
                            self.dev.launch_graph(&exec).map_err(failed)?;
                            slot.exec = Some(exec);
                        }
                    } else {
                        if let Some(old_exec) = slot.exec.take() {
                            let _ = self.dev.destroy_graph(old_exec);
                        }
                        self.last_hc_logits = None;
                        std::mem::swap(&mut self.pool, &mut slot.pool);
                        let body_res = self.run_verify_body(
                            cfg,
                            unembed,
                            layers,
                            final_mixer,
                            passes,
                            pos,
                            rope_pos,
                            batch,
                            score_blocks_cap,
                            &slot.embed_in,
                            &slot.ple_ins,
                            &slot.d_pos,
                            &slot.d_rope_pos,
                            &slot.streams_out,
                            &logits_out,
                            effective_k,
                            &topk_ids_out,
                            &topk_vals_out,
                            tap_layers,
                            tapped_out.as_ref(),
                        );
                        self.last_hc_logits = None;
                        std::mem::swap(&mut self.pool, &mut slot.pool);
                        slot.qsa_norms = body_res?;
                        slot.key =
                            GraphKey { qsa_gen: self.qsa_scratch_gen(passes), weights_gen: self.weights_gen, ..key };
                        slot.warm = true;
                    }
                    let mut per_token_streams = Vec::with_capacity(batch);
                    for t in 0..batch {
                        let row = self.vec(hc_hidden)?;
                        self.dev
                            .copy_dto_d(row.buffer(), 0, &slot.streams_out, t * hc_hidden * 4, hc_hidden * 4)
                            .map_err(failed)?;
                        per_token_streams.push(row);
                    }
                    let tapped = match tapped_out {
                        Some(tb) => {
                            let out = self.vec(batch * tap_count * cfg.hidden_size)?;
                            self.dev
                                .copy_dto_d(out.buffer(), 0, &tb, 0, batch * tap_count * cfg.hidden_size * 4)
                                .map_err(failed)?;
                            Some(out)
                        }
                        None => None,
                    };
                    let logits = if effective_k > 0 {
                        let pairs = self.fetch_topk(&topk_ids_out, &topk_vals_out, batch * effective_k)?;
                        VerifyLogits::TopK { k: effective_k, pairs }
                    } else {
                        VerifyLogits::Full(self.fetch(&logits_out, batch * cfg.vocab_size)?)
                    };
                    self.pending_verify =
                        Some(PendingVerify { pos, rope_pos, batch, qsa_norms: slot.qsa_norms.clone() });
                    Ok(VerifyBatch { logits, streams: per_token_streams, tapped })
                })();

                return match res {
                    Ok(out) => {
                        self.graphs.insert(batch, slot);
                        Ok(out)
                    }
                    Err(e) => {
                        slot.free(self.dev);
                        Err(e)
                    }
                };
            }

            let mut streams = self.embed_batch(embed, tokens, cfg)?;
            let mut qsa_norms = Vec::new();
            let tapped = if tap_count == 0 { None } else { Some(self.vec(batch * tap_count * cfg.hidden_size)?) };
            for (layer_idx, (layer, pass)) in layers.iter().zip(passes.iter_mut()).enumerate() {
                if let Some(ple) = &layer.ple {
                    self.ple_step_verify(cfg, ple, pass, &window, batch, &mut streams)?;
                }
                let x = self.hc_mix_batch(cfg, &layer.attn_mixer, &streams, batch)?;
                if let Some(ref tap_buf) = tapped {
                    for (slot, &target_l) in tap_layers.iter().enumerate() {
                        if target_l == layer_idx {
                            self.scatter_tap(x.buffer(), tap_buf.buffer(), batch, cfg.hidden_size, tap_count, slot)?;
                        }
                    }
                }
                let y = match &layer.attention {
                    Attention::Linear(w) => {
                        let Some((state, _)) = pass.state else {
                            return Err(ModelError::Device("a linear layer has no recurrent state".into()));
                        };
                        let y = self.gdn_step_verify(cfg, w, state, pass.positions, &x, batch)?;
                        pass.positions += batch;
                        y
                    }
                    Attention::Full(w) => {
                        let Some((cache_idx, config)) = pass.cache else {
                            return Err(ModelError::Device("a full layer has no key cache".into()));
                        };
                        let staging_before = self.verify_qsa[&cache_idx];
                        self.qsa.save_staging(&self.caches[cache_idx], &staging_before, config).map_err(failed)?;
                        let index_k_norm = self.param(&w.index_k_norm)?;
                        qsa_norms.push((cache_idx, config, index_k_norm));
                        self.full_attention_batch_shifted(w, pass, &x, pos, rope_pos, batch)?
                    }
                };
                streams = self.hc_inject_batch(cfg, &layer.attn_mixer, &streams, &y, batch)?;
                let x = self.hc_mix_batch(cfg, &layer.mlp_mixer, &streams, batch)?;
                let y = self.moe_verify(cfg, &layer.moe, &x, batch)?;
                streams = self.hc_inject_batch(cfg, &layer.mlp_mixer, &streams, &y, batch)?;
            }

            let hc_hidden = cfg.hc_count * cfg.hidden_size;
            let mut per_token_streams = Vec::with_capacity(batch);
            for t in 0..batch {
                let row = self.vec(hc_hidden)?;
                self.dev
                    .copy_dto_d(row.buffer(), 0, streams.buffer(), t * hc_hidden * 4, hc_hidden * 4)
                    .map_err(failed)?;
                per_token_streams.push(row);
            }
            let final_h = self.hc_mix_batch(cfg, final_mixer, &streams, batch)?;
            let unembed_buf = self.on_device(unembed)?;
            let logits_dev = self.product_batch(unembed_buf, cfg.vocab_size, cfg.hidden_size, &final_h, batch)?;
            let logits = if effective_k > 0 {
                let ids = self.vec(batch * effective_k)?;
                let vals = self.vec(batch * effective_k)?;
                self.launch_topk_rows(
                    logits_dev.buffer(),
                    batch,
                    cfg.vocab_size,
                    effective_k,
                    ids.buffer(),
                    vals.buffer(),
                )?;
                let pairs = self.fetch_topk(ids.buffer(), vals.buffer(), batch * effective_k)?;
                VerifyLogits::TopK { k: effective_k, pairs }
            } else {
                VerifyLogits::Full(self.fetch(logits_dev.buffer(), batch * cfg.vocab_size)?)
            };
            self.pending_verify = Some(PendingVerify { pos, rope_pos, batch, qsa_norms });
            Ok(VerifyBatch { logits, streams: per_token_streams, tapped })
        })())
    }

    fn commit_verify(&mut self, cfg: &Qwen4Config, passes: &mut [CudaPass], keep: usize) -> Result<(), ModelError> {
        let Some(pending) = self.pending_verify.take() else {
            return Err(ModelError::Device("commit_verify called with no pending verify_batch".into()));
        };
        if keep == 0 || keep > pending.batch {
            return Err(ModelError::Device(format!("commit_verify keep {keep} outside 1..={}", pending.batch)));
        }
        let gdn_dims = Self::dims(cfg);
        for pass in passes.iter_mut() {
            if let Some((state_idx, _)) = pass.state {
                let live = &self.states[state_idx];
                let replay = &self.verify_gdn[&state_idx];
                self.gdn.recurrent_commit_replay(live, replay, gdn_dims, keep).map_err(failed)?;
                pass.positions = pending.pos + keep;
            }
            if keep < pending.batch {
                if let Some(ple) = pass.ple.as_ref() {
                    let live = self.ple_convs[ple.conv];
                    let ckpt = self.verify_ple[&ple.conv][keep - 1];
                    self.dev.copy_dto_d(&live, 0, &ckpt, 0, live.bytes).map_err(failed)?;
                }
            }
        }
        if keep < pending.batch {
            for (cache_idx, config, index_k_norm) in pending.qsa_norms {
                let staging_before = self.verify_qsa[&cache_idx];
                self.qsa
                    .rollback_after_step_shifted(
                        &mut self.caches[cache_idx],
                        config,
                        pending.pos,
                        pending.rope_pos,
                        keep,
                        &staging_before,
                        &index_k_norm,
                    )
                    .map_err(failed)?;
            }
        }
        Ok(())
    }

    fn embed(&mut self, table: &[u8], token: u32, cfg: &Qwen4Config) -> Result<DevVec<'m>, ModelError> {
        let h = cfg.hidden_size;
        let row_bytes =
            h.checked_mul(2).ok_or_else(|| ModelError::Capacity(format!("a row of {h} values is too wide")))?;
        let start = (token as usize)
            .checked_mul(row_bytes)
            .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
        let end = start
            .checked_add(row_bytes)
            .ok_or_else(|| ModelError::Capacity(format!("token {token} does not fit this machine")))?;
        let row = table.get(start..end).ok_or_else(|| {
            ModelError::Capacity(format!(
                "token {token} is outside the embedding table of {} rows",
                table.len() / row_bytes
            ))
        })?;
        let mut values = Vec::with_capacity(h);
        for c in row.as_chunks::<2>().0 {
            values.push(bf16_to_f32(u16::from_le_bytes(*c)));
        }
        let embedding = self.upload_floats(&values)?;
        let out = self.vec(cfg.hc_count * h)?;
        self.hyper.init_streams(Floats::first(embedding.buffer(), h), out.floats(), cfg.hc_count, 1).map_err(failed)?;
        Ok(out)
    }

    fn embed_vector(&mut self, embedding: &[f32], cfg: &Qwen4Config) -> Result<DevVec<'m>, ModelError> {
        let h = cfg.hidden_size;
        if embedding.len() != h {
            return Err(ModelError::Format(format!(
                "multimodal embedding vector has {} values, expected hidden_size {h}",
                embedding.len()
            )));
        }
        let dev_emb = self.upload_floats(embedding)?;
        let out = self.vec(cfg.hc_count * h)?;
        self.hyper.init_streams(Floats::first(dev_emb.buffer(), h), out.floats(), cfg.hc_count, 1).map_err(failed)?;
        Ok(out)
    }

    fn ple_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &PleWeights<'_>,
        pass: &mut CudaPass,
        window: &[u32],
        streams: &mut DevVec<'m>,
    ) -> Result<(), ModelError> {
        let Some(ple) = pass.ple.as_mut() else {
            return Err(ModelError::Device("a PLE layer has no convolution state".into()));
        };
        let heads = cfg.ngram_size.saturating_sub(1) * cfg.heads_per_ngram;
        if heads == 0 || !cfg.ple_embed_dim.is_multiple_of(heads) {
            return Err(ModelError::Device(format!("{} PLE columns for {heads} n-gram heads", cfg.ple_embed_dim)));
        }
        let width = cfg.ple_embed_dim / heads;
        let n = ple::Ngram {
            size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            eos: cfg.eos_token_id,
            vocab_sizes: &w.vocab_sizes,
            offsets: &w.offsets,
            multipliers: &w.multipliers,
        };
        if window.is_empty() {
            return Err(ModelError::Device("a PLE layer was stepped with no window".into()));
        }
        let mut ids = vec![0usize; window.len() * heads];
        ple::rows(window, &n, &mut ids);
        let last = &ids[(window.len() - 1) * heads..];
        let mut embedding = vec![0f32; cfg.ple_embed_dim];
        let Some(io) = self.ple_tables.get_mut(&ple.layer) else {
            return Err(ModelError::Device(format!("missing shared PLE table for layer {}", ple.layer)));
        };
        match io.mode() {
            crate::ple_io::PleMode::Mapped => match w.fp8_scale {
                None => ple::gather(&w.shards, w.rows_per_shard, width, last, &mut embedding),
                Some(scale) => ple::gather_fp8(&w.shards, w.rows_per_shard, width, scale, last, &mut embedding),
            },
            _ => io.gather(last, &mut embedding)?,
        }
        io.advise_if_due()?;
        let (conv_state, channels) = (self.ple_convs[ple.conv], ple.channels);
        let (hc, hidden, ple_dim) = (cfg.hc_count, cfg.hidden_size, cfg.ple_embed_dim);
        let (kernel, dilation) = (cfg.ple_conv_kernel_size, cfg.ngram_size);
        let hc_hidden = hc * hidden;
        let uploaded = self.upload_floats(&embedding)?;
        let result = (|| -> Result<(), ModelError> {
            let key_proj = self.matrix(&w.key_proj, hc_hidden, ple_dim)?;
            let value_proj = self.matrix(&w.value_proj, hidden, ple_dim)?;
            let key_norm_w = self.param(&w.norm_key)?;
            let query_norm_w = self.param(&w.norm_query)?;
            let conv_norm_w = self.param(&w.norm_conv)?;
            let conv_w = self.param(&w.conv)?;
            let key = self.vec(hc_hidden)?;
            let value = self.vec(hidden)?;
            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &key_proj, offset: 0, rows: hc_hidden, cols: ple_dim },
                    uploaded.buffer(),
                    1,
                    key.buffer(),
                    matmat_segs(ple_dim),
                )
                .map_err(failed)?;
            self.stats.borrow_mut().matmat += 1;
            self.matmat
                .bf16(
                    Bf16Matrix { buffer: &value_proj, offset: 0, rows: hidden, cols: ple_dim },
                    uploaded.buffer(),
                    1,
                    value.buffer(),
                    matmat_segs(ple_dim),
                )
                .map_err(failed)?;
            self.stats.borrow_mut().matmat += 1;
            // The key is normalized per stream and so is the stream itself, then the two are
            // gated into one value per stream and that is normalized once more.
            let key_normed = self.vec(hc_hidden)?;
            let query_normed = self.vec(hc_hidden)?;
            self.group_norm(
                key.floats(),
                Floats::first(&key_norm_w, hc_hidden),
                key_normed.floats(),
                hc,
                hidden,
                1,
                cfg.rms_norm_eps,
            )?;
            self.group_norm(
                streams.floats(),
                Floats::first(&query_norm_w, hc_hidden),
                query_normed.floats(),
                hc,
                hidden,
                1,
                cfg.rms_norm_eps,
            )?;
            let gated = self.vec(hc_hidden)?;
            self.gate(key_normed.floats(), query_normed.floats(), value.floats(), gated.floats(), hc, hidden)?;
            let gated_normed = self.vec(hc_hidden)?;
            self.group_norm(
                gated.floats(),
                Floats::first(&conv_norm_w, hc_hidden),
                gated_normed.floats(),
                hc,
                hidden,
                1,
                cfg.rms_norm_eps,
            )?;
            let convolved = self.vec(hc_hidden)?;
            self.conv_step(
                gated_normed.floats(),
                &conv_state,
                Floats::first(&conv_w, channels * kernel),
                convolved.floats(),
                channels,
                kernel,
                dilation,
            )?;
            let out = self.vec(channels)?;
            self.small.add(gated.floats(), convolved.floats(), out.floats()).map_err(failed)?;
            let sum = self.vec(channels)?;
            self.small.add(streams.floats(), out.floats(), sum.floats()).map_err(failed)?;
            *streams = sum;
            Ok(())
        })();
        result
    }

    fn hc_mix(&mut self, cfg: &Qwen4Config, mixer: &Mixer, streams: &DevVec<'m>) -> Result<DevVec<'m>, ModelError> {
        self.hc_mix_batch(cfg, mixer, streams, 1)
    }

    fn hc_inject(
        &mut self,
        cfg: &Qwen4Config,
        mixer: &Mixer,
        streams: &DevVec<'m>,
        y: &DevVec<'m>,
    ) -> Result<DevVec<'m>, ModelError> {
        self.hc_inject_batch(cfg, mixer, streams, y, 1)
    }

    fn linear_attention_step(
        &mut self,
        cfg: &Qwen4Config,
        w: &GdnWeights,
        pass: &mut CudaPass,
        x: &DevVec<'m>,
    ) -> Result<DevVec<'m>, ModelError> {
        let Some((state, _)) = pass.state else {
            return Err(ModelError::Device("a linear layer has no recurrent state".into()));
        };
        let out = self.gdn_step(cfg, w, state, pass.positions, x)?;
        pass.positions += 1;
        Ok(out)
    }

    fn full_attention_step(
        &mut self,
        _cfg: &Qwen4Config,
        w: &QsaWeights,
        pass: &mut CudaPass,
        x: &DevVec<'m>,
        pos: usize,
    ) -> Result<DevVec<'m>, ModelError> {
        self.full_attention_batch(w, pass, x, pos, 1)
    }

    fn full_attention_step_mrope(
        &mut self,
        cfg: &Qwen4Config,
        w: &QsaWeights,
        pass: &mut CudaPass,
        x: &DevVec<'m>,
        pos: usize,
        pos_thw: &[[u32; 3]],
    ) -> Result<DevVec<'m>, ModelError> {
        let pos_buf = self.upload_mrope_pos(pos_thw)?;
        let mrope = qsa::MropeArgs { pos_thw: &pos_buf, section: cfg.mrope_section_array() };
        self.full_attention_batch_mrope(w, pass, x, pos, 1, mrope)
    }

    fn moe_step(&mut self, cfg: &Qwen4Config, w: &MoeWeights, x: &DevVec<'m>) -> Result<DevVec<'m>, ModelError> {
        let dims = moe_ref::Dims {
            hidden: cfg.hidden_size,
            experts: cfg.num_experts,
            intermediate: cfg.moe_intermediate_size,
            shared_intermediate: cfg.shared_expert_intermediate_size,
        };
        let gate = self.on_device(w.gate)?;
        let shared_gate = self.on_device(w.shared_gate)?;
        let shared_up = self.on_device(w.shared_up)?;
        let shared_down = self.on_device(w.shared_down)?;
        let shared_expert_gate = self.on_device(w.shared_expert_gate)?;
        let logits = self.product(gate, cfg.num_experts, cfg.hidden_size, x)?;
        let top_k = cfg.num_experts_per_tok;
        let token_ids = self.vec(top_k)?;
        let expert_ids = self.vec(top_k)?;
        let expert_weights = self.vec(top_k)?;
        self.moe_nvfp4
            .route_topk(
                logits.floats(),
                token_ids.buffer(),
                expert_ids.buffer(),
                expert_weights.buffer(),
                cfg.num_experts,
                top_k,
            )
            .map_err(failed)?;
        let gated = self.vec(top_k * cfg.moe_intermediate_size)?;
        let sg = self.vec(cfg.shared_expert_intermediate_size)?;
        let su = self.vec(cfg.shared_expert_intermediate_size)?;
        let sd = self.vec(cfg.hidden_size)?;
        let ss = self.vec(1)?;
        let out = self.vec(cfg.hidden_size)?;
        let shared_gate_m = Bf16Matrix {
            buffer: &shared_gate,
            offset: 0,
            rows: cfg.shared_expert_intermediate_size,
            cols: cfg.hidden_size,
        };
        let shared_up_m = Bf16Matrix {
            buffer: &shared_up,
            offset: 0,
            rows: cfg.shared_expert_intermediate_size,
            cols: cfg.hidden_size,
        };
        let shared_down_m = Bf16Matrix {
            buffer: &shared_down,
            offset: 0,
            rows: cfg.hidden_size,
            cols: cfg.shared_expert_intermediate_size,
        };
        let shared_expert_gate_m =
            Bf16Matrix { buffer: &shared_expert_gate, offset: 0, rows: 1, cols: cfg.hidden_size };
        match &w.routed {
            RoutedExperts::Bf16 { gate_up, down } => {
                let gate_up = self.on_device(gate_up)?;
                let down = self.on_device(down)?;
                let weights = moe_bf16::Weights {
                    dims,
                    gate: Bf16Matrix { buffer: &gate, offset: 0, rows: cfg.num_experts, cols: cfg.hidden_size },
                    gate_up: moe_bf16::Stacked {
                        buffer: &gate_up,
                        at: 0,
                        experts: cfg.num_experts,
                        rows: 2 * cfg.moe_intermediate_size,
                        cols: cfg.hidden_size,
                    },
                    down: moe_bf16::Stacked {
                        buffer: &down,
                        at: 0,
                        experts: cfg.num_experts,
                        rows: cfg.hidden_size,
                        cols: cfg.moe_intermediate_size,
                    },
                    shared_gate: shared_gate_m,
                    shared_up: shared_up_m,
                    shared_down: shared_down_m,
                    shared_expert_gate: shared_expert_gate_m,
                };
                self.moe
                    .decode_routed(
                        &weights,
                        x.floats(),
                        token_ids.buffer(),
                        expert_ids.buffer(),
                        expert_weights.buffer(),
                        gated.buffer(),
                        sg.buffer(),
                        su.buffer(),
                        sd.buffer(),
                        ss.buffer(),
                        top_k,
                        out.floats(),
                    )
                    .map_err(failed)?;
            }
            RoutedExperts::Nvfp4(experts) => {
                let key = w.gate.as_ptr() as usize;
                if !self.nvfp4_layers.contains_key(&key) {
                    let packed = self.pack_nvfp4_experts(cfg, experts)?;
                    self.nvfp4_layers.insert(key, packed);
                    self.weights_gen += 1;
                }
                let packed = &self.nvfp4_layers[&key];
                self.moe_nvfp4
                    .decode_routed(
                        dims,
                        packed,
                        x.floats(),
                        expert_ids.buffer(),
                        expert_weights.buffer(),
                        gated.buffer(),
                        top_k,
                        out.floats(),
                    )
                    .map_err(failed)?;
                self.moe
                    .shared_one(
                        dims,
                        shared_gate_m,
                        shared_up_m,
                        shared_down_m,
                        shared_expert_gate_m,
                        x.floats(),
                        sg.buffer(),
                        su.buffer(),
                        sd.buffer(),
                        ss.buffer(),
                        out.floats(),
                    )
                    .map_err(failed)?;
            }
        }
        Ok(out)
    }

    fn final_mix(&mut self, cfg: &Qwen4Config, mixer: &Mixer, streams: &DevVec<'m>) -> Result<DevVec<'m>, ModelError> {
        self.hc_mix(cfg, mixer, streams)
    }

    fn lm_head(&mut self, cfg: &Qwen4Config, unembed: &[u8], x: &DevVec<'m>) -> Result<Vec<f32>, ModelError> {
        let unembed = self.on_device(unembed)?;
        let out = self.product(unembed, cfg.vocab_size, cfg.hidden_size, x)?;
        self.fetch(out.buffer(), cfg.vocab_size)
    }

    fn lm_head_argmax(&mut self, cfg: &Qwen4Config, unembed: &[u8], x: &DevVec<'m>) -> Result<u32, ModelError> {
        let unembed = self.on_device(unembed)?;
        let out = self.product(unembed, cfg.vocab_size, cfg.hidden_size, x)?;
        let scratch_vals = self.vec(256)?;
        let scratch_ids = self.vec(256)?;
        let out_idx = self.vec(1)?;
        self.small
            .argmax(out.floats(), scratch_vals.buffer(), scratch_ids.buffer(), out_idx.buffer())
            .map_err(failed)?;
        self.dev.synchronize().map_err(failed)?;
        self.stats.borrow_mut().waits += 1;
        let mut raw = [0u8; 4];
        self.dev.download(out_idx.buffer(), &mut raw).map_err(failed)?;
        self.stats.borrow_mut().copies_out += 1;
        Ok(u32::from_le_bytes(raw))
    }

    fn lm_head_topk(
        &mut self,
        cfg: &Qwen4Config,
        unembed: &[u8],
        x: &DevVec<'m>,
        k: usize,
        presence: Option<PresencePenalty<'_>>,
    ) -> Result<Option<Vec<(u32, f32)>>, ModelError> {
        if !(1..=VERIFY_TOPK_MAX).contains(&k) || k > cfg.vocab_size {
            return Ok(None);
        }
        self.upload_presence(cfg.vocab_size, &[0], presence)?;
        let unembed = self.on_device(unembed)?;
        let out = self.product(unembed, cfg.vocab_size, cfg.hidden_size, x)?;
        let ids = self.vec(k)?;
        let vals = self.vec(k)?;
        self.launch_topk_rows(out.buffer(), 1, cfg.vocab_size, k, ids.buffer(), vals.buffer())?;
        Ok(Some(self.fetch_topk(ids.buffer(), vals.buffer(), k)?))
    }

    fn lm_head_batch(
        &mut self,
        cfg: &Qwen4Config,
        unembed: &[u8],
        xs: &[&DevVec<'m>],
        requests: &[LmHeadReq<'_>],
    ) -> LmHeadBatchResult {
        let batch = xs.len();
        if batch < 2 || requests.len() != batch {
            return None;
        }
        Some((|| -> Result<Vec<LmHeadOut>, ModelError> {
            let hidden = cfg.hidden_size;
            let vocab = cfg.vocab_size;
            let unembed_buf = self.on_device(unembed)?;
            let stacked = self.vec(batch * hidden)?;
            for (b, x) in xs.iter().enumerate() {
                self.dev.copy_dto_d(stacked.buffer(), b * hidden * 4, x.buffer(), 0, hidden * 4).map_err(failed)?;
            }
            let logits = self.product_batch(unembed_buf, vocab, hidden, &stacked, batch)?;

            // Fast path 1: every row wants Full vocabulary scores (1 sync, 1 download).
            if requests.iter().all(|r| matches!(r, LmHeadReq::Full)) {
                let all = self.fetch(logits.buffer(), batch * vocab)?;
                return Ok(all.chunks_exact(vocab).map(|c| LmHeadOut::Full(c.to_vec())).collect());
            }

            // Fast path 2: every row wants the same TopK with no presence penalty (1 sync, 1 top-k).
            let uniform_topk = requests
                .first()
                .and_then(|r| match r {
                    LmHeadReq::TopK { k, presence }
                        if (1..=VERIFY_TOPK_MAX).contains(k)
                            && *k <= vocab
                            && presence.is_none_or(|p| p.penalty == 0.0) =>
                    {
                        Some(*k)
                    }
                    _ => None,
                })
                .filter(|&k0| {
                    requests.iter().all(|r| {
                        matches!(
                            r,
                            LmHeadReq::TopK { k, presence }
                                if *k == k0 && presence.is_none_or(|p| p.penalty == 0.0)
                        )
                    })
                });
            if let Some(k) = uniform_topk {
                self.upload_presence(vocab, &[0], None)?;
                let ids = self.vec(batch * k)?;
                let vals = self.vec(batch * k)?;
                self.launch_topk_rows(logits.buffer(), batch, vocab, k, ids.buffer(), vals.buffer())?;
                let pairs = self.fetch_topk(ids.buffer(), vals.buffer(), batch * k)?;
                return Ok(pairs.chunks_exact(k).map(|c| LmHeadOut::TopK(c.to_vec())).collect());
            }

            // General heterogeneous path: batch all Argmax rows into one sync + download,
            // then extract each TopK / Full row from the shared `[batch, vocab]` logits buffer.
            let argmax_rows: Vec<usize> =
                requests.iter().enumerate().filter_map(|(b, r)| matches!(r, LmHeadReq::Argmax).then_some(b)).collect();
            let argmax_results: Vec<u32> = if !argmax_rows.is_empty() {
                let scratch_vals = self.vec(256)?;
                let scratch_ids = self.vec(256)?;
                let out_ids = self.vec(argmax_rows.len())?;
                for (slot_idx, &b) in argmax_rows.iter().enumerate() {
                    let row = Floats { buffer: logits.buffer(), at: b * vocab, len: vocab };
                    self.small
                        .argmax_at(row, scratch_vals.buffer(), scratch_ids.buffer(), out_ids.buffer(), slot_idx)
                        .map_err(failed)?;
                }
                self.dev.synchronize().map_err(failed)?;
                self.stats.borrow_mut().waits += 1;
                let mut raw = vec![0u8; argmax_rows.len() * 4];
                self.dev.download(out_ids.buffer(), &mut raw).map_err(failed)?;
                self.stats.borrow_mut().copies_out += 1;
                raw.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
            } else {
                Vec::new()
            };

            let mut out = Vec::with_capacity(batch);
            let mut argmax_cursor = 0usize;
            for (b, req) in requests.iter().enumerate() {
                match *req {
                    LmHeadReq::Argmax => {
                        out.push(LmHeadOut::Argmax(argmax_results[argmax_cursor]));
                        argmax_cursor += 1;
                    }
                    LmHeadReq::TopK { k, presence } if (1..=VERIFY_TOPK_MAX).contains(&k) && k <= vocab => {
                        self.upload_presence(vocab, &[0], presence)?;
                        let ids = self.vec(k)?;
                        let vals = self.vec(k)?;
                        let row_addr = logits.buffer().handle + (b * vocab * 4) as u64;
                        self.launch_topk_addr(row_addr, 1, vocab, k, ids.buffer(), vals.buffer())?;
                        let pairs = self.fetch_topk(ids.buffer(), vals.buffer(), k)?;
                        out.push(LmHeadOut::TopK(pairs));
                    }
                    LmHeadReq::TopK { .. } | LmHeadReq::Full => {
                        let row_buf = self.vec(vocab)?;
                        self.dev
                            .copy_dto_d(row_buf.buffer(), 0, logits.buffer(), b * vocab * 4, vocab * 4)
                            .map_err(failed)?;
                        let scores = self.fetch(row_buf.buffer(), vocab)?;
                        out.push(LmHeadOut::Full(scores));
                    }
                }
            }
            Ok(out)
        })())
    }
}

impl Drop for CudaQwen4Ops<'_> {
    fn drop(&mut self) {
        // Nothing is freed that a queued kernel may still read, whether or not the driver
        // synchronizes a free.
        let _ = self.dev.synchronize();
        self.clear_graphs();
        let caches = std::mem::take(&mut self.caches);
        for cache in caches {
            let _ = self.qsa.free(cache);
        }
        let states = std::mem::take(&mut self.states);
        for state in states {
            let _ = self.gdn.free(state);
        }
        // The pool frees what is idle in it when the last value that borrowed a buffer is
        // gone, so its buffers are not listed here.
        let buffers: Vec<Buffer> = self
            .weights
            .values()
            .copied()
            .chain(self.nvfp4_layers.values().flat_map(moe_nvfp4::PackedLayer::buffers))
            .chain(self.params.values().copied())
            .chain(self.converted.values().copied())
            .chain(self.fused_matrices.values().copied())
            .chain(std::mem::take(&mut self.ple_convs))
            .chain(std::mem::take(&mut self.verify_gdn).into_values().map(|r| r.buffer))
            .chain(std::mem::take(&mut self.verify_ple).into_values().flatten())
            .chain(std::mem::take(&mut self.verify_qsa).into_values())
            .chain(self.mrope_pos.take())
            .chain([self.seen_words, self.penalty_meta])
            .collect();
        for buffer in buffers {
            let _ = self.dev.free(buffer);
        }
    }
}

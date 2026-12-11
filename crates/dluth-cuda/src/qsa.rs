//! Qwen sparse attention on the device: partial interleaved mRoPE, the sigmoid output gate, a
//! growable paged BF16 key and value store, and the block indexer that keeps a token budget of
//! complete blocks plus the trailing incomplete one. The reference is `dluth_kernels::qsa`,
//! which these entry points mirror operation for operation.
//!
//! The cache is the part that grows. Keys and values live in pages of `PAGE_TOKENS` tokens
//! reached through a device page table, and each page is allocated the first time a position
//! lands in it, so a cache sized for a million tokens costs what the tokens actually written
//! cost. Compressed indexer keys grow the same way in slabs of `SLAB_BLOCKS` blocks.

use crate::attention::Attention;
use crate::bf16_tiles::Bf16Tiles;
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::matmat::{Bf16Matrix, Matmat, MAX_BATCH as MATMAT_MAX_BATCH};
use crate::module::{Kernel, Module};
use dluth_core::{Backend, Buffer};
use std::ffi::c_void;

pub use dluth_kernels::qsa::Config;

/// Fixed FlashDecoding split-K count used by CUDA-graph-captured decode/verify steps so the
/// captured graph topology stays invariant across all sequence positions.
pub const GRAPH_SPLITS: usize = 32;

/// Tokens in one key and value page. A multiple of every compress ratio the kernels take, so
/// a page boundary never falls inside an indexer block.
pub const PAGE_TOKENS: usize = 256;

/// Blocks of compressed indexer keys in one slab.
pub const SLAB_BLOCKS: usize = 1024;

/// Most positions one call takes. The scratch for a call holds two BF16 copies of its rows
/// and a token list per position, so a longer run is the caller's to split.
pub const MAX_BATCH: usize = 4096;

/// The widest head these kernels take: one warp of 32 lanes holds eight values each.
pub const MAX_DIM: usize = 256;

fn refuse<T>(what: &str, why: String) -> Result<T, CudaError> {
    Err(CudaError::Refused(format!("{what}: {why}")))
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

/// The tokens one query may attend to: its budget of complete blocks plus the one it is in.
pub fn tokens_per_query(c: Config) -> usize {
    (c.budget / c.compress_ratio) * c.compress_ratio + c.compress_ratio
}

/// Whether two configs describe the same layer. A cache sized for one shape must not be fed
/// another: its pages would be written past their end.
fn same(a: Config, b: Config) -> bool {
    let Config {
        hidden,
        heads,
        kv_heads,
        head_dim,
        rotary_dim,
        theta,
        indexer_heads,
        indexer_head_dim,
        budget,
        compress_ratio,
        eps,
    } = a;
    hidden == b.hidden
        && heads == b.heads
        && kv_heads == b.kv_heads
        && head_dim == b.head_dim
        && rotary_dim == b.rotary_dim
        && theta.to_bits() == b.theta.to_bits()
        && indexer_heads == b.indexer_heads
        && indexer_head_dim == b.indexer_head_dim
        && budget == b.budget
        && compress_ratio == b.compress_ratio
        && eps.to_bits() == b.eps.to_bits()
}

/// Refuses a cache made for another shape.
fn cache_for(what: &str, cache: &Cache, c: Config) -> Result<(), CudaError> {
    if same(cache.config, c) {
        Ok(())
    } else {
        refuse(what, "a config other than the one the cache was made for".into())
    }
}

/// Whether an output shares any byte with a BF16 matrix.
fn overlaps_matrix(out: Floats, m: Bf16Matrix) -> bool {
    out.buffer.handle == m.buffer.handle
        && out.at * 4 < m.offset + m.rows * m.cols * 2
        && m.offset < out.at * 4 + out.len * 4
}

/// Refuses a shape the kernels cannot take.
fn checked(what: &str, c: Config) -> Result<(), CudaError> {
    if c.hidden == 0
        || c.heads == 0
        || c.kv_heads == 0
        || c.indexer_heads == 0
        || c.compress_ratio == 0
        || c.head_dim == 0
        || c.head_dim > MAX_DIM
        || c.indexer_head_dim == 0
        || c.indexer_head_dim > MAX_DIM
    {
        return refuse(
            what,
            format!(
                "hidden {}, {} query and {} key heads, {} indexer heads, heads of {} and {}, ratio {}",
                c.hidden, c.heads, c.kv_heads, c.indexer_heads, c.head_dim, c.indexer_head_dim, c.compress_ratio
            ),
        );
    }
    if !c.heads.is_multiple_of(c.kv_heads) {
        return refuse(what, format!("{} query heads over {} key heads", c.heads, c.kv_heads));
    }
    if c.rotary_dim > c.head_dim || c.rotary_dim > c.indexer_head_dim || !c.rotary_dim.is_multiple_of(2) {
        return refuse(
            what,
            format!("a rotary width of {} for heads of {} and {}", c.rotary_dim, c.head_dim, c.indexer_head_dim),
        );
    }
    if c.budget == 0 || !c.budget.is_multiple_of(c.compress_ratio) {
        return refuse(what, format!("a budget of {} over a ratio of {}", c.budget, c.compress_ratio));
    }
    if !c.eps.is_finite() || c.eps < 0.0 || !c.theta.is_finite() || c.theta <= 0.0 {
        return refuse(what, format!("eps {} and theta {}", c.eps, c.theta));
    }
    if !Bf16Tiles::takes(c.hidden) || !Bf16Tiles::takes(c.heads * c.head_dim) {
        return refuse(
            what,
            format!("hidden {} and a query width of {}, which need whole tiles of 16", c.hidden, c.heads * c.head_dim),
        );
    }
    if c.compress_ratio > PAGE_TOKENS || !PAGE_TOKENS.is_multiple_of(c.compress_ratio) {
        return refuse(what, format!("a page of {PAGE_TOKENS} tokens over a ratio of {}", c.compress_ratio));
    }
    if [c.hidden, c.heads, c.kv_heads, c.indexer_heads, c.budget, c.compress_ratio]
        .iter()
        .any(|v| *v > u32::MAX as usize)
    {
        return refuse(what, "a count the kernels' 32-bit arguments cannot hold".into());
    }
    Ok(())
}

/// The layer weights. Projections are the checkpoint's stored BF16; the four normalization
/// weights are `f32`, scaled by `1 + w` as the reference scales them.
pub struct Weights<'b> {
    /// `[2 * heads * head_dim, hidden]`.
    pub q_proj: Bf16Matrix<'b>,
    /// `[kv_heads * head_dim, hidden]`.
    pub k_proj: Bf16Matrix<'b>,
    pub v_proj: Bf16Matrix<'b>,
    /// `[hidden, heads * head_dim]`.
    pub o_proj: Bf16Matrix<'b>,
    /// `[(indexer_heads + 1) * indexer_head_dim, hidden]`.
    pub index_qk_proj: Bf16Matrix<'b>,
    /// `[head_dim]`.
    pub q_norm: &'b Buffer,
    pub k_norm: &'b Buffer,
    /// `[indexer_head_dim]`.
    pub index_q_norm: &'b Buffer,
    pub index_k_norm: &'b Buffer,
}

impl Weights<'_> {
    fn checked(&self, what: &str, c: Config) -> Result<(), CudaError> {
        let q_width = c.heads * c.head_dim;
        let kv_width = c.kv_heads * c.head_dim;
        let qk_width = (c.indexer_heads + 1) * c.indexer_head_dim;
        let shapes = [
            (self.q_proj, 2 * q_width, c.hidden, "q_proj"),
            (self.k_proj, kv_width, c.hidden, "k_proj"),
            (self.v_proj, kv_width, c.hidden, "v_proj"),
            (self.o_proj, c.hidden, q_width, "o_proj"),
            (self.index_qk_proj, qk_width, c.hidden, "index_qk_proj"),
        ];
        for (m, rows, cols, name) in shapes {
            if m.rows != rows || m.cols != cols {
                return refuse(what, format!("{name} is {} by {}, expected {rows} by {cols}", m.rows, m.cols));
            }
        }
        Ok(())
    }

    /// Whether every matrix lies inside a live buffer of this device, on a 32-byte boundary.
    /// `Bf16Tiles::product` checks the one it is about to use; this refuses them all before a
    /// call allocates or launches anything.
    fn check_buffers(&self, dev: &CudaDevice, what: &str) -> Result<(), CudaError> {
        let names = ["q_proj", "k_proj", "v_proj", "o_proj", "index_qk_proj"];
        for (m, name) in [self.q_proj, self.k_proj, self.v_proj, self.o_proj, self.index_qk_proj].into_iter().zip(names)
        {
            let have = dev.size_of(m.buffer).map_err(|e| CudaError::Refused(e.to_string()))?;
            let bytes = m.rows * m.cols * 2;
            if m.offset > have || bytes > have - m.offset || !(m.buffer.handle + m.offset as u64).is_multiple_of(32) {
                return refuse(
                    what,
                    format!("{name} of {bytes} bytes at byte {} of a buffer of {have} bytes", m.offset),
                );
            }
        }
        Ok(())
    }
}

/// Reusable per-step scratch buffers owned by a `Cache` and freed by `Qsa::free`.
#[derive(Default)]
struct CacheScratch {
    slots: [Option<Buffer>; 18],
    /// Monotonically incremented whenever any slot is allocated or resized so captured CUDA
    /// graphs invalidate automatically if a wider batch (e.g. a longer prompt prefill) frees
    /// and replaces a scratch buffer they hold a device pointer to.
    generation: u64,
}

impl CacheScratch {
    fn ensure_checked(&mut self, dev: &CudaDevice, idx: usize, bytes: usize) -> Result<(Buffer, bool), CudaError> {
        let bytes = bytes.max(4);
        if let Some(buf) = self.slots[idx] {
            if buf.bytes >= bytes {
                return Ok((buf, false));
            }
            // Wait for any in-flight stream work referencing `buf` before releasing it.
            let _ = dev.synchronize();
            let _ = dev.free(buf);
            self.slots[idx] = None;
            self.generation = self.generation.wrapping_add(1);
        }
        let buf = dev.alloc(bytes).map_err(|e| CudaError::Refused(e.to_string()))?;
        self.slots[idx] = Some(buf);
        self.generation = self.generation.wrapping_add(1);
        Ok((buf, true))
    }

    fn ensure(&mut self, dev: &CudaDevice, idx: usize, bytes: usize) -> Result<Buffer, CudaError> {
        Ok(self.ensure_checked(dev, idx, bytes)?.0)
    }

    fn free_all(&mut self, dev: &CudaDevice) {
        let _ = dev.synchronize();
        for slot in &mut self.slots {
            if let Some(buf) = slot.take() {
                let _ = dev.free(buf);
                self.generation = self.generation.wrapping_add(1);
            }
        }
    }
}

/// What one full-attention layer remembers between calls.
pub struct Cache {
    /// One buffer per page, `[2, kv_heads, PAGE_TOKENS, head_dim]` BF16, K before V.
    pages: Vec<Buffer>,
    /// Device page table: the base address of each page, by page index.
    table: Buffer,
    pointers: Vec<u64>,
    /// One buffer per slab of `SLAB_BLOCKS` compressed keys, `[SLAB_BLOCKS, indexer_head_dim]`.
    slabs: Vec<Buffer>,
    slab_table: Buffer,
    slab_pointers: Vec<u64>,
    /// The raw index keys of the block being filled, `[compress_ratio, indexer_head_dim]`.
    staging: Buffer,
    scratch: CacheScratch,
    config: Config,
    max_seq: usize,
    max_pages: usize,
    max_slabs: usize,
    written: usize,
    bytes: usize,
}

impl Cache {
    /// How many positions have been written since the last reset.
    pub fn written(&self) -> usize {
        self.written
    }

    /// The device bytes this cache holds now. Pages and slabs are counted once they exist,
    /// so a cache for a huge sequence that has seen few tokens stays small.
    pub fn allocated_bytes(&self) -> usize {
        self.bytes
    }

    /// How many key and value pages are allocated.
    pub fn pages(&self) -> usize {
        self.pages.len()
    }

    /// Generation counter bumped whenever any reusable scratch slot is allocated or resized.
    pub fn scratch_generation(&self) -> u64 {
        self.scratch.generation
    }

    /// How many compressed-key slabs are allocated.
    pub fn slabs(&self) -> usize {
        self.slabs.len()
    }
}

/// Frees what a step allocated, however the step ends.
struct Scratch<'m> {
    dev: &'m CudaDevice,
    buffers: Vec<Buffer>,
}

impl<'m> Scratch<'m> {
    fn new(dev: &'m CudaDevice) -> Self {
        Scratch { dev, buffers: Vec::new() }
    }

    fn alloc(&mut self, bytes: usize) -> Result<&Buffer, CudaError> {
        let buffer = self.dev.alloc(bytes).map_err(|e| CudaError::Refused(e.to_string()))?;
        self.buffers.push(buffer);
        Ok(self.buffers.last().expect("just pushed"))
    }
}

impl Drop for Scratch<'_> {
    fn drop(&mut self) {
        for buffer in self.buffers.drain(..) {
            let _ = self.dev.free(buffer);
        }
    }
}

/// 3D interleaved mRoPE parameters for `Qsa::step_mrope`.
#[derive(Clone, Copy)]
pub struct MropeArgs<'b> {
    /// Device buffer holding at least `(pos + batch) * 3` `u32` `[t, h, w]` coordinates.
    pub pos_thw: &'b Buffer,
    /// Interleaved `[sec_t, sec_h, sec_w]` section widths summing to `rotary_dim / 2`.
    pub section: [usize; 3],
}

/// The sparse-attention kernels of a loaded module.
pub struct Qsa<'m> {
    dev: &'m CudaDevice,
    split_qkv_idx: Kernel<'m>,
    prep_q: Kernel<'m>,
    prep_kv: Kernel<'m>,
    prep_q_mrope: Kernel<'m>,
    prep_kv_mrope: Kernel<'m>,
    append: Kernel<'m>,
    attend: Kernel<'m>,
    attend_gqa8: Kernel<'m>,
    attend_gqa8_tc: Kernel<'m>,
    attend_split: Kernel<'m>,
    attend_reduce: Kernel<'m>,
    index_q: Kernel<'m>,
    index_q_mrope: Kernel<'m>,
    index_compress: Kernel<'m>,
    index_compress_shifted: Kernel<'m>,
    index_compress_mrope: Kernel<'m>,
    index_compress_blocks: Kernel<'m>,
    index_compress_blocks_mrope: Kernel<'m>,
    index_compress_tail: Kernel<'m>,
    index_scores: Kernel<'m>,
    index_scores_wide: Kernel<'m>,
    select: Kernel<'m>,
    /// Its `sigmoid_mul` applies the output gate.
    attention: Attention<'m>,
    matmat: Matmat<'m>,
    tiles: Bf16Tiles<'m>,
    /// Lookup table of the 256 FP8 E4M3FN byte values as `f32`, read by `qsa_index_scores`.
    e4m3: Buffer,
}

impl<'m> Qsa<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        let split_qkv_idx = module.kernel("qsa_split_qkv_idx")?;
        let prep_q = module.kernel("qsa_prep_q")?;
        let prep_kv = module.kernel("qsa_prep_kv")?;
        let prep_q_mrope = module.kernel("qsa_prep_q_mrope")?;
        let prep_kv_mrope = module.kernel("qsa_prep_kv_mrope")?;
        let append = module.kernel("qsa_append")?;
        let attend = module.kernel("qsa_attend")?;
        let attend_gqa8 = module.kernel("qsa_attend_gqa8")?;
        let attend_gqa8_tc = module.kernel("qsa_attend_gqa8_tc")?;
        let attend_split = module.kernel("qsa_attend_split")?;
        let attend_reduce = module.kernel("qsa_attend_reduce")?;
        let index_q = module.kernel("qsa_index_q")?;
        let index_q_mrope = module.kernel("qsa_index_q_mrope")?;
        let index_compress = module.kernel("qsa_index_compress")?;
        let index_compress_shifted = module.kernel("qsa_index_compress_shifted")?;
        let index_compress_mrope = module.kernel("qsa_index_compress_mrope")?;
        let index_compress_blocks = module.kernel("qsa_index_compress_blocks")?;
        let index_compress_blocks_mrope = module.kernel("qsa_index_compress_blocks_mrope")?;
        let index_compress_tail = module.kernel("qsa_index_compress_tail")?;
        let index_scores = module.kernel("qsa_index_scores")?;
        let index_scores_wide = module.kernel("qsa_index_scores_wide")?;
        let select = module.kernel("qsa_select")?;
        let attention = Attention::new(dev, module)?;
        let matmat = Matmat::new(dev, module)?;
        let tiles = Bf16Tiles::new(dev, module)?;
        let lut: Vec<u8> = (0..=255u8).flat_map(|b| dluth_core::e4m3_to_f32(b).to_le_bytes()).collect();
        let e4m3 = dev.alloc(lut.len()).map_err(|e| CudaError::Device(e.to_string()))?;
        if let Err(e) = dev.upload(&e4m3, &lut) {
            let _ = dev.free(e4m3);
            return Err(CudaError::Device(e.to_string()));
        }
        Ok(Qsa {
            split_qkv_idx,
            prep_q,
            prep_kv,
            prep_q_mrope,
            prep_kv_mrope,
            append,
            attend,
            attend_gqa8,
            attend_gqa8_tc,
            attend_split,
            attend_reduce,
            index_q,
            index_q_mrope,
            index_compress,
            index_compress_shifted,
            index_compress_mrope,
            index_compress_blocks,
            index_compress_blocks_mrope,
            index_compress_tail,
            index_scores,
            index_scores_wide,
            select,
            attention,
            matmat,
            tiles,
            dev,
            e4m3,
        })
    }

    fn alloc(&self, bytes: usize) -> Result<Buffer, CudaError> {
        self.dev.alloc(bytes).map_err(|e| CudaError::Refused(e.to_string()))
    }

    /// A cache for `max_seq` positions with every page and slab still to be allocated.
    pub fn cache(&self, c: Config, max_seq: usize) -> Result<Cache, CudaError> {
        let what = "qsa::cache";
        checked(what, c)?;
        if max_seq == 0 || max_seq > 1 << 22 {
            return refuse(what, format!("{max_seq} positions"));
        }
        let max_pages = max_seq.div_ceil(PAGE_TOKENS);
        let max_slabs = max_seq.div_ceil(c.compress_ratio).div_ceil(SLAB_BLOCKS).max(1);
        let sizes = [max_pages * 8, c.compress_ratio * c.indexer_head_dim * 4, max_slabs * 8];
        let allocated: Vec<Result<Buffer, CudaError>> = sizes.iter().map(|&b| self.alloc(b)).collect();
        if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
            let why = e.to_string();
            for buffer in allocated.into_iter().flatten() {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(why));
        }
        let mut it = allocated.into_iter().map(|r| r.expect("checked above"));
        let table = it.next().expect("three buffers");
        let staging = it.next().expect("three buffers");
        let slab_table = it.next().expect("three buffers");
        let zeros = |bytes: usize| vec![0u8; bytes];
        for (buffer, bytes) in [(&table, sizes[0]), (&staging, sizes[1]), (&slab_table, sizes[2])] {
            if let Err(e) = self.dev.upload(buffer, &zeros(bytes)) {
                let _ = self.dev.free(table);
                let _ = self.dev.free(staging);
                let _ = self.dev.free(slab_table);
                return Err(CudaError::Refused(e.to_string()));
            }
        }
        Ok(Cache {
            pages: Vec::new(),
            table,
            pointers: Vec::new(),
            slabs: Vec::new(),
            slab_table,
            slab_pointers: Vec::new(),
            staging,
            scratch: CacheScratch::default(),
            config: c,
            max_seq,
            max_pages,
            max_slabs,
            written: 0,
            bytes: sizes.iter().sum(),
        })
    }

    /// Byte size of the partial-block indexer staging buffer for `c`.
    pub fn staging_bytes(c: Config) -> usize {
        c.compress_ratio * c.indexer_head_dim * 4
    }

    /// Asynchronously copies the indexer's partial-block staging buffer into `dst` on the device.
    pub fn save_staging(&self, cache: &Cache, dst: &Buffer, c: Config) -> Result<(), CudaError> {
        let what = "qsa::save_staging";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        self.dev
            .copy_dto_d(dst, 0, &cache.staging, 0, Self::staging_bytes(c))
            .map_err(|e| CudaError::Device(e.to_string()))
    }

    /// Rolls back a `Cache` after a speculative `step` at `pos` so only the first `keep`
    /// tokens remain committed: restores `staging_before`, replays `index_compress` over the
    /// first `keep` rows of the step's cached `qk_buf`, and sets `cache.written = pos + keep`.
    pub fn rollback_after_step(
        &self,
        cache: &mut Cache,
        c: Config,
        pos: usize,
        keep: usize,
        staging_before: &Buffer,
        index_k_norm: &Buffer,
    ) -> Result<(), CudaError> {
        self.rollback_after_step_shifted(cache, c, pos, pos, keep, staging_before, index_k_norm)
    }

    /// Like `rollback_after_step`, rotating any completed compressed block key at scalar
    /// RoPE coordinate `rope_pos + b - (ratio - 1)` when `rope_pos != pos`.
    #[allow(clippy::too_many_arguments)]
    pub fn rollback_after_step_shifted(
        &self,
        cache: &mut Cache,
        c: Config,
        pos: usize,
        rope_pos: usize,
        keep: usize,
        staging_before: &Buffer,
        index_k_norm: &Buffer,
    ) -> Result<(), CudaError> {
        let what = "qsa::rollback_after_step";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        if keep == 0 || pos + keep > cache.written {
            return refuse(what, format!("keep {keep} at pos {pos} exceeds written {}", cache.written));
        }
        let Some(qk_buf) = cache.scratch.slots[4] else {
            return refuse(what, "no cached qk_buf from a preceding step".into());
        };
        let qk_width = (c.indexer_heads + 1) * c.indexer_head_dim;
        self.dev
            .copy_dto_d(&cache.staging, 0, staging_before, 0, Self::staging_bytes(c))
            .map_err(|e| CudaError::Device(e.to_string()))?;
        let index_k_norm = Floats::first(index_k_norm, c.indexer_head_dim);
        if rope_pos != pos {
            self.index_compress_shifted(
                Floats::first(&qk_buf, keep * qk_width),
                index_k_norm,
                cache,
                c,
                pos,
                rope_pos,
                keep,
                0,
                0,
            )?;
        } else {
            self.index_compress(Floats::first(&qk_buf, keep * qk_width), index_k_norm, cache, c, pos, keep, 0)?;
        }
        cache.written = pos + keep;
        Ok(())
    }

    /// Ensures KV pages, compressed-key slabs, and every reusable scratch slot needed by
    /// `step_with_dpos` are allocated before CUDA graph capture or replay. Returns `true` if
    /// any scratch buffer pointer changed (requiring graph recapture).
    pub fn prepare_step(
        &self,
        cache: &mut Cache,
        c: Config,
        pos: usize,
        batch: usize,
        score_blocks_cap: usize,
        splits: usize,
    ) -> Result<bool, CudaError> {
        let what = "qsa::prepare_step";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        let Some(end) = pos.checked_add(batch) else {
            return refuse(what, format!("{batch} positions at {pos}"));
        };
        if end > cache.max_seq {
            return refuse(what, format!("positions {pos}..{end} over a cache for {}", cache.max_seq));
        }
        self.grow(cache, c, end)?;
        let heads = c.heads;
        let hd = c.head_dim;
        let kv = c.kv_heads;
        let idx_heads = c.indexer_heads;
        let idx_dim = c.indexer_head_dim;
        let q_width = heads * hd;
        let kv_width = kv * hd;
        let idx_width = idx_heads * idx_dim;
        let qk_width = (idx_heads + 1) * idx_dim;
        let list_len = tokens_per_query(c);
        let total_qkv_idx_rows = 2 * q_width + 2 * kv_width + qk_width;
        let qg_bytes = if batch == 1 { total_qkv_idx_rows * 4 } else { batch * 2 * q_width * 4 };
        let mut changed = false;
        let mut touch = |idx: usize, bytes: usize| -> Result<(), CudaError> {
            let (_, grew) = cache.scratch.ensure_checked(self.dev, idx, bytes)?;
            changed |= grew;
            Ok(())
        };
        touch(1, qg_bytes)?;
        touch(2, batch * kv_width * 4)?;
        touch(3, batch * kv_width * 4)?;
        touch(4, batch * qk_width * 4)?;
        touch(5, batch * q_width * 4)?;
        touch(6, batch * q_width * 4)?;
        touch(7, batch * kv_width * 4)?;
        touch(8, batch * kv_width * 4)?;
        touch(9, batch * idx_width * 4)?;
        let score_blocks = if end > c.budget { score_blocks_cap.max(end / c.compress_ratio) } else { 0 };
        touch(10, batch * score_blocks.max(1) * 4)?;
        touch(11, batch * list_len * 4)?;
        touch(12, batch * q_width * 4)?;
        if batch > 1 {
            touch(17, batch * total_qkv_idx_rows * 4)?;
        }
        if splits > 0 {
            touch(14, batch * heads * splits * 4)?;
            touch(15, batch * heads * splits * 4)?;
            touch(16, batch * heads * splits * hd * 4)?;
        }
        Ok(changed)
    }

    /// Updates `cache.written` after a captured CUDA graph replayed `step_with_dpos`.
    pub fn advance_written(&self, cache: &mut Cache, written: usize) {
        cache.written = written;
    }
}

/// Host-side snapshot of one QSA cache.
///
/// Lightweight rollback snapshots store only `written` and `staging` (`pages` and `slabs` are
/// empty). Full conversation snapshots also store every active KV page and compressed-key slab
/// so restoring after another sequence overwrote the device cache reproduces the prefix exactly.
pub struct Snapshot {
    pub written: usize,
    pub staging: Vec<u8>,
    pub pages: Vec<Vec<u8>>,
    pub slabs: Vec<Vec<u8>>,
}

impl Snapshot {
    /// Host memory, in bytes, held by this snapshot's buffers.
    pub fn byte_size(&self) -> usize {
        self.staging.len()
            + self.pages.iter().map(Vec::len).sum::<usize>()
            + self.slabs.iter().map(Vec::len).sum::<usize>()
    }
}

fn try_zeroed_bytes(len: usize, what: &str) -> Result<Vec<u8>, CudaError> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len)
        .map_err(|_| CudaError::Refused(format!("{what}: not enough host memory for {len} bytes")))?;
    buf.resize(len, 0);
    Ok(buf)
}

impl<'m> Qsa<'m> {
    /// Saves the indexer's partial-block staging buffer and written watermark for a turn snapshot.
    pub fn snapshot(&self, cache: &Cache, c: Config) -> Result<(usize, Vec<u8>), CudaError> {
        let what = "qsa::snapshot";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        self.dev.synchronize().map_err(|e| CudaError::Device(e.to_string()))?;
        let mut staging = try_zeroed_bytes(c.compress_ratio * c.indexer_head_dim * 4, what)?;
        self.dev.download(&cache.staging, &mut staging).map_err(|e| CudaError::Device(e.to_string()))?;
        Ok((cache.written, staging))
    }

    /// Saves the full self-contained QSA cache state (watermark, indexer staging, active KV
    /// pages, and active compressed-key slabs) into host memory.
    pub fn snapshot_full(&self, cache: &Cache, c: Config) -> Result<Snapshot, CudaError> {
        let what = "qsa::snapshot_full";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        self.dev.synchronize().map_err(|e| CudaError::Device(e.to_string()))?;
        let mut staging = try_zeroed_bytes(c.compress_ratio * c.indexer_head_dim * 4, what)?;
        self.dev.download(&cache.staging, &mut staging).map_err(|e| CudaError::Device(e.to_string()))?;
        let num_pages = cache.written.div_ceil(PAGE_TOKENS);
        if num_pages > cache.pages.len() {
            return refuse(
                what,
                format!(
                    "cache written {} needs {num_pages} pages, only {} allocated",
                    cache.written,
                    cache.pages.len()
                ),
            );
        }
        let page_bytes = 2 * c.kv_heads * PAGE_TOKENS * c.head_dim * 2;
        let mut pages = Vec::with_capacity(num_pages);
        for page in &cache.pages[..num_pages] {
            let mut host = try_zeroed_bytes(page_bytes, what)?;
            self.dev.download(page, &mut host).map_err(|e| CudaError::Device(e.to_string()))?;
            pages.push(host);
        }
        let blocks = cache.written / c.compress_ratio;
        let num_slabs = blocks.div_ceil(SLAB_BLOCKS);
        if num_slabs > cache.slabs.len() {
            return refuse(
                what,
                format!("cache blocks {blocks} need {num_slabs} slabs, only {} allocated", cache.slabs.len()),
            );
        }
        let slab_bytes = SLAB_BLOCKS * (c.indexer_head_dim + 4);
        let mut slabs = Vec::with_capacity(num_slabs);
        for slab in &cache.slabs[..num_slabs] {
            let mut host = try_zeroed_bytes(slab_bytes, what)?;
            self.dev.download(slab, &mut host).map_err(|e| CudaError::Device(e.to_string()))?;
            slabs.push(host);
        }
        Ok(Snapshot { written: cache.written, staging, pages, slabs })
    }

    /// Restores the indexer's partial-block staging buffer and truncates `written` to a saved watermark.
    pub fn restore(&self, cache: &mut Cache, c: Config, written: usize, staging: &[u8]) -> Result<(), CudaError> {
        let what = "qsa::restore";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        let expected = c.compress_ratio * c.indexer_head_dim * 4;
        if staging.len() != expected || written > cache.max_seq {
            return refuse(
                what,
                format!("watermark {written} with {} staging bytes (expected {expected})", staging.len()),
            );
        }
        self.dev.upload(&cache.staging, staging).map_err(|e| CudaError::Device(e.to_string()))?;
        cache.written = written;
        Ok(())
    }

    /// Restores a full or lightweight `Snapshot` into `cache`, growing pages/slabs if needed
    /// and uploading saved KV pages and compressed-key slabs when present.
    pub fn restore_snapshot(&self, cache: &mut Cache, c: Config, snap: &Snapshot) -> Result<(), CudaError> {
        let what = "qsa::restore_snapshot";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        let expected_staging = c.compress_ratio * c.indexer_head_dim * 4;
        if snap.staging.len() != expected_staging || snap.written > cache.max_seq {
            return refuse(
                what,
                format!(
                    "watermark {} with {} staging bytes (expected {expected_staging})",
                    snap.written,
                    snap.staging.len()
                ),
            );
        }
        if !snap.pages.is_empty() || !snap.slabs.is_empty() {
            let need_pages = snap.written.div_ceil(PAGE_TOKENS);
            let need_slabs = (snap.written / c.compress_ratio).div_ceil(SLAB_BLOCKS);
            let page_bytes = 2 * c.kv_heads * PAGE_TOKENS * c.head_dim * 2;
            let slab_bytes = SLAB_BLOCKS * (c.indexer_head_dim + 4);
            if snap.pages.len() != need_pages || snap.slabs.len() != need_slabs {
                return refuse(
                    what,
                    format!(
                        "snapshot has {} pages and {} slabs for {} tokens (expected {need_pages} and {need_slabs})",
                        snap.pages.len(),
                        snap.slabs.len(),
                        snap.written
                    ),
                );
            }
            self.grow(cache, c, snap.written)?;
            for (dst, src) in cache.pages[..need_pages].iter().zip(&snap.pages) {
                if src.len() != page_bytes {
                    return refuse(what, format!("snapshot page has {} bytes, expected {page_bytes}", src.len()));
                }
                self.dev.upload(dst, src).map_err(|e| CudaError::Device(e.to_string()))?;
            }
            for (dst, src) in cache.slabs[..need_slabs].iter().zip(&snap.slabs) {
                if src.len() != slab_bytes {
                    return refuse(what, format!("snapshot slab has {} bytes, expected {slab_bytes}", src.len()));
                }
                self.dev.upload(dst, src).map_err(|e| CudaError::Device(e.to_string()))?;
            }
        }
        self.dev.upload(&cache.staging, &snap.staging).map_err(|e| CudaError::Device(e.to_string()))?;
        cache.written = snap.written;
        Ok(())
    }

    /// Forgets every position, keeping the pages and slabs for reuse.
    pub fn reset(&self, cache: &mut Cache, c: Config) -> Result<(), CudaError> {
        let what = "qsa::reset";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        let zeros = vec![0u8; c.compress_ratio * c.indexer_head_dim * 4];
        self.dev.upload(&cache.staging, &zeros).map_err(|e| CudaError::Refused(e.to_string()))?;
        cache.written = 0;
        Ok(())
    }

    /// Frees a cache's buffers.
    pub fn free(&self, mut cache: Cache) -> Result<(), CudaError> {
        cache.scratch.free_all(self.dev);
        let mut first = None;
        for buffer in cache.pages.into_iter().chain(cache.slabs).chain([cache.table, cache.slab_table, cache.staging]) {
            if let Err(e) = self.dev.free(buffer) {
                first.get_or_insert(CudaError::Refused(e.to_string()));
            }
        }
        first.map_or(Ok(()), Err)
    }

    /// Grows the page table and the slab table to cover `upto` positions.
    fn grow(&self, cache: &mut Cache, c: Config, upto: usize) -> Result<(), CudaError> {
        let what = "qsa::step";
        let pages = upto.div_ceil(PAGE_TOKENS);
        if pages > cache.max_pages {
            return refuse(what, format!("{upto} positions over a cache for {}", cache.max_seq));
        }
        let blocks = upto / c.compress_ratio;
        let slabs = blocks.div_ceil(SLAB_BLOCKS);
        if slabs > cache.max_slabs {
            return refuse(what, format!("{blocks} blocks over a cache for {}", cache.max_seq));
        }
        if pages <= cache.pages.len() && slabs <= cache.slabs.len() {
            return Ok(());
        }
        let page_bytes = 2 * c.kv_heads * PAGE_TOKENS * c.head_dim * 2;
        let slab_bytes = SLAB_BLOCKS * (c.indexer_head_dim + 4);
        let mut new_pages = Vec::new();
        while cache.pages.len() + new_pages.len() < pages {
            match self.alloc(page_bytes) {
                Ok(page) => new_pages.push(page),
                Err(e) => {
                    for page in new_pages {
                        let _ = self.dev.free(page);
                    }
                    return Err(e);
                }
            }
        }
        let mut new_slabs = Vec::new();
        while cache.slabs.len() + new_slabs.len() < slabs {
            match self.alloc(slab_bytes) {
                Ok(slab) => new_slabs.push(slab),
                Err(e) => {
                    for buffer in new_pages.into_iter().chain(new_slabs) {
                        let _ = self.dev.free(buffer);
                    }
                    return Err(e);
                }
            }
        }
        // The tables are uploaded before any new buffer joins the cache, so a failure here
        // leaves the cache exactly as it was: its tables still match its pages.
        let mut pointers = cache.pointers.clone();
        pointers.extend(new_pages.iter().map(|page| page.handle));
        let raw: Vec<u8> = pointers.iter().flat_map(|p| p.to_le_bytes()).collect();
        if let Err(e) = self.dev.upload(&cache.table, &raw) {
            for buffer in new_pages.into_iter().chain(new_slabs) {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(e.to_string()));
        }
        let mut slab_pointers = cache.slab_pointers.clone();
        slab_pointers.extend(new_slabs.iter().map(|slab| slab.handle));
        let raw: Vec<u8> = slab_pointers.iter().flat_map(|p| p.to_le_bytes()).collect();
        if let Err(e) = self.dev.upload(&cache.slab_table, &raw) {
            for buffer in new_pages.into_iter().chain(new_slabs) {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(e.to_string()));
        }
        cache.bytes += new_pages.len() * page_bytes + new_slabs.len() * slab_bytes;
        cache.pages.extend(new_pages);
        cache.pointers = pointers;
        cache.slabs.extend(new_slabs);
        cache.slab_pointers = slab_pointers;
        Ok(())
    }

    /// Splits the q projection into the query and its gate and normalizes and rotates both
    /// the query and the key, one block per (token, head).
    #[allow(clippy::too_many_arguments)]
    fn prep(
        &self,
        qg: Floats,
        k_raw: Floats,
        v_raw: Floats,
        w: &Weights,
        q: Floats,
        gate: Floats,
        k: Floats,
        v: Floats,
        c: Config,
        pos: usize,
        batch: usize,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let q_norm = Floats::first(w.q_norm, c.head_dim);
        q_norm.check(self.dev, "qsa_prep_q", c.head_dim)?;
        let k_norm = Floats::first(w.k_norm, c.head_dim);
        k_norm.check(self.dev, "qsa_prep_kv", c.head_dim)?;
        let mut pqg = qg.address();
        let mut pqn = q_norm.address();
        let mut pq = q.address();
        let mut pg = gate.address();
        let (mut dim, mut rotary) = (c.head_dim as u32, c.rotary_dim as u32);
        let mut heads = c.heads as u32;
        let mut eps = c.eps;
        let mut theta = c.theta;
        let mut at = pos as u64;
        let mut pdpos = d_pos;
        let mut args = [
            ptr(&mut pqg),
            ptr(&mut pqn),
            ptr(&mut pq),
            ptr(&mut pg),
            num(&mut heads),
            num(&mut dim),
            num(&mut rotary),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
            ptr(&mut pdpos),
        ];
        // SAFETY: the arguments match qsa_prep_q(const float*, const float*, float*, float*,
        // unsigned x3, float x2, unsigned long long, const unsigned long long*). One block of 256
        // threads per (head, token) reads 2 * head_dim floats of the projection and head_dim of
        // the norm weight, and writes head_dim to each output, all checked by the caller.
        unsafe { self.prep_q.launch((c.heads as u32, batch as u32, 1), (256, 1, 1), &mut args)? };

        let mut pk_raw = k_raw.address();
        let mut pv_raw = v_raw.address();
        let mut pkn = k_norm.address();
        let mut pk = k.address();
        let mut pv = v.address();
        let mut kv_heads = c.kv_heads as u32;
        let mut args = [
            ptr(&mut pk_raw),
            ptr(&mut pv_raw),
            ptr(&mut pkn),
            ptr(&mut pk),
            ptr(&mut pv),
            num(&mut kv_heads),
            num(&mut dim),
            num(&mut rotary),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
            ptr(&mut pdpos),
        ];
        // SAFETY: the arguments match qsa_prep_kv(const float*, const float*, const float*,
        // float*, float*, unsigned x3, float x2, unsigned long long, const unsigned long long*).
        // One block of 256 threads per (key head, token) reads head_dim floats of each input and
        // writes head_dim to each output, all checked by the caller.
        unsafe { self.prep_kv.launch((c.kv_heads as u32, batch as u32, 1), (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn append(
        &self,
        cache: &Cache,
        k: Floats,
        v: Floats,
        c: Config,
        pos: usize,
        batch: usize,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let mut pk = k.address();
        let mut pv = v.address();
        let mut table = cache.table.handle;
        let (mut kv_heads, mut dim, mut page_tokens) = (c.kv_heads as u32, c.head_dim as u32, PAGE_TOKENS as u32);
        let mut at = pos as u64;
        let mut n = batch as u32;
        let mut pdpos = d_pos;
        let mut args = [
            ptr(&mut pk),
            ptr(&mut pv),
            ptr(&mut table),
            num(&mut kv_heads),
            num(&mut dim),
            num(&mut page_tokens),
            ptr(&mut at),
            num(&mut n),
            ptr(&mut pdpos),
        ];
        let threads = 256u32;
        let total = (batch * c.kv_heads * c.head_dim) as u64;
        let blocks = total.div_ceil(threads as u64) as u32;
        // SAFETY: the arguments match qsa_append(const float*, const float*, unsigned long
        // long*, unsigned x3, unsigned long long, unsigned, const unsigned long long*). The grid
        // covers batch * kv_heads * head_dim elements; each reads one float of `k` and of `v` and
        // writes one BF16 into a page whose address the caller put in the table for this position.
        unsafe { self.append.launch((blocks, 1, 1), (threads, 1, 1), &mut args) }
    }

    /// The top `budget / compress_ratio` complete blocks of each query, then its trailing
    /// tokens, ascending and padded. `scores` is unused where every complete block fits.
    #[allow(clippy::too_many_arguments)]
    fn select_kernel(
        &self,
        scores: u64,
        tokens: Floats,
        c: Config,
        pos: usize,
        batch: usize,
        blocks: usize,
        list_len: usize,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let mut ps = scores;
        let mut pt = tokens.address();
        let mut b = blocks as u64;
        let (mut ratio, mut group_budget) = (c.compress_ratio as u32, (c.budget / c.compress_ratio) as u32);
        let mut at = pos as u64;
        let mut len = list_len as u32;
        let mut pdpos = d_pos;
        let mut args = [
            ptr(&mut ps),
            ptr(&mut pt),
            ptr(&mut b),
            num(&mut ratio),
            num(&mut group_budget),
            ptr(&mut at),
            num(&mut len),
            ptr(&mut pdpos),
        ];
        // SAFETY: the arguments match qsa_select(const float*, unsigned int*, unsigned long
        // long, unsigned, unsigned, unsigned long long, unsigned, const unsigned long long*).
        // One block of 256 threads per token writes at most list_len indices, which the caller
        // sized as the budget plus one block, and reads scores[t][b] only for b below
        // (pos + t + 1) / ratio.
        unsafe { self.select.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Writes, for each of `batch` queries starting at `pos`, the tokens it attends to.
    ///
    /// `scores` is `[batch, blocks]` with `blocks = (pos + batch) / compress_ratio` and is only
    /// read by queries whose complete blocks exceed the budget; `tokens` receives
    /// `tokens_per_query(c)` indices per query, ascending and padded with `u32::MAX`.
    ///
    /// The scores must not be negative: the cutoff is a radix selection over their bit
    /// patterns, which orders non-negative floats as their values and does not order the rest.
    /// The indexer's own scores are sums of clamped head scores, so they never are.
    pub fn select(&self, scores: Floats, pos: usize, batch: usize, c: Config, tokens: Floats) -> Result<(), CudaError> {
        let what = "qsa::select";
        checked(what, c)?;
        let Some(end) = pos.checked_add(batch) else {
            return refuse(what, format!("{batch} queries at {pos}"));
        };
        if batch == 0 || batch > MAX_BATCH || end > 1 << 22 {
            return refuse(what, format!("{batch} queries at {pos}"));
        }
        let blocks = end / c.compress_ratio;
        let list_len = tokens_per_query(c);
        if blocks > 0 {
            scores.check(self.dev, what, batch * blocks)?;
        }
        tokens.check(self.dev, what, batch * list_len)?;
        if scores.overlaps(&tokens) {
            return refuse(what, "the token list overlaps the scores".into());
        }
        let address = if blocks > 0 { scores.address() } else { tokens.address() };
        self.select_kernel(address, tokens, c, pos, batch, blocks, list_len, 0)
    }

    /// One call's positions through one full-attention layer.
    ///
    /// `x` is `[batch, hidden]` starting at absolute position `pos`, which must be the number
    /// of positions already written to `cache`; `out` receives the same shape. Everything the
    /// layer keeps between calls lives in `cache`.
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &self,
        cache: &mut Cache,
        x: Floats,
        w: &Weights,
        c: Config,
        pos: usize,
        batch: usize,
        out: Floats,
    ) -> Result<(), CudaError> {
        self.step_with_dpos(cache, x, w, c, pos, batch, out, None, None)
    }

    /// Like `step`, optionally reading `pos` from an 8-byte device `u64` (`d_pos`) and using
    /// a fixed `score_blocks_cap` stride so the layer can be captured into a CUDA graph and
    /// replayed across consecutive positions.
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_dpos(
        &self,
        cache: &mut Cache,
        x: Floats,
        w: &Weights,
        c: Config,
        pos: usize,
        batch: usize,
        out: Floats,
        d_pos: Option<&Buffer>,
        score_blocks_cap: Option<usize>,
    ) -> Result<(), CudaError> {
        self.step_inner(cache, x, w, c, pos, pos, batch, out, d_pos, d_pos, score_blocks_cap, None)
    }

    /// Like `step_with_dpos`, rotating Q, K, indexer Q, and compressed indexer block keys with
    /// scalar RoPE position `rope_pos` (or device `u64` `d_rope_pos`) while keeping KV cache
    /// slots, block indices, and active token counts at sequence position `pos` (`d_pos`).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with_dpos_shifted(
        &self,
        cache: &mut Cache,
        x: Floats,
        w: &Weights,
        c: Config,
        pos: usize,
        rope_pos: usize,
        batch: usize,
        out: Floats,
        d_pos: Option<&Buffer>,
        d_rope_pos: Option<&Buffer>,
        score_blocks_cap: Option<usize>,
    ) -> Result<(), CudaError> {
        self.step_inner(cache, x, w, c, pos, rope_pos, batch, out, d_pos, d_rope_pos, score_blocks_cap, None)
    }

    /// Like `step`, rotating Q, K, indexer Q, and compressed indexer block keys with 3D
    /// interleaved mRoPE coordinates `mrope.pos_thw[0..pos + batch]`.
    #[allow(clippy::too_many_arguments)]
    pub fn step_mrope(
        &self,
        cache: &mut Cache,
        x: Floats,
        w: &Weights,
        c: Config,
        pos: usize,
        batch: usize,
        out: Floats,
        mrope: MropeArgs<'_>,
    ) -> Result<(), CudaError> {
        self.step_inner(cache, x, w, c, pos, pos, batch, out, None, None, None, Some(mrope))
    }

    #[allow(clippy::too_many_arguments)]
    fn step_inner(
        &self,
        cache: &mut Cache,
        x: Floats,
        w: &Weights,
        c: Config,
        pos: usize,
        rope_pos: usize,
        batch: usize,
        out: Floats,
        d_pos: Option<&Buffer>,
        d_rope_pos: Option<&Buffer>,
        score_blocks_cap: Option<usize>,
        mrope: Option<MropeArgs<'_>>,
    ) -> Result<(), CudaError> {
        let what = "qsa::step";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        w.checked(what, c)?;
        w.check_buffers(self.dev, what)?;
        if batch == 0 || batch > MAX_BATCH {
            return refuse(what, format!("{batch} positions; 1 to {MAX_BATCH}"));
        }
        let Some(end) = pos.checked_add(batch) else {
            return refuse(what, format!("{batch} positions at {pos}"));
        };
        if pos != cache.written {
            return refuse(what, format!("position {pos} after {} written", cache.written));
        }
        if end > cache.max_seq {
            return refuse(what, format!("positions {pos}..{end} over a cache for {}", cache.max_seq));
        }
        if let Some(m) = mrope {
            let need_bytes = end
                .checked_mul(12)
                .ok_or_else(|| CudaError::Refused(format!("{what}: mRoPE position buffer overflows")))?;
            let have = self.dev.size_of(m.pos_thw).map_err(|e| CudaError::Refused(e.to_string()))?;
            if have < need_bytes {
                return refuse(what, format!("pos_thw has {have} bytes, need {need_bytes} for {end} tokens"));
            }
            if m.section[0] + m.section[1] + m.section[2] != c.rotary_dim / 2 {
                return refuse(
                    what,
                    format!("mrope_section {:?} does not sum to rotary_dim / 2 ({})", m.section, c.rotary_dim / 2),
                );
            }
        }
        let dpos_addr = match d_pos {
            Some(buf) => {
                let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
                if have < 8 {
                    return refuse(what, format!("d_pos has {have} bytes, need 8"));
                }
                buf.handle
            }
            None => 0u64,
        };
        let drope_addr = match d_rope_pos {
            Some(buf) => {
                let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
                if have < 8 {
                    return refuse(what, format!("d_rope_pos has {have} bytes, need 8"));
                }
                buf.handle
            }
            None => 0u64,
        };
        x.check(self.dev, what, batch * c.hidden)?;
        out.check(self.dev, what, batch * c.hidden)?;
        for m in [w.q_proj, w.k_proj, w.v_proj, w.o_proj, w.index_qk_proj] {
            if overlaps_matrix(out, m) || overlaps_matrix(x, m) {
                return refuse(what, "a weight shares the output or the input".into());
            }
        }
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        if out.buffer.handle == w.o_proj.buffer.handle {
            return refuse(what, "the output is in the o_proj buffer".into());
        }
        Floats::first(w.q_norm, c.head_dim).check(self.dev, what, c.head_dim)?;
        Floats::first(w.k_norm, c.head_dim).check(self.dev, what, c.head_dim)?;
        Floats::first(w.index_q_norm, c.indexer_head_dim).check(self.dev, what, c.indexer_head_dim)?;
        Floats::first(w.index_k_norm, c.indexer_head_dim).check(self.dev, what, c.indexer_head_dim)?;

        self.grow(cache, c, end)?;

        let heads = c.heads;
        let hd = c.head_dim;
        let kv = c.kv_heads;
        let idx_heads = c.indexer_heads;
        let idx_dim = c.indexer_head_dim;
        let ratio = c.compress_ratio;
        let q_width = heads * hd;
        let kv_width = kv * hd;
        let idx_width = idx_heads * idx_dim;
        let qk_width = (idx_heads + 1) * idx_dim;
        let sparse = end > c.budget;
        let blocks = if sparse {
            match score_blocks_cap {
                Some(cap) => cap.max(end / ratio),
                None => end / ratio,
            }
        } else {
            0
        };
        let list_len = tokens_per_query(c);

        let qg_buf = cache.scratch.ensure(self.dev, 1, batch * 2 * q_width * 4)?;
        let k_raw_buf = cache.scratch.ensure(self.dev, 2, batch * kv_width * 4)?;
        let v_raw_buf = cache.scratch.ensure(self.dev, 3, batch * kv_width * 4)?;
        let qk_buf = cache.scratch.ensure(self.dev, 4, batch * qk_width * 4)?;
        let q_buf = cache.scratch.ensure(self.dev, 5, batch * q_width * 4)?;
        let gate_buf = cache.scratch.ensure(self.dev, 6, batch * q_width * 4)?;
        let k_buf = cache.scratch.ensure(self.dev, 7, batch * kv_width * 4)?;
        let v_buf = cache.scratch.ensure(self.dev, 8, batch * kv_width * 4)?;
        let q_idx_buf = cache.scratch.ensure(self.dev, 9, batch * idx_width * 4)?;
        let scores_buf = cache.scratch.ensure(self.dev, 10, batch * blocks.max(1) * 4)?;
        let tokens_buf = cache.scratch.ensure(self.dev, 11, batch * list_len * 4)?;
        let attended_buf = cache.scratch.ensure(self.dev, 12, batch * q_width * 4)?;

        let q_bytes = 2 * q_width * c.hidden * 2;
        let kv_bytes = kv_width * c.hidden * 2;
        let fused_weights = w.k_proj.buffer.handle == w.q_proj.buffer.handle
            && w.v_proj.buffer.handle == w.q_proj.buffer.handle
            && w.index_qk_proj.buffer.handle == w.q_proj.buffer.handle
            && w.k_proj.offset == w.q_proj.offset + q_bytes
            && w.v_proj.offset == w.k_proj.offset + kv_bytes
            && w.index_qk_proj.offset == w.v_proj.offset + kv_bytes;
        let total_qkv_idx_rows = 2 * q_width + 2 * kv_width + qk_width;
        let fused_b1 = if fused_weights && batch == 1 && x.at == 0 {
            Some(cache.scratch.ensure(self.dev, 1, total_qkv_idx_rows * 4)?)
        } else {
            None
        };
        let (qg_f, k_raw_f, v_raw_f, qk_f) = if let Some(fused_out) = fused_b1.as_ref() {
            self.matmat.bf16(
                Bf16Matrix {
                    buffer: w.q_proj.buffer,
                    offset: w.q_proj.offset,
                    rows: total_qkv_idx_rows,
                    cols: c.hidden,
                },
                x.buffer,
                1,
                fused_out,
                32,
            )?;
            let o_k = 2 * q_width;
            let o_v = o_k + kv_width;
            let o_qk = o_v + kv_width;
            (
                Floats { buffer: fused_out, at: 0, len: 2 * q_width },
                Floats { buffer: fused_out, at: o_k, len: kv_width },
                Floats { buffer: fused_out, at: o_v, len: kv_width },
                Floats { buffer: fused_out, at: o_qk, len: qk_width },
            )
        } else if fused_weights && (batch > MATMAT_MAX_BATCH || x.at == 0) {
            let fused_out = cache.scratch.ensure(self.dev, 17, batch * total_qkv_idx_rows * 4)?;
            let fused_mat = Bf16Matrix {
                buffer: w.q_proj.buffer,
                offset: w.q_proj.offset,
                rows: total_qkv_idx_rows,
                cols: c.hidden,
            };
            if batch <= MATMAT_MAX_BATCH {
                self.matmat.bf16(fused_mat, x.buffer, batch, &fused_out, 32)?;
            } else {
                let packed_rows = Bf16Tiles::packed_bytes(c.hidden, batch);
                let packed = cache.scratch.ensure(self.dev, 0, packed_rows)?;
                self.tiles.pack(x, c.hidden, batch, &packed)?;
                self.tiles.product_wide(
                    fused_mat,
                    &packed,
                    batch,
                    Floats::first(&fused_out, batch * total_qkv_idx_rows),
                )?;
            }
            let (mut pf, mut pqg, mut pk, mut pv, mut pqk) =
                (fused_out.handle, qg_buf.handle, k_raw_buf.handle, v_raw_buf.handle, qk_buf.handle);
            let (mut b_u, mut qgw_u, mut kvw_u, mut qkw_u) =
                (batch as u32, (2 * q_width) as u32, kv_width as u32, qk_width as u32);
            let mut split_args = [
                ptr(&mut pf),
                ptr(&mut pqg),
                ptr(&mut pk),
                ptr(&mut pv),
                ptr(&mut pqk),
                num(&mut b_u),
                num(&mut qgw_u),
                num(&mut kvw_u),
                num(&mut qkw_u),
            ];
            let total_elems = (batch * total_qkv_idx_rows) as u64;
            // SAFETY: arguments match qsa_split_qkv_idx(const float*, float* x4, unsigned x4).
            // All five scratch buffers were ensured above for `batch` tokens.
            unsafe {
                self.split_qkv_idx.launch((total_elems.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut split_args)?
            };
            (
                Floats::first(&qg_buf, batch * 2 * q_width),
                Floats::first(&k_raw_buf, batch * kv_width),
                Floats::first(&v_raw_buf, batch * kv_width),
                Floats::first(&qk_buf, batch * qk_width),
            )
        } else {
            if batch <= MATMAT_MAX_BATCH && x.at == 0 {
                self.matmat.bf16(w.q_proj, x.buffer, batch, &qg_buf, 32)?;
                self.matmat.bf16(w.k_proj, x.buffer, batch, &k_raw_buf, 32)?;
                self.matmat.bf16(w.v_proj, x.buffer, batch, &v_raw_buf, 32)?;
                self.matmat.bf16(w.index_qk_proj, x.buffer, batch, &qk_buf, 32)?;
            } else {
                let packed_rows = Bf16Tiles::packed_bytes(c.hidden, batch);
                let packed = cache.scratch.ensure(self.dev, 0, packed_rows)?;
                self.tiles.pack(x, c.hidden, batch, &packed)?;
                self.tiles.product_wide(w.q_proj, &packed, batch, Floats::first(&qg_buf, batch * 2 * q_width))?;
                self.tiles.product_wide(w.k_proj, &packed, batch, Floats::first(&k_raw_buf, batch * kv_width))?;
                self.tiles.product_wide(w.v_proj, &packed, batch, Floats::first(&v_raw_buf, batch * kv_width))?;
                self.tiles.product_wide(w.index_qk_proj, &packed, batch, Floats::first(&qk_buf, batch * qk_width))?;
            }
            (
                Floats::first(&qg_buf, batch * 2 * q_width),
                Floats::first(&k_raw_buf, batch * kv_width),
                Floats::first(&v_raw_buf, batch * kv_width),
                Floats::first(&qk_buf, batch * qk_width),
            )
        };

        if let Some(m) = mrope {
            self.prep_mrope(
                qg_f,
                k_raw_f,
                v_raw_f,
                w,
                Floats::first(&q_buf, batch * q_width),
                Floats::first(&gate_buf, batch * q_width),
                Floats::first(&k_buf, batch * kv_width),
                Floats::first(&v_buf, batch * kv_width),
                c,
                pos,
                batch,
                m,
            )?;
        } else {
            self.prep(
                qg_f,
                k_raw_f,
                v_raw_f,
                w,
                Floats::first(&q_buf, batch * q_width),
                Floats::first(&gate_buf, batch * q_width),
                Floats::first(&k_buf, batch * kv_width),
                Floats::first(&v_buf, batch * kv_width),
                c,
                rope_pos,
                batch,
                drope_addr,
            )?;
        }
        self.append(
            cache,
            Floats::first(&k_buf, batch * kv_width),
            Floats::first(&v_buf, batch * kv_width),
            c,
            pos,
            batch,
            dpos_addr,
        )?;

        // The block keys must cover every position, dense or not: a later call may select a
        // block that starts before this one.
        let index_k_norm = Floats::first(w.index_k_norm, idx_dim);
        if let Some(m) = mrope {
            self.index_compress_mrope(qk_f, index_k_norm, cache, c, pos, batch, m)?;
        } else if drope_addr != dpos_addr || rope_pos != pos {
            self.index_compress_shifted(qk_f, index_k_norm, cache, c, pos, rope_pos, batch, dpos_addr, drope_addr)?;
        } else {
            self.index_compress(qk_f, index_k_norm, cache, c, pos, batch, dpos_addr)?;
        }

        if sparse {
            let index_q_norm = Floats::first(w.index_q_norm, idx_dim);
            if let Some(m) = mrope {
                self.normalize_index_q_mrope(
                    qk_f,
                    index_q_norm,
                    Floats::first(&q_idx_buf, batch * idx_width),
                    c,
                    pos,
                    batch,
                    m,
                )?;
            } else {
                self.normalize_index_q(
                    qk_f,
                    index_q_norm,
                    Floats::first(&q_idx_buf, batch * idx_width),
                    c,
                    rope_pos,
                    batch,
                    drope_addr,
                )?;
            }
            self.score_index(
                Floats::first(&q_idx_buf, batch * idx_width),
                cache,
                Floats::first(&scores_buf, batch * blocks),
                c,
                pos,
                batch,
                blocks,
                dpos_addr,
            )?;
        }
        let score_address = Floats::first(&scores_buf, batch * blocks.max(1)).address();
        self.select_kernel(
            score_address,
            Floats::first(&tokens_buf, batch * list_len),
            c,
            pos,
            batch,
            blocks,
            list_len,
            dpos_addr,
        )?;

        let active_len = end.min(list_len);
        let splits = if batch <= MATMAT_MAX_BATCH && d_pos.is_some() {
            GRAPH_SPLITS
        } else if batch <= MATMAT_MAX_BATCH && active_len > 64 {
            active_len.div_ceil(64).min(32)
        } else {
            0
        };
        if splits > 0 {
            let partial_m = cache.scratch.ensure(self.dev, 14, batch * heads * splits * 4)?;
            let partial_l = cache.scratch.ensure(self.dev, 15, batch * heads * splits * 4)?;
            let partial_o = cache.scratch.ensure(self.dev, 16, batch * heads * splits * hd * 4)?;
            self.attend_split_kernel(
                Floats::first(&q_buf, batch * q_width),
                Floats::first(&tokens_buf, batch * list_len),
                cache,
                Floats::first(&partial_m, batch * heads * splits),
                Floats::first(&partial_l, batch * heads * splits),
                Floats::first(&partial_o, batch * heads * splits * hd),
                Floats::first(&attended_buf, batch * q_width),
                c,
                list_len,
                active_len,
                splits,
                batch,
                dpos_addr,
            )?;
        } else {
            self.attend_kernel(
                Floats::first(&q_buf, batch * q_width),
                Floats::first(&tokens_buf, batch * list_len),
                cache,
                Floats::first(&attended_buf, batch * q_width),
                c,
                list_len,
                active_len,
                batch,
            )?;
        }
        self.attention
            .sigmoid_mul(Floats::first(&attended_buf, batch * q_width), Floats::first(&gate_buf, batch * q_width))?;
        if batch <= MATMAT_MAX_BATCH && out.at == 0 {
            self.matmat.bf16(w.o_proj, &attended_buf, batch, out.buffer, 32)?;
        } else {
            let packed_out = cache.scratch.ensure(self.dev, 13, Bf16Tiles::packed_bytes(q_width, batch))?;
            self.tiles.pack(Floats::first(&attended_buf, batch * q_width), q_width, batch, &packed_out)?;
            self.tiles.product_wide(w.o_proj, &packed_out, batch, out)?;
        }

        cache.written = end;
        Ok(())
    }

    /// Runs QSA normalization, RoPE, KV append, indexer compression/selection, attention,
    /// and output gating for one single-token slot whose `q_proj`, `k_proj`, `v_proj`, and
    /// `index_qk_proj` projections were already computed in a batched GEMM across active slots.
    /// Writes `[heads * head_dim]` gated attention output into `attended_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_one_projected(
        &self,
        cache: &mut Cache,
        qg: Floats,
        k_raw: Floats,
        v_raw: Floats,
        qk: Floats,
        w: &Weights,
        c: Config,
        pos: usize,
        rope_pos: usize,
        attended_out: Floats,
    ) -> Result<(), CudaError> {
        self.attend_one_projected_dpos(cache, qg, k_raw, v_raw, qk, w, c, pos, rope_pos, attended_out, 0, 0, None)
    }

    /// CUDA-graph-capable variant of `attend_one_projected` reading sequence and RoPE
    /// positions from device `u64` addresses `dpos_addr` and `drope_addr` (0 uses host
    /// `pos`/`rope_pos`).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_one_projected_dpos(
        &self,
        cache: &mut Cache,
        qg: Floats,
        k_raw: Floats,
        v_raw: Floats,
        qk: Floats,
        w: &Weights,
        c: Config,
        pos: usize,
        rope_pos: usize,
        attended_out: Floats,
        dpos_addr: u64,
        drope_addr: u64,
        score_blocks_cap: Option<usize>,
    ) -> Result<(), CudaError> {
        let what = "qsa::attend_one_projected";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        if pos != cache.written {
            return refuse(what, format!("position {pos} is out of order (cache has {})", cache.written));
        }
        let end = pos.checked_add(1).ok_or_else(|| CudaError::Refused(format!("{what}: position overflows")))?;
        if end > cache.max_seq {
            return refuse(what, format!("position {pos} exceeds cache capacity {}", cache.max_seq));
        }

        let heads = c.heads;
        let hd = c.head_dim;
        let kv = c.kv_heads;
        let idx_heads = c.indexer_heads;
        let idx_dim = c.indexer_head_dim;
        let ratio = c.compress_ratio;
        let q_width = heads * hd;
        let kv_width = kv * hd;
        let idx_width = idx_heads * idx_dim;
        let qk_width = (idx_heads + 1) * idx_dim;

        qg.check(self.dev, what, 2 * q_width)?;
        k_raw.check(self.dev, what, kv_width)?;
        v_raw.check(self.dev, what, kv_width)?;
        qk.check(self.dev, what, qk_width)?;
        attended_out.check(self.dev, what, q_width)?;
        Floats::first(w.q_norm, hd).check(self.dev, what, hd)?;
        Floats::first(w.k_norm, hd).check(self.dev, what, hd)?;
        Floats::first(w.index_q_norm, idx_dim).check(self.dev, what, idx_dim)?;
        Floats::first(w.index_k_norm, idx_dim).check(self.dev, what, idx_dim)?;

        self.grow(cache, c, end)?;

        let sparse = end > c.budget;
        let blocks = if sparse {
            match score_blocks_cap {
                Some(cap) => cap.max(end / ratio),
                None => end / ratio,
            }
        } else {
            0
        };
        let list_len = tokens_per_query(c);

        let q_buf = cache.scratch.ensure(self.dev, 5, q_width * 4)?;
        let gate_buf = cache.scratch.ensure(self.dev, 6, q_width * 4)?;
        let k_buf = cache.scratch.ensure(self.dev, 7, kv_width * 4)?;
        let v_buf = cache.scratch.ensure(self.dev, 8, kv_width * 4)?;
        let q_idx_buf = cache.scratch.ensure(self.dev, 9, idx_width * 4)?;
        let scores_buf = cache.scratch.ensure(self.dev, 10, blocks.max(1) * 4)?;
        let tokens_buf = cache.scratch.ensure(self.dev, 11, list_len * 4)?;

        self.prep(
            qg,
            k_raw,
            v_raw,
            w,
            Floats::first(&q_buf, q_width),
            Floats::first(&gate_buf, q_width),
            Floats::first(&k_buf, kv_width),
            Floats::first(&v_buf, kv_width),
            c,
            rope_pos,
            1,
            drope_addr,
        )?;
        self.append(cache, Floats::first(&k_buf, kv_width), Floats::first(&v_buf, kv_width), c, pos, 1, dpos_addr)?;

        let index_k_norm = Floats::first(w.index_k_norm, idx_dim);
        if drope_addr != dpos_addr || rope_pos != pos {
            self.index_compress_shifted(qk, index_k_norm, cache, c, pos, rope_pos, 1, dpos_addr, drope_addr)?;
        } else {
            self.index_compress(qk, index_k_norm, cache, c, pos, 1, dpos_addr)?;
        }

        if sparse {
            let index_q_norm = Floats::first(w.index_q_norm, idx_dim);
            self.normalize_index_q(qk, index_q_norm, Floats::first(&q_idx_buf, idx_width), c, rope_pos, 1, drope_addr)?;
            self.score_index(
                Floats::first(&q_idx_buf, idx_width),
                cache,
                Floats::first(&scores_buf, blocks),
                c,
                pos,
                1,
                blocks,
                dpos_addr,
            )?;
        }
        let score_address = Floats::first(&scores_buf, blocks.max(1)).address();
        self.select_kernel(
            score_address,
            Floats::first(&tokens_buf, list_len),
            c,
            pos,
            1,
            blocks,
            list_len,
            dpos_addr,
        )?;

        let active_len = end.min(list_len);
        let splits = if dpos_addr != 0 {
            GRAPH_SPLITS
        } else if active_len > 64 {
            active_len.div_ceil(64).min(32)
        } else {
            0
        };
        if splits > 0 {
            let partial_m = cache.scratch.ensure(self.dev, 14, heads * splits * 4)?;
            let partial_l = cache.scratch.ensure(self.dev, 15, heads * splits * 4)?;
            let partial_o = cache.scratch.ensure(self.dev, 16, heads * splits * hd * 4)?;
            self.attend_split_kernel(
                Floats::first(&q_buf, q_width),
                Floats::first(&tokens_buf, list_len),
                cache,
                Floats::first(&partial_m, heads * splits),
                Floats::first(&partial_l, heads * splits),
                Floats::first(&partial_o, heads * splits * hd),
                attended_out,
                c,
                list_len,
                active_len,
                splits,
                1,
                dpos_addr,
            )?;
        } else {
            self.attend_kernel(
                Floats::first(&q_buf, q_width),
                Floats::first(&tokens_buf, list_len),
                cache,
                attended_out,
                c,
                list_len,
                active_len,
                1,
            )?;
        }
        self.attention.sigmoid_mul(attended_out, Floats::first(&gate_buf, q_width))?;
        cache.written = end;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn normalize_index_q(
        &self,
        qk: Floats,
        weight: Floats,
        q_idx: Floats,
        c: Config,
        pos: usize,
        batch: usize,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let mut pqk = qk.address();
        let mut pw = weight.address();
        let mut pq = q_idx.address();
        let mut heads = c.indexer_heads as u32;
        let mut dim = c.indexer_head_dim as u32;
        let mut rotary = c.rotary_dim as u32;
        let mut theta = c.theta;
        let mut eps = c.eps;
        let mut at = pos as u64;
        let mut pdpos = d_pos;
        let mut args = [
            ptr(&mut pqk),
            ptr(&mut pw),
            ptr(&mut pq),
            num(&mut heads),
            num(&mut dim),
            num(&mut rotary),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
            ptr(&mut pdpos),
        ];
        // SAFETY: the arguments match qsa_index_q(const float*, const float*, float*,
        // unsigned x3, float, float, unsigned long long, const unsigned long long*). One block of
        // 256 threads per (indexer head, token) reads (heads + 1) * dim floats of the projection
        // row and writes dim, both checked by the caller.
        unsafe { self.index_q.launch((c.indexer_heads as u32, batch as u32, 1), (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn index_compress(
        &self,
        qk: Floats,
        weight: Floats,
        cache: &Cache,
        c: Config,
        pos: usize,
        batch: usize,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let mut pqk = qk.address();
        let mut pw = weight.address();
        let mut table = cache.slab_table.handle;
        let mut staging = cache.staging.handle;
        let (mut heads, mut dim, mut ratio) =
            (c.indexer_heads as u32, c.indexer_head_dim as u32, c.compress_ratio as u32);
        let mut rotary = c.rotary_dim as u32;
        let mut theta = c.theta;
        let mut eps = c.eps;
        let mut at = pos as u64;
        let mut n = batch as u32;
        let mut slab_blocks = SLAB_BLOCKS as u64;
        let mut pdpos = d_pos;
        let mut args = [
            ptr(&mut pqk),
            ptr(&mut pw),
            ptr(&mut table),
            ptr(&mut staging),
            num(&mut heads),
            num(&mut dim),
            num(&mut ratio),
            num(&mut rotary),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
            num(&mut n),
            ptr(&mut slab_blocks),
            ptr(&mut pdpos),
        ];
        if d_pos == 0 && batch > MATMAT_MAX_BATCH {
            let first_block = pos / c.compress_ratio;
            let end = pos + batch;
            let last_complete_block = end / c.compress_ratio;
            let num_blocks = last_complete_block.saturating_sub(first_block);
            if num_blocks > 0 {
                let mut block_args = [
                    ptr(&mut pqk),
                    ptr(&mut pw),
                    ptr(&mut table),
                    ptr(&mut staging),
                    num(&mut heads),
                    num(&mut dim),
                    num(&mut ratio),
                    num(&mut rotary),
                    real(&mut theta),
                    real(&mut eps),
                    ptr(&mut at),
                    num(&mut n),
                    ptr(&mut slab_blocks),
                ];
                // SAFETY: the arguments match qsa_index_compress_blocks(const float*, const float*,
                // unsigned long long*, const float*, unsigned x4, float, float, unsigned long long,
                // unsigned, unsigned long long). Each of the `num_blocks` 256-thread blocks reads
                // `ratio` raw keys from `staging` (leading partial block only) and `qk` (checked by
                // the caller) and writes one disjoint block key into a slab the table names.
                unsafe { self.index_compress_blocks.launch((num_blocks as u32, 1, 1), (256, 1, 1), &mut block_args) }?;
            }
            let trail_pos = pos.max(last_complete_block * c.compress_ratio);
            let tail_count = end.saturating_sub(trail_pos);
            if tail_count > 0 {
                let mut tp = trail_pos as u64;
                let mut tail_args = [
                    ptr(&mut pqk),
                    ptr(&mut staging),
                    num(&mut heads),
                    num(&mut dim),
                    num(&mut ratio),
                    ptr(&mut at),
                    ptr(&mut tp),
                ];
                // SAFETY: the arguments match qsa_index_compress_tail(const float*, float*,
                // unsigned x3, unsigned long long x2). Launches strictly after
                // `qsa_index_compress_blocks` on the same stream, copying `tail_count < ratio`
                // trailing raw keys from `qk` into disjoint slots of `staging`.
                unsafe { self.index_compress_tail.launch((tail_count as u32, 1, 1), (256, 1, 1), &mut tail_args) }?;
            }
            return Ok(());
        }
        // SAFETY: the arguments match qsa_index_compress(const float*, const float*,
        // unsigned long long*, float*, unsigned x4, float, float, unsigned long long,
        // unsigned, unsigned long long, const unsigned long long*). One block of 256 threads
        // reads batch rows of (heads + 1) * dim floats (checked by the caller) and writes at most
        // one dim-wide block key per ratio positions into a slab the table names.
        unsafe { self.index_compress.launch((1, 1, 1), (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn index_compress_shifted(
        &self,
        qk: Floats,
        weight: Floats,
        cache: &Cache,
        c: Config,
        pos: usize,
        rope_pos: usize,
        batch: usize,
        d_pos: u64,
        d_rope_pos: u64,
    ) -> Result<(), CudaError> {
        let mut pqk = qk.address();
        let mut pw = weight.address();
        let mut table = cache.slab_table.handle;
        let mut staging = cache.staging.handle;
        let (mut heads, mut dim, mut ratio) =
            (c.indexer_heads as u32, c.indexer_head_dim as u32, c.compress_ratio as u32);
        let mut rotary = c.rotary_dim as u32;
        let mut theta = c.theta;
        let mut eps = c.eps;
        let mut at = pos as u64;
        let mut rope_at = rope_pos as u64;
        let mut n = batch as u32;
        let mut slab_blocks = SLAB_BLOCKS as u64;
        let mut pdpos = d_pos;
        let mut pdrope = d_rope_pos;
        let mut args = [
            ptr(&mut pqk),
            ptr(&mut pw),
            ptr(&mut table),
            ptr(&mut staging),
            num(&mut heads),
            num(&mut dim),
            num(&mut ratio),
            num(&mut rotary),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
            ptr(&mut rope_at),
            num(&mut n),
            ptr(&mut slab_blocks),
            ptr(&mut pdpos),
            ptr(&mut pdrope),
        ];
        // SAFETY: the arguments match qsa_index_compress_shifted(const float*, const float*,
        // unsigned long long*, float*, unsigned x4, float, float, unsigned long long x2,
        // unsigned, unsigned long long, const unsigned long long* x2). One block of 256 threads
        // reads batch rows of (heads + 1) * dim floats (checked by the caller) and writes at most
        // one dim-wide block key per ratio positions into a slab the table names.
        unsafe { self.index_compress_shifted.launch((1, 1, 1), (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn prep_mrope(
        &self,
        qg: Floats,
        k_raw: Floats,
        v_raw: Floats,
        w: &Weights,
        q: Floats,
        gate: Floats,
        k: Floats,
        v: Floats,
        c: Config,
        pos: usize,
        batch: usize,
        mrope: MropeArgs<'_>,
    ) -> Result<(), CudaError> {
        let mut pqg = qg.address();
        let mut pqn = w.q_norm.handle;
        let mut pq = q.address();
        let mut pg = gate.address();
        let mut ppos = mrope.pos_thw.handle;
        let (mut heads, mut dim, mut rotary) = (c.heads as u32, c.head_dim as u32, c.rotary_dim as u32);
        let (mut sec_h, mut sec_w) = (mrope.section[1] as u32, mrope.section[2] as u32);
        let (mut theta, mut eps) = (c.theta, c.eps);
        let mut at = pos as u64;
        let mut args = [
            ptr(&mut pqg),
            ptr(&mut pqn),
            ptr(&mut pq),
            ptr(&mut pg),
            ptr(&mut ppos),
            num(&mut heads),
            num(&mut dim),
            num(&mut rotary),
            num(&mut sec_h),
            num(&mut sec_w),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
        ];
        // SAFETY: arguments match qsa_prep_q_mrope(const float* x2, float* x2, const unsigned*,
        // unsigned x5, float x2, unsigned long long). `pos_thw` holds at least `(pos + batch) * 3`
        // u32s and all Q/gate buffers were checked by `step_inner`.
        unsafe { self.prep_q_mrope.launch((c.heads as u32, batch as u32, 1), (256, 1, 1), &mut args)? };

        let mut pk_raw = k_raw.address();
        let mut pv_raw = v_raw.address();
        let mut pkn = w.k_norm.handle;
        let mut pk = k.address();
        let mut pv = v.address();
        let mut kv_heads = c.kv_heads as u32;
        let mut args = [
            ptr(&mut pk_raw),
            ptr(&mut pv_raw),
            ptr(&mut pkn),
            ptr(&mut pk),
            ptr(&mut pv),
            ptr(&mut ppos),
            num(&mut kv_heads),
            num(&mut dim),
            num(&mut rotary),
            num(&mut sec_h),
            num(&mut sec_w),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
        ];
        // SAFETY: arguments match qsa_prep_kv_mrope(const float* x3, float* x2, const unsigned*,
        // unsigned x5, float x2, unsigned long long). `pos_thw` holds at least `(pos + batch) * 3`
        // u32s and all K/V buffers were checked by `step_inner`.
        unsafe { self.prep_kv_mrope.launch((c.kv_heads as u32, batch as u32, 1), (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn normalize_index_q_mrope(
        &self,
        qk: Floats,
        weight: Floats,
        q_idx: Floats,
        c: Config,
        pos: usize,
        batch: usize,
        mrope: MropeArgs<'_>,
    ) -> Result<(), CudaError> {
        let mut pqk = qk.address();
        let mut pw = weight.address();
        let mut pq = q_idx.address();
        let mut ppos = mrope.pos_thw.handle;
        let (mut heads, mut dim, mut rotary) = (c.indexer_heads as u32, c.indexer_head_dim as u32, c.rotary_dim as u32);
        let (mut sec_h, mut sec_w) = (mrope.section[1] as u32, mrope.section[2] as u32);
        let (mut theta, mut eps) = (c.theta, c.eps);
        let mut at = pos as u64;
        let mut args = [
            ptr(&mut pqk),
            ptr(&mut pw),
            ptr(&mut pq),
            ptr(&mut ppos),
            num(&mut heads),
            num(&mut dim),
            num(&mut rotary),
            num(&mut sec_h),
            num(&mut sec_w),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
        ];
        // SAFETY: arguments match qsa_index_q_mrope(const float* x2, float*, const unsigned*,
        // unsigned x5, float x2, unsigned long long). Buffer bounds checked in `step_inner`.
        unsafe { self.index_q_mrope.launch((c.indexer_heads as u32, batch as u32, 1), (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn index_compress_mrope(
        &self,
        qk: Floats,
        weight: Floats,
        cache: &Cache,
        c: Config,
        pos: usize,
        batch: usize,
        mrope: MropeArgs<'_>,
    ) -> Result<(), CudaError> {
        let mut pqk = qk.address();
        let mut pw = weight.address();
        let mut table = cache.slab_table.handle;
        let mut staging = cache.staging.handle;
        let mut ppos = mrope.pos_thw.handle;
        let (mut heads, mut dim, mut ratio) =
            (c.indexer_heads as u32, c.indexer_head_dim as u32, c.compress_ratio as u32);
        let mut rotary = c.rotary_dim as u32;
        let (mut sec_h, mut sec_w) = (mrope.section[1] as u32, mrope.section[2] as u32);
        let (mut theta, mut eps) = (c.theta, c.eps);
        let mut at = pos as u64;
        let mut n = batch as u32;
        let mut slab_blocks = SLAB_BLOCKS as u64;
        if batch > MATMAT_MAX_BATCH {
            let first_block = pos / c.compress_ratio;
            let end = pos + batch;
            let last_complete_block = end / c.compress_ratio;
            let num_blocks = last_complete_block.saturating_sub(first_block);
            if num_blocks > 0 {
                let mut block_args = [
                    ptr(&mut pqk),
                    ptr(&mut pw),
                    ptr(&mut table),
                    ptr(&mut staging),
                    ptr(&mut ppos),
                    num(&mut heads),
                    num(&mut dim),
                    num(&mut ratio),
                    num(&mut rotary),
                    num(&mut sec_h),
                    num(&mut sec_w),
                    real(&mut theta),
                    real(&mut eps),
                    ptr(&mut at),
                    num(&mut n),
                    ptr(&mut slab_blocks),
                ];
                // SAFETY: arguments match qsa_index_compress_blocks_mrope. Each block compresses
                // one disjoint group and rotates with `pos_thw[(block * ratio) * 3 + 0..3]`.
                unsafe {
                    self.index_compress_blocks_mrope.launch((num_blocks as u32, 1, 1), (256, 1, 1), &mut block_args)
                }?;
            }
            let trail_pos = pos.max(last_complete_block * c.compress_ratio);
            let tail_count = end.saturating_sub(trail_pos);
            if tail_count > 0 {
                let mut tp = trail_pos as u64;
                let mut tail_args = [
                    ptr(&mut pqk),
                    ptr(&mut staging),
                    num(&mut heads),
                    num(&mut dim),
                    num(&mut ratio),
                    ptr(&mut at),
                    ptr(&mut tp),
                ];
                // SAFETY: arguments match qsa_index_compress_tail; copies `tail_count < ratio`
                // trailing raw keys into disjoint slots of `staging`.
                unsafe { self.index_compress_tail.launch((tail_count as u32, 1, 1), (256, 1, 1), &mut tail_args) }?;
            }
            return Ok(());
        }
        let mut args = [
            ptr(&mut pqk),
            ptr(&mut pw),
            ptr(&mut table),
            ptr(&mut staging),
            ptr(&mut ppos),
            num(&mut heads),
            num(&mut dim),
            num(&mut ratio),
            num(&mut rotary),
            num(&mut sec_h),
            num(&mut sec_w),
            real(&mut theta),
            real(&mut eps),
            ptr(&mut at),
            num(&mut n),
            ptr(&mut slab_blocks),
        ];
        // SAFETY: arguments match qsa_index_compress_mrope. `pos_thw` holds `(pos + batch) * 3`
        // u32s, checked in `step_inner`.
        unsafe { self.index_compress_mrope.launch((1, 1, 1), (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn score_index(
        &self,
        q_idx: Floats,
        cache: &Cache,
        scores: Floats,
        c: Config,
        pos: usize,
        batch: usize,
        blocks: usize,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let mut pq = q_idx.address();
        let mut table = cache.slab_table.handle;
        let mut pe4 = self.e4m3.handle;
        let mut ps = scores.address();
        let mut heads = c.indexer_heads as u32;
        let mut dim = c.indexer_head_dim as u32;
        let mut b = blocks as u64;
        let mut ratio = c.compress_ratio as u32;
        let mut scale = 1.0f32 / (c.indexer_head_dim as f32).sqrt();
        let mut at = pos as u64;
        let mut n = batch as u32;
        let mut slab_blocks = SLAB_BLOCKS as u64;
        let mut pdpos = d_pos;
        let mut args = [
            ptr(&mut pq),
            ptr(&mut table),
            ptr(&mut pe4),
            ptr(&mut ps),
            num(&mut heads),
            num(&mut dim),
            ptr(&mut b),
            num(&mut ratio),
            real(&mut scale),
            ptr(&mut at),
            num(&mut n),
            ptr(&mut slab_blocks),
            ptr(&mut pdpos),
        ];
        if batch >= 16 && blocks >= 16 && c.indexer_head_dim <= 128 && c.indexer_head_dim.is_multiple_of(16) {
            let grid_x = (blocks as u32).div_ceil(64);
            let grid_y = (batch as u32).div_ceil(64);
            // SAFETY: the arguments match qsa_index_scores_wide (identical signature to
            // qsa_index_scores). `indexer_head_dim` is a multiple of 16 at most 128, so every
            // slab block key is 16-byte aligned and fits in `k_sh[64][136]`; every read and
            // write is bounded by `batch` and `blocks`.
            return unsafe { self.index_scores_wide.launch((grid_x, grid_y, 1), (256, 1, 1), &mut args) };
        }
        let warps = 4u32;
        let grid_x = (blocks as u32).div_ceil(warps);
        // SAFETY: the arguments match qsa_index_scores(const float*, const unsigned long
        // long*, const float*, float*, unsigned x2, unsigned long long, unsigned, float,
        // unsigned long long, unsigned, unsigned long long, const unsigned long long*). One warp
        // per (token, block) reads heads * dim floats of the normalized query, dim FP8 bytes + 1
        // f32 scale of the block key, and writes one score, all bounded by blocks and batch.
        unsafe { self.index_scores.launch((grid_x, batch as u32, 1), (warps * 32, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn attend_kernel(
        &self,
        q: Floats,
        tokens: Floats,
        cache: &Cache,
        out: Floats,
        c: Config,
        list_len: usize,
        active_len: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let mut pq = q.address();
        let mut pt = tokens.address();
        let mut table = cache.table.handle;
        let mut po = out.address();
        let (mut heads, mut kv_heads, mut dim) = (c.heads as u32, c.kv_heads as u32, c.head_dim as u32);
        let mut page_tokens = PAGE_TOKENS as u64;
        let mut len = list_len as u32;
        let mut scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let mut args = [
            ptr(&mut pq),
            ptr(&mut pt),
            ptr(&mut table),
            ptr(&mut po),
            num(&mut heads),
            num(&mut kv_heads),
            num(&mut dim),
            ptr(&mut page_tokens),
            num(&mut len),
            real(&mut scale),
        ];
        if c.head_dim == 256 && c.heads == c.kv_heads * 8 && batch >= 4 && active_len >= 64 {
            // SAFETY: the arguments match qsa_attend_gqa8_tc (identical signature to qsa_attend).
            // Each 256-thread block covers all 8 query heads of one `(kv_head, token)` pair in
            // 32-token KV tiles and reads only valid page-table entries below `list_len`.
            unsafe { self.attend_gqa8_tc.launch((c.kv_heads as u32, batch as u32, 1), (256, 1, 1), &mut args) }
        } else if c.head_dim == 256 && c.heads == c.kv_heads * 8 && batch >= 4 {
            // SAFETY: the arguments match qsa_attend_gqa8 (identical signature to qsa_attend).
            // Each 256-thread block covers all 8 query heads of one `(kv_head, token)` pair and
            // reads only valid page-table entries for indices below `list_len`.
            unsafe { self.attend_gqa8.launch((c.kv_heads as u32, batch as u32, 1), (256, 1, 1), &mut args) }
        } else {
            // SAFETY: the arguments match qsa_attend(const float*, const unsigned int*, const
            // unsigned long long*, float*, unsigned x3, unsigned long long, unsigned, float). One
            // warp per (head, token) reads head_dim floats of the query and list_len indices, and
            // for each a key and a value of head_dim from a page the table names, writing
            // head_dim floats of `out`.
            unsafe { self.attend.launch((c.heads as u32, batch as u32, 1), (32, 1, 1), &mut args) }
        }
    }

    /// FlashDecoding split-K attention for small batches with long sparse token lists.
    #[allow(clippy::too_many_arguments)]
    fn attend_split_kernel(
        &self,
        q: Floats,
        tokens: Floats,
        cache: &Cache,
        partial_m: Floats,
        partial_l: Floats,
        partial_o: Floats,
        out: Floats,
        c: Config,
        list_len: usize,
        active_len: usize,
        splits: usize,
        batch: usize,
        d_pos: u64,
    ) -> Result<(), CudaError> {
        let mut pq = q.address();
        let mut pt = tokens.address();
        let mut table = cache.table.handle;
        let mut pm = partial_m.address();
        let mut pl = partial_l.address();
        let mut ppo = partial_o.address();
        let mut po = out.address();
        let (mut heads, mut kv_heads, mut dim) = (c.heads as u32, c.kv_heads as u32, c.head_dim as u32);
        let mut page_tokens = PAGE_TOKENS as u64;
        let mut len = list_len as u32;
        let mut act = active_len as u32;
        let mut sp = splits as u32;
        let mut scale = 1.0f32 / (c.head_dim as f32).sqrt();
        let mut pdpos = d_pos;
        let mut b_u = batch as u32;
        let mut split_args = [
            ptr(&mut pq),
            ptr(&mut pt),
            ptr(&mut table),
            ptr(&mut pm),
            ptr(&mut pl),
            ptr(&mut ppo),
            num(&mut heads),
            num(&mut kv_heads),
            num(&mut dim),
            ptr(&mut page_tokens),
            num(&mut len),
            num(&mut act),
            num(&mut sp),
            real(&mut scale),
            ptr(&mut pdpos),
            num(&mut b_u),
        ];
        // SAFETY: the arguments match qsa_attend_split(const float*, const unsigned int*, const
        // unsigned long long*, float*, float*, float*, unsigned x3, unsigned long long, unsigned x3,
        // float, const unsigned long long*, unsigned). Grid (heads, batch, splits) of 1 warp each
        // writes partial_m/l[batch*heads*splits] and partial_o[batch*heads*splits*dim], all sized
        // by the caller.
        unsafe {
            self.attend_split.launch((c.heads as u32, batch as u32, splits as u32), (32, 1, 1), &mut split_args)
        }?;

        let mut reduce_args =
            [ptr(&mut pm), ptr(&mut pl), ptr(&mut ppo), ptr(&mut po), num(&mut heads), num(&mut dim), num(&mut sp)];
        // SAFETY: the arguments match qsa_attend_reduce(const float*, const float*, const float*,
        // float*, unsigned x3). Grid (heads, batch, 1) of 1 warp each reduces `splits` partials
        // and writes `batch * heads * dim` floats to `out`.
        unsafe { self.attend_reduce.launch((c.heads as u32, batch as u32, 1), (32, 1, 1), &mut reduce_args) }
    }

    /// The indexer's block scores for the positions `pos..pos + batch`, from the hidden state:
    /// `[batch, (pos + batch) / compress_ratio]`. It projects, normalizes and scores exactly
    /// what `step` does before it selects, and reads the blocks already in `cache`. For a test
    /// or a debugger; the forward pass does this work once, inside `step`.
    pub fn index_scores(
        &self,
        hidden: Floats,
        w: &Weights,
        cache: &Cache,
        c: Config,
        pos: usize,
        batch: usize,
    ) -> Result<Vec<f32>, CudaError> {
        let what = "qsa::index_scores";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        w.checked(what, c)?;
        w.check_buffers(self.dev, what)?;
        if batch == 0 || batch > MAX_BATCH {
            return refuse(what, format!("{batch} positions; 1 to {MAX_BATCH}"));
        }
        let Some(end) = pos.checked_add(batch) else {
            return refuse(what, format!("{batch} positions at {pos}"));
        };
        if end > cache.written {
            return refuse(what, format!("positions {pos}..{end} over {} written", cache.written));
        }
        hidden.check(self.dev, what, batch * c.hidden)?;
        Floats::first(w.index_q_norm, c.indexer_head_dim).check(self.dev, what, c.indexer_head_dim)?;
        let blocks = end / c.compress_ratio;
        if blocks == 0 {
            return Ok(Vec::new());
        }
        let qk_width = (c.indexer_heads + 1) * c.indexer_head_dim;
        let idx_width = c.indexer_heads * c.indexer_head_dim;
        let mut scratch = Scratch::new(self.dev);
        let packed = *scratch.alloc(Bf16Tiles::packed_bytes(c.hidden, batch))?;
        let qk = *scratch.alloc(batch * qk_width * 4)?;
        let q_idx = *scratch.alloc(batch * idx_width * 4)?;
        let scores = *scratch.alloc(batch * blocks * 4)?;
        self.tiles.pack(hidden, c.hidden, batch, &packed)?;
        self.tiles.product(w.index_qk_proj, &packed, batch, Floats::first(&qk, batch * qk_width))?;
        self.normalize_index_q(
            Floats::first(&qk, batch * qk_width),
            Floats::first(w.index_q_norm, c.indexer_head_dim),
            Floats::first(&q_idx, batch * idx_width),
            c,
            pos,
            batch,
            0,
        )?;
        self.score_index(
            Floats::first(&q_idx, batch * idx_width),
            cache,
            Floats::first(&scores, batch * blocks),
            c,
            pos,
            batch,
            blocks,
            0,
        )?;
        let mut raw = vec![0u8; batch * blocks * 4];
        self.dev.download(&scores, &mut raw).map_err(|e| CudaError::Refused(e.to_string()))?;
        Ok(raw.as_chunks::<4>().0.iter().map(|chunk| f32::from_le_bytes(*chunk)).collect())
    }

    /// The keys and values written so far, widened to `f32`: `[tokens][kv_heads][head_dim]`.
    /// For a test or a debugger; a forward pass never reads the cache back.
    pub fn gathered_kv(&self, cache: &Cache, c: Config, tokens: usize) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
        let what = "qsa::gathered_kv";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        if tokens == 0 || tokens > cache.written {
            return refuse(what, format!("{tokens} tokens of {} written", cache.written));
        }
        let width = c.kv_heads * c.head_dim;
        let mut keys = vec![0.0f32; tokens * width];
        let mut values = vec![0.0f32; tokens * width];
        for (index, page) in cache.pages.iter().enumerate() {
            let first = index * PAGE_TOKENS;
            if first >= tokens {
                break;
            }
            let last = (first + PAGE_TOKENS).min(tokens);
            let mut raw = vec![0u8; 2 * width * PAGE_TOKENS * 2];
            self.dev.download(page, &mut raw).map_err(|e| CudaError::Refused(e.to_string()))?;
            let words = words_of(&raw);
            for token in first..last {
                let slot = token - first;
                for head in 0..c.kv_heads {
                    for d in 0..c.head_dim {
                        let at = (head * PAGE_TOKENS + slot) * c.head_dim + d;
                        keys[token * width + head * c.head_dim + d] = dluth_core::bf16_to_f32(words[at]);
                        values[token * width + head * c.head_dim + d] =
                            dluth_core::bf16_to_f32(words[at + width * PAGE_TOKENS]);
                    }
                }
            }
        }
        Ok((keys, values))
    }

    /// The compressed block keys written so far, widened to `f32`:
    /// `[blocks][indexer_head_dim]`. For a test or a debugger.
    pub fn gathered_block_keys(&self, cache: &Cache, c: Config, blocks: usize) -> Result<Vec<f32>, CudaError> {
        let what = "qsa::gathered_block_keys";
        checked(what, c)?;
        cache_for(what, cache, c)?;
        let done = cache.written / c.compress_ratio;
        if blocks == 0 || blocks > done {
            return refuse(what, format!("{blocks} blocks of {done} complete"));
        }
        let mut keys = vec![0.0f32; blocks * c.indexer_head_dim];
        let dim = c.indexer_head_dim;
        let codes_bytes = SLAB_BLOCKS * dim;
        for (index, slab) in cache.slabs.iter().enumerate() {
            let first = index * SLAB_BLOCKS;
            if first >= blocks {
                break;
            }
            let last = (first + SLAB_BLOCKS).min(blocks);
            let mut raw = vec![0u8; SLAB_BLOCKS * (dim + 4)];
            self.dev.download(slab, &mut raw).map_err(|e| CudaError::Refused(e.to_string()))?;
            for block in first..last {
                let within = block - first;
                let s_off = codes_bytes + within * 4;
                let scale = f32::from_le_bytes(raw[s_off..s_off + 4].try_into().expect("4 scale bytes"));
                for d in 0..dim {
                    keys[block * dim + d] = dluth_core::e4m3_to_f32(raw[within * dim + d]) * scale;
                }
            }
        }
        Ok(keys)
    }
}

impl Drop for Qsa<'_> {
    fn drop(&mut self) {
        let _ = self.dev.synchronize();
        let _ = self.dev.free(self.e4m3);
    }
}

/// The little-endian 16-bit words of a byte buffer.
fn words_of(raw: &[u8]) -> Vec<u16> {
    raw.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()
}

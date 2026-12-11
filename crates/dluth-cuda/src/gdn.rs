//! Gated DeltaNet on the device: the causal convolution over the q/k/v channels with its
//! rolling ring, the delta-rule state of one chunk, and the gated normalization. The
//! reference is `dluth_kernels::gdn`, which these entry points mirror operation for
//! operation.

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::module::{Kernel, Module};
use dluth_core::{Backend, Buffer};
use std::cell::RefCell;
use std::ffi::c_void;

pub use dluth_kernels::gdn::Dims;

/// Most consecutive positions one convolution or one recurrent launch takes. A caller with
/// a longer run splits it: the ring and the state are the same between launches.
pub const MAX_CHUNK: usize = 32;

/// Chunk size for parallel WY Gated DeltaNet prefill (`gdn_chunk_prep` / `gdn_chunk_state_and_out`).
pub const WY_CHUNK: usize = 64;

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

/// The rolling decode state on the device.
pub struct State {
    /// The convolution's ring, slot-major `[kernel - 1 + MAX_CHUNK, conv_dim]`.
    pub conv: Buffer,
    /// `[heads_v, k_dim, v_dim]`.
    pub recurrent: Buffer,
}

/// Compact per-position `(decay, kn, delta)` replay buffers packed inside one device allocation
/// so `Gdn::recurrent_verify_replay` can skip writing full state checkpoints and
/// `Gdn::recurrent_commit_replay` can advance `State::recurrent` by `keep` accepted tokens.
#[derive(Clone, Copy)]
pub struct VerifyReplay {
    pub buffer: Buffer,
    pub max_positions: usize,
    pub dims: Dims,
    decay_offset: usize,
    kn_offset: usize,
    delta_offset: usize,
    total_bytes: usize,
}

impl VerifyReplay {
    fn matches_dims(&self, d: Dims) -> bool {
        self.dims.hidden == d.hidden
            && self.dims.heads_k == d.heads_k
            && self.dims.heads_v == d.heads_v
            && self.dims.k_dim == d.k_dim
            && self.dims.v_dim == d.v_dim
            && self.dims.kernel == d.kernel
    }

    fn decay_addr(&self) -> u64 {
        self.buffer.handle + self.decay_offset as u64
    }

    fn kn_addr(&self) -> u64 {
        self.buffer.handle + self.kn_offset as u64
    }

    fn delta_addr(&self) -> u64 {
        self.buffer.handle + self.delta_offset as u64
    }
}

/// Reusable device workspace for `Gdn::recurrent_chunked` so prefill layers share one
/// allocation across the default stream without per-layer alloc/free/synchronize stalls.
struct ChunkScratch {
    bufs: [Buffer; 6],
    bytes: [usize; 6],
}

/// The Gated DeltaNet kernels of a loaded module.
pub struct Gdn<'m> {
    dev: &'m CudaDevice,
    conv: Kernel<'m>,
    conv_slots: Kernel<'m>,
    conv_strided: Kernel<'m>,
    conv_strided_k4_wide: Kernel<'m>,
    conv_ring_store: Kernel<'m>,
    split_in: Kernel<'m>,
    split_in_vec4: Kernel<'m>,
    recurrent: Kernel<'m>,
    recurrent_gated_norm: Kernel<'m>,
    recurrent_gated_norm_slots: Kernel<'m>,
    recurrent_verify_replay: Kernel<'m>,
    recurrent_commit_replay: Kernel<'m>,
    chunk_prep: Kernel<'m>,
    chunk_prep_tc: Kernel<'m>,
    chunk_state_out: Kernel<'m>,
    chunk_state_out_tc: Kernel<'m>,
    gated_norm: Kernel<'m>,
    chunk_scratch: RefCell<Option<ChunkScratch>>,
}

impl Drop for Gdn<'_> {
    fn drop(&mut self) {
        if let Some(scratch) = self.chunk_scratch.get_mut().take() {
            let _ = self.dev.synchronize();
            for buf in scratch.bufs {
                let _ = self.dev.free(buf);
            }
        }
    }
}

impl<'m> Gdn<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(Gdn {
            dev,
            conv: module.kernel("gdn_conv_step")?,
            conv_slots: module.kernel("gdn_conv_slots")?,
            conv_strided: module.kernel("gdn_conv_strided")?,
            conv_strided_k4_wide: module.kernel("gdn_conv_strided_k4_wide")?,
            conv_ring_store: module.kernel("gdn_conv_ring_store")?,
            split_in: module.kernel("gdn_split_in")?,
            split_in_vec4: module.kernel("gdn_split_in_vec4")?,
            recurrent: module.kernel("gdn_recurrent_step")?,
            recurrent_gated_norm: module.kernel("gdn_recurrent_gated_norm")?,
            recurrent_gated_norm_slots: module.kernel("gdn_recurrent_gated_norm_slots")?,
            recurrent_verify_replay: module.kernel("gdn_recurrent_verify_replay")?,
            recurrent_commit_replay: module.kernel("gdn_recurrent_commit_replay")?,
            chunk_prep: module.kernel("gdn_chunk_prep")?,
            chunk_prep_tc: module.kernel("gdn_chunk_prep_tc")?,
            chunk_state_out: module.kernel("gdn_chunk_state_and_out")?,
            chunk_state_out_tc: module.kernel("gdn_chunk_state_and_out_tc")?,
            gated_norm: module.kernel("gdn_gated_norm")?,
            chunk_scratch: RefCell::new(None),
        })
    }

    fn ensure_chunk_scratch(&self, sizes: [usize; 6]) -> Result<[Buffer; 6], CudaError> {
        let mut slot = self.chunk_scratch.borrow_mut();
        let fits = slot.as_ref().is_some_and(|s| s.bytes.iter().zip(sizes.iter()).all(|(&have, &need)| have >= need));
        if !fits {
            if let Some(old) = slot.take() {
                let _ = self.dev.synchronize();
                for buf in old.bufs {
                    let _ = self.dev.free(buf);
                }
            }
            let allocated: Vec<Result<Buffer, CudaError>> = sizes
                .iter()
                .map(|&bytes| self.dev.alloc(bytes).map_err(|e| CudaError::Device(e.to_string())))
                .collect();
            if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
                let why = e.to_string();
                for buf in allocated.into_iter().flatten() {
                    let _ = self.dev.free(buf);
                }
                return Err(CudaError::Device(why));
            }
            let bufs: Vec<Buffer> = allocated.into_iter().map(|r| r.expect("checked")).collect();
            *slot = Some(ChunkScratch { bufs: [bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5]], bytes: sizes });
        }
        Ok(slot.as_ref().expect("populated").bufs)
    }

    /// The ring has `kernel - 1 + MAX_CHUNK` slots, the same count whatever the chunk size:
    /// the tokens before a chunk plus room for a whole one. A kernel of one would leave no
    /// slots at all, and a fixed count keeps a chunk and a sequence of single steps on the
    /// same layout.
    fn slots(d: Dims) -> usize {
        d.kernel - 1 + MAX_CHUNK
    }

    /// Refuses a `Dims` the kernels cannot take: a zero dimension, value heads that do not
    /// divide into key heads, or a state wider than one thread's register tile.
    fn checked_dims(what: &str, d: Dims) -> Result<(), CudaError> {
        if d.kernel == 0
            || d.heads_k == 0
            || d.heads_v == 0
            || d.k_dim == 0
            || d.v_dim == 0
            || d.k_dim > 128
            || d.v_dim > 128
            || !d.heads_v.is_multiple_of(d.heads_k)
        {
            return refuse(
                what,
                format!(
                    "{} key and {} value heads of {} by {}, kernel {}",
                    d.heads_k, d.heads_v, d.k_dim, d.v_dim, d.kernel
                ),
            );
        }
        Ok(())
    }

    /// Zeroed state buffers for a fresh sequence.
    pub fn zeros(&self, d: Dims) -> Result<State, CudaError> {
        Self::checked_dims("gdn::zeros", d)?;
        let allocated = [
            self.dev.alloc(d.conv_dim() * Self::slots(d) * 4).map_err(|e| CudaError::Refused(e.to_string())),
            self.dev.alloc(d.heads_v * d.k_dim * d.v_dim * 4).map_err(|e| CudaError::Refused(e.to_string())),
        ];
        if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
            let why = e.to_string();
            for buffer in allocated.into_iter().flatten() {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(why));
        }
        let [conv, recurrent] = allocated.map(|r| r.expect("checked above"));
        let state = State { conv, recurrent };
        if let Err(e) = self.reset(&state, d) {
            let _ = self.dev.free(state.conv);
            let _ = self.dev.free(state.recurrent);
            return Err(e);
        }
        Ok(state)
    }

    /// Puts a state back to its value at the start of a sequence.
    pub fn reset(&self, state: &State, d: Dims) -> Result<(), CudaError> {
        let what = "gdn::reset";
        Self::checked_dims(what, d)?;
        let conv = Floats::first(&state.conv, d.conv_dim() * Self::slots(d));
        conv.check(self.dev, what, d.conv_dim() * Self::slots(d))?;
        let recurrent = Floats::first(&state.recurrent, d.heads_v * d.k_dim * d.v_dim);
        recurrent.check(self.dev, what, d.heads_v * d.k_dim * d.v_dim)?;
        let zeros = |bytes: usize| vec![0u8; bytes];
        self.dev
            .upload(&state.conv, &zeros(d.conv_dim() * Self::slots(d) * 4))
            .map_err(|e| CudaError::Refused(e.to_string()))?;
        self.dev
            .upload(&state.recurrent, &zeros(d.heads_v * d.k_dim * d.v_dim * 4))
            .map_err(|e| CudaError::Refused(e.to_string()))
    }

    /// Frees a state's buffers.
    pub fn free(&self, state: State) -> Result<(), CudaError> {
        let conv = self.dev.free(state.conv).map_err(|e| CudaError::Refused(e.to_string()));
        let recurrent = self.dev.free(state.recurrent).map_err(|e| CudaError::Refused(e.to_string()));
        conv?;
        recurrent
    }

    /// Saves a layer's conv1d ring and recurrent state bytes for a turn-boundary snapshot.
    pub fn snapshot(&self, state: &State, d: Dims) -> Result<(Vec<u8>, Vec<u8>), CudaError> {
        let what = "gdn::snapshot";
        Self::checked_dims(what, d)?;
        let conv_bytes = d.conv_dim() * Self::slots(d) * 4;
        let rec_bytes = d.heads_v * d.k_dim * d.v_dim * 4;
        self.dev.synchronize().map_err(|e| CudaError::Device(e.to_string()))?;
        let mut conv = vec![0u8; conv_bytes];
        let mut rec = vec![0u8; rec_bytes];
        self.dev.download(&state.conv, &mut conv).map_err(|e| CudaError::Device(e.to_string()))?;
        self.dev.download(&state.recurrent, &mut rec).map_err(|e| CudaError::Device(e.to_string()))?;
        Ok((conv, rec))
    }

    /// Restores a layer's conv1d ring and recurrent state from a saved snapshot.
    pub fn restore(&self, state: &State, d: Dims, conv: &[u8], rec: &[u8]) -> Result<(), CudaError> {
        let what = "gdn::restore";
        Self::checked_dims(what, d)?;
        let conv_bytes = d.conv_dim() * Self::slots(d) * 4;
        let rec_bytes = d.heads_v * d.k_dim * d.v_dim * 4;
        if conv.len() != conv_bytes || rec.len() != rec_bytes {
            return refuse(
                what,
                format!("snapshot sizes ({}, {}) do not match ({conv_bytes}, {rec_bytes})", conv.len(), rec.len()),
            );
        }
        self.dev.upload(&state.conv, conv).map_err(|e| CudaError::Device(e.to_string()))?;
        self.dev.upload(&state.recurrent, rec).map_err(|e| CudaError::Device(e.to_string()))
    }

    /// Runs causal convolution over an arbitrary `batch >= 1` in a single launch via
    /// `gdn_conv_strided` (writing only the trailing `min(batch, slots)` positions to the ring).
    #[allow(clippy::too_many_arguments)]
    pub fn conv_long(
        &self,
        state: &State,
        x: Floats,
        weight: Floats,
        out: Floats,
        d: Dims,
        pos: u64,
        batch: usize,
    ) -> Result<(), CudaError> {
        if batch == 0 {
            return refuse("gdn::conv_long", "0 positions".into());
        }
        self.conv_strided(state, x, d.conv_dim(), weight, out, d, pos, batch, None)
    }

    /// Splits a fused `[batch, conv_dim + value_dim + 2 * heads_v]` input projection into its
    /// four contiguous buffers so prefill runs one `Bf16Tiles` launch instead of four.
    #[allow(clippy::too_many_arguments)]
    pub fn split_in(
        &self,
        fused: Floats,
        qkv: Floats,
        z: Floats,
        b_out: Floats,
        a_out: Floats,
        d: Dims,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "gdn_split_in";
        Self::checked_dims(what, d)?;
        if batch == 0 {
            return refuse(what, "0 positions".into());
        }
        let (conv_dim, value_dim, hv) = (d.conv_dim(), d.value_dim(), d.heads_v);
        let stride = conv_dim + value_dim + 2 * hv;
        fused.check(self.dev, what, batch * stride)?;
        qkv.check(self.dev, what, batch * conv_dim)?;
        z.check(self.dev, what, batch * value_dim)?;
        b_out.check(self.dev, what, batch * hv)?;
        a_out.check(self.dev, what, batch * hv)?;
        let (mut pf, mut pqkv, mut pz, mut pb, mut pa) =
            (fused.address(), qkv.address(), z.address(), b_out.address(), a_out.address());
        let (mut b_u, mut cd_u, mut vd_u, mut hv_u) = (batch as u32, conv_dim as u32, value_dim as u32, hv as u32);
        let mut args = [
            ptr(&mut pf),
            ptr(&mut pqkv),
            ptr(&mut pz),
            ptr(&mut pb),
            ptr(&mut pa),
            num(&mut b_u),
            num(&mut cd_u),
            num(&mut vd_u),
            num(&mut hv_u),
        ];
        if batch < (1 << 16)
            && conv_dim.is_multiple_of(4)
            && value_dim.is_multiple_of(4)
            && hv.is_multiple_of(4)
            && pf.is_multiple_of(16)
            && pqkv.is_multiple_of(16)
            && pz.is_multiple_of(16)
            && pb.is_multiple_of(16)
            && pa.is_multiple_of(16)
        {
            let grid_x = ((stride / 4) as u32).div_ceil(256);
            // SAFETY: arguments match gdn_split_in_vec4(const float*, float* x4, unsigned x4);
            // all five extents, multiples of 4, and 16-byte alignments were verified above.
            unsafe { self.split_in_vec4.launch((grid_x, batch as u32, 1), (256, 1, 1), &mut args) }
        } else {
            let total = (batch * stride) as u64;
            // SAFETY: arguments match gdn_split_in(const float*, float* x4, unsigned x4); all
            // five buffer extents were checked above.
            unsafe { self.split_in.launch((total.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut args) }
        }
    }

    /// The convolution and SiLU for `batch` consecutive positions, the first at `pos`, with
    /// the ring holding the tokens before them: `out[b][c]` receives one value per channel.
    ///
    /// `pos` is the absolute position of the first token of the batch in the sequence, and it
    /// must advance by exactly `batch` on every call that shares this `State`; a first call
    /// after `reset` uses 0. The ring is indexed by `pos`, so a mismatch reads the wrong
    /// history with no error.
    #[allow(clippy::too_many_arguments)]
    pub fn conv(
        &self,
        state: &State,
        x: Floats,
        weight: Floats,
        out: Floats,
        d: Dims,
        pos: u64,
        batch: usize,
    ) -> Result<(), CudaError> {
        self.conv_inner(state, x, weight, out, d, pos, batch, None, 0)
    }

    /// Like `conv`, reading the starting position from an 8-byte device `u64` (`*d_pos + offset`)
    /// so the launch can be captured into a CUDA graph and replayed across positions.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_dpos(
        &self,
        state: &State,
        x: Floats,
        weight: Floats,
        out: Floats,
        d: Dims,
        d_pos: &Buffer,
        pos_offset: u32,
        batch: usize,
    ) -> Result<(), CudaError> {
        self.conv_inner(state, x, weight, out, d, 0, batch, Some(d_pos), pos_offset)
    }

    /// Causal convolution and SiLU for `batch` tokens whose `channels` inputs sit at stride
    /// `x_stride` in `x` (e.g. a fused `[qkv, z, b, a]` projection buffer). Runs the whole batch
    /// in a single launch; `state.conv`'s `kernel - 1 + MAX_CHUNK` ring never overwrites the
    /// pre-batch history slots while `batch <= MAX_CHUNK`.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_strided(
        &self,
        state: &State,
        x: Floats,
        x_stride: usize,
        weight: Floats,
        out: Floats,
        d: Dims,
        pos: u64,
        batch: usize,
        d_pos: Option<&Buffer>,
    ) -> Result<(), CudaError> {
        let what = "gdn_conv_strided";
        Self::checked_dims(what, d)?;
        let channels = d.conv_dim();
        if batch == 0 {
            return refuse(what, format!("{} channels for {batch} positions", channels));
        }
        if x_stride < channels {
            return refuse(what, format!("x_stride {x_stride} < channels {channels}"));
        }
        let x_span = (batch - 1) * x_stride + channels;
        x.check(self.dev, what, x_span)?;
        weight.check(self.dev, what, channels * d.kernel)?;
        out.check(self.dev, what, batch * channels)?;
        if x.overlaps(&out) || weight.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let ring = Floats::first(&state.conv, channels * Self::slots(d));
        ring.check(self.dev, what, channels * Self::slots(d))?;
        if ring.overlaps(&x) || ring.overlaps(&weight) || ring.overlaps(&out) {
            return refuse(what, "the ring overlaps an input or the output".into());
        }
        let mut pdpos = match d_pos {
            Some(buf) => {
                let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
                if have < 8 {
                    return refuse(what, format!("d_pos buffer has {have} bytes, need 8"));
                }
                buf.handle
            }
            None => 0u64,
        };
        let (mut px, mut pr, mut pw, mut po) = (x.address(), ring.address(), weight.address(), out.address());
        let (mut c, mut xs, mut n, mut p, mut b, mut s) =
            (channels as u32, x_stride as u32, d.kernel as u32, pos, batch as u32, Self::slots(d) as u32);
        if d_pos.is_none() && d.kernel == 4 && batch > 128 && batch.div_ceil(128) < (1 << 16) {
            let grid_x = (channels as u32).div_ceil(256);
            let grid_y = batch.div_ceil(128) as u32;
            let mut wide_args = [
                ptr(&mut px),
                ptr(&mut pr),
                ptr(&mut pw),
                ptr(&mut po),
                num(&mut c),
                num(&mut xs),
                ptr(&mut p),
                num(&mut b),
                num(&mut s),
            ];
            // SAFETY: arguments match gdn_conv_strided_k4_wide(const float*, const float*,
            // const float*, float*, unsigned, unsigned, unsigned long long, unsigned, unsigned).
            // All buffer extents and non-overlap were checked above, and `ring` is read-only here.
            unsafe { self.conv_strided_k4_wide.launch((grid_x, grid_y, 1), (256, 1, 1), &mut wide_args)? };
            let mut store_args =
                [ptr(&mut px), ptr(&mut pr), num(&mut c), num(&mut xs), ptr(&mut p), num(&mut b), num(&mut s)];
            // SAFETY: arguments match gdn_conv_ring_store(const float*, float*, unsigned,
            // unsigned, unsigned long long, unsigned, unsigned); runs after the wide conv launch
            // on the same stream so `ring` writes cannot race with `ring` reads.
            return unsafe { self.conv_ring_store.launch((grid_x, 1, 1), (256, 1, 1), &mut store_args) };
        }
        let mut args = [
            ptr(&mut px),
            ptr(&mut pr),
            ptr(&mut pw),
            ptr(&mut po),
            num(&mut c),
            num(&mut xs),
            num(&mut n),
            ptr(&mut p),
            num(&mut b),
            num(&mut s),
            ptr(&mut pdpos),
        ];
        // SAFETY: arguments match gdn_conv_strided(const float*, float*, const float*, float*,
        // unsigned, unsigned, unsigned, unsigned long long, unsigned, unsigned,
        // const unsigned long long*). Every buffer extent and non-overlap invariant was checked
        // above.
        unsafe { self.conv_strided.launch(((channels as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
    }

    #[allow(clippy::too_many_arguments)]
    fn conv_inner(
        &self,
        state: &State,
        x: Floats,
        weight: Floats,
        out: Floats,
        d: Dims,
        pos: u64,
        batch: usize,
        d_pos: Option<&Buffer>,
        pos_offset: u32,
    ) -> Result<(), CudaError> {
        let what = "gdn_conv_step";
        Self::checked_dims(what, d)?;
        let channels = d.conv_dim();
        if batch == 0 || batch > MAX_CHUNK {
            return refuse(what, format!("{} channels for {batch} positions", channels));
        }
        x.check(self.dev, what, batch * channels)?;
        weight.check(self.dev, what, channels * d.kernel)?;
        out.check(self.dev, what, batch * channels)?;
        if x.overlaps(&out) || weight.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let ring = Floats::first(&state.conv, channels * Self::slots(d));
        ring.check(self.dev, what, channels * Self::slots(d))?;
        if ring.overlaps(&x) || ring.overlaps(&weight) || ring.overlaps(&out) {
            return refuse(what, "the ring overlaps an input or the output".into());
        }
        let mut pdpos = match d_pos {
            Some(buf) => {
                let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
                if have < 8 {
                    return refuse(what, format!("d_pos buffer has {have} bytes, need 8"));
                }
                buf.handle
            }
            None => 0u64,
        };
        let (mut px, mut pr, mut pw, mut po) = (x.address(), ring.address(), weight.address(), out.address());
        let (mut c, mut n, mut p, mut b, mut s, mut off) =
            (channels as u32, d.kernel as u32, pos, batch as u32, Self::slots(d) as u32, pos_offset);
        let mut args = [
            ptr(&mut px),
            ptr(&mut pr),
            ptr(&mut pw),
            ptr(&mut po),
            num(&mut c),
            num(&mut n),
            ptr(&mut p),
            num(&mut b),
            num(&mut s),
            ptr(&mut pdpos),
            num(&mut off),
        ];
        // SAFETY: the arguments match gdn_conv_step(const float*, float*, const float*,
        // float*, unsigned, unsigned, unsigned long long, unsigned, unsigned,
        // const unsigned long long*, unsigned). One thread per channel reads `kernel` floats of
        // its weights and batch * channels floats of `x`, reads the ring (checked to hold
        // channels * slots floats) and writes batch * channels floats of `out` and of the ring,
        // all checked. When `pdpos != 0`, it points to a verified 8-byte live device buffer.
        unsafe { self.conv.launch(((channels as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
    }

    /// The delta-rule state stepped through `mixed.len / conv_dim` positions, in one launch,
    /// and the state read along q for each of them.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent(
        &self,
        state: &State,
        mixed: Floats,
        a: Floats,
        b: Floats,
        a_log: Floats,
        dt_bias: Floats,
        out: Floats,
        d: Dims,
    ) -> Result<(), CudaError> {
        let what = "gdn_recurrent_step";
        Self::checked_dims(what, d)?;
        let channels = d.conv_dim();
        let value_dim = d.value_dim();
        if mixed.len == 0 || !mixed.len.is_multiple_of(channels) {
            return refuse(what, format!("{} floats for channels of {channels}", mixed.len));
        }
        let positions = mixed.len / channels;
        if positions > MAX_CHUNK {
            return refuse(what, format!("{positions} positions; at most {MAX_CHUNK}"));
        }
        mixed.check(self.dev, what, positions * channels)?;
        out.check(self.dev, what, positions * value_dim)?;
        a.check(self.dev, what, positions * d.heads_v)?;
        b.check(self.dev, what, positions * d.heads_v)?;
        a_log.check(self.dev, what, d.heads_v)?;
        dt_bias.check(self.dev, what, d.heads_v)?;
        if mixed.overlaps(&out)
            || a.overlaps(&out)
            || b.overlaps(&out)
            || a_log.overlaps(&out)
            || dt_bias.overlaps(&out)
        {
            return refuse(what, "the output overlaps an input".into());
        }
        let recurrent = Floats::first(&state.recurrent, d.heads_v * d.k_dim * d.v_dim);
        recurrent.check(self.dev, what, d.heads_v * d.k_dim * d.v_dim)?;
        if recurrent.overlaps(&mixed)
            || recurrent.overlaps(&a)
            || recurrent.overlaps(&b)
            || recurrent.overlaps(&a_log)
            || recurrent.overlaps(&dt_bias)
            || recurrent.overlaps(&out)
        {
            return refuse(what, "the state overlaps an input or the output".into());
        }
        let (mut pm, mut pa, mut pb, mut pl, mut pd) =
            (mixed.address(), a.address(), b.address(), a_log.address(), dt_bias.address());
        let (mut ps, mut po) = (recurrent.address(), out.address());
        let (mut hk, mut hv, mut kd, mut vd, mut cd, mut n) =
            (d.heads_k as u32, d.heads_v as u32, d.k_dim as u32, d.v_dim as u32, channels as u32, positions as u32);
        let mut args = [
            ptr(&mut pm),
            ptr(&mut pa),
            ptr(&mut pb),
            ptr(&mut pl),
            ptr(&mut pd),
            ptr(&mut ps),
            ptr(&mut po),
            num(&mut hk),
            num(&mut hv),
            num(&mut kd),
            num(&mut vd),
            num(&mut cd),
            num(&mut n),
        ];
        // SAFETY: the arguments match gdn_recurrent_step(const float* x5, float*, float*,
        // unsigned x6). One block of 256 threads per value head reads positions * conv_dim
        // floats of `mixed`, positions * heads_v of `a` and `b`, heads_v of `a_log` and
        // `dt_bias`, and heads_v * k_dim * v_dim floats of the state, and writes positions *
        // value_dim floats of `out`. All checked; k_dim and v_dim are at most 128, which is
        // the block's register tile.
        unsafe { self.recurrent.launch((d.heads_v as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Fused delta-rule step + per-head gated RMS norm over `positions` (`1..=5`), with optional
    /// intermediate recurrent-state checkpoints (`ckpts.len() <= 4`) written directly from
    /// registers after each non-final position. `a`, `b`, and `z` may be strided views into a
    /// fused input projection buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_gated_norm(
        &self,
        state: &State,
        mixed: Floats,
        a: Floats,
        b: Floats,
        z: Floats,
        ab_stride: usize,
        z_stride: usize,
        a_log: Floats,
        dt_bias: Floats,
        norm_w: Floats,
        ckpts: &[Buffer],
        out: Floats,
        d: Dims,
        eps: f32,
    ) -> Result<(), CudaError> {
        let what = "gdn_recurrent_gated_norm";
        Self::checked_dims(what, d)?;
        let channels = d.conv_dim();
        let value_dim = d.value_dim();
        if mixed.len == 0 || !mixed.len.is_multiple_of(channels) {
            return refuse(what, format!("{} floats for channels of {channels}", mixed.len));
        }
        let positions = mixed.len / channels;
        if positions == 0 || positions > MAX_CHUNK {
            return refuse(what, format!("{positions} positions; at most {MAX_CHUNK}"));
        }
        if ckpts.len() > 8 || (positions > 1 && !ckpts.is_empty() && positions - 1 > 8) {
            return refuse(what, format!("{} checkpoints for {positions} positions (max 8)", ckpts.len()));
        }
        if ab_stride < d.heads_v || z_stride < value_dim || eps < 0.0 || !eps.is_finite() {
            return refuse(what, format!("strides ({ab_stride}, {z_stride}), eps {eps}"));
        }
        mixed.check(self.dev, what, positions * channels)?;
        out.check(self.dev, what, positions * value_dim)?;
        let ab_span = (positions - 1) * ab_stride + d.heads_v;
        let z_span = (positions - 1) * z_stride + value_dim;
        a.check(self.dev, what, ab_span)?;
        b.check(self.dev, what, ab_span)?;
        z.check(self.dev, what, z_span)?;
        a_log.check(self.dev, what, d.heads_v)?;
        dt_bias.check(self.dev, what, d.heads_v)?;
        norm_w.check(self.dev, what, d.v_dim)?;
        let state_elems = d.heads_v * d.k_dim * d.v_dim;
        let recurrent = Floats::first(&state.recurrent, state_elems);
        recurrent.check(self.dev, what, state_elems)?;
        if mixed.overlaps(&out)
            || a.overlaps(&out)
            || b.overlaps(&out)
            || z.overlaps(&out)
            || recurrent.overlaps(&out)
            || recurrent.overlaps(&mixed)
        {
            return refuse(what, "the output or state overlaps an input".into());
        }
        let mut ckpt_addrs = [0u64; 8];
        for (i, buf) in ckpts.iter().enumerate() {
            let cf = Floats::first(buf, state_elems);
            cf.check(self.dev, what, state_elems)?;
            if cf.overlaps(&recurrent) || cf.overlaps(&out) {
                return refuse(what, "a checkpoint overlaps the live state or output".into());
            }
            ckpt_addrs[i] = buf.handle;
        }
        let (mut pm, mut pa, mut pb, mut pz) = (mixed.address(), a.address(), b.address(), z.address());
        let (mut pl, mut pd, mut pnw) = (a_log.address(), dt_bias.address(), norm_w.address());
        let (mut ps, mut po) = (recurrent.address(), out.address());
        let [mut c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, mut c7] = ckpt_addrs;
        let (mut hk, mut hv, mut kd, mut vd, mut cd) =
            (d.heads_k as u32, d.heads_v as u32, d.k_dim as u32, d.v_dim as u32, channels as u32);
        let (mut abs, mut zs, mut n, mut e) = (ab_stride as u32, z_stride as u32, positions as u32, eps);
        let mut args = [
            ptr(&mut pm),
            ptr(&mut pa),
            ptr(&mut pb),
            ptr(&mut pz),
            ptr(&mut pl),
            ptr(&mut pd),
            ptr(&mut pnw),
            ptr(&mut ps),
            ptr(&mut c0),
            ptr(&mut c1),
            ptr(&mut c2),
            ptr(&mut c3),
            ptr(&mut c4),
            ptr(&mut c5),
            ptr(&mut c6),
            ptr(&mut c7),
            ptr(&mut po),
            num(&mut hk),
            num(&mut hv),
            num(&mut kd),
            num(&mut vd),
            num(&mut cd),
            num(&mut abs),
            num(&mut zs),
            num(&mut n),
            real(&mut e),
        ];
        // SAFETY: arguments match gdn_recurrent_gated_norm(...). Every input, output, live state,
        // and non-null checkpoint buffer was verified above; k_dim and v_dim are at most 128.
        unsafe { self.recurrent_gated_norm.launch((d.heads_v as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Multi-slot causal convolution and SiLU across `batch` independent sequence slots in one
    /// launch. `ring_ptrs` and `d_pos` hold `batch` `u64` device addresses and sequence positions.
    #[allow(clippy::too_many_arguments)]
    pub fn conv_slots(
        &self,
        ring_ptrs: &Buffer,
        d_pos: &Buffer,
        x: Floats,
        x_stride: usize,
        weight: Floats,
        out: Floats,
        d: Dims,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "gdn_conv_slots";
        Self::checked_dims(what, d)?;
        if batch == 0 || x_stride < d.conv_dim() {
            return refuse(what, format!("batch {batch} with stride {x_stride} < {}", d.conv_dim()));
        }
        let channels = d.conv_dim();
        let x_span = (batch - 1) * x_stride + channels;
        x.check(self.dev, what, x_span)?;
        weight.check(self.dev, what, channels * d.kernel)?;
        out.check(self.dev, what, batch * channels)?;
        for (name, buf) in [("ring_ptrs", ring_ptrs), ("d_pos", d_pos)] {
            let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
            if have < batch * 8 {
                return refuse(what, format!("{name} has {have} bytes for {batch} slots"));
            }
        }
        let mut px = x.address();
        let mut prings = ring_ptrs.handle;
        let mut pw = weight.address();
        let mut po = out.address();
        let mut ch = channels as u32;
        let mut stride = x_stride as u32;
        let mut k = d.kernel as u32;
        let mut slots = Self::slots(d) as u32;
        let mut ppos = d_pos.handle;
        let mut b = batch as u32;
        let mut args = [
            ptr(&mut px),
            ptr(&mut prings),
            ptr(&mut pw),
            ptr(&mut po),
            num(&mut ch),
            num(&mut stride),
            num(&mut k),
            num(&mut slots),
            ptr(&mut ppos),
            num(&mut b),
        ];
        let blocks_x = (channels as u32).div_ceil(256);
        // SAFETY: arguments match gdn_conv_slots(const float*, const unsigned long long*,
        // const float*, float*, unsigned x4, const unsigned long long*, unsigned). Every
        // buffer bound and pointer table length is checked above; caller guarantees each
        // `ring_ptrs[s]` points to a valid `State::conv` buffer.
        unsafe { self.conv_slots.launch((blocks_x, batch as u32, 1), (256, 1, 1), &mut args) }
    }

    /// Multi-slot fused delta-rule step + per-head gated RMS norm across `batch` independent
    /// sequence slots in one launch. `state_ptrs` holds `batch` `u64` device addresses of
    /// `State::recurrent` buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_gated_norm_slots(
        &self,
        state_ptrs: &Buffer,
        mixed: Floats,
        a: Floats,
        b: Floats,
        z: Floats,
        ab_stride: usize,
        z_stride: usize,
        a_log: Floats,
        dt_bias: Floats,
        norm_w: Floats,
        out: Floats,
        d: Dims,
        batch: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let what = "gdn_recurrent_gated_norm_slots";
        Self::checked_dims(what, d)?;
        let channels = d.conv_dim();
        let value_dim = d.value_dim();
        if batch == 0 || ab_stride < d.heads_v || z_stride < value_dim || eps < 0.0 || !eps.is_finite() {
            return refuse(what, format!("batch {batch}, strides ({ab_stride}, {z_stride}), eps {eps}"));
        }
        mixed.check(self.dev, what, batch * channels)?;
        out.check(self.dev, what, batch * value_dim)?;
        let ab_span = (batch - 1) * ab_stride + d.heads_v;
        let z_span = (batch - 1) * z_stride + value_dim;
        a.check(self.dev, what, ab_span)?;
        b.check(self.dev, what, ab_span)?;
        z.check(self.dev, what, z_span)?;
        a_log.check(self.dev, what, d.heads_v)?;
        dt_bias.check(self.dev, what, d.heads_v)?;
        norm_w.check(self.dev, what, d.v_dim)?;
        let have = self.dev.size_of(state_ptrs).map_err(|e| CudaError::Refused(e.to_string()))?;
        if have < batch * 8 {
            return refuse(what, format!("state_ptrs has {have} bytes for {batch} slots"));
        }
        let mut pm = mixed.address();
        let mut pa = a.address();
        let mut pb = b.address();
        let mut pz = z.address();
        let mut pal = a_log.address();
        let mut pdb = dt_bias.address();
        let mut pnw = norm_w.address();
        let mut pst = state_ptrs.handle;
        let mut po = out.address();
        let (mut hk, mut hv) = (d.heads_k as u32, d.heads_v as u32);
        let (mut kd, mut vd, mut cd) = (d.k_dim as u32, d.v_dim as u32, channels as u32);
        let (mut abs, mut zs, mut n, mut e) = (ab_stride as u32, z_stride as u32, batch as u32, eps);
        let mut args = [
            ptr(&mut pm),
            ptr(&mut pa),
            ptr(&mut pb),
            ptr(&mut pz),
            ptr(&mut pal),
            ptr(&mut pdb),
            ptr(&mut pnw),
            ptr(&mut pst),
            ptr(&mut po),
            num(&mut hk),
            num(&mut hv),
            num(&mut kd),
            num(&mut vd),
            num(&mut cd),
            num(&mut abs),
            num(&mut zs),
            num(&mut n),
            real(&mut e),
        ];
        // SAFETY: arguments match gdn_recurrent_gated_norm_slots(...). Every input, output, and
        // pointer-table length is checked above; caller guarantees each `state_ptrs[s]` points
        // to a valid `State::recurrent` buffer of `[heads_v, k_dim, v_dim]` floats.
        unsafe { self.recurrent_gated_norm_slots.launch((d.heads_v as u32, batch as u32, 1), (256, 1, 1), &mut args) }
    }

    /// Allocates a packed device replay buffer sized for up to `max_positions` speculative verify
    /// steps of a GDN layer with dimensions `d`.
    pub fn alloc_verify_replay(&self, d: Dims, max_positions: usize) -> Result<VerifyReplay, CudaError> {
        let what = "gdn::alloc_verify_replay";
        Self::checked_dims(what, d)?;
        if max_positions == 0 || max_positions > MAX_CHUNK {
            return refuse(what, format!("{max_positions} max_positions outside 1..={MAX_CHUNK}"));
        }
        let decay_bytes = max_positions * d.heads_v * 4;
        let kn_offset = decay_bytes.next_multiple_of(16);
        let kn_bytes = max_positions * d.heads_v * d.k_dim * 4;
        let delta_offset = (kn_offset + kn_bytes).next_multiple_of(16);
        let delta_bytes = max_positions * d.heads_v * d.v_dim * 4;
        let total_bytes = (delta_offset + delta_bytes).max(16);
        let buffer = self.dev.alloc(total_bytes).map_err(|e| CudaError::Device(e.to_string()))?;
        Ok(VerifyReplay { buffer, max_positions, dims: d, decay_offset: 0, kn_offset, delta_offset, total_bytes })
    }

    /// Frees a `VerifyReplay` buffer created by `alloc_verify_replay`.
    pub fn free_verify_replay(&self, replay: VerifyReplay) -> Result<(), CudaError> {
        self.dev.free(replay.buffer).map_err(|e| CudaError::Refused(e.to_string()))
    }

    /// Verify-only delta-rule step + per-head gated RMS norm over `positions` (`1..=MAX_CHUNK`).
    /// Leaves `state.recurrent` untouched at the pre-verify state and writes compact `(decay, kn,
    /// delta)` records into `replay` so `recurrent_commit_replay` can advance `state.recurrent`
    /// by the accepted token count without writing full intermediate state checkpoints.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_verify_replay(
        &self,
        state: &State,
        mixed: Floats,
        a: Floats,
        b: Floats,
        z: Floats,
        ab_stride: usize,
        z_stride: usize,
        a_log: Floats,
        dt_bias: Floats,
        norm_w: Floats,
        replay: &VerifyReplay,
        out: Floats,
        d: Dims,
        eps: f32,
    ) -> Result<(), CudaError> {
        let what = "gdn_recurrent_verify_replay";
        Self::checked_dims(what, d)?;
        let channels = d.conv_dim();
        let value_dim = d.value_dim();
        if mixed.len == 0 || !mixed.len.is_multiple_of(channels) {
            return refuse(what, format!("{} floats for channels of {channels}", mixed.len));
        }
        let positions = mixed.len / channels;
        if positions == 0 || positions > replay.max_positions {
            return refuse(what, format!("{positions} positions; replay holds at most {}", replay.max_positions));
        }
        if !replay.matches_dims(d) {
            return refuse(what, "replay buffer dims do not match layer dims".into());
        }
        if ab_stride < d.heads_v || z_stride < value_dim || eps < 0.0 || !eps.is_finite() {
            return refuse(what, format!("strides ({ab_stride}, {z_stride}), eps {eps}"));
        }
        mixed.check(self.dev, what, positions * channels)?;
        out.check(self.dev, what, positions * value_dim)?;
        let ab_span = (positions - 1) * ab_stride + d.heads_v;
        let z_span = (positions - 1) * z_stride + value_dim;
        a.check(self.dev, what, ab_span)?;
        b.check(self.dev, what, ab_span)?;
        z.check(self.dev, what, z_span)?;
        a_log.check(self.dev, what, d.heads_v)?;
        dt_bias.check(self.dev, what, d.heads_v)?;
        norm_w.check(self.dev, what, d.v_dim)?;
        let state_elems = d.heads_v * d.k_dim * d.v_dim;
        let recurrent = Floats::first(&state.recurrent, state_elems);
        recurrent.check(self.dev, what, state_elems)?;
        let replay_have = self.dev.size_of(&replay.buffer).map_err(|e| CudaError::Refused(e.to_string()))?;
        if replay_have < replay.total_bytes {
            return refuse(what, format!("replay buffer has {replay_have} bytes, need {}", replay.total_bytes));
        }
        if mixed.overlaps(&out)
            || a.overlaps(&out)
            || b.overlaps(&out)
            || z.overlaps(&out)
            || recurrent.overlaps(&out)
            || recurrent.overlaps(&mixed)
            || replay.buffer.handle == state.recurrent.handle
            || replay.buffer.handle == out.buffer.handle
        {
            return refuse(what, "the output, state, or replay buffer overlaps".into());
        }
        let (mut pm, mut pa, mut pb, mut pz) = (mixed.address(), a.address(), b.address(), z.address());
        let (mut pl, mut pd, mut pnw) = (a_log.address(), dt_bias.address(), norm_w.address());
        let (mut ps, mut po) = (recurrent.address(), out.address());
        let (mut rdec, mut rkn, mut rdel) = (replay.decay_addr(), replay.kn_addr(), replay.delta_addr());
        let (mut hk, mut hv, mut kd, mut vd, mut cd) =
            (d.heads_k as u32, d.heads_v as u32, d.k_dim as u32, d.v_dim as u32, channels as u32);
        let (mut abs, mut zs, mut n, mut e) = (ab_stride as u32, z_stride as u32, positions as u32, eps);
        let mut args = [
            ptr(&mut pm),
            ptr(&mut pa),
            ptr(&mut pb),
            ptr(&mut pz),
            ptr(&mut pl),
            ptr(&mut pd),
            ptr(&mut pnw),
            ptr(&mut ps),
            ptr(&mut po),
            ptr(&mut rdec),
            ptr(&mut rkn),
            ptr(&mut rdel),
            num(&mut hk),
            num(&mut hv),
            num(&mut kd),
            num(&mut vd),
            num(&mut cd),
            num(&mut abs),
            num(&mut zs),
            num(&mut n),
            real(&mut e),
        ];
        // SAFETY: arguments match gdn_recurrent_verify_replay(...). Every input, output, live
        // state, and packed replay region extent was verified above; `k_dim` and `v_dim` are at
        // most 128, and `state` is read-only.
        unsafe { self.recurrent_verify_replay.launch((d.heads_v as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Advances `state.recurrent` in place by `keep` (`1..=replay.max_positions`) accepted tokens
    /// using the compact `(decay, kn, delta)` records saved by `recurrent_verify_replay`.
    pub fn recurrent_commit_replay(
        &self,
        state: &State,
        replay: &VerifyReplay,
        d: Dims,
        keep: usize,
    ) -> Result<(), CudaError> {
        let what = "gdn_recurrent_commit_replay";
        Self::checked_dims(what, d)?;
        if keep == 0 || keep > replay.max_positions {
            return refuse(what, format!("keep {keep} outside 1..={}", replay.max_positions));
        }
        if !replay.matches_dims(d) {
            return refuse(what, "replay buffer dims do not match layer dims".into());
        }
        let state_elems = d.heads_v * d.k_dim * d.v_dim;
        let recurrent = Floats::first(&state.recurrent, state_elems);
        recurrent.check(self.dev, what, state_elems)?;
        let replay_have = self.dev.size_of(&replay.buffer).map_err(|e| CudaError::Refused(e.to_string()))?;
        if replay_have < replay.total_bytes {
            return refuse(what, format!("replay buffer has {replay_have} bytes, need {}", replay.total_bytes));
        }
        if replay.buffer.handle == state.recurrent.handle {
            return refuse(what, "the replay buffer overlaps the live state".into());
        }
        let vec4_ok = d.v_dim.is_multiple_of(4)
            && recurrent.address().is_multiple_of(16)
            && replay.delta_addr().is_multiple_of(16);
        let work_items = if vec4_ok { state_elems / 4 } else { state_elems };
        let grid_x = (work_items as u64).div_ceil(256) as u32;
        let (mut ps, mut rdec, mut rkn, mut rdel) =
            (recurrent.address(), replay.decay_addr(), replay.kn_addr(), replay.delta_addr());
        let (mut hv, mut kd, mut vd, mut k_u, mut v4) =
            (d.heads_v as u32, d.k_dim as u32, d.v_dim as u32, keep as u32, u32::from(vec4_ok));
        let mut args = [
            ptr(&mut ps),
            ptr(&mut rdec),
            ptr(&mut rkn),
            ptr(&mut rdel),
            num(&mut hv),
            num(&mut kd),
            num(&mut vd),
            num(&mut k_u),
            num(&mut v4),
        ];
        // SAFETY: arguments match gdn_recurrent_commit_replay(float*, const float* x3, unsigned
        // x5). Both `state.recurrent` (`heads_v * k_dim * v_dim` floats) and the three replay
        // regions (`keep` positions) were checked above; `vec4 == 1` verified `v_dim % 4 == 0`
        // and 16-byte alignment on `state` and `replay_delta`.
        unsafe { self.recurrent_commit_replay.launch((grid_x, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Runs Gated DeltaNet over any `positions >= 1`: full `WY_CHUNK` (64-token) chunks use
    /// the parallel WY kernels (`gdn_chunk_prep` + `gdn_chunk_state_and_out`) and any trailing
    /// remainder (`positions % 64`) uses `recurrent` in steps of `MAX_CHUNK`.
    #[allow(clippy::too_many_arguments)]
    pub fn recurrent_chunked(
        &self,
        state: &State,
        mixed: Floats,
        a: Floats,
        b: Floats,
        a_log: Floats,
        dt_bias: Floats,
        out: Floats,
        d: Dims,
    ) -> Result<(), CudaError> {
        let what = "gdn::recurrent_chunked";
        Self::checked_dims(what, d)?;
        let channels = d.conv_dim();
        let value_dim = d.value_dim();
        if mixed.len == 0 || !mixed.len.is_multiple_of(channels) {
            return refuse(what, format!("{} floats for channels of {channels}", mixed.len));
        }
        let positions = mixed.len / channels;
        mixed.check(self.dev, what, positions * channels)?;
        out.check(self.dev, what, positions * value_dim)?;
        a.check(self.dev, what, positions * d.heads_v)?;
        b.check(self.dev, what, positions * d.heads_v)?;
        a_log.check(self.dev, what, d.heads_v)?;
        dt_bias.check(self.dev, what, d.heads_v)?;
        if mixed.overlaps(&out)
            || a.overlaps(&out)
            || b.overlaps(&out)
            || a_log.overlaps(&out)
            || dt_bias.overlaps(&out)
        {
            return refuse(what, "the output overlaps an input".into());
        }
        let recurrent = Floats::first(&state.recurrent, d.heads_v * d.k_dim * d.v_dim);
        recurrent.check(self.dev, what, d.heads_v * d.k_dim * d.v_dim)?;
        if recurrent.overlaps(&mixed)
            || recurrent.overlaps(&a)
            || recurrent.overlaps(&b)
            || recurrent.overlaps(&a_log)
            || recurrent.overlaps(&dt_bias)
            || recurrent.overlaps(&out)
        {
            return refuse(what, "the state overlaps an input or the output".into());
        }

        let num_chunks = positions / WY_CHUNK;
        if num_chunks > 0 {
            let slots = num_chunks * d.heads_v;
            let sizes = [
                slots * WY_CHUNK * d.k_dim * 4,
                slots * WY_CHUNK * d.k_dim * 4,
                slots * WY_CHUNK * 4,
                slots * WY_CHUNK * d.k_dim * 4,
                slots * WY_CHUNK * d.v_dim * 4,
                slots * WY_CHUNK * WY_CHUNK * 4,
            ];
            let [qn_buf, kn_buf, g_buf, w_buf, u_buf, p_buf] = self.ensure_chunk_scratch(sizes)?;

            let (mut pm, mut pa, mut pb, mut pl, mut pd) =
                (mixed.address(), a.address(), b.address(), a_log.address(), dt_bias.address());
            let (mut pqn, mut pkn, mut pg, mut pw, mut pu, mut pp) =
                (qn_buf.handle, kn_buf.handle, g_buf.handle, w_buf.handle, u_buf.handle, p_buf.handle);
            let (mut hk, mut hv, mut kd, mut vd, mut cd) =
                (d.heads_k as u32, d.heads_v as u32, d.k_dim as u32, d.v_dim as u32, channels as u32);
            let mut args = [
                ptr(&mut pm),
                ptr(&mut pa),
                ptr(&mut pb),
                ptr(&mut pl),
                ptr(&mut pd),
                ptr(&mut pqn),
                ptr(&mut pkn),
                ptr(&mut pg),
                ptr(&mut pw),
                ptr(&mut pu),
                ptr(&mut pp),
                num(&mut hk),
                num(&mut hv),
                num(&mut kd),
                num(&mut vd),
                num(&mut cd),
            ];
            let prep_kernel =
                if d.k_dim.is_multiple_of(16) && d.v_dim.is_multiple_of(16) && mixed.address().is_multiple_of(16) {
                    &self.chunk_prep_tc
                } else {
                    &self.chunk_prep
                };
            // SAFETY: the arguments match gdn_chunk_prep / gdn_chunk_prep_tc(const float* x5,
            // float* x6, unsigned x5). Every input and workspace buffer extent was checked or
            // allocated for `num_chunks * WY_CHUNK` positions and `d.heads_v` heads above, and
            // `chunk_prep_tc` is selected only when `k_dim` and `v_dim` are multiples of 16 and
            // `mixed` is 16-byte aligned.
            unsafe { prep_kernel.launch((d.heads_v as u32, num_chunks as u32, 1), (256, 1, 1), &mut args)? };

            let (mut pqn, mut pkn, mut pg, mut pw, mut pu, mut pp) =
                (qn_buf.handle, kn_buf.handle, g_buf.handle, w_buf.handle, u_buf.handle, p_buf.handle);
            let (mut ps, mut po) = (recurrent.address(), out.address());
            let (mut hv, mut kd, mut vd, mut nc) =
                (d.heads_v as u32, d.k_dim as u32, d.v_dim as u32, num_chunks as u32);
            let mut args = [
                ptr(&mut pqn),
                ptr(&mut pkn),
                ptr(&mut pg),
                ptr(&mut pw),
                ptr(&mut pu),
                ptr(&mut pp),
                ptr(&mut ps),
                ptr(&mut po),
                num(&mut hv),
                num(&mut kd),
                num(&mut vd),
                num(&mut nc),
            ];
            let v_tiles = d.v_dim.div_ceil(32) as u32;
            let use_state_tc =
                d.k_dim.is_multiple_of(16) && d.v_dim.is_multiple_of(32) && out.address().is_multiple_of(16);
            if use_state_tc {
                // SAFETY: the arguments match gdn_chunk_state_and_out_tc(const float* x6, float*,
                // float*, unsigned x4). Grid `(v_tiles, heads_v, 1)` schedules all v-tiles of a
                // head concurrently for L2 reuse; extents, multiples of 16/32, and 16-byte
                // alignment of `out` were verified above.
                unsafe { self.chunk_state_out_tc.launch((v_tiles, d.heads_v as u32, 1), (256, 1, 1), &mut args)? };
            } else {
                // SAFETY: the arguments match gdn_chunk_state_and_out(const float* x6, float*,
                // float*, unsigned x4). Workspace buffers, `state`, and `out` cover `num_chunks`
                // chunks of `WY_CHUNK` positions and `k_dim, v_dim <= 128`.
                unsafe { self.chunk_state_out.launch((d.heads_v as u32, v_tiles, 1), (256, 1, 1), &mut args)? };
            }
        }

        let mut done = num_chunks * WY_CHUNK;
        while done < positions {
            let step = (positions - done).min(MAX_CHUNK);
            self.recurrent(
                state,
                Floats { buffer: mixed.buffer, at: mixed.at + done * channels, len: step * channels },
                Floats { buffer: a.buffer, at: a.at + done * d.heads_v, len: step * d.heads_v },
                Floats { buffer: b.buffer, at: b.at + done * d.heads_v, len: step * d.heads_v },
                a_log,
                dt_bias,
                Floats { buffer: out.buffer, at: out.at + done * value_dim, len: step * value_dim },
                d,
            )?;
            done += step;
        }
        Ok(())
    }

    /// The gated root-mean-square normalization of `batch * heads` vectors of `v_dim`:
    /// `out = x / sqrt(mean(x^2) + eps) * weight * sigmoid(gate)`.
    #[allow(clippy::too_many_arguments)]
    pub fn gated_norm(
        &self,
        x: Floats,
        gate: Floats,
        weight: Floats,
        out: Floats,
        heads: usize,
        v_dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let what = "gdn_gated_norm";
        if heads == 0 || v_dim == 0 || heads > 1 << 16 || eps < 0.0 || !eps.is_finite() {
            return refuse(what, format!("{heads} heads of {v_dim}, eps {eps}"));
        }
        if x.len == 0 || !x.len.is_multiple_of(heads * v_dim) {
            return refuse(what, format!("{} floats for {heads} heads of {v_dim}", x.len));
        }
        let batch = x.len / (heads * v_dim);
        x.check(self.dev, what, batch * heads * v_dim)?;
        gate.check(self.dev, what, batch * heads * v_dim)?;
        weight.check(self.dev, what, v_dim)?;
        out.check(self.dev, what, batch * heads * v_dim)?;
        if x.overlaps(&out) || gate.overlaps(&out) || weight.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let (mut px, mut pg, mut pw, mut po) = (x.address(), gate.address(), weight.address(), out.address());
        let (mut h, mut v, mut e, mut b) = (heads as u32, v_dim as u32, eps, batch as u32);
        let mut args = [
            ptr(&mut px),
            ptr(&mut pg),
            ptr(&mut pw),
            ptr(&mut po),
            num(&mut h),
            num(&mut v),
            real(&mut e),
            num(&mut b),
        ];
        // SAFETY: the arguments match gdn_gated_norm(const float*, const float*, const float*,
        // float*, unsigned, unsigned, float, unsigned). Four warps per 128-thread block each
        // process one `(position, head)` vector of `v_dim` floats, all extents checked above.
        unsafe { self.gated_norm.launch((((batch * heads) as u32).div_ceil(4), 1, 1), (128, 1, 1), &mut args) }
    }
}

//! The attention sublayer's operations other than its matrix products, on the device, for
//! a batch of consecutive tokens.
//!
//! Every function starts its kernel and returns without waiting. Each checks that
//! everything the kernel will read or write lies inside the buffers it was given.

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::module::{Kernel, Module};
use dluth_core::Buffer;
use std::ffi::c_void;

fn refuse<T>(what: &str, why: String) -> Result<T, CudaError> {
    Err(CudaError::Refused(format!("{what}: {why}")))
}

fn blocks(threads: u64, per_block: u32) -> Result<u32, CudaError> {
    u32::try_from(threads.div_ceil(per_block as u64))
        .map_err(|_| CudaError::Refused(format!("a grid of {threads} threads is too large")))
}

fn ptr(p: &mut u64) -> *mut c_void {
    p as *mut u64 as *mut c_void
}
fn num(p: &mut u32) -> *mut c_void {
    p as *mut u32 as *mut c_void
}
fn big(p: &mut u64) -> *mut c_void {
    p as *mut u64 as *mut c_void
}
fn real(p: &mut f32) -> *mut c_void {
    p as *mut f32 as *mut c_void
}

/// Most consecutive tokens one launch takes.
pub const MAX_BATCH: usize = 16;

/// Most consecutive tokens a short convolution or `ring_store` takes: the model's widest
/// sweep, given to one call as `wide` does it. The ring still holds `taps - 1 + MAX_BATCH`
/// slots, which is enough for any batch: a convolution reads only the `taps - 1` tokens
/// before its batch, and `ring_store` keeps the newest `slots`.
pub const MAX_CONV_BATCH: usize = 1024;

/// Warps a block of the fused sweep kernel has. The kernel's own BF_WARPS must be the same
/// number. Four warps, one per 16 query rows: the keys and values of a step serve all of
/// them, and the block still fits the 48 KiB of static shared memory a kernel may ask for.
const FLASH_WARPS: usize = 4;
/// The queries a block owns: a warp to each of the kernel's BF_ROWS = 16 of them.
const FLASH_Q: usize = FLASH_WARPS * 16;

/// `len` 16-bit elements starting `at` elements into `buffer`: the keys' and values' two
/// pieces, which are half a float each.
#[derive(Clone, Copy, Debug)]
pub struct Shorts<'b> {
    pub buffer: &'b Buffer,
    pub at: usize,
    pub len: usize,
}

impl<'b> Shorts<'b> {
    /// The first `len` elements of `buffer`.
    pub fn first(buffer: &'b Buffer, len: usize) -> Self {
        Shorts { buffer, at: 0, len }
    }

    /// The device address of the first element.
    pub(crate) fn address(&self) -> u64 {
        self.buffer.handle + self.at as u64 * 2
    }

    /// Refuses a run that is empty, not `len` elements long, or not inside its buffer.
    pub(crate) fn check(&self, dev: &CudaDevice, what: &str, len: usize) -> Result<(), CudaError> {
        let have = dev.size_of(self.buffer).map_err(|e| CudaError::Refused(e.to_string()))?;
        if self.len != len || len == 0 || self.at > have / 2 || len > have / 2 - self.at {
            return Err(CudaError::Refused(format!(
                "{what}: {} elements at element {} of a buffer of {have} bytes, where {len} are needed",
                self.len, self.at
            )));
        }
        Ok(())
    }

    /// Whether two runs share any byte.
    pub(crate) fn overlaps_short(&self, other: &Shorts) -> bool {
        overlaps_bytes((self.buffer, self.at * 2, self.len * 2), (other.buffer, other.at * 2, other.len * 2))
    }

    /// Whether this run shares any byte with a run of floats.
    pub(crate) fn overlaps_floats(&self, other: &Floats) -> bool {
        overlaps_bytes((self.buffer, self.at * 2, self.len * 2), (other.buffer, other.at * 4, other.len * 4))
    }
}

/// Whether two byte runs of the same buffer share any byte.
pub(crate) fn overlaps_bytes(a: (&Buffer, usize, usize), b: (&Buffer, usize, usize)) -> bool {
    a.0.handle == b.0.handle && a.1 < b.1 + b.2 && b.1 < a.1 + a.2
}

/// The stride a history's two-piece planes give one head's row of `dim` shorts: whole
/// 16-byte chunks, so the kernel can stream it with 16-byte copies. Each head has its own
/// padded row, so every head starts 16-byte aligned whatever `dim` is.
pub fn piece_stride(dim: usize) -> usize {
    dim.div_ceil(8) * 8
}

/// The widest head and the widest relative-position vector the fused sweep kernel takes, in
/// columns and elements. A model past either keeps the kernels that take the inputs as they
/// are, which have no such limit; `wide_attention_takes` keeps the sweep from reaching it.
pub const FLASH_DIM: usize = 128;
pub const FLASH_REL: usize = 32;

/// Threads that share one element of attention's output, each summing every 16th token.
const VALUE_SEGS: u32 = 16;
// The kernel combines them with warp shuffles, which need a power of two up to 32.
const _: () = assert!(VALUE_SEGS.is_power_of_two() && VALUE_SEGS <= 32);

/// The shape of a layer's attention: query heads, key-value heads, and the size of a head.
#[derive(Clone, Copy, Debug)]
pub struct Heads {
    pub heads: usize,
    pub kv_heads: usize,
    pub dim: usize,
}

/// The keys and values of the tokens a layer pass can still see: two buffers of `cap` rows
/// of `kv_heads * dim` floats. The token at position p is in row `p % cap`.
#[derive(Clone, Copy, Debug)]
pub struct History<'b> {
    pub keys: Floats<'b>,
    pub values: Floats<'b>,
    pub cap: usize,
    /// The two FP16 pieces of the same rows, which the fused kernel streams instead: each a
    /// run of `cap * kv_heads * stride` shorts, the token at position p in row `p % cap`
    /// again. The ordinary kernel reads the floats and wants none.
    pub pieces: Option<Pieces<'b>>,
}

/// A history's keys and values as their two FP16 pieces: `kv_heads` rows of `stride` shorts
/// per token, each head's row padded to a whole 16-byte chunk.
#[derive(Clone, Copy, Debug)]
pub struct Pieces<'b> {
    pub k_hi: Shorts<'b>,
    pub k_lo: Shorts<'b>,
    pub v_hi: Shorts<'b>,
    pub v_lo: Shorts<'b>,
    pub stride: usize,
}

/// The relative-position term: one vector of `rel_dim` per query token and head, and a
/// table of `rel_dim` rows of `reach` columns, one column per distance.
#[derive(Clone, Copy, Debug)]
pub struct Relative<'b> {
    pub rel: Floats<'b>,
    pub table: Floats<'b>,
    pub rel_dim: usize,
    pub reach: usize,
}

/// The factor a head is multiplied by late in a long context:
/// `1 + alpha * ln(max((position + 1) / floor, 1))`, where `pos` is the position of the
/// first token of the batch. With `alpha` 0 it is exactly 1.
#[derive(Clone, Copy, Debug)]
pub struct Late {
    pub pos: usize,
    pub floor: f32,
    pub alpha: f32,
}

impl Late {
    /// No factor.
    pub fn none() -> Self {
        Late { pos: 0, floor: 1.0, alpha: 0.0 }
    }
}

/// The attention kernels of a loaded module.
pub struct Attention<'m> {
    dev: &'m CudaDevice,
    scale_clip: Kernel<'m>,
    rmsnorm_plain: Kernel<'m>,
    sconv_fixed: Kernel<'m>,
    sconv_dynamic: Kernel<'m>,
    ring_store: Kernel<'m>,
    store_rows: Kernel<'m>,
    scores: Kernel<'m>,
    softmax: Kernel<'m>,
    values: Kernel<'m>,
    /// The scores, the softmax and the weighted sums of a whole sweep, in one kernel.
    flash: Kernel<'m>,
    /// The two FP16 pieces of a history's rows, written beside the float rows.
    split: Kernel<'m>,
    sigmoid_mul: Kernel<'m>,
    /// Calls that reached the tensor cores' scores and sums kernels. Generation and batches
    /// of sixteen or fewer must leave it where it was.
    tiled_calls: std::cell::Cell<u64>,
}

impl<'m> Attention<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(Attention {
            dev,
            scale_clip: module.kernel("head_scale_clip")?,
            rmsnorm_plain: module.kernel("head_rmsnorm_plain")?,
            sconv_fixed: module.kernel("sconv_fixed")?,
            sconv_dynamic: module.kernel("sconv_dynamic")?,
            ring_store: module.kernel("ring_store")?,
            store_rows: module.kernel("store_rows")?,
            scores: module.kernel("attn_scores")?,
            softmax: module.kernel("attn_softmax")?,
            values: module.kernel("attn_values")?,
            flash: module.kernel("attn_flash_mma")?,
            split: module.kernel("attn_split_rows")?,
            sigmoid_mul: module.kernel("sigmoid_mul")?,
            tiled_calls: std::cell::Cell::new(0),
        })
    }

    /// How many calls have reached the tensor cores' scores and sums kernels.
    pub fn tiled_calls(&self) -> u64 {
        self.tiled_calls.get()
    }

    /// In place, for each vector of `dim` in `x`: multiply by `scale` element by element (if
    /// given), shorten to length `clip` if longer, multiply by the late factor of its
    /// position. `x` holds `heads` vectors for each position of a batch; `scale` holds
    /// `heads` vectors and is used for every position.
    pub fn head_scale_clip(
        &self,
        x: Floats,
        scale: Option<Floats>,
        heads: usize,
        dim: usize,
        clip: f32,
        late: Late,
    ) -> Result<(), CudaError> {
        let what = "head_scale_clip";
        if heads == 0 || dim == 0 || heads > 1 << 20 || dim > 1 << 20 || !x.len.is_multiple_of(heads * dim) {
            return refuse(what, format!("{} floats for heads of {dim}, {heads} per position", x.len));
        }
        let vectors = x.len / dim;
        // A value that is not a number is not finite, so it is refused here too.
        if clip <= 0.0 || !clip.is_finite() || late.floor <= 0.0 || !late.floor.is_finite() || !late.alpha.is_finite() {
            return refuse(what, format!("a clip of {clip} and a late factor of {late:?}"));
        }
        if vectors == 0 || vectors > u32::MAX as usize {
            return refuse(what, format!("{vectors} vectors"));
        }
        x.check(self.dev, what, vectors * dim)?;
        if let Some(s) = &scale {
            s.check(self.dev, what, heads * dim)?;
            if s.overlaps(&x) {
                return refuse(what, "the scale overlaps the vectors".into());
            }
        }
        let (mut px, mut ps) = (x.address(), scale.map_or(0, |s| s.address()));
        let (mut v, mut h, mut d, mut c) = (vectors as u32, heads as u32, dim as u32, clip);
        let (mut pos, mut floor, mut alpha) = (late.pos as u64, late.floor, late.alpha);
        let mut args = [
            ptr(&mut px),
            ptr(&mut ps),
            num(&mut v),
            num(&mut h),
            num(&mut d),
            real(&mut c),
            big(&mut pos),
            real(&mut floor),
            real(&mut alpha),
        ];
        // SAFETY: the arguments match head_scale_clip(float*, const float*, unsigned,
        // unsigned, unsigned, float, unsigned long long, float, float). The kernel reads
        // and writes vectors * dim floats of `x` and reads heads * dim of `scale` unless it
        // is null; both were checked. One block per vector, of 128 threads: within the
        // kernel's shared array of 256.
        unsafe { self.scale_clip.launch((vectors as u32, 1, 1), (128, 1, 1), &mut args) }
    }

    /// For each of `heads` vectors of `dim` in `x`: `out = x / sqrt(mean(x^2) + eps)`.
    /// For a batch, `heads` counts the heads of every position.
    pub fn head_rmsnorm_plain(
        &self,
        x: Floats,
        out: Floats,
        heads: usize,
        dim: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let what = "head_rmsnorm_plain";
        if heads == 0 || dim == 0 || heads > 1 << 20 || dim > 1 << 20 || eps < 0.0 || !eps.is_finite() {
            return refuse(what, format!("{heads} heads of {dim}, eps {eps}"));
        }
        x.check(self.dev, what, heads * dim)?;
        out.check(self.dev, what, heads * dim)?;
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        let (mut px, mut po, mut h, mut d, mut e) = (x.address(), out.address(), heads as u32, dim as u32, eps);
        let mut args = [ptr(&mut px), ptr(&mut po), num(&mut h), num(&mut d), real(&mut e)];
        // SAFETY: the arguments match head_rmsnorm_plain(const float*, float*, unsigned,
        // unsigned, float); it reads heads * dim floats of `x` and writes as many to `out`.
        // One block per head, of 128 threads: within the kernel's shared array of 256.
        unsafe { self.rmsnorm_plain.launch((heads as u32, 1, 1), (128, 1, 1), &mut args) }
    }

    /// The short convolution with fixed taps (`channels * n` of them) of a batch of `batch`
    /// consecutive tokens, the first at `pos`, written to `out`. `current` and `out` hold
    /// the tokens one after another. `ring` holds recent tokens, at least the `n - 1` before
    /// the batch: it is a whole number of slots of one token each, at least `n - 1` of them,
    /// and the token at position p is in slot `p % slots`. With more slots than `n - 1`,
    /// tokens older than a convolution reads stay available, which is what lets the newest
    /// tokens be dropped again: feed the next batch at an earlier position.
    ///
    /// With a batch of one the token then takes its place in the ring. With a larger batch
    /// the ring is left as it was: call `ring_store` after this. Batches must be given in
    /// order of position.
    #[allow(clippy::too_many_arguments)]
    pub fn sconv_fixed(
        &self,
        current: Floats,
        ring: Floats,
        taps: Floats,
        out: Floats,
        n: usize,
        pos: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "sconv_fixed";
        let (channels, slots) = self.conv_checks(what, current, ring, out, n, batch)?;
        taps.check(self.dev, what, channels * n)?;
        if taps.overlaps(&out) || taps.overlaps(&ring) {
            return refuse(what, "the taps overlap the output or the ring".into());
        }
        let (mut pc, mut pr, mut pt, mut po) = (current.address(), ring.address(), taps.address(), out.address());
        let (mut c, mut taps_n, mut p, mut b) = (channels as u32, n as u32, pos as u64, batch as u32);
        let mut norm = 1.0 / ((n + 1) as f32).sqrt();
        let mut s = slots as u32;
        let mut args = [
            ptr(&mut pc),
            ptr(&mut pr),
            ptr(&mut pt),
            ptr(&mut po),
            num(&mut c),
            num(&mut taps_n),
            big(&mut p),
            real(&mut norm),
            num(&mut b),
            num(&mut s),
        ];
        // SAFETY: the arguments match sconv_fixed(const float*, float*, const float*, float*,
        // unsigned, unsigned, unsigned long long, float, unsigned, unsigned). It reads
        // batch * channels floats of `current`, channels * n of `taps` and slots below
        // `slots` of `ring`, which holds slots * channels floats,
        // writes batch * channels to `out`, and writes the ring only for a batch of one; all
        // checked, and `out` overlaps none of the inputs.
        unsafe { self.sconv_fixed.launch((blocks((batch * channels) as u64, 256)?, 1, 1), (256, 1, 1), &mut args) }
    }

    /// The short convolution whose taps are `fixed_taps` (`n * channels`) plus `token_taps`
    /// (for each token of the batch, `heads * n`, shared by the channels of a head). The
    /// ring as for `sconv_fixed`.
    #[allow(clippy::too_many_arguments)]
    pub fn sconv_dynamic(
        &self,
        current: Floats,
        ring: Floats,
        fixed_taps: Floats,
        token_taps: Floats,
        out: Floats,
        n: usize,
        heads: usize,
        pos: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "sconv_dynamic";
        let (channels, slots) = self.conv_checks(what, current, ring, out, n, batch)?;
        if heads == 0 || !channels.is_multiple_of(heads) {
            return refuse(what, format!("{channels} channels in {heads} heads"));
        }
        fixed_taps.check(self.dev, what, channels * n)?;
        token_taps.check(self.dev, what, batch * heads * n)?;
        if token_taps.overlaps(&out)
            || token_taps.overlaps(&ring)
            || fixed_taps.overlaps(&out)
            || fixed_taps.overlaps(&ring)
        {
            return refuse(what, "the taps overlap something written".into());
        }
        let (mut pc, mut pr, mut pf, mut pt, mut po) =
            (current.address(), ring.address(), fixed_taps.address(), token_taps.address(), out.address());
        let (mut c, mut taps_n, mut h, mut p, mut b) =
            (channels as u32, n as u32, heads as u32, pos as u64, batch as u32);
        let mut norm = 1.0 / ((2 * n + 1) as f32).sqrt();
        let mut s = slots as u32;
        let mut args = [
            ptr(&mut pc),
            ptr(&mut pr),
            ptr(&mut pf),
            ptr(&mut pt),
            ptr(&mut po),
            num(&mut c),
            num(&mut taps_n),
            num(&mut h),
            big(&mut p),
            real(&mut norm),
            num(&mut b),
            num(&mut s),
        ];
        // SAFETY: the arguments match sconv_dynamic(const float*, float*, const float*,
        // const float*, float*, unsigned, unsigned, unsigned, unsigned long long, float,
        // unsigned, unsigned). Extents as for sconv_fixed, plus batch * heads * n floats of
        // `token_taps`; all checked.
        unsafe { self.sconv_dynamic.launch((blocks((batch * channels) as u64, 256)?, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Checks what both convolutions share and returns the number of channels and of the
    /// ring's slots.
    fn conv_checks(
        &self,
        what: &str,
        current: Floats,
        ring: Floats,
        out: Floats,
        n: usize,
        batch: usize,
    ) -> Result<(usize, usize), CudaError> {
        if n == 0 || n > 64 || batch == 0 || batch > MAX_CONV_BATCH || !current.len.is_multiple_of(batch) {
            return refuse(what, format!("{n} taps, {} floats for a batch of {batch}", current.len));
        }
        let channels = current.len / batch;
        if channels == 0 || channels > 1 << 24 {
            return refuse(what, format!("{channels} channels"));
        }
        current.check(self.dev, what, batch * channels)?;
        out.check(self.dev, what, batch * channels)?;
        let mut slots = 0;
        if n > 1 {
            slots = Self::ring_slots(what, ring, channels, n)?;
            ring.check(self.dev, what, slots * channels)?;
            if ring.overlaps(&current) || ring.overlaps(&out) {
                return refuse(what, "the ring overlaps the tokens or the output".into());
            }
        }
        if out.overlaps(&current) {
            return refuse(what, "the output overlaps the tokens".into());
        }
        Ok((channels, slots))
    }

    /// How many tokens a ring holds: a whole number, at least the `n - 1` a convolution reads.
    fn ring_slots(what: &str, ring: Floats, channels: usize, n: usize) -> Result<usize, CudaError> {
        let slots = ring.len / channels;
        if !ring.len.is_multiple_of(channels) || slots < n - 1 || slots > 1 << 16 {
            return refuse(what, format!("a ring of {} floats for {} tokens of {channels}", ring.len, n - 1));
        }
        Ok(slots)
    }

    /// After a convolution over a batch larger than one: the batch's tokens take their
    /// places in `ring` (all of them if the ring has that many slots, else the last ones).
    /// After a batch of one, which stored its token itself, it stores the same token again.
    pub fn ring_store(
        &self,
        current: Floats,
        ring: Floats,
        n: usize,
        pos: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "ring_store";
        if n == 0 || n > 64 || batch == 0 || batch > MAX_CONV_BATCH || !current.len.is_multiple_of(batch) {
            return refuse(what, format!("{n} taps, {} floats for a batch of {batch}", current.len));
        }
        if n == 1 {
            return Ok(());
        }
        let channels = current.len / batch;
        if channels == 0 || channels > 1 << 24 {
            return refuse(what, format!("{channels} channels"));
        }
        let slots = Self::ring_slots(what, ring, channels, n)?;
        current.check(self.dev, what, batch * channels)?;
        ring.check(self.dev, what, slots * channels)?;
        if ring.overlaps(&current) {
            return refuse(what, "the ring overlaps the tokens".into());
        }
        let (mut pc, mut pr) = (current.address(), ring.address());
        let (mut c, mut s, mut p, mut b) = (channels as u32, slots as u32, pos as u64, batch as u32);
        let mut args = [ptr(&mut pc), ptr(&mut pr), num(&mut c), num(&mut s), big(&mut p), num(&mut b)];
        // SAFETY: the arguments match ring_store(const float*, float*, unsigned, unsigned,
        // unsigned long long, unsigned). It reads batch * channels floats of `current` and
        // writes into slots below `slots` of `ring`, each slot from one token (it stores at
        // most `slots` consecutive tokens); all checked.
        unsafe { self.ring_store.launch((blocks((batch * channels) as u64, 256)?, 1, 1), (256, 1, 1), &mut args) }
    }

    /// The keys or values of a batch, `rows` (one row of `width` per token), go to their
    /// rows of `history` (`cap` rows): the token at position p to row `p % cap`. A sweep's
    /// keys and values go in as one batch, so the batch is as wide as a sweep.
    pub fn store_rows(
        &self,
        rows: Floats,
        history: Floats,
        width: usize,
        cap: usize,
        pos: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "store_rows";
        // More tokens than rows would write one row twice in one launch.
        if width == 0 || cap == 0 || batch == 0 || batch > MAX_CONV_BATCH || batch > cap || width > 1 << 24 {
            return refuse(what, format!("{batch} rows of {width} into a history of {cap}"));
        }
        rows.check(self.dev, what, batch * width)?;
        history.check(self.dev, what, cap * width)?;
        if rows.overlaps(&history) {
            return refuse(what, "the rows are inside the history".into());
        }
        let (mut pr, mut ph, mut w) = (rows.address(), history.address(), width as u32);
        let (mut c, mut p, mut b) = (cap as u64, pos as u64, batch as u32);
        let mut args = [ptr(&mut pr), ptr(&mut ph), num(&mut w), big(&mut c), big(&mut p), num(&mut b)];
        // SAFETY: the arguments match store_rows(const float*, float*, unsigned, unsigned
        // long long, unsigned long long, unsigned). It reads batch * width floats of `rows`
        // and writes that many into rows below `cap` of `history`, no row twice; all checked.
        unsafe { self.store_rows.launch((blocks((batch * width) as u64, 256)?, 1, 1), (256, 1, 1), &mut args) }
    }

    /// The two FP16 pieces of `rows`, written beside the float rows: for each token of the
    /// batch, the piece nearest it and the piece nearest to what that left, at its row of
    /// `cap` and its own columns of `stride`. The fused sweep kernel streams these instead of
    /// converting every block's keys and values again, and the float rows stay for the
    /// ordinary kernel.
    #[allow(clippy::too_many_arguments)]
    pub fn split_rows(
        &self,
        rows: Floats,
        hi: Shorts,
        lo: Shorts,
        dim: usize,
        kv_heads: usize,
        stride: usize,
        cap: usize,
        pos: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "split_rows";
        if dim == 0
            || kv_heads == 0
            || cap == 0
            || batch == 0
            || batch > MAX_CONV_BATCH
            || batch > cap
            || dim > 1 << 23
            || stride < dim
            || !stride.is_multiple_of(8)
            || stride > 1 << 23
            || kv_heads > 1 << 16
        {
            return refuse(what, format!("{batch} rows of {kv_heads} heads of {dim} into {cap} rows of {stride}"));
        }
        rows.check(self.dev, what, batch * kv_heads * dim)?;
        hi.check(self.dev, what, cap * kv_heads * stride)?;
        lo.check(self.dev, what, cap * kv_heads * stride)?;
        if hi.overlaps_floats(&rows) || lo.overlaps_floats(&rows) {
            return refuse(what, "the rows are inside the pieces".into());
        }
        if hi.overlaps_short(&lo) {
            return refuse(what, "the two pieces overlap".into());
        }
        let (mut pr, mut ph, mut pl) = (rows.address(), hi.address(), lo.address());
        let (mut d, mut kh, mut st) = (dim as u32, kv_heads as u32, stride as u32);
        let (mut c, mut p, mut b) = (cap as u64, pos as u64, batch as u32);
        let mut args = [
            ptr(&mut pr),
            ptr(&mut ph),
            ptr(&mut pl),
            num(&mut d),
            num(&mut kh),
            num(&mut st),
            big(&mut c),
            big(&mut p),
            num(&mut b),
        ];
        // SAFETY: the arguments match attn_split_rows(const float*, unsigned short*, unsigned
        // short*, unsigned, unsigned, unsigned, unsigned long long, unsigned long long,
        // unsigned). It reads batch * kv_heads * dim floats of `rows` and writes, for each
        // token and head, one padded row of `stride` shorts per piece, into rows below `cap`,
        // no row twice; all checked.
        unsafe { self.split.launch((blocks((batch * kv_heads * stride) as u64, 256)?, 1, 1), (256, 1, 1), &mut args) }
    }

    /// What `attend` and `attend_tiles` require of their inputs. The two paths share the
    /// shape, the position, the history and the extents they read; `attend` alone also
    /// checks the scratch it writes the weights into, and alone caps the batch at
    /// `MAX_BATCH`, since a sweep is the wider batch by design. `attend_tiles` refuses a head
    /// or a relative-position vector wider than the fused kernel takes, which `wide` keeps
    /// out of its reach.
    #[allow(clippy::too_many_arguments)]
    fn attend_checks(
        &self,
        what: &str,
        shape: Heads,
        q: Floats,
        history: History,
        relative: Relative,
        sinks: Floats,
        weights: Option<Floats>,
        out: Floats,
        pos: usize,
        window: Option<usize>,
        batch: usize,
    ) -> Result<(), CudaError> {
        let Heads { heads, kv_heads, dim } = shape;
        let Relative { rel, table, rel_dim, reach } = relative;
        if heads == 0
            || kv_heads == 0
            || dim == 0
            || !heads.is_multiple_of(kv_heads)
            || heads > 1 << 16
            || dim > 1 << 16
        {
            return Err(CudaError::Refused(format!("{what}: {heads} heads over {kv_heads} key-value heads of {dim}")));
        }
        if rel_dim == 0 || reach == 0 || rel_dim > 1 << 16 || reach > u32::MAX as usize {
            return Err(CudaError::Refused(format!("{what}: a relative-position table of {rel_dim} by {reach}")));
        }
        if batch == 0 || window == Some(0) {
            return Err(CudaError::Refused(format!("{what}: a batch of {batch} with a window of {window:?}")));
        }
        // Every token the first query sees must still be in its row after the batch's own
        // tokens were stored: a token's row is taken by the token `cap` positions later.
        let seen_first = window.map_or(pos + 1, |w| (pos + 1).min(w));
        if seen_first + batch - 1 > history.cap {
            return Err(CudaError::Refused(format!(
                "{what}: position {pos} sees {seen_first} tokens and its batch has {batch}: more than a history of {}",
                history.cap
            )));
        }
        let (width, runs) = (kv_heads * dim, batch * heads);
        q.check(self.dev, what, runs * dim)?;
        out.check(self.dev, what, runs * dim)?;
        history.keys.check(self.dev, what, history.cap * width)?;
        history.values.check(self.dev, what, history.cap * width)?;
        if let Some(pieces) = history.pieces {
            let stride = pieces.stride;
            if stride < dim || !stride.is_multiple_of(8) {
                return refuse(what, format!("a piece stride of {stride} for heads of {dim}"));
            }
            // The kernel's row index is 32-bit, as `split_rows`' is.
            if stride > 1 << 23 {
                return refuse(what, format!("a piece stride of {stride}; the kernel takes at most {}", 1 << 23));
            }
            let runs = [&pieces.k_hi, &pieces.k_lo, &pieces.v_hi, &pieces.v_lo];
            for run in runs {
                // The copies take 16 bytes at a time from the start of each run.
                if !run.address().is_multiple_of(16) {
                    return refuse(
                        what,
                        format!("a piece run {} shorts into its buffer, not on a 16-byte boundary", run.at),
                    );
                }
                run.check(self.dev, what, history.cap * kv_heads * stride)?;
            }
            for (i, a) in runs.iter().enumerate() {
                for b in &runs[i + 1..] {
                    if a.overlaps_short(b) {
                        return refuse(what, "the pieces overlap each other".into());
                    }
                }
                for read in [&q, &rel, &table, &sinks, &out, &history.keys, &history.values] {
                    if a.overlaps_floats(read) {
                        return refuse(what, "the pieces overlap an input".into());
                    }
                }
            }
        }
        rel.check(self.dev, what, runs * rel_dim)?;
        table.check(self.dev, what, rel_dim * reach)?;
        sinks.check(self.dev, what, runs)?;
        for read in [&q, &history.keys, &history.values, &rel, &table, &sinks] {
            if out.overlaps(read) {
                return Err(CudaError::Refused(format!("{what}: the output overlaps an input")));
            }
        }
        if let Some(weights) = weights {
            let stride = Self::attend_scratch(pos, window, batch) / batch;
            weights.check(self.dev, what, runs * stride)?;
            for read in [&q, &history.keys, &history.values, &rel, &table, &sinks] {
                if weights.overlaps(read) {
                    return Err(CudaError::Refused(format!("{what}: the scratch overlaps an input")));
                }
            }
            if weights.overlaps(&out) {
                return Err(CudaError::Refused(format!("{what}: the scratch overlaps the output")));
            }
        }
        Ok(())
    }

    /// Attention for a batch of `batch` query tokens, the first at position `pos`, whose
    /// own keys and values are already in the history: for each query and head, `out` is
    /// the sum over the tokens it sees of weight times value, the weights being a softmax
    /// over those tokens' scores and the head's sink score.
    ///
    /// A query at position p sees all tokens up to p, or the last `window` of them.
    /// Per query, `q` holds `heads * dim` floats, `relative.rel` `heads * rel_dim` and
    /// `sinks` `heads`, query after query. `weights` is scratch of
    /// `heads * attend_scratch(pos, window, batch)`.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        shape: Heads,
        q: Floats,
        history: History,
        relative: Relative,
        sinks: Floats,
        weights: Floats,
        out: Floats,
        pos: usize,
        window: Option<usize>,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "attend";
        let Heads { heads, kv_heads, dim } = shape;
        let Relative { rel, table, rel_dim, reach } = relative;
        if batch > MAX_BATCH {
            return refuse(what, format!("a batch of {batch}; at most {MAX_BATCH}"));
        }
        self.attend_checks(what, shape, q, history, relative, sinks, Some(weights), out, pos, window, batch)?;
        let stride = Self::attend_scratch(pos, window, batch) / batch;
        let runs = batch * heads;

        let (mut pq, mut pk, mut pv, mut pr, mut pt, mut ps, mut pw, mut po) = (
            q.address(),
            history.keys.address(),
            history.values.address(),
            rel.address(),
            table.address(),
            sinks.address(),
            weights.address(),
            out.address(),
        );
        let (mut h, mut kv, mut d, mut rd, mut rc) =
            (heads as u32, kv_heads as u32, dim as u32, rel_dim as u32, reach as u32);
        let (mut p, mut win, mut cap, mut st) =
            (pos as u64, window.map_or(0, |w| w as u64), history.cap as u64, stride as u64);
        let mut b = batch as u32;
        let mut scale = 1.0 / (dim as f32).sqrt();

        let mut args = [
            ptr(&mut pq),
            ptr(&mut pk),
            ptr(&mut pr),
            ptr(&mut pt),
            ptr(&mut ps),
            ptr(&mut pw),
            num(&mut h),
            num(&mut kv),
            num(&mut d),
            num(&mut rd),
            num(&mut rc),
            real(&mut scale),
            big(&mut p),
            big(&mut win),
            big(&mut cap),
            big(&mut st),
            num(&mut b),
        ];
        // SAFETY (the three launches): each argument list matches its kernel's parameters in
        // order and type. attn_scores reads the queries, the keys' rows of the tokens each
        // query sees (rows below cap), the relative vectors, columns below `reach` of the
        // table and the sinks, and writes into each (query, head) run of `stride` floats at
        // most seen + 1 entries, where seen + 1 is at most `stride`. attn_softmax rewrites
        // those entries in place, one block of 256 threads per run. attn_values reads them
        // and the values' rows and writes runs * dim floats to `out`, VALUE_SEGS threads
        // to an element (a power of two up to 32, in blocks of a multiple of 32, as its
        // shuffles need). Every extent was
        // checked above, and nothing written overlaps anything read.
        unsafe { self.scores.launch((blocks((runs * stride) as u64, 256)?, 1, 1), (256, 1, 1), &mut args)? };
        let mut args = [ptr(&mut pw), num(&mut h), big(&mut p), big(&mut win), big(&mut st), num(&mut b)];
        unsafe { self.softmax.launch((runs as u32, 1, 1), (256, 1, 1), &mut args)? };
        let mut segs = VALUE_SEGS;
        let mut args = [
            ptr(&mut pw),
            ptr(&mut pv),
            ptr(&mut po),
            num(&mut h),
            num(&mut kv),
            num(&mut d),
            big(&mut p),
            big(&mut win),
            big(&mut cap),
            big(&mut st),
            num(&mut b),
            num(&mut segs),
        ];
        unsafe {
            self.values.launch((blocks((runs * dim) as u64 * VALUE_SEGS as u64, 256)?, 1, 1), (256, 1, 1), &mut args)
        }
    }

    /// Attention for a batch of `batch` query tokens, the first at position `pos`, whose own
    /// keys and values are already in the history, its scores and its weighted sums computed
    /// in one kernel: the softmax runs over the tiles of keys as they are read, its running
    /// maximum and its running sum kept for each query, and no weight is written to any
    /// buffer of the caller's. Gives what `attend` gives, differing only in the order of the
    /// additions and in the FP16 rounding of the operands, which the tests hold to a bound
    /// derived from that rounding.
    ///
    /// A head of more than `FLASH_DIM` columns or a relative-position vector of more than
    /// `FLASH_REL` elements is refused here: the kernel takes one tile of columns and two of
    /// rows. `wide_attention_takes` is false for such a model, so a sweep never reaches this.
    /// A piece stride past `1 << 23`, or a run that does not start on a 16-byte boundary, is
    /// refused too: the kernel indexes rows in 32 bits and copies whole 16-byte chunks.
    #[allow(clippy::too_many_arguments)]
    pub fn attend_tiles(
        &self,
        shape: Heads,
        q: Floats,
        history: History,
        relative: Relative,
        sinks: Floats,
        out: Floats,
        pos: usize,
        window: Option<usize>,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "attend";
        let Heads { heads, kv_heads, dim } = shape;
        let Relative { rel, table, rel_dim, reach } = relative;
        if dim > FLASH_DIM {
            return refuse(what, format!("a head of {dim} columns; the fused kernel takes at most {FLASH_DIM}"));
        }
        if rel_dim > FLASH_REL {
            return refuse(
                what,
                format!("a relative-position vector of {rel_dim}; the fused kernel takes at most {FLASH_REL}"),
            );
        }
        if batch > MAX_CONV_BATCH {
            return refuse(what, format!("a batch of {batch}; at most {MAX_CONV_BATCH}"));
        }
        self.attend_checks(what, shape, q, history, relative, sinks, None, out, pos, window, batch)?;
        let pieces = history.pieces.ok_or_else(|| {
            CudaError::Refused(format!(
                "{what}: the fused kernel streams two-piece keys and values, and the history has none"
            ))
        })?;

        let q_tiles = batch.div_ceil(FLASH_Q);
        if heads.saturating_mul(q_tiles) > u32::MAX as usize {
            return refuse(what, format!("{heads} heads in {q_tiles} tiles of queries"));
        }

        let (mut pq, mut pkh, mut pkl, mut pvh, mut pvl, mut pr, mut pt, mut ps, mut po) = (
            q.address(),
            pieces.k_hi.address(),
            pieces.k_lo.address(),
            pieces.v_hi.address(),
            pieces.v_lo.address(),
            rel.address(),
            table.address(),
            sinks.address(),
            out.address(),
        );
        let (mut h, mut kv, mut d, mut rd, mut rc) =
            (heads as u32, kv_heads as u32, dim as u32, rel_dim as u32, reach as u32);
        let (mut p, mut win, mut cap) = (pos as u64, window.map_or(0, |w| w as u64), history.cap as u64);
        // `unsigned int` in the kernel: `attend_checks` holds a piece stride to 1 << 23.
        let mut st = pieces.stride as u32;
        let mut b = batch as u32;
        let mut scale = 1.0 / (dim as f32).sqrt();

        let mut args = [
            ptr(&mut pq),
            ptr(&mut pkh),
            ptr(&mut pkl),
            ptr(&mut pvh),
            ptr(&mut pvl),
            ptr(&mut pr),
            ptr(&mut pt),
            ptr(&mut ps),
            ptr(&mut po),
            num(&mut h),
            num(&mut kv),
            num(&mut d),
            num(&mut rd),
            num(&mut rc),
            real(&mut scale),
            big(&mut p),
            big(&mut win),
            big(&mut cap),
            num(&mut st),
            num(&mut b),
        ];
        // SAFETY: the argument list matches attn_flash_mma's parameters in order and type. It
        // reads the queries' runs, the pieces of the history's rows below `cap` for the
        // tokens each query sees, the relative vectors, the table's columns below `reach`
        // and the sinks, and writes runs * dim floats to `out`. Every extent was checked
        // above, and nothing written overlaps anything read. A block is FLASH_WARPS warps,
        // as the kernel's BF_WARPS, and one block per (head, tile of FLASH_Q queries).
        unsafe { self.flash.launch(((heads * q_tiles) as u32, 1, 1), ((FLASH_WARPS * 32) as u32, 1, 1), &mut args)? };
        // Only once the launch has been taken: a failed launch is not a call that reached
        // the kernel.
        self.tiled_calls.set(self.tiled_calls.get() + 1);
        Ok(())
    }

    /// How many floats of scratch `attend` needs per head for a batch of `batch` queries
    /// starting at `pos`: for each query, one more than the last query's view.
    pub fn attend_scratch(pos: usize, window: Option<usize>, batch: usize) -> usize {
        let last = pos + batch;
        batch * (window.map_or(last, |w| last.min(w)) + 1)
    }

    /// Softmax in place over each of `runs` runs of `count` scores, one after another.
    pub fn softmax_runs(&self, weights: Floats, runs: usize, count: usize) -> Result<(), CudaError> {
        let what = "attn_softmax";
        if runs == 0 || count < 2 || runs > 1 << 16 {
            return refuse(what, format!("{runs} runs of {count}; a run has at least 2 scores"));
        }
        weights.check(self.dev, what, runs * count)?;
        // In the kernel's terms: one head, a window of count - 1 tokens that every position
        // has filled, and the sink as the last score of a run.
        let (mut pw, mut h, mut p, mut win) = (weights.address(), 1u32, count as u64, count as u64 - 1);
        let (mut st, mut b) = (count as u64, runs as u32);
        let mut args = [ptr(&mut pw), num(&mut h), big(&mut p), big(&mut win), big(&mut st), num(&mut b)];
        // SAFETY: the arguments match attn_softmax(float*, unsigned, unsigned long long,
        // unsigned long long, unsigned long long, unsigned). One block of 256 threads per run
        // reads and writes window + 1 = count floats of its run of `count`; runs * count
        // floats were checked.
        unsafe { self.softmax.launch((runs as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    /// In place: `x[i] *= sigmoid(gate[i])`.
    pub fn sigmoid_mul(&self, x: Floats, gate: Floats) -> Result<(), CudaError> {
        let what = "sigmoid_mul";
        let n = x.len;
        if n > u32::MAX as usize {
            return refuse(what, format!("{n} values"));
        }
        x.check(self.dev, what, n)?;
        gate.check(self.dev, what, n)?;
        if x.overlaps(&gate) {
            return refuse(what, "the gate overlaps the values".into());
        }
        let (mut px, mut pg, mut count) = (x.address(), gate.address(), n as u32);
        let mut args = [ptr(&mut px), ptr(&mut pg), num(&mut count)];
        // SAFETY: the arguments match sigmoid_mul(float*, const float*, unsigned); it reads
        // and writes n floats of `x` and reads n of `gate`.
        unsafe { self.sigmoid_mul.launch((blocks(n as u64, 256)?, 1, 1), (256, 1, 1), &mut args) }
    }
}

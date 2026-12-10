//! Four-stream hyper-connections on the device. Each entry point mirrors one function of
//! `dluth_kernels::hyperconn`, which stays the reference: the streams are normalized with
//! `1 + weight`, mixed through the low-rank bottleneck, and updated from the sublayer.

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::module::{Kernel, Module};
use dluth_core::{Backend, Buffer};
use std::cell::RefCell;
use std::ffi::c_void;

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

fn grid(n: usize) -> (u32, u32, u32) {
    ((n as u32).div_ceil(256), 1, 1)
}

/// Reusable scratch buffers for `mix` and `inject`, grown on demand and freed on `Drop`.
#[derive(Default)]
struct Scratch {
    normed: Option<Buffer>,
    aux: Option<Buffer>,
    weights: Option<Buffer>,
}

/// The hyper-connection kernels of a loaded module.
pub struct Hyper<'m> {
    dev: &'m CudaDevice,
    init: Kernel<'m>,
    norm: Kernel<'m>,
    matvec_narrow: Kernel<'m>,
    matvec_wide: Kernel<'m>,
    act_inplace: Kernel<'m>,
    mtp_add: Kernel<'m>,
    down_block_silu_bf16: Kernel<'m>,
    down_block_silu_bf16_r2: Kernel<'m>,
    split_down_block_silu: Kernel<'m>,
    up_sigmoid_mean_bf16: Kernel<'m>,
    up_sigmoid_mean_bf16_4_256: Kernel<'m>,
    up_sigmoid_mean_bf16_wide: Kernel<'m>,
    mean: Kernel<'m>,
    inject: Kernel<'m>,
    scratch: RefCell<Scratch>,
}

impl Drop for Hyper<'_> {
    fn drop(&mut self) {
        let s = self.scratch.get_mut();
        for slot in [&mut s.normed, &mut s.aux, &mut s.weights] {
            if let Some(buf) = slot.take() {
                let _ = self.dev.free(buf);
            }
        }
    }
}

impl<'m> Hyper<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(Hyper {
            dev,
            init: module.kernel("hc_init_streams")?,
            norm: module.kernel("hc_group_norm")?,
            matvec_narrow: module.kernel("hc_matvec_narrow")?,
            matvec_wide: module.kernel("hc_matvec_wide")?,
            act_inplace: module.kernel("hc_act_inplace")?,
            mtp_add: module.kernel("mtp_add_embed")?,
            down_block_silu_bf16: module.kernel("hc_down_block_silu_bf16")?,
            down_block_silu_bf16_r2: module.kernel("hc_down_block_silu_bf16_r2")?,
            split_down_block_silu: module.kernel("hc_split_down_block_silu")?,
            up_sigmoid_mean_bf16: module.kernel("hc_up_sigmoid_mean_bf16")?,
            up_sigmoid_mean_bf16_4_256: module.kernel("hc_up_sigmoid_mean_bf16_4_256")?,
            up_sigmoid_mean_bf16_wide: module.kernel("hc_up_sigmoid_mean_bf16_wide")?,
            mean: module.kernel("hc_mean")?,
            inject: module.kernel("hc_inject")?,
            scratch: RefCell::new(Scratch::default()),
        })
    }

    fn ensure_buf(&self, slot: &mut Option<Buffer>, bytes: usize) -> Result<Buffer, CudaError> {
        if let Some(buf) = *slot {
            if buf.bytes >= bytes {
                return Ok(buf);
            }
            let _ = self.dev.free(buf);
            *slot = None;
        }
        let buf = self.dev.alloc(bytes).map_err(|e| CudaError::Refused(e.to_string()))?;
        *slot = Some(buf);
        Ok(buf)
    }

    /// The token embedding of every position copied into every stream: `out` holds `batch`
    /// positions of `hc` streams of `hidden` values.
    pub fn init_streams(&self, embedding: Floats, out: Floats, hc: usize, batch: usize) -> Result<(), CudaError> {
        let what = "hc_init_streams";
        if hc == 0 || batch == 0 || !out.len.is_multiple_of(hc * batch) {
            return refuse(what, format!("{hc} streams for {batch} positions into {} floats", out.len));
        }
        let hidden = out.len / (hc * batch);
        embedding.check(self.dev, what, batch * hidden)?;
        out.check(self.dev, what, batch * hc * hidden)?;
        if embedding.overlaps(&out) {
            return refuse(what, "the output overlaps the embedding".into());
        }
        let (mut pe, mut po, mut s, mut h, mut b) =
            (embedding.address(), out.address(), hc as u32, hidden as u32, batch as u32);
        let mut args = [ptr(&mut pe), ptr(&mut po), num(&mut s), num(&mut h), num(&mut b)];
        // SAFETY: the arguments match hc_init_streams(const float*, float*, unsigned, unsigned,
        // unsigned); it reads batch * hidden floats of the embedding and writes batch * hc *
        // hidden floats of `out`, all checked.
        unsafe { self.init.launch(grid(batch * hc * hidden), (256, 1, 1), &mut args) }
    }

    /// Broadcast-adds projected embeddings `[batch, hidden]` into projected streams
    /// `[batch, hc, hidden]`: `out[t, g, i] = h_proj[t, g, i] + e_proj[t, i]`.
    pub fn mtp_add_embed(
        &self,
        h_proj: Floats,
        e_proj: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "mtp_add_embed";
        if hc == 0 || hidden == 0 || batch == 0 {
            return refuse(what, format!("{hc} streams of {hidden} for {batch} positions"));
        }
        let total = batch * hc * hidden;
        h_proj.check(self.dev, what, total)?;
        e_proj.check(self.dev, what, batch * hidden)?;
        out.check(self.dev, what, total)?;
        if e_proj.overlaps(&out) {
            return refuse(what, "the output overlaps the embedding".into());
        }
        let (mut ph, mut pe, mut po, mut s, mut h, mut b) =
            (h_proj.address(), e_proj.address(), out.address(), hc as u32, hidden as u32, batch as u32);
        let mut args = [ptr(&mut ph), ptr(&mut pe), ptr(&mut po), num(&mut s), num(&mut h), num(&mut b)];
        // SAFETY: arguments match mtp_add_embed(const float*, const float*, float*, unsigned,
        // unsigned, unsigned); every slice length is verified above.
        unsafe { self.mtp_add.launch(grid(total), (256, 1, 1), &mut args) }
    }

    /// `out[g][i] = x[g][i] / sqrt(mean(x[g]^2) + eps) * (1 + w[g][i])` for each position and
    /// stream. `x` and `out` hold `batch` positions; `w` is one stream's worth, `hc * hidden`.
    #[allow(clippy::too_many_arguments)]
    fn norm_into(
        &self,
        x: Floats,
        w: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let what = "hc_group_norm";
        if hc == 0 || hidden == 0 || batch == 0 || eps < 0.0 || !eps.is_finite() {
            return refuse(what, format!("{hc} streams of {hidden} for {batch} positions, eps {eps}"));
        }
        x.check(self.dev, what, batch * hc * hidden)?;
        w.check(self.dev, what, hc * hidden)?;
        out.check(self.dev, what, batch * hc * hidden)?;
        if w.overlaps(&out) || x.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let (mut px, mut pw, mut po, mut s, mut h, mut e, mut b) =
            (x.address(), w.address(), out.address(), hc as u32, hidden as u32, eps, batch as u32);
        let mut args = [ptr(&mut px), ptr(&mut pw), ptr(&mut po), num(&mut s), num(&mut h), real(&mut e), num(&mut b)];
        // SAFETY: the arguments match hc_group_norm(const float*, const float*, float*,
        // unsigned, unsigned, float, unsigned). One block of 256 threads per (position,
        // stream) reads `hidden` floats of `x` and of `w` and writes `hidden` to `out`, all
        // checked.
        unsafe { self.norm.launch(((batch * hc) as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    /// One row of a matrix product for every position, then `act`: 0 keeps the sum, 1 gives
    /// `silu(sum * scale)`, 2 gives `sigmoid(sum)`.
    #[allow(clippy::too_many_arguments)]
    fn matvec_into(
        &self,
        w: Floats,
        x: Floats,
        out: Floats,
        rows: usize,
        cols: usize,
        scale: f32,
        act: u32,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "hc_matvec";
        if rows == 0 || cols == 0 || batch == 0 || batch >= 1 << 16 || rows > u32::MAX as usize || act > 2 {
            return refuse(
                what,
                format!("{rows} by {cols} for {batch} positions, act {act}; at most {} positions", (1 << 16) - 1),
            );
        }
        w.check(self.dev, what, rows * cols)?;
        x.check(self.dev, what, batch * cols)?;
        out.check(self.dev, what, batch * rows)?;
        if w.overlaps(&out) || x.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let (mut pw, mut px, mut po) = (w.address(), x.address(), out.address());
        let (mut r, mut c, mut s, mut a, mut b) = (rows as u32, cols as u32, scale, act, batch as u32);
        if cols <= 256 {
            let mut args = [
                ptr(&mut pw),
                ptr(&mut px),
                ptr(&mut po),
                num(&mut r),
                num(&mut c),
                real(&mut s),
                num(&mut a),
                num(&mut b),
            ];
            let grid_x = (rows as u32).div_ceil(256);
            let grid_y = (batch as u32).div_ceil(8);
            // SAFETY: the arguments match hc_matvec_narrow(const float*, const float*, float*,
            // unsigned, unsigned, float, unsigned, unsigned). `cols <= 256` fits the 8x256
            // shared input tile; every row and batch index is bounds-checked against `rows` and
            // `batch` and the buffers were checked above.
            unsafe { self.matvec_narrow.launch((grid_x, grid_y, 1), (256, 1, 1), &mut args) }
        } else {
            let mut wide = u32::from(cols.is_multiple_of(4) && pw.is_multiple_of(16) && px.is_multiple_of(16));
            let mut args = [
                ptr(&mut pw),
                ptr(&mut px),
                ptr(&mut po),
                num(&mut r),
                num(&mut c),
                real(&mut s),
                num(&mut a),
                num(&mut b),
                num(&mut wide),
            ];
            let grid_y = (batch as u32).div_ceil(8);
            // SAFETY: the arguments match hc_matvec_wide(const float*, const float*, float*,
            // unsigned, unsigned, float, unsigned, unsigned, unsigned). One block of 256 threads
            // computes one row across up to 8 positions, using 16-byte float4 loads only when
            // `wide == 1` confirms alignment and divisibility by 4, all within the checked extents.
            unsafe { self.matvec_wide.launch((rows as u32, grid_y, 1), (256, 1, 1), &mut args) }
        }
    }

    /// `out[i] = (1 / hc) * sum over g of weights[g * hidden + i] * normed[g * hidden + i]`,
    /// for each position.
    fn mean_into(
        &self,
        weights: Floats,
        normed: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "hc_mean";
        if hc == 0 || hidden == 0 || batch == 0 {
            return refuse(what, format!("{hc} streams of {hidden} for {batch} positions"));
        }
        weights.check(self.dev, what, batch * hc * hidden)?;
        normed.check(self.dev, what, batch * hc * hidden)?;
        out.check(self.dev, what, batch * hidden)?;
        if weights.overlaps(&out) || normed.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let (mut pw, mut pn, mut po, mut s, mut h, mut b) =
            (weights.address(), normed.address(), out.address(), hc as u32, hidden as u32, batch as u32);
        let mut args = [ptr(&mut pw), ptr(&mut pn), ptr(&mut po), num(&mut s), num(&mut h), num(&mut b)];
        // SAFETY: the arguments match hc_mean(const float*, const float*, float*, unsigned,
        // unsigned, unsigned); it reads batch * hc * hidden floats of each input and writes
        // batch * hidden floats of `out`, all checked.
        unsafe { self.mean.launch(grid(batch * hidden), (256, 1, 1), &mut args) }
    }

    /// The normalization, the low-rank mixing and the stream average of one mixer, for
    /// `batch` positions. `down` is `[lowrank, hc*hidden]`, `up` is `[hc*hidden, lowrank]`.
    #[allow(clippy::too_many_arguments)]
    pub fn mix(
        &self,
        hyper: Floats,
        norm_weight: Floats,
        down: Floats,
        up: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        lowrank: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let what = "hyperconn::mix";
        if hc == 0 || hidden == 0 || lowrank == 0 || batch == 0 {
            return refuse(what, format!("{hc} streams of {hidden} through {lowrank} for {batch} positions"));
        }
        hyper.check(self.dev, what, batch * hc * hidden)?;
        out.check(self.dev, what, batch * hidden)?;
        norm_weight.check(self.dev, what, hc * hidden)?;
        down.check(self.dev, what, lowrank * hc * hidden)?;
        up.check(self.dev, what, hc * hidden * lowrank)?;
        if hyper.overlaps(&out) || norm_weight.overlaps(&out) || down.overlaps(&out) || up.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let (normed, low, weights) = {
            let mut s = self.scratch.borrow_mut();
            let normed = self.ensure_buf(&mut s.normed, batch * hc * hidden * 4)?;
            let low = self.ensure_buf(&mut s.aux, batch * lowrank * 4)?;
            let weights = self.ensure_buf(&mut s.weights, batch * hc * hidden * 4)?;
            (normed, low, weights)
        };
        self.norm_into(hyper, norm_weight, Floats::first(&normed, batch * hc * hidden), hc, hidden, batch, eps)?;
        self.matvec_into(
            down,
            Floats::first(&normed, batch * hc * hidden),
            Floats::first(&low, batch * lowrank),
            lowrank,
            hc * hidden,
            1.0 / hc as f32,
            1,
            batch,
        )?;
        self.matvec_into(
            up,
            Floats::first(&low, batch * lowrank),
            Floats::first(&weights, batch * hc * hidden),
            hc * hidden,
            lowrank,
            1.0,
            2,
            batch,
        )?;
        self.mean_into(
            Floats::first(&weights, batch * hc * hidden),
            Floats::first(&normed, batch * hc * hidden),
            out,
            hc,
            hidden,
            batch,
        )
    }

    /// A sublayer output written back into every stream, for `batch` positions. `block` is
    /// `[hc, hc*hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn inject(
        &self,
        hyper: Floats,
        y: Floats,
        norm_weight: Floats,
        block: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        let what = "hyperconn::inject";
        if hc == 0 || hidden == 0 || batch == 0 {
            return refuse(what, format!("{hc} streams of {hidden} for {batch} positions"));
        }
        hyper.check(self.dev, what, batch * hc * hidden)?;
        y.check(self.dev, what, batch * hidden)?;
        out.check(self.dev, what, batch * hc * hidden)?;
        norm_weight.check(self.dev, what, hc * hidden)?;
        block.check(self.dev, what, hc * hc * hidden)?;
        if hyper.overlaps(&out) || y.overlaps(&out) || norm_weight.overlaps(&out) || block.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let (normed, logits) = {
            let mut s = self.scratch.borrow_mut();
            let normed = self.ensure_buf(&mut s.normed, batch * hc * hidden * 4)?;
            let logits = self.ensure_buf(&mut s.aux, batch * hc * 4)?;
            (normed, logits)
        };
        self.norm_into(hyper, norm_weight, Floats::first(&normed, batch * hc * hidden), hc, hidden, batch, eps)?;
        self.matvec_into(
            block,
            Floats::first(&normed, batch * hc * hidden),
            Floats::first(&logits, batch * hc),
            hc,
            hc * hidden,
            1.0,
            0,
            batch,
        )?;
        let (mut ph, mut py, mut pl, mut po) = (hyper.address(), y.address(), logits.handle, out.address());
        let (mut s, mut h, mut b) = (hc as u32, hidden as u32, batch as u32);
        let mut args = [ptr(&mut ph), ptr(&mut py), ptr(&mut pl), ptr(&mut po), num(&mut s), num(&mut h), num(&mut b)];
        // SAFETY: the arguments match hc_inject(const float*, const float*, const float*,
        // float*, unsigned, unsigned, unsigned). It reads batch * hc * hidden floats of
        // `hyper`, batch * hidden of `y` and batch * hc of the logits, and writes
        // batch * hc * hidden floats of `out`, all checked.
        unsafe { self.inject.launch(grid(batch * hc * hidden), (256, 1, 1), &mut args) }
    }

    /// Applies `act` in place to `x`: `1` = `silu(v * scale)`, `2` = `sigmoid(v)`.
    pub fn apply_act_inplace(&self, x: Floats, scale: f32, act: u32) -> Result<(), CudaError> {
        let what = "hc_act_inplace";
        if x.len == 0 || act > 2 {
            return refuse(what, format!("{} elements, act {act}", x.len));
        }
        x.check(self.dev, what, x.len)?;
        let (mut px, mut s, mut a, mut n) = (x.address(), scale, act, x.len as u64);
        let mut args = [ptr(&mut px), real(&mut s), num(&mut a), &mut n as *mut u64 as *mut c_void];
        // SAFETY: the arguments match hc_act_inplace(float*, float, unsigned, unsigned long long);
        // `x` holds `n` floats, verified above.
        unsafe { self.act_inplace.launch(grid(x.len), (256, 1, 1), &mut args) }
    }

    /// Public entry to `hc_mean` for BF16 mixer projection paths.
    pub fn mean(
        &self,
        weights: Floats,
        normed: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        self.mean_into(weights, normed, out, hc, hidden, batch)
    }

    /// Fused BF16 `down` + optional `block` projection with `silu(sum / hc)` on the first
    /// `lowrank` rows and raw logits on the trailing `block_rows` rows (`0` or `hc`).
    #[allow(clippy::too_many_arguments)]
    pub fn down_block_silu_bf16(
        &self,
        w: &Buffer,
        normed: Floats,
        low: Floats,
        logits: Option<Floats>,
        lowrank: usize,
        block_rows: usize,
        cols: usize,
        hc: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "hc_down_block_silu_bf16";
        let total_rows = lowrank + block_rows;
        if lowrank == 0 || cols == 0 || hc == 0 || batch == 0 {
            return refuse(what, format!("lowrank {lowrank}, cols {cols}, hc {hc}, batch {batch}"));
        }
        let have = self.dev.size_of(w).map_err(|e| CudaError::Refused(e.to_string()))?;
        let need = total_rows * cols * 2;
        if have < need {
            return refuse(what, format!("weight buffer has {have} bytes, need {need}"));
        }
        normed.check(self.dev, what, batch * cols)?;
        low.check(self.dev, what, batch * lowrank)?;
        let logits_addr = match (block_rows > 0, logits) {
            (true, Some(l)) => {
                l.check(self.dev, what, batch * block_rows)?;
                l.address()
            }
            (false, _) => low.address(),
            (true, None) => return refuse(what, "block_rows > 0 requires a logits output buffer".into()),
        };
        let (mut pw, mut px, mut pl, mut plog) = (w.handle, normed.address(), low.address(), logits_addr);
        let (mut lr, mut br, mut c, mut h, mut b) =
            (lowrank as u32, block_rows as u32, cols as u32, hc as u32, batch as u32);
        let mut args = [
            ptr(&mut pw),
            ptr(&mut px),
            ptr(&mut pl),
            ptr(&mut plog),
            num(&mut lr),
            num(&mut br),
            num(&mut c),
            num(&mut h),
            num(&mut b),
        ];
        let grid_y = (batch as u32).div_ceil(8);
        if batch > 1 && total_rows >= 64 {
            let grid_x = (total_rows as u32).div_ceil(2);
            // SAFETY: arguments match hc_down_block_silu_bf16_r2(...); every buffer extent was
            // checked above and the kernel bounds-checks `row0 + r < total_rows`.
            return unsafe { self.down_block_silu_bf16_r2.launch((grid_x, grid_y, 1), (256, 1, 1), &mut args) };
        }
        // SAFETY: arguments match hc_down_block_silu_bf16(...); every buffer extent was checked above.
        unsafe { self.down_block_silu_bf16.launch((total_rows as u32, grid_y, 1), (128, 1, 1), &mut args) }
    }

    /// Fused BF16 `up` projection + `sigmoid` + weighted stream mean directly into `out[batch, hidden]`.
    #[allow(clippy::too_many_arguments)]
    pub fn up_sigmoid_mean_bf16(
        &self,
        up: &Buffer,
        low: Floats,
        normed: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        lowrank: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "hc_up_sigmoid_mean_bf16";
        if hc == 0 || hc > 8 || hidden == 0 || lowrank == 0 || batch == 0 {
            return refuse(what, format!("hc {hc}, hidden {hidden}, lowrank {lowrank}, batch {batch}"));
        }
        let have = self.dev.size_of(up).map_err(|e| CudaError::Refused(e.to_string()))?;
        let need = hc * hidden * lowrank * 2;
        if have < need {
            return refuse(what, format!("up buffer has {have} bytes, need {need}"));
        }
        low.check(self.dev, what, batch * lowrank)?;
        normed.check(self.dev, what, batch * hc * hidden)?;
        out.check(self.dev, what, batch * hidden)?;
        let (mut pu, mut pl, mut pn, mut po) = (up.handle, low.address(), normed.address(), out.address());
        let grid_y = (batch as u32).div_ceil(8);
        if batch > 1 && hc == 4 && lowrank == 256 && pu.is_multiple_of(16) && pl.is_multiple_of(16) {
            let grid_x = ((hidden as u64 * 16).div_ceil(128)) as u32;
            let (mut h, mut b) = (hidden as u32, batch as u32);
            let mut args = [ptr(&mut pu), ptr(&mut pl), ptr(&mut pn), ptr(&mut po), num(&mut h), num(&mut b)];
            // SAFETY: arguments match hc_up_sigmoid_mean_bf16_4_256(const unsigned short*, const
            // float*, const float*, float*, unsigned, unsigned). `hc == 4`, `lowrank == 256`,
            // 16-byte alignment on `up` and `low`, and all buffer extents were verified above.
            return unsafe { self.up_sigmoid_mean_bf16_4_256.launch((grid_x, grid_y, 1), (128, 1, 1), &mut args) };
        }
        let segs: u32 = if batch > 1 && hc == 4 && lowrank == 256 {
            8
        } else if lowrank >= 256 {
            32
        } else if lowrank >= 128 {
            16
        } else {
            8
        };
        let grid_x = ((hidden as u64 * segs as u64).div_ceil(256)) as u32;
        let (mut s, mut h, mut lr, mut b, mut sg) = (hc as u32, hidden as u32, lowrank as u32, batch as u32, segs);
        let mut args = [
            ptr(&mut pu),
            ptr(&mut pl),
            ptr(&mut pn),
            ptr(&mut po),
            num(&mut s),
            num(&mut h),
            num(&mut lr),
            num(&mut b),
            num(&mut sg),
        ];
        // SAFETY: arguments match hc_up_sigmoid_mean_bf16(...); every buffer extent and hc <= 8
        // were verified above.
        unsafe { self.up_sigmoid_mean_bf16.launch((grid_x, grid_y, 1), (256, 1, 1), &mut args) }
    }

    /// Fused tensor-core BF16 `up` projection + `sigmoid` + weighted stream mean directly into
    /// `out[batch, hidden]` for wide prefill batches (`hidden % 16 == 0`, `lowrank % 16 == 0`,
    /// 16-byte aligned `up`), avoiding the `[batch, hc * hidden]` intermediate DRAM buffer.
    #[allow(clippy::too_many_arguments)]
    pub fn up_sigmoid_mean_bf16_wide(
        &self,
        up: &Buffer,
        low: Floats,
        normed: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        lowrank: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "hc_up_sigmoid_mean_bf16_wide";
        if hc == 0 || hidden == 0 || lowrank == 0 || batch == 0 {
            return refuse(what, format!("hc {hc}, hidden {hidden}, lowrank {lowrank}, batch {batch}"));
        }
        if !hidden.is_multiple_of(16) || !lowrank.is_multiple_of(16) {
            return refuse(what, format!("hidden {hidden} and lowrank {lowrank} must be multiples of 16"));
        }
        if !up.handle.is_multiple_of(16) {
            return refuse(what, "up buffer must be 16-byte aligned".into());
        }
        let have = self.dev.size_of(up).map_err(|e| CudaError::Refused(e.to_string()))?;
        let need = hc * hidden * lowrank * 2;
        if have < need {
            return refuse(what, format!("up buffer has {have} bytes, need {need}"));
        }
        low.check(self.dev, what, batch * lowrank)?;
        normed.check(self.dev, what, batch * hc * hidden)?;
        out.check(self.dev, what, batch * hidden)?;
        if low.overlaps(&out) || normed.overlaps(&out) || up.handle == out.buffer.handle {
            return refuse(what, "the output overlaps an input".into());
        }
        let (mut pu, mut pl, mut pn, mut po) = (up.handle, low.address(), normed.address(), out.address());
        let (mut s, mut h, mut lr, mut b) = (hc as u32, hidden as u32, lowrank as u32, batch as u32);
        let mut args = [
            ptr(&mut pu),
            ptr(&mut pl),
            ptr(&mut pn),
            ptr(&mut po),
            num(&mut s),
            num(&mut h),
            num(&mut lr),
            num(&mut b),
        ];
        let grid_x = (hidden as u32).div_ceil(64);
        let grid_y = (batch as u32).div_ceil(64);
        // SAFETY: arguments match hc_up_sigmoid_mean_bf16_wide(const unsigned short*, const float*,
        // const float*, float*, unsigned x4). 16-byte alignment on `up`, divisibility of `hidden`
        // and `lowrank` by 16, and all buffer extents were verified above.
        unsafe { self.up_sigmoid_mean_bf16_wide.launch((grid_x, grid_y, 1), (256, 1, 1), &mut args) }
    }

    /// Splits a fused `[batch, lowrank + block_rows]` prefill projection into `low` (`silu(v / hc)`)
    /// and `logits` (`[batch, block_rows]`).
    #[allow(clippy::too_many_arguments)]
    pub fn split_down_block_silu(
        &self,
        fused: Floats,
        low: Floats,
        logits: Floats,
        lowrank: usize,
        block_rows: usize,
        hc: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "hc_split_down_block_silu";
        let total_rows = lowrank + block_rows;
        if lowrank == 0 || block_rows == 0 || hc == 0 || batch == 0 {
            return refuse(what, format!("lowrank {lowrank}, block_rows {block_rows}, hc {hc}, batch {batch}"));
        }
        fused.check(self.dev, what, batch * total_rows)?;
        low.check(self.dev, what, batch * lowrank)?;
        logits.check(self.dev, what, batch * block_rows)?;
        let (mut pf, mut pl, mut plog) = (fused.address(), low.address(), logits.address());
        let (mut lr, mut br, mut h, mut b) = (lowrank as u32, block_rows as u32, hc as u32, batch as u32);
        let mut args =
            [ptr(&mut pf), ptr(&mut pl), ptr(&mut plog), num(&mut lr), num(&mut br), num(&mut h), num(&mut b)];
        let total = (batch * total_rows) as u64;
        // SAFETY: arguments match hc_split_down_block_silu(const float*, float*, float*, unsigned x4).
        unsafe { self.split_down_block_silu.launch((total.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Public entry to `hc_inject` given precomputed `logits[batch, hc]`.
    #[allow(clippy::too_many_arguments)]
    pub fn inject_logits(
        &self,
        hyper: Floats,
        y: Floats,
        logits: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "hc_inject";
        if hc == 0 || hidden == 0 || batch == 0 {
            return refuse(what, format!("{hc} streams of {hidden} for {batch} positions"));
        }
        hyper.check(self.dev, what, batch * hc * hidden)?;
        y.check(self.dev, what, batch * hidden)?;
        logits.check(self.dev, what, batch * hc)?;
        out.check(self.dev, what, batch * hc * hidden)?;
        if hyper.overlaps(&out) || y.overlaps(&out) || logits.overlaps(&out) {
            return refuse(what, "the output overlaps an input".into());
        }
        let (mut ph, mut py, mut pl, mut po) = (hyper.address(), y.address(), logits.address(), out.address());
        let (mut s, mut h, mut b) = (hc as u32, hidden as u32, batch as u32);
        let mut args = [ptr(&mut ph), ptr(&mut py), ptr(&mut pl), ptr(&mut po), num(&mut s), num(&mut h), num(&mut b)];
        // SAFETY: the arguments match hc_inject(const float*, const float*, const float*, float*,
        // unsigned, unsigned, unsigned); every buffer extent was checked above.
        unsafe { self.inject.launch(grid(batch * hc * hidden), (256, 1, 1), &mut args) }
    }

    /// The final mixer, which has no injection path: the same arithmetic as `mix`.
    #[allow(clippy::too_many_arguments)]
    pub fn final_mix(
        &self,
        hyper: Floats,
        norm_weight: Floats,
        down: Floats,
        up: Floats,
        out: Floats,
        hc: usize,
        hidden: usize,
        lowrank: usize,
        batch: usize,
        eps: f32,
    ) -> Result<(), CudaError> {
        self.mix(hyper, norm_weight, down, up, out, hc, hidden, lowrank, batch, eps)
    }
}

//! Four-stream hyper-connections on the device. Each entry point mirrors one function of
//! `dluth_kernels::hyperconn`, which stays the reference: the streams are normalized with
//! `1 + weight`, mixed through the low-rank bottleneck, and updated from the sublayer.

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::module::{Kernel, Module};
use dluth_core::Backend;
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

/// The hyper-connection kernels of a loaded module.
pub struct Hyper<'m> {
    dev: &'m CudaDevice,
    init: Kernel<'m>,
    norm: Kernel<'m>,
    matvec: Kernel<'m>,
    mean: Kernel<'m>,
    inject: Kernel<'m>,
}

impl<'m> Hyper<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(Hyper {
            dev,
            init: module.kernel("hc_init_streams")?,
            norm: module.kernel("hc_group_norm")?,
            matvec: module.kernel("hc_matvec")?,
            mean: module.kernel("hc_mean")?,
            inject: module.kernel("hc_inject")?,
        })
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
        // SAFETY: the arguments match hc_matvec(const float*, const float*, float*, unsigned,
        // unsigned, float, unsigned, unsigned). One block of 256 threads per (position, row)
        // reads `cols` floats of the row and of the position and writes one float to `out`,
        // all checked.
        unsafe { self.matvec.launch((rows as u32, batch as u32, 1), (256, 1, 1), &mut args) }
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
        let allocated = [
            self.dev.alloc(batch * hc * hidden * 4).map_err(|e| CudaError::Refused(e.to_string())),
            self.dev.alloc(batch * lowrank * 4).map_err(|e| CudaError::Refused(e.to_string())),
            self.dev.alloc(batch * hc * hidden * 4).map_err(|e| CudaError::Refused(e.to_string())),
        ];
        if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
            let why = e.to_string();
            for buffer in allocated.into_iter().flatten() {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(why));
        }
        let [normed, low, weights] = allocated.map(|r| r.expect("checked above"));
        let result = (|| {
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
        })();
        for buffer in [normed, low, weights] {
            let _ = self.dev.free(buffer);
        }
        result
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
        let allocated = [
            self.dev.alloc(batch * hc * hidden * 4).map_err(|e| CudaError::Refused(e.to_string())),
            self.dev.alloc(batch * hc * 4).map_err(|e| CudaError::Refused(e.to_string())),
        ];
        if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
            let why = e.to_string();
            for buffer in allocated.into_iter().flatten() {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(why));
        }
        let [normed, logits] = allocated.map(|r| r.expect("checked above"));
        let result = (|| {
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
            let mut args =
                [ptr(&mut ph), ptr(&mut py), ptr(&mut pl), ptr(&mut po), num(&mut s), num(&mut h), num(&mut b)];
            // SAFETY: the arguments match hc_inject(const float*, const float*, const float*,
            // float*, unsigned, unsigned, unsigned). It reads batch * hc * hidden floats of
            // `hyper`, batch * hidden of `y` and batch * hc of the logits, and writes
            // batch * hc * hidden floats of `out`, all checked.
            unsafe { self.inject.launch(grid(batch * hc * hidden), (256, 1, 1), &mut args) }
        })();
        for buffer in [normed, logits] {
            let _ = self.dev.free(buffer);
        }
        result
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

//! Gated DeltaNet on the device: the causal convolution over the q/k/v channels with its
//! rolling ring, the delta-rule state of one chunk, and the gated normalization. The
//! reference is `dluth_kernels::gdn`, which these entry points mirror operation for
//! operation.

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::module::{Kernel, Module};
use dluth_core::{Backend, Buffer};
use std::ffi::c_void;

pub use dluth_kernels::gdn::Dims;

/// Most consecutive positions one convolution or one recurrent launch takes. A caller with
/// a longer run splits it: the ring and the state are the same between launches.
pub const MAX_CHUNK: usize = 32;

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

/// The Gated DeltaNet kernels of a loaded module.
pub struct Gdn<'m> {
    dev: &'m CudaDevice,
    conv: Kernel<'m>,
    recurrent: Kernel<'m>,
    gated_norm: Kernel<'m>,
}

impl<'m> Gdn<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(Gdn {
            dev,
            conv: module.kernel("gdn_conv_step")?,
            recurrent: module.kernel("gdn_recurrent_step")?,
            gated_norm: module.kernel("gdn_gated_norm")?,
        })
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
        let (mut px, mut pr, mut pw, mut po) = (x.address(), ring.address(), weight.address(), out.address());
        let (mut c, mut n, mut p, mut b, mut s) =
            (channels as u32, d.kernel as u32, pos, batch as u32, Self::slots(d) as u32);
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
        ];
        // SAFETY: the arguments match gdn_conv_step(const float*, float*, const float*,
        // float*, unsigned, unsigned, unsigned long long, unsigned, unsigned). One thread per
        // channel reads `kernel` floats of its weights and batch * channels floats of `x`,
        // reads the ring (checked to hold channels * slots floats) and writes batch * channels
        // floats of `out` and of the ring, all checked.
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
        // float*, unsigned, unsigned, float, unsigned). One block of 256 threads per
        // (position, head) reads `v_dim` floats of `x`, of `gate` and of `weight` and writes
        // `v_dim` to `out`, all checked.
        unsafe { self.gated_norm.launch(((batch * heads) as u32, 1, 1), (256, 1, 1), &mut args) }
    }
}

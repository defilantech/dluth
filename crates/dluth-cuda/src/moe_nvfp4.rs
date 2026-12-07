//! GPU-side softmax top-k routing and ModelOpt NVFP4 routed MoE decode kernels.
//!
//! `route_topk` matches `dluth_kernels::router::softmax_topk` and keeps the chosen expert
//! ids and weights on the device (eliminating per-layer host round-trips for both BF16 and
//! NVFP4 Qwen4 layers). `decode_routed` runs the NVFP4 gate/up/SwiGLU and weighted down
//! projections directly from those device buffers with zero per-step allocations.

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::module::{Kernel, Module};
use dluth_core::{e2m1_to_f32, e4m3_to_f32, Backend, Buffer};
use dluth_kernels::moe::Dims;
use std::ffi::c_void;

/// Threads that share a row, a power of two up to 32.
const SEGS: u32 = 16;

/// Limits of `router_softmax_topk`'s shared memory tables.
pub const MAX_ROUTER_EXPERTS: usize = 1024;
pub const MAX_ROUTER_TOPK: usize = 64;

fn refuse<T>(what: &str, why: String) -> Result<T, CudaError> {
    Err(CudaError::Refused(format!("{what}: {why}")))
}

fn ptr(p: &mut u64) -> *mut c_void {
    p as *mut u64 as *mut c_void
}
fn num(p: &mut u32) -> *mut c_void {
    p as *mut u32 as *mut c_void
}

fn blocks(rows: usize) -> u32 {
    ((rows as u64 * SEGS as u64).div_ceil(256)) as u32
}

/// Contiguous device buffers for one layer's NVFP4 routed experts, packed across all
/// `dims.experts` experts in expert order.
pub struct PackedLayer {
    pub gate_codes: Buffer,
    pub gate_scales: Buffer,
    pub gate_scale2: Buffer,
    pub up_codes: Buffer,
    pub up_scales: Buffer,
    pub up_scale2: Buffer,
    pub down_codes: Buffer,
    pub down_scales: Buffer,
    pub down_scale2: Buffer,
}

impl PackedLayer {
    pub fn buffers(&self) -> [Buffer; 9] {
        [
            self.gate_codes,
            self.gate_scales,
            self.gate_scale2,
            self.up_codes,
            self.up_scales,
            self.up_scale2,
            self.down_codes,
            self.down_scales,
            self.down_scale2,
        ]
    }
}

/// The GPU router and NVFP4 MoE kernels of a loaded module, with the lookup tables they read.
pub struct MoeNvfp4<'m> {
    dev: &'m CudaDevice,
    router_topk: Kernel<'m>,
    gate_up: Kernel<'m>,
    down_sum: Kernel<'m>,
    /// The 256 values of an E4M3 byte, as floats.
    e4m3: Buffer,
    /// For each possible byte of 4-bit codes, the values of its two codes, earlier weight first.
    pairs: Buffer,
}

impl<'m> MoeNvfp4<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        let store = |floats: Vec<f32>| -> Result<Buffer, CudaError> {
            let bytes: Vec<u8> = floats.iter().flat_map(|f| f.to_le_bytes()).collect();
            let buf = dev.alloc(bytes.len()).map_err(|e| CudaError::Device(e.to_string()))?;
            if let Err(e) = dev.upload(&buf, &bytes) {
                let _ = dev.free(buf);
                return Err(CudaError::Device(e.to_string()));
            }
            Ok(buf)
        };
        let e4m3 = store((0..=255u8).map(e4m3_to_f32).collect())?;
        let pairs =
            match store((0..=255u8).flat_map(|byte| [e2m1_to_f32(byte & 0xF), e2m1_to_f32(byte >> 4)]).collect()) {
                Ok(p) => p,
                Err(e) => {
                    let _ = dev.free(e4m3);
                    return Err(e);
                }
            };
        Ok(MoeNvfp4 {
            dev,
            router_topk: module.kernel("router_softmax_topk")?,
            gate_up: module.kernel("moe_nvfp4_gate_up_swiglu")?,
            down_sum: module.kernel("moe_nvfp4_down_sum")?,
            e4m3,
            pairs,
        })
    }

    /// Runs Qwen4's softmax top-k selection on the device, writing `top_k` zero token indices,
    /// ascending expert ids, and renormalized weights into caller-owned device buffers.
    pub fn route_topk(
        &self,
        logits: Floats,
        out_tokens: &Buffer,
        out_ids: &Buffer,
        out_weights: &Buffer,
        experts: usize,
        top_k: usize,
    ) -> Result<(), CudaError> {
        let what = "router_softmax_topk";
        if experts == 0 || experts > MAX_ROUTER_EXPERTS || top_k == 0 || top_k > experts || top_k > MAX_ROUTER_TOPK {
            return refuse(
                what,
                format!("{top_k} of {experts} experts (max {MAX_ROUTER_TOPK} of {MAX_ROUTER_EXPERTS})"),
            );
        }
        logits.check(self.dev, what, experts)?;
        let need = top_k * 4;
        for (name, buf) in [("out_tokens", out_tokens), ("out_ids", out_ids), ("out_weights", out_weights)] {
            let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
            if have < need {
                return refuse(what, format!("{name} has {have} bytes for {top_k} entries"));
            }
        }
        let (mut pl, mut pt, mut pi, mut pw) =
            (logits.address(), out_tokens.handle, out_ids.handle, out_weights.handle);
        let (mut n, mut k) = (experts as u32, top_k as u32);
        let mut args = [ptr(&mut pl), ptr(&mut pt), ptr(&mut pi), ptr(&mut pw), num(&mut n), num(&mut k)];
        // SAFETY: the arguments match router_softmax_topk(const float*, unsigned*, unsigned*,
        // float*, unsigned, unsigned). One block of 256 threads reads `experts` logits
        // (bounded to MAX_ROUTER_EXPERTS) and writes `top_k` entries (bounded to MAX_ROUTER_TOPK)
        // to each output buffer, all checked above.
        unsafe { self.router_topk.launch((1, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Runs the NVFP4 routed experts for one token using `expert_ids` and `expert_weights`
    /// already on the device (from `route_topk`). Writes the routed sum to `out`.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_routed(
        &self,
        d: Dims,
        layer: &PackedLayer,
        x: Floats,
        expert_ids: &Buffer,
        expert_weights: &Buffer,
        gated: &Buffer,
        top_k: usize,
        out: Floats,
    ) -> Result<(), CudaError> {
        let what = "moe_nvfp4::decode_routed";
        if d.hidden == 0
            || d.experts == 0
            || d.intermediate == 0
            || !d.hidden.is_multiple_of(16)
            || !d.intermediate.is_multiple_of(16)
        {
            return refuse(
                what,
                format!("hidden {} and intermediate {} must be positive multiples of 16", d.hidden, d.intermediate),
            );
        }
        if top_k == 0 || top_k > d.experts || top_k > MAX_ROUTER_TOPK {
            return refuse(what, format!("top_k {top_k} for {} experts", d.experts));
        }
        x.check(self.dev, what, d.hidden)?;
        out.check(self.dev, what, d.hidden)?;
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        if !x.address().is_multiple_of(16) || !gated.handle.is_multiple_of(16) {
            return refuse(what, "x and gated must be 16-byte aligned".into());
        }
        let check_buf = |name: &str, buf: &Buffer, need: usize| -> Result<(), CudaError> {
            let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
            if have < need {
                return refuse(what, format!("{name} has {have} bytes, need {need}"));
            }
            Ok(())
        };
        let gu_codes = d.experts * d.intermediate * (d.hidden / 2);
        let gu_scales = d.experts * d.intermediate * (d.hidden / 16);
        let dn_codes = d.experts * d.hidden * (d.intermediate / 2);
        let dn_scales = d.experts * d.hidden * (d.intermediate / 16);
        let scale2_bytes = d.experts * 4;
        check_buf("gate_codes", &layer.gate_codes, gu_codes)?;
        check_buf("gate_scales", &layer.gate_scales, gu_scales)?;
        check_buf("gate_scale2", &layer.gate_scale2, scale2_bytes)?;
        check_buf("up_codes", &layer.up_codes, gu_codes)?;
        check_buf("up_scales", &layer.up_scales, gu_scales)?;
        check_buf("up_scale2", &layer.up_scale2, scale2_bytes)?;
        check_buf("down_codes", &layer.down_codes, dn_codes)?;
        check_buf("down_scales", &layer.down_scales, dn_scales)?;
        check_buf("down_scale2", &layer.down_scale2, scale2_bytes)?;
        check_buf("expert_ids", expert_ids, top_k * 4)?;
        check_buf("expert_weights", expert_weights, top_k * 4)?;
        check_buf("gated", gated, top_k * d.intermediate * 4)?;

        let (mut pgc, mut pgs, mut pgs2) =
            (layer.gate_codes.handle, layer.gate_scales.handle, layer.gate_scale2.handle);
        let (mut puc, mut pus, mut pus2) = (layer.up_codes.handle, layer.up_scales.handle, layer.up_scale2.handle);
        let (mut pe4, mut ppairs, mut px) = (self.e4m3.handle, self.pairs.handle, x.address());
        let (mut pids, mut pgated) = (expert_ids.handle, gated.handle);
        let (mut inter, mut hidden, mut segs) = (d.intermediate as u32, d.hidden as u32, SEGS);
        let mut args = [
            ptr(&mut pgc),
            ptr(&mut pgs),
            ptr(&mut pgs2),
            ptr(&mut puc),
            ptr(&mut pus),
            ptr(&mut pus2),
            ptr(&mut pe4),
            ptr(&mut ppairs),
            ptr(&mut px),
            ptr(&mut pids),
            ptr(&mut pgated),
            num(&mut inter),
            num(&mut hidden),
            num(&mut segs),
        ];
        // SAFETY: the arguments match moe_nvfp4_gate_up_swiglu(...). Every buffer extent,
        // 16-byte alignment on `x` and `gated`, and 8-byte alignment on packed code rows was
        // verified above; `expert_ids` holds indices in `0..d.experts` written by `route_topk`.
        unsafe { self.gate_up.launch((blocks(d.intermediate), top_k as u32, 1), (256, 1, 1), &mut args)? };

        let (mut pdc, mut pds, mut pds2) =
            (layer.down_codes.handle, layer.down_scales.handle, layer.down_scale2.handle);
        let (mut pe4, mut ppairs, mut pgated) = (self.e4m3.handle, self.pairs.handle, gated.handle);
        let (mut pids, mut pweights, mut pout) = (expert_ids.handle, expert_weights.handle, out.address());
        let (mut rows, mut cols, mut k, mut segs) = (d.hidden as u32, d.intermediate as u32, top_k as u32, SEGS);
        let mut args = [
            ptr(&mut pdc),
            ptr(&mut pds),
            ptr(&mut pds2),
            ptr(&mut pe4),
            ptr(&mut ppairs),
            ptr(&mut pgated),
            ptr(&mut pids),
            ptr(&mut pweights),
            ptr(&mut pout),
            num(&mut rows),
            num(&mut cols),
            num(&mut k),
            num(&mut segs),
        ];
        // SAFETY: the arguments match moe_nvfp4_down_sum(...). Every buffer extent and
        // alignment was verified above, and each block writes its own disjoint rows of `out`.
        unsafe { self.down_sum.launch((blocks(d.hidden), 1, 1), (256, 1, 1), &mut args) }
    }
}

impl Drop for MoeNvfp4<'_> {
    fn drop(&mut self) {
        let _ = self.dev.synchronize();
        let _ = self.dev.free(self.e4m3);
        let _ = self.dev.free(self.pairs);
    }
}

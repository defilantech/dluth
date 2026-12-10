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
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;

/// Threads that share a row, a power of two up to 32.
const SEGS: u32 = 16;
const GROUP_VECTORS: usize = 8;
const JOB_WORDS: usize = 2 + 2 * GROUP_VECTORS;
const MMA_VECTORS: usize = 16;
const MMA_JOB_WORDS: usize = 2 + 2 * MMA_VECTORS;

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

/// Reusable device-side scratch buffers for zero-sync NVFP4 MMA prefill.
#[derive(Default)]
struct PrefillScratch {
    slots: [Option<Buffer>; 12],
}

impl PrefillScratch {
    fn ensure(&mut self, dev: &CudaDevice, idx: usize, bytes: usize) -> Result<Buffer, CudaError> {
        let bytes = bytes.max(4);
        if let Some(buf) = self.slots[idx] {
            if buf.bytes >= bytes {
                return Ok(buf);
            }
            let _ = dev.synchronize();
            let _ = dev.free(buf);
            self.slots[idx] = None;
        }
        let buf = dev.alloc(bytes).map_err(|e| CudaError::Device(e.to_string()))?;
        self.slots[idx] = Some(buf);
        Ok(buf)
    }

    fn free_all(&mut self, dev: &CudaDevice) {
        for slot in &mut self.slots {
            if let Some(buf) = slot.take() {
                let _ = dev.free(buf);
            }
        }
    }
}

/// The GPU router and NVFP4 MoE kernels of a loaded module, with the lookup tables they read.
pub struct MoeNvfp4<'m> {
    dev: &'m CudaDevice,
    router_topk: Kernel<'m>,
    gate_up: Kernel<'m>,
    down_sum: Kernel<'m>,
    gate_up_jobs: Kernel<'m>,
    down_jobs: Kernel<'m>,
    build_verify_jobs: Kernel<'m>,
    build_mma_jobs: Kernel<'m>,
    gate_up_verify_jobs: Kernel<'m>,
    down_verify_jobs: Kernel<'m>,
    quantize_acts: Kernel<'m>,
    gate_up_mma: Kernel<'m>,
    down_mma: Kernel<'m>,
    weighted_reduce: Kernel<'m>,
    /// The 256 values of an E4M3 byte, as floats.
    e4m3: Buffer,
    /// For each possible byte of 4-bit codes, the values of its two codes, earlier weight first.
    pairs: Buffer,
    prefill_scratch: RefCell<PrefillScratch>,
}

impl<'m> MoeNvfp4<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        let router_topk = module.kernel("router_softmax_topk")?;
        let gate_up = module.kernel("moe_nvfp4_gate_up_swiglu")?;
        let down_sum = module.kernel("moe_nvfp4_down_sum")?;
        let gate_up_jobs = module.kernel("moe_nvfp4_gate_up_jobs")?;
        let down_jobs = module.kernel("moe_nvfp4_down_jobs")?;
        let build_verify_jobs = module.kernel("moe_nvfp4_build_verify_jobs")?;
        let build_mma_jobs = module.kernel("moe_nvfp4_build_mma_jobs")?;
        let gate_up_verify_jobs = module.kernel("moe_nvfp4_gate_up_verify_jobs")?;
        let down_verify_jobs = module.kernel("moe_nvfp4_down_verify_jobs")?;
        let quantize_acts = module.kernel("moe_nvfp4_quantize_acts")?;
        let gate_up_mma = module.kernel("moe_nvfp4_gate_up_mma")?;
        let down_mma = module.kernel("moe_nvfp4_down_mma")?;
        let weighted_reduce = module.kernel("moe_nvfp4_weighted_reduce")?;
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
            router_topk,
            gate_up,
            down_sum,
            gate_up_jobs,
            down_jobs,
            build_verify_jobs,
            build_mma_jobs,
            gate_up_verify_jobs,
            down_verify_jobs,
            quantize_acts,
            gate_up_mma,
            down_mma,
            weighted_reduce,
            e4m3,
            pairs,
            prefill_scratch: RefCell::new(PrefillScratch::default()),
        })
    }

    /// Chooses `top_k` experts for `batch` tokens (`1..=65535`) on the device without a host
    /// round-trip. Writes `batch * top_k` entries into `out_tokens`, `out_ids`, `out_weights`.
    #[allow(clippy::too_many_arguments)]
    pub fn route_topk_batch(
        &self,
        logits: Floats,
        out_tokens: &Buffer,
        out_ids: &Buffer,
        out_weights: &Buffer,
        experts: usize,
        top_k: usize,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "router_softmax_topk";
        if batch == 0
            || batch >= 1 << 16
            || experts == 0
            || experts > MAX_ROUTER_EXPERTS
            || top_k == 0
            || top_k > experts
            || top_k > MAX_ROUTER_TOPK
        {
            return refuse(
                what,
                format!("batch {batch}, {top_k} of {experts} experts (max {MAX_ROUTER_TOPK} of {MAX_ROUTER_EXPERTS})"),
            );
        }
        logits.check(self.dev, what, batch * experts)?;
        let need = batch * top_k * 4;
        for (name, buf) in [("out_tokens", out_tokens), ("out_ids", out_ids), ("out_weights", out_weights)] {
            let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
            if have < need {
                return refuse(what, format!("{name} has {have} bytes for {} entries", batch * top_k));
            }
        }
        let (mut pl, mut pt, mut pi, mut pw) =
            (logits.address(), out_tokens.handle, out_ids.handle, out_weights.handle);
        let (mut n, mut k) = (experts as u32, top_k as u32);
        let mut args = [ptr(&mut pl), ptr(&mut pt), ptr(&mut pi), ptr(&mut pw), num(&mut n), num(&mut k)];
        // SAFETY: the arguments match router_softmax_topk(const float*, unsigned*, unsigned*,
        // float*, unsigned, unsigned). `batch` blocks of 256 threads read `batch * experts`
        // logits and write `batch * top_k` entries to each output buffer, all checked above.
        unsafe { self.router_topk.launch((batch as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    pub fn route_topk(
        &self,
        logits: Floats,
        out_tokens: &Buffer,
        out_ids: &Buffer,
        out_weights: &Buffer,
        experts: usize,
        top_k: usize,
    ) -> Result<(), CudaError> {
        self.route_topk_batch(logits, out_tokens, out_ids, out_weights, experts, top_k, 1)
    }

    /// Runs the NVFP4 routed experts for `batch` tokens (`1..=65535`) using `expert_ids` and
    /// `expert_weights` already on the device (from `route_topk_batch`). Writes `[batch, hidden]`
    /// to `out` in 2 kernel launches total.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_routed_batch(
        &self,
        d: Dims,
        layer: &PackedLayer,
        x: Floats,
        expert_ids: &Buffer,
        expert_weights: &Buffer,
        gated: &Buffer,
        top_k: usize,
        out: Floats,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "moe_nvfp4::decode_routed_batch";
        if batch == 0 || batch >= 1 << 16 {
            return refuse(what, format!("batch {batch}"));
        }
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
        x.check(self.dev, what, batch * d.hidden)?;
        out.check(self.dev, what, batch * d.hidden)?;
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
        check_buf("expert_ids", expert_ids, batch * top_k * 4)?;
        check_buf("expert_weights", expert_weights, batch * top_k * 4)?;
        check_buf("gated", gated, batch * top_k * d.intermediate * 4)?;

        let (mut pgc, mut pgs, mut pgs2) =
            (layer.gate_codes.handle, layer.gate_scales.handle, layer.gate_scale2.handle);
        let (mut puc, mut pus, mut pus2) = (layer.up_codes.handle, layer.up_scales.handle, layer.up_scale2.handle);
        let (mut pe4, mut ppairs, mut px) = (self.e4m3.handle, self.pairs.handle, x.address());
        let (mut pids, mut pgated) = (expert_ids.handle, gated.handle);
        let (mut inter, mut hidden, mut k, mut segs) = (d.intermediate as u32, d.hidden as u32, top_k as u32, SEGS);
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
            num(&mut k),
            num(&mut segs),
        ];
        // SAFETY: the arguments match moe_nvfp4_gate_up_swiglu(...). Every buffer extent,
        // 16-byte alignment on `x` and `gated`, and 8-byte alignment on packed code rows was
        // verified above; `expert_ids` holds indices in `0..d.experts` written by `route_topk_batch`.
        unsafe { self.gate_up.launch((blocks(d.intermediate), top_k as u32, batch as u32), (256, 1, 1), &mut args)? };

        let (mut pdc, mut pds, mut pds2) =
            (layer.down_codes.handle, layer.down_scales.handle, layer.down_scale2.handle);
        let (mut pe4, mut ppairs, mut pgated) = (self.e4m3.handle, self.pairs.handle, gated.handle);
        let (mut pids, mut pweights, mut pout) = (expert_ids.handle, expert_weights.handle, out.address());
        let down_segs: u32 = if d.hidden >= 1024 && d.intermediate <= 512 { 8 } else { SEGS };
        let down_blocks = ((d.hidden as u64 * down_segs as u64).div_ceil(256)) as u32;
        let (mut rows, mut cols, mut k, mut segs) = (d.hidden as u32, d.intermediate as u32, top_k as u32, down_segs);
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
        unsafe { self.down_sum.launch((down_blocks, batch as u32, 1), (256, 1, 1), &mut args) }
    }

    /// Size in bytes required for the `jobs` scratch buffer in `verify_routed_grouped`.
    pub fn verify_jobs_bytes(batch: usize, top_k: usize) -> usize {
        batch * top_k * JOB_WORDS * 4
    }

    /// Zero-sync device-side expert-grouped NVFP4 routed experts for speculative verify
    /// (`1 <= batch <= 8`). Groups `(token, expert)` pairs on the device so each active expert's
    /// gate/up/down weights are read once across all routed tokens, then reduces deterministically
    /// into `out`. Uses caller-supplied scratch buffers so the entire sequence can be captured
    /// inside a CUDA Graph.
    #[allow(clippy::too_many_arguments)]
    pub fn verify_routed_grouped(
        &self,
        d: Dims,
        layer: &PackedLayer,
        x: Floats,
        expert_ids: &Buffer,
        expert_weights: &Buffer,
        jobs: &Buffer,
        d_num_jobs: &Buffer,
        gated: &Buffer,
        down_out: &Buffer,
        top_k: usize,
        out: Floats,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "moe_nvfp4::verify_routed_grouped";
        if batch == 0 || batch > GROUP_VECTORS {
            return refuse(what, format!("batch {batch} outside 1..={GROUP_VECTORS}"));
        }
        if top_k == 0 || top_k > d.experts {
            return refuse(what, format!("top_k {top_k} outside 1..={}", d.experts));
        }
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
        x.check(self.dev, what, batch * d.hidden)?;
        out.check(self.dev, what, batch * d.hidden)?;
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        if !x.address().is_multiple_of(16) {
            return refuse(what, "x must be 16-byte aligned".into());
        }
        let check_buf = |name: &str, buf: &Buffer, need: usize| -> Result<(), CudaError> {
            let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
            if have < need {
                return refuse(what, format!("{name} has {have} bytes, need {need}"));
            }
            Ok(())
        };
        let total_slots = batch * top_k;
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
        check_buf("expert_ids", expert_ids, total_slots * 4)?;
        check_buf("expert_weights", expert_weights, total_slots * 4)?;
        check_buf("jobs", jobs, Self::verify_jobs_bytes(batch, top_k))?;
        check_buf("d_num_jobs", d_num_jobs, 4)?;
        check_buf("gated", gated, total_slots * d.intermediate * 4)?;
        check_buf("down_out", down_out, total_slots * d.hidden * 4)?;

        let (mut pids, mut pjobs, mut pnj) = (expert_ids.handle, jobs.handle, d_num_jobs.handle);
        let (mut b_u, mut k_u) = (batch as u32, top_k as u32);
        let mut build_args = [ptr(&mut pids), ptr(&mut pjobs), ptr(&mut pnj), num(&mut b_u), num(&mut k_u)];
        // SAFETY: arguments match moe_nvfp4_build_verify_jobs(const unsigned*, unsigned*,
        // unsigned*, unsigned, unsigned). `jobs` holds `batch * top_k * JOB_WORDS` u32s and
        // `d_num_jobs` holds at least 1 u32, all verified above.
        unsafe { self.build_verify_jobs.launch((1, 1, 1), (64, 1, 1), &mut build_args)? };

        let (mut pgc, mut pgs, mut pgs2) =
            (layer.gate_codes.handle, layer.gate_scales.handle, layer.gate_scale2.handle);
        let (mut puc, mut pus, mut pus2) = (layer.up_codes.handle, layer.up_scales.handle, layer.up_scale2.handle);
        let (mut px, mut pjobs, mut pnj, mut pgated) = (x.address(), jobs.handle, d_num_jobs.handle, gated.handle);
        let (mut inter, mut hidden, mut segs) = (d.intermediate as u32, d.hidden as u32, SEGS);
        let mut gu_args = [
            ptr(&mut pgc),
            ptr(&mut pgs),
            ptr(&mut pgs2),
            ptr(&mut puc),
            ptr(&mut pus),
            ptr(&mut pus2),
            ptr(&mut px),
            ptr(&mut pjobs),
            ptr(&mut pnj),
            ptr(&mut pgated),
            num(&mut inter),
            num(&mut hidden),
            num(&mut segs),
        ];
        // SAFETY: arguments match moe_nvfp4_gate_up_verify_jobs(...). Every weight, input, job,
        // counter, and gated buffer extent and alignment was checked above.
        unsafe {
            self.gate_up_verify_jobs.launch(
                (blocks(d.intermediate), total_slots as u32, 1),
                (256, 1, 1),
                &mut gu_args,
            )?
        };

        let (mut pdc, mut pds, mut pds2) =
            (layer.down_codes.handle, layer.down_scales.handle, layer.down_scale2.handle);
        let (mut pgated, mut pjobs, mut pnj, mut pdown) =
            (gated.handle, jobs.handle, d_num_jobs.handle, down_out.handle);
        let wide_down = d.hidden >= 1024
            && d.intermediate <= 512
            && d.intermediate.is_multiple_of(32)
            && pdc.is_multiple_of(16)
            && pds.is_multiple_of(2);
        let (down_segs, down_threads): (u32, u32) = if wide_down {
            (4, 128)
        } else if d.hidden >= 1024 && d.intermediate <= 512 {
            (8, 256)
        } else {
            (SEGS, 256)
        };
        let down_blocks = ((d.hidden as u64 * down_segs as u64).div_ceil(down_threads as u64)) as u32;
        let (mut rows, mut cols, mut segs) = (d.hidden as u32, d.intermediate as u32, down_segs);
        let mut dn_args = [
            ptr(&mut pdc),
            ptr(&mut pds),
            ptr(&mut pds2),
            ptr(&mut pgated),
            ptr(&mut pjobs),
            ptr(&mut pnj),
            ptr(&mut pdown),
            num(&mut rows),
            num(&mut cols),
            num(&mut segs),
        ];
        // SAFETY: arguments match moe_nvfp4_down_verify_jobs(...). Every weight, gated, job,
        // counter, and down_out buffer extent and alignment was checked above, and `down_threads`
        // is a multiple of `down_segs`.
        unsafe {
            self.down_verify_jobs.launch((down_blocks, total_slots as u32, 1), (down_threads, 1, 1), &mut dn_args)?
        };

        let (mut pdown, mut pw, mut pout) = (down_out.handle, expert_weights.handle, out.address());
        let (mut rows, mut k) = (d.hidden as u32, top_k as u32);
        let mut red_args = [ptr(&mut pdown), ptr(&mut pw), ptr(&mut pout), num(&mut rows), num(&mut k)];
        // SAFETY: arguments match moe_nvfp4_weighted_reduce(const float*, const float*, float*,
        // unsigned, unsigned). `down_out` holds `batch * top_k * hidden`, `expert_weights` holds
        // `batch * top_k`, and `out` holds `batch * hidden`, all checked above.
        unsafe {
            self.weighted_reduce.launch(((d.hidden as u32).div_ceil(256), batch as u32, 1), (256, 1, 1), &mut red_args)
        }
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
        self.decode_routed_batch(d, layer, x, expert_ids, expert_weights, gated, top_k, out, 1)
    }

    /// Runs the NVFP4 routed experts for a batch of tokens, grouping tokens by expert so each
    /// active expert's NVFP4 weights are decoded once per up to 8 tokens. Writes the routed
    /// weighted sum for each token into `out` (`[batch, hidden]`).
    pub fn prefill_routed(
        &self,
        d: Dims,
        layer: &PackedLayer,
        x: Floats,
        chosen: &[Vec<(u32, f32)>],
        out: Floats,
    ) -> Result<(), CudaError> {
        let what = "moe_nvfp4::prefill_routed";
        let batch = chosen.len();
        if batch == 0 || batch >= 1 << 16 {
            return refuse(what, format!("{batch} tokens"));
        }
        let top_k = chosen[0].len();
        if top_k == 0 || top_k > d.experts || chosen.iter().any(|row| row.len() != top_k) {
            return refuse(what, format!("inconsistent or empty top_k {top_k} for {} experts", d.experts));
        }
        if chosen.iter().flatten().any(|&(e, _)| e as usize >= d.experts) {
            return refuse(what, "an expert is outside the layer".into());
        }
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
        x.check(self.dev, what, batch * d.hidden)?;
        out.check(self.dev, what, batch * d.hidden)?;
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        if !x.address().is_multiple_of(16) {
            return refuse(what, "x must be 16-byte aligned".into());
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

        // Group `(token_id, slot_id)` by expert id. When both `hidden` and `intermediate` are
        // multiples of 64, run Blackwell sm_121a native block-scaled FP4 MMA (`m16n8k64`) in
        // jobs of up to 16 tokens; otherwise fall back to the CUDA-core grouped kernel.
        let mut by_expert: BTreeMap<u32, Vec<(u32, u32)>> = BTreeMap::new();
        let mut weights_bytes = Vec::with_capacity(batch * top_k * 4);
        for (t, row) in chosen.iter().enumerate() {
            for (s, &(e, w)) in row.iter().enumerate() {
                let slot = (t * top_k + s) as u32;
                by_expert.entry(e).or_default().push((t as u32, slot));
                weights_bytes.extend_from_slice(&w.to_le_bytes());
            }
        }
        let use_mma = d.hidden.is_multiple_of(64) && d.intermediate.is_multiple_of(64);
        let total_slots = batch * top_k;
        if use_mma {
            let mut jobs_words: Vec<u32> = Vec::new();
            let mut n_jobs = 0usize;
            for (e, list) in by_expert {
                for chunk in list.chunks(MMA_VECTORS) {
                    let mut rec = [0u32; MMA_JOB_WORDS];
                    rec[0] = e;
                    rec[1] = chunk.len() as u32;
                    for (v, &(tok, slot)) in chunk.iter().enumerate() {
                        rec[2 + v] = tok;
                        rec[2 + MMA_VECTORS + v] = slot;
                    }
                    jobs_words.extend_from_slice(&rec);
                    n_jobs += 1;
                }
            }
            let jobs_bytes: Vec<u8> = jobs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
            const ACT_PIECES: usize = 3;
            let sizes = [
                jobs_bytes.len(),
                weights_bytes.len(),
                total_slots * d.intermediate * 4,
                total_slots * d.hidden * 4,
                ACT_PIECES * batch * (d.hidden / 2),
                ACT_PIECES * batch * (d.hidden / 16),
                batch * 8,
                ACT_PIECES * total_slots * (d.intermediate / 2),
                ACT_PIECES * total_slots * (d.intermediate / 16),
                total_slots * 8,
            ];
            let allocated: Vec<Result<Buffer, CudaError>> =
                sizes.iter().map(|&sz| self.dev.alloc(sz).map_err(|e| CudaError::Device(e.to_string()))).collect();
            if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
                let why = e.to_string();
                for buf in allocated.into_iter().flatten() {
                    let _ = self.dev.free(buf);
                }
                return Err(CudaError::Device(why));
            }
            let bufs: Vec<Buffer> = allocated.into_iter().map(|r| r.expect("checked")).collect();
            let [jobs_buf, weights_buf, gated_buf, down_buf, act_codes, act_scales, act_gscales, gated_codes, gated_scales, gated_gscales] =
                [bufs[0], bufs[1], bufs[2], bufs[3], bufs[4], bufs[5], bufs[6], bufs[7], bufs[8], bufs[9]];

            let run = (|| -> Result<(), CudaError> {
                self.dev.upload(&jobs_buf, &jobs_bytes).map_err(|e| CudaError::Device(e.to_string()))?;
                self.dev.upload(&weights_buf, &weights_bytes).map_err(|e| CudaError::Device(e.to_string()))?;

                // 1. Dynamically quantize input activations `x` (`[batch, hidden]`) into 3-piece NVFP4.
                let (mut px, mut pe4, mut pac, mut pas, mut pag) =
                    (x.address(), self.e4m3.handle, act_codes.handle, act_scales.handle, act_gscales.handle);
                let (mut nv, mut cols) = (batch as u32, d.hidden as u32);
                let mut args = [
                    ptr(&mut px),
                    ptr(&mut pe4),
                    ptr(&mut pac),
                    ptr(&mut pas),
                    ptr(&mut pag),
                    num(&mut nv),
                    num(&mut cols),
                ];
                // SAFETY: the arguments match moe_nvfp4_quantize_acts(...). `x` holds `batch * hidden`
                // 16-byte-aligned floats and `act_*` buffers hold 3 residual pieces for `batch` vectors.
                unsafe { self.quantize_acts.launch((batch as u32, 1, 1), (256, 1, 1), &mut args)? };

                // 2. Native sm_121a FP4 block-scaled MMA for gate + up + SwiGLU.
                let (mut pgc, mut pgs, mut pgs2) =
                    (layer.gate_codes.handle, layer.gate_scales.handle, layer.gate_scale2.handle);
                let (mut puc, mut pus, mut pus2) =
                    (layer.up_codes.handle, layer.up_scales.handle, layer.up_scale2.handle);
                let (mut pac, mut pas, mut pag) = (act_codes.handle, act_scales.handle, act_gscales.handle);
                let (mut pjobs, mut pgated) = (jobs_buf.handle, gated_buf.handle);
                let (mut inter, mut hidden, mut nv, mut nj) =
                    (d.intermediate as u32, d.hidden as u32, batch as u32, n_jobs as u32);
                let mut null_dnj = 0u64;
                let mut args = [
                    ptr(&mut pgc),
                    ptr(&mut pgs),
                    ptr(&mut pgs2),
                    ptr(&mut puc),
                    ptr(&mut pus),
                    ptr(&mut pus2),
                    ptr(&mut pac),
                    ptr(&mut pas),
                    ptr(&mut pag),
                    ptr(&mut pjobs),
                    ptr(&mut pgated),
                    num(&mut inter),
                    num(&mut hidden),
                    num(&mut nv),
                    num(&mut nj),
                    ptr(&mut null_dnj),
                ];
                let gu_warps = n_jobs as u64 * (d.intermediate / 16) as u64;
                // SAFETY: the arguments match moe_nvfp4_gate_up_mma(...). `intermediate % 16 == 0`,
                // `hidden % 64 == 0`, and all weight, quantized activation, job, and gated buffers
                // were checked or allocated above.
                unsafe { self.gate_up_mma.launch((gu_warps.div_ceil(4) as u32, 1, 1), (128, 1, 1), &mut args)? };

                // 3. Dynamically quantize `gated` (`[total_slots, intermediate]`) into 3-piece NVFP4.
                let (mut pg, mut pe4, mut pgc2, mut pgs2b, mut pgg) =
                    (gated_buf.handle, self.e4m3.handle, gated_codes.handle, gated_scales.handle, gated_gscales.handle);
                let (mut nv2, mut cols2) = (total_slots as u32, d.intermediate as u32);
                let mut args = [
                    ptr(&mut pg),
                    ptr(&mut pe4),
                    ptr(&mut pgc2),
                    ptr(&mut pgs2b),
                    ptr(&mut pgg),
                    num(&mut nv2),
                    num(&mut cols2),
                ];
                // SAFETY: the arguments match moe_nvfp4_quantize_acts(...). `gated_buf` holds
                // `total_slots * intermediate` 16-byte-aligned floats and `gated_*` buffers hold 3 pieces.
                unsafe { self.quantize_acts.launch((total_slots as u32, 1, 1), (256, 1, 1), &mut args)? };

                // 4. Native sm_121a FP4 block-scaled MMA for down projection.
                let (mut pdc, mut pds, mut pds2) =
                    (layer.down_codes.handle, layer.down_scales.handle, layer.down_scale2.handle);
                let (mut pgc2, mut pgs2b, mut pgg) = (gated_codes.handle, gated_scales.handle, gated_gscales.handle);
                let (mut pjobs, mut pdown) = (jobs_buf.handle, down_buf.handle);
                let (mut rows, mut cols, mut nv2, mut nj) =
                    (d.hidden as u32, d.intermediate as u32, total_slots as u32, n_jobs as u32);
                let mut null_dnj = 0u64;
                let mut args = [
                    ptr(&mut pdc),
                    ptr(&mut pds),
                    ptr(&mut pds2),
                    ptr(&mut pgc2),
                    ptr(&mut pgs2b),
                    ptr(&mut pgg),
                    ptr(&mut pjobs),
                    ptr(&mut pdown),
                    num(&mut rows),
                    num(&mut cols),
                    num(&mut nv2),
                    num(&mut nj),
                    ptr(&mut null_dnj),
                ];
                let dn_warps = n_jobs as u64 * (d.hidden / 16) as u64;
                // SAFETY: the arguments match moe_nvfp4_down_mma(...). `hidden % 16 == 0`,
                // `intermediate % 64 == 0`, and every buffer extent was checked or allocated above.
                unsafe { self.down_mma.launch((dn_warps.div_ceil(4) as u32, 1, 1), (128, 1, 1), &mut args)? };

                // 5. Deterministic ascending weighted sum across each token's `top_k` slots.
                let (mut pdown, mut pw, mut pout) = (down_buf.handle, weights_buf.handle, out.address());
                let (mut rows, mut k) = (d.hidden as u32, top_k as u32);
                let mut args = [ptr(&mut pdown), ptr(&mut pw), ptr(&mut pout), num(&mut rows), num(&mut k)];
                // SAFETY: the arguments match moe_nvfp4_weighted_reduce(const float*, const float*,
                // float*, unsigned, unsigned). Extents were checked or allocated above.
                unsafe {
                    self.weighted_reduce.launch(
                        ((d.hidden as u32).div_ceil(256), batch as u32, 1),
                        (256, 1, 1),
                        &mut args,
                    )
                }
            })();
            let _ = self.dev.synchronize();
            for buf in bufs {
                let _ = self.dev.free(buf);
            }
            return run;
        }
        let mut jobs_words: Vec<u32> = Vec::new();
        let mut n_jobs = 0usize;
        for (e, list) in by_expert {
            for chunk in list.chunks(GROUP_VECTORS) {
                let mut rec = [0u32; JOB_WORDS];
                rec[0] = e;
                rec[1] = chunk.len() as u32;
                for (v, &(tok, slot)) in chunk.iter().enumerate() {
                    rec[2 + v] = tok;
                    rec[2 + GROUP_VECTORS + v] = slot;
                }
                jobs_words.extend_from_slice(&rec);
                n_jobs += 1;
            }
        }
        let jobs_bytes: Vec<u8> = jobs_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        let sizes =
            [jobs_bytes.len(), weights_bytes.len(), total_slots * d.intermediate * 4, total_slots * d.hidden * 4];
        let allocated: Vec<Result<Buffer, CudaError>> =
            sizes.iter().map(|&sz| self.dev.alloc(sz).map_err(|e| CudaError::Device(e.to_string()))).collect();
        if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
            let why = e.to_string();
            for buf in allocated.into_iter().flatten() {
                let _ = self.dev.free(buf);
            }
            return Err(CudaError::Device(why));
        }
        let bufs: Vec<Buffer> = allocated.into_iter().map(|r| r.expect("checked")).collect();
        let [jobs_buf, weights_buf, gated_buf, down_buf] = [bufs[0], bufs[1], bufs[2], bufs[3]];

        let run = (|| -> Result<(), CudaError> {
            self.dev.upload(&jobs_buf, &jobs_bytes).map_err(|e| CudaError::Device(e.to_string()))?;
            self.dev.upload(&weights_buf, &weights_bytes).map_err(|e| CudaError::Device(e.to_string()))?;

            let (mut pgc, mut pgs, mut pgs2) =
                (layer.gate_codes.handle, layer.gate_scales.handle, layer.gate_scale2.handle);
            let (mut puc, mut pus, mut pus2) = (layer.up_codes.handle, layer.up_scales.handle, layer.up_scale2.handle);
            let (mut pe4, mut ppairs, mut px) = (self.e4m3.handle, self.pairs.handle, x.address());
            let (mut pjobs, mut pgated) = (jobs_buf.handle, gated_buf.handle);
            let (mut inter, mut hidden, mut nj, mut segs) =
                (d.intermediate as u32, d.hidden as u32, n_jobs as u32, SEGS);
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
                ptr(&mut pjobs),
                ptr(&mut pgated),
                num(&mut inter),
                num(&mut hidden),
                num(&mut nj),
                num(&mut segs),
            ];
            // SAFETY: the arguments match moe_nvfp4_gate_up_jobs(...). Every weight, input, job,
            // and gated buffer extent and alignment was checked or allocated above.
            unsafe { self.gate_up_jobs.launch((blocks(d.intermediate * n_jobs), 1, 1), (256, 1, 1), &mut args)? };

            let (mut pdc, mut pds, mut pds2) =
                (layer.down_codes.handle, layer.down_scales.handle, layer.down_scale2.handle);
            let (mut pe4, mut ppairs, mut pgated) = (self.e4m3.handle, self.pairs.handle, gated_buf.handle);
            let (mut pjobs, mut pdown) = (jobs_buf.handle, down_buf.handle);
            let (mut rows, mut cols, mut nj, mut segs) = (d.hidden as u32, d.intermediate as u32, n_jobs as u32, SEGS);
            let mut args = [
                ptr(&mut pdc),
                ptr(&mut pds),
                ptr(&mut pds2),
                ptr(&mut pe4),
                ptr(&mut ppairs),
                ptr(&mut pgated),
                ptr(&mut pjobs),
                ptr(&mut pdown),
                num(&mut rows),
                num(&mut cols),
                num(&mut nj),
                num(&mut segs),
            ];
            // SAFETY: the arguments match moe_nvfp4_down_jobs(...). Every weight, gated, job,
            // and down_out buffer extent and alignment was checked or allocated above.
            unsafe { self.down_jobs.launch((blocks(d.hidden * n_jobs), 1, 1), (256, 1, 1), &mut args)? };

            let (mut pdown, mut pw, mut pout) = (down_buf.handle, weights_buf.handle, out.address());
            let (mut rows, mut k) = (d.hidden as u32, top_k as u32);
            let mut args = [ptr(&mut pdown), ptr(&mut pw), ptr(&mut pout), num(&mut rows), num(&mut k)];
            // SAFETY: the arguments match moe_nvfp4_weighted_reduce(const float*, const float*,
            // float*, unsigned, unsigned). `down_buf` holds `batch * top_k * hidden`, `weights_buf`
            // holds `batch * top_k`, and `out` holds `batch * hidden`, all checked above.
            unsafe {
                self.weighted_reduce.launch(((d.hidden as u32).div_ceil(256), batch as u32, 1), (256, 1, 1), &mut args)
            }
        })();
        let _ = self.dev.synchronize();
        for buf in bufs {
            let _ = self.dev.free(buf);
        }
        run
    }
    /// Zero-sync device-side NVFP4 MMA prefill: runs router top-k, builds grouped 16-token MMA
    /// jobs on the device, quantizes activations, runs native sm_121a FP4 block-scaled MMA, and
    /// reduces into `out` using reusable scratch buffers (zero per-layer allocs, frees, or syncs).
    ///
    /// Requires `hidden % 64 == 0`, `intermediate % 64 == 0`, `experts <= 256`, `top_k <= 16`,
    /// and `batch * top_k <= 8192`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_routed_device(
        &self,
        d: Dims,
        layer: &PackedLayer,
        x: Floats,
        router_logits: Floats,
        top_k: usize,
        batch: usize,
        out: Floats,
    ) -> Result<(), CudaError> {
        let what = "moe_nvfp4::prefill_routed_device";
        if batch == 0 || top_k == 0 || top_k > d.experts || top_k > 16 || d.experts > 256 {
            return refuse(what, format!("batch {batch}, top_k {top_k}, experts {}", d.experts));
        }
        let total_slots = batch * top_k;
        if total_slots > 8192 {
            return refuse(what, format!("batch * top_k {total_slots} exceeds 8192"));
        }
        if d.hidden == 0 || d.intermediate == 0 || !d.hidden.is_multiple_of(64) || !d.intermediate.is_multiple_of(64) {
            return refuse(
                what,
                format!("hidden {} and intermediate {} must be multiples of 64", d.hidden, d.intermediate),
            );
        }
        x.check(self.dev, what, batch * d.hidden)?;
        router_logits.check(self.dev, what, batch * d.experts)?;
        out.check(self.dev, what, batch * d.hidden)?;
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        if !x.address().is_multiple_of(16) {
            return refuse(what, "x must be 16-byte aligned".into());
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

        let max_jobs = total_slots.min(d.experts + total_slots / MMA_VECTORS);
        const ACT_PIECES: usize = 3;
        let act_gs_bytes = (batch * 8).next_multiple_of(16);
        let gated_gs_bytes = total_slots * 8;
        let (
            toks_buf,
            ids_buf,
            weights_buf,
            jobs_buf,
            dnj_buf,
            gated_buf,
            down_buf,
            act_codes,
            act_scales,
            act_gscales,
            gated_codes,
            gated_scales,
        );
        {
            let mut sc = self.prefill_scratch.borrow_mut();
            toks_buf = sc.ensure(self.dev, 0, total_slots * 4)?;
            ids_buf = sc.ensure(self.dev, 1, total_slots * 4)?;
            weights_buf = sc.ensure(self.dev, 2, total_slots * 4)?;
            jobs_buf = sc.ensure(self.dev, 3, max_jobs * MMA_JOB_WORDS * 4)?;
            dnj_buf = sc.ensure(self.dev, 4, 4)?;
            gated_buf = sc.ensure(self.dev, 5, total_slots * d.intermediate * 4)?;
            down_buf = sc.ensure(self.dev, 6, total_slots * d.hidden * 4)?;
            act_codes = sc.ensure(self.dev, 7, ACT_PIECES * batch * (d.hidden / 2))?;
            act_scales = sc.ensure(self.dev, 8, ACT_PIECES * batch * (d.hidden / 16))?;
            act_gscales = sc.ensure(self.dev, 9, act_gs_bytes + gated_gs_bytes)?;
            gated_codes = sc.ensure(self.dev, 10, ACT_PIECES * total_slots * (d.intermediate / 2))?;
            gated_scales = sc.ensure(self.dev, 11, ACT_PIECES * total_slots * (d.intermediate / 16))?;
        }
        let gated_gscales_addr = act_gscales.handle + act_gs_bytes as u64;

        // 1. Device-side router softmax + top-k.
        self.route_topk_batch(router_logits, &toks_buf, &ids_buf, &weights_buf, d.experts, top_k, batch)?;

        // 2. Device-side grouped 16-token MMA job builder.
        let (mut pids, mut pjobs, mut pnj) = (ids_buf.handle, jobs_buf.handle, dnj_buf.handle);
        let (mut b_u, mut k_u, mut e_u) = (batch as u32, top_k as u32, d.experts as u32);
        let mut build_args =
            [ptr(&mut pids), ptr(&mut pjobs), ptr(&mut pnj), num(&mut b_u), num(&mut k_u), num(&mut e_u)];
        // SAFETY: arguments match moe_nvfp4_build_mma_jobs(...); `batch * top_k <= 8192` and
        // `d.experts <= 256`, and `jobs_buf` holds `max_jobs * MMA_JOB_WORDS` u32s.
        unsafe { self.build_mma_jobs.launch((1, 1, 1), (256, 1, 1), &mut build_args)? };

        // 3. Dynamically quantize input activations `x` (`[batch, hidden]`) into 3-piece NVFP4.
        let (mut px, mut pe4, mut pac, mut pas, mut pag) =
            (x.address(), self.e4m3.handle, act_codes.handle, act_scales.handle, act_gscales.handle);
        let (mut nv, mut cols) = (batch as u32, d.hidden as u32);
        let mut q1_args =
            [ptr(&mut px), ptr(&mut pe4), ptr(&mut pac), ptr(&mut pas), ptr(&mut pag), num(&mut nv), num(&mut cols)];
        // SAFETY: arguments match moe_nvfp4_quantize_acts(...); buffers ensured above.
        unsafe { self.quantize_acts.launch((batch as u32, 1, 1), (256, 1, 1), &mut q1_args)? };

        // 4. Native sm_121a FP4 block-scaled MMA for gate + up + SwiGLU (reads `*d_num_jobs`).
        let (mut pgc, mut pgs, mut pgs2) =
            (layer.gate_codes.handle, layer.gate_scales.handle, layer.gate_scale2.handle);
        let (mut puc, mut pus, mut pus2) = (layer.up_codes.handle, layer.up_scales.handle, layer.up_scale2.handle);
        let (mut pac, mut pas, mut pag) = (act_codes.handle, act_scales.handle, act_gscales.handle);
        let (mut pjobs, mut pgated, mut pdnj) = (jobs_buf.handle, gated_buf.handle, dnj_buf.handle);
        let (mut inter, mut hidden, mut nv, mut nj) =
            (d.intermediate as u32, d.hidden as u32, batch as u32, max_jobs as u32);
        let mut gu_args = [
            ptr(&mut pgc),
            ptr(&mut pgs),
            ptr(&mut pgs2),
            ptr(&mut puc),
            ptr(&mut pus),
            ptr(&mut pus2),
            ptr(&mut pac),
            ptr(&mut pas),
            ptr(&mut pag),
            ptr(&mut pjobs),
            ptr(&mut pgated),
            num(&mut inter),
            num(&mut hidden),
            num(&mut nv),
            num(&mut nj),
            ptr(&mut pdnj),
        ];
        let gu_warps = max_jobs as u64 * (d.intermediate / 16) as u64;
        // SAFETY: arguments match moe_nvfp4_gate_up_mma(...); `d_num_jobs` bounds active jobs.
        unsafe { self.gate_up_mma.launch((gu_warps.div_ceil(4) as u32, 1, 1), (128, 1, 1), &mut gu_args)? };

        // 5. Dynamically quantize `gated` (`[total_slots, intermediate]`) into 3-piece NVFP4.
        let (mut pg, mut pe4, mut pgc2, mut pgs2b, mut pgg) =
            (gated_buf.handle, self.e4m3.handle, gated_codes.handle, gated_scales.handle, gated_gscales_addr);
        let (mut nv2, mut cols2) = (total_slots as u32, d.intermediate as u32);
        let mut q2_args = [
            ptr(&mut pg),
            ptr(&mut pe4),
            ptr(&mut pgc2),
            ptr(&mut pgs2b),
            ptr(&mut pgg),
            num(&mut nv2),
            num(&mut cols2),
        ];
        // SAFETY: arguments match moe_nvfp4_quantize_acts(...); buffers ensured above.
        unsafe { self.quantize_acts.launch((total_slots as u32, 1, 1), (256, 1, 1), &mut q2_args)? };

        // 6. Native sm_121a FP4 block-scaled MMA for down projection (reads `*d_num_jobs`).
        let (mut pdc, mut pds, mut pds2) =
            (layer.down_codes.handle, layer.down_scales.handle, layer.down_scale2.handle);
        let (mut pgc2, mut pgs2b, mut pgg) = (gated_codes.handle, gated_scales.handle, gated_gscales_addr);
        let (mut pjobs, mut pdown, mut pdnj) = (jobs_buf.handle, down_buf.handle, dnj_buf.handle);
        let (mut rows, mut cols, mut nv2, mut nj) =
            (d.hidden as u32, d.intermediate as u32, total_slots as u32, max_jobs as u32);
        let mut dn_args = [
            ptr(&mut pdc),
            ptr(&mut pds),
            ptr(&mut pds2),
            ptr(&mut pgc2),
            ptr(&mut pgs2b),
            ptr(&mut pgg),
            ptr(&mut pjobs),
            ptr(&mut pdown),
            num(&mut rows),
            num(&mut cols),
            num(&mut nv2),
            num(&mut nj),
            ptr(&mut pdnj),
        ];
        let dn_warps = max_jobs as u64 * (d.hidden / 16) as u64;
        // SAFETY: arguments match moe_nvfp4_down_mma(...); `d_num_jobs` bounds active jobs.
        unsafe { self.down_mma.launch((dn_warps.div_ceil(4) as u32, 1, 1), (128, 1, 1), &mut dn_args)? };

        // 7. Deterministic ascending weighted sum across each token's `top_k` slots.
        let (mut pdown, mut pw, mut pout) = (down_buf.handle, weights_buf.handle, out.address());
        let (mut rows, mut k) = (d.hidden as u32, top_k as u32);
        let mut red_args = [ptr(&mut pdown), ptr(&mut pw), ptr(&mut pout), num(&mut rows), num(&mut k)];
        // SAFETY: arguments match moe_nvfp4_weighted_reduce(...); buffers ensured above.
        unsafe {
            self.weighted_reduce.launch(((d.hidden as u32).div_ceil(256), batch as u32, 1), (256, 1, 1), &mut red_args)
        }
    }
}

impl Drop for MoeNvfp4<'_> {
    fn drop(&mut self) {
        let _ = self.dev.synchronize();
        self.prefill_scratch.get_mut().free_all(self.dev);
        let _ = self.dev.free(self.e4m3);
        let _ = self.dev.free(self.pairs);
    }
}

//! Pure-Rust `libibverbs` RoCE v2 RDMA collective (`RdmaComm`) implementing `dluth_model::comm::Comm`.
//!
//! Zero NCCL dependency. Queue Pair metadata (`lid`, `qpn`, `psn`, `gid`) is exchanged at startup
//! over `TcpBootstrap::allgather_bytes` on the management/socket NIC (e.g. `enP7s7`), and every
//! layer's `[hidden_size] f32` MoE AllReduce (20 KiB on `DeepSeek-V4.1-Flash-1214`) runs directly
//! over ConnectX RoCE v2 RC Queue Pairs with persistent registered Memory Regions (`ibv_reg_mr`).
//!
//! Ordering and RNR-free protocol:
//! - Rank 0 pre-posts one `RECV` per worker at init (before the startup barrier) and re-posts
//!   all `RECV`s before sending the reduced reply, so workers never hit Receiver-Not-Ready.
//! - Each worker pre-posts its `RECV` before sending its partial, so rank 0 never hits RNR.
//! - Rank 0 sums partials in strict ascending rank order (`0..world_size`), matching
//!   `InProcessComm` and `TcpComm` bit-for-bit.

use dluth_model::comm::{bf16_to_f32, f32_to_bf16_rne, Comm, TcpBootstrap};
use dluth_model::ModelError;
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

/// RoCE v2 HCA and QoS settings read from the environment (matching `ahazidgx1/2/3` defaults).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RdmaConfig {
    /// Preferred HCA names from `DLUTH_RDMA_DEVS` (comma-separated). Empty picks the first active HCA.
    pub devs: Vec<String>,
    /// RoCE v2 GID table index (`DLUTH_RDMA_GID_INDEX`, default `3`).
    pub gid_index: u8,
    /// RoCE v2 IP Traffic Class / DSCP (`DLUTH_RDMA_TC`, default `106`).
    pub traffic_class: u8,
    /// InfiniBand/RoCE Service Level (`DLUTH_RDMA_SL`, default `0`).
    pub service_level: u8,
    /// Maximum single RDMA pipeline chunk payload in bytes (default `2 MiB`; larger buffers pipeline 4-deep).
    pub max_bytes: usize,
}

impl Default for RdmaConfig {
    fn default() -> Self {
        Self { devs: Vec::new(), gid_index: 3, traffic_class: 106, service_level: 0, max_bytes: 2 * 1024 * 1024 }
    }
}

impl RdmaConfig {
    /// Loads RoCE v2 settings from `DLUTH_RDMA_DEVS` (fallback `NCCL_IB_HCA`),
    /// `DLUTH_RDMA_GID_INDEX` (fallback `NCCL_IB_GID_INDEX`), `DLUTH_RDMA_TC` (fallback
    /// `NCCL_IB_TC`), and `DLUTH_RDMA_SL`.
    pub fn from_env() -> Result<Self, ModelError> {
        let mut cfg = Self::default();
        let pick = |primary: &str, fallback: &str| {
            std::env::var(primary)
                .ok()
                .filter(|s| !s.trim().is_empty())
                .or_else(|| std::env::var(fallback).ok().filter(|s| !s.trim().is_empty()))
        };
        if let Some(raw) = pick("DLUTH_RDMA_DEVS", "NCCL_IB_HCA") {
            cfg.devs = raw.split(',').map(str::trim).filter(|s| !s.is_empty()).map(str::to_string).collect();
        }
        if let Some(raw) = pick("DLUTH_RDMA_GID_INDEX", "NCCL_IB_GID_INDEX") {
            cfg.gid_index = raw.trim().parse::<u8>().map_err(|_| {
                ModelError::Format(format!("DLUTH_RDMA_GID_INDEX/NCCL_IB_GID_INDEX={raw:?} is not a valid u8"))
            })?;
        }
        if let Some(raw) = pick("DLUTH_RDMA_TC", "NCCL_IB_TC") {
            cfg.traffic_class = raw
                .trim()
                .parse::<u8>()
                .map_err(|_| ModelError::Format(format!("DLUTH_RDMA_TC/NCCL_IB_TC={raw:?} is not a valid u8")))?;
        }
        if let Ok(raw) = std::env::var("DLUTH_RDMA_SL") {
            cfg.service_level = raw
                .trim()
                .parse::<u8>()
                .map_err(|_| ModelError::Format(format!("DLUTH_RDMA_SL={raw:?} is not a valid u8")))?;
        }
        if let Ok(raw) = std::env::var("DLUTH_RDMA_MAX_BYTES") {
            let v = raw.trim().parse::<usize>().map_err(|_| {
                ModelError::Format(format!("DLUTH_RDMA_MAX_BYTES={raw:?} is not a valid positive integer"))
            })?;
            if v < 4096 {
                return Err(ModelError::Format(format!("DLUTH_RDMA_MAX_BYTES={v} must be >= 4096")));
            }
            cfg.max_bytes = v;
        }
        Ok(cfg)
    }
}

/// Finds all distinct `(a_idx, b_idx)` pairs whose RoCE v2 IPv4-mapped GIDs share a `/24` subnet
/// (direct point-to-point rails such as `10.10.0.1 <-> 10.10.0.2` and `10.10.1.1 <-> 10.10.1.2`).
fn match_direct_hca_pairs(a_gids: &[[u8; 16]], b_gids: &[[u8; 16]]) -> Vec<(usize, usize)> {
    const V4_PREFIX: [u8; 12] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff];
    let mut pairs = Vec::new();
    let mut used_b = vec![false; b_gids.len()];
    for (i, ga) in a_gids.iter().enumerate() {
        if ga[..12] != V4_PREFIX {
            continue;
        }
        for (j, gb) in b_gids.iter().enumerate() {
            if !used_b[j] && gb[..12] == V4_PREFIX && ga[12..15] == gb[12..15] && ga[15] != gb[15] {
                pairs.push((i, j));
                used_b[j] = true;
                break;
            }
        }
    }
    pairs
}

/// Matches `(local_idx, remote_idx)` between rank 0's active HCA GIDs and a worker's active HCA GIDs.
///
/// Prefers an IPv4-mapped RoCE v2 `/24` match (direct point-to-point fiber links such as `10.10.0.1 <-> 10.10.0.2`
/// and `10.10.4.2 <-> 10.10.4.1` on a 3-node triangle mesh), then `/16`, then `(0, 0)` for switched/routed fabrics.
fn match_hca_pair(a_gids: &[[u8; 16]], b_gids: &[[u8; 16]]) -> (usize, usize) {
    if let Some(&first) = match_direct_hca_pairs(a_gids, b_gids).first() {
        return first;
    }
    const V4_PREFIX: [u8; 12] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff];
    for (i, ga) in a_gids.iter().enumerate() {
        if ga[..12] != V4_PREFIX {
            continue;
        }
        for (j, gb) in b_gids.iter().enumerate() {
            if gb[..12] == V4_PREFIX && ga[12..14] == gb[12..14] {
                return (i, j);
            }
        }
    }
    (0, 0)
}

#[cfg_attr(not(has_ibverbs), allow(dead_code))]
#[derive(Clone, Copy)]
enum PoolJob {
    None,
    SumF32TwoPeers {
        dst: *mut f32,
        r0: *const f32,
        r1: *const f32,
        reply: *mut f32,
        len: usize,
    },
    SumBf16TwoPeers {
        dst: *mut u16,
        r0: *const u16,
        r1: *const u16,
        reply: *mut u16,
        len: usize,
    },
    /// Canonical ordered 3-way F32 sum `((a + b) + c)` written to `out_local` and `out_reply`.
    SumF32Three {
        a: *const f32,
        b: *const f32,
        c: *const f32,
        out_local: *mut f32,
        out_reply: *mut f32,
        len: usize,
    },
    /// Canonical ordered 3-way BF16 sum `f32_to_bf16_rne((bf16(a) + bf16(b)) + bf16(c))` written to `out_local` and `out_reply`.
    SumBf16Three {
        a: *const u16,
        b: *const u16,
        c: *const u16,
        out_local: *mut u16,
        out_reply: *mut u16,
        len: usize,
    },
    CopyBytes {
        dst: *mut u8,
        src: *const u8,
        len: usize,
    },
}

// SAFETY: `PoolJob` raw pointers refer exclusively to caller-owned slices whose lifetimes strictly
// span a single synchronous `SumPool::execute` call, partitioned into disjoint index ranges per worker.
unsafe impl Send for PoolJob {}
// SAFETY: workers read `PoolJob` only while `epoch` is published and before caller reclaims slices.
unsafe impl Sync for PoolJob {}

#[cfg_attr(not(has_ibverbs), allow(dead_code))]
struct PoolShared {
    job: UnsafeCell<PoolJob>,
    epoch: AtomicU64,
    done: AtomicUsize,
    parked: AtomicUsize,
    shutdown: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
    total_threads: usize,
}

// SAFETY: `job` is written only by the single owning thread while all workers are idle (`done == n_workers`)
// and published via `epoch.fetch_add(1, SeqCst)` before any worker reads it.
unsafe impl Sync for PoolShared {}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(has_ibverbs), allow(dead_code))]
#[inline]
unsafe fn sum_f32_three_slice(
    a: *const f32,
    b: *const f32,
    c: *const f32,
    out_local: *mut f32,
    out_reply: *mut f32,
    start: usize,
    end: usize,
) {
    use std::arch::aarch64::{vaddq_f32, vld1q_f32, vst1q_f32};
    // SAFETY: NEON is mandatory on AArch64; `start..end` is within all active caller-owned slices and
    // disjoint across worker threads. Computes exact IEEE-754 `((a + b) + c)` lane-by-lane.
    unsafe {
        let mut i = start;
        if out_reply.is_null() {
            while i + 4 <= end {
                let va = vld1q_f32(a.add(i));
                let vb = vld1q_f32(b.add(i));
                let vc = vld1q_f32(c.add(i));
                let sum = vaddq_f32(vaddq_f32(va, vb), vc);
                vst1q_f32(out_local.add(i), sum);
                i += 4;
            }
            while i < end {
                *out_local.add(i) = (*a.add(i) + *b.add(i)) + *c.add(i);
                i += 1;
            }
        } else {
            while i + 4 <= end {
                let va = vld1q_f32(a.add(i));
                let vb = vld1q_f32(b.add(i));
                let vc = vld1q_f32(c.add(i));
                let sum = vaddq_f32(vaddq_f32(va, vb), vc);
                vst1q_f32(out_local.add(i), sum);
                vst1q_f32(out_reply.add(i), sum);
                i += 4;
            }
            while i < end {
                let sum = (*a.add(i) + *b.add(i)) + *c.add(i);
                *out_local.add(i) = sum;
                *out_reply.add(i) = sum;
                i += 1;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[cfg_attr(not(has_ibverbs), allow(dead_code))]
#[inline]
unsafe fn sum_f32_three_slice(
    a: *const f32,
    b: *const f32,
    c: *const f32,
    out_local: *mut f32,
    out_reply: *mut f32,
    start: usize,
    end: usize,
) {
    if out_reply.is_null() {
        for i in start..end {
            // SAFETY: `i < end <= len` is within all 4 slices and disjoint across worker threads.
            unsafe {
                *out_local.add(i) = (*a.add(i) + *b.add(i)) + *c.add(i);
            }
        }
    } else {
        for i in start..end {
            // SAFETY: `i < end <= len` is within all 5 slices and disjoint across worker threads.
            unsafe {
                let sum = (*a.add(i) + *b.add(i)) + *c.add(i);
                *out_local.add(i) = sum;
                *out_reply.add(i) = sum;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[cfg_attr(not(has_ibverbs), allow(dead_code))]
#[inline]
unsafe fn sum_bf16_three_slice(
    a: *const u16,
    b: *const u16,
    c: *const u16,
    out_local: *mut u16,
    out_reply: *mut u16,
    start: usize,
    end: usize,
) {
    use std::arch::aarch64::{
        vaddq_f32, vaddq_u32, vandq_u32, vbslq_u32, vcgtq_u32, vdupq_n_u32, vld1_u16, vmovn_u32, vorrq_u32,
        vreinterpretq_f32_u32, vreinterpretq_u32_f32, vshll_n_u16, vshrq_n_u32, vst1_u16,
    };
    // SAFETY: NEON is mandatory on AArch64; `start..end` is within all active caller-owned slices and
    // disjoint across worker threads (`out_local` may alias one of `a`/`b`/`c` at the same index).
    // Matches `f32_to_bf16_rne((bf16(a) + bf16(b)) + bf16(c))` bit-for-bit including NaN quietening
    // and ties-to-even rounding.
    unsafe {
        let abs_mask = vdupq_n_u32(0x7fff_ffff);
        let inf_bits = vdupq_n_u32(0x7f80_0000);
        let one = vdupq_n_u32(1);
        let round_base = vdupq_n_u32(0x7fff);
        let qnan_bit = vdupq_n_u32(0x0040);

        let mut i = start;
        if out_reply.is_null() {
            while i + 4 <= end {
                let d16 = vld1_u16(a.add(i));
                let a16 = vld1_u16(b.add(i));
                let b16 = vld1_u16(c.add(i));
                let df = vreinterpretq_f32_u32(vshll_n_u16::<16>(d16));
                let af = vreinterpretq_f32_u32(vshll_n_u16::<16>(a16));
                let bf = vreinterpretq_f32_u32(vshll_n_u16::<16>(b16));
                let sum = vaddq_f32(vaddq_f32(df, af), bf);
                let bits = vreinterpretq_u32_f32(sum);
                let hi = vshrq_n_u32::<16>(bits);
                let is_nan = vcgtq_u32(vandq_u32(bits, abs_mask), inf_bits);
                let lsb = vandq_u32(hi, one);
                let rounded = vshrq_n_u32::<16>(vaddq_u32(bits, vaddq_u32(round_base, lsb)));
                let nan_res = vorrq_u32(hi, qnan_bit);
                let out32 = vbslq_u32(is_nan, nan_res, rounded);
                let out16 = vmovn_u32(out32);
                vst1_u16(out_local.add(i), out16);
                i += 4;
            }
            while i < end {
                let sum = (bf16_to_f32(*a.add(i)) + bf16_to_f32(*b.add(i))) + bf16_to_f32(*c.add(i));
                *out_local.add(i) = f32_to_bf16_rne(sum);
                i += 1;
            }
        } else {
            while i + 4 <= end {
                let d16 = vld1_u16(a.add(i));
                let a16 = vld1_u16(b.add(i));
                let b16 = vld1_u16(c.add(i));
                let df = vreinterpretq_f32_u32(vshll_n_u16::<16>(d16));
                let af = vreinterpretq_f32_u32(vshll_n_u16::<16>(a16));
                let bf = vreinterpretq_f32_u32(vshll_n_u16::<16>(b16));
                let sum = vaddq_f32(vaddq_f32(df, af), bf);
                let bits = vreinterpretq_u32_f32(sum);
                let hi = vshrq_n_u32::<16>(bits);
                let is_nan = vcgtq_u32(vandq_u32(bits, abs_mask), inf_bits);
                let lsb = vandq_u32(hi, one);
                let rounded = vshrq_n_u32::<16>(vaddq_u32(bits, vaddq_u32(round_base, lsb)));
                let nan_res = vorrq_u32(hi, qnan_bit);
                let out32 = vbslq_u32(is_nan, nan_res, rounded);
                let out16 = vmovn_u32(out32);
                vst1_u16(out_local.add(i), out16);
                vst1_u16(out_reply.add(i), out16);
                i += 4;
            }
            while i < end {
                let sum = (bf16_to_f32(*a.add(i)) + bf16_to_f32(*b.add(i))) + bf16_to_f32(*c.add(i));
                let out = f32_to_bf16_rne(sum);
                *out_local.add(i) = out;
                *out_reply.add(i) = out;
                i += 1;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[cfg_attr(not(has_ibverbs), allow(dead_code))]
#[inline]
unsafe fn sum_bf16_three_slice(
    a: *const u16,
    b: *const u16,
    c: *const u16,
    out_local: *mut u16,
    out_reply: *mut u16,
    start: usize,
    end: usize,
) {
    if out_reply.is_null() {
        for i in start..end {
            // SAFETY: `i < end <= len` is within all 4 slices and disjoint across worker threads.
            unsafe {
                let sum = (bf16_to_f32(*a.add(i)) + bf16_to_f32(*b.add(i))) + bf16_to_f32(*c.add(i));
                *out_local.add(i) = f32_to_bf16_rne(sum);
            }
        }
    } else {
        for i in start..end {
            // SAFETY: `i < end <= len` is within all 5 slices and disjoint across worker threads.
            unsafe {
                let sum = (bf16_to_f32(*a.add(i)) + bf16_to_f32(*b.add(i))) + bf16_to_f32(*c.add(i));
                let out = f32_to_bf16_rne(sum);
                *out_local.add(i) = out;
                *out_reply.add(i) = out;
            }
        }
    }
}

#[cfg_attr(not(has_ibverbs), allow(dead_code))]
fn run_pool_slice(job: PoolJob, tid: usize, total: usize) {
    match job {
        PoolJob::None => {}
        PoolJob::SumF32TwoPeers { dst, r0, r1, reply, len } => {
            let part = len.div_ceil(total);
            let start = (tid * part).min(len);
            let end = (start + part).min(len);
            // SAFETY: `[start, end)` is within all 4 caller-owned slices and disjoint across `tid`.
            unsafe {
                sum_f32_three_slice(dst, r0, r1, dst, reply, start, end);
            }
        }
        PoolJob::SumBf16TwoPeers { dst, r0, r1, reply, len } => {
            let part = len.div_ceil(total);
            let start = (tid * part).min(len);
            let end = (start + part).min(len);
            // SAFETY: `[start, end)` is within all 4 caller-owned slices and disjoint across `tid`.
            unsafe {
                sum_bf16_three_slice(dst, r0, r1, dst, reply, start, end);
            }
        }
        PoolJob::SumF32Three { a, b, c, out_local, out_reply, len } => {
            let part = len.div_ceil(total);
            let start = (tid * part).min(len);
            let end = (start + part).min(len);
            // SAFETY: `[start, end)` is within all 5 caller-owned slices and disjoint across `tid`.
            unsafe {
                sum_f32_three_slice(a, b, c, out_local, out_reply, start, end);
            }
        }
        PoolJob::SumBf16Three { a, b, c, out_local, out_reply, len } => {
            let part = len.div_ceil(total);
            let start = (tid * part).min(len);
            let end = (start + part).min(len);
            // SAFETY: `[start, end)` is within all 5 caller-owned slices and disjoint across `tid`.
            unsafe {
                sum_bf16_three_slice(a, b, c, out_local, out_reply, start, end);
            }
        }
        PoolJob::CopyBytes { dst, src, len } => {
            let part = len.div_ceil(total);
            let start = (tid * part).min(len);
            let end = (start + part).min(len);
            let count = end - start;
            if count > 0 {
                // SAFETY: `dst` and `src` are non-overlapping slices of at least `len` bytes, disjoint across `tid`.
                unsafe {
                    std::ptr::copy_nonoverlapping(src.add(start), dst.add(start), count);
                }
            }
        }
    }
}

/// Persistent spin-then-park thread pool eliminating per-AllReduce OS thread spawn overhead.
#[cfg_attr(not(has_ibverbs), allow(dead_code))]
struct SumPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl SumPool {
    fn new(total_threads: usize) -> Self {
        let total = total_threads.max(1);
        let shared = Arc::new(PoolShared {
            job: UnsafeCell::new(PoolJob::None),
            epoch: AtomicU64::new(0),
            done: AtomicUsize::new(0),
            parked: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            mu: Mutex::new(()),
            cv: Condvar::new(),
            total_threads: total,
        });
        let mut workers = Vec::with_capacity(total - 1);
        for tid in 1..total {
            let st = Arc::clone(&shared);
            workers.push(std::thread::spawn(move || {
                let mut my_epoch = 0u64;
                loop {
                    let mut spins = 0u32;
                    while st.epoch.load(Ordering::Acquire) == my_epoch {
                        if st.shutdown.load(Ordering::Acquire) {
                            return;
                        }
                        spins += 1;
                        if spins < 50_000 {
                            std::hint::spin_loop();
                        } else {
                            let mut g = st.mu.lock().expect("rdma sum pool poisoned");
                            st.parked.fetch_add(1, Ordering::SeqCst);
                            while st.epoch.load(Ordering::SeqCst) == my_epoch && !st.shutdown.load(Ordering::SeqCst) {
                                g = st.cv.wait(g).expect("rdma sum pool poisoned");
                            }
                            st.parked.fetch_sub(1, Ordering::SeqCst);
                            drop(g);
                            spins = 0;
                        }
                    }
                    if st.shutdown.load(Ordering::Acquire) {
                        return;
                    }
                    my_epoch += 1;
                    // SAFETY: `epoch` advanced so caller has published `job` and waits for `done == n_workers`.
                    let job = unsafe { *st.job.get() };
                    run_pool_slice(job, tid, st.total_threads);
                    st.done.fetch_add(1, Ordering::Release);
                }
            }));
        }
        Self { shared, workers }
    }

    fn execute(&self, job: PoolJob) {
        let n_workers = self.workers.len();
        if n_workers == 0 {
            run_pool_slice(job, 0, 1);
            return;
        }
        // SAFETY: no worker is active before `epoch` increments.
        unsafe {
            *self.shared.job.get() = job;
        }
        self.shared.done.store(0, Ordering::Relaxed);
        self.shared.epoch.fetch_add(1, Ordering::SeqCst);
        if self.shared.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.shared.mu.lock().expect("rdma sum pool poisoned");
            self.shared.cv.notify_all();
        }
        run_pool_slice(job, 0, self.shared.total_threads);
        while self.shared.done.load(Ordering::Acquire) < n_workers {
            std::hint::spin_loop();
        }
    }

    fn copy_bytes(&self, dst: &mut [u8], src: &[u8]) {
        debug_assert_eq!(dst.len(), src.len());
        if dst.len() < 262_144 || self.workers.is_empty() {
            dst.copy_from_slice(src);
            return;
        }
        self.execute(PoolJob::CopyBytes { dst: dst.as_mut_ptr(), src: src.as_ptr(), len: dst.len() });
    }
}

impl Drop for SumPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::SeqCst);
        {
            let _g = self.shared.mu.lock().expect("rdma sum pool poisoned");
            self.shared.cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(has_ibverbs)]
mod imp {
    use super::*;
    use std::ffi::{c_void, CStr};
    use std::sync::Mutex;

    #[allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]
    mod ibv {
        include!(concat!(env!("OUT_DIR"), "/ibv_sys.rs"));
    }

    const PORT_NUM: u8 = 1;
    const EP_WIRE_LEN: usize = 26;
    const MAX_ADVERTISED_HCAS: usize = 8;
    const PIPE_DEPTH: usize = 4;
    const SEND_RING: usize = PIPE_DEPTH;
    const RECV_RING: usize = 16;
    const TRIANGLE_PIPE: usize = 4;
    const TRIANGLE_RECV_RING: usize = TRIANGLE_PIPE * 2;
    const DUAL_RAIL_MIN_BYTES: usize = 16_384;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Topology {
        Star {
            is_master: bool,
        },
        /// Direct 3-node full-mesh triangle (`0<->1`, `0<->2`, `1<->2`) with `n_rails` (1 or 2)
        /// parallel RoCE v2 rails per peer for 1-hop ReduceScatter + AllGather.
        Triangle {
            rank: usize,
            n_rails: usize,
        },
    }

    fn other_ranks_3(rank: usize) -> [usize; 2] {
        match rank {
            0 => [1, 2],
            1 => [0, 2],
            2 => [0, 1],
            _ => unreachable!("triangle topology requires world_size == 3"),
        }
    }

    /// Splits `len` elements into 3 contiguous 4-aligned owner slices (`cuts[r]..cuts[r+1]` owned by rank `r`).
    fn triangle_cuts(len: usize) -> [usize; 4] {
        let third = (len / 3) & !3usize;
        [0, third, (third * 2).min(len), len]
    }

    /// Splits a chunk of `n` elements across `active_rails` (`1` or `2`), 4-aligned when split.
    fn rail_split(n: usize, active_rails: usize) -> [(usize, usize); 2] {
        if active_rails <= 1 {
            [(0, n), (n, n)]
        } else {
            let half = (n / 2) & !3usize;
            [(0, half), (half, n)]
        }
    }

    #[derive(Clone, Copy, Debug, Default)]
    struct QpEndpoint {
        lid: u16,
        qpn: u32,
        psn: u32,
        gid: [u8; 16],
    }

    impl QpEndpoint {
        fn encode(&self, out: &mut [u8]) {
            out[0..2].copy_from_slice(&self.lid.to_le_bytes());
            out[2..6].copy_from_slice(&self.qpn.to_le_bytes());
            out[6..10].copy_from_slice(&self.psn.to_le_bytes());
            out[10..26].copy_from_slice(&self.gid);
        }

        fn decode(raw: &[u8]) -> Self {
            let mut gid = [0u8; 16];
            gid.copy_from_slice(&raw[10..26]);
            Self {
                lid: u16::from_le_bytes([raw[0], raw[1]]),
                qpn: u32::from_le_bytes([raw[2], raw[3], raw[4], raw[5]]),
                psn: u32::from_le_bytes([raw[6], raw[7], raw[8], raw[9]]),
                gid,
            }
        }
    }

    struct RegisteredBuf {
        data: Vec<f32>,
        mr: *mut ibv::ibv_mr,
    }

    impl RegisteredBuf {
        fn new(pd: *mut ibv::ibv_pd, max_bytes: usize) -> Result<Self, ModelError> {
            let n_elems = max_bytes.div_ceil(4).max(1);
            let byte_len = n_elems * 4;
            let mut data = vec![0.0f32; n_elems];
            let access =
                (ibv::IBV_ACCESS_LOCAL_WRITE | ibv::IBV_ACCESS_REMOTE_WRITE | ibv::IBV_ACCESS_REMOTE_READ) as i32;
            // SAFETY: `pd` is a valid Protection Domain, `data` lives inside `RegisteredBuf` and
            // is never reallocated before `ibv_dereg_mr` runs in `Drop`.
            let mr = unsafe { ibv::dluth_ibv_reg_mr(pd, data.as_mut_ptr() as *mut c_void, byte_len, access) };
            if mr.is_null() {
                return Err(ModelError::Device(format!("ibv_reg_mr failed for {byte_len} bytes")));
            }
            Ok(Self { data, mr })
        }

        fn lkey(&self) -> u32 {
            // SAFETY: `self.mr` is non-null and valid until `Drop`.
            unsafe { (*self.mr).lkey }
        }

        fn addr(&self) -> u64 {
            self.data.as_ptr() as u64
        }
        fn as_u16_slice(&self) -> &[u16] {
            // SAFETY: `self.data` is 4-byte aligned `Vec<f32>` of `len` f32s = `len * 2` u16s.
            unsafe { std::slice::from_raw_parts(self.data.as_ptr() as *const u16, self.data.len() * 2) }
        }

        fn as_bytes(&self) -> &[u8] {
            // SAFETY: `self.data` is contiguous `Vec<f32>` of `len * 4` initialized bytes.
            unsafe { std::slice::from_raw_parts(self.data.as_ptr() as *const u8, self.data.len() * 4) }
        }

        fn as_bytes_mut(&mut self) -> &mut [u8] {
            // SAFETY: `self.data` is uniquely borrowed `Vec<f32>` of `len * 4` initialized bytes.
            unsafe { std::slice::from_raw_parts_mut(self.data.as_mut_ptr() as *mut u8, self.data.len() * 4) }
        }
    }

    impl Drop for RegisteredBuf {
        fn drop(&mut self) {
            if !self.mr.is_null() {
                // SAFETY: `self.mr` was returned by `dluth_ibv_reg_mr` and is deregistered once
                // while `self.data` is still alive.
                unsafe {
                    ibv::ibv_dereg_mr(self.mr);
                }
            }
        }
    }

    struct ActiveHca {
        name: String,
        port_attr: ibv::ibv_port_attr,
        gid: [u8; 16],
    }

    struct DirectMr {
        addr: usize,
        len: usize,
        mr: *mut ibv::ibv_mr,
        remote_addr: u64,
        remote_rkey: u32,
    }

    /// Self-contained RC Queue Pair bound to the exact HCA facing one remote peer.
    struct PeerLink {
        hca_name: String,
        ctx: *mut ibv::ibv_context,
        pd: *mut ibv::ibv_pd,
        send_cq: *mut ibv::ibv_cq,
        recv_cq: *mut ibv::ibv_cq,
        qp: *mut ibv::ibv_qp,
        /// Worker-owned pipelined send buffers (empty on master, which uses shared `reply_bufs`).
        send_bufs: Vec<RegisteredBuf>,
        /// Master-owned MRs registering `RdmaInner::reply_bufs` on this peer's PD (empty on workers).
        reply_mrs: Vec<*mut ibv::ibv_mr>,
        /// Caller-pinned Direct MRs (e.g. mapped CUDA buffers) enabling zero-copy RDMA sends.
        direct_mrs: Vec<DirectMr>,
        recv_bufs: Vec<RegisteredBuf>,
        recv_idx: usize,
        local_ep: QpEndpoint,
        active_mtu: u32,
    }

    impl PeerLink {
        fn create(
            hca: &ActiveHca,
            psn: u32,
            max_bytes: usize,
            send_ring: usize,
            recv_ring: usize,
            shared_replies: Option<&[Box<[u32]>]>,
        ) -> Result<Self, ModelError> {
            let mut count = 0i32;
            // SAFETY: `count` is a valid out-pointer for `ibv_get_device_list`.
            let list = unsafe { ibv::ibv_get_device_list(&mut count) };
            if list.is_null() || count <= 0 {
                return Err(ModelError::Device("ibv_get_device_list returned empty".into()));
            }
            let mut ctx: *mut ibv::ibv_context = std::ptr::null_mut();
            for i in 0..count as usize {
                // SAFETY: `list` has `count` non-null entries returned by `ibv_get_device_list`.
                let dev = unsafe { *list.add(i) };
                // SAFETY: `ibv_get_device_name` returns a valid NUL-terminated C string.
                let name = unsafe { CStr::from_ptr(ibv::ibv_get_device_name(dev)) }.to_string_lossy();
                if name == hca.name {
                    // SAFETY: `dev` is valid until `ibv_free_device_list`.
                    ctx = unsafe { ibv::ibv_open_device(dev) };
                    break;
                }
            }
            // SAFETY: frees the list returned by `ibv_get_device_list`; open `ctx` stays valid.
            unsafe {
                ibv::ibv_free_device_list(list);
            }
            if ctx.is_null() {
                return Err(ModelError::Device(format!("ibv_open_device({}) failed", hca.name)));
            }
            // SAFETY: `ctx` is an open libibverbs device context.
            let pd = unsafe { ibv::ibv_alloc_pd(ctx) };
            if pd.is_null() {
                // SAFETY: cleanup on failure.
                unsafe { ibv::ibv_close_device(ctx) };
                return Err(ModelError::Device("ibv_alloc_pd failed".into()));
            }
            // SAFETY: `ctx` is valid; separate send/recv CQs avoid SEND/RECV polling races.
            let send_cq = unsafe { ibv::ibv_create_cq(ctx, 128, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
            let recv_cq = unsafe { ibv::ibv_create_cq(ctx, 128, std::ptr::null_mut(), std::ptr::null_mut(), 0) };
            if send_cq.is_null() || recv_cq.is_null() {
                // SAFETY: cleanup on failure.
                unsafe {
                    if !send_cq.is_null() {
                        ibv::ibv_destroy_cq(send_cq);
                    }
                    if !recv_cq.is_null() {
                        ibv::ibv_destroy_cq(recv_cq);
                    }
                    ibv::ibv_dealloc_pd(pd);
                    ibv::ibv_close_device(ctx);
                }
                return Err(ModelError::Device("ibv_create_cq failed".into()));
            }
            // SAFETY: zero-initializing C struct before populating required fields.
            let mut init: ibv::ibv_qp_init_attr = unsafe { std::mem::zeroed() };
            init.send_cq = send_cq;
            init.recv_cq = recv_cq;
            init.qp_type = ibv::IBV_QPT_RC;
            init.cap.max_send_wr = 64;
            init.cap.max_recv_wr = 64;
            init.cap.max_send_sge = 1;
            init.cap.max_recv_sge = 1;
            init.cap.max_inline_data = 64;
            // SAFETY: `pd` and CQs are valid and outlive `qp`.
            let qp = unsafe { ibv::ibv_create_qp(pd, &mut init) };
            if qp.is_null() {
                // SAFETY: cleanup on failure.
                unsafe {
                    ibv::ibv_destroy_cq(send_cq);
                    ibv::ibv_destroy_cq(recv_cq);
                    ibv::ibv_dealloc_pd(pd);
                    ibv::ibv_close_device(ctx);
                }
                return Err(ModelError::Device("ibv_create_qp failed".into()));
            }
            let mut send_bufs = Vec::new();
            let mut reply_mrs = Vec::new();
            if let Some(replies) = shared_replies {
                let access =
                    (ibv::IBV_ACCESS_LOCAL_WRITE | ibv::IBV_ACCESS_REMOTE_WRITE | ibv::IBV_ACCESS_REMOTE_READ) as i32;
                for rb in replies {
                    let byte_len = rb.len() * 4;
                    // SAFETY: `pd` is valid and `RdmaInner` drops `peers` before `reply_bufs` so every
                    // `reply_mr` is deregistered while its `Box<[u32]>` allocation is still alive.
                    let mr = unsafe { ibv::dluth_ibv_reg_mr(pd, rb.as_ptr() as *mut c_void, byte_len, access) };
                    if mr.is_null() {
                        for prev in reply_mrs {
                            // SAFETY: cleanup on registration failure.
                            unsafe {
                                ibv::ibv_dereg_mr(prev);
                            }
                        }
                        // SAFETY: cleanup QP, CQs, PD, and context on failure.
                        unsafe {
                            ibv::ibv_destroy_qp(qp);
                            ibv::ibv_destroy_cq(send_cq);
                            ibv::ibv_destroy_cq(recv_cq);
                            ibv::ibv_dealloc_pd(pd);
                            ibv::ibv_close_device(ctx);
                        }
                        return Err(ModelError::Device(format!("ibv_reg_mr(reply) failed for {byte_len} bytes")));
                    }
                    reply_mrs.push(mr);
                }
            }
            if send_ring > 0 {
                send_bufs.reserve(send_ring);
                for _ in 0..send_ring {
                    send_bufs.push(RegisteredBuf::new(pd, max_bytes)?);
                }
            }
            let mut recv_bufs = Vec::with_capacity(recv_ring);
            for _ in 0..recv_ring {
                recv_bufs.push(RegisteredBuf::new(pd, max_bytes)?);
            }
            // SAFETY: `qp` is non-null and holds its assigned `qp_num`.
            let qpn = unsafe { (*qp).qp_num };
            let local_ep = QpEndpoint { lid: hca.port_attr.lid, qpn, psn, gid: hca.gid };
            Ok(Self {
                hca_name: hca.name.clone(),
                ctx,
                pd,
                send_cq,
                recv_cq,
                qp,
                send_bufs,
                reply_mrs,
                direct_mrs: Vec::new(),
                recv_bufs,
                recv_idx: 0,
                local_ep,
                active_mtu: hca.port_attr.active_mtu,
            })
        }

        fn reply_lkey(&self, slot: usize) -> u32 {
            // SAFETY: `self.reply_mrs[slot]` is non-null and valid until `Drop`.
            unsafe { (*self.reply_mrs[slot]).lkey }
        }

        fn find_direct_lkey(&self, ptr: *const u8, byte_len: usize) -> Option<u32> {
            let start = ptr as usize;
            let end = start.checked_add(byte_len)?;
            for d in &self.direct_mrs {
                if start >= d.addr && end <= d.addr + d.len {
                    // SAFETY: `d.mr` is non-null and valid until unregistered or `PeerLink::drop`.
                    return Some(unsafe { (*d.mr).lkey });
                }
            }
            None
        }

        fn find_direct_remote(&self, ptr: *const u8, byte_len: usize) -> Option<(u32, u64, u32)> {
            let start = ptr as usize;
            let end = start.checked_add(byte_len)?;
            for d in &self.direct_mrs {
                if start >= d.addr && end <= d.addr + d.len && d.remote_addr != 0 && d.remote_rkey != 0 {
                    let off = (start - d.addr) as u64;
                    // SAFETY: `d.mr` is non-null and valid until unregistered or `PeerLink::drop`.
                    let lkey = unsafe { (*d.mr).lkey };
                    return Some((lkey, d.remote_addr + off, d.remote_rkey));
                }
            }
            None
        }
    }

    impl Drop for PeerLink {
        fn drop(&mut self) {
            if !self.qp.is_null() {
                // SAFETY: destroy QP before MRs, CQs, PD, and context.
                unsafe {
                    ibv::ibv_destroy_qp(self.qp);
                }
                self.qp = std::ptr::null_mut();
            }
            for d in self.direct_mrs.drain(..) {
                if !d.mr.is_null() {
                    // SAFETY: deregister Direct MR before deallocating PD.
                    unsafe {
                        ibv::ibv_dereg_mr(d.mr);
                    }
                }
            }
            for sb in &mut self.send_bufs {
                if !sb.mr.is_null() {
                    // SAFETY: deregister MR before deallocating PD.
                    unsafe {
                        ibv::ibv_dereg_mr(sb.mr);
                    }
                    sb.mr = std::ptr::null_mut();
                }
            }
            for mr in &mut self.reply_mrs {
                if !mr.is_null() {
                    // SAFETY: deregister shared reply MR before deallocating PD (and before `reply_bufs` drops).
                    unsafe {
                        ibv::ibv_dereg_mr(*mr);
                    }
                    *mr = std::ptr::null_mut();
                }
            }
            for rb in &mut self.recv_bufs {
                if !rb.mr.is_null() {
                    // SAFETY: deregister MR before deallocating PD.
                    unsafe {
                        ibv::ibv_dereg_mr(rb.mr);
                    }
                    rb.mr = std::ptr::null_mut();
                }
            }
            if !self.send_cq.is_null() {
                // SAFETY: QP referencing CQ was destroyed above.
                unsafe {
                    ibv::ibv_destroy_cq(self.send_cq);
                }
            }
            if !self.recv_cq.is_null() {
                // SAFETY: QP referencing CQ was destroyed above.
                unsafe {
                    ibv::ibv_destroy_cq(self.recv_cq);
                }
            }
            if !self.pd.is_null() {
                // SAFETY: QP and MRs referencing PD were destroyed above.
                unsafe {
                    ibv::ibv_dealloc_pd(self.pd);
                }
            }
            if !self.ctx.is_null() {
                // SAFETY: all objects belonging to `ctx` were destroyed above.
                unsafe {
                    ibv::ibv_close_device(self.ctx);
                }
            }
        }
    }

    struct RdmaInner {
        /// Declared BEFORE `reply_bufs` so `PeerLink::drop` deregisters all `reply_mrs` before `reply_bufs` frees.
        peers: Vec<PeerLink>,
        reply_bufs: Vec<Box<[u32]>>,
        pool: SumPool,
        max_bytes: usize,
        topo: Topology,
    }

    // SAFETY: `RdmaInner` is exclusively synchronized by a `Mutex` inside `RdmaComm`, and all
    // libibverbs handles (`ctx`, `pd`, `cq`, `qp`, `mr`) are thread-safe under external locking.
    unsafe impl Send for RdmaInner {}

    fn post_recv(qp: *mut ibv::ibv_qp, buf: &RegisteredBuf, bytes: usize, wr_id: u64) -> Result<(), ModelError> {
        let mut sge = ibv::ibv_sge { addr: buf.addr(), length: bytes as u32, lkey: buf.lkey() };
        let mut wr = ibv::ibv_recv_wr { wr_id, next: std::ptr::null_mut(), sg_list: &mut sge, num_sge: 1 };
        let mut bad: *mut ibv::ibv_recv_wr = std::ptr::null_mut();
        // SAFETY: `qp` is a valid RTS RC QP, `wr` and `sge` point to live registered memory `buf`.
        let rc = unsafe { ibv::dluth_ibv_post_recv(qp, &mut wr, &mut bad) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_post_recv failed with errno {rc}")));
        }
        Ok(())
    }

    fn post_send_raw(qp: *mut ibv::ibv_qp, addr: u64, lkey: u32, bytes: usize, wr_id: u64) -> Result<(), ModelError> {
        let mut sge = ibv::ibv_sge { addr, length: bytes as u32, lkey };
        // SAFETY: `ibv_send_wr` is a plain C struct with unions; zero-initialization sets unused
        // union fields cleanly before setting explicit fields below.
        let mut wr: ibv::ibv_send_wr = unsafe { std::mem::zeroed() };
        wr.wr_id = wr_id;
        wr.sg_list = &mut sge;
        wr.num_sge = 1;
        wr.opcode = ibv::IBV_WR_SEND;
        wr.send_flags = ibv::IBV_SEND_SIGNALED | if bytes <= 64 { ibv::IBV_SEND_INLINE } else { 0 };
        let mut bad: *mut ibv::ibv_send_wr = std::ptr::null_mut();
        // SAFETY: `qp` is a valid RTS RC QP, `wr` and `sge` point to live registered memory.
        let rc = unsafe { ibv::dluth_ibv_post_send(qp, &mut wr, &mut bad) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_post_send failed with errno {rc}")));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn post_rdma_write_with_imm(
        qp: *mut ibv::ibv_qp,
        local_addr: u64,
        lkey: u32,
        remote_addr: u64,
        remote_rkey: u32,
        bytes: usize,
        imm_data: u32,
        wr_id: u64,
    ) -> Result<(), ModelError> {
        let mut sge = ibv::ibv_sge { addr: local_addr, length: bytes as u32, lkey };
        // SAFETY: `ibv_send_wr` is a plain C struct with unions; zero-initialization sets unused
        // union fields cleanly before setting explicit RDMA write fields below.
        let mut wr: ibv::ibv_send_wr = unsafe { std::mem::zeroed() };
        wr.wr_id = wr_id;
        wr.sg_list = &mut sge;
        wr.num_sge = 1;
        wr.opcode = ibv::IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = ibv::IBV_SEND_SIGNALED | if bytes <= 64 { ibv::IBV_SEND_INLINE } else { 0 };
        wr.__bindgen_anon_1.imm_data = imm_data.to_be();
        wr.wr.rdma.remote_addr = remote_addr;
        wr.wr.rdma.rkey = remote_rkey;
        let mut bad: *mut ibv::ibv_send_wr = std::ptr::null_mut();
        // SAFETY: `qp` is a valid RTS RC QP, and both local `(local_addr, lkey)` and remote
        // `(remote_addr, remote_rkey)` cover `bytes` bytes of live registered Memory Regions.
        let rc = unsafe { ibv::dluth_ibv_post_send(qp, &mut wr, &mut bad) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_post_send(RDMA_WRITE_WITH_IMM) failed with errno {rc}")));
        }
        Ok(())
    }

    fn post_send(qp: *mut ibv::ibv_qp, buf: &RegisteredBuf, bytes: usize, wr_id: u64) -> Result<(), ModelError> {
        post_send_raw(qp, buf.addr(), buf.lkey(), bytes, wr_id)
    }

    fn poll_one_recv_opcode(cq: *mut ibv::ibv_cq) -> Result<ibv::ibv_wc_opcode, ModelError> {
        let mut empty_spins = 0u32;
        // SAFETY: `ibv_wc` is a POD C struct initialized by `dluth_ibv_poll_cq`.
        let mut wc: ibv::ibv_wc = unsafe { std::mem::zeroed() };
        loop {
            // SAFETY: `cq` is a valid Completion Queue and `wc` holds 1 entry.
            let n = unsafe { ibv::dluth_ibv_poll_cq(cq, 1, &mut wc) };
            if n < 0 {
                return Err(ModelError::Device(format!("ibv_poll_cq failed with {n}")));
            }
            if n == 0 {
                empty_spins = empty_spins.saturating_add(1);
                if empty_spins > 200_000 {
                    std::thread::sleep(Duration::from_micros(50));
                } else {
                    std::hint::spin_loop();
                }
                continue;
            }
            if wc.status != ibv::IBV_WC_SUCCESS {
                return Err(ModelError::Device(format!(
                    "RDMA work completion error: status={} wr_id={}",
                    wc.status, wc.wr_id
                )));
            }
            return Ok(wc.opcode);
        }
    }

    fn poll_completions(cq: *mut ibv::ibv_cq, expected: usize) -> Result<(), ModelError> {
        let mut done = 0usize;
        let mut empty_spins = 0u32;
        // SAFETY: `ibv_wc` is a POD C struct initialized by `dluth_ibv_poll_cq`.
        let mut wcs: [ibv::ibv_wc; 8] = unsafe { std::mem::zeroed() };
        while done < expected {
            let ask = (expected - done).min(wcs.len()) as i32;
            // SAFETY: `cq` is a valid Completion Queue and `wcs` holds at least `ask` entries.
            let n = unsafe { ibv::dluth_ibv_poll_cq(cq, ask, wcs.as_mut_ptr()) };
            if n < 0 {
                return Err(ModelError::Device(format!("ibv_poll_cq failed with {n}")));
            }
            if n == 0 {
                empty_spins = empty_spins.saturating_add(1);
                if empty_spins > 200_000 {
                    std::thread::sleep(Duration::from_micros(50));
                } else {
                    std::hint::spin_loop();
                }
                continue;
            }
            empty_spins = 0;
            for wc in &wcs[..n as usize] {
                if wc.status != ibv::IBV_WC_SUCCESS {
                    return Err(ModelError::Device(format!(
                        "RDMA work completion error: status={} wr_id={}",
                        wc.status, wc.wr_id
                    )));
                }
                done += 1;
            }
        }
        Ok(())
    }

    fn transition_qp_to_rts(
        qp: *mut ibv::ibv_qp,
        local_psn: u32,
        remote: &QpEndpoint,
        cfg: &RdmaConfig,
        active_mtu: u32,
    ) -> Result<(), ModelError> {
        // 1. RESET -> INIT.
        // SAFETY: zero-initializing C attr struct before populating fields named in mask.
        let mut attr: ibv::ibv_qp_attr = unsafe { std::mem::zeroed() };
        attr.qp_state = ibv::IBV_QPS_INIT;
        attr.pkey_index = 0;
        attr.port_num = PORT_NUM;
        attr.qp_access_flags = ibv::IBV_ACCESS_LOCAL_WRITE | ibv::IBV_ACCESS_REMOTE_READ | ibv::IBV_ACCESS_REMOTE_WRITE;
        let mask = (ibv::IBV_QP_STATE | ibv::IBV_QP_PKEY_INDEX | ibv::IBV_QP_PORT | ibv::IBV_QP_ACCESS_FLAGS) as i32;
        // SAFETY: `qp` is valid and `attr` initializes every field selected by `mask`.
        let rc = unsafe { ibv::ibv_modify_qp(qp, &mut attr, mask) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_modify_qp(INIT) failed with errno {rc}")));
        }

        // 2. INIT -> RTR (RoCE v2 GRH with `gid_index` and `traffic_class`).
        // SAFETY: zero-initializing C attr struct before populating fields named in mask.
        let mut attr: ibv::ibv_qp_attr = unsafe { std::mem::zeroed() };
        attr.qp_state = ibv::IBV_QPS_RTR;
        attr.path_mtu = active_mtu;
        attr.dest_qp_num = remote.qpn;
        attr.rq_psn = remote.psn;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 1;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.dlid = remote.lid;
        attr.ah_attr.sl = cfg.service_level;
        attr.ah_attr.src_path_bits = 0;
        attr.ah_attr.port_num = PORT_NUM;
        attr.ah_attr.grh.dgid.raw = remote.gid;
        attr.ah_attr.grh.sgid_index = cfg.gid_index;
        attr.ah_attr.grh.hop_limit = 64;
        attr.ah_attr.grh.traffic_class = cfg.traffic_class;
        let mask = (ibv::IBV_QP_STATE
            | ibv::IBV_QP_AV
            | ibv::IBV_QP_PATH_MTU
            | ibv::IBV_QP_DEST_QPN
            | ibv::IBV_QP_RQ_PSN
            | ibv::IBV_QP_MAX_DEST_RD_ATOMIC
            | ibv::IBV_QP_MIN_RNR_TIMER) as i32;
        // SAFETY: `qp` is in INIT and `attr` initializes every field selected by `mask`.
        let rc = unsafe { ibv::ibv_modify_qp(qp, &mut attr, mask) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_modify_qp(RTR) failed with errno {rc}")));
        }

        // 3. RTR -> RTS.
        // SAFETY: zero-initializing C attr struct before populating fields named in mask.
        let mut attr: ibv::ibv_qp_attr = unsafe { std::mem::zeroed() };
        attr.qp_state = ibv::IBV_QPS_RTS;
        attr.timeout = 14;
        attr.retry_cnt = 7;
        attr.rnr_retry = 7;
        attr.sq_psn = local_psn;
        attr.max_rd_atomic = 1;
        let mask = (ibv::IBV_QP_STATE
            | ibv::IBV_QP_TIMEOUT
            | ibv::IBV_QP_RETRY_CNT
            | ibv::IBV_QP_RNR_RETRY
            | ibv::IBV_QP_SQ_PSN
            | ibv::IBV_QP_MAX_QP_RD_ATOMIC) as i32;
        // SAFETY: `qp` is in RTR and `attr` initializes every field selected by `mask`.
        let rc = unsafe { ibv::ibv_modify_qp(qp, &mut attr, mask) };
        if rc != 0 {
            return Err(ModelError::Device(format!("ibv_modify_qp(RTS) failed with errno {rc}")));
        }
        Ok(())
    }

    fn discover_active_hcas(cfg: &RdmaConfig) -> Result<Vec<ActiveHca>, ModelError> {
        let mut count = 0i32;
        // SAFETY: `count` is a valid out-pointer for `ibv_get_device_list`.
        let list = unsafe { ibv::ibv_get_device_list(&mut count) };
        if list.is_null() || count <= 0 {
            return Err(ModelError::Device("no RDMA / InfiniBand HCA devices found by libibverbs".into()));
        }
        let mut found = Vec::new();
        for i in 0..count as usize {
            // SAFETY: `list` has `count` non-null entries returned by `ibv_get_device_list`.
            let dev = unsafe { *list.add(i) };
            // SAFETY: `dev` is valid; `ibv_get_device_name` returns a NUL-terminated string.
            let name = unsafe { CStr::from_ptr(ibv::ibv_get_device_name(dev)) }.to_string_lossy().into_owned();
            if !cfg.devs.is_empty() && !cfg.devs.iter().any(|wanted| wanted == &name) {
                continue;
            }
            // SAFETY: `dev` is valid until `ibv_free_device_list`.
            let ctx = unsafe { ibv::ibv_open_device(dev) };
            if ctx.is_null() {
                continue;
            }
            // SAFETY: `ibv_port_attr` is a POD C struct populated by `dluth_ibv_query_port`.
            let mut port_attr: ibv::ibv_port_attr = unsafe { std::mem::zeroed() };
            // SAFETY: `ctx` is an open HCA context and `port_attr` is a valid out-pointer.
            let rc = unsafe { ibv::dluth_ibv_query_port(ctx, PORT_NUM, &mut port_attr) };
            if rc == 0 && port_attr.state == ibv::IBV_PORT_ACTIVE {
                // SAFETY: `ibv_gid` is a 16-byte C union populated by `ibv_query_gid`.
                let mut gid: ibv::ibv_gid = unsafe { std::mem::zeroed() };
                // SAFETY: `ctx` is valid and `gid` is a valid out-pointer.
                let grc = unsafe { ibv::ibv_query_gid(ctx, PORT_NUM, cfg.gid_index as i32, &mut gid) };
                if grc == 0 {
                    // SAFETY: `gid.raw` is a `[u8; 16]` union member initialized by `ibv_query_gid`.
                    let raw = unsafe { gid.raw };
                    if raw != [0u8; 16] {
                        found.push(ActiveHca { name, port_attr, gid: raw });
                    }
                }
            }
            // SAFETY: closing discovery context.
            unsafe {
                ibv::ibv_close_device(ctx);
            }
        }
        // SAFETY: frees the list returned by `ibv_get_device_list`.
        unsafe {
            ibv::ibv_free_device_list(list);
        }
        // Respect user preference order when `DLUTH_RDMA_DEVS` is specified.
        if !cfg.devs.is_empty() {
            found.sort_by_key(|h| cfg.devs.iter().position(|d| d == &h.name).unwrap_or(usize::MAX));
        }
        if found.is_empty() {
            return Err(ModelError::Device(format!(
                "no active RoCE v2 HCA port found (DLUTH_RDMA_DEVS={:?}, gid_index={})",
                cfg.devs, cfg.gid_index
            )));
        }
        found.truncate(MAX_ADVERTISED_HCAS);
        Ok(found)
    }

    /// Pure-Rust `libibverbs` RoCE v2 collective group.
    pub struct RdmaComm {
        bootstrap: TcpBootstrap,
        hca_name: String,
        inner: Mutex<RdmaInner>,
    }

    impl RdmaComm {
        /// Connects `world_size` ranks over RoCE v2 using `master_addr` for TCP HCA/QP metadata exchange.
        pub fn connect(
            rank: usize,
            world_size: usize,
            master_addr: &str,
            connect_timeout: Duration,
            cfg: RdmaConfig,
        ) -> Result<Self, ModelError> {
            let bootstrap = TcpBootstrap::connect(rank, world_size, master_addr, connect_timeout)?;
            if world_size == 1 {
                return Err(ModelError::Format("RdmaComm requires world_size > 1".into()));
            }
            let hcas = discover_active_hcas(&cfg)?;

            // Phase 1: exchange each rank's active HCA GID list so direct-mesh peers pair on the
            // exact physical port/subnet facing each other.
            let mut gid_wire = vec![0u8; 4 + MAX_ADVERTISED_HCAS * 16];
            gid_wire[0..4].copy_from_slice(&(hcas.len() as u32).to_le_bytes());
            for (i, h) in hcas.iter().enumerate() {
                gid_wire[4 + i * 16..4 + (i + 1) * 16].copy_from_slice(&h.gid);
            }
            let all_gid_wires = bootstrap.allgather_bytes(&gid_wire)?;
            let parse_gids = |raw: &[u8]| -> Vec<[u8; 16]> {
                let n = (u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize).min(MAX_ADVERTISED_HCAS);
                let mut out = Vec::with_capacity(n);
                for i in 0..n {
                    let mut g = [0u8; 16];
                    g.copy_from_slice(&raw[4 + i * 16..4 + (i + 1) * 16]);
                    out.push(g);
                }
                out
            };
            let all_gids: Vec<Vec<[u8; 16]>> = all_gid_wires.iter().map(|w| parse_gids(w)).collect();
            let force_star = std::env::var_os("DLUTH_RDMA_STAR").is_some();

            // Auto-detect a 3-node full direct mesh (`0<->1`, `0<->2`, `1<->2`) with 1 or 2 parallel rails per pair.
            let triangle_pairs = if world_size == 3 && !force_star {
                let p01 = match_direct_hca_pairs(&all_gids[0], &all_gids[1]);
                let p02 = match_direct_hca_pairs(&all_gids[0], &all_gids[2]);
                let p12 = match_direct_hca_pairs(&all_gids[1], &all_gids[2]);
                let n_rails = p01.len().min(p02.len()).min(p12.len()).min(2);
                if n_rails >= 1 {
                    Some((n_rails, p01, p02, p12))
                } else {
                    None
                }
            } else {
                None
            };

            let reply_words = cfg.max_bytes.div_ceil(4).max(1);
            let (peers, reply_bufs, topo, hca_name) = if let Some((n_rails, p01, p02, p12)) = triangle_pairs {
                let reply_bufs: Vec<Box<[u32]>> =
                    (0..n_rails).map(|_| vec![0u32; reply_words].into_boxed_slice()).collect();
                let others = other_ranks_3(rank);
                let mut peers = Vec::with_capacity(2 * n_rails);
                for (pi, &peer_rank) in others.iter().enumerate() {
                    let pair_list: Vec<usize> = match (rank, peer_rank) {
                        (0, 1) => p01.iter().take(n_rails).map(|&(a, _)| a).collect(),
                        (1, 0) => p01.iter().take(n_rails).map(|&(_, b)| b).collect(),
                        (0, 2) => p02.iter().take(n_rails).map(|&(a, _)| a).collect(),
                        (2, 0) => p02.iter().take(n_rails).map(|&(_, b)| b).collect(),
                        (1, 2) => p12.iter().take(n_rails).map(|&(a, _)| a).collect(),
                        (2, 1) => p12.iter().take(n_rails).map(|&(_, b)| b).collect(),
                        _ => unreachable!(),
                    };
                    for (rl, &local_idx) in pair_list.iter().enumerate() {
                        let psn = ((rank as u32 + 1) * 1009 + (pi * 4 + rl) as u32) & 0x00ff_ffff;
                        peers.push(PeerLink::create(
                            &hcas[local_idx],
                            psn,
                            cfg.max_bytes,
                            1,
                            TRIANGLE_RECV_RING,
                            Some(&reply_bufs),
                        )?);
                    }
                }

                // Phase 2 (triangle): exchange `2 * n_rails` QP endpoints per rank.
                let wire_slots = 2 * n_rails;
                let mut wire = vec![0u8; wire_slots * EP_WIRE_LEN];
                for (i, peer) in peers.iter().enumerate() {
                    peer.local_ep.encode(&mut wire[i * EP_WIRE_LEN..(i + 1) * EP_WIRE_LEN]);
                }
                let gathered = bootstrap.allgather_bytes(&wire)?;
                for (pi, &peer_rank) in others.iter().enumerate() {
                    let remote_pi = other_ranks_3(peer_rank).iter().position(|&r| r == rank).expect("symmetric mesh");
                    for rl in 0..n_rails {
                        let local_slot = pi * n_rails + rl;
                        let remote_slot = remote_pi * n_rails + rl;
                        let off = remote_slot * EP_WIRE_LEN;
                        let remote = QpEndpoint::decode(&gathered[peer_rank][off..off + EP_WIRE_LEN]);
                        let link = &peers[local_slot];
                        transition_qp_to_rts(link.qp, link.local_ep.psn, &remote, &cfg, link.active_mtu)?;
                        for (rslot, rb) in link.recv_bufs.iter().enumerate() {
                            post_recv(link.qp, rb, cfg.max_bytes, ((local_slot << 5) | rslot) as u64)?;
                        }
                    }
                }
                bootstrap.barrier()?;
                let names = peers.iter().map(|p| p.hca_name.as_str()).collect::<Vec<_>>().join("+");
                (peers, reply_bufs, Topology::Triangle { rank, n_rails }, format!("triangle-{n_rails}r:{names}"))
            } else {
                let rank0_gids = &all_gids[0];
                let is_master = rank == 0;
                let reply_bufs: Vec<Box<[u32]>> = if is_master {
                    (0..SEND_RING).map(|_| vec![0u32; reply_words].into_boxed_slice()).collect()
                } else {
                    Vec::new()
                };
                let mut peers = Vec::new();
                if is_master {
                    for (worker, wgids) in all_gids.iter().enumerate().skip(1) {
                        let (local_idx, _) = match_hca_pair(rank0_gids, wgids);
                        let psn = ((rank as u32 + 1) * 1009 + (worker - 1) as u32) & 0x00ff_ffff;
                        peers.push(PeerLink::create(
                            &hcas[local_idx],
                            psn,
                            cfg.max_bytes,
                            0,
                            RECV_RING,
                            Some(&reply_bufs),
                        )?);
                    }
                } else {
                    let (_, local_idx) = match_hca_pair(rank0_gids, &all_gids[rank]);
                    let psn = ((rank as u32 + 1) * 1009) & 0x00ff_ffff;
                    peers.push(PeerLink::create(&hcas[local_idx], psn, cfg.max_bytes, SEND_RING, RECV_RING, None)?);
                }

                // Phase 2 (star): exchange per-peer QP endpoints (`lid`, `qpn`, `psn`, `gid`).
                let slot_count = world_size - 1;
                let mut wire = vec![0u8; slot_count * EP_WIRE_LEN];
                if is_master {
                    for (i, peer) in peers.iter().enumerate() {
                        peer.local_ep.encode(&mut wire[i * EP_WIRE_LEN..(i + 1) * EP_WIRE_LEN]);
                    }
                } else {
                    peers[0].local_ep.encode(&mut wire[0..EP_WIRE_LEN]);
                }
                let gathered = bootstrap.allgather_bytes(&wire)?;

                if is_master {
                    for (i, peer) in peers.iter().enumerate() {
                        let remote = QpEndpoint::decode(&gathered[i + 1][0..EP_WIRE_LEN]);
                        transition_qp_to_rts(peer.qp, peer.local_ep.psn, &remote, &cfg, peer.active_mtu)?;
                        for (slot, rb) in peer.recv_bufs.iter().enumerate() {
                            post_recv(peer.qp, rb, cfg.max_bytes, ((i << 5) | slot) as u64)?;
                        }
                    }
                } else {
                    let off = (rank - 1) * EP_WIRE_LEN;
                    let remote = QpEndpoint::decode(&gathered[0][off..off + EP_WIRE_LEN]);
                    transition_qp_to_rts(peers[0].qp, peers[0].local_ep.psn, &remote, &cfg, peers[0].active_mtu)?;
                    for (slot, rb) in peers[0].recv_bufs.iter().enumerate() {
                        post_recv(peers[0].qp, rb, cfg.max_bytes, slot as u64)?;
                    }
                }
                bootstrap.barrier()?;
                let names = peers.iter().map(|p| p.hca_name.as_str()).collect::<Vec<_>>().join("+");
                (peers, reply_bufs, Topology::Star { is_master }, names)
            };

            let pool =
                SumPool::new(if matches!(topo, Topology::Triangle { .. } | Topology::Star { is_master: true }) {
                    12
                } else {
                    8
                });
            Ok(Self {
                bootstrap,
                hca_name,
                inner: Mutex::new(RdmaInner { peers, reply_bufs, pool, max_bytes: cfg.max_bytes, topo }),
            })
        }

        pub fn hca_name(&self) -> &str {
            &self.hca_name
        }
    }

    impl Comm for RdmaComm {
        fn rank(&self) -> usize {
            self.bootstrap.rank()
        }

        fn world_size(&self) -> usize {
            self.bootstrap.world_size()
        }

        fn allreduce_sum_f32(&self, buf: &mut [f32]) -> Result<(), ModelError> {
            if buf.is_empty() {
                return Ok(());
            }
            let mut inner = self.inner.lock().expect("rdma comm poisoned");
            if let Topology::Triangle { rank, n_rails } = inner.topo {
                return triangle_allreduce_f32(&mut inner, rank, n_rails, buf);
            }
            let is_master = matches!(inner.topo, Topology::Star { is_master: true });
            let max_elems = (inner.max_bytes / 4).max(1);
            let max_bytes = inner.max_bytes;
            let n_chunks = buf.len().div_ceil(max_elems);
            if is_master {
                let mut send_in_flight = 0usize;
                for c in 0..n_chunks {
                    let start = c * max_elems;
                    let end = (start + max_elems).min(buf.len());
                    let chunk = &mut buf[start..end];
                    let n = chunk.len();
                    let byte_len = n * 4;
                    let s_slot = c % SEND_RING;
                    for peer in &inner.peers {
                        poll_completions(peer.recv_cq, 1)?;
                    }
                    if send_in_flight == PIPE_DEPTH {
                        for peer in &inner.peers {
                            poll_completions(peer.send_cq, 1)?;
                        }
                        send_in_flight -= 1;
                    }
                    let reply_ptr = inner.reply_bufs[s_slot].as_mut_ptr() as *mut f32;
                    if n >= 65536 && inner.peers.len() == 2 {
                        let r0 = inner.peers[0].recv_bufs[inner.peers[0].recv_idx].data.as_ptr();
                        let r1 = inner.peers[1].recv_bufs[inner.peers[1].recv_idx].data.as_ptr();
                        inner.pool.execute(PoolJob::SumF32TwoPeers {
                            dst: chunk.as_mut_ptr(),
                            r0,
                            r1,
                            reply: reply_ptr,
                            len: n,
                        });
                    } else {
                        for peer in &inner.peers {
                            let slot = peer.recv_idx;
                            for (acc, &v) in chunk.iter_mut().zip(&peer.recv_bufs[slot].data[..n]) {
                                *acc += v;
                            }
                        }
                        // SAFETY: `reply_ptr` points to `reply_bufs[s_slot]` with at least `n` f32s.
                        unsafe {
                            std::ptr::copy_nonoverlapping(chunk.as_ptr(), reply_ptr, n);
                        }
                    }
                    let reply_addr = inner.reply_bufs[s_slot].as_ptr() as u64;
                    for (i, peer) in inner.peers.iter_mut().enumerate() {
                        let slot = peer.recv_idx;
                        post_recv(peer.qp, &peer.recv_bufs[slot], max_bytes, ((i << 4) | slot) as u64)?;
                        peer.recv_idx = (slot + 1) % RECV_RING;
                        post_send_raw(peer.qp, reply_addr, peer.reply_lkey(s_slot), byte_len, 1000 + i as u64)?;
                    }
                    send_in_flight += 1;
                }
                if send_in_flight > 0 {
                    for peer in &inner.peers {
                        poll_completions(peer.send_cq, send_in_flight)?;
                    }
                }
            } else {
                let mut in_flight = 0usize;
                let mut reply_c = 0usize;
                let RdmaInner { peers, pool, .. } = &mut *inner;
                let peer = &mut peers[0];
                for c in 0..n_chunks {
                    if in_flight == PIPE_DEPTH {
                        poll_completions(peer.send_cq, 1)?;
                        poll_completions(peer.recv_cq, 1)?;
                        let rstart = reply_c * max_elems;
                        let rend = (rstart + max_elems).min(buf.len());
                        let rbytes = (rend - rstart) * 4;
                        let rslot = peer.recv_idx;
                        // SAFETY: `buf[rstart..rend]` is a valid uniquely borrowed slice of `rbytes` bytes.
                        let dst_bytes = unsafe {
                            std::slice::from_raw_parts_mut(buf[rstart..rend].as_mut_ptr() as *mut u8, rbytes)
                        };
                        pool.copy_bytes(dst_bytes, &peer.recv_bufs[rslot].as_bytes()[..rbytes]);
                        post_recv(peer.qp, &peer.recv_bufs[rslot], max_bytes, rslot as u64)?;
                        peer.recv_idx = (rslot + 1) % RECV_RING;
                        reply_c += 1;
                        in_flight -= 1;
                    }
                    let start = c * max_elems;
                    let end = (start + max_elems).min(buf.len());
                    let byte_len = (end - start) * 4;
                    let s_slot = c % SEND_RING;
                    // SAFETY: `buf[start..end]` is a valid slice of `byte_len` bytes.
                    let src_bytes =
                        unsafe { std::slice::from_raw_parts(buf[start..end].as_ptr() as *const u8, byte_len) };
                    pool.copy_bytes(&mut peer.send_bufs[s_slot].as_bytes_mut()[..byte_len], src_bytes);
                    post_send(peer.qp, &peer.send_bufs[s_slot], byte_len, 2 + s_slot as u64)?;
                    in_flight += 1;
                }
                while in_flight > 0 {
                    poll_completions(peer.send_cq, 1)?;
                    poll_completions(peer.recv_cq, 1)?;
                    let rstart = reply_c * max_elems;
                    let rend = (rstart + max_elems).min(buf.len());
                    let rbytes = (rend - rstart) * 4;
                    let rslot = peer.recv_idx;
                    // SAFETY: `buf[rstart..rend]` is a valid uniquely borrowed slice of `rbytes` bytes.
                    let dst_bytes =
                        unsafe { std::slice::from_raw_parts_mut(buf[rstart..rend].as_mut_ptr() as *mut u8, rbytes) };
                    pool.copy_bytes(dst_bytes, &peer.recv_bufs[rslot].as_bytes()[..rbytes]);
                    post_recv(peer.qp, &peer.recv_bufs[rslot], max_bytes, rslot as u64)?;
                    peer.recv_idx = (rslot + 1) % RECV_RING;
                    reply_c += 1;
                    in_flight -= 1;
                }
            }
            Ok(())
        }

        fn allreduce_sum_bf16(&self, buf: &mut [u16]) -> Result<(), ModelError> {
            if buf.is_empty() {
                return Ok(());
            }
            let mut inner = self.inner.lock().expect("rdma comm poisoned");
            if let Topology::Triangle { rank, n_rails } = inner.topo {
                return triangle_allreduce_bf16(&mut inner, rank, n_rails, buf);
            }
            let is_master = matches!(inner.topo, Topology::Star { is_master: true });
            let max_elems = (inner.max_bytes / 2).max(1);
            let max_bytes = inner.max_bytes;
            let n_chunks = buf.len().div_ceil(max_elems);
            if is_master {
                let mut send_in_flight = 0usize;
                for c in 0..n_chunks {
                    let start = c * max_elems;
                    let end = (start + max_elems).min(buf.len());
                    let chunk = &mut buf[start..end];
                    let n = chunk.len();
                    let byte_len = n * 2;
                    let s_slot = c % SEND_RING;
                    for peer in &inner.peers {
                        poll_completions(peer.recv_cq, 1)?;
                    }
                    if send_in_flight == PIPE_DEPTH {
                        for peer in &inner.peers {
                            poll_completions(peer.send_cq, 1)?;
                        }
                        send_in_flight -= 1;
                    }
                    let reply_ptr = inner.reply_bufs[s_slot].as_mut_ptr() as *mut u16;
                    if n >= 65536 && inner.peers.len() == 2 {
                        let r0 = inner.peers[0].recv_bufs[inner.peers[0].recv_idx].as_u16_slice().as_ptr();
                        let r1 = inner.peers[1].recv_bufs[inner.peers[1].recv_idx].as_u16_slice().as_ptr();
                        inner.pool.execute(PoolJob::SumBf16TwoPeers {
                            dst: chunk.as_mut_ptr(),
                            r0,
                            r1,
                            reply: reply_ptr,
                            len: n,
                        });
                    } else {
                        for (i, dst) in chunk.iter_mut().enumerate() {
                            let mut acc = bf16_to_f32(*dst);
                            for peer in &inner.peers {
                                acc += bf16_to_f32(peer.recv_bufs[peer.recv_idx].as_u16_slice()[i]);
                            }
                            let b = f32_to_bf16_rne(acc);
                            *dst = b;
                            // SAFETY: `reply_ptr` points to `reply_bufs[s_slot]` with at least `n` u16s.
                            unsafe {
                                *reply_ptr.add(i) = b;
                            }
                        }
                    }
                    let reply_addr = inner.reply_bufs[s_slot].as_ptr() as u64;
                    for (i, peer) in inner.peers.iter_mut().enumerate() {
                        let slot = peer.recv_idx;
                        post_recv(peer.qp, &peer.recv_bufs[slot], max_bytes, ((i << 4) | slot) as u64)?;
                        peer.recv_idx = (slot + 1) % RECV_RING;
                        post_send_raw(peer.qp, reply_addr, peer.reply_lkey(s_slot), byte_len, 3000 + i as u64)?;
                    }
                    send_in_flight += 1;
                }
                if send_in_flight > 0 {
                    for peer in &inner.peers {
                        poll_completions(peer.send_cq, send_in_flight)?;
                    }
                }
            } else {
                let mut in_flight = 0usize;
                let mut reply_c = 0usize;
                let RdmaInner { peers, pool, .. } = &mut *inner;
                let peer = &mut peers[0];
                for c in 0..n_chunks {
                    if in_flight == PIPE_DEPTH {
                        poll_completions(peer.send_cq, 1)?;
                        poll_completions(peer.recv_cq, 1)?;
                        let rstart = reply_c * max_elems;
                        let rend = (rstart + max_elems).min(buf.len());
                        let rbytes = (rend - rstart) * 2;
                        let rslot = peer.recv_idx;
                        // SAFETY: `buf[rstart..rend]` is a valid uniquely borrowed slice of `rbytes` bytes.
                        let dst_bytes = unsafe {
                            std::slice::from_raw_parts_mut(buf[rstart..rend].as_mut_ptr() as *mut u8, rbytes)
                        };
                        pool.copy_bytes(dst_bytes, &peer.recv_bufs[rslot].as_bytes()[..rbytes]);
                        post_recv(peer.qp, &peer.recv_bufs[rslot], max_bytes, rslot as u64)?;
                        peer.recv_idx = (rslot + 1) % RECV_RING;
                        reply_c += 1;
                        in_flight -= 1;
                    }
                    let start = c * max_elems;
                    let end = (start + max_elems).min(buf.len());
                    let byte_len = (end - start) * 2;
                    let s_slot = c % SEND_RING;
                    // SAFETY: `buf[start..end]` is a valid slice of `byte_len` bytes.
                    let src_bytes =
                        unsafe { std::slice::from_raw_parts(buf[start..end].as_ptr() as *const u8, byte_len) };
                    pool.copy_bytes(&mut peer.send_bufs[s_slot].as_bytes_mut()[..byte_len], src_bytes);
                    post_send(peer.qp, &peer.send_bufs[s_slot], byte_len, 4 + s_slot as u64)?;
                    in_flight += 1;
                }
                while in_flight > 0 {
                    poll_completions(peer.send_cq, 1)?;
                    poll_completions(peer.recv_cq, 1)?;
                    let rstart = reply_c * max_elems;
                    let rend = (rstart + max_elems).min(buf.len());
                    let rbytes = (rend - rstart) * 2;
                    let rslot = peer.recv_idx;
                    // SAFETY: `buf[rstart..rend]` is a valid uniquely borrowed slice of `rbytes` bytes.
                    let dst_bytes =
                        unsafe { std::slice::from_raw_parts_mut(buf[rstart..rend].as_mut_ptr() as *mut u8, rbytes) };
                    pool.copy_bytes(dst_bytes, &peer.recv_bufs[rslot].as_bytes()[..rbytes]);
                    post_recv(peer.qp, &peer.recv_bufs[rslot], max_bytes, rslot as u64)?;
                    peer.recv_idx = (rslot + 1) % RECV_RING;
                    reply_c += 1;
                    in_flight -= 1;
                }
            }
            Ok(())
        }

        fn broadcast_u32(&self, root: usize, buf: &mut [u32]) -> Result<(), ModelError> {
            if buf.is_empty() {
                return Ok(());
            }
            let mut inner = self.inner.lock().expect("rdma comm poisoned");
            let max_elems = (inner.max_bytes / 4).max(1);
            let max_bytes = inner.max_bytes;
            match inner.topo {
                Topology::Triangle { rank, n_rails } => {
                    if root >= 3 {
                        return Err(ModelError::Format(format!("broadcast root {root} >= world_size 3")));
                    }
                    let others = other_ranks_3(rank);
                    let src_peer_idx = if rank != root {
                        others.iter().position(|&r| r == root).expect("triangle mesh connects all 3 ranks") * n_rails
                    } else {
                        0
                    };
                    for chunk in buf.chunks_mut(max_elems) {
                        let n = chunk.len();
                        let byte_len = n * 4;
                        if rank == root {
                            inner.reply_bufs[0][..n].copy_from_slice(chunk);
                            let reply_addr = inner.reply_bufs[0].as_ptr() as u64;
                            for pi in 0..2 {
                                let link = &inner.peers[pi * n_rails];
                                post_send_raw(link.qp, reply_addr, link.reply_lkey(0), byte_len, 2000 + pi as u64)?;
                            }
                            for pi in 0..2 {
                                poll_completions(inner.peers[pi * n_rails].send_cq, 1)?;
                            }
                        } else {
                            let peer = &mut inner.peers[src_peer_idx];
                            poll_completions(peer.recv_cq, 1)?;
                            let slot = peer.recv_idx;
                            for (dst, &src) in chunk.iter_mut().zip(&peer.recv_bufs[slot].data[..n]) {
                                *dst = src.to_bits();
                            }
                            post_recv(peer.qp, &peer.recv_bufs[slot], max_bytes, ((src_peer_idx << 5) | slot) as u64)?;
                            peer.recv_idx = (slot + 1) % peer.recv_bufs.len();
                        }
                    }
                }
                Topology::Star { is_master } => {
                    if root != 0 {
                        drop(inner);
                        return self.bootstrap.broadcast_u32(root, buf);
                    }
                    for chunk in buf.chunks_mut(max_elems) {
                        let n = chunk.len();
                        let byte_len = n * 4;
                        if is_master {
                            inner.reply_bufs[0][..n].copy_from_slice(chunk);
                            let reply_addr = inner.reply_bufs[0].as_ptr() as u64;
                            for (i, peer) in inner.peers.iter_mut().enumerate() {
                                post_send_raw(peer.qp, reply_addr, peer.reply_lkey(0), byte_len, 2000 + i as u64)?;
                            }
                            for peer in &inner.peers {
                                poll_completions(peer.send_cq, 1)?;
                            }
                        } else {
                            let peer = &mut inner.peers[0];
                            poll_completions(peer.recv_cq, 1)?;
                            let slot = peer.recv_idx;
                            for (dst, &src) in chunk.iter_mut().zip(&peer.recv_bufs[slot].data[..n]) {
                                *dst = src.to_bits();
                            }
                            post_recv(peer.qp, &peer.recv_bufs[slot], max_bytes, slot as u64)?;
                            peer.recv_idx = (slot + 1) % RECV_RING;
                        }
                    }
                }
            }
            Ok(())
        }

        fn barrier(&self) -> Result<(), ModelError> {
            self.bootstrap.barrier()
        }

        fn allgather_u32(&self, send: &[u32], recv: &mut [u32]) -> Result<(), ModelError> {
            let ws = self.bootstrap.world_size();
            let n = send.len();
            if recv.len() != ws * n {
                return Err(ModelError::Format(format!(
                    "allgather_u32 recv len {} != world_size ({ws}) * send len ({n})",
                    recv.len()
                )));
            }
            if n == 0 {
                return Ok(());
            }
            let mut inner = self.inner.lock().expect("rdma comm poisoned");
            if let Topology::Triangle { rank, n_rails } = inner.topo {
                let others = other_ranks_3(rank);
                recv[rank * n..(rank + 1) * n].copy_from_slice(send);
                let max_elems = (inner.max_bytes / 4).max(1);
                let max_bytes = inner.max_bytes;
                let mut off = 0usize;
                while off < n {
                    let cn = (n - off).min(max_elems);
                    let byte_len = cn * 4;
                    inner.reply_bufs[0][..cn].copy_from_slice(&send[off..off + cn]);
                    let reply_addr = inner.reply_bufs[0].as_ptr() as u64;
                    for pi in 0..2 {
                        let link = &inner.peers[pi * n_rails];
                        post_send_raw(link.qp, reply_addr, link.reply_lkey(0), byte_len, 2100 + pi as u64)?;
                    }
                    for (pi, &peer_rank) in others.iter().enumerate() {
                        let peer_idx = pi * n_rails;
                        let peer = &mut inner.peers[peer_idx];
                        poll_completions(peer.recv_cq, 1)?;
                        let slot = peer.recv_idx;
                        let dst_slice = &mut recv[peer_rank * n + off..peer_rank * n + off + cn];
                        for (dst, &src) in dst_slice.iter_mut().zip(&peer.recv_bufs[slot].data[..cn]) {
                            *dst = src.to_bits();
                        }
                        post_recv(peer.qp, &peer.recv_bufs[slot], max_bytes, ((peer_idx << 5) | slot) as u64)?;
                        peer.recv_idx = (slot + 1) % peer.recv_bufs.len();
                    }
                    for pi in 0..2 {
                        poll_completions(inner.peers[pi * n_rails].send_cq, 1)?;
                    }
                    off += cn;
                }
                return Ok(());
            }
            drop(inner);
            let my_rank = self.rank();
            for r in 0..ws {
                let slot = &mut recv[r * n..(r + 1) * n];
                if r == my_rank {
                    slot.copy_from_slice(send);
                }
                self.broadcast_u32(r, slot)?;
            }
            Ok(())
        }

        unsafe fn register_direct_buf(&self, ptr: *const u8, len: usize) {
            if ptr.is_null() || len == 0 {
                return;
            }
            let mut inner = self.inner.lock().expect("rdma comm poisoned");
            let addr = ptr as usize;
            let access =
                (ibv::IBV_ACCESS_LOCAL_WRITE | ibv::IBV_ACCESS_REMOTE_WRITE | ibv::IBV_ACCESS_REMOTE_READ) as i32;
            let mut rkeys = Vec::with_capacity(inner.peers.len());
            for peer in &mut inner.peers {
                if let Some(existing) = peer.direct_mrs.iter().find(|d| d.addr == addr && d.len == len) {
                    // SAFETY: `existing.mr` is non-null and valid until unregistered.
                    rkeys.push(unsafe { (*existing.mr).rkey });
                    continue;
                }
                // SAFETY: caller upholds the `Comm::register_direct_buf` contract that `[ptr, ptr + len)`
                // remains valid and unmoved until `unregister_direct_buf(ptr)` is called.
                let mr = unsafe { ibv::dluth_ibv_reg_mr(peer.pd, ptr as *mut c_void, len, access) };
                if !mr.is_null() {
                    // SAFETY: `mr` was just returned non-null by `dluth_ibv_reg_mr`.
                    let rk = unsafe { (*mr).rkey };
                    rkeys.push(rk);
                    peer.direct_mrs.push(DirectMr { addr, len, mr, remote_addr: 0, remote_rkey: 0 });
                } else {
                    rkeys.push(0);
                }
            }

            // Exchange `(addr, len, rkeys)` across the 3-node triangle mesh so AllGather can issue
            // zero-copy `IBV_WR_RDMA_WRITE_WITH_IMM` directly into each peer's mapped buffer.
            if let Topology::Triangle { rank, n_rails } = inner.topo {
                let disable_direct_ag = std::env::var_os("DLUTH_RDMA_NO_DIRECT_AG").is_some();
                let slots = 2 * n_rails;
                let mut wire = vec![0u8; 16 + slots * 4];
                let adv_addr = if disable_direct_ag { 0u64 } else { addr as u64 };
                wire[0..8].copy_from_slice(&adv_addr.to_le_bytes());
                wire[8..16].copy_from_slice(&(len as u64).to_le_bytes());
                for (i, &rk) in rkeys.iter().take(slots).enumerate() {
                    let v = if disable_direct_ag { 0u32 } else { rk };
                    wire[16 + i * 4..20 + i * 4].copy_from_slice(&v.to_le_bytes());
                }
                if let Ok(gathered) = self.bootstrap.allgather_bytes(&wire) {
                    let others = other_ranks_3(rank);
                    for (pi, &peer_rank) in others.iter().enumerate() {
                        let remote_pi =
                            other_ranks_3(peer_rank).iter().position(|&r| r == rank).expect("symmetric mesh");
                        let raw = &gathered[peer_rank];
                        let raddr = u64::from_le_bytes(raw[0..8].try_into().unwrap());
                        let rlen = u64::from_le_bytes(raw[8..16].try_into().unwrap());
                        if raddr == 0 || rlen != len as u64 {
                            continue;
                        }
                        for rl in 0..n_rails {
                            let local_slot = pi * n_rails + rl;
                            let remote_slot = remote_pi * n_rails + rl;
                            let rkey =
                                u32::from_le_bytes(raw[16 + remote_slot * 4..20 + remote_slot * 4].try_into().unwrap());
                            if rkey != 0 {
                                if let Some(d) = inner.peers[local_slot]
                                    .direct_mrs
                                    .iter_mut()
                                    .find(|d| d.addr == addr && d.len == len)
                                {
                                    d.remote_addr = raddr;
                                    d.remote_rkey = rkey;
                                }
                            }
                        }
                    }
                }
            }
        }

        fn unregister_direct_buf(&self, ptr: *const u8) {
            if ptr.is_null() {
                return;
            }
            let mut inner = self.inner.lock().expect("rdma comm poisoned");
            let addr = ptr as usize;
            for peer in &mut inner.peers {
                peer.direct_mrs.retain(|d| {
                    if d.addr == addr {
                        if !d.mr.is_null() {
                            // SAFETY: `d.mr` was registered on `peer.pd` and caller is unregistering
                            // before freeing the backing memory.
                            unsafe {
                                ibv::ibv_dereg_mr(d.mr);
                            }
                        }
                        false
                    } else {
                        true
                    }
                });
            }
        }
    }

    /// 1-hop direct-mesh 3-node ReduceScatter + AllGather for F32 preserving exact `(r0 + r1) + r2` order.
    fn triangle_allreduce_f32(
        inner: &mut RdmaInner,
        rank: usize,
        n_rails: usize,
        buf: &mut [f32],
    ) -> Result<(), ModelError> {
        let max_bytes = inner.max_bytes;
        let cuts = triangle_cuts(buf.len());
        let others = other_ranks_3(rank);
        let active_rails = if n_rails >= 2 && buf.len() * 4 >= DUAL_RAIL_MIN_BYTES * 3 { 2 } else { 1 };
        let rail_cap_elems = (max_bytes / 4).max(1);
        let chunk_cap_elems = rail_cap_elems * active_rails;
        let max_chunks = (0..3).map(|r| (cuts[r + 1] - cuts[r]).div_ceil(chunk_cap_elems)).max().unwrap_or(0);

        let RdmaInner { peers, reply_bufs, pool, .. } = inner;
        let total_bytes = buf.len() * 4;
        let all_direct_send = (0..2).all(|pi| {
            (0..active_rails)
                .all(|rl| peers[pi * n_rails + rl].find_direct_lkey(buf.as_ptr() as *const u8, total_bytes).is_some())
        });
        let wave_pipe = if all_direct_send { TRIANGLE_PIPE } else { 1 };

        for wave_start in (0..max_chunks).step_by(wave_pipe) {
            let wave_end = (wave_start + wave_pipe).min(max_chunks);
            let mut rs_sent = [[0usize; 2]; 2];
            let mut ag_sent = [0usize; 2];

            // Phase A: fire all ReduceScatter chunks in this wave so all rails saturate immediately.
            for c in wave_start..wave_end {
                for (pi, &peer_rank) in others.iter().enumerate() {
                    let s0 = cuts[peer_rank] + c * chunk_cap_elems;
                    let s1 = cuts[peer_rank + 1].min(s0 + chunk_cap_elems);
                    if s0 >= s1 {
                        continue;
                    }
                    let n = s1 - s0;
                    let splits = rail_split(n, active_rails);
                    for (rl, &(r_lo, r_hi)) in splits.iter().enumerate().take(active_rails) {
                        if r_lo >= r_hi {
                            continue;
                        }
                        let byte_len = (r_hi - r_lo) * 4;
                        let link = &mut peers[pi * n_rails + rl];
                        let src_ptr = buf[s0 + r_lo..s0 + r_hi].as_ptr() as *const u8;
                        if let Some(lkey) = link.find_direct_lkey(src_ptr, byte_len) {
                            post_send_raw(link.qp, src_ptr as u64, lkey, byte_len, 100 + (c * 8 + pi * 4 + rl) as u64)?;
                        } else {
                            // SAFETY: `buf[s0 + r_lo .. s0 + r_hi]` is a valid slice of `byte_len` bytes.
                            let src = unsafe { std::slice::from_raw_parts(src_ptr, byte_len) };
                            pool.copy_bytes(&mut link.send_bufs[0].as_bytes_mut()[..byte_len], src);
                            post_send(link.qp, &link.send_bufs[0], byte_len, 100 + (c * 8 + pi * 4 + rl) as u64)?;
                        }
                        rs_sent[pi][rl] += 1;
                    }
                }
            }

            // Phase B: receive ReduceScatter chunks in FIFO order, sum in-place, and issue
            // zero-copy `IBV_WR_RDMA_WRITE_WITH_IMM` AllGather directly into remote peers' buffers.
            for c in wave_start..wave_end {
                let m0 = cuts[rank] + c * chunk_cap_elems;
                let m1 = cuts[rank + 1].min(m0 + chunk_cap_elems);
                if m0 >= m1 {
                    continue;
                }
                let n = m1 - m0;
                let splits = rail_split(n, active_rails);
                for (rl, &(r_lo, r_hi)) in splits.iter().enumerate().take(active_rails) {
                    if r_lo >= r_hi {
                        continue;
                    }
                    let rn = r_hi - r_lo;
                    let byte_len = rn * 4;
                    let idx0 = rl;
                    let idx1 = n_rails + rl;
                    poll_completions(peers[idx0].recv_cq, 1)?;
                    poll_completions(peers[idx1].recv_cq, 1)?;
                    let rslot0 = peers[idx0].recv_idx;
                    let rslot1 = peers[idx1].recv_idx;
                    let p0_ptr = peers[idx0].recv_bufs[rslot0].data.as_ptr();
                    let p1_ptr = peers[idx1].recv_bufs[rslot1].data.as_ptr();
                    let local_ptr = buf[m0 + r_lo..m0 + r_hi].as_mut_ptr();
                    let direct_remote = peers[idx0]
                        .find_direct_remote(local_ptr as *const u8, byte_len)
                        .zip(peers[idx1].find_direct_remote(local_ptr as *const u8, byte_len));
                    let direct_lkey = if direct_remote.is_none() {
                        peers[idx0]
                            .find_direct_lkey(local_ptr as *const u8, byte_len)
                            .zip(peers[idx1].find_direct_lkey(local_ptr as *const u8, byte_len))
                    } else {
                        None
                    };
                    let reply_ptr = if direct_remote.is_some() || direct_lkey.is_some() {
                        std::ptr::null_mut()
                    } else {
                        reply_bufs[rl].as_mut_ptr() as *mut f32
                    };
                    let (a, b, c_ptr) = match rank {
                        0 => (local_ptr as *const f32, p0_ptr, p1_ptr),
                        1 => (p0_ptr, local_ptr as *const f32, p1_ptr),
                        2 => (p0_ptr, p1_ptr, local_ptr as *const f32),
                        _ => unreachable!(),
                    };
                    if rn >= 32768 {
                        pool.execute(PoolJob::SumF32Three {
                            a,
                            b,
                            c: c_ptr,
                            out_local: local_ptr,
                            out_reply: reply_ptr,
                            len: rn,
                        });
                    } else {
                        // SAFETY: `[0, rn)` is within `a`, `b`, `c_ptr`, `local_ptr`, and (if non-null) `reply_ptr`.
                        unsafe {
                            sum_f32_three_slice(a, b, c_ptr, local_ptr, reply_ptr, 0, rn);
                        }
                    }
                    post_recv(
                        peers[idx0].qp,
                        &peers[idx0].recv_bufs[rslot0],
                        max_bytes,
                        ((idx0 << 5) | rslot0) as u64,
                    )?;
                    peers[idx0].recv_idx = (rslot0 + 1) % peers[idx0].recv_bufs.len();
                    post_recv(
                        peers[idx1].qp,
                        &peers[idx1].recv_bufs[rslot1],
                        max_bytes,
                        ((idx1 << 5) | rslot1) as u64,
                    )?;
                    peers[idx1].recv_idx = (rslot1 + 1) % peers[idx1].recv_bufs.len();

                    if let Some(((lkey0, raddr0, rkey0), (lkey1, raddr1, rkey1))) = direct_remote {
                        let local_addr = local_ptr as u64;
                        let imm = 0xA600_0000u32 | (c as u32);
                        post_rdma_write_with_imm(
                            peers[idx0].qp,
                            local_addr,
                            lkey0,
                            raddr0,
                            rkey0,
                            byte_len,
                            imm,
                            200 + (c * 4 + rl) as u64,
                        )?;
                        post_rdma_write_with_imm(
                            peers[idx1].qp,
                            local_addr,
                            lkey1,
                            raddr1,
                            rkey1,
                            byte_len,
                            imm,
                            250 + (c * 4 + rl) as u64,
                        )?;
                    } else if let Some((lkey0, lkey1)) = direct_lkey {
                        let local_addr = local_ptr as u64;
                        post_send_raw(peers[idx0].qp, local_addr, lkey0, byte_len, 200 + (c * 4 + rl) as u64)?;
                        post_send_raw(peers[idx1].qp, local_addr, lkey1, byte_len, 250 + (c * 4 + rl) as u64)?;
                    } else {
                        let reply_addr = reply_bufs[rl].as_ptr() as u64;
                        post_send_raw(
                            peers[idx0].qp,
                            reply_addr,
                            peers[idx0].reply_lkey(rl),
                            byte_len,
                            200 + (c * 4 + rl) as u64,
                        )?;
                        post_send_raw(
                            peers[idx1].qp,
                            reply_addr,
                            peers[idx1].reply_lkey(rl),
                            byte_len,
                            250 + (c * 4 + rl) as u64,
                        )?;
                    }
                    ag_sent[rl] += 1;
                }
            }

            // Phase C: collect AllGather completions (zero CPU copy on `IBV_WC_RECV_RDMA_WITH_IMM`).
            for c in wave_start..wave_end {
                for (pi, &peer_rank) in others.iter().enumerate() {
                    let s0 = cuts[peer_rank] + c * chunk_cap_elems;
                    let s1 = cuts[peer_rank + 1].min(s0 + chunk_cap_elems);
                    if s0 >= s1 {
                        continue;
                    }
                    let n = s1 - s0;
                    let splits = rail_split(n, active_rails);
                    for (rl, &(r_lo, r_hi)) in splits.iter().enumerate().take(active_rails) {
                        if r_lo >= r_hi {
                            continue;
                        }
                        let byte_len = (r_hi - r_lo) * 4;
                        let lidx = pi * n_rails + rl;
                        let link = &mut peers[lidx];
                        let opcode = poll_one_recv_opcode(link.recv_cq)?;
                        let rslot = link.recv_idx;
                        if opcode != ibv::IBV_WC_RECV_RDMA_WITH_IMM {
                            // SAFETY: `buf[s0 + r_lo .. s0 + r_hi]` is uniquely borrowed and holds `byte_len` bytes.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    buf[s0 + r_lo..s0 + r_hi].as_mut_ptr() as *mut u8,
                                    byte_len,
                                )
                            };
                            pool.copy_bytes(dst, &link.recv_bufs[rslot].as_bytes()[..byte_len]);
                        }
                        post_recv(link.qp, &link.recv_bufs[rslot], max_bytes, ((lidx << 5) | rslot) as u64)?;
                        link.recv_idx = (rslot + 1) % link.recv_bufs.len();
                    }
                }
            }

            // Phase D: drain send completions for this wave before returning or starting the next wave.
            for (pi, _) in others.iter().enumerate() {
                for rl in 0..active_rails {
                    let expected = rs_sent[pi][rl] + ag_sent[rl];
                    if expected > 0 {
                        poll_completions(peers[pi * n_rails + rl].send_cq, expected)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// 1-hop direct-mesh 3-node ReduceScatter + AllGather for BF16 preserving exact `(r0 + r1) + r2` order.
    fn triangle_allreduce_bf16(
        inner: &mut RdmaInner,
        rank: usize,
        n_rails: usize,
        buf: &mut [u16],
    ) -> Result<(), ModelError> {
        let max_bytes = inner.max_bytes;
        let cuts = triangle_cuts(buf.len());
        let others = other_ranks_3(rank);
        let active_rails = if n_rails >= 2 && buf.len() * 2 >= DUAL_RAIL_MIN_BYTES * 3 { 2 } else { 1 };
        let rail_cap_elems = (max_bytes / 2).max(1);
        let chunk_cap_elems = rail_cap_elems * active_rails;
        let max_chunks = (0..3).map(|r| (cuts[r + 1] - cuts[r]).div_ceil(chunk_cap_elems)).max().unwrap_or(0);

        let RdmaInner { peers, reply_bufs, pool, .. } = inner;
        let total_bytes = buf.len() * 2;
        let all_direct_send = (0..2).all(|pi| {
            (0..active_rails)
                .all(|rl| peers[pi * n_rails + rl].find_direct_lkey(buf.as_ptr() as *const u8, total_bytes).is_some())
        });
        let wave_pipe = if all_direct_send { TRIANGLE_PIPE } else { 1 };

        for wave_start in (0..max_chunks).step_by(wave_pipe) {
            let wave_end = (wave_start + wave_pipe).min(max_chunks);
            let mut rs_sent = [[0usize; 2]; 2];
            let mut ag_sent = [0usize; 2];

            // Phase A: fire all ReduceScatter chunks in this wave so all rails saturate immediately.
            for c in wave_start..wave_end {
                for (pi, &peer_rank) in others.iter().enumerate() {
                    let s0 = cuts[peer_rank] + c * chunk_cap_elems;
                    let s1 = cuts[peer_rank + 1].min(s0 + chunk_cap_elems);
                    if s0 >= s1 {
                        continue;
                    }
                    let n = s1 - s0;
                    let splits = rail_split(n, active_rails);
                    for (rl, &(r_lo, r_hi)) in splits.iter().enumerate().take(active_rails) {
                        if r_lo >= r_hi {
                            continue;
                        }
                        let byte_len = (r_hi - r_lo) * 2;
                        let link = &mut peers[pi * n_rails + rl];
                        let src_ptr = buf[s0 + r_lo..s0 + r_hi].as_ptr() as *const u8;
                        if let Some(lkey) = link.find_direct_lkey(src_ptr, byte_len) {
                            post_send_raw(link.qp, src_ptr as u64, lkey, byte_len, 300 + (c * 8 + pi * 4 + rl) as u64)?;
                        } else {
                            // SAFETY: `buf[s0 + r_lo .. s0 + r_hi]` is a valid slice of `byte_len` bytes.
                            let src = unsafe { std::slice::from_raw_parts(src_ptr, byte_len) };
                            pool.copy_bytes(&mut link.send_bufs[0].as_bytes_mut()[..byte_len], src);
                            post_send(link.qp, &link.send_bufs[0], byte_len, 300 + (c * 8 + pi * 4 + rl) as u64)?;
                        }
                        rs_sent[pi][rl] += 1;
                    }
                }
            }

            // Phase B: receive ReduceScatter chunks in FIFO order, sum in-place, and issue
            // zero-copy `IBV_WR_RDMA_WRITE_WITH_IMM` AllGather directly into remote peers' buffers.
            for c in wave_start..wave_end {
                let m0 = cuts[rank] + c * chunk_cap_elems;
                let m1 = cuts[rank + 1].min(m0 + chunk_cap_elems);
                if m0 >= m1 {
                    continue;
                }
                let n = m1 - m0;
                let splits = rail_split(n, active_rails);
                for (rl, &(r_lo, r_hi)) in splits.iter().enumerate().take(active_rails) {
                    if r_lo >= r_hi {
                        continue;
                    }
                    let rn = r_hi - r_lo;
                    let byte_len = rn * 2;
                    let idx0 = rl;
                    let idx1 = n_rails + rl;
                    poll_completions(peers[idx0].recv_cq, 1)?;
                    poll_completions(peers[idx1].recv_cq, 1)?;
                    let rslot0 = peers[idx0].recv_idx;
                    let rslot1 = peers[idx1].recv_idx;
                    let p0_ptr = peers[idx0].recv_bufs[rslot0].as_u16_slice().as_ptr();
                    let p1_ptr = peers[idx1].recv_bufs[rslot1].as_u16_slice().as_ptr();
                    let local_ptr = buf[m0 + r_lo..m0 + r_hi].as_mut_ptr();
                    let direct_remote = peers[idx0]
                        .find_direct_remote(local_ptr as *const u8, byte_len)
                        .zip(peers[idx1].find_direct_remote(local_ptr as *const u8, byte_len));
                    let direct_lkey = if direct_remote.is_none() {
                        peers[idx0]
                            .find_direct_lkey(local_ptr as *const u8, byte_len)
                            .zip(peers[idx1].find_direct_lkey(local_ptr as *const u8, byte_len))
                    } else {
                        None
                    };
                    let reply_ptr = if direct_remote.is_some() || direct_lkey.is_some() {
                        std::ptr::null_mut()
                    } else {
                        reply_bufs[rl].as_mut_ptr() as *mut u16
                    };
                    let (a, b, c_ptr) = match rank {
                        0 => (local_ptr as *const u16, p0_ptr, p1_ptr),
                        1 => (p0_ptr, local_ptr as *const u16, p1_ptr),
                        2 => (p0_ptr, p1_ptr, local_ptr as *const u16),
                        _ => unreachable!(),
                    };
                    if rn >= 32768 {
                        pool.execute(PoolJob::SumBf16Three {
                            a,
                            b,
                            c: c_ptr,
                            out_local: local_ptr,
                            out_reply: reply_ptr,
                            len: rn,
                        });
                    } else {
                        // SAFETY: `[0, rn)` is within `a`, `b`, `c_ptr`, `local_ptr`, and (if non-null) `reply_ptr`.
                        unsafe {
                            sum_bf16_three_slice(a, b, c_ptr, local_ptr, reply_ptr, 0, rn);
                        }
                    }
                    post_recv(
                        peers[idx0].qp,
                        &peers[idx0].recv_bufs[rslot0],
                        max_bytes,
                        ((idx0 << 5) | rslot0) as u64,
                    )?;
                    peers[idx0].recv_idx = (rslot0 + 1) % peers[idx0].recv_bufs.len();
                    post_recv(
                        peers[idx1].qp,
                        &peers[idx1].recv_bufs[rslot1],
                        max_bytes,
                        ((idx1 << 5) | rslot1) as u64,
                    )?;
                    peers[idx1].recv_idx = (rslot1 + 1) % peers[idx1].recv_bufs.len();

                    if let Some(((lkey0, raddr0, rkey0), (lkey1, raddr1, rkey1))) = direct_remote {
                        let local_addr = local_ptr as u64;
                        let imm = 0xB600_0000u32 | (c as u32);
                        post_rdma_write_with_imm(
                            peers[idx0].qp,
                            local_addr,
                            lkey0,
                            raddr0,
                            rkey0,
                            byte_len,
                            imm,
                            400 + (c * 4 + rl) as u64,
                        )?;
                        post_rdma_write_with_imm(
                            peers[idx1].qp,
                            local_addr,
                            lkey1,
                            raddr1,
                            rkey1,
                            byte_len,
                            imm,
                            450 + (c * 4 + rl) as u64,
                        )?;
                    } else if let Some((lkey0, lkey1)) = direct_lkey {
                        let local_addr = local_ptr as u64;
                        post_send_raw(peers[idx0].qp, local_addr, lkey0, byte_len, 400 + (c * 4 + rl) as u64)?;
                        post_send_raw(peers[idx1].qp, local_addr, lkey1, byte_len, 450 + (c * 4 + rl) as u64)?;
                    } else {
                        let reply_addr = reply_bufs[rl].as_ptr() as u64;
                        post_send_raw(
                            peers[idx0].qp,
                            reply_addr,
                            peers[idx0].reply_lkey(rl),
                            byte_len,
                            400 + (c * 4 + rl) as u64,
                        )?;
                        post_send_raw(
                            peers[idx1].qp,
                            reply_addr,
                            peers[idx1].reply_lkey(rl),
                            byte_len,
                            450 + (c * 4 + rl) as u64,
                        )?;
                    }
                    ag_sent[rl] += 1;
                }
            }

            // Phase C: collect AllGather completions (zero CPU copy on `IBV_WC_RECV_RDMA_WITH_IMM`).
            for c in wave_start..wave_end {
                for (pi, &peer_rank) in others.iter().enumerate() {
                    let s0 = cuts[peer_rank] + c * chunk_cap_elems;
                    let s1 = cuts[peer_rank + 1].min(s0 + chunk_cap_elems);
                    if s0 >= s1 {
                        continue;
                    }
                    let n = s1 - s0;
                    let splits = rail_split(n, active_rails);
                    for (rl, &(r_lo, r_hi)) in splits.iter().enumerate().take(active_rails) {
                        if r_lo >= r_hi {
                            continue;
                        }
                        let byte_len = (r_hi - r_lo) * 2;
                        let lidx = pi * n_rails + rl;
                        let link = &mut peers[lidx];
                        let opcode = poll_one_recv_opcode(link.recv_cq)?;
                        let rslot = link.recv_idx;
                        if opcode != ibv::IBV_WC_RECV_RDMA_WITH_IMM {
                            // SAFETY: `buf[s0 + r_lo .. s0 + r_hi]` is uniquely borrowed and holds `byte_len` bytes.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    buf[s0 + r_lo..s0 + r_hi].as_mut_ptr() as *mut u8,
                                    byte_len,
                                )
                            };
                            pool.copy_bytes(dst, &link.recv_bufs[rslot].as_bytes()[..byte_len]);
                        }
                        post_recv(link.qp, &link.recv_bufs[rslot], max_bytes, ((lidx << 5) | rslot) as u64)?;
                        link.recv_idx = (rslot + 1) % link.recv_bufs.len();
                    }
                }
            }

            // Phase D: drain send completions for this wave before returning or starting the next wave.
            for (pi, _) in others.iter().enumerate() {
                for rl in 0..active_rails {
                    let expected = rs_sent[pi][rl] + ag_sent[rl];
                    if expected > 0 {
                        poll_completions(peers[pi * n_rails + rl].send_cq, expected)?;
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(not(has_ibverbs))]
mod imp {
    use super::*;

    /// Stub when built without `libibverbs-dev`; `--comm auto` falls back to `TcpComm`.
    pub struct RdmaComm;

    impl RdmaComm {
        pub fn connect(
            _rank: usize,
            _world_size: usize,
            _master_addr: &str,
            _connect_timeout: Duration,
            _cfg: RdmaConfig,
        ) -> Result<Self, ModelError> {
            Err(ModelError::Unsupported(
                "dluth-cuda was built without libibverbs-dev; install libibverbs-dev or pass --comm tcp".into(),
            ))
        }

        pub fn hca_name(&self) -> &str {
            "none"
        }
    }

    impl Comm for RdmaComm {
        fn rank(&self) -> usize {
            0
        }
        fn world_size(&self) -> usize {
            1
        }
        fn allreduce_sum_f32(&self, _buf: &mut [f32]) -> Result<(), ModelError> {
            unreachable!()
        }
        fn broadcast_u32(&self, _root: usize, _buf: &mut [u32]) -> Result<(), ModelError> {
            unreachable!()
        }
        fn barrier(&self) -> Result<(), ModelError> {
            unreachable!()
        }
    }
}

pub use imp::RdmaComm;

#[cfg(test)]
mod tests {
    use super::{match_direct_hca_pairs, match_hca_pair, PoolJob, SumPool};
    use dluth_model::comm::{bf16_to_f32, f32_to_bf16_rne};

    fn v4_gid(a: u8, b: u8, c: u8, d: u8) -> [u8; 16] {
        [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff, a, b, c, d]
    }

    #[test]
    fn match_hca_pair_selects_direct_mesh_subnets_on_3_node_triangle() {
        let dgx1 = [v4_gid(10, 10, 0, 1), v4_gid(10, 10, 1, 1), v4_gid(10, 10, 4, 2), v4_gid(10, 10, 5, 2)];
        let dgx2 = [v4_gid(10, 10, 0, 2), v4_gid(10, 10, 1, 2), v4_gid(10, 10, 2, 1), v4_gid(10, 10, 3, 1)];
        let dgx3 = [v4_gid(10, 10, 2, 2), v4_gid(10, 10, 3, 2), v4_gid(10, 10, 4, 1), v4_gid(10, 10, 5, 1)];
        assert_eq!(match_hca_pair(&dgx1, &dgx2), (0, 0));
        assert_eq!(match_hca_pair(&dgx1, &dgx3), (2, 2));
        assert_eq!(match_direct_hca_pairs(&dgx1, &dgx2), vec![(0, 0), (1, 1)]);
        assert_eq!(match_direct_hca_pairs(&dgx1, &dgx3), vec![(2, 2), (3, 3)]);
        assert_eq!(match_direct_hca_pairs(&dgx2, &dgx3), vec![(2, 0), (3, 1)]);
    }

    #[test]
    fn sum_pool_f32_bf16_and_copy_match_scalar_order() {
        let pool = SumPool::new(4);
        let n = 10_003usize;
        let a_init: Vec<f32> = (0..n).map(|i| (i as f32 * 0.013).sin()).collect();
        let r0: Vec<f32> = (0..n).map(|i| (i as f32 * 0.029).cos()).collect();
        let r1: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.007 - 1.5).tanh()).collect();

        let mut dst = a_init.clone();
        let mut reply = vec![0.0f32; n];
        pool.execute(PoolJob::SumF32TwoPeers {
            dst: dst.as_mut_ptr(),
            r0: r0.as_ptr(),
            r1: r1.as_ptr(),
            reply: reply.as_mut_ptr(),
            len: n,
        });
        for i in 0..n {
            let want = (a_init[i] + r0[i]) + r1[i];
            assert_eq!(dst[i].to_bits(), want.to_bits());
            assert_eq!(reply[i].to_bits(), want.to_bits());
        }

        let mut b0: Vec<u16> = a_init.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let mut br0: Vec<u16> = r0.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let mut br1: Vec<u16> = r1.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        // Exercise exact NaN quietening, infinities, negative zero, and ties-to-even under NEON.
        let special = [
            (0x7f80u16, 0xff80u16, 0x0000u16), // +inf + -inf = NaN
            (0x7f81u16, 0x3f80u16, 0x0000u16), // signaling NaN
            (0x3f80u16, 0x3b80u16, 0x0000u16), // tie to even (1.0 + 2^-8)
            (0x3f81u16, 0x3b80u16, 0x0000u16), // tie to even (odd LSB rounds up)
        ];
        for (idx, &(x, y, z)) in special.iter().enumerate() {
            b0[idx] = x;
            br0[idx] = y;
            br1[idx] = z;
        }
        let mut bdst = b0.clone();
        let mut breply = vec![0u16; n];
        pool.execute(PoolJob::SumBf16TwoPeers {
            dst: bdst.as_mut_ptr(),
            r0: br0.as_ptr(),
            r1: br1.as_ptr(),
            reply: breply.as_mut_ptr(),
            len: n,
        });
        for i in 0..n {
            let want = f32_to_bf16_rne((bf16_to_f32(b0[i]) + bf16_to_f32(br0[i])) + bf16_to_f32(br1[i]));
            assert_eq!(bdst[i], want);
            assert_eq!(breply[i], want);
        }

        let mut f_local = vec![0.0f32; n];
        let mut f_reply = vec![0.0f32; n];
        pool.execute(PoolJob::SumF32Three {
            a: a_init.as_ptr(),
            b: r0.as_ptr(),
            c: r1.as_ptr(),
            out_local: f_local.as_mut_ptr(),
            out_reply: f_reply.as_mut_ptr(),
            len: n,
        });
        for i in 0..n {
            let want = (a_init[i] + r0[i]) + r1[i];
            assert_eq!(f_local[i].to_bits(), want.to_bits());
            assert_eq!(f_reply[i].to_bits(), want.to_bits());
        }

        let mut b_local = vec![0u16; n];
        let mut b_reply = vec![0u16; n];
        pool.execute(PoolJob::SumBf16Three {
            a: b0.as_ptr(),
            b: br0.as_ptr(),
            c: br1.as_ptr(),
            out_local: b_local.as_mut_ptr(),
            out_reply: b_reply.as_mut_ptr(),
            len: n,
        });
        for i in 0..n {
            let want = f32_to_bf16_rne((bf16_to_f32(b0[i]) + bf16_to_f32(br0[i])) + bf16_to_f32(br1[i]));
            assert_eq!(b_local[i], want);
            assert_eq!(b_reply[i], want);
        }

        // Direct-MR in-place mode (`out_reply = null`): must match scalar order without writing a reply buffer.
        let mut f_inplace = a_init.clone();
        pool.execute(PoolJob::SumF32Three {
            a: f_inplace.as_ptr(),
            b: r0.as_ptr(),
            c: r1.as_ptr(),
            out_local: f_inplace.as_mut_ptr(),
            out_reply: std::ptr::null_mut(),
            len: n,
        });
        for i in 0..n {
            assert_eq!(f_inplace[i].to_bits(), ((a_init[i] + r0[i]) + r1[i]).to_bits());
        }
        let mut b_inplace = b0.clone();
        pool.execute(PoolJob::SumBf16Three {
            a: b_inplace.as_ptr(),
            b: br0.as_ptr(),
            c: br1.as_ptr(),
            out_local: b_inplace.as_mut_ptr(),
            out_reply: std::ptr::null_mut(),
            len: n,
        });
        for i in 0..n {
            let want = f32_to_bf16_rne((bf16_to_f32(b0[i]) + bf16_to_f32(br0[i])) + bf16_to_f32(br1[i]));
            assert_eq!(b_inplace[i], want);
        }

        let src_bytes: Vec<u8> = (0..300_000usize).map(|i| (i * 31 + 7) as u8).collect();
        let mut dst_bytes = vec![0u8; src_bytes.len()];
        pool.copy_bytes(&mut dst_bytes, &src_bytes);
        assert_eq!(dst_bytes, src_bytes);
    }
}

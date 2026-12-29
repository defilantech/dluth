//! One AMD HIP device, its non-blocking stream, and the memory handed out on it.

use crate::error::{check, HipError};
use crate::sys;
use dluth_core::{Backend, Buffer, CoreError};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_void, CStr};

/// An open AMD HIP device.
///
/// It holds the device ordinal, a dedicated non-blocking stream, and a table of the buffers
/// it has handed out. Every copy and every free is checked against that table, so a stale,
/// made-up, or stretched `Buffer` is an error and never reaches the HIP runtime.
///
/// A `HipDevice` stays on the thread that opened it (it is neither `Send` nor `Sync`).
pub struct HipDevice {
    ordinal: i32,
    stream: sys::hipStream_t,
    gcn_arch: String,
    /// Device pointer to size in bytes, for every live allocation.
    live: RefCell<HashMap<u64, usize>>,
    /// While kernels are being timed: per kernel name and grid size, the time and the count.
    timed: RefCell<Option<KernelTimes>>,
    /// Reusable pinned host staging buffer for chunked uploads so `hipMemcpyHtoDAsync` never
    /// pins file-backed `mmap` weight pages in KFD's host-memory cache.
    staging: RefCell<Option<(*mut c_void, usize)>>,
}

/// An instantiated executable HIP graph, destroyed through `HipDevice::destroy_graph`.
pub struct HipGraphExec {
    raw: sys::hipGraphExec_t,
}

/// Host-pinned memory mapped into the device's address space (`hipHostMallocMapped`).
///
/// Destroyed through `HipDevice::free_mapped`.
pub struct MappedBuffer {
    host: *mut c_void,
    dev: u64,
    bytes: usize,
}

impl MappedBuffer {
    /// Device view of this mapped buffer for kernel launches (must not be passed to `Backend::free`).
    pub fn device_buffer(&self) -> Buffer {
        Buffer { bytes: self.bytes, handle: self.dev }
    }

    /// Host view as a mutable `f32` slice of length `len`. Caller must synchronize the device
    /// stream before reading or writing while kernels may touch this buffer.
    pub fn as_f32_mut(&mut self, len: usize) -> &mut [f32] {
        assert!(len.checked_mul(4).is_some_and(|b| b <= self.bytes), "mapped f32 slice exceeds buffer size");
        // SAFETY: `self.host` comes from `hipHostMalloc` (page-aligned, so 4-byte aligned),
        // owns `self.bytes` initialized bytes, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut f32, len) }
    }

    /// Host view as a mutable `u16` (BF16) slice of length `len`. Caller must synchronize the
    /// device stream before reading or writing while kernels may touch this buffer.
    pub fn as_u16_mut(&mut self, len: usize) -> &mut [u16] {
        assert!(len.checked_mul(2).is_some_and(|b| b <= self.bytes), "mapped u16 slice exceeds buffer size");
        // SAFETY: `self.host` comes from `hipHostMalloc` (page-aligned, so 2-byte aligned),
        // owns `self.bytes` initialized bytes, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut u16, len) }
    }
}

/// Per kernel name and number of blocks: total time, and how often it ran.
pub type KernelTimes = HashMap<(String, u32), (std::time::Duration, usize)>;

fn backend(e: HipError) -> CoreError {
    CoreError::Backend(e.to_string())
}

/// Strips optional ROCm target-feature suffixes (such as `:sramecc-:xnack-`) from `gcnArchName`.
pub(crate) fn base_gcn_arch(raw: &str) -> &str {
    raw.split(':').next().unwrap_or(raw)
}

impl HipDevice {
    /// Opens device number `ordinal` (0 is the first AMD GPU).
    pub fn open(ordinal: u32) -> Result<Self, HipError> {
        // SAFETY: `hipInit(0)` has no preconditions; calling it more than once is harmless.
        check("hipInit", unsafe { sys::hipInit(0) }, "")?;
        let mut count = 0;
        // SAFETY: `count` is a valid out-pointer for the single C int written by `hipGetDeviceCount`.
        check("hipGetDeviceCount", unsafe { sys::hipGetDeviceCount(&mut count) }, "")?;
        let count = count.max(0) as u32;
        if ordinal >= count {
            return Err(HipError::NoDevice { ordinal, count });
        }
        let dev_id = ordinal as i32;
        let mut handle: sys::hipDevice_t = 0;
        // SAFETY: `dev_id` is strictly below `count`.
        check("hipDeviceGet", unsafe { sys::hipDeviceGet(&mut handle, dev_id) }, "")?;

        // SAFETY: `hipDeviceProp_tR0600` is a plain C struct; zero-initializing before passing to
        // `hipGetDevicePropertiesR0600` leaves every field well-defined.
        let mut prop: sys::hipDeviceProp_tR0600 = unsafe { std::mem::zeroed() };
        // SAFETY: `prop` is a valid out-pointer and `dev_id` is a valid device ordinal.
        check("hipGetDeviceProperties", unsafe { sys::hipGetDevicePropertiesR0600(&mut prop, dev_id) }, "")?;
        // Ensure NUL termination before reading `gcnArchName` as a C string.
        prop.gcnArchName[prop.gcnArchName.len() - 1] = 0;
        // SAFETY: `gcnArchName` is NUL-terminated above.
        let raw_arch = unsafe { CStr::from_ptr(prop.gcnArchName.as_ptr()) }.to_string_lossy();
        let gcn_arch = base_gcn_arch(&raw_arch).to_string();

        // SAFETY: `dev_id` is a valid device ordinal.
        check("hipSetDevice", unsafe { sys::hipSetDevice(dev_id) }, "")?;

        let mut stream: sys::hipStream_t = std::ptr::null_mut();
        // SAFETY: device `dev_id` is active and `stream` is a valid out-pointer.
        check(
            "hipStreamCreateWithFlags",
            unsafe { sys::hipStreamCreateWithFlags(&mut stream, sys::hipStreamNonBlocking) },
            "",
        )?;

        Ok(HipDevice {
            ordinal: dev_id,
            stream,
            gcn_arch,
            live: RefCell::new(HashMap::new()),
            timed: RefCell::new(None),
            staging: RefCell::new(None),
        })
    }

    /// The device's base AMD GPU architecture name, such as `"gfx1151"`.
    pub fn gcn_arch(&self) -> &str {
        &self.gcn_arch
    }

    /// Starts or stops timing every kernel by itself. Starting clears previous timings.
    pub fn time_kernels(&self, on: bool) {
        *self.timed.borrow_mut() = on.then(HashMap::new);
    }

    /// What `time_kernels` has gathered so far.
    pub fn kernel_times(&self) -> KernelTimes {
        self.timed.borrow().clone().unwrap_or_default()
    }

    pub(crate) fn timing(&self) -> bool {
        self.timed.borrow().is_some()
    }

    pub(crate) fn stream(&self) -> sys::hipStream_t {
        self.stream
    }

    pub(crate) fn wait(&self) -> Result<(), HipError> {
        self.make_current()?;
        // SAFETY: `self.stream` is owned by this device until `Drop`.
        check("hipStreamSynchronize", unsafe { sys::hipStreamSynchronize(self.stream) }, "")
    }

    /// Starts capturing subsequent launches and async DtoD copies on this device's stream into
    /// a HIP graph.
    pub fn begin_capture(&self) -> Result<(), HipError> {
        if self.timing() {
            return Err(HipError::Refused("cannot capture a HIP graph while kernel timing is active".into()));
        }
        self.make_current()?;
        // SAFETY: `self.stream` is a live non-blocking stream of this device.
        check(
            "hipStreamBeginCapture",
            unsafe { sys::hipStreamBeginCapture(self.stream, sys::hipStreamCaptureModeThreadLocal) },
            "",
        )
    }

    /// Finishes stream capture, instantiates an executable graph, and destroys the template graph.
    pub fn end_capture(&self) -> Result<HipGraphExec, HipError> {
        self.make_current()?;
        let mut graph: sys::hipGraph_t = std::ptr::null_mut();
        // SAFETY: `self.stream` is currently in capture mode on this device.
        check("hipStreamEndCapture", unsafe { sys::hipStreamEndCapture(self.stream, &mut graph) }, "")?;
        let mut exec: sys::hipGraphExec_t = std::ptr::null_mut();
        // SAFETY: `graph` is a valid captured graph returned by `hipStreamEndCapture`; flags = 0.
        let inst = check(
            "hipGraphInstantiateWithFlags",
            unsafe { sys::hipGraphInstantiateWithFlags(&mut exec, graph, 0) },
            "",
        );
        // SAFETY: `graph` is always destroyed after instantiation (or on instantiation error).
        unsafe { sys::hipGraphDestroy(graph) };
        inst?;
        Ok(HipGraphExec { raw: exec })
    }

    /// Aborts an in-progress stream capture after an error, discarding any partial graph.
    pub fn abort_capture(&self) {
        if self.make_current().is_ok() {
            let mut graph: sys::hipGraph_t = std::ptr::null_mut();
            // SAFETY: ends capture on `self.stream` and destroys the returned graph if non-null.
            let _ = unsafe { sys::hipStreamEndCapture(self.stream, &mut graph) };
            if !graph.is_null() {
                // SAFETY: `graph` came from `hipStreamEndCapture`.
                unsafe { sys::hipGraphDestroy(graph) };
            }
        }
    }

    /// Enqueues a captured executable graph onto this device's stream.
    pub fn launch_graph(&self, exec: &HipGraphExec) -> Result<(), HipError> {
        self.make_current()?;
        // SAFETY: `exec.raw` is a live `hipGraphExec_t` instantiated for this device and `self.stream`
        // is owned by this device until `Drop`.
        check("hipGraphLaunch", unsafe { sys::hipGraphLaunch(exec.raw, self.stream) }, "")
    }

    /// Destroys a previously instantiated `HipGraphExec`.
    pub fn destroy_graph(&self, exec: HipGraphExec) -> Result<(), HipError> {
        self.make_current()?;
        // SAFETY: `exec` is consumed by value so its handle cannot be destroyed twice.
        check("hipGraphExecDestroy", unsafe { sys::hipGraphExecDestroy(exec.raw) }, "")
    }

    /// Allocates zero-initialized host-pinned memory mapped into the device's address space.
    pub fn alloc_mapped(&self, bytes: usize) -> Result<MappedBuffer, HipError> {
        if bytes == 0 {
            return Err(HipError::Refused("cannot allocate an empty mapped buffer".into()));
        }
        self.make_current()?;
        let mut host: *mut c_void = std::ptr::null_mut();
        // SAFETY: `host` is a valid out-pointer and `hipHostMallocMapped` maps it into device space.
        check(
            "hipHostMalloc",
            unsafe { sys::hipHostMalloc(&mut host, bytes, sys::hipHostMallocMapped) },
            &format!("{bytes} bytes"),
        )?;
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `host` was just allocated with `hipHostMallocMapped`.
        if let Err(e) =
            check("hipHostGetDevicePointer", unsafe { sys::hipHostGetDevicePointer(&mut dev_ptr, host, 0) }, "")
        {
            // SAFETY: pairs with `hipHostMalloc` above on failure.
            unsafe { sys::hipHostFree(host) };
            return Err(e);
        }
        // SAFETY: `host` is a valid exclusive host allocation of `bytes` bytes.
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, bytes) };
        Ok(MappedBuffer { host, dev: dev_ptr as usize as u64, bytes })
    }

    /// Frees a `MappedBuffer` allocated through `alloc_mapped`.
    pub fn free_mapped(&self, buf: MappedBuffer) -> Result<(), HipError> {
        self.make_current()?;
        // SAFETY: `buf` is consumed by value and its `host` pointer came from `hipHostMalloc`.
        check("hipHostFree", unsafe { sys::hipHostFree(buf.host) }, "")
    }

    pub(crate) fn add_time(&self, name: &str, blocks: u32, spent: std::time::Duration) {
        if let Some(times) = self.timed.borrow_mut().as_mut() {
            let entry = times.entry((name.to_string(), blocks)).or_default();
            entry.0 += spent;
            entry.1 += 1;
        }
    }

    /// How many buffers this device has handed out and not been given back.
    pub fn live_buffers(&self) -> usize {
        self.live.borrow().len()
    }

    /// Free and total memory on this device, in bytes, as reported by the HIP runtime.
    pub fn memory_info(&self) -> Result<(usize, usize), HipError> {
        self.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: device is active and `free` and `total` are valid out-pointers.
        check("hipMemGetInfo", unsafe { sys::hipMemGetInfo(&mut free, &mut total) }, "")?;
        Ok((free, total))
    }

    /// Enqueues an asynchronous host-to-device copy on `self.stream` without synchronizing.
    /// The caller must keep `src` alive and unmodified until `self.synchronize()` completes.
    pub fn upload_async(&self, buf: &Buffer, src: &[u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        if src.len() > capacity {
            return Err(CoreError::OutOfBounds { bytes: src.len(), capacity });
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current().map_err(backend)?;
        // SAFETY: destination is a live allocation of at least `src.len()` bytes and `src` is
        // valid for `src.len()` bytes; caller upholds lifetime until `self.synchronize()`.
        let code = unsafe {
            sys::hipMemcpyHtoDAsync(
                buf.handle as usize as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
                self.stream,
            )
        };
        check("hipMemcpyHtoDAsync", code, "").map_err(backend)
    }

    /// Enqueues an asynchronous host-to-device copy into `buf` starting at byte `offset`.
    /// Caller must keep `src` alive until `synchronize()` completes.
    pub fn upload_at_async(&self, buf: &Buffer, offset: usize, src: &[u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        if offset > capacity || src.len() > capacity - offset {
            return Err(CoreError::OutOfBounds { bytes: offset.saturating_add(src.len()), capacity });
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current().map_err(backend)?;
        // SAFETY: destination range `offset..offset + src.len()` lies inside the live allocation
        // `buf`, and `src` is valid for `src.len()` bytes until the caller synchronizes.
        let code = unsafe {
            sys::hipMemcpyHtoDAsync(
                (buf.handle + offset as u64) as usize as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
                self.stream,
            )
        };
        check("hipMemcpyHtoDAsync", code, "").map_err(backend)
    }

    /// Returns (and lazily allocates) a 16 MiB pinned host staging buffer reused across weight
    /// uploads so ROCm never registers or pins large file-backed `mmap` ranges.
    fn staging_buf(&self) -> Result<(*mut u8, usize), CoreError> {
        const STAGING_BYTES: usize = 16 * 1024 * 1024;
        if let Some((ptr, len)) = *self.staging.borrow() {
            return Ok((ptr as *mut u8, len));
        }
        self.make_current().map_err(backend)?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer; `hipHostMalloc` allocates page-locked host memory
        // that is freed once in `Drop`.
        check("hipHostMalloc", unsafe { sys::hipHostMalloc(&mut ptr, STAGING_BYTES, 0) }, "16 MiB staging")
            .map_err(backend)?;
        *self.staging.borrow_mut() = Some((ptr, STAGING_BYTES));
        Ok((ptr as *mut u8, STAGING_BYTES))
    }

    /// Uploads `src` into `buf` starting at `offset` through the reusable 16 MiB pinned staging
    /// buffer, preventing ROCm from pinning `mmap`'d weight pages on unified-memory APUs.
    pub fn upload_staged_at(&self, buf: &Buffer, offset: usize, src: &[u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        if offset > capacity || src.len() > capacity - offset {
            return Err(CoreError::OutOfBounds { bytes: offset.saturating_add(src.len()), capacity });
        }
        if src.is_empty() {
            return Ok(());
        }
        let (stage_ptr, stage_cap) = self.staging_buf()?;
        self.make_current().map_err(backend)?;
        let mut written = 0usize;
        for chunk in src.chunks(stage_cap) {
            // SAFETY: `stage_ptr` is a live pinned host allocation of `stage_cap >= chunk.len()`
            // bytes, non-overlapping with `chunk`, and no prior stream copy reads it after sync.
            unsafe { std::ptr::copy_nonoverlapping(chunk.as_ptr(), stage_ptr, chunk.len()) };
            // SAFETY: destination range lies within `buf`, `stage_ptr` holds `chunk.len()` valid
            // bytes, and we synchronize before the next iteration reuses `stage_ptr`.
            let code = unsafe {
                sys::hipMemcpyHtoDAsync(
                    (buf.handle + (offset + written) as u64) as usize as *mut c_void,
                    stage_ptr as *const c_void,
                    chunk.len(),
                    self.stream,
                )
            };
            check("hipMemcpyHtoDAsync", code, "").map_err(backend)?;
            // SAFETY: `self.stream` is owned by this device until `Drop`.
            check("hipStreamSynchronize", unsafe { sys::hipStreamSynchronize(self.stream) }, "").map_err(backend)?;
            written += chunk.len();
        }
        Ok(())
    }

    /// Packs `slices` contiguously into `buf` through the reusable 16 MiB pinned staging buffer,
    /// coalescing hundreds of small expert tensors into bulk DMA transfers without pinning `mmap`.
    pub fn upload_staged_slices(&self, buf: &Buffer, slices: &[&[u8]]) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        let total: usize = slices
            .iter()
            .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
            .ok_or(CoreError::OutOfBounds { bytes: usize::MAX, capacity })?;
        if total > capacity {
            return Err(CoreError::OutOfBounds { bytes: total, capacity });
        }
        if total == 0 {
            return Ok(());
        }
        let (stage_ptr, stage_cap) = self.staging_buf()?;
        self.make_current().map_err(backend)?;
        let mut dev_off = 0usize;
        let mut fill = 0usize;

        let flush = |dev_off: &mut usize, fill: &mut usize| -> Result<(), CoreError> {
            if *fill == 0 {
                return Ok(());
            }
            // SAFETY: destination range `*dev_off..*dev_off + *fill` lies inside `buf`, and
            // `stage_ptr` holds `*fill` valid bytes synchronized before reuse.
            let code = unsafe {
                sys::hipMemcpyHtoDAsync(
                    (buf.handle + *dev_off as u64) as usize as *mut c_void,
                    stage_ptr as *const c_void,
                    *fill,
                    self.stream,
                )
            };
            check("hipMemcpyHtoDAsync", code, "").map_err(backend)?;
            // SAFETY: `self.stream` is owned by this device until `Drop`.
            check("hipStreamSynchronize", unsafe { sys::hipStreamSynchronize(self.stream) }, "").map_err(backend)?;
            *dev_off += *fill;
            *fill = 0;
            Ok(())
        };

        for &slice in slices {
            let mut rem = slice;
            while !rem.is_empty() {
                if fill == stage_cap {
                    flush(&mut dev_off, &mut fill)?;
                }
                let take = rem.len().min(stage_cap - fill);
                // SAFETY: `stage_ptr.add(fill)` has `take` bytes available and does not overlap `rem`.
                unsafe { std::ptr::copy_nonoverlapping(rem.as_ptr(), stage_ptr.add(fill), take) };
                fill += take;
                rem = &rem[take..];
            }
        }
        flush(&mut dev_off, &mut fill)
    }

    /// Zeroes an entire live device buffer asynchronously on `self.stream`.
    pub fn zero_async(&self, buf: &Buffer) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        self.make_current().map_err(backend)?;
        // SAFETY: `buf.handle` is a live allocation of `capacity` bytes on this device.
        let code = unsafe { sys::hipMemsetAsync(buf.handle as usize as *mut c_void, 0, capacity, self.stream) };
        check("hipMemsetAsync", code, "").map_err(backend)
    }

    /// Refuses to go on if kernels built for `built_for` would run on a different architecture.
    /// An HSACO holds machine code for one AMD target, so this is checked before any kernel loads.
    pub fn preflight(&self, built_for: &'static str) -> Result<(), HipError> {
        if self.gcn_arch == built_for {
            Ok(())
        } else {
            Err(HipError::ArchMismatch { device: self.gcn_arch.clone(), built_for })
        }
    }

    /// Makes this device the calling thread's active HIP device.
    pub(crate) fn make_current(&self) -> Result<(), HipError> {
        // SAFETY: `self.ordinal` was validated in `open`.
        check("hipSetDevice", unsafe { sys::hipSetDevice(self.ordinal) }, "")
    }

    /// The real size of a live buffer, whatever the `Buffer` passed in claims.
    pub(crate) fn size_of(&self, buf: &Buffer) -> Result<usize, CoreError> {
        self.live
            .borrow()
            .get(&buf.handle)
            .copied()
            .ok_or_else(|| CoreError::Backend(format!("unknown or freed device buffer {:#x}", buf.handle)))
    }

    /// Enqueues an asynchronous device-to-device copy on this device's stream.
    pub fn copy_dto_d(
        &self,
        dst: &Buffer,
        dst_offset: usize,
        src: &Buffer,
        src_offset: usize,
        bytes: usize,
    ) -> Result<(), CoreError> {
        let dst_cap = self.size_of(dst)?;
        let src_cap = self.size_of(src)?;
        if dst_offset > dst_cap || bytes > dst_cap - dst_offset {
            return Err(CoreError::OutOfBounds { bytes: dst_offset.saturating_add(bytes), capacity: dst_cap });
        }
        if src_offset > src_cap || bytes > src_cap - src_offset {
            return Err(CoreError::OutOfBounds { bytes: src_offset.saturating_add(bytes), capacity: src_cap });
        }
        if bytes == 0 {
            return Ok(());
        }
        self.make_current().map_err(backend)?;
        // SAFETY: both handles are live allocations of this device with verified bounds for
        // `dst_offset..dst_offset + bytes` and `src_offset..src_offset + bytes`, and `self.stream`
        // is this device's stream.
        let code = unsafe {
            sys::hipMemcpyDtoDAsync(
                (dst.handle + dst_offset as u64) as usize as *mut c_void,
                (src.handle + src_offset as u64) as usize as *mut c_void,
                bytes,
                self.stream,
            )
        };
        check("hipMemcpyDtoDAsync", code, "").map_err(backend)
    }

    /// Downloads `dst.len()` bytes starting at `byte_offset` inside `buf` into `dst`.
    pub fn download_at(&self, buf: &Buffer, byte_offset: usize, dst: &mut [u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        if byte_offset > capacity || dst.len() > capacity - byte_offset {
            return Err(CoreError::OutOfBounds { bytes: byte_offset.saturating_add(dst.len()), capacity });
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.make_current().map_err(backend)?;
        // SAFETY: `buf.handle + byte_offset` is within the live allocation of `capacity` bytes,
        // `dst` is exclusively borrowed for `dst.len()` bytes, and `self.stream` is synchronized before return.
        let code = unsafe {
            sys::hipMemcpyDtoHAsync(
                dst.as_mut_ptr() as *mut c_void,
                (buf.handle + byte_offset as u64) as usize as *mut c_void,
                dst.len(),
                self.stream,
            )
        };
        check("hipMemcpyDtoHAsync", code, "").map_err(backend)?;
        // SAFETY: `self.stream` is owned by this device until `Drop`.
        check("hipStreamSynchronize", unsafe { sys::hipStreamSynchronize(self.stream) }, "").map_err(backend)
    }
}

impl Backend for HipDevice {
    fn name(&self) -> &'static str {
        "hip"
    }

    fn alloc(&self, bytes: usize) -> Result<Buffer, CoreError> {
        if bytes == 0 {
            return Err(CoreError::Backend("cannot allocate an empty device buffer".into()));
        }
        self.make_current().map_err(backend)?;
        let mut ptr: *mut c_void = std::ptr::null_mut();
        // SAFETY: `ptr` is a valid out-pointer for the device address written by `hipMalloc`.
        check("hipMalloc", unsafe { sys::hipMalloc(&mut ptr, bytes) }, &format!("{bytes} bytes")).map_err(backend)?;
        let handle = ptr as usize as u64;
        self.live.borrow_mut().insert(handle, bytes);
        Ok(Buffer { bytes, handle })
    }

    fn free(&self, buf: Buffer) -> Result<(), CoreError> {
        self.size_of(&buf)?;
        self.make_current().map_err(backend)?;
        // Forget the buffer before asking the runtime to free it, so a failed free can never
        // lead to a double free.
        self.live.borrow_mut().remove(&buf.handle);
        // SAFETY: the handle was in the table, so it is a live allocation of this device,
        // and it has just been removed, so it cannot be freed twice.
        check("hipFree", unsafe { sys::hipFree(buf.handle as usize as *mut c_void) }, "").map_err(backend)
    }

    fn upload(&self, buf: &Buffer, src: &[u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        if src.len() > capacity {
            return Err(CoreError::OutOfBounds { bytes: src.len(), capacity });
        }
        if src.is_empty() {
            return Ok(());
        }
        if src.len() >= 4096 {
            return self.upload_staged_at(buf, 0, src);
        }
        self.make_current().map_err(backend)?;
        // SAFETY: destination is a live allocation of at least `src.len()` bytes, `src` is a
        // valid slice of that length, and we synchronize `self.stream` before returning.
        let code = unsafe {
            sys::hipMemcpyHtoDAsync(
                buf.handle as usize as *mut c_void,
                src.as_ptr() as *const c_void,
                src.len(),
                self.stream,
            )
        };
        check("hipMemcpyHtoDAsync", code, "").map_err(backend)?;
        // SAFETY: `self.stream` is owned by this device until `Drop`.
        check("hipStreamSynchronize", unsafe { sys::hipStreamSynchronize(self.stream) }, "").map_err(backend)
    }

    fn download(&self, buf: &Buffer, dst: &mut [u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        if dst.len() > capacity {
            return Err(CoreError::OutOfBounds { bytes: dst.len(), capacity });
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.make_current().map_err(backend)?;
        // SAFETY: source is a live allocation of at least `dst.len()` bytes, `dst` is a valid
        // exclusively borrowed slice of that length, and we synchronize `self.stream` before return.
        let code = unsafe {
            sys::hipMemcpyDtoHAsync(
                dst.as_mut_ptr() as *mut c_void,
                buf.handle as usize as *mut c_void,
                dst.len(),
                self.stream,
            )
        };
        check("hipMemcpyDtoHAsync", code, "").map_err(backend)?;
        // SAFETY: `self.stream` is owned by this device until `Drop`.
        check("hipStreamSynchronize", unsafe { sys::hipStreamSynchronize(self.stream) }, "").map_err(backend)
    }

    fn synchronize(&self) -> Result<(), CoreError> {
        self.make_current().map_err(backend)?;
        // SAFETY: `self.stream` is owned by this device until `Drop`.
        check("hipStreamSynchronize", unsafe { sys::hipStreamSynchronize(self.stream) }, "").map_err(backend)
    }
}

impl Drop for HipDevice {
    fn drop(&mut self) {
        if self.make_current().is_ok() {
            // SAFETY: pairs with `hipStreamCreateWithFlags` in `open`.
            unsafe { sys::hipStreamDestroy(self.stream) };
            if let Some((ptr, _)) = self.staging.borrow_mut().take() {
                // SAFETY: pairs with `hipHostMalloc` in `staging_buf`.
                unsafe { sys::hipHostFree(ptr) };
            }
            for &ptr in self.live.borrow().keys() {
                // SAFETY: every entry of the table is a live allocation of this device.
                unsafe { sys::hipFree(ptr as usize as *mut c_void) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::base_gcn_arch;

    #[test]
    fn base_gcn_arch_strips_rocm_target_features() {
        assert_eq!(base_gcn_arch("gfx1151"), "gfx1151");
        assert_eq!(base_gcn_arch("gfx1151:sramecc-:xnack-"), "gfx1151");
        assert_eq!(base_gcn_arch("gfx942:sramecc+:xnack-"), "gfx942");
    }
}

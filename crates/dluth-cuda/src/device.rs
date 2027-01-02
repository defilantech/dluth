//! One CUDA device, its context, and the memory handed out on it.

use crate::error::{check, CudaError};
use crate::sys;
use dluth_core::{Backend, Buffer, CoreError};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;

/// An open CUDA device.
///
/// It holds the device's primary context and a table of the buffers it has handed out.
/// Every copy and every free is checked against that table, so a stale, made-up or
/// stretched `Buffer` is an error and never reaches the driver.
///
/// A `CudaDevice` stays on the thread that opened it (it is neither `Send` nor `Sync`).
pub struct CudaDevice {
    device: sys::CUdevice,
    ctx: sys::CUcontext,
    /// Non-blocking stream used for every kernel launch, copy, and graph capture/replay.
    /// Using a non-blocking stream keeps each `CudaDevice` independent of the legacy stream so
    /// concurrent test threads capturing graphs never stall or fail each other's copies.
    stream: sys::CUstream,
    capability: (u32, u32),
    /// Device pointer to size in bytes, for every live allocation.
    live: RefCell<HashMap<u64, usize>>,
    /// While kernels are being timed: per kernel name and grid size, the time and the count.
    timed: RefCell<Option<KernelTimes>>,
}

/// An instantiated executable CUDA graph, destroyed through `CudaDevice::destroy_graph`.
pub struct CudaGraphExec {
    raw: sys::CUgraphExec,
}

/// Host-pinned memory mapped into the device's address space (`CU_MEMHOSTALLOC_DEVICEMAP`).
///
/// On unified-memory GPUs like the GB10, kernels read and write this buffer through its device
/// handle while the host accesses the same backing memory after stream synchronization, avoiding
/// explicit `cuMemcpyDtoH` / `cuMemcpyHtoD` round-trips around multi-node collectives. Destroyed
/// through `CudaDevice::free_mapped`.
pub struct MappedBuffer {
    host: *mut c_void,
    dev: sys::CUdeviceptr,
    bytes: usize,
}

impl MappedBuffer {
    /// Device view of this mapped buffer for kernel launches (must not be passed to `Backend::free`).
    pub fn device_buffer(&self) -> Buffer {
        Buffer { bytes: self.bytes, handle: self.dev }
    }

    /// Host pointer to the start of the pinned allocation (valid until `free_mapped`).
    pub fn host_ptr(&self) -> *const u8 {
        self.host as *const u8
    }

    /// Allocation size in bytes.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Host view as a mutable `f32` slice of length `len`. Caller must synchronize the device
    /// stream before reading or writing while kernels may touch this buffer.
    pub fn as_f32_mut(&mut self, len: usize) -> &mut [f32] {
        assert!(len.checked_mul(4).is_some_and(|b| b <= self.bytes), "mapped f32 slice exceeds buffer size");
        // SAFETY: `self.host` comes from `cuMemHostAlloc` (page-aligned, so 4-byte aligned),
        // owns `self.bytes` initialized bytes, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut f32, len) }
    }

    /// Host view as a mutable `u16` (BF16) slice of length `len`. Caller must synchronize the
    /// device stream before reading or writing while kernels may touch this buffer.
    pub fn as_u16_mut(&mut self, len: usize) -> &mut [u16] {
        assert!(len.checked_mul(2).is_some_and(|b| b <= self.bytes), "mapped u16 slice exceeds buffer size");
        // SAFETY: `self.host` comes from `cuMemHostAlloc` (page-aligned, so 2-byte aligned),
        // owns `self.bytes` initialized bytes, and `&mut self` guarantees exclusive access.
        unsafe { std::slice::from_raw_parts_mut(self.host as *mut u16, len) }
    }
}

/// Per kernel name and number of blocks: total time, and how often it ran. Each time includes
/// starting the kernel and one wait for the device, a few microseconds that the kernel itself
/// does not cost in normal running.
pub type KernelTimes = HashMap<(String, u32), (std::time::Duration, usize)>;

fn backend(e: CudaError) -> CoreError {
    CoreError::Backend(e.to_string())
}

fn attribute(device: sys::CUdevice, which: sys::CUdevice_attribute) -> Result<u32, CudaError> {
    let mut value = 0;
    // SAFETY: `value` is a valid place for the one integer the call writes.
    check("cuDeviceGetAttribute", unsafe { sys::cuDeviceGetAttribute(&mut value, which, device) }, "")?;
    Ok(value as u32)
}

impl CudaDevice {
    /// Opens device number `ordinal` (0 is the first GPU).
    pub fn open(ordinal: u32) -> Result<Self, CudaError> {
        // SAFETY: cuInit has no preconditions; calling it again is harmless.
        check("cuInit", unsafe { sys::cuInit(0) }, "")?;
        let mut count = 0;
        // SAFETY: `count` is a valid place for the one integer the call writes.
        check("cuDeviceGetCount", unsafe { sys::cuDeviceGetCount(&mut count) }, "")?;
        let count = count.max(0) as u32;
        if ordinal >= count {
            return Err(CudaError::NoDevice { ordinal, count });
        }
        let mut device = 0;
        // SAFETY: `ordinal` is below the device count, so it fits a C int and names a device.
        check("cuDeviceGet", unsafe { sys::cuDeviceGet(&mut device, ordinal as i32) }, "")?;
        let capability = (
            attribute(device, sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)?,
            attribute(device, sys::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)?,
        );
        let mut ctx = std::ptr::null_mut();
        // SAFETY: `device` came from cuDeviceGet. The matching release is in Drop.
        check("cuDevicePrimaryCtxRetain", unsafe { sys::cuDevicePrimaryCtxRetain(&mut ctx, device) }, "")?;
        // SAFETY: `ctx` was just retained.
        if let Err(e) = check("cuCtxSetCurrent", unsafe { sys::cuCtxSetCurrent(ctx) }, "") {
            // SAFETY: pairs with the retain above on early failure.
            unsafe { sys::cuDevicePrimaryCtxRelease_v2(device) };
            return Err(e);
        }
        let mut stream = std::ptr::null_mut();
        // SAFETY: `ctx` is current and `stream` is a valid out-pointer; CU_STREAM_NON_BLOCKING
        // avoids implicit dependencies on the legacy default stream during graph capture.
        if let Err(e) =
            check("cuStreamCreate", unsafe { sys::cuStreamCreate(&mut stream, sys::CU_STREAM_NON_BLOCKING) }, "")
        {
            // SAFETY: pairs with the retain above on early failure.
            unsafe { sys::cuDevicePrimaryCtxRelease_v2(device) };
            return Err(e);
        }
        Ok(CudaDevice {
            device,
            ctx,
            stream,
            capability,
            live: RefCell::new(HashMap::new()),
            timed: RefCell::new(None),
        })
    }

    /// The device's compute capability as (major, minor); a GB10 reports (12, 1).
    pub fn compute_capability(&self) -> (u32, u32) {
        self.capability
    }

    /// Starts or stops timing every kernel by itself: while on, each launch waits for the
    /// device before and after, and the time between goes to the kernel's name and grid
    /// size. That shows what each kernel costs when nothing overlaps it, at the price of
    /// making everything slower; it is for finding out where time goes. Starting clears
    /// what was gathered.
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

    pub(crate) fn stream(&self) -> sys::CUstream {
        self.stream
    }

    pub(crate) fn wait(&self) -> Result<(), CudaError> {
        self.make_current()?;
        // SAFETY: the context is current and `stream` is owned by this device until Drop.
        check("cuStreamSynchronize", unsafe { sys::cuStreamSynchronize(self.stream) }, "")
    }

    /// Starts capturing subsequent launches and async DtoD copies on this device's stream into
    /// a CUDA graph. Callers must pair this with `end_capture` or `abort_capture` and must not
    /// allocate/free memory or synchronize while capturing.
    pub fn begin_capture(&self) -> Result<(), CudaError> {
        if self.timing() {
            return Err(CudaError::Refused("cannot capture a CUDA graph while kernel timing is active".into()));
        }
        self.make_current()?;
        // SAFETY: `stream` is a live non-default user stream of this current context, and
        // THREAD_LOCAL mode only captures operations issued by this thread on `self.stream`.
        check(
            "cuStreamBeginCapture",
            unsafe { sys::cuStreamBeginCapture_v2(self.stream, sys::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) },
            "",
        )
    }

    /// Finishes stream capture, instantiates an executable graph, and destroys the template graph.
    pub fn end_capture(&self) -> Result<CudaGraphExec, CudaError> {
        self.make_current()?;
        let mut graph = std::ptr::null_mut();
        // SAFETY: `stream` is currently in capture mode on this current context.
        check("cuStreamEndCapture", unsafe { sys::cuStreamEndCapture(self.stream, &mut graph) }, "")?;
        let mut exec = std::ptr::null_mut();
        // SAFETY: `graph` is a valid captured graph returned by `cuStreamEndCapture`; flags = 0.
        let inst = check("cuGraphInstantiate", unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) }, "");
        // SAFETY: `graph` is always destroyed after instantiation (or on instantiation error).
        unsafe { sys::cuGraphDestroy(graph) };
        inst?;
        Ok(CudaGraphExec { raw: exec })
    }

    /// Aborts an in-progress stream capture after an error, discarding any partial graph.
    pub fn abort_capture(&self) {
        if self.make_current().is_ok() {
            let mut graph = std::ptr::null_mut();
            // SAFETY: ends capture on `self.stream` and destroys the returned graph if non-null.
            let _ = unsafe { sys::cuStreamEndCapture(self.stream, &mut graph) };
            if !graph.is_null() {
                // SAFETY: `graph` came from `cuStreamEndCapture`.
                unsafe { sys::cuGraphDestroy(graph) };
            }
        }
    }

    /// Enqueues a captured executable graph onto this device's stream.
    pub fn launch_graph(&self, exec: &CudaGraphExec) -> Result<(), CudaError> {
        self.make_current()?;
        // SAFETY: `exec.raw` is a live `CUgraphExec` instantiated for this device and `self.stream`
        // is owned by this device until Drop.
        check("cuGraphLaunch", unsafe { sys::cuGraphLaunch(exec.raw, self.stream) }, "")
    }

    /// Destroys a previously instantiated `CudaGraphExec`.
    pub fn destroy_graph(&self, exec: CudaGraphExec) -> Result<(), CudaError> {
        self.make_current()?;
        // SAFETY: `exec` is consumed by value so its `CUgraphExec` handle cannot be destroyed twice.
        check("cuGraphExecDestroy", unsafe { sys::cuGraphExecDestroy(exec.raw) }, "")
    }

    /// Allocates zero-initialized host-pinned memory mapped into the device's address space.
    pub fn alloc_mapped(&self, bytes: usize) -> Result<MappedBuffer, CudaError> {
        if bytes == 0 {
            return Err(CudaError::Refused("cannot allocate an empty mapped buffer".into()));
        }
        self.make_current()?;
        let mut host: *mut c_void = std::ptr::null_mut();
        // SAFETY: `host` is a valid out-pointer and `CU_MEMHOSTALLOC_DEVICEMAP` maps the host
        // allocation into this current CUDA context's device address space.
        check(
            "cuMemHostAlloc",
            unsafe { sys::cuMemHostAlloc(&mut host, bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP) },
            &format!("{bytes} bytes"),
        )?;
        let mut dev: sys::CUdeviceptr = 0;
        // SAFETY: `host` was just returned by `cuMemHostAlloc` with `CU_MEMHOSTALLOC_DEVICEMAP`.
        if let Err(e) =
            check("cuMemHostGetDevicePointer", unsafe { sys::cuMemHostGetDevicePointer_v2(&mut dev, host, 0) }, "")
        {
            // SAFETY: pairs with `cuMemHostAlloc` above on failure.
            unsafe { sys::cuMemFreeHost(host) };
            return Err(e);
        }
        // SAFETY: `host` is a valid exclusive host allocation of `bytes` bytes.
        unsafe { std::ptr::write_bytes(host as *mut u8, 0, bytes) };
        Ok(MappedBuffer { host, dev, bytes })
    }

    /// Frees a `MappedBuffer` allocated through `alloc_mapped`.
    pub fn free_mapped(&self, buf: MappedBuffer) -> Result<(), CudaError> {
        self.make_current()?;
        // SAFETY: `buf` is consumed by value and its `host` pointer came from `cuMemHostAlloc`.
        check("cuMemFreeHost", unsafe { sys::cuMemFreeHost(buf.host) }, "")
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

    /// Free and total memory on this device, in bytes, as reported by the CUDA driver.
    pub fn memory_info(&self) -> Result<(usize, usize), CudaError> {
        self.make_current()?;
        let (mut free, mut total) = (0usize, 0usize);
        // SAFETY: the context is current, and `free` and `total` are valid places for the
        // two byte counts the driver writes.
        check("cuMemGetInfo", unsafe { sys::cuMemGetInfo_v2(&mut free, &mut total) }, "")?;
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
        let code =
            unsafe { sys::cuMemcpyHtoDAsync_v2(buf.handle, src.as_ptr() as *const c_void, src.len(), self.stream) };
        check("cuMemcpyHtoDAsync", code, "").map_err(backend)
    }

    /// Refuses to go on if kernels built for `built_for` would run on a different architecture.
    /// A cubin holds machine code for exactly one, so this is checked before any kernel loads.
    pub fn preflight(&self, built_for: (u32, u32)) -> Result<(), CudaError> {
        if self.capability == built_for {
            Ok(())
        } else {
            Err(CudaError::ArchMismatch { device: self.capability, built_for })
        }
    }

    /// Makes this device's context the calling thread's current one. Driver calls act on the
    /// current context, so every operation starts with this.
    pub(crate) fn make_current(&self) -> Result<(), CudaError> {
        // SAFETY: `ctx` was retained in `open` and is released only in Drop.
        check("cuCtxSetCurrent", unsafe { sys::cuCtxSetCurrent(self.ctx) }, "")
    }

    /// The real size of a live buffer, whatever the `Buffer` passed in claims.
    pub(crate) fn size_of(&self, buf: &Buffer) -> Result<usize, CoreError> {
        self.live
            .borrow()
            .get(&buf.handle)
            .copied()
            .ok_or_else(|| CoreError::Backend(format!("unknown or freed device buffer {:#x}", buf.handle)))
    }

    /// Enqueues an asynchronous device-to-device copy on the default stream.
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
            sys::cuMemcpyDtoDAsync_v2(
                dst.handle + dst_offset as u64,
                src.handle + src_offset as u64,
                bytes,
                self.stream,
            )
        };
        check("cuMemcpyDtoDAsync", code, "").map_err(backend)
    }

    /// Downloads `dst.len()` bytes starting at `src_offset` from `src`, synchronizing the default stream.
    pub fn download_offset(&self, src: &Buffer, src_offset: usize, dst: &mut [u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(src)?;
        if src_offset > capacity || dst.len() > capacity - src_offset {
            return Err(CoreError::OutOfBounds { bytes: src_offset.saturating_add(dst.len()), capacity });
        }
        if dst.is_empty() {
            return Ok(());
        }
        self.make_current().map_err(backend)?;
        // SAFETY: `src` is a live allocation with verified bounds for `src_offset..src_offset + dst.len()`,
        // `dst` is a valid exclusively borrowed slice of that length, and we synchronize `self.stream`
        // before returning so `dst` holds the complete copy.
        let code = unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                dst.as_mut_ptr() as *mut c_void,
                src.handle + src_offset as u64,
                dst.len(),
                self.stream,
            )
        };
        check("cuMemcpyDtoHAsync", code, "").map_err(backend)?;
        // SAFETY: `self.stream` is owned by this device until Drop.
        check("cuStreamSynchronize", unsafe { sys::cuStreamSynchronize(self.stream) }, "").map_err(backend)
    }

    /// Uploads `src.len()` bytes starting at `dst_offset` into `dst`, synchronizing the default stream.
    pub fn upload_offset(&self, dst: &Buffer, dst_offset: usize, src: &[u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(dst)?;
        if dst_offset > capacity || src.len() > capacity - dst_offset {
            return Err(CoreError::OutOfBounds { bytes: dst_offset.saturating_add(src.len()), capacity });
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current().map_err(backend)?;
        // SAFETY: `dst` is a live allocation with verified bounds for `dst_offset..dst_offset + src.len()`,
        // `src` is a valid borrowed slice of that length, and we synchronize `self.stream` before returning.
        let code = unsafe {
            sys::cuMemcpyHtoDAsync_v2(
                dst.handle + dst_offset as u64,
                src.as_ptr() as *const c_void,
                src.len(),
                self.stream,
            )
        };
        check("cuMemcpyHtoDAsync", code, "").map_err(backend)?;
        // SAFETY: `self.stream` is owned by this device until Drop.
        check("cuStreamSynchronize", unsafe { sys::cuStreamSynchronize(self.stream) }, "").map_err(backend)
    }
}

impl Backend for CudaDevice {
    fn name(&self) -> &'static str {
        "cuda"
    }

    fn alloc(&self, bytes: usize) -> Result<Buffer, CoreError> {
        if bytes == 0 {
            return Err(CoreError::Backend("cannot allocate an empty device buffer".into()));
        }
        self.make_current().map_err(backend)?;
        let mut ptr: sys::CUdeviceptr = 0;
        // SAFETY: `ptr` is a valid place for the device pointer the call writes.
        check("cuMemAlloc", unsafe { sys::cuMemAlloc_v2(&mut ptr, bytes) }, &format!("{bytes} bytes"))
            .map_err(backend)?;
        self.live.borrow_mut().insert(ptr, bytes);
        Ok(Buffer { bytes, handle: ptr })
    }

    fn free(&self, buf: Buffer) -> Result<(), CoreError> {
        self.size_of(&buf)?;
        self.make_current().map_err(backend)?;
        // Forget the buffer before asking the driver to free it. If the driver call fails the
        // memory stays allocated until the context goes away, which is the lesser evil: the
        // other order could free the same pointer twice.
        self.live.borrow_mut().remove(&buf.handle);
        // SAFETY: the handle was in the table, so it is a live allocation of this device,
        // and it has just been removed, so it cannot be freed twice.
        check("cuMemFree", unsafe { sys::cuMemFree_v2(buf.handle) }, "").map_err(backend)
    }

    fn upload(&self, buf: &Buffer, src: &[u8]) -> Result<(), CoreError> {
        let capacity = self.size_of(buf)?;
        if src.len() > capacity {
            return Err(CoreError::OutOfBounds { bytes: src.len(), capacity });
        }
        if src.is_empty() {
            return Ok(());
        }
        self.make_current().map_err(backend)?;
        // SAFETY: the destination is a live allocation of at least `src.len()` bytes, the
        // source is a valid slice of that length, and we synchronize `self.stream` before
        // returning so `src` is never read after return.
        let code =
            unsafe { sys::cuMemcpyHtoDAsync_v2(buf.handle, src.as_ptr() as *const c_void, src.len(), self.stream) };
        check("cuMemcpyHtoDAsync", code, "").map_err(backend)?;
        // SAFETY: `self.stream` is owned by this device until Drop.
        check("cuStreamSynchronize", unsafe { sys::cuStreamSynchronize(self.stream) }, "").map_err(backend)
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
        // SAFETY: the source is a live allocation of at least `dst.len()` bytes, the
        // destination is a valid, exclusively borrowed slice of that length, and we
        // synchronize `self.stream` before returning so `dst` holds the complete copy.
        let code =
            unsafe { sys::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut c_void, buf.handle, dst.len(), self.stream) };
        check("cuMemcpyDtoHAsync", code, "").map_err(backend)?;
        // SAFETY: `self.stream` is owned by this device until Drop.
        check("cuStreamSynchronize", unsafe { sys::cuStreamSynchronize(self.stream) }, "").map_err(backend)
    }

    fn synchronize(&self) -> Result<(), CoreError> {
        self.make_current().map_err(backend)?;
        // SAFETY: the context is current and `self.stream` is owned by this device until Drop.
        check("cuStreamSynchronize", unsafe { sys::cuStreamSynchronize(self.stream) }, "").map_err(backend)
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        // Errors are ignored: nothing useful can be done with one while letting the device go,
        // and releasing the context returns its memory in any case.
        if self.make_current().is_ok() {
            // SAFETY: pairs with `cuStreamCreate` in `open`.
            unsafe { sys::cuStreamDestroy_v2(self.stream) };
            for &ptr in self.live.borrow().keys() {
                // SAFETY: every entry of the table is a live allocation of this device.
                unsafe { sys::cuMemFree_v2(ptr) };
            }
        }
        // SAFETY: pairs with the retain in `open`.
        unsafe { sys::cuDevicePrimaryCtxRelease_v2(self.device) };
    }
}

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
    capability: (u32, u32),
    /// Device pointer to size in bytes, for every live allocation.
    live: RefCell<HashMap<u64, usize>>,
    /// While kernels are being timed: per kernel name and grid size, the time and the count.
    timed: RefCell<Option<KernelTimes>>,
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
        Ok(CudaDevice { device, ctx, capability, live: RefCell::new(HashMap::new()), timed: RefCell::new(None) })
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

    pub(crate) fn wait(&self) -> Result<(), CudaError> {
        self.make_current()?;
        // SAFETY: the context is current; the call only waits for submitted work.
        check("cuCtxSynchronize", unsafe { sys::cuCtxSynchronize() }, "")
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
        // `dst_offset..dst_offset + bytes` and `src_offset..src_offset + bytes`, and stream 0
        // is the context's default stream.
        let code = unsafe {
            sys::cuMemcpyDtoDAsync_v2(
                dst.handle + dst_offset as u64,
                src.handle + src_offset as u64,
                bytes,
                std::ptr::null_mut(),
            )
        };
        check("cuMemcpyDtoDAsync", code, "").map_err(backend)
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
        // SAFETY: the destination is a live allocation of at least `src.len()` bytes and the
        // source is a valid slice of that length.
        let code = unsafe { sys::cuMemcpyHtoD_v2(buf.handle, src.as_ptr() as *const c_void, src.len()) };
        check("cuMemcpyHtoD", code, "").map_err(backend)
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
        // SAFETY: the source is a live allocation of at least `dst.len()` bytes and the
        // destination is a valid, exclusively borrowed slice of that length.
        let code = unsafe { sys::cuMemcpyDtoH_v2(dst.as_mut_ptr() as *mut c_void, buf.handle, dst.len()) };
        check("cuMemcpyDtoH", code, "").map_err(backend)
    }

    fn synchronize(&self) -> Result<(), CoreError> {
        self.make_current().map_err(backend)?;
        // SAFETY: the context is current; the call only waits for submitted work.
        check("cuCtxSynchronize", unsafe { sys::cuCtxSynchronize() }, "").map_err(backend)
    }
}

impl Drop for CudaDevice {
    fn drop(&mut self) {
        // Errors are ignored: nothing useful can be done with one while letting the device go,
        // and releasing the context returns its memory in any case.
        if self.make_current().is_ok() {
            for &ptr in self.live.borrow().keys() {
                // SAFETY: every entry of the table is a live allocation of this device.
                unsafe { sys::cuMemFree_v2(ptr) };
            }
        }
        // SAFETY: pairs with the retain in `open`.
        unsafe { sys::cuDevicePrimaryCtxRelease_v2(self.device) };
    }
}

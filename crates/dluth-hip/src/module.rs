//! A loaded AMDGPU kernel image (HSACO) and launching the kernels in it.

use crate::device::HipDevice;
use crate::error::{check, HipError};
use crate::image::check_hsaco;
use crate::sys;
use std::ffi::{c_void, CString};

/// Kernels loaded onto a HIP device. Borrows the device, so it cannot outlive it.
pub struct Module<'d> {
    dev: &'d HipDevice,
    raw: sys::hipModule_t,
    /// The module's own copy of the image, kept alive until the module is unloaded.
    _image: Box<[u8]>,
}

impl<'d> Module<'d> {
    /// Loads the kernels built into this library, after checking that the device matches the
    /// architecture they were compiled for.
    pub fn load_embedded(dev: &'d HipDevice) -> Result<Self, HipError> {
        dev.preflight(crate::BUILT_FOR)?;
        Self::load(dev, crate::KERNELS_HSACO)
    }

    /// Loads an HSACO ELF from bytes. Every ELF extent is verified first (see `image.rs`), so
    /// the runtime never reads past the slice.
    pub fn load(dev: &'d HipDevice, image: &[u8]) -> Result<Self, HipError> {
        check_hsaco(image)?;
        let image: Box<[u8]> = image.into();
        dev.make_current()?;
        let mut raw: sys::hipModule_t = std::ptr::null_mut();
        // SAFETY: `image` is a validated AMDGPU ELF whose tables, sections, and segments lie
        // inside the allocation, and that allocation stays alive until `hipModuleUnload` in Drop.
        check("hipModuleLoadData", unsafe { sys::hipModuleLoadData(&mut raw, image.as_ptr() as *const c_void) }, "")?;
        Ok(Module { dev, raw, _image: image })
    }

    /// Looks up kernel `name` once, so repeated launches do not repeat the symbol lookup.
    pub fn kernel(&self, name: &str) -> Result<Kernel<'_>, HipError> {
        let c_name = CString::new(name).map_err(|_| HipError::BadName(name.to_string()))?;
        self.dev.make_current()?;
        let mut function: sys::hipFunction_t = std::ptr::null_mut();
        // SAFETY: `self.raw` is a live loaded module and `c_name` is a NUL-terminated string.
        let code = unsafe { sys::hipModuleGetFunction(&mut function, self.raw, c_name.as_ptr()) };
        check("hipModuleGetFunction", code, &format!("kernel {name}"))?;
        Ok(Kernel { dev: self.dev, function, name: name.to_string(), _module: std::marker::PhantomData })
    }

    /// Starts kernel `name` on a grid of `grid` blocks of `block` threads each and returns
    /// without waiting for it; `Backend::synchronize` waits.
    ///
    /// # Safety
    ///
    /// As for `Kernel::launch`.
    pub unsafe fn launch(
        &self,
        name: &str,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
    ) -> Result<(), HipError> {
        // SAFETY: the caller's promise is passed on unchanged.
        unsafe { self.kernel(name)?.launch(grid, block, args) }
    }
}

/// One kernel of a loaded module. Borrows the module, so it cannot outlive it.
pub struct Kernel<'m> {
    dev: &'m HipDevice,
    function: sys::hipFunction_t,
    name: String,
    _module: std::marker::PhantomData<&'m ()>,
}

impl Kernel<'_> {
    /// Starts the kernel on a grid of `grid` blocks of `block` threads each and returns
    /// without waiting for it; `Backend::synchronize` waits.
    ///
    /// # Safety
    ///
    /// The runtime cannot check arguments against the kernel. The caller must ensure `args`
    /// has one pointer per kernel parameter, in order, each pointing to a value of that
    /// parameter's exact type, and that every device pointer covers all memory the kernel
    /// reads or writes for this grid.
    pub unsafe fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &mut [*mut c_void],
    ) -> Result<(), HipError> {
        // SAFETY: the caller's promise is passed on unchanged with 0 dynamic LDS bytes.
        unsafe { self.launch_with_smem(grid, block, 0, args) }
    }

    /// Like `launch`, requesting `smem_bytes` of dynamic LDS (shared memory) per workgroup.
    ///
    /// # Safety
    ///
    /// As for `launch`, plus `smem_bytes` must cover any `extern __shared__` arrays accessed.
    pub unsafe fn launch_with_smem(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        smem_bytes: u32,
        args: &mut [*mut c_void],
    ) -> Result<(), HipError> {
        self.dev.make_current()?;
        let timing = self.dev.timing();
        if timing {
            self.dev.wait()?;
        }
        let started = std::time::Instant::now();
        // SAFETY: `self.function` belongs to a live loaded module (enforced by lifetime `'m`);
        // the argument pointers and buffer bounds are the caller's promise.
        let code = unsafe {
            sys::hipModuleLaunchKernel(
                self.function,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                smem_bytes,
                self.dev.stream(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        check("hipModuleLaunchKernel", code, &format!("kernel {}", self.name))?;
        if timing {
            self.dev.wait()?;
            self.dev.add_time(&self.name, grid.0.saturating_mul(grid.1).saturating_mul(grid.2), started.elapsed());
        }
        Ok(())
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        if self.dev.make_current().is_ok() {
            // SAFETY: `self.raw` came from `hipModuleLoadData` and is unloaded exactly once.
            unsafe { sys::hipModuleUnload(self.raw) };
        }
    }
}

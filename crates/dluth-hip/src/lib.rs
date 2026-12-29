//! AMD HIP backend for Dlúth (targeting Strix Halo / `gfx1151`).
//!
//! Kernels in `kernels/*.hip` are compiled ahead of time by `build.rs` into a raw AMDGPU ELF
//! code object (HSACO) and embedded into this crate. There is no runtime JIT path.

#[allow(clippy::all, non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code)]
pub(crate) mod sys {
    include!(concat!(env!("OUT_DIR"), "/sys.rs"));
}

include!(concat!(env!("OUT_DIR"), "/built_for.rs"));

/// Ahead-of-time compiled AMDGPU ELF code object containing all kernels in `kernels/`.
pub const KERNELS_HSACO: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.hsaco"));

pub mod device;
pub mod error;
pub mod image;
pub mod module;
pub mod nemochonk;
pub mod nemochonk_vision;
pub mod probe;

pub use device::{HipDevice, HipGraphExec, KernelTimes, MappedBuffer};
pub use error::HipError;
pub use module::{Kernel, Module};
pub use nemochonk::{HipNemoChonk, HipNemoChonkOps, NemoChonkLinearQuant};
pub use nemochonk_vision::HipNemoChonkVision;

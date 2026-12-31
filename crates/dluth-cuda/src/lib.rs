//! CUDA backend for Dlúth.
//!
//! Kernels are compiled ahead of time: the build script turns `kernels/*.cu` into a cubin
//! (GPU machine code for one architecture) and that file is embedded in the library. At run
//! time the library hands the embedded image to the CUDA driver; nothing is compiled on the
//! machine that runs the model.
//!
//! The declarations for the driver API are generated at build time from NVIDIA's `cuda.h`.

pub mod attention;
pub mod bf16_tiles;
pub mod blockmat;
pub mod deepseek_v41;
pub mod deepseek_v41_vision;
mod device;
pub mod dflash2;
pub mod draft_head;
mod error;
pub mod expert_ops;
pub mod floats;
pub mod gdn;
pub mod hyperconn;
mod image;
pub mod inkling;
pub mod ling3;
pub mod matmat;
mod module;
pub mod moe_bf16;
pub mod moe_nvfp4;
pub mod muse_glimmer;
pub mod muse_glimmer_vision;
pub mod ops;
pub mod ple_io;
pub mod probe;
pub mod qsa;
pub mod qwen4;
pub mod rdma;
pub mod small;
pub mod tiles;
pub mod vision;
pub mod wide;

/// Generated declarations for the CUDA driver API. Not part of the public interface.
#[allow(non_camel_case_types, non_snake_case, non_upper_case_globals, dead_code, clippy::all)]
mod sys {
    include!(concat!(env!("OUT_DIR"), "/sys.rs"));
}

pub use device::{CudaDevice, MappedBuffer};
pub use error::CudaError;
pub use module::{Kernel, Module};

include!(concat!(env!("OUT_DIR"), "/built_for.rs"));

/// The kernels compiled by the build script, for the architecture in `BUILT_FOR`.
pub static KERNELS_CUBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.cubin"));

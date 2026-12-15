//! Core types shared by every Dlúth crate: dtypes, tensors and the backend trait.

pub mod backend;
pub mod dtype;
pub mod error;
pub mod tensor;

pub use backend::{Backend, Buffer, CpuBackend};
pub use dtype::{
    bf16_to_f32, e2m1_to_f32, e4m3_to_f32, e8m0_to_f32, f16_to_f32, f32_to_bf16, f32_to_e2m1, f32_to_e4m3, f32_to_f16,
    f32_to_ue8m0_ceil, DType,
};
pub use error::CoreError;
pub use tensor::HostTensor;

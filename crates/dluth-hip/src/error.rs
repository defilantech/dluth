//! Errors of the HIP backend.

use crate::sys;
use std::ffi::CStr;
use std::fmt;

#[derive(Debug)]
pub enum HipError {
    /// A HIP runtime call failed. `message` is the runtime's own text for `code`.
    Driver { call: &'static str, code: u32, message: String, context: String },
    /// The machine has `count` HIP devices and `ordinal` is not one of them.
    NoDevice { ordinal: u32, count: u32 },
    /// The kernels were compiled for a different AMD GPU architecture than the device has.
    ArchMismatch { device: String, built_for: &'static str },
    /// The bytes offered as a kernel image are not a complete AMDGPU ELF code object.
    NotAnHsaco(String),
    /// A kernel name that cannot be passed to the runtime.
    BadName(String),
    /// Arguments that a kernel wrapper refused before launching anything.
    Refused(String),
    /// The device failed at something a wrapper asked of it: memory, a copy, or waiting for
    /// a kernel. The text is the backend's own.
    Device(String),
}

impl fmt::Display for HipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HipError::Driver { call, code, message, context } if context.is_empty() => {
                write!(f, "{call} failed: {message} (code {code})")
            }
            HipError::Driver { call, code, message, context } => {
                write!(f, "{call} failed for {context}: {message} (code {code})")
            }
            HipError::NoDevice { ordinal, count } => {
                write!(f, "no HIP device {ordinal}: this machine has {count}")
            }
            HipError::ArchMismatch { device, built_for } => {
                write!(f, "kernels were built for {built_for} but the device is {device}")
            }
            HipError::NotAnHsaco(why) => write!(f, "not a usable kernel image: {why}"),
            HipError::BadName(name) => write!(f, "kernel name {name:?} contains a NUL byte"),
            HipError::Refused(why) => write!(f, "refused: {why}"),
            HipError::Device(why) => write!(f, "device failure: {why}"),
        }
    }
}

impl std::error::Error for HipError {}

/// Turns a HIP result code into `Ok` or a `Driver` error that says which call failed.
pub(crate) fn check(call: &'static str, code: sys::hipError_t, context: &str) -> Result<(), HipError> {
    if code == sys::hipSuccess {
        return Ok(());
    }
    // SAFETY: `hipGetErrorString` returns a pointer to a static NUL-terminated string (or null).
    let text = unsafe { sys::hipGetErrorString(code) };
    let message = if !text.is_null() {
        // SAFETY: `hipGetErrorString` returns a static NUL-terminated C string.
        unsafe { CStr::from_ptr(text) }.to_string_lossy().into_owned()
    } else {
        "unknown error".to_string()
    };
    Err(HipError::Driver { call, code, message, context: context.to_string() })
}

//! A BF16 matrix times many vectors on the tensor cores: the product `matmat` makes for up
//! to sixteen vectors, for the hundreds of a wide sweep. See `kernels/bf16_tiles.cu` for
//! how. The weights go in as stored and each input as three BF16 values that add up to it
//! exactly, so the result differs from `matmat`'s only in the order of the additions.
//!
//! The inputs are packed once and may then be multiplied by several matrices.

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::matmat::Bf16Matrix;
use crate::module::{Kernel, Module};
use dluth_core::{Buffer, CoreError};
use std::ffi::c_void;

fn unknown(e: CoreError) -> CudaError {
    CudaError::Refused(e.to_string())
}

/// Vectors to a group; a group's inputs lie side by side in the packed buffer.
const GROUP: usize = 32;
/// BF16 values an input is packed as.
const PIECES: usize = 3;
/// Strips of 16 rows a warp takes, and warps to a block.
const STRIPS: usize = 4;
const WARPS: usize = 8;

/// The most vectors one call takes.
pub const MAX_VECTORS: usize = 1 << 16;

/// The tensor-core kernels for BF16 matrices.
pub struct Bf16Tiles<'m> {
    dev: &'m CudaDevice,
    pack: Kernel<'m>,
    tiles: Kernel<'m>,
}

impl<'m> Bf16Tiles<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(Bf16Tiles { dev, pack: module.kernel("bf16_pack")?, tiles: module.kernel("bf16_tiles")? })
    }

    /// Whether the kernels take matrices of this many columns: whole tiles of 16.
    pub fn takes(cols: usize) -> bool {
        cols > 0 && cols.is_multiple_of(16)
    }

    /// Bytes the packed form of `n` vectors of `cols` floats takes.
    pub fn packed_bytes(cols: usize, n: usize) -> usize {
        n.div_ceil(GROUP) * cols * PIECES * GROUP * 2
    }

    fn check_packed(&self, what: &str, packed: &Buffer, cols: usize, n: usize) -> Result<(), CudaError> {
        if !Self::takes(cols) || cols > 1 << 24 || n == 0 || n > MAX_VECTORS {
            return Err(CudaError::Refused(format!(
                "{what}: {n} vectors of {cols}; whole tiles of 16 columns and 1 to {MAX_VECTORS} vectors are needed"
            )));
        }
        let have = self.dev.size_of(packed).map_err(unknown)?;
        if have < Self::packed_bytes(cols, n) || !packed.handle.is_multiple_of(32) {
            return Err(CudaError::Refused(format!(
                "{what}: a buffer of {have} bytes, or not 32-byte aligned, for {} bytes of packed inputs",
                Self::packed_bytes(cols, n)
            )));
        }
        Ok(())
    }

    /// Starts writing the `n` vectors of `cols` floats in `x` into `packed` as the kernels
    /// read them, and returns without waiting. `packed` holds `packed_bytes(cols, n)`.
    pub fn pack(&self, x: Floats, cols: usize, n: usize, packed: &Buffer) -> Result<(), CudaError> {
        let what = "bf16_pack";
        self.check_packed(what, packed, cols, n)?;
        x.check(self.dev, what, n * cols)?;
        if x.buffer.handle == packed.handle {
            return Err(CudaError::Refused(format!("{what}: the packed inputs would overwrite the inputs")));
        }
        let (mut px, mut pp, mut c, mut count) = (x.address(), packed.handle, cols as u32, n as u32);
        let mut args = [
            &mut px as *mut u64 as *mut c_void,
            &mut pp as *mut u64 as *mut c_void,
            &mut c as *mut u32 as *mut c_void,
            &mut count as *mut u32 as *mut c_void,
        ];
        let threads = (n.div_ceil(GROUP) * cols) as u64;
        // SAFETY: the arguments match bf16_pack(const float*, unsigned short*, unsigned,
        // unsigned). One thread per group and column reads that column of the group's
        // vectors that exist, within the n * cols floats checked, and writes
        // PIECES * GROUP values of the packed_bytes checked.
        unsafe { self.pack.launch((threads.div_ceil(256) as u32, 1, 1), (256, 1, 1), &mut args) }
    }

    /// Starts `y[v][r] = sum_c w[r][c] * x[v][c]` for the `n` vectors last packed into
    /// `packed`, and returns without waiting. `y` receives `n * rows` floats, vector after
    /// vector. `packed` must not be written again before the device has been waited for or
    /// another kernel given it as its output.
    pub fn product(&self, w: Bf16Matrix, packed: &Buffer, n: usize, y: Floats) -> Result<(), CudaError> {
        let what = "bf16_tiles";
        self.check_packed(what, packed, w.cols, n)?;
        if w.rows == 0 || w.rows > 1 << 24 {
            return Err(CudaError::Refused(format!("{what}: a matrix of {} rows", w.rows)));
        }
        let have = self.dev.size_of(w.buffer).map_err(unknown)?;
        // Check before adding: a huge offset would overflow the address in a debug build.
        if w.offset > have || w.rows * w.cols * 2 > have - w.offset {
            return Err(CudaError::Refused(format!(
                "{what}: {} by {} at byte {} of a buffer of {have} bytes",
                w.rows, w.cols, w.offset
            )));
        }
        let address = w.buffer.handle + w.offset as u64;
        if !address.is_multiple_of(32) {
            return Err(CudaError::Refused(format!(
                "{what}: {} by {} at byte {} of a buffer of {have} bytes, or not 32-byte aligned",
                w.rows, w.cols, w.offset
            )));
        }
        y.check(self.dev, what, n * w.rows)?;
        if y.buffer.handle == packed.handle || y.buffer.handle == w.buffer.handle {
            return Err(CudaError::Refused(format!("{what}: the output is in the weights' or the inputs' buffer")));
        }
        let (mut pw, mut pp, mut py) = (address, packed.handle, y.address());
        let (mut rows, mut cols, mut count) = (w.rows as u32, w.cols as u32, n as u32);
        let mut args = [
            &mut pw as *mut u64 as *mut c_void,
            &mut pp as *mut u64 as *mut c_void,
            &mut py as *mut u64 as *mut c_void,
            &mut rows as *mut u32 as *mut c_void,
            &mut cols as *mut u32 as *mut c_void,
            &mut count as *mut u32 as *mut c_void,
        ];
        let warps = (n.div_ceil(GROUP) * w.rows.div_ceil(16).div_ceil(STRIPS)) as u64;
        // SAFETY: the arguments match bf16_tiles(const unsigned short*, const unsigned
        // short*, float*, unsigned, unsigned, unsigned). One warp per group of vectors and
        // set of strips reads rows below `rows` of the matrix, whose rows * cols weights
        // were checked and whose rows start 32-byte aligned (cols is a multiple of 16), and
        // the group's packed inputs, within the packed_bytes checked; it writes rows below
        // `rows` of vectors below `n` of `y`. A block is WARPS warps, the number of tiles
        // the kernel keeps in shared memory.
        unsafe {
            self.tiles.launch((warps.div_ceil(WARPS as u64) as u32, 1, 1), ((WARPS * 32) as u32, 1, 1), &mut args)
        }
    }
}

//! A BF16 matrix times many vectors on the tensor cores: the product `matmat` makes for up
//! to sixteen vectors, for the hundreds of a wide sweep. See `kernels/bf16_tiles.cu` for
//! how. The weights go in as stored and each input as the two BF16 values that add up to it,
//! so the result is `matmat`'s on the inputs to about 17 significant bits where a float has
//! 24, up to the order of the additions: less exact than `matmat` by that, and the price of
//! two values an input instead of three.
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

/// Vectors to a group; a group's inputs lie side by side in the packed buffer, and one block
/// takes a whole group.
const GROUP: usize = 64;
/// Rows of the matrix a block takes.
const ROWS: usize = 128;
/// Warps to a block, each taking 32 of its rows by 32 of its vectors.
const WARPS: usize = 8;
/// Vectors by columns a block of the packer transposes.
const PACK_TILE: usize = 32;

/// The most vectors one call takes.
pub const MAX_VECTORS: usize = 1 << 16;

/// The tensor-core kernels for BF16 matrices.
pub struct Bf16Tiles<'m> {
    dev: &'m CudaDevice,
    pack: Kernel<'m>,
    pack_vec4: Kernel<'m>,
    tiles: Kernel<'m>,
    tiles_g128: Kernel<'m>,
    tiles_g128_1p: Kernel<'m>,
}

impl<'m> Bf16Tiles<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(Bf16Tiles {
            dev,
            pack: module.kernel("bf16_pack")?,
            pack_vec4: module.kernel("bf16_pack_vec4")?,
            tiles: module.kernel("bf16_tiles")?,
            tiles_g128: module.kernel("bf16_tiles_g128")?,
            tiles_g128_1p: module.kernel("bf16_tiles_g128_1p")?,
        })
    }

    /// Whether the kernels take matrices of this many columns: whole tiles of 16.
    pub fn takes(cols: usize) -> bool {
        cols > 0 && cols.is_multiple_of(16)
    }

    /// Bytes the packed form of `n` vectors of `cols` floats takes: two pieces of each.
    pub fn packed_bytes(cols: usize, n: usize) -> usize {
        2 * n.div_ceil(GROUP) * cols * GROUP * 2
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
        if x.address().is_multiple_of(16) {
            let blocks = (n.div_ceil(GROUP) * cols.div_ceil(PACK_TILE)) as u64;
            // SAFETY: arguments match bf16_pack_vec4(const float*, unsigned short*, unsigned,
            // unsigned). `x` is 16-byte aligned, `cols % 16 == 0`, and `packed` is 32-byte aligned
            // with `packed_bytes(cols, n)` capacity verified above.
            unsafe { self.pack_vec4.launch((blocks as u32, 1, 1), (256, 1, 1), &mut args) }
        } else {
            // A block takes 32 vectors of 32 columns, and the grid covers whole groups of 64 so
            // that the vectors past the last are written as zeros.
            let blocks = (n.div_ceil(GROUP) * 2 * cols.div_ceil(PACK_TILE)) as u64;
            // SAFETY: the arguments match bf16_pack(const float*, unsigned short*, unsigned,
            // unsigned). One block transposes a tile of PACK_TILE vectors by PACK_TILE columns:
            // every read is one of the group's vectors of that column, within the n * cols
            // floats checked, and every write is one of the two pieces at that vector's place in
            // the packed_bytes checked, for a column below cols. A block is PACK_TILE threads
            // across and PACK_TILE / 4 down.
            unsafe { self.pack.launch((blocks as u32, 1, 1), (PACK_TILE as u32, (PACK_TILE / 4) as u32, 1), &mut args) }
        }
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
        let blocks = (n.div_ceil(GROUP) * w.rows.div_ceil(ROWS)) as u64;
        // SAFETY: the arguments match bf16_tiles(const unsigned short*, const unsigned
        // short*, float*, unsigned, unsigned, unsigned). One block takes ROWS rows of the
        // matrix and a whole group of GROUP vectors in both pieces: it reads rows below
        // `rows`, whose rows * cols halfs were checked and whose rows start 32-byte aligned
        // (cols is a multiple of 16), and the group's packed inputs, within the packed_bytes
        // checked; it writes rows below `rows` of vectors below `n` of `y`, each element one
        // block. A block is WARPS warps.
        unsafe { self.tiles.launch((blocks as u32, 1, 1), ((WARPS * 32) as u32, 1, 1), &mut args) }
    }

    fn launch_g128(
        &self,
        what: &str,
        kernel: &Kernel<'m>,
        w: Bf16Matrix,
        packed: &Buffer,
        n: usize,
        y: Floats,
    ) -> Result<(), CudaError> {
        self.check_packed(what, packed, w.cols, n)?;
        if w.rows == 0 || w.rows > 1 << 24 {
            return Err(CudaError::Refused(format!("{what}: a matrix of {} rows", w.rows)));
        }
        let have = self.dev.size_of(w.buffer).map_err(unknown)?;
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
        let num_g128 = n.div_ceil(GROUP).div_ceil(2);
        let blocks = (num_g128 * w.rows.div_ceil(64)) as u64;
        // SAFETY: arguments match bf16_tiles_g128{,_1p}(const unsigned short*, const unsigned
        // short*, float*, unsigned x3). Buffer bounds, 32-byte alignment, and cols % 16 == 0 were
        // verified above; each block covers up to 64 rows and 2 consecutive 64-vector packed groups.
        unsafe { kernel.launch((blocks as u32, 1, 1), ((WARPS * 32) as u32, 1, 1), &mut args) }
    }

    /// Like [`product`](Self::product), using the two-stage `cp.async` 128-vector kernel
    /// (`bf16_tiles_g128`) whenever `n > GROUP` to halve weight DRAM reads.
    pub fn product_wide(&self, w: Bf16Matrix, packed: &Buffer, n: usize, y: Floats) -> Result<(), CudaError> {
        if n <= GROUP {
            return self.product(w, packed, n, y);
        }
        self.launch_g128("bf16_tiles_g128", &self.tiles_g128, w, packed, n, y)
    }

    /// Single-piece BF16 probe variant of [`product_wide`](Self::product_wide) reading only the
    /// primary BF16 piece of each packed input vector (`bf16_tiles_g128_1p`).
    pub fn product_wide_1p(&self, w: Bf16Matrix, packed: &Buffer, n: usize, y: Floats) -> Result<(), CudaError> {
        self.launch_g128("bf16_tiles_g128_1p", &self.tiles_g128_1p, w, packed, n, y)
    }
}

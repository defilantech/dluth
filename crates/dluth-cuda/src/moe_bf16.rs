//! The BF16 mixture-of-experts step on the device: the selected experts' gate/up rows with
//! SiLU, their down rows weighted into the token's output, and the shared expert. Routing
//! is not here; the caller passes the expert list the router chose, and the weights are read
//! in the stored BF16 form. The reference is `dluth_kernels::moe`.

use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::floats::Floats;
use crate::matmat::Bf16Matrix;
use crate::module::{Kernel, Module};
use dluth_core::{Backend, Buffer};
use std::collections::BTreeMap;
use std::ffi::c_void;

pub use dluth_kernels::moe::Dims;

/// Threads that share a row, as the matrix kernels use: a power of two up to 32.
const SEGS: u32 = 16;

fn refuse<T>(what: &str, why: String) -> Result<T, CudaError> {
    Err(CudaError::Refused(format!("{what}: {why}")))
}

fn ptr(p: &mut u64) -> *mut c_void {
    p as *mut u64 as *mut c_void
}
fn num(p: &mut u32) -> *mut c_void {
    p as *mut u32 as *mut c_void
}

fn blocks(rows: usize) -> u32 {
    ((rows as u64 * SEGS as u64).div_ceil(256)) as u32
}

/// Whether a token's list names each expert once. Two entries for one expert would have two
/// blocks add into the same output floats in one launch.
fn distinct(list: &[(u32, f32)]) -> bool {
    let mut ids: Vec<u32> = list.iter().map(|c| c.0).collect();
    ids.sort_unstable();
    ids.dedup();
    ids.len() == list.len()
}

/// Whether an output shares any byte with a matrix's bytes.
fn overlaps_matrix(out: Floats, m: Bf16Matrix) -> bool {
    out.buffer.handle == m.buffer.handle
        && out.at * 4 < m.offset + m.rows * m.cols * 2
        && m.offset < out.at * 4 + out.len * 4
}

/// Whether an output shares any byte with a stacked expert tensor's bytes.
fn overlaps_stacked(out: Floats, stacked: &Stacked) -> bool {
    out.buffer.handle == stacked.buffer.handle
        && out.at * 4 < stacked.at + stacked.experts * stacked.per_expert() * 2
        && stacked.at < out.at * 4 + out.len * 4
}

/// One tensor with an expert on its slowest axis: `experts * rows * cols` BF16 values, each
/// expert's slice `rows * cols` long.
#[derive(Clone, Copy, Debug)]
pub struct Stacked<'b> {
    pub buffer: &'b Buffer,
    /// Byte offset of the first expert. A multiple of two.
    pub at: usize,
    pub experts: usize,
    pub rows: usize,
    pub cols: usize,
}

impl<'b> Stacked<'b> {
    /// BF16 values in one expert's slice.
    fn per_expert(&self) -> usize {
        self.rows * self.cols
    }

    fn check(&self, dev: &CudaDevice, what: &str) -> Result<(), CudaError> {
        if self.experts == 0 || self.rows == 0 || self.cols == 0 || !self.at.is_multiple_of(2) {
            return refuse(
                what,
                format!("{} experts of {} by {} at byte {}", self.experts, self.rows, self.cols, self.at),
            );
        }
        let have = dev.size_of(self.buffer).map_err(|e| CudaError::Refused(e.to_string()))?;
        let need = self.experts * self.per_expert() * 2;
        if self.at > have || need > have - self.at {
            return refuse(
                what,
                format!(
                    "{} experts of {} by {} at byte {} of a buffer of {have} bytes",
                    self.experts, self.rows, self.cols, self.at
                ),
            );
        }
        Ok(())
    }
}

/// The MoE weights of one layer, as the device holds them. The routed tensors stack every
/// expert; the shared expert's are single matrices.
pub struct Weights<'b> {
    pub dims: Dims,
    /// `[experts, hidden]`: the router's rows. `Moe` validates them but does not read them;
    /// routing happens in `dluth_kernels::moe::route`.
    pub gate: Bf16Matrix<'b>,
    /// `[experts, 2 * intermediate, hidden]`.
    pub gate_up: Stacked<'b>,
    /// `[experts, hidden, intermediate]`.
    pub down: Stacked<'b>,
    /// `[shared_intermediate, hidden]`.
    pub shared_gate: Bf16Matrix<'b>,
    pub shared_up: Bf16Matrix<'b>,
    /// `[hidden, shared_intermediate]`.
    pub shared_down: Bf16Matrix<'b>,
    /// `[1, hidden]`.
    pub shared_expert_gate: Bf16Matrix<'b>,
}

/// The MoE kernels of a loaded module.
pub struct Moe<'m> {
    dev: &'m CudaDevice,
    zero: Kernel<'m>,
    gate_up: Kernel<'m>,
    down_sum: Kernel<'m>,
    down_add: Kernel<'m>,
    matvec: Kernel<'m>,
    silu: Kernel<'m>,
    scale_add: Kernel<'m>,
    shared_gate_up_silu: Kernel<'m>,
    shared_down_add: Kernel<'m>,
    shared_down_add_r2: Kernel<'m>,
}

impl<'m> Moe<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(Moe {
            dev,
            zero: module.kernel("moe_zero")?,
            gate_up: module.kernel("moe_gate_up_swiglu")?,
            down_sum: module.kernel("moe_down_sum")?,
            down_add: module.kernel("moe_down_add")?,
            matvec: module.kernel("moe_matvec")?,
            silu: module.kernel("moe_silu_mul")?,
            scale_add: module.kernel("moe_scale_add")?,
            shared_gate_up_silu: module.kernel("moe_shared_gate_up_silu")?,
            shared_down_add: module.kernel("moe_shared_down_add")?,
            shared_down_add_r2: module.kernel("moe_shared_down_add_r2")?,
        })
    }

    fn alloc(&self, floats: usize) -> Result<Buffer, CudaError> {
        self.dev.alloc(floats.max(1) * 4).map_err(|e| CudaError::Refused(e.to_string()))
    }

    fn upload(&self, bytes: &[u8]) -> Result<Buffer, CudaError> {
        let buffer = self.dev.alloc(bytes.len().max(4)).map_err(|e| CudaError::Refused(e.to_string()))?;
        if let Err(e) = self.dev.upload(&buffer, bytes) {
            let _ = self.dev.free(buffer);
            return Err(CudaError::Refused(e.to_string()));
        }
        Ok(buffer)
    }

    fn upload_u32(&self, values: &[u32]) -> Result<Buffer, CudaError> {
        self.upload(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }

    fn upload_f32(&self, values: &[f32]) -> Result<Buffer, CudaError> {
        self.upload(&values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())
    }

    /// Refuses a matrix whose shape is not `rows` by `cols`, whose offset is odd, or whose
    /// bytes do not fit its buffer.
    fn check_matrix(&self, what: &str, m: Bf16Matrix, rows: usize, cols: usize) -> Result<(), CudaError> {
        let have = self.dev.size_of(m.buffer).map_err(|e| CudaError::Refused(e.to_string()))?;
        let need = m.rows * m.cols * 2;
        if m.rows != rows || m.cols != cols || !m.offset.is_multiple_of(2) || m.offset > have || need > have - m.offset
        {
            return refuse(what, format!("{} by {} at byte {} for {rows} by {cols}", m.rows, m.cols, m.offset));
        }
        Ok(())
    }

    /// Checks the two stacked tensors and the five matrices against `w.dims`, before any
    /// launch, so a refusal leaves the output untouched.
    fn checked(&self, w: &Weights, what: &str) -> Result<(), CudaError> {
        let d = w.dims;
        if d.hidden == 0 || d.experts == 0 || d.intermediate == 0 || d.shared_intermediate == 0 {
            return refuse(what, "a layer with a zero dimension".into());
        }
        self.check_matrix(what, w.gate, d.experts, d.hidden)?;
        self.check_matrix(what, w.shared_gate, d.shared_intermediate, d.hidden)?;
        self.check_matrix(what, w.shared_up, d.shared_intermediate, d.hidden)?;
        self.check_matrix(what, w.shared_down, d.hidden, d.shared_intermediate)?;
        self.check_matrix(what, w.shared_expert_gate, 1, d.hidden)?;
        if w.gate_up.experts != d.experts
            || w.gate_up.rows != 2 * d.intermediate
            || w.gate_up.cols != d.hidden
            || w.down.experts != d.experts
            || w.down.rows != d.hidden
            || w.down.cols != d.intermediate
        {
            return refuse(what, "the weight shapes do not match the layer's dims".into());
        }
        w.gate_up.check(self.dev, what)?;
        w.down.check(self.dev, what)?;
        Ok(())
    }

    /// The gate/up launch shared by `routed` and `decode`: one block per (row tile, list
    /// entry) with the list already on the device, writing `intermediate` floats per entry.
    fn gate_up_launch(
        &self,
        w: &Weights,
        x: Floats,
        token: &Buffer,
        expert: &Buffer,
        gated: &Buffer,
        members: usize,
    ) -> Result<(), CudaError> {
        let d = w.dims;
        let (mut pgw, mut px, mut ptok, mut pexp, mut pg) =
            (w.gate_up.buffer.handle + w.gate_up.at as u64, x.address(), token.handle, expert.handle, gated.handle);
        let (mut i, mut cols, mut n) = (d.intermediate as u32, d.hidden as u32, members as u32);
        let mut stride = w.gate_up.per_expert() as u64;
        let mut segs = SEGS;
        let mut args = [
            ptr(&mut pgw),
            ptr(&mut px),
            ptr(&mut ptok),
            ptr(&mut pexp),
            ptr(&mut pg),
            num(&mut i),
            num(&mut cols),
            num(&mut n),
            ptr(&mut stride),
            num(&mut segs),
        ];
        // SAFETY: the arguments match moe_gate_up_swiglu(const unsigned short*, const float*,
        // const unsigned int*, const unsigned int*, float*, unsigned, unsigned, unsigned,
        // unsigned long long, unsigned). One block of 256 threads per (row tile, entry) reads
        // two rows of the named expert, which `checked` bounded to experts * 2 * intermediate
        // * hidden values, `cols` floats of the named token, and writes `intermediate` floats
        // per entry into `gated`, which the caller sized for `members` entries.
        unsafe { self.gate_up.launch((blocks(d.intermediate), members as u32, 1), (256, 1, 1), &mut args) }
    }

    /// The routed experts' gate and up rows for one list, activated into `gated`, then their
    /// down rows weighted and added into their token's output. `gated` holds `intermediate`
    /// floats per entry.
    #[allow(clippy::too_many_arguments)]
    fn routed(
        &self,
        w: &Weights,
        x: Floats,
        token: &[u32],
        expert: &[u32],
        weight: &[f32],
        gated: &Buffer,
        out: Floats,
    ) -> Result<(), CudaError> {
        let d = w.dims;
        let members = token.len();
        if members == 0 || members >= 1 << 16 {
            return refuse("moe_bf16::prefill", format!("{members} list entries; at most {}", (1 << 16) - 1));
        }
        let allocated = [self.upload_u32(token), self.upload_u32(expert), self.upload_f32(weight)];
        if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
            let why = e.to_string();
            for buffer in allocated.into_iter().flatten() {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(why));
        }
        let [pt, pe, pw] = allocated.map(|r| r.expect("checked above"));
        let result = (|| {
            self.gate_up_launch(w, x, &pt, &pe, gated, members)?;

            let (mut pdw, mut pg, mut po, mut pwh, mut ptok, mut pexp) =
                (w.down.buffer.handle + w.down.at as u64, gated.handle, out.address(), pw.handle, pt.handle, pe.handle);
            let (mut rows, mut cols, mut k) = (d.hidden as u32, d.intermediate as u32, members as u32);
            let mut stride = w.down.per_expert() as u64;
            let mut segs = SEGS;
            let mut args = [
                ptr(&mut pdw),
                ptr(&mut pg),
                ptr(&mut ptok),
                ptr(&mut pexp),
                ptr(&mut pwh),
                ptr(&mut po),
                num(&mut rows),
                num(&mut cols),
                num(&mut k),
                ptr(&mut stride),
                num(&mut segs),
            ];
            // SAFETY: the arguments match moe_down_add(const unsigned short*, const float*,
            // const unsigned int*, const unsigned int*, const float*, float*, unsigned,
            // unsigned, unsigned, unsigned long long, unsigned). One block per (row tile,
            // entry) reads one down row of the named expert and `intermediate` floats of
            // `gated`, and adds one float per row into the named token's output. A grouped
            // list holds each token at most once, so no two blocks write the same float.
            unsafe { self.down_add.launch((blocks(d.hidden), members as u32, 1), (256, 1, 1), &mut args) }
        })();
        for buffer in [pt, pe, pw] {
            let _ = self.dev.free(buffer);
        }
        result
    }

    /// `out[t][r] = sum_c w[r * cols + c] * x[t * cols + c]` for each token, in BF16.
    fn matvec_into(
        &self,
        w: Bf16Matrix,
        x: Floats,
        out: Floats,
        rows: usize,
        cols: usize,
        tokens: usize,
    ) -> Result<(), CudaError> {
        let what = "moe_matvec";
        if rows == 0 || cols == 0 || tokens == 0 || tokens >= 1 << 16 || rows > u32::MAX as usize {
            return refuse(what, format!("{rows} by {cols} for {tokens} tokens; at most {} tokens", (1 << 16) - 1));
        }
        let have = self.dev.size_of(w.buffer).map_err(|e| CudaError::Refused(e.to_string()))?;
        let need = w.rows * w.cols * 2;
        if w.rows != rows || w.cols != cols || !w.offset.is_multiple_of(2) || w.offset > have || need > have - w.offset
        {
            return refuse(what, format!("{} by {} at byte {} for {rows} by {cols}", w.rows, w.cols, w.offset));
        }
        x.check(self.dev, what, tokens * cols)?;
        out.check(self.dev, what, tokens * rows)?;
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        let (mut pw, mut px, mut po) = (w.buffer.handle + w.offset as u64, x.address(), out.address());
        let (mut r, mut c, mut n, mut segs) = (rows as u32, cols as u32, tokens as u32, SEGS);
        let mut args =
            [ptr(&mut pw), ptr(&mut px), ptr(&mut po), num(&mut r), num(&mut c), num(&mut n), num(&mut segs)];
        // SAFETY: the arguments match moe_matvec(const unsigned short*, const float*, float*,
        // unsigned, unsigned, unsigned, unsigned). One block of 256 threads per (row tile,
        // token) reads one row and `cols` floats of the token and writes one float; the
        // extents were checked above.
        unsafe { self.matvec.launch((blocks(rows), tokens as u32, 1), (256, 1, 1), &mut args) }
    }

    pub fn silu_mul(&self, gate: Floats, up: Floats, out: Floats) -> Result<(), CudaError> {
        let what = "moe_silu_mul";
        let n = out.len;
        gate.check(self.dev, what, n)?;
        up.check(self.dev, what, n)?;
        out.check(self.dev, what, n)?;
        let (mut pg, mut pu, mut po) = (gate.address(), up.address(), out.address());
        let mut count = n as u64;
        let mut args = [ptr(&mut pg), ptr(&mut pu), ptr(&mut po), ptr(&mut count)];
        // SAFETY: the arguments match moe_silu_mul(const float*, const float*, float*,
        // unsigned long long); it reads n floats of each input and writes n of `out`, all
        // checked.
        unsafe { self.silu.launch(((n as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
    }

    /// Adds `sigmoid(scale[t]) * down[t]` into `out[t]` for `tokens` rows of `hidden`.
    pub fn scale_add(
        &self,
        scale: Floats,
        down: Floats,
        out: Floats,
        hidden: usize,
        tokens: usize,
    ) -> Result<(), CudaError> {
        let what = "moe_scale_add";
        if hidden == 0 || tokens == 0 || tokens >= 1 << 16 {
            return refuse(what, format!("{tokens} tokens of {hidden}"));
        }
        scale.check(self.dev, what, tokens)?;
        down.check(self.dev, what, tokens * hidden)?;
        out.check(self.dev, what, tokens * hidden)?;
        let (mut ps, mut pd, mut po, mut h, mut n) =
            (scale.address(), down.address(), out.address(), hidden as u32, tokens as u32);
        let mut args = [ptr(&mut ps), ptr(&mut pd), ptr(&mut po), num(&mut h), num(&mut n)];
        // SAFETY: the arguments match moe_scale_add(const float*, const float*, float*,
        // unsigned, unsigned). All extents were checked above.
        unsafe { self.scale_add.launch((((tokens * hidden) as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
    }

    /// The shared expert added to every token's output: its gate and up rows activated, its
    /// down rows projected back, and the whole scaled by `sigmoid(shared_expert_gate . x)`.
    fn shared(&self, w: &Weights, x: Floats, out: Floats, tokens: usize) -> Result<(), CudaError> {
        let d = w.dims;
        let si = d.shared_intermediate;
        let allocated =
            [self.alloc(tokens * si), self.alloc(tokens * si), self.alloc(tokens * d.hidden), self.alloc(tokens)];
        if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
            let why = e.to_string();
            for buffer in allocated.into_iter().flatten() {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(why));
        }
        let [gate, up, down, scale] = allocated.map(|r| r.expect("checked above"));
        let result = (|| {
            self.matvec_into(w.shared_gate, x, Floats::first(&gate, tokens * si), si, d.hidden, tokens)?;
            self.matvec_into(w.shared_up, x, Floats::first(&up, tokens * si), si, d.hidden, tokens)?;
            self.silu_mul(
                Floats::first(&gate, tokens * si),
                Floats::first(&up, tokens * si),
                Floats::first(&gate, tokens * si),
            )?;
            self.matvec_into(
                w.shared_down,
                Floats::first(&gate, tokens * si),
                Floats::first(&down, tokens * d.hidden),
                d.hidden,
                si,
                tokens,
            )?;
            self.matvec_into(w.shared_expert_gate, x, Floats::first(&scale, tokens), 1, d.hidden, tokens)?;
            let (mut ps, mut pd, mut po, mut h, mut n) =
                (scale.handle, down.handle, out.address(), d.hidden as u32, tokens as u32);
            let mut args = [ptr(&mut ps), ptr(&mut pd), ptr(&mut po), num(&mut h), num(&mut n)];
            // SAFETY: the arguments match moe_scale_add(const float*, const float*, float*,
            // unsigned, unsigned). It reads `tokens` scales and tokens * hidden floats of the
            // shared expert's output and adds tokens * hidden floats into `out`, all
            // allocated or checked here.
            unsafe { self.scale_add.launch((((tokens * d.hidden) as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut args) }
        })();
        for buffer in [gate, up, down, scale] {
            let _ = self.dev.free(buffer);
        }
        result
    }

    /// Adds the BF16 shared expert to `out` for `batch` tokens (`1..=8`) using caller-owned
    /// scratch buffers (zero allocations, 2 fused launches).
    #[allow(clippy::too_many_arguments)]
    pub fn shared_batch(
        &self,
        d: Dims,
        shared_gate: Bf16Matrix,
        shared_up: Bf16Matrix,
        shared_down: Bf16Matrix,
        shared_expert_gate: Bf16Matrix,
        x: Floats,
        gate_buf: &Buffer,
        scale_buf: &Buffer,
        out: Floats,
        batch: usize,
    ) -> Result<(), CudaError> {
        let what = "moe_bf16::shared_batch";
        if batch == 0 || batch > 8 {
            return refuse(what, format!("batch {batch}; must be in 1..=8"));
        }
        let si = d.shared_intermediate;
        self.check_matrix(what, shared_gate, si, d.hidden)?;
        self.check_matrix(what, shared_up, si, d.hidden)?;
        self.check_matrix(what, shared_down, d.hidden, si)?;
        self.check_matrix(what, shared_expert_gate, 1, d.hidden)?;
        x.check(self.dev, what, batch * d.hidden)?;
        out.check(self.dev, what, batch * d.hidden)?;
        Floats::first(gate_buf, batch * si).check(self.dev, what, batch * si)?;
        Floats::first(scale_buf, batch).check(self.dev, what, batch)?;
        let (mut pwg, mut pwu, mut pwe, mut px, mut pg, mut ps) = (
            shared_gate.buffer.handle + shared_gate.offset as u64,
            shared_up.buffer.handle + shared_up.offset as u64,
            shared_expert_gate.buffer.handle + shared_expert_gate.offset as u64,
            x.address(),
            gate_buf.handle,
            scale_buf.handle,
        );
        // Use 32 threads/row (1 warp/row) when `hidden >= 256` and smaller 64-thread blocks for
        // `batch > 1` to eliminate the 48-SM wave tail (e.g. 257 blocks vs 65 at `si = 512`).
        let gate_segs: u32 = if d.hidden >= 256 { 32 } else { SEGS };
        let gate_threads: u32 = if batch > 1 && gate_segs == 32 { 64 } else { 256 };
        let gate_blocks = ((si + 1) as u64 * gate_segs as u64).div_ceil(gate_threads as u64) as u32;
        let (mut si_u, mut cols_u, mut batch_u, mut segs) = (si as u32, d.hidden as u32, batch as u32, gate_segs);
        let mut args = [
            ptr(&mut pwg),
            ptr(&mut pwu),
            ptr(&mut pwe),
            ptr(&mut px),
            ptr(&mut pg),
            ptr(&mut ps),
            num(&mut si_u),
            num(&mut cols_u),
            num(&mut batch_u),
            num(&mut segs),
        ];
        // SAFETY: arguments match moe_shared_gate_up_silu(const unsigned short*, const unsigned
        // short*, const unsigned short*, const float*, float*, float*, unsigned x4); all matrix
        // and scratch bounds were verified above for `batch` in 1..=8 and `gate_threads` is a
        // multiple of `gate_segs`.
        unsafe { self.shared_gate_up_silu.launch((gate_blocks, 1, 1), (gate_threads, 1, 1), &mut args)? };

        let (mut pwd, mut pg, mut ps, mut po) =
            (shared_down.buffer.handle + shared_down.offset as u64, gate_buf.handle, scale_buf.handle, out.address());
        let r2_ok = batch > 1
            && d.hidden >= 512
            && si >= 256
            && si.is_multiple_of(8)
            && pwd.is_multiple_of(16)
            && pg.is_multiple_of(16);
        if r2_ok {
            let down_segs: u32 = 32;
            let down_blocks = (d.hidden.div_ceil(2) as u64 * down_segs as u64).div_ceil(128) as u32;
            let (mut rows_u, mut cols_u, mut batch_u, mut segs) = (d.hidden as u32, si as u32, batch as u32, down_segs);
            let mut args = [
                ptr(&mut pwd),
                ptr(&mut pg),
                ptr(&mut ps),
                ptr(&mut po),
                num(&mut rows_u),
                num(&mut cols_u),
                num(&mut batch_u),
                num(&mut segs),
            ];
            // SAFETY: arguments match moe_shared_down_add_r2(const unsigned short*, const float*,
            // const float*, float*, unsigned x4). `r2_ok` verified `cols % 8 == 0` and 16-byte
            // alignment on `w_down` and `gated`, and all buffer extents were verified above.
            return unsafe { self.shared_down_add_r2.launch((down_blocks, 1, 1), (128, 1, 1), &mut args) };
        }
        let (mut rows_u, mut cols_u, mut batch_u, mut segs) = (d.hidden as u32, si as u32, batch as u32, SEGS);
        let mut args = [
            ptr(&mut pwd),
            ptr(&mut pg),
            ptr(&mut ps),
            ptr(&mut po),
            num(&mut rows_u),
            num(&mut cols_u),
            num(&mut batch_u),
            num(&mut segs),
        ];
        // SAFETY: arguments match moe_shared_down_add(const unsigned short*, const float*,
        // const float*, float*, unsigned x4); all buffer bounds were verified above for `batch`
        // in 1..=8.
        unsafe { self.shared_down_add.launch((blocks(d.hidden), 1, 1), (256, 1, 1), &mut args) }
    }

    /// Adds the BF16 shared expert to `out` for one token using caller-owned scratch buffers
    /// (zero allocations, 2 fused launches).
    #[allow(clippy::too_many_arguments)]
    pub fn shared_one(
        &self,
        d: Dims,
        shared_gate: Bf16Matrix,
        shared_up: Bf16Matrix,
        shared_down: Bf16Matrix,
        shared_expert_gate: Bf16Matrix,
        x: Floats,
        gate_buf: &Buffer,
        _up_buf: &Buffer,
        _down_buf: &Buffer,
        scale_buf: &Buffer,
        out: Floats,
    ) -> Result<(), CudaError> {
        self.shared_batch(d, shared_gate, shared_up, shared_down, shared_expert_gate, x, gate_buf, scale_buf, out, 1)
    }

    /// One BF16 token with `token_ids`, `expert_ids` and `expert_weights` already on the
    /// device (from `MoeNvfp4::route_topk`), using caller-owned scratch buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_routed(
        &self,
        w: &Weights,
        x: Floats,
        token_ids: &Buffer,
        expert_ids: &Buffer,
        expert_weights: &Buffer,
        gated: &Buffer,
        shared_gate: &Buffer,
        shared_up: &Buffer,
        shared_down: &Buffer,
        shared_scale: &Buffer,
        top_k: usize,
        out: Floats,
    ) -> Result<(), CudaError> {
        let what = "moe_bf16::decode_routed";
        self.checked(w, what)?;
        let d = w.dims;
        x.check(self.dev, what, d.hidden)?;
        out.check(self.dev, what, d.hidden)?;
        if top_k == 0 || top_k > d.experts || top_k >= 1 << 16 {
            return refuse(what, format!("{top_k} chosen experts of {}", d.experts));
        }
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        let check_buf = |name: &str, buf: &Buffer, need: usize| -> Result<(), CudaError> {
            let have = self.dev.size_of(buf).map_err(|e| CudaError::Refused(e.to_string()))?;
            if have < need {
                return refuse(what, format!("{name} has {have} bytes, need {need}"));
            }
            Ok(())
        };
        check_buf("token_ids", token_ids, top_k * 4)?;
        check_buf("expert_ids", expert_ids, top_k * 4)?;
        check_buf("expert_weights", expert_weights, top_k * 4)?;
        check_buf("gated", gated, top_k * d.intermediate * 4)?;
        self.gate_up_launch(w, x, token_ids, expert_ids, gated, top_k)?;
        let (mut pdw, mut pgt, mut pexp, mut pwh, mut po) = (
            w.down.buffer.handle + w.down.at as u64,
            gated.handle,
            expert_ids.handle,
            expert_weights.handle,
            out.address(),
        );
        let (mut rows, mut cols, mut k) = (d.hidden as u32, d.intermediate as u32, top_k as u32);
        let mut stride = w.down.per_expert() as u64;
        let mut segs = SEGS;
        let mut args = [
            ptr(&mut pdw),
            ptr(&mut pgt),
            ptr(&mut pexp),
            ptr(&mut pwh),
            ptr(&mut po),
            num(&mut rows),
            num(&mut cols),
            num(&mut k),
            ptr(&mut stride),
            num(&mut segs),
        ];
        // SAFETY: as in `decode`, with `expert_ids` and `expert_weights` written on the device
        // by `router_softmax_topk` and `gated` sized for `top_k * d.intermediate` floats.
        unsafe { self.down_sum.launch((blocks(d.hidden), 1, 1), (256, 1, 1), &mut args)? };
        self.shared_one(
            d,
            w.shared_gate,
            w.shared_up,
            w.shared_down,
            w.shared_expert_gate,
            x,
            shared_gate,
            shared_up,
            shared_down,
            shared_scale,
            out,
        )
    }

    /// One token: `chosen` is the router's list, in its own order, and `out` receives the
    /// routed experts' weighted sum plus the shared expert. Two launches for the routed part.
    pub fn decode(&self, w: &Weights, x: Floats, chosen: &[(u32, f32)], out: Floats) -> Result<(), CudaError> {
        let what = "moe_bf16::decode";
        self.checked(w, what)?;
        let d = w.dims;
        x.check(self.dev, what, d.hidden)?;
        out.check(self.dev, what, d.hidden)?;
        if chosen.is_empty() || chosen.len() > d.experts || chosen.len() >= 1 << 16 {
            return refuse(
                what,
                format!("{} chosen experts of {}; at most {}", chosen.len(), d.experts, (1 << 16) - 1),
            );
        }
        if chosen.iter().any(|c| c.0 as usize >= d.experts) {
            return refuse(what, "an expert is outside the layer".into());
        }
        if !distinct(chosen) {
            return refuse(what, "a token names the same expert twice".into());
        }
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        if overlaps_stacked(out, &w.gate_up)
            || overlaps_stacked(out, &w.down)
            || overlaps_matrix(out, w.gate)
            || overlaps_matrix(out, w.shared_gate)
            || overlaps_matrix(out, w.shared_up)
            || overlaps_matrix(out, w.shared_down)
            || overlaps_matrix(out, w.shared_expert_gate)
        {
            return refuse(what, "the output overlaps a weight".into());
        }
        let token = vec![0u32; chosen.len()];
        let expert: Vec<u32> = chosen.iter().map(|c| c.0).collect();
        let weight: Vec<f32> = chosen.iter().map(|c| c.1).collect();
        let allocated = [
            self.alloc(chosen.len() * d.intermediate),
            self.upload_u32(&token),
            self.upload_u32(&expert),
            self.upload_f32(&weight),
        ];
        if let Some(e) = allocated.iter().find_map(|r| r.as_ref().err()) {
            let why = e.to_string();
            for buffer in allocated.into_iter().flatten() {
                let _ = self.dev.free(buffer);
            }
            return Err(CudaError::Refused(why));
        }
        let [gated, pt, pe, pw] = allocated.map(|r| r.expect("checked above"));
        let result = (|| {
            self.gate_up_launch(w, x, &pt, &pe, &gated, chosen.len())?;
            let mut pexp = pe.handle;

            let (mut pdw, mut pgt, mut po, mut pwh) =
                (w.down.buffer.handle + w.down.at as u64, gated.handle, out.address(), pw.handle);
            let (mut rows, mut cols, mut k) = (d.hidden as u32, d.intermediate as u32, chosen.len() as u32);
            let mut stride = w.down.per_expert() as u64;
            let mut segs = SEGS;
            let mut args = [
                ptr(&mut pdw),
                ptr(&mut pgt),
                ptr(&mut pexp),
                ptr(&mut pwh),
                ptr(&mut po),
                num(&mut rows),
                num(&mut cols),
                num(&mut k),
                ptr(&mut stride),
                num(&mut segs),
            ];
            // SAFETY: as in `routed`, but the sum over the chosen experts stays inside one
            // block: moe_down_sum reads one down row of each chosen expert and
            // `intermediate` floats of its gated row, and writes `hidden` floats of `out`.
            unsafe { self.down_sum.launch((blocks(d.hidden), 1, 1), (256, 1, 1), &mut args)? };
            self.shared(w, x, out, 1)
        })();
        for buffer in [gated, pt, pe, pw] {
            let _ = self.dev.free(buffer);
        }
        result
    }

    /// A run of tokens with their own expert lists: one grouped pass per distinct expert for
    /// the gate/up and down stages, then the shared expert over every token.
    pub fn prefill(&self, w: &Weights, x: Floats, chosen: &[Vec<(u32, f32)>], out: Floats) -> Result<(), CudaError> {
        let what = "moe_bf16::prefill";
        self.checked(w, what)?;
        let d = w.dims;
        let tokens = chosen.len();
        if tokens == 0 || tokens >= 1 << 16 {
            return refuse(what, format!("{tokens} tokens; at most {}", (1 << 16) - 1));
        }
        x.check(self.dev, what, tokens * d.hidden)?;
        out.check(self.dev, what, tokens * d.hidden)?;
        if x.overlaps(&out) {
            return refuse(what, "the output overlaps the input".into());
        }
        if overlaps_stacked(out, &w.gate_up)
            || overlaps_stacked(out, &w.down)
            || overlaps_matrix(out, w.gate)
            || overlaps_matrix(out, w.shared_gate)
            || overlaps_matrix(out, w.shared_up)
            || overlaps_matrix(out, w.shared_down)
            || overlaps_matrix(out, w.shared_expert_gate)
        {
            return refuse(what, "the output overlaps a weight".into());
        }
        let members: usize = chosen.iter().map(Vec::len).sum();
        if members >= 1 << 16 {
            return refuse(what, format!("{members} list entries; at most {}", (1 << 16) - 1));
        }
        if chosen.iter().any(|list| list.is_empty() || list.len() > d.experts) {
            return refuse(what, "a token's expert list is empty or too long".into());
        }
        if chosen.iter().any(|list| !distinct(list)) {
            return refuse(what, "a token names the same expert twice".into());
        }
        if chosen.iter().flatten().any(|c| c.0 as usize >= d.experts) {
            return refuse(what, "an expert is outside the layer".into());
        }
        let mut groups: BTreeMap<u32, Vec<(u32, f32)>> = BTreeMap::new();
        for (t, list) in chosen.iter().enumerate() {
            for &(e, weight) in list {
                groups.entry(e).or_default().push((t as u32, weight));
            }
        }
        // `routed` runs one expert group at a time, so the gated rows are sized for the
        // widest group rather than for every entry.
        let widest = groups.values().map(Vec::len).max().unwrap_or(1);
        let gated = self.alloc(widest * d.intermediate)?;
        let result = (|| {
            let (mut po, mut count) = (out.address(), (tokens * d.hidden) as u64);
            let mut args = [ptr(&mut po), ptr(&mut count)];
            // SAFETY: the arguments match moe_zero(float*, unsigned long long); it writes
            // tokens * hidden floats of `out`, checked above.
            unsafe { self.zero.launch((((tokens * d.hidden) as u32).div_ceil(256), 1, 1), (256, 1, 1), &mut args)? };

            let (mut token, mut expert, mut weight) = (Vec::new(), Vec::new(), Vec::new());
            for (e, list) in &groups {
                token.clear();
                expert.clear();
                weight.clear();
                for &(t, w) in list {
                    token.push(t);
                    expert.push(*e);
                    weight.push(w);
                }
                self.routed(w, x, &token, &expert, &weight, &gated, out)?;
            }
            self.shared(w, x, out, tokens)
        })();
        let _ = self.dev.free(gated);
        result
    }
}

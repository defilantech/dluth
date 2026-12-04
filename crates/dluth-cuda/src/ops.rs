//! The Inkling model's operations with every value on the device.
//!
//! `CudaOps` implements the model crate's `Ops` trait. The forward pass stays the one
//! written and checked on the CPU; here each of its operations is a few kernel launches on
//! vectors that never leave the device. A value is a batch: one vector for each of up to
//! `MAX_BATCH` consecutive positions, one after another in one buffer, and every kernel
//! takes the whole batch in one launch. A batch waits for the device for three reasons:
//! once to copy its embeddings in, once per layer pass to read back the router scores from
//! which the experts are chosen on the host, and once to read back the scores of the
//! vocabulary. That is two waits plus one per layer pass, 50 for the released model,
//! however many positions the batch holds.
//!
//! Order matters for safety. Kernels are started without waiting and run in the order they
//! were started. A buffer may be handed to a later kernel as its output while an earlier
//! kernel still has to read it, because the earlier one runs first. What must not happen
//! is the host writing into a buffer that a kernel not yet run will read. Every copy from
//! the host therefore comes right after a wait for the device, or goes to a buffer that no
//! kernel has been given yet. A copy itself blocks until it is done (the driver's host
//! copies are synchronous), so the host bytes it reads may be reused as soon as it returns.

use crate::attention::{
    piece_stride, Attention, Heads, History, Late, Pieces, Relative, Shorts, FLASH_DIM, FLASH_REL, MAX_BATCH,
    MAX_CONV_BATCH,
};
use crate::bf16_tiles::Bf16Tiles;
use crate::blockmat::{BlockFormat, BlockMat, BlockMatrices, Job, JOB_VECTORS};
use crate::device::CudaDevice;
use crate::error::CudaError;
use crate::expert_ops::ExpertOps;
use crate::floats::Floats;
use crate::matmat::{Bf16Matrix, Matmat};
use crate::module::Module;
use crate::small::{Small, BLEND_MAX, BLEND_QUERIES};
use crate::tiles::{exact_in_16_bits, TileList, Tiles, TILE_VECTORS};
use dluth_core::{bf16_to_f32, Backend, Buffer};
use dluth_kernels::{cpu, router};
use dluth_model::inkling::{ExpertFormat, ExpertMatrices, Gate, InklingConfig, KvConv, Layer, Ops, BLEND_EPS};
use dluth_model::ModelError;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;

/// Threads per row for the matrix kernels: the measured best on the real shapes.
const SEGS: u32 = 16;

/// In a step of more positions than one launch takes (a wide sweep of a prompt), an expert
/// that at least this many of them chose is multiplied on the tensor cores (`tiles`); every
/// other expert, and every expert of a narrower step, by the kernels that take the inputs
/// as they are (`blockmat`). A job on the tensor cores costs the same for one vector as for
/// sixteen, so for a few vectors the other kernels are faster.
///
/// A step of generation is one position and its guesses, `MAX_BATCH` at most, so generation
/// never goes there. It did while the rule was only "three positions or more": generating
/// with two guesses a sweep fell from 36.7 to 32.2 tokens per second.
const TILE_FROM: usize = 6;

/// Slots in a convolution's ring of recent tokens: the `taps - 1` it reads and a batch
/// more, so that a batch's tokens never take the slots of the tokens just before it, and
/// the newest tokens can be undone.
fn ring_slots(taps: usize) -> usize {
    if taps < 2 {
        0
    } else {
        taps - 1 + MAX_BATCH
    }
}

fn failed(e: impl std::fmt::Display) -> ModelError {
    ModelError::Device(e.to_string())
}

/// Device buffers that are free to be used again, by size.
#[derive(Default)]
struct Pool {
    free: HashMap<usize, Vec<Buffer>>,
}

struct Slot {
    buffer: Buffer,
    len: usize,
    /// How many positions the floats belong to: `len / count` floats each.
    count: usize,
    pool: Rc<RefCell<Pool>>,
}

impl Drop for Slot {
    fn drop(&mut self) {
        // Back to the pool, not to the device: a kernel that has not run yet may still read
        // it, and whoever takes it next can only be a kernel started later or a copy made
        // after a wait.
        self.pool.borrow_mut().free.entry(self.buffer.bytes).or_default().push(self.buffer);
    }
}

/// A batch of vectors on the device: one for each of a few consecutive positions, one after
/// another. Cloning it shares the same floats; they are never changed once the operation
/// that made them has been started.
#[derive(Clone)]
pub struct DeviceVec(Rc<Slot>);

impl DeviceVec {
    pub fn len(&self) -> usize {
        self.0.len
    }

    pub fn is_empty(&self) -> bool {
        self.0.len == 0
    }

    /// How many positions it holds.
    pub fn count(&self) -> usize {
        self.0.count
    }

    /// Floats per position.
    pub fn width(&self) -> usize {
        self.0.len / self.0.count
    }

    /// The device buffer that holds the values, from its start.
    pub(crate) fn buffer(&self) -> &Buffer {
        &self.0.buffer
    }

    fn all(&self) -> Floats<'_> {
        Floats::first(&self.0.buffer, self.0.len)
    }

    fn part(&self, at: usize, len: usize) -> Floats<'_> {
        // The buffer may be larger than the vector; a run must stay inside the vector.
        assert!(at + len <= self.0.len, "a run of {len} at {at} in a device vector of {}", self.0.len);
        Floats { buffer: &self.0.buffer, at, len }
    }
}

/// Candidates normalized for blending: for each position of a batch, `count` vectors of
/// `width`, one after another.
pub struct DeviceBlend {
    /// The candidates as they were given. Normalizing them is part of each blend.
    candidates: Vec<DeviceVec>,
    width: usize,
    batch: usize,
}

/// The results of several matrices applied to one input: see `CudaOps::products`.
struct Cut {
    vecs: Vec<DeviceVec>,
    /// For each matrix: which of `vecs` holds its result, where, and how many floats.
    parts: Vec<(usize, usize, usize)>,
}

impl Cut {
    fn part(&self, i: usize) -> Floats<'_> {
        let (v, at, len) = self.parts[i];
        self.vecs[v].part(at, len)
    }
}

/// The packed form of one input, as the single `DeviceVec` the pool hands out for it, with the
/// columns of each vector and how many vectors it packs. The vector's own count and width are
/// not `(n, cols)`: it is one vector of `packed_bytes(cols, n)` bytes.
struct PackedTiles {
    run: DeviceVec,
    cols: usize,
    n: usize,
}

/// What one application of a layer remembers between tokens, on the device.
/// A pass's keys and values as two FP16 pieces, the fused sweep kernel's input: each `cap`
/// rows of `stride` shorts, beside the float history the ordinary kernel reads.
struct PassPieces {
    k_hi: Buffer,
    k_lo: Buffer,
    v_hi: Buffer,
    v_lo: Buffer,
    stride: usize,
}

pub struct DevicePass {
    keys: Buffer,
    values: Buffer,
    /// Rows in `keys` and `values`. The token at position p is in row `p % cap`.
    cap: usize,
    /// How many tokens, the newest included, a query may look at; none for a layer that
    /// sees everything.
    window: Option<usize>,
    k_ring: Buffer,
    v_ring: Buffer,
    attn_ring: Buffer,
    expert_ring: Buffer,
    /// The keys and values as two FP16 pieces, for the fused sweep kernel; none for a pass
    /// whose attention never leaves a batch.
    pieces: Option<PassPieces>,
    /// The position of the first token of the batch being computed, set by the attention
    /// step, which comes first in a layer; the two convolutions after it read it.
    pos: usize,
    /// The longest sequence this pass has room for.
    max_seq: usize,
    /// Where the buffers go when the pass is dropped: a list the operations that made the
    /// pass free on the device when they are dropped in turn.
    returned: Rc<RefCell<Vec<Buffer>>>,
}

impl Drop for DevicePass {
    fn drop(&mut self) {
        // Not freed here: a kernel that has not run yet may still read them. The operations
        // free them, after everything they started has finished.
        let mut buffers = vec![self.keys, self.values, self.k_ring, self.v_ring, self.attn_ring, self.expert_ring];
        if let Some(pieces) = self.pieces.take() {
            buffers.extend([pieces.k_hi, pieces.k_lo, pieces.v_hi, pieces.v_lo]);
        }
        self.returned.borrow_mut().extend(buffers);
    }
}

/// How often the device was waited for, and how many kernels were started.
#[derive(Clone, Copy, Debug, Default)]
pub struct OpsStats {
    pub waits: usize,
    pub copies_in: usize,
    pub copies_out: usize,
    /// Time the host spent waiting for the device to finish what it had been given.
    pub waiting: std::time::Duration,
    /// Expert jobs run on the tensor cores: one for every 64 positions or fewer that chose
    /// the same expert in a step, counted once for the expert's two matrices.
    pub tile_jobs: usize,
    /// Positions whose attention projections ran on the tensor cores: those of a sweep of
    /// more than sixteen positions, once for each layer application.
    pub attn_tiles: usize,
    /// Positions whose attention scores ran on the tensor cores: those of a sweep of more
    /// than one part, once for each layer application.
    pub attn_score_tiles: usize,
    /// Positions whose weighted sums ran on the tensor cores, counted as the scores are.
    pub attn_value_tiles: usize,
    /// Calls that reached the fused sweep kernel, which computes the scores, the softmax and
    /// the weighted sums in one launch: one for each layer application of a sweep of more than
    /// sixteen positions, and none for a batch of sixteen or fewer.
    pub attn_tiled_calls: u64,
}

/// The operations of an Inkling forward pass on a CUDA device.
pub struct CudaOps<'m> {
    dev: &'m CudaDevice,
    matmat: Matmat<'m>,
    blockmat: BlockMat<'m>,
    tiles: Tiles<'m>,
    /// The tensor cores' product for hundreds of vectors at once, as a wide sweep's
    /// attention has: one matrix, many vectors, each packing serving several matrices.
    bf16_tiles: Bf16Tiles<'m>,
    /// Whether an expert matrix's weights are exact as 16-bit floats, by where its scales
    /// start in the weight file's mapping: found once, on first use.
    exact: HashMap<usize, bool>,
    expert_ops: ExpertOps<'m>,
    attention: Attention<'m>,
    small: Small<'m>,
    /// Weight matrices already on the device, by where their bytes start in the weight
    /// file's mapping.
    weights: HashMap<usize, Buffer>,
    /// Small float parameters (norm weights, queries, taps, tables) already on the device,
    /// by where their floats start in the model's memory.
    params: HashMap<usize, Buffer>,
    weight_bytes: usize,
    /// A run of ones, for normalizing a whole vector without learned weights.
    ones: Option<Buffer>,
    pool: Rc<RefCell<Pool>>,
    /// Buffers of dropped passes, and others no longer needed, to be freed on the device
    /// when these operations are dropped.
    returned: Rc<RefCell<Vec<Buffer>>>,
    /// What the host hands over for the expert step: the chosen experts' weights and the
    /// two job lists, in one buffer.
    route: Option<Buffer>,
    staging: Vec<u8>,
    stats: Rc<RefCell<OpsStats>>,
}

impl<'m> CudaOps<'m> {
    pub fn new(dev: &'m CudaDevice, module: &'m Module<'m>) -> Result<Self, CudaError> {
        Ok(CudaOps {
            dev,
            matmat: Matmat::new(dev, module)?,
            blockmat: BlockMat::new(dev, module)?,
            tiles: Tiles::new(dev, module)?,
            bf16_tiles: Bf16Tiles::new(dev, module)?,
            exact: HashMap::new(),
            expert_ops: ExpertOps::new(dev, module)?,
            attention: Attention::new(dev, module)?,
            small: Small::new(dev, module)?,
            weights: HashMap::new(),
            params: HashMap::new(),
            weight_bytes: 0,
            ones: None,
            pool: Rc::default(),
            returned: Rc::default(),
            route: None,
            staging: Vec::new(),
            stats: Rc::default(),
        })
    }

    /// A handle on the running totals, readable after the operations have gone into a model.
    pub fn stats(&self) -> Rc<RefCell<OpsStats>> {
        self.stats.clone()
    }

    /// The device copy of a weight matrix of the model, made now if it has not been used
    /// yet. For something beside the model that reads the model's own weights (the draft
    /// head reads its output table). The copy lives as long as these operations do.
    pub fn device_weight(&mut self, bytes: &[u8]) -> Result<Buffer, ModelError> {
        self.weight(bytes)
    }

    /// Bytes of weights copied to the device so far.
    pub fn weight_bytes(&self) -> usize {
        self.weight_bytes
    }

    /// `len` floats for one position, contents unspecified.
    fn vec(&self, len: usize) -> Result<DeviceVec, ModelError> {
        self.vecs(1, len)
    }

    /// `count` vectors of `width` floats, contents unspecified, from the pool or freshly made.
    fn vecs(&self, count: usize, width: usize) -> Result<DeviceVec, ModelError> {
        let len = count * width;
        if len == 0 {
            return Err(ModelError::Device("an empty device vector".into()));
        }
        // Sizes are rounded up to a power of two, so that the pool has a few dozen sizes at
        // most. (Attention's scratch grows by a few floats with every position; exact sizes
        // would leave one buffer per position behind.)
        let bytes = (len * 4).next_power_of_two().max(256);
        let reused = self.pool.borrow_mut().free.get_mut(&bytes).and_then(Vec::pop);
        let buffer = match reused {
            Some(buffer) => buffer,
            None => self.dev.alloc(bytes).map_err(failed)?,
        };
        Ok(DeviceVec(Rc::new(Slot { buffer, len, count, pool: self.pool.clone() })))
    }

    fn wait(&self) -> Result<(), ModelError> {
        let started = std::time::Instant::now();
        let done = self.dev.synchronize().map_err(failed);
        let mut stats = self.stats.borrow_mut();
        stats.waits += 1;
        stats.waiting += started.elapsed();
        done
    }

    /// Copies floats from the host into `buffer`. The caller has just waited for the
    /// device, or `buffer` has never been given to a kernel.
    fn copy_in(&mut self, buffer: &Buffer, values: &[f32]) -> Result<(), ModelError> {
        self.staging.clear();
        self.staging.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        self.stats.borrow_mut().copies_in += 1;
        self.dev.upload(buffer, &self.staging).map_err(failed)
    }

    /// `count` vectors on the device holding `values`. Waits for the device first.
    fn send(&mut self, values: &[f32], count: usize) -> Result<DeviceVec, ModelError> {
        let v = self.vecs(count, values.len() / count)?;
        self.wait()?;
        self.copy_in(&v.0.buffer, values)?;
        Ok(v)
    }

    /// Waits for the device and copies a vector's floats to the host.
    fn fetch(&mut self, v: &DeviceVec) -> Result<Vec<f32>, ModelError> {
        self.wait()?;
        self.staging.clear();
        self.staging.resize(v.len() * 4, 0);
        self.stats.borrow_mut().copies_out += 1;
        self.dev.download(&v.0.buffer, &mut self.staging).map_err(failed)?;
        Ok(self.staging.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
    }

    /// The device copy of a weight matrix, made on first use. A slice is recognised by
    /// where it starts, so the same matrix must always be passed with the same length.
    fn weight(&mut self, bytes: &[u8]) -> Result<Buffer, ModelError> {
        let key = bytes.as_ptr() as usize;
        if let Some(&buffer) = self.weights.get(&key) {
            if buffer.bytes != bytes.len() {
                return Err(ModelError::Device(format!(
                    "a weight slice of {} bytes was first used with {} bytes",
                    bytes.len(),
                    buffer.bytes
                )));
            }
            return Ok(buffer);
        }
        // A fresh buffer that no kernel has been given: safe to fill without waiting.
        let buffer = self.dev.alloc(bytes.len()).map_err(failed)?;
        self.dev.upload(&buffer, bytes).map_err(failed)?;
        self.weights.insert(key, buffer);
        self.weight_bytes += bytes.len();
        Ok(buffer)
    }

    /// Several weight matrices with the same number of columns, one after another in one
    /// device buffer, made on first use and recognised by where the first one starts. One
    /// product with the stacked matrix gives all their products at once.
    fn stacked(&mut self, parts: &[&[u8]], cols: usize) -> Result<Buffer, ModelError> {
        // Each part is whole rows of `cols` BF16 values.
        if parts.is_empty() || cols == 0 || parts.iter().any(|p| p.is_empty() || !p.len().is_multiple_of(cols * 2)) {
            return Err(ModelError::Device(format!(
                "{} stacked matrices of {:?} bytes, which are not all whole rows of {cols}",
                parts.len(),
                parts.iter().map(|p| p.len()).collect::<Vec<_>>()
            )));
        }
        let key = parts[0].as_ptr() as usize;
        let bytes: usize = parts.iter().map(|p| p.len()).sum();
        if let Some(&buffer) = self.weights.get(&key) {
            if buffer.bytes != bytes {
                return Err(ModelError::Device(format!(
                    "stacked weights of {bytes} bytes were first used with {} bytes",
                    buffer.bytes
                )));
            }
            return Ok(buffer);
        }
        let joined: Vec<u8> = parts.iter().flat_map(|p| p.iter().copied()).collect();
        // A fresh buffer that no kernel has been given: safe to fill without waiting.
        let buffer = self.dev.alloc(bytes).map_err(failed)?;
        self.dev.upload(&buffer, &joined).map_err(failed)?;
        self.weights.insert(key, buffer);
        self.weight_bytes += bytes;
        Ok(buffer)
    }

    /// The device copy of a small float parameter of the model, made on first use.
    fn param(&mut self, values: &[f32]) -> Result<Buffer, ModelError> {
        let key = values.as_ptr() as usize;
        if let Some(&buffer) = self.params.get(&key) {
            if buffer.bytes != values.len() * 4 {
                return Err(ModelError::Device(format!(
                    "a parameter of {} floats was first used with {} bytes",
                    values.len(),
                    buffer.bytes
                )));
            }
            return Ok(buffer);
        }
        let buffer = self.dev.alloc(values.len() * 4).map_err(failed)?;
        self.copy_in(&buffer, values)?;
        self.params.insert(key, buffer);
        Ok(buffer)
    }

    /// `out = x / sqrt(mean(x^2) + eps)` for a whole vector, by one block of 256 threads.
    fn rmsnorm_plain(&mut self, x: Floats, out: Floats, eps: f32) -> Result<(), ModelError> {
        let n = x.len;
        let ones = match self.ones {
            Some(b) if b.bytes >= n * 4 => b,
            _ => {
                // A fresh buffer that no kernel has been given. The old one, if any, stays
                // allocated: a kernel not yet run may still read it.
                let b = self.dev.alloc((n * 4).next_power_of_two()).map_err(failed)?;
                self.copy_in(&b, &vec![1.0f32; b.bytes / 4])?;
                if let Some(old) = self.ones.replace(b) {
                    self.returned.borrow_mut().push(old);
                }
                b
            }
        };
        self.small.rmsnorm(x, Floats::first(&ones, n), out, eps).map_err(failed)
    }

    /// `w` (BF16, `rows` by `cols`) times each vector of `x`.
    fn bf16(&mut self, w: &[u8], rows: usize, cols: usize, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        if w.len() != rows * cols * 2 || x.width() != cols {
            return Err(ModelError::Device(format!(
                "a BF16 product of {rows} by {cols} with {} weight bytes and inputs of {}",
                w.len(),
                x.width()
            )));
        }
        let weights = self.weight(w)?;
        let y = self.vecs(x.count(), rows)?;
        self.matmat
            .bf16(Bf16Matrix { buffer: &weights, offset: 0, rows, cols }, &x.0.buffer, x.count(), &y.0.buffer, SEGS)
            .map_err(failed)?;
        Ok(y)
    }

    /// Several matrices of `cols` columns applied to the same input. They are stacked in one
    /// device buffer. For one position that is one product, whose result is cut into the
    /// parts. For a batch each matrix is its own product, so that each result holds the
    /// positions one after another, as the kernels that read it expect.
    fn products(&mut self, parts: &[(&[u8], usize)], cols: usize, x: &DeviceVec) -> Result<Cut, ModelError> {
        if parts.iter().any(|(w, rows)| w.len() != rows * cols * 2) || x.width() != cols {
            return Err(ModelError::Device(format!(
                "stacked matrices of {:?} bytes for an input of {}",
                parts.iter().map(|(w, _)| w.len()).collect::<Vec<_>>(),
                x.width()
            )));
        }
        let slices: Vec<&[u8]> = parts.iter().map(|(w, _)| *w).collect();
        let stacked = self.stacked(&slices, cols)?;
        let batch = x.count();
        if batch == 1 {
            let rows: usize = parts.iter().map(|(_, rows)| rows).sum();
            let all = self.vec(rows)?;
            self.matmat
                .bf16(Bf16Matrix { buffer: &stacked, offset: 0, rows, cols }, &x.0.buffer, 1, &all.0.buffer, SEGS)
                .map_err(failed)?;
            let mut at = 0;
            let mut cuts = Vec::new();
            for &(_, rows) in parts {
                cuts.push((0, at, rows));
                at += rows;
            }
            return Ok(Cut { vecs: vec![all], parts: cuts });
        }
        let (mut vecs, mut cuts, mut offset) = (Vec::new(), Vec::new(), 0);
        for (i, &(_, rows)) in parts.iter().enumerate() {
            let y = self.vecs(batch, rows)?;
            self.matmat
                .bf16(Bf16Matrix { buffer: &stacked, offset, rows, cols }, &x.0.buffer, batch, &y.0.buffer, SEGS)
                .map_err(failed)?;
            offset += rows * cols * 2;
            cuts.push((i, 0, batch * rows));
            vecs.push(y);
        }
        Ok(Cut { vecs, parts: cuts })
    }

    /// A buffer kept for the host's small lists, replaced by a larger one when needed.
    /// The caller has just waited for the device.
    fn list(slot: &mut Option<Buffer>, dev: &CudaDevice, bytes: usize) -> Result<Buffer, ModelError> {
        match *slot {
            Some(b) if b.bytes >= bytes => Ok(b),
            old => {
                if let Some(b) = old {
                    dev.free(b).map_err(failed)?;
                }
                let b = dev.alloc(bytes.next_power_of_two().max(1024)).map_err(failed)?;
                *slot = Some(b);
                Ok(b)
            }
        }
    }

    /// The chosen experts for each position of `input`: both matrix products of each, the
    /// activation between them, and the weighted sum. `chosen` holds, position after
    /// position, the same number of (expert, weight) pairs. The caller has just waited for
    /// the device (to read the router's scores), which is what makes the copy of the job
    /// lists safe.
    ///
    /// An expert chosen by several positions is one job: its matrix is read once for all of
    /// them.
    fn expert_layer(
        &mut self,
        cfg: &InklingConfig,
        layer: &Layer,
        chosen: &[(usize, f32)],
        input: &DeviceVec,
    ) -> Result<DeviceVec, ModelError> {
        let (first, second) = (&layer.first, &layer.second);
        let ((pairs2, h), (h_out, inner)) = (first.shape(), second.shape());
        let batch = input.count();
        let total = chosen.len();
        if total == 0 || !total.is_multiple_of(batch) || input.width() != h || h != h_out || pairs2 != 2 * inner {
            return Err(ModelError::Device(format!(
                "{total} experts for {batch} positions, of {pairs2} by {h} then {h_out} by {inner}, with inputs of {}",
                input.width()
            )));
        }
        let n = total / batch;
        let stored = |ops: &mut Self, m: &ExpertMatrices| -> Result<(Buffer, Buffer, BlockFormat), ModelError> {
            let format = match m.format() {
                ExpertFormat::Nvfp4 => BlockFormat::Nvfp4,
                ExpertFormat::Mxfp8 => BlockFormat::Mxfp8,
            };
            Ok((ops.weight(m.values())?, ops.weight(m.scales())?, format))
        };
        let (values1, scales1, format1) = stored(self, first)?;
        let (values2, scales2, format2) = stored(self, second)?;
        let dev = self.dev;
        let (both, act) = (self.vec(total * pairs2)?, self.vec(total * inner)?);
        let (outs, y) = (self.vec(total * h)?, self.vecs(batch, h)?);
        // Which slots (position times n, plus the place among that position's experts) want
        // each expert, experts in ascending order.
        let mut wanted: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (slot, &(expert, _)) in chosen.iter().enumerate() {
            wanted.entry(expert).or_default().push(slot);
        }
        // An expert few positions chose is a job for the kernels that take the inputs as
        // they are; one many chose is a job for the tensor cores, if its matrices suit them.
        let tiled = |ops: &mut Self, m: &ExpertMatrices, format: BlockFormat, rows: usize, cols: usize| {
            let key = m.scales().as_ptr() as usize;
            Tiles::takes(rows, cols) && *ops.exact.entry(key).or_insert_with(|| exact_in_16_bits(format, m.scales()))
        };
        let on_tiles =
            batch > MAX_BATCH && tiled(self, first, format1, pairs2, h) && tiled(self, second, format2, h, inner);
        let jobs = |m: &ExpertMatrices, vector: &dyn Fn(usize) -> usize| -> (Vec<Job>, Vec<Job>) {
            let (per_values, per_scales) = m.bytes_per_expert();
            let (mut plain, mut tiles) = (Vec::new(), Vec::new());
            for (&expert, slots) in &wanted {
                let (to, most) = if on_tiles && slots.len() >= TILE_FROM {
                    (&mut tiles, TILE_VECTORS)
                } else {
                    (&mut plain, JOB_VECTORS)
                };
                for group in slots.chunks(most) {
                    to.push(Job {
                        values: expert * per_values,
                        scales: expert * per_scales,
                        factor: m.factor(expert),
                        vectors: group.iter().map(|&slot| (vector(slot), slot)).collect(),
                    });
                }
            }
            (plain, tiles)
        };
        let m1 = BlockMatrices { format: format1, values: &values1, scales: &scales1, rows: pairs2, cols: h };
        let m2 = BlockMatrices { format: format2, values: &values2, scales: &scales2, rows: h, cols: inner };
        // An expert's first matrix reads the input of each position that chose it; its second
        // reads the activation in the same slot.
        let ((plain1, tiles1), (plain2, tiles2)) =
            (jobs(first, &|slot| (slot / n) * h), jobs(second, &|slot| slot * inner));
        let count = plain1.len();
        let (mut list1, mut list2) = (Vec::new(), Vec::new());
        if count > 0 {
            list1 = self.blockmat.encode(m1, &plain1, &input.0.buffer, &both.0.buffer, SEGS).map_err(failed)?;
            list2 = self.blockmat.encode(m2, &plain2, &act.0.buffer, &outs.0.buffer, SEGS).map_err(failed)?;
        }
        let mut wide: Option<(TileList, TileList, DeviceVec, DeviceVec)> = None;
        if !tiles1.is_empty() {
            self.stats.borrow_mut().tile_jobs += tiles1.len();
            let t1 = self.tiles.encode(m1, &tiles1, &input.0.buffer, &both.0.buffer).map_err(failed)?;
            let t2 = self.tiles.encode(m2, &tiles2, &act.0.buffer, &outs.0.buffer).map_err(failed)?;
            // Room for the inputs as 16-bit floats, two to the space of one float.
            let (packed1, packed2) =
                (self.vec(t1.packed_bytes().div_ceil(4))?, self.vec(t2.packed_bytes().div_ceil(4))?);
            wide = Some((t1, t2, packed1, packed2));
        }

        // Everything the host hands over for this step goes in one copy: the experts'
        // weights, padded to a whole number of 8-byte words, then the job lists.
        let weights_bytes = (total * 4).next_multiple_of(8);
        self.staging.clear();
        self.staging.extend(chosen.iter().flat_map(|&(_, w)| w.to_le_bytes()));
        self.staging.resize(weights_bytes, 0);
        self.staging.extend_from_slice(&list1);
        self.staging.extend_from_slice(&list2);
        let tiles_at = self.staging.len();
        if let Some((t1, t2, _, _)) = &wide {
            self.staging.extend_from_slice(t1.bytes());
            self.staging.extend_from_slice(t2.bytes());
        }
        let route = Self::list(&mut self.route, dev, self.staging.len())?;
        self.stats.borrow_mut().copies_in += 1;
        dev.upload(&route, &self.staging).map_err(failed)?;
        let (at1, at2) = (route.handle + weights_bytes as u64, route.handle + (weights_bytes + list1.len()) as u64);

        // SAFETY (all four): each list is the one `encode` returned for the same matrices
        // and buffers, copied unchanged into `route`, which is not written again before the
        // next wait for the device (the next copy into it follows the next layer's router
        // fetch). The packed inputs are fresh from the pool and given to nothing else.
        if count > 0 {
            unsafe { self.blockmat.start(m1, count, &input.0.buffer, &both.0.buffer, at1, SEGS) }.map_err(failed)?;
        }
        if let Some((t1, _, packed, _)) = &wide {
            let at = route.handle + tiles_at as u64;
            unsafe { self.tiles.start(m1, t1, &input.0.buffer, &both.0.buffer, at, &packed.0.buffer) }
                .map_err(failed)?;
        }
        self.expert_ops
            .capped_gate_pairs(&both.0.buffer, &act.0.buffer, total * inner, cfg.gate_cap, cfg.up_cap)
            .map_err(failed)?;
        if count > 0 {
            unsafe { self.blockmat.start(m2, count, &act.0.buffer, &outs.0.buffer, at2, SEGS) }.map_err(failed)?;
        }
        if let Some((t1, t2, _, packed)) = &wide {
            let at = route.handle + (tiles_at + t1.bytes().len()) as u64;
            unsafe { self.tiles.start(m2, t2, &act.0.buffer, &outs.0.buffer, at, &packed.0.buffer) }.map_err(failed)?;
        }
        self.expert_ops.weighted_sum(&outs.0.buffer, &route, &y.0.buffer, n, h, batch).map_err(failed)?;
        Ok(y)
    }

    /// One of a layer's short convolutions over a sublayer's recent outputs.
    fn conv(&mut self, taps: &[f32], ring: &Buffer, pos: usize, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        let (channels, batch) = (x.width(), x.count());
        if taps.is_empty() || !taps.len().is_multiple_of(channels) {
            return Err(ModelError::Device(format!("{} convolution taps for {channels} channels", taps.len())));
        }
        let n = taps.len() / channels;
        let taps = self.param(taps)?;
        let out = self.vecs(batch, channels)?;
        let ring = Floats::first(ring, ring_slots(n) * channels);
        self.attention
            .sconv_fixed(x.all(), ring, Floats::first(&taps, n * channels), out.all(), n, pos, batch)
            .map_err(failed)?;
        if batch > 1 {
            self.attention.ring_store(x.all(), ring, n, pos, batch).map_err(failed)?;
        }
        Ok(out)
    }

    /// A batch's keys or values before the per-head step: project, then convolve over the
    /// last few tokens, into `out`.
    #[allow(clippy::too_many_arguments)]
    fn project_kv(
        &mut self,
        cfg: &InklingConfig,
        matrix: &[u8],
        conv: &KvConv,
        ring: &Buffer,
        pos: usize,
        input: &DeviceVec,
        out: Floats,
    ) -> Result<(), ModelError> {
        let width = cfg.kv_heads * cfg.head_dim;
        let (n, batch) = (cfg.conv_taps, input.count());
        let projected = self.bf16(matrix, width, cfg.hidden, input)?;
        let ring = Floats::first(ring, ring_slots(n) * width);
        match conv {
            KvConv::Fixed { taps } => {
                let taps = self.param(taps)?;
                self.attention.sconv_fixed(projected.all(), ring, Floats::first(&taps, n * width), out, n, pos, batch)
            }
            KvConv::Dynamic { fixed_taps, token_proj } => {
                let token_taps = self.bf16(token_proj, cfg.kv_heads * n, cfg.hidden, input)?;
                let fixed = self.param(fixed_taps)?;
                self.attention.sconv_dynamic(
                    projected.all(),
                    ring,
                    Floats::first(&fixed, n * width),
                    token_taps.all(),
                    out,
                    n,
                    cfg.kv_heads,
                    pos,
                    batch,
                )
            }
        }
        .map_err(failed)?;
        if batch > 1 {
            self.attention.ring_store(projected.all(), ring, n, pos, batch).map_err(failed)?;
        }
        Ok(())
    }
}

impl DevicePass {
    /// Says where the batch that the convolutions are about to be given starts. The
    /// attention step sets this for its own batch; something that gives the convolutions
    /// another batch than attention had last (see `wide`) sets it before each.
    pub(crate) fn starts_at(&mut self, pos: usize) {
        self.pos = pos;
    }
}

impl CudaOps<'_> {
    /// Adds to `chosen` the experts each position of `x` chooses, with their weights. The
    /// router's scores for every position come back to the host in one copy, and the
    /// experts are chosen there, position by position. Leaves the device waited for.
    /// Starts a batch's router and returns its scores, still on the device.
    fn router_scores(&mut self, cfg: &InklingConfig, layer: &Layer, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        self.bf16(layer.router, cfg.experts, cfg.hidden, x)
    }

    /// Reads a batch's router scores back (which waits for the device) and adds each
    /// position's experts and their weights to `chosen`.
    fn choose_experts(
        &mut self,
        cfg: &InklingConfig,
        layer: &Layer,
        scores: &DeviceVec,
        chosen: &mut Vec<(usize, f32)>,
    ) -> Result<(), ModelError> {
        let scores = self.fetch(scores)?;
        for position in scores.chunks_exact(cfg.experts) {
            let mine = router::choose(position, &layer.router_bias, cfg.experts_per_token, cfg.route_scale);
            if mine.len() != cfg.experts_per_token.min(cfg.experts) {
                return Err(ModelError::Device("positions of a batch chose different numbers of experts".into()));
            }
            chosen.extend(mine);
        }
        Ok(())
    }

    /// Whether a sweep's attention can multiply its projections as one product for the whole
    /// sweep and attend it in one kernel: the hidden state it reads and a position's queries
    /// it writes must both be whole tiles of 16 columns, and a head and a relative-position
    /// vector must be no wider than that kernel takes. A sweep of 16 positions or fewer does
    /// not go there whatever its shape; that is the caller's rule, since generation is a part
    /// or less.
    pub(crate) fn wide_attention_takes(cfg: &InklingConfig) -> bool {
        Bf16Tiles::takes(cfg.hidden)
            && Bf16Tiles::takes(cfg.heads * cfg.head_dim)
            && cfg.head_dim <= FLASH_DIM
            && cfg.rel_dim <= FLASH_REL
    }

    /// The parts of a sweep side by side as one run of vectors of `width` floats, position
    /// after position, in order.
    fn joined(&mut self, parts: &[DeviceVec], width: usize) -> Result<DeviceVec, ModelError> {
        let total: usize = parts.iter().map(DeviceVec::count).sum();
        if total == 0 || parts.iter().any(|part| part.width() != width) {
            return Err(ModelError::Device(format!("{total} vectors of {width} floats in {} parts", parts.len())));
        }
        let all = self.vecs(total, width)?;
        let mut at = 0;
        for part in parts {
            self.small.copy(part.all(), all.part(at * width, part.len())).map_err(failed)?;
            at += part.count();
        }
        Ok(all)
    }

    /// Whether two runs of vectors are the same values. The same slot, not merely a buffer of
    /// the same size: the pool can hand a buffer it has back to another vector between calls.
    fn same_vecs(a: &[DeviceVec], b: &[DeviceVec]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| Rc::ptr_eq(&x.0, &y.0))
    }

    /// `all` cut into one run per part of `parts`, in order, with as many positions as that
    /// part has.
    fn parts_of(&mut self, all: &DeviceVec, parts: &[DeviceVec], width: usize) -> Result<Vec<DeviceVec>, ModelError> {
        let mut outs = Vec::with_capacity(parts.len());
        let mut at = 0;
        for part in parts {
            let out = self.vecs(part.count(), width)?;
            // The slice is `count` vectors of `width`, which is not `part.len()` when the
            // output's width differs from the part's.
            let len = part.count() * width;
            self.small.copy(all.part(at * width, len), out.all()).map_err(failed)?;
            at += part.count();
            outs.push(out);
        }
        Ok(outs)
    }

    /// The vectors of `x` packed as the tensor cores read them, and the shape they were packed
    /// for. The packing is of these vectors alone; it may serve several matrices, and its buffer
    /// may be packed again once the caller drops it, on the same stream, which is ordered after
    /// the kernels that read it.
    fn pack_for_tiles(&mut self, x: &DeviceVec) -> Result<PackedTiles, ModelError> {
        let (cols, n) = (x.width(), x.count());
        if !Bf16Tiles::takes(cols) {
            return Err(ModelError::Device(format!("a packing of {cols} columns")));
        }
        let run = self.vec(Bf16Tiles::packed_bytes(cols, n).div_ceil(4))?;
        self.bf16_tiles.pack(x.all(), cols, n, run.buffer()).map_err(failed)?;
        Ok(PackedTiles { run, cols, n })
    }

    /// Each of `matrices` (a device buffer, where the matrix starts in it, and its rows, the
    /// columns being the packing's) times each of the vectors `packed` holds, on the tensor
    /// cores.
    fn products_from_packed(
        &mut self,
        matrices: &[(Buffer, usize, usize)],
        packed: &PackedTiles,
    ) -> Result<Vec<DeviceVec>, ModelError> {
        let (cols, n) = (packed.cols, packed.n);
        if !Bf16Tiles::takes(cols) || matrices.is_empty() || matrices.iter().any(|&(_, _, rows)| rows == 0) {
            return Err(ModelError::Device(format!("a product of {cols} columns for {} matrices", matrices.len())));
        }
        let mut outs = Vec::with_capacity(matrices.len());
        for &(buffer, offset, rows) in matrices {
            let y = self.vecs(n, rows)?;
            let w = Bf16Matrix { buffer: &buffer, offset, rows, cols };
            self.bf16_tiles.product(w, packed.run.buffer(), n, y.all()).map_err(failed)?;
            outs.push(y);
        }
        Ok(outs)
    }

    /// Each of `matrices` times each of the vectors of `x`, on the tensor cores. `x` is packed
    /// once and the packing serves every matrix.
    fn tiled_products(
        &mut self,
        matrices: &[(Buffer, usize, usize)],
        x: &DeviceVec,
    ) -> Result<Vec<DeviceVec>, ModelError> {
        let packed = self.pack_for_tiles(x)?;
        self.products_from_packed(matrices, &packed)
    }

    /// The expert sublayer for several batches that follow one another, as one step: an
    /// expert that positions of different batches chose is read once for all of them.
    /// Gives what `experts` gives for each batch.
    pub(crate) fn experts_of_parts(
        &mut self,
        cfg: &InklingConfig,
        layer: &Layer,
        parts: &[DeviceVec],
    ) -> Result<Vec<DeviceVec>, ModelError> {
        if let [one] = parts {
            return Ok(vec![self.experts(cfg, layer, one)?]);
        }
        let h = cfg.hidden;
        let total: usize = parts.iter().map(DeviceVec::count).sum();
        if total == 0 || parts.iter().any(|part| part.width() != h) {
            return Err(ModelError::Device(format!("the experts of {} batches of unequal or no size", parts.len())));
        }
        // The inputs go side by side into one run of vectors, which the experts' jobs point
        // into. The routers are started for every part before any is read back: the first
        // read waits for them all, and the rest find the device idle.
        let all = self.joined(parts, h)?;
        let routed = parts.iter().map(|part| self.router_scores(cfg, layer, part)).collect::<Result<Vec<_>, _>>()?;
        let mut chosen = Vec::new();
        for scores in &routed {
            self.choose_experts(cfg, layer, scores, &mut chosen)?;
        }
        let y = self.expert_layer(cfg, layer, &chosen, &all)?;
        self.parts_of(&y, parts, h)
    }

    /// Attention for several batches that follow one another, as one step: the six
    /// projections and the output product are multiplied for the whole run of positions on
    /// the tensor cores, and so are the scores, the softmax and the weighted sums, in one
    /// kernel for the whole run; the per-head steps and the two short convolutions run once
    /// over it too.
    ///
    /// All of the sweep's rows can be stored before any of it attends: a pass built for a
    /// sweep (`new_pass_for_sweep`) keeps `window + MAX_SWEEP - 1` rows of a local layer when
    /// the fused kernel takes the model, so no row a query still sees is taken by a later
    /// position of the same sweep. (A model it refuses keeps a batch's rows instead, and this
    /// function is not called for one.)
    ///
    /// Gives what `attention` gives for each part, in order.
    pub(crate) fn attention_of_parts(
        &mut self,
        cfg: &InklingConfig,
        layer: &Layer,
        pass: &mut DevicePass,
        inputs: [&[DeviceVec]; 3],
        pos: usize,
    ) -> Result<Vec<DeviceVec>, ModelError> {
        let [q_parts, k_parts, v_parts] = inputs;
        let (h, d, heads, kv_heads) = (cfg.hidden, cfg.head_dim, cfg.heads, cfg.kv_heads);
        let (q_width, width) = (heads * d, kv_heads * d);
        let rel_width = heads * cfg.rel_dim;
        let total: usize = q_parts.iter().map(DeviceVec::count).sum();
        let same = |of: &[DeviceVec]| {
            of.len() == q_parts.len() && of.iter().zip(q_parts).all(|(a, b)| a.count() == b.count() && a.width() == h)
        };
        // The parts are a sweep's: `h` wide, at most `MAX_CONV_BATCH` positions in all, and
        // at most `MAX_BATCH` each (`wide.rs`'s caps and producers). A caller inside the
        // crate that gives parts of another width or more positions in all is refused here,
        // before the projections, not after them.
        if q_parts.len() < 2 || !same(k_parts) || !same(v_parts) || q_parts.iter().any(|p| p.width() != h) {
            return Err(ModelError::Device(format!(
                "wide attention over {} query parts of {h} floats, {} key and {} value",
                q_parts.len(),
                k_parts.len(),
                v_parts.len()
            )));
        }
        if !Self::wide_attention_takes(cfg) || total > MAX_CONV_BATCH {
            return Err(ModelError::Device(format!(
                "wide attention over {total} positions of {h} floats with {q_width} queries a position"
            )));
        }
        // Before anything is written: a position beyond what the pass has room for would
        // overwrite a row that is still visible.
        if pos >= pass.max_seq || total > pass.max_seq - pos {
            return Err(ModelError::Capacity(format!(
                "positions {pos} to {} are outside the history of {} positions",
                pos + total - 1,
                pass.max_seq
            )));
        }
        self.stats.borrow_mut().attn_tiles += total;

        // The four matrices the query input reads: the queries, the output gate, the
        // relative-position vectors and the sinks. They are stacked as `products` stacks
        // them, so that the weights map is keyed the same way for both paths, and one
        // packing of the input serves all four.
        let stacked = self.stacked(&[layer.wq, layer.out_gate, layer.wr, layer.sink], h)?;
        let q_in = self.joined(q_parts, h)?;
        let mut offset = 0;
        let mut sizes = Vec::with_capacity(4);
        for &rows in &[q_width, q_width, rel_width, heads] {
            sizes.push((stacked, offset, rows));
            offset += rows * h * 2;
        }
        // One packing of the query input serves the four matrices.
        let packed_q = self.pack_for_tiles(&q_in)?;
        let from_q = self.products_from_packed(&sizes, &packed_q)?;
        drop(q_in);

        // Queries: learned scale per element, length limit per head, and the late factor of
        // each position of the sweep.
        let late = if layer.local { Late::none() } else { Late { pos, floor: cfg.log_floor, alpha: cfg.log_alpha } };
        let q_scale = self.param(&layer.q_scale)?;
        self.attention
            .head_scale_clip(from_q[0].all(), Some(Floats::first(&q_scale, q_width)), heads, d, cfg.qk_clip, late)
            .map_err(failed)?;

        // Keys: the projection, the dynamic convolution's tap projection and the convolution
        // that mixes in the last few tokens, all for the whole run, then the length limit.
        // A local layer's keys and values are the query input: they read its packing. Each of
        // the two is checked on its own, and the query's packing goes back to the pool before a
        // layer that packs its own vectors, which would otherwise need a second one its size.
        let shares_k = Self::same_vecs(k_parts, q_parts);
        let shares_v = Self::same_vecs(v_parts, q_parts);
        let mut packed_q = Some(packed_q);
        if !shares_k && !shares_v {
            packed_q = None;
        }
        let packed_key = if shares_k { packed_q.as_ref() } else { None };
        let keys = self.key_or_value(cfg, pass, layer, true, k_parts, total, width, pos, packed_key)?;
        // Values: the same, normalized per head instead of limited.
        let packed_value = if shares_v { packed_q.as_ref() } else { None };
        let values = self.key_or_value(cfg, pass, layer, false, v_parts, total, width, pos, packed_value)?;
        drop(packed_q);

        // The relative-position vectors, scaled and limited per head, and the table.
        let rel_scale = self.param(&layer.rel_scale)?;
        self.attention
            .head_scale_clip(
                from_q[2].all(),
                Some(Floats::first(&rel_scale, rel_width)),
                heads,
                cfg.rel_dim,
                cfg.rel_clip,
                late,
            )
            .map_err(failed)?;
        let table = self.param(&layer.rel_table)?;

        // All of the sweep's rows into the history, then the whole sweep attends in one
        // kernel, then the whole sweep is gated. The pass has room for it: see the doc above.
        let (keys_all, values_all) =
            (Floats::first(&pass.keys, pass.cap * width), Floats::first(&pass.values, pass.cap * width));
        self.attention.store_rows(keys.all(), keys_all, width, pass.cap, pos, total).map_err(failed)?;
        self.attention.store_rows(values.all(), values_all, width, pass.cap, pos, total).map_err(failed)?;
        // The two FP16 pieces of the same rows, once for the sweep: the fused kernel streams
        // them rather than converting each block's keys and values again.
        let pieces = pass.pieces.as_ref().ok_or_else(|| {
            ModelError::Device("a sweep's attention needs the two-piece rows the wide pass keeps".into())
        })?;
        let stride = pieces.stride;
        let shorts = pass.cap * kv_heads * stride;
        let (k_hi, k_lo, v_hi, v_lo) = (
            Shorts::first(&pieces.k_hi, shorts),
            Shorts::first(&pieces.k_lo, shorts),
            Shorts::first(&pieces.v_hi, shorts),
            Shorts::first(&pieces.v_lo, shorts),
        );
        self.attention.split_rows(keys.all(), k_hi, k_lo, d, kv_heads, stride, pass.cap, pos, total).map_err(failed)?;
        self.attention
            .split_rows(values.all(), v_hi, v_lo, d, kv_heads, stride, pass.cap, pos, total)
            .map_err(failed)?;
        let attended = self.vecs(total, q_width)?;
        self.attention
            .attend_tiles(
                Heads { heads, kv_heads, dim: d },
                from_q[0].all(),
                History {
                    keys: keys_all,
                    values: values_all,
                    cap: pass.cap,
                    pieces: Some(Pieces { k_hi, k_lo, v_hi, v_lo, stride }),
                },
                Relative {
                    rel: from_q[2].all(),
                    table: Floats::first(&table, cfg.rel_dim * layer.reach),
                    rel_dim: cfg.rel_dim,
                    reach: layer.reach,
                },
                from_q[3].all(),
                attended.all(),
                pos,
                pass.window,
                total,
            )
            .map_err(failed)?;
        self.stats.borrow_mut().attn_score_tiles += total;
        self.stats.borrow_mut().attn_value_tiles += total;
        self.stats.borrow_mut().attn_tiled_calls = self.attention.tiled_calls();
        // The output is gated element by element by a function of the query input.
        self.attention.sigmoid_mul(attended.all(), from_q[1].all()).map_err(failed)?;

        // One product for the whole run, then back into the parts.
        let wo = self.weight(layer.wo)?;
        let out = self.tiled_products(&[(wo, 0, h)], &attended)?;
        let out = self.parts_of(&out[0], q_parts, h)?;
        pass.pos = pos;
        Ok(out)
    }

    /// A sweep's keys or values: the projection and the dynamic tap projection for the whole
    /// run on the tensor cores, the convolution over the last few tokens, and then the
    /// per-head step (`keys` limits each head's length, values normalize them). The inputs are
    /// the parts joined and packed, or `already_packed` when the caller has packed these very
    /// vectors for another matrix. The ring is stored once for the run; it ends holding what
    /// part after part leaves it.
    #[allow(clippy::too_many_arguments)]
    fn key_or_value(
        &mut self,
        cfg: &InklingConfig,
        pass: &mut DevicePass,
        layer: &Layer,
        keys: bool,
        parts: &[DeviceVec],
        total: usize,
        width: usize,
        pos: usize,
        already_packed: Option<&PackedTiles>,
    ) -> Result<DeviceVec, ModelError> {
        let (h, d, kv_heads) = (cfg.hidden, cfg.head_dim, cfg.kv_heads);
        let n = cfg.conv_taps;
        let mut packed_here = None;
        let packed: &PackedTiles = match already_packed {
            Some(packed) => {
                // The packing has to be of these very parts, at the hidden width: the matrices
                // below declare the packing's columns, so a narrower one would read short rows.
                if packed.cols != h || packed.n != total {
                    return Err(ModelError::Device(format!(
                        "a packing of {} columns for {} positions given to {h} columns for {total}",
                        packed.cols, packed.n
                    )));
                }
                packed
            }
            None => {
                let input = self.joined(parts, h)?;
                packed_here = Some(self.pack_for_tiles(&input)?);
                drop(input);
                packed_here.as_ref().expect("packed above")
            }
        };
        let (conv, matrix, ring) =
            if keys { (&layer.k_conv, layer.wk, &pass.k_ring) } else { (&layer.v_conv, layer.wv, &pass.v_ring) };
        let mut sizes = vec![(self.weight(matrix)?, 0, width)];
        if let KvConv::Dynamic { token_proj, .. } = conv {
            sizes.push((self.weight(token_proj)?, 0, kv_heads * n));
        }
        let projected = self.products_from_packed(&sizes, packed)?;
        drop(packed_here);
        let ring = Floats::first(ring, ring_slots(n) * width);
        let out = self.vecs(total, width)?;
        match conv {
            KvConv::Fixed { taps } => {
                let taps = self.param(taps)?;
                self.attention
                    .sconv_fixed(projected[0].all(), ring, Floats::first(&taps, n * width), out.all(), n, pos, total)
                    .map_err(failed)?;
            }
            KvConv::Dynamic { fixed_taps, .. } => {
                let fixed = self.param(fixed_taps)?;
                self.attention
                    .sconv_dynamic(
                        projected[0].all(),
                        ring,
                        Floats::first(&fixed, n * width),
                        projected[1].all(),
                        out.all(),
                        n,
                        kv_heads,
                        pos,
                        total,
                    )
                    .map_err(failed)?;
            }
        }
        self.attention.ring_store(projected[0].all(), ring, n, pos, total).map_err(failed)?;
        if keys {
            self.attention.head_scale_clip(out.all(), None, kv_heads, d, cfg.qk_clip, Late::none()).map_err(failed)?;
            Ok(out)
        } else {
            let normalized = self.vecs(total, width)?;
            self.attention
                .head_rmsnorm_plain(out.all(), normalized.all(), total * kv_heads, d, cfg.eps)
                .map_err(failed)?;
            Ok(normalized)
        }
    }

    /// A blend of more candidates than one launch takes, step by step: normalize them into
    /// one buffer, score them for each query, weigh and add them, normalize the result.
    fn blend_in_steps(
        &mut self,
        blend: &DeviceBlend,
        queries: &[&[f32]],
        norms: &[Option<&[f32]>],
        eps: f32,
    ) -> Result<Vec<DeviceVec>, ModelError> {
        let (count, width, batch) = (blend.candidates.len(), blend.width, blend.batch);
        // Each position's candidates one after another, position after position.
        let data = self.vecs(batch, count * width)?;
        for b in 0..batch {
            for (j, candidate) in blend.candidates.iter().enumerate() {
                let out = data.part((b * count + j) * width, width);
                self.rmsnorm_plain(candidate.part(b * width, width), out, BLEND_EPS)?;
            }
        }
        let mut outs = Vec::with_capacity(queries.len());
        for (query, norm) in queries.iter().zip(norms) {
            let query = self.param(query)?;
            let scores = self.vec(batch * count)?;
            for b in 0..batch {
                self.small
                    .blend_scores(
                        Floats::first(&query, width),
                        data.part(b * count * width, count * width),
                        scores.part(b * count, count),
                        count,
                        width,
                    )
                    .map_err(failed)?;
            }
            self.attention.softmax_runs(scores.all(), batch, count).map_err(failed)?;
            let mixed = self.vecs(batch, width)?;
            self.expert_ops
                .weighted_sum(&data.0.buffer, &scores.0.buffer, &mixed.0.buffer, count, width, batch)
                .map_err(failed)?;
            outs.push(match norm {
                Some(weights) => {
                    let weights = self.param(weights)?;
                    let out = self.vecs(batch, width)?;
                    self.small.rmsnorm(mixed.all(), Floats::first(&weights, width), out.all(), eps).map_err(failed)?;
                    out
                }
                None => mixed,
            });
        }
        Ok(outs)
    }
}

impl CudaOps<'_> {
    /// A pass whose local layers keep `window + extra - 1` rows: as many more than the
    /// window as the widest batch that will attend in one call needs, since the first token
    /// of a batch still sees tokens whose rows, with only `window` of them, the batch's later
    /// tokens would take. A layer that sees everything keeps one row per position.
    fn new_pass_holding(
        &mut self,
        cfg: &InklingConfig,
        local: bool,
        max_seq: usize,
        extra: usize,
        pieces: bool,
    ) -> Result<DevicePass, ModelError> {
        let (h, width, recent) = (cfg.hidden, cfg.kv_heads * cfg.head_dim, ring_slots(cfg.conv_taps));
        let window = local.then_some(cfg.window);
        let cap = window.map_or(max_seq, |w| (w + extra - 1).min(max_seq));
        let alloc = |floats: usize| self.dev.alloc(floats.max(1) * 4).map_err(failed);
        let alloc_short = |shorts: usize| self.dev.alloc((shorts.max(1)) * 2).map_err(failed);
        let stride = piece_stride(cfg.head_dim);
        let shorts = cap * cfg.kv_heads * stride;
        let pieces = if pieces {
            Some(PassPieces {
                k_hi: alloc_short(shorts)?,
                k_lo: alloc_short(shorts)?,
                v_hi: alloc_short(shorts)?,
                v_lo: alloc_short(shorts)?,
                stride,
            })
        } else {
            None
        };
        Ok(DevicePass {
            keys: alloc(cap * width)?,
            values: alloc(cap * width)?,
            cap,
            window,
            k_ring: alloc(recent * width)?,
            v_ring: alloc(recent * width)?,
            attn_ring: alloc(recent * h)?,
            expert_ring: alloc(recent * h)?,
            pieces,
            pos: 0,
            max_seq,
            returned: self.returned.clone(),
        })
    }

    /// A pass for a sweep of up to `max_sweep` positions: a local layer keeps the rows of the
    /// window plus `max_sweep - 1` more, so that all of a sweep's rows can be stored before
    /// any of it attends, and the pass keeps the two-piece copy of its rows that the fused
    /// kernel streams. A model the fused kernel refuses never streams them: its sweeps attend
    /// a batch at a time, so its pass keeps a batch's room and none of the pieces.
    /// `new_pass` is this with `MAX_BATCH`, for the callers that attend sixteen positions or
    /// fewer at a time.
    pub(crate) fn new_pass_for_sweep(
        &mut self,
        cfg: &InklingConfig,
        local: bool,
        max_seq: usize,
        max_sweep: usize,
    ) -> Result<DevicePass, ModelError> {
        let fused = Self::wide_attention_takes(cfg);
        let extra = if fused { max_sweep } else { MAX_BATCH };
        self.new_pass_holding(cfg, local, max_seq, extra, fused)
    }
}

impl<'m> Ops for CudaOps<'m> {
    type V = DeviceVec;
    type Blend = DeviceBlend;
    type Pass = DevicePass;

    fn new_pass(&mut self, cfg: &InklingConfig, local: bool, max_seq: usize) -> Result<DevicePass, ModelError> {
        self.new_pass_holding(cfg, local, max_seq, MAX_BATCH, false)
    }

    fn reset_pass(&mut self, pass: &mut DevicePass) -> Result<(), ModelError> {
        // Nothing on the device needs clearing: the kernels are told the position, and never
        // read a token from before the start of the sequence.
        pass.pos = 0;
        Ok(())
    }

    fn undo(&mut self, pass: &mut DevicePass, undone: usize) -> Result<(), ModelError> {
        if undone >= MAX_BATCH {
            return Err(ModelError::Capacity(format!("{undone} tokens cannot be undone; at most {}", MAX_BATCH - 1)));
        }
        // Nothing on the device needs changing. The undone tokens are of the last batch, at
        // most MAX_BATCH - 1 = 15 of them, and what they wrote is never read again before it
        // is written again. The sizes this rests on are set from MAX_BATCH in `new_pass` and
        // `ring_slots` and must move with it: a history with a window has
        // `window + MAX_BATCH - 1` rows, and the last token of a batch takes the row of the
        // token `window + 15` before it, at least `window` before the batch's first, where a
        // token after the first sees back `window - 1`; a ring has `taps - 1 + MAX_BATCH`
        // slots, and the last token of a batch takes the slot of the token `taps + 15`
        // before it, at least `taps` before the batch's first, where a convolution after
        // the first reads back `taps - 1`.
        // - their rows of the histories are beyond every later token's view until those
        //   positions are fed again, which writes them first; and the rows they took over,
        //   in a history with a window, belonged to tokens at least `window` positions
        //   before the batch's first token, which no token after it can see;
        // - their slots of the convolutions' rings likewise, and the slots they took over
        //   held tokens further before the batch's first token than a convolution looks
        //   back (a ring has a batch more slots than a convolution reads).
        let _ = pass;
        Ok(())
    }

    fn count(&self, x: &DeviceVec) -> usize {
        x.count()
    }

    fn row(&mut self, x: &DeviceVec, index: usize) -> Result<DeviceVec, ModelError> {
        let (count, width) = (x.count(), x.width());
        if index >= count {
            return Err(ModelError::Capacity(format!("position {index} of a batch of {count}")));
        }
        if count == 1 {
            return Ok(x.clone());
        }
        let out = self.vec(width)?;
        self.small.copy(x.part(index * width, width), out.all()).map_err(failed)?;
        Ok(out)
    }

    fn embed(
        &mut self,
        cfg: &InklingConfig,
        table: &[u8],
        norm: &[f32],
        tokens: &[u32],
    ) -> Result<DeviceVec, ModelError> {
        // Refused here, where a batch enters the forward pass, before anything is computed.
        if tokens.is_empty() || tokens.len() > MAX_BATCH {
            return Err(ModelError::Capacity(format!(
                "a batch of {} tokens: the device operations take 1 to {MAX_BATCH} positions at a time",
                tokens.len()
            )));
        }
        // One row of the table per token, normalized on the host: 2,304 floats each.
        let h = cfg.hidden;
        let mut x = vec![0.0f32; tokens.len() * h];
        for (&token, out) in tokens.iter().zip(x.chunks_exact_mut(h)) {
            let row = &table[token as usize * h * 2..(token as usize + 1) * h * 2];
            let raw: Vec<f32> = row.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect();
            cpu::rmsnorm(&raw, norm, cfg.eps, out);
        }
        self.send(&x, tokens.len())
    }

    fn normalize(&mut self, candidates: &[&DeviceVec]) -> Result<DeviceBlend, ModelError> {
        let count = candidates.len();
        let (width, batch) = candidates.first().map_or((0, 0), |c| (c.width(), c.count()));
        if count == 0 || candidates.iter().any(|c| c.width() != width || c.count() != batch) {
            return Err(ModelError::Device(format!("a blend of {count} candidates of unequal or no size")));
        }
        // Nothing is started here: each blend normalizes the candidates as it reads them.
        Ok(DeviceBlend { candidates: candidates.iter().map(|c| (*c).clone()).collect(), width, batch })
    }

    fn mix(&mut self, blend: &DeviceBlend, query: &[f32]) -> Result<DeviceVec, ModelError> {
        let mut one = self.mix_many(blend, &[query], &[None], 0.0)?;
        one.pop().ok_or_else(|| ModelError::Device("a blend returned nothing".into()))
    }

    fn mix_many(
        &mut self,
        blend: &DeviceBlend,
        queries: &[&[f32]],
        norms: &[Option<&[f32]>],
        eps: f32,
    ) -> Result<Vec<DeviceVec>, ModelError> {
        let (count, width, batch) = (blend.candidates.len(), blend.width, blend.batch);
        if queries.len() != norms.len() {
            return Err(ModelError::Capacity(format!("{} queries with {} norms", queries.len(), norms.len())));
        }
        if count > BLEND_MAX {
            return self.blend_in_steps(blend, queries, norms, eps);
        }
        let mut outs = Vec::with_capacity(queries.len());
        for (some_queries, some_norms) in queries.chunks(BLEND_QUERIES).zip(norms.chunks(BLEND_QUERIES)) {
            let mut query_buffers = Vec::with_capacity(some_queries.len());
            let mut norm_buffers = Vec::with_capacity(some_queries.len());
            for (query, norm) in some_queries.iter().zip(some_norms) {
                query_buffers.push(self.param(query)?);
                norm_buffers.push(match norm {
                    Some(weights) => Some(self.param(weights)?),
                    None => None,
                });
            }
            let mine: Vec<DeviceVec> =
                (0..some_queries.len()).map(|_| self.vecs(batch, width)).collect::<Result<_, _>>()?;
            let candidates: Vec<Floats> = blend.candidates.iter().map(|c| c.all()).collect();
            let query_runs: Vec<Floats> = query_buffers.iter().map(|b| Floats::first(b, width)).collect();
            let norm_runs: Vec<Option<Floats>> =
                norm_buffers.iter().map(|b| b.as_ref().map(|b| Floats::first(b, width))).collect();
            let out_runs: Vec<Floats> = mine.iter().map(|v| v.all()).collect();
            self.small
                .blend_many(&candidates, &query_runs, &norm_runs, &out_runs, width, batch, BLEND_EPS, eps)
                .map_err(failed)?;
            outs.extend(mine);
        }
        Ok(outs)
    }

    fn merge(
        &mut self,
        cfg: &InklingConfig,
        gate: &Gate,
        x: &DeviceVec,
        message: &DeviceVec,
    ) -> Result<DeviceVec, ModelError> {
        let (h, batch) = (cfg.hidden, x.count());
        if x.width() != h || message.width() != h || message.count() != batch {
            return Err(ModelError::Device(format!(
                "a merge of {} by {} with {} by {}",
                batch,
                x.width(),
                message.count(),
                message.width()
            )));
        }
        // For each position: the token and its message, both normalized, as one vector.
        let both = self.vecs(batch, 2 * h)?;
        self.small.normalize_many(&[x.all(), message.all()], both.all(), cfg.eps, batch).map_err(failed)?;
        let inner = self.bf16(gate.down, cfg.gate_rank, 2 * h, &both)?;
        // Forget and gain are two matrices over the same small vector.
        let gates = self.products(&[(gate.forget, h), (gate.gain, h)], cfg.gate_rank, &inner)?;
        let out = self.vecs(batch, h)?;
        self.small.gate_merge(x.all(), message.all(), gates.part(0), gates.part(1), out.all()).map_err(failed)?;
        Ok(out)
    }

    fn rmsnorm(&mut self, x: &DeviceVec, weights: &[f32], eps: f32) -> Result<DeviceVec, ModelError> {
        let n = x.width();
        let weights = self.param(weights)?;
        let out = self.vecs(x.count(), n)?;
        self.small.rmsnorm(x.all(), Floats::first(&weights, n), out.all(), eps).map_err(failed)?;
        Ok(out)
    }

    fn attention(
        &mut self,
        cfg: &InklingConfig,
        layer: &Layer,
        pass: &mut DevicePass,
        inputs: [&DeviceVec; 3],
        pos: usize,
    ) -> Result<DeviceVec, ModelError> {
        let (h, d, heads, kv_heads) = (cfg.hidden, cfg.head_dim, cfg.heads, cfg.kv_heads);
        let (q_width, width) = (heads * d, kv_heads * d);
        let [q_in, k_in, v_in] = inputs;
        let batch = q_in.count();
        if k_in.count() != batch || v_in.count() != batch {
            return Err(ModelError::Device(format!(
                "attention inputs of {batch}, {} and {} positions",
                k_in.count(),
                v_in.count()
            )));
        }
        // Before anything is written: a position beyond what the pass has room for would
        // overwrite a row that is still visible.
        if pos >= pass.max_seq || batch > pass.max_seq - pos {
            return Err(ModelError::Capacity(format!(
                "positions {pos} to {} are outside the history of {} positions",
                pos + batch - 1,
                pass.max_seq
            )));
        }
        // Global layers sharpen queries and relative-position vectors late in long contexts.
        let late = if layer.local { Late::none() } else { Late { pos, floor: cfg.log_floor, alpha: cfg.log_alpha } };

        // Four matrices read the query input: the queries, the output gate, the
        // relative-position vectors and the sinks.
        let rel_width = heads * cfg.rel_dim;
        let sizes = [(layer.wq, q_width), (layer.out_gate, q_width), (layer.wr, rel_width), (layer.sink, heads)];
        let from_q = self.products(&sizes, h, q_in)?;
        let (q, gate, rel, sinks) = (from_q.part(0), from_q.part(1), from_q.part(2), from_q.part(3));

        // Queries: learned scale per element, length limit per head.
        let q_scale = self.param(&layer.q_scale)?;
        self.attention
            .head_scale_clip(q, Some(Floats::first(&q_scale, q_width)), heads, d, cfg.qk_clip, late)
            .map_err(failed)?;

        // Keys: length limit per head. Values: normalized per head. Both go into the rows of
        // the history for these positions: directly when the rows are one run, by way of a
        // copy when they wrap around the end of the history.
        let first_row = pos % pass.cap;
        let wraps = first_row + batch > pass.cap;
        let keys_all = Floats::first(&pass.keys, pass.cap * width);
        let values_all = Floats::first(&pass.values, pass.cap * width);
        let rows_of = |buffer| Floats { buffer, at: first_row * width, len: batch * width };
        let aside = if wraps { Some((self.vecs(batch, width)?, self.vecs(batch, width)?)) } else { None };
        let (key_rows, value_rows) = match &aside {
            Some((k, v)) => (k.all(), v.all()),
            None => (rows_of(&pass.keys), rows_of(&pass.values)),
        };
        self.project_kv(cfg, layer.wk, &layer.k_conv, &pass.k_ring, pos, k_in, key_rows)?;
        self.attention.head_scale_clip(key_rows, None, kv_heads, d, cfg.qk_clip, Late::none()).map_err(failed)?;
        let unnormed = self.vecs(batch, width)?;
        self.project_kv(cfg, layer.wv, &layer.v_conv, &pass.v_ring, pos, v_in, unnormed.all())?;
        self.attention.head_rmsnorm_plain(unnormed.all(), value_rows, batch * kv_heads, d, cfg.eps).map_err(failed)?;
        if wraps {
            self.attention.store_rows(key_rows, keys_all, width, pass.cap, pos, batch).map_err(failed)?;
            self.attention.store_rows(value_rows, values_all, width, pass.cap, pos, batch).map_err(failed)?;
        }
        // A pass that keeps the two-piece copy of its rows gets them here too, where every
        // row is stored: the fused sweep after an ordinary batch reads rows this path wrote.
        if let Some(pieces) = pass.pieces.as_ref() {
            let stride = pieces.stride;
            let n = pass.cap * kv_heads * stride;
            let (k_hi, k_lo) = (Shorts::first(&pieces.k_hi, n), Shorts::first(&pieces.k_lo, n));
            let (v_hi, v_lo) = (Shorts::first(&pieces.v_hi, n), Shorts::first(&pieces.v_lo, n));
            self.attention
                .split_rows(key_rows, k_hi, k_lo, d, kv_heads, stride, pass.cap, pos, batch)
                .map_err(failed)?;
            self.attention
                .split_rows(value_rows, v_hi, v_lo, d, kv_heads, stride, pass.cap, pos, batch)
                .map_err(failed)?;
        }

        // Relative position: each head turns a small vector into a preference per distance.
        let rel_scale = self.param(&layer.rel_scale)?;
        self.attention
            .head_scale_clip(rel, Some(Floats::first(&rel_scale, rel_width)), heads, cfg.rel_dim, cfg.rel_clip, late)
            .map_err(failed)?;
        let table = self.param(&layer.rel_table)?;
        let scratch = heads * Attention::attend_scratch(pos, pass.window, batch);
        let (weights, attended) = (self.vec(scratch)?, self.vecs(batch, q_width)?);
        self.attention
            .attend(
                Heads { heads, kv_heads, dim: d },
                q,
                History { keys: keys_all, values: values_all, cap: pass.cap, pieces: None },
                Relative {
                    rel,
                    table: Floats::first(&table, cfg.rel_dim * layer.reach),
                    rel_dim: cfg.rel_dim,
                    reach: layer.reach,
                },
                sinks,
                weights.all(),
                attended.all(),
                pos,
                pass.window,
                batch,
            )
            .map_err(failed)?;
        let calls = self.attention.tiled_calls();
        self.stats.borrow_mut().attn_tiled_calls = calls;
        // The output is gated element by element, by a function of the query input.
        self.attention.sigmoid_mul(attended.all(), gate).map_err(failed)?;
        let out = self.bf16(layer.wo, h, q_width, &attended)?;
        pass.pos = pos;
        Ok(out)
    }

    fn attn_conv(&mut self, layer: &Layer, pass: &mut DevicePass, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        self.conv(&layer.attn_taps, &pass.attn_ring, pass.pos, x)
    }

    fn expert_conv(&mut self, layer: &Layer, pass: &mut DevicePass, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        self.conv(&layer.expert_taps, &pass.expert_ring, pass.pos, x)
    }

    fn add(&mut self, a: &DeviceVec, b: &DeviceVec) -> Result<DeviceVec, ModelError> {
        if a.len() != b.len() || a.count() != b.count() {
            return Err(ModelError::Device(format!("a sum of {} and {} floats", a.len(), b.len())));
        }
        let out = self.vecs(a.count(), a.width())?;
        self.small.add(a.all(), b.all(), out.all()).map_err(failed)?;
        Ok(out)
    }

    fn experts(&mut self, cfg: &InklingConfig, layer: &Layer, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        let scores = self.router_scores(cfg, layer, x)?;
        let mut chosen = Vec::new();
        self.choose_experts(cfg, layer, &scores, &mut chosen)?;
        self.expert_layer(cfg, layer, &chosen, x)
    }

    fn scores(&mut self, cfg: &InklingConfig, unembed: &[u8], x: &DeviceVec) -> Result<Vec<f32>, ModelError> {
        let h = cfg.hidden;
        // The output table is padded; only its first rows are tokens.
        let logits = self.bf16(&unembed[..cfg.vocab_out * h * 2], cfg.vocab_out, h, x)?;
        self.small.softcap(logits.all(), cfg.logit_cap).map_err(failed)?;
        self.fetch(&logits)
    }
}

impl Drop for CudaOps<'_> {
    fn drop(&mut self) {
        // What this object owns goes back to the device, after everything it started has
        // finished; a failure leaves it to the context's end. That includes the buffers of
        // passes already dropped. Vectors and passes still alive elsewhere keep theirs.
        let _ = self.dev.synchronize();
        let lists = [self.route, self.ones];
        let mut pooled: Vec<Buffer> = self.pool.borrow_mut().free.drain().flat_map(|(_, v)| v).collect();
        pooled.append(&mut self.returned.borrow_mut());
        for buffer in
            self.weights.values().chain(self.params.values()).copied().chain(lists.into_iter().flatten()).chain(pooled)
        {
            let _ = self.dev.free(buffer);
        }
    }
}

/// Per operation: its name, the time spent in it, and how often it ran.
pub type Spent = Rc<RefCell<Vec<(&'static str, std::time::Duration, usize)>>>;

/// `CudaOps` with a stopwatch: after every operation it waits for the device and adds the
/// time to that operation's total. The waiting makes a token slower, so this is for finding
/// out where the time goes, not for use.
pub struct TimedOps<'m> {
    inner: CudaOps<'m>,
    spent: Spent,
}

impl<'m> TimedOps<'m> {
    pub fn new(inner: CudaOps<'m>) -> Self {
        TimedOps { inner, spent: Rc::default() }
    }

    /// A handle on the totals: operation, time, how often.
    pub fn spent(&self) -> Spent {
        self.spent.clone()
    }

    fn timed<T>(
        &mut self,
        name: &'static str,
        op: impl FnOnce(&mut CudaOps<'m>) -> Result<T, ModelError>,
    ) -> Result<T, ModelError> {
        let started = std::time::Instant::now();
        let out = op(&mut self.inner)?;
        self.inner.wait()?;
        let elapsed = started.elapsed();
        let mut spent = self.spent.borrow_mut();
        match spent.iter_mut().find(|(n, _, _)| *n == name) {
            Some(entry) => {
                entry.1 += elapsed;
                entry.2 += 1;
            }
            None => spent.push((name, elapsed, 1)),
        }
        Ok(out)
    }
}

impl<'m> Ops for TimedOps<'m> {
    type V = DeviceVec;
    type Blend = DeviceBlend;
    type Pass = DevicePass;

    fn new_pass(&mut self, cfg: &InklingConfig, local: bool, max_seq: usize) -> Result<DevicePass, ModelError> {
        self.inner.new_pass(cfg, local, max_seq)
    }
    fn reset_pass(&mut self, pass: &mut DevicePass) -> Result<(), ModelError> {
        self.inner.reset_pass(pass)
    }
    fn undo(&mut self, pass: &mut DevicePass, undone: usize) -> Result<(), ModelError> {
        self.inner.undo(pass, undone)
    }
    fn count(&self, x: &DeviceVec) -> usize {
        self.inner.count(x)
    }
    fn row(&mut self, x: &DeviceVec, index: usize) -> Result<DeviceVec, ModelError> {
        self.inner.row(x, index)
    }
    fn embed(
        &mut self,
        cfg: &InklingConfig,
        table: &[u8],
        norm: &[f32],
        tokens: &[u32],
    ) -> Result<DeviceVec, ModelError> {
        self.timed("embedding", |o| o.embed(cfg, table, norm, tokens))
    }
    fn normalize(&mut self, candidates: &[&DeviceVec]) -> Result<DeviceBlend, ModelError> {
        self.timed("blend: normalize", |o| o.normalize(candidates))
    }
    fn mix(&mut self, blend: &DeviceBlend, query: &[f32]) -> Result<DeviceVec, ModelError> {
        self.timed("blend: mix", |o| o.mix(blend, query))
    }
    fn mix_many(
        &mut self,
        blend: &DeviceBlend,
        queries: &[&[f32]],
        norms: &[Option<&[f32]>],
        eps: f32,
    ) -> Result<Vec<DeviceVec>, ModelError> {
        self.timed("blend: mix", |o| o.mix_many(blend, queries, norms, eps))
    }
    fn merge(
        &mut self,
        cfg: &InklingConfig,
        gate: &Gate,
        x: &DeviceVec,
        message: &DeviceVec,
    ) -> Result<DeviceVec, ModelError> {
        self.timed("merge of messages", |o| o.merge(cfg, gate, x, message))
    }
    fn rmsnorm(&mut self, x: &DeviceVec, weights: &[f32], eps: f32) -> Result<DeviceVec, ModelError> {
        self.timed("normalization", |o| o.rmsnorm(x, weights, eps))
    }
    fn attention(
        &mut self,
        cfg: &InklingConfig,
        layer: &Layer,
        pass: &mut DevicePass,
        inputs: [&DeviceVec; 3],
        pos: usize,
    ) -> Result<DeviceVec, ModelError> {
        self.timed("attention", |o| o.attention(cfg, layer, pass, inputs, pos))
    }
    fn attn_conv(&mut self, layer: &Layer, pass: &mut DevicePass, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        self.timed("convolutions", |o| o.attn_conv(layer, pass, x))
    }
    fn expert_conv(&mut self, layer: &Layer, pass: &mut DevicePass, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        self.timed("convolutions", |o| o.expert_conv(layer, pass, x))
    }
    fn add(&mut self, a: &DeviceVec, b: &DeviceVec) -> Result<DeviceVec, ModelError> {
        self.timed("additions", |o| o.add(a, b))
    }
    fn experts(&mut self, cfg: &InklingConfig, layer: &Layer, x: &DeviceVec) -> Result<DeviceVec, ModelError> {
        self.timed("experts", |o| o.experts(cfg, layer, x))
    }
    fn scores(&mut self, cfg: &InklingConfig, unembed: &[u8], x: &DeviceVec) -> Result<Vec<f32>, ModelError> {
        self.timed("scores of the vocabulary", |o| o.scores(cfg, unembed, x))
    }
}

#[cfg(test)]
mod tests {
    use super::{CudaDevice, CudaOps, DeviceVec, InklingConfig, Module, Ops, PackedTiles, MAX_BATCH};
    use crate::wide::MAX_SWEEP;
    use dluth_model::inkling::{load_config, Layer};
    use std::path::Path;

    /// Twenty positions as the two batches the device takes them in, [16, 4].
    fn sweep(ops: &mut CudaOps, cfg: &InklingConfig) -> Vec<DeviceVec> {
        let table = vec![0u8; cfg.vocab * cfg.hidden * 2];
        let norm = vec![1.0f32; cfg.hidden];
        let tokens: Vec<u32> = (0..20).map(|p| (p * 37 + 11) % 256).collect();
        vec![
            ops.embed(cfg, &table, &norm, &tokens[..16]).unwrap(),
            ops.embed(cfg, &table, &norm, &tokens[16..]).unwrap(),
        ]
    }

    /// A sweep the projections refuse after the pass has been given it does not move the
    /// pass: the convolutions that follow read the position they would have read.
    #[test]
    fn a_failed_attention_leaves_the_device_pass_pos() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling");
        let cfg = load_config(&dir).unwrap();
        let dev = CudaDevice::open(0).expect("GPU");
        let module = Module::load_embedded(&dev).unwrap();
        let mut ops = CudaOps::new(&dev, &module).unwrap();
        let mut pass = ops.new_pass(&cfg, false, 64).unwrap();
        let parts = sweep(&mut ops, &cfg);
        // The empty layer holds no weights, so the projections refuse the sweep after it has
        // been taken.
        let failed = ops.attention_of_parts(&cfg, &Layer::empty(), &mut pass, [&parts, &parts, &parts], 20);
        assert!(failed.is_err(), "the empty layer was taken");
        assert_eq!(pass.pos, 0, "a failed attention moved the pass");
    }

    /// A batch the projections refuse after the pass has been given it does not move the
    /// pass either.
    #[test]
    fn a_failed_batch_attention_leaves_the_device_pass_pos() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling");
        let cfg = load_config(&dir).unwrap();
        let dev = CudaDevice::open(0).expect("GPU");
        let module = Module::load_embedded(&dev).unwrap();
        let mut ops = CudaOps::new(&dev, &module).unwrap();
        let mut pass = ops.new_pass(&cfg, false, 64).unwrap();
        let table = vec![0u8; cfg.vocab * cfg.hidden * 2];
        let norm = vec![1.0f32; cfg.hidden];
        let tokens: Vec<u32> = (0..2).map(|p| (p * 37 + 11) % 256).collect();
        let x = ops.embed(&cfg, &table, &norm, &tokens).unwrap();
        let failed = ops.attention(&cfg, &Layer::empty(), &mut pass, [&x, &x, &x], 20);
        assert!(failed.is_err(), "the empty layer was taken");
        assert_eq!(pass.pos, 0, "a failed attention moved the pass");
    }

    /// Which sweeps can have attention's projections as one product for the whole sweep: the
    /// hidden state and a position's queries must both be whole tiles of 16 columns. The test
    /// model's shapes qualify, the released model's do too, and a size moved off a tile does
    /// not.
    #[test]
    fn wide_attention_takes_whole_tiles_of_sixteen() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling");
        let mut cfg = load_config(&dir).unwrap();
        // The test model: 32 wide, four heads of 8.
        assert!(CudaOps::wide_attention_takes(&cfg));
        // The released model: 2,304 wide, 24 heads of 128.
        (cfg.hidden, cfg.heads, cfg.head_dim) = (2304, 24, 128);
        assert!(CudaOps::wide_attention_takes(&cfg));
        cfg.hidden = 40;
        assert!(!CudaOps::wide_attention_takes(&cfg), "40 columns is not a whole tile");
        cfg.hidden = 2304;
        (cfg.heads, cfg.head_dim) = (1, 8);
        assert!(!CudaOps::wide_attention_takes(&cfg), "8 queries per position is not a whole tile");
        // And the fused kernel's own two limits. Sixteen heads of 129 columns is a whole
        // tile of queries a position, so the head's width is the only thing that fails; the
        // relative-position vector is tested at a width one past the kernel's too.
        (cfg.heads, cfg.head_dim) = (16, 129);
        assert!((cfg.heads * cfg.head_dim).is_multiple_of(16), "the width alone would have been taken");
        assert!(!CudaOps::wide_attention_takes(&cfg), "a head of 129 columns is past the fused kernel's");
        (cfg.heads, cfg.head_dim) = (24, 128);
        cfg.rel_dim = 33;
        assert!(!CudaOps::wide_attention_takes(&cfg), "33 relative columns are past the fused kernel's");
        cfg.rel_dim = 32;
        assert!(CudaOps::wide_attention_takes(&cfg), "the released model and the kernel's widest fits");
    }

    /// A pass built for a sweep keeps the two-piece copy and the rows a whole sweep needs
    /// only where the fused kernel will stream them: a model it refuses attends a batch at a
    /// time, so its sweep pass keeps no pieces and no more rows than a batch needs.
    #[test]
    fn a_sweep_pass_keeps_pieces_only_where_the_fused_kernel_runs() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling");
        let mut cfg = load_config(&dir).unwrap();
        let dev = CudaDevice::open(0).expect("GPU");
        let module = Module::load_embedded(&dev).unwrap();
        let mut ops = CudaOps::new(&dev, &module).unwrap();
        assert!(CudaOps::wide_attention_takes(&cfg), "the test model is a fused one");
        let fused = ops.new_pass_for_sweep(&cfg, true, 4096, MAX_SWEEP).unwrap();
        assert!(fused.pieces.is_some(), "a fused model's sweep pass keeps no pieces");
        assert_eq!(fused.cap, cfg.window + MAX_SWEEP - 1, "a fused model's pass is short of a sweep's rows");
        // Off a whole tile of sixteen columns, `wide` keeps the sweep off the fused kernel.
        cfg.hidden = 40;
        assert!(!CudaOps::wide_attention_takes(&cfg));
        let narrow = ops.new_pass_for_sweep(&cfg, true, 4096, MAX_SWEEP).unwrap();
        assert!(narrow.pieces.is_none(), "a refused model's sweep pass keeps the pieces");
        assert_eq!(narrow.cap, cfg.window + MAX_BATCH - 1, "a refused model's pass keeps more rows than a batch");
    }

    /// A packing that is not of these parts, or not at the hidden width, is refused before any
    /// key or value matrix reads it. No caller in the crate can make one today; the check is
    /// what keeps a later one from multiplying short rows of `wk` or `wv`.
    #[test]
    fn a_packing_of_the_wrong_shape_is_refused_for_keys() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling");
        let cfg = load_config(&dir).unwrap();
        let dev = CudaDevice::open(0).expect("GPU");
        let module = Module::load_embedded(&dev).unwrap();
        let mut ops = CudaOps::new(&dev, &module).unwrap();
        let mut pass = ops.new_pass(&cfg, false, 64).unwrap();
        let parts = sweep(&mut ops, &cfg);
        let total: usize = parts.iter().map(DeviceVec::count).sum();
        let width = cfg.kv_heads * cfg.head_dim;
        // One packing of another width, and one of one position short: each refuses with its
        // own shape in the message, so a weight error from another check cannot stand in for it.
        let cases = [(cfg.hidden - 8, total), (cfg.hidden, total - 1)];
        for (cols, n) in cases {
            let packed = PackedTiles { run: ops.vec(64).unwrap(), cols, n };
            let refused =
                ops.key_or_value(&cfg, &mut pass, &Layer::empty(), true, &parts, total, width, 0, Some(&packed));
            let Err(e) = refused else {
                panic!("a packing of {cols} columns for {n} positions was taken");
            };
            let message = format!("{e:?}");
            assert!(message.contains(&format!("{cols} columns for {n} positions")), "{message}");
        }
    }
}

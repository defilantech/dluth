//! Disk-backed MXFP8 / BF16 Engram embedding table reader for DeepSeek-V4.1-Flash.
//!
//! On `DeepSeek-V4.1-Flash-1214`, the two Engram tables (`layers.1.engram.embed` in shard 47
//! and `layers.14.engram.embed` in shard 48) total 188.83 GiB (`F8_E4M3` `[rows, 256]` +
//! `F8_E8M0` `[rows, 8]`), while each decode step touches only 16 rows (~4.2 KiB) per layer.
//!
//! Mirroring `dluth-cuda`'s `ple_io.rs`, large tables are opened as plain files with
//! `POSIX_FADV_RANDOM` and read via positional `pread` (`FileExt::read_exact_at`), periodically
//! issuing `POSIX_FADV_DONTNEED` on Linux so the kernel page cache never steals unified memory
//! from the GB10 GPU allocations. Small fixtures below [`EngramOpts::mapped_below`] read from
//! memory instead.

use crate::deepseek_v41::config::{DeepseekV41Config, DeepseekV41WeightFormat};
use crate::error::ModelError;
use dluth_core::{bf16_to_f32, e4m3_to_f32, e8m0_to_f32};
use serde_json::Value;
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

const PREAD_POOL_THREADS: usize = 16;

type PreadTask = Box<dyn FnOnce() + Send>;

/// Persistent thread pool for concurrent NVMe positional `pread`s across Engram rows,
/// avoiding per-sweep OS thread spawn/teardown overhead.
struct PreadPool {
    queue: Arc<(Mutex<VecDeque<PreadTask>>, Condvar)>,
}

impl PreadPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<PreadPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let queue: Arc<(Mutex<VecDeque<PreadTask>>, Condvar)> =
                Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
            for _ in 0..PREAD_POOL_THREADS {
                let q = Arc::clone(&queue);
                std::thread::spawn(move || loop {
                    let task = {
                        let (lock, cv) = &*q;
                        let mut guard = lock.lock().expect("engram pread pool poisoned");
                        while guard.is_empty() {
                            guard = cv.wait(guard).expect("engram pread pool poisoned");
                        }
                        guard.pop_front()
                    };
                    if let Some(f) = task {
                        f();
                    }
                });
            }
            PreadPool { queue }
        })
    }

    fn execute(&self, task: PreadTask) {
        let (lock, cv) = &*self.queue;
        lock.lock().expect("engram pread pool poisoned").push_back(task);
        cv.notify_one();
    }
}

const INDEX_FILE: &str = "model.safetensors.index.json";
const SINGLE_FILE: &str = "model.safetensors";
const MAX_HEADER: u64 = 100 * 1024 * 1024;
const PAGE_BYTES: u64 = 4096;

#[cfg(target_os = "linux")]
mod fadvise {
    use std::fs::File;
    use std::os::unix::io::AsRawFd;

    const POSIX_FADV_RANDOM: i32 = 1;
    const POSIX_FADV_DONTNEED: i32 = 4;

    extern "C" {
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
    }

    pub fn set_random(file: &File) {
        // SAFETY: `file.as_raw_fd()` is an open read-only file descriptor; offset 0, len 0 applies
        // the advisory hint to the whole file and ignores errors on kernels without fadvise.
        unsafe {
            posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_RANDOM);
        }
    }

    pub fn drop_page_cache(file: &File) {
        // SAFETY: `file.as_raw_fd()` is an open read-only file descriptor; clean pages are evicted
        // best-effort to keep GB10 unified memory headroom available for device allocations.
        unsafe {
            posix_fadvise(file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED);
        }
    }
}

#[cfg(not(target_os = "linux"))]
mod fadvise {
    use std::fs::File;

    pub fn set_random(_file: &File) {}
    pub fn drop_page_cache(_file: &File) {}
}

/// How an Engram embedding table is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramMode {
    /// [`EngramOpts::mapped_below`] chooses between in-memory and positional `pread`.
    Auto,
    /// Positional `pread` with periodic `POSIX_FADV_DONTNEED` (~0 GiB resident RAM).
    Positional,
    /// Loaded once into a contiguous host byte buffer (for small fixtures).
    Resident,
}

/// Read policy for one Engram layer's table.
#[derive(Clone, Copy, Debug)]
pub struct EngramOpts {
    pub mode: EngramMode,
    /// Tables smaller than this threshold are kept resident in `Auto` mode.
    pub mapped_below: u64,
    /// Estimated faulted page bytes between `POSIX_FADV_DONTNEED` flushes.
    pub advise_every: u64,
}

impl Default for EngramOpts {
    fn default() -> Self {
        Self { mode: EngramMode::Auto, mapped_below: 64 << 20, advise_every: 512 << 20 }
    }
}

struct TensorLoc {
    file: PathBuf,
    dtype: String,
    shape: Vec<u64>,
    abs_start: u64,
    byte_len: u64,
}

fn validate_shard_name(path: &Path, name: &str, file: &str) -> Result<(), ModelError> {
    if file.is_empty() || file == "." || file == ".." || file.contains(['/', '\\']) {
        return Err(ModelError::Format(format!(
            "{}: {name}: shard file name {file:?} must be a plain file name",
            path.display()
        )));
    }
    Ok(())
}

fn resolve_shard(dir: &Path, tensor_name: &str) -> Result<PathBuf, ModelError> {
    let index_path = dir.join(INDEX_FILE);
    if !index_path.exists() {
        return Ok(dir.join(SINGLE_FILE));
    }
    let bytes = std::fs::read(&index_path).map_err(|e| ModelError::Io { path: index_path.clone(), source: e })?;
    let doc: Value =
        serde_json::from_slice(&bytes).map_err(|e| ModelError::Format(format!("{}: {e}", index_path.display())))?;
    let wm = doc["weight_map"]
        .as_object()
        .ok_or_else(|| ModelError::Format(format!("{}: missing weight_map object", index_path.display())))?;
    let file = wm
        .get(tensor_name)
        .and_then(Value::as_str)
        .ok_or_else(|| ModelError::MissingTensor(tensor_name.to_string()))?;
    validate_shard_name(&index_path, tensor_name, file)?;
    Ok(dir.join(file))
}

fn read_tensor_loc(path: &Path, tensor_name: &str) -> Result<TensorLoc, ModelError> {
    let file = File::open(path).map_err(|e| ModelError::Io { path: path.to_path_buf(), source: e })?;
    let file_len = file.metadata().map_err(|e| ModelError::Io { path: path.to_path_buf(), source: e })?.len();
    if file_len < 8 {
        return Err(ModelError::Format(format!("{}: truncated safetensors header", path.display())));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact_at(&mut len_buf, 0).map_err(|e| ModelError::Io { path: path.to_path_buf(), source: e })?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len == 0 || header_len > MAX_HEADER || header_len + 8 > file_len {
        return Err(ModelError::Format(format!("{}: invalid header length {header_len}", path.display())));
    }
    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact_at(&mut header_bytes, 8).map_err(|e| ModelError::Io { path: path.to_path_buf(), source: e })?;
    let doc: BTreeMap<String, Value> = serde_json::from_slice(&header_bytes)
        .map_err(|e| ModelError::Format(format!("{}: header JSON: {e}", path.display())))?;
    let entry = doc.get(tensor_name).ok_or_else(|| ModelError::MissingTensor(tensor_name.to_string()))?;
    let dtype =
        entry["dtype"].as_str().ok_or_else(|| ModelError::Format(format!("{tensor_name}: missing dtype")))?.to_string();
    let shape: Vec<u64> = entry["shape"]
        .as_array()
        .ok_or_else(|| ModelError::Format(format!("{tensor_name}: missing shape")))?
        .iter()
        .map(|v| v.as_u64().ok_or_else(|| ModelError::Format(format!("{tensor_name}: non-integer dim"))))
        .collect::<Result<_, _>>()?;
    let offs = entry["data_offsets"]
        .as_array()
        .ok_or_else(|| ModelError::Format(format!("{tensor_name}: missing data_offsets")))?;
    if offs.len() != 2 {
        return Err(ModelError::Format(format!("{tensor_name}: expected 2 data_offsets")));
    }
    let start = offs[0].as_u64().ok_or_else(|| ModelError::Format(format!("{tensor_name}: bad start offset")))?;
    let end = offs[1].as_u64().ok_or_else(|| ModelError::Format(format!("{tensor_name}: bad end offset")))?;
    let data_start = 8 + header_len;
    if end < start || data_start.checked_add(end).is_none_or(|abs_end| abs_end > file_len) {
        return Err(ModelError::Format(format!("{tensor_name}: data_offsets [{start}, {end}] out of file bounds")));
    }
    Ok(TensorLoc { file: path.to_path_buf(), dtype, shape, abs_start: data_start + start, byte_len: end - start })
}

enum Storage {
    PositionalMxfp8 {
        val_file: Arc<File>,
        val_start: u64,
        scale_file: Arc<File>,
        scale_start: u64,
        faulted_bytes: AtomicU64,
        advise_every: u64,
    },
    PositionalBf16 {
        val_file: File,
        val_start: u64,
        faulted_bytes: AtomicU64,
        advise_every: u64,
    },
    ResidentMxfp8 {
        values: Vec<u8>,
        scales: Vec<u8>,
    },
    ResidentBf16 {
        values: Vec<u8>,
    },
}

/// One Engram layer's embedding table (`layers.{layer_id}.engram.embed`), read on demand from
/// NVMe shards (or resident host memory for tiny fixtures).
pub struct EngramTable {
    num_embeddings: usize,
    head_dim: usize,
    storage: Storage,
}

impl EngramTable {
    /// Opens `layers.{layer_id}.engram.embed` from checkpoint directory `dir` without memory-mapping
    /// the shard into the process address space.
    pub fn open(dir: &Path, layer_id: usize, cfg: &DeepseekV41Config, opts: EngramOpts) -> Result<Self, ModelError> {
        let layer_idx = cfg
            .engram_layer_ids
            .iter()
            .position(|&id| id == layer_id)
            .ok_or_else(|| ModelError::Format(format!("layer {layer_id} is not an engram layer")))?;
        let rows = cfg.engram_num_embeddings[layer_idx];
        let dim = cfg.engram_head_dim;
        if rows == 0 || dim == 0 {
            return Err(ModelError::Format("engram table dimensions must be non-zero".into()));
        }
        let val_name = format!("layers.{layer_id}.engram.embed.weight");
        let val_shard = resolve_shard(dir, &val_name)?;
        let val_loc = read_tensor_loc(&val_shard, &val_name)?;
        if val_loc.shape != [rows as u64, dim as u64] {
            return Err(ModelError::Format(format!("{val_name}: shape {:?}, expected [{rows}, {dim}]", val_loc.shape)));
        }

        match cfg.weight_format {
            DeepseekV41WeightFormat::Fp8Mxfp4 => {
                if val_loc.dtype != "F8_E4M3" {
                    return Err(ModelError::Format(format!(
                        "{val_name}: dtype {:?}, expected \"F8_E4M3\"",
                        val_loc.dtype
                    )));
                }
                if !dim.is_multiple_of(32) {
                    return Err(ModelError::Format(format!("engram_head_dim {dim} not divisible by 32")));
                }
                let groups = dim / 32;
                let scale_name = format!("layers.{layer_id}.engram.embed.scale");
                let scale_shard = resolve_shard(dir, &scale_name)?;
                let scale_loc = read_tensor_loc(&scale_shard, &scale_name)?;
                if scale_loc.dtype != "F8_E8M0" || scale_loc.shape != [rows as u64, groups as u64] {
                    return Err(ModelError::Format(format!(
                        "{scale_name}: dtype {:?} shape {:?}, expected F8_E8M0 [{rows}, {groups}]",
                        scale_loc.dtype, scale_loc.shape
                    )));
                }
                let total_bytes = val_loc.byte_len + scale_loc.byte_len;
                let use_resident = match opts.mode {
                    EngramMode::Resident => true,
                    EngramMode::Positional => false,
                    EngramMode::Auto => total_bytes < opts.mapped_below,
                };
                let val_file =
                    File::open(&val_loc.file).map_err(|e| ModelError::Io { path: val_loc.file.clone(), source: e })?;
                let scale_file = File::open(&scale_loc.file)
                    .map_err(|e| ModelError::Io { path: scale_loc.file.clone(), source: e })?;
                if use_resident {
                    let mut values = vec![0u8; val_loc.byte_len as usize];
                    val_file
                        .read_exact_at(&mut values, val_loc.abs_start)
                        .map_err(|e| ModelError::Io { path: val_loc.file.clone(), source: e })?;
                    let mut scales = vec![0u8; scale_loc.byte_len as usize];
                    scale_file
                        .read_exact_at(&mut scales, scale_loc.abs_start)
                        .map_err(|e| ModelError::Io { path: scale_loc.file.clone(), source: e })?;
                    fadvise::drop_page_cache(&val_file);
                    fadvise::drop_page_cache(&scale_file);
                    Ok(Self { num_embeddings: rows, head_dim: dim, storage: Storage::ResidentMxfp8 { values, scales } })
                } else {
                    fadvise::set_random(&val_file);
                    fadvise::set_random(&scale_file);
                    Ok(Self {
                        num_embeddings: rows,
                        head_dim: dim,
                        storage: Storage::PositionalMxfp8 {
                            val_file: Arc::new(val_file),
                            val_start: val_loc.abs_start,
                            scale_file: Arc::new(scale_file),
                            scale_start: scale_loc.abs_start,
                            faulted_bytes: AtomicU64::new(0),
                            advise_every: opts.advise_every,
                        },
                    })
                }
            }
            DeepseekV41WeightFormat::Bf16 => {
                if val_loc.dtype != "BF16" {
                    return Err(ModelError::Format(format!(
                        "{val_name}: dtype {:?}, expected \"BF16\"",
                        val_loc.dtype
                    )));
                }
                let use_resident = match opts.mode {
                    EngramMode::Resident => true,
                    EngramMode::Positional => false,
                    EngramMode::Auto => val_loc.byte_len < opts.mapped_below,
                };
                let val_file =
                    File::open(&val_loc.file).map_err(|e| ModelError::Io { path: val_loc.file.clone(), source: e })?;
                if use_resident {
                    let mut values = vec![0u8; val_loc.byte_len as usize];
                    val_file
                        .read_exact_at(&mut values, val_loc.abs_start)
                        .map_err(|e| ModelError::Io { path: val_loc.file.clone(), source: e })?;
                    fadvise::drop_page_cache(&val_file);
                    Ok(Self { num_embeddings: rows, head_dim: dim, storage: Storage::ResidentBf16 { values } })
                } else {
                    fadvise::set_random(&val_file);
                    Ok(Self {
                        num_embeddings: rows,
                        head_dim: dim,
                        storage: Storage::PositionalBf16 {
                            val_file,
                            val_start: val_loc.abs_start,
                            faulted_bytes: AtomicU64::new(0),
                            advise_every: opts.advise_every,
                        },
                    })
                }
            }
        }
    }

    pub fn is_positional(&self) -> bool {
        matches!(self.storage, Storage::PositionalMxfp8 { .. } | Storage::PositionalBf16 { .. })
    }

    /// Gathers `row_ids.len()` rows into `out` (`[row_ids.len() * head_dim]`), dequantizing MXFP8
    /// (or widening BF16) to `f32`. Safe to call concurrently from a background prefetch thread.
    pub fn gather_rows(&self, row_ids: &[usize], out: &mut [f32]) -> Result<(), ModelError> {
        let dim = self.head_dim;
        if out.len() != row_ids.len() * dim {
            return Err(ModelError::Format(format!(
                "engram gather_rows: out len {} != {} * {dim}",
                out.len(),
                row_ids.len()
            )));
        }
        for &r in row_ids {
            if r >= self.num_embeddings {
                return Err(ModelError::Format(format!("engram row id {r} out of range 0..{}", self.num_embeddings)));
            }
        }
        match &self.storage {
            Storage::PositionalMxfp8 { val_file, val_start, scale_file, scale_start, faulted_bytes, advise_every } => {
                let groups = dim / 32;
                // Sort and deduplicate row ids so each unique row hits NVMe once in ascending
                // file-offset order, improving NVMe locality and coalescing adjacent scale pages.
                let mut order: Vec<(usize, usize)> = row_ids.iter().enumerate().map(|(slot, &r)| (r, slot)).collect();
                order.sort_unstable_by_key(|&(r, _)| r);
                let mut unique_rows: Vec<usize> = Vec::with_capacity(order.len());
                let mut scatter: Vec<(usize, usize)> = Vec::with_capacity(order.len());
                for (r, slot) in order {
                    if unique_rows.last() != Some(&r) {
                        unique_rows.push(r);
                    }
                    scatter.push((slot, unique_rows.len() - 1));
                }
                let n_uniq = unique_rows.len();
                let mut uniq_buf = vec![0.0f32; n_uniq * dim];
                if n_uniq >= 8 {
                    let threads = n_uniq.min(PREAD_POOL_THREADS);
                    let chunk_rows = n_uniq.div_ceil(threads);
                    let n_chunks = n_uniq.div_ceil(chunk_rows);
                    let done = Arc::new((
                        Mutex::new((0usize, Vec::<(usize, Vec<f32>)>::with_capacity(n_chunks), None::<ModelError>)),
                        Condvar::new(),
                    ));
                    let pool = PreadPool::global();
                    for (ci, id_chunk) in unique_rows.chunks(chunk_rows).enumerate() {
                        let ids = id_chunk.to_vec();
                        let vf = Arc::clone(val_file);
                        let sf = Arc::clone(scale_file);
                        let vs = *val_start;
                        let ss = *scale_start;
                        let done_c = Arc::clone(&done);
                        let off = ci * chunk_rows * dim;
                        pool.execute(Box::new(move || {
                            let mut vb = vec![0u8; dim];
                            let mut sb = vec![0u8; groups];
                            let mut local = vec![0.0f32; ids.len() * dim];
                            let mut err = None;
                            for (slot, &row) in ids.iter().enumerate() {
                                if let Err(e) = read_mxfp8_row(
                                    &vf,
                                    vs,
                                    &sf,
                                    ss,
                                    row,
                                    dim,
                                    &mut vb,
                                    &mut sb,
                                    &mut local[slot * dim..(slot + 1) * dim],
                                ) {
                                    err = Some(e);
                                    break;
                                }
                            }
                            let (lock, cv) = &*done_c;
                            let mut g = lock.lock().expect("engram pread gather poisoned");
                            g.0 += 1;
                            if let Some(e) = err {
                                if g.2.is_none() {
                                    g.2 = Some(e);
                                }
                            } else {
                                g.1.push((off, local));
                            }
                            if g.0 == n_chunks {
                                cv.notify_one();
                            }
                        }));
                    }
                    let (lock, cv) = &*done;
                    let mut g = lock.lock().expect("engram pread gather poisoned");
                    while g.0 < n_chunks {
                        g = cv.wait(g).expect("engram pread gather poisoned");
                    }
                    if let Some(e) = g.2.take() {
                        return Err(e);
                    }
                    for (off, local) in g.1.drain(..) {
                        uniq_buf[off..off + local.len()].copy_from_slice(&local);
                    }
                } else {
                    let mut vb = vec![0u8; dim];
                    let mut sb = vec![0u8; groups];
                    for (slot, &row) in unique_rows.iter().enumerate() {
                        read_mxfp8_row(
                            val_file,
                            *val_start,
                            scale_file,
                            *scale_start,
                            row,
                            dim,
                            &mut vb,
                            &mut sb,
                            &mut uniq_buf[slot * dim..(slot + 1) * dim],
                        )?;
                    }
                }
                for (slot, uid) in scatter {
                    out[slot * dim..(slot + 1) * dim].copy_from_slice(&uniq_buf[uid * dim..(uid + 1) * dim]);
                }
                let added = (n_uniq as u64) * 2 * PAGE_BYTES;
                if *advise_every > 0 && faulted_bytes.fetch_add(added, Ordering::Relaxed) + added >= *advise_every {
                    faulted_bytes.store(0, Ordering::Relaxed);
                    fadvise::drop_page_cache(val_file);
                    fadvise::drop_page_cache(scale_file);
                }
            }
            Storage::PositionalBf16 { val_file, val_start, faulted_bytes, advise_every } => {
                let row_bytes = (dim * 2) as u64;
                let mut val_buf = vec![0u8; dim * 2];
                for (slot, &row) in row_ids.iter().enumerate() {
                    let v_off = *val_start + (row as u64) * row_bytes;
                    val_file
                        .read_exact_at(&mut val_buf, v_off)
                        .map_err(|e| ModelError::Device(format!("engram pread bf16 row {row}: {e}")))?;
                    let dst = &mut out[slot * dim..(slot + 1) * dim];
                    for (o, &chunk) in dst.iter_mut().zip(val_buf.as_chunks::<2>().0) {
                        *o = bf16_to_f32(u16::from_le_bytes(chunk));
                    }
                }
                let added = (row_ids.len() as u64) * PAGE_BYTES;
                if *advise_every > 0 && faulted_bytes.fetch_add(added, Ordering::Relaxed) + added >= *advise_every {
                    faulted_bytes.store(0, Ordering::Relaxed);
                    fadvise::drop_page_cache(val_file);
                }
            }
            Storage::ResidentMxfp8 { values, scales } => {
                dluth_kernels::deepseek_engram::gather_mxfp8_rows(values, scales, dim, row_ids, out);
            }
            Storage::ResidentBf16 { values } => {
                for (slot, &row) in row_ids.iter().enumerate() {
                    let bytes = &values[row * dim * 2..(row + 1) * dim * 2];
                    let dst = &mut out[slot * dim..(slot + 1) * dim];
                    for (o, &chunk) in dst.iter_mut().zip(bytes.as_chunks::<2>().0) {
                        *o = bf16_to_f32(u16::from_le_bytes(chunk));
                    }
                }
            }
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn read_mxfp8_row(
    val_file: &File,
    val_start: u64,
    scale_file: &File,
    scale_start: u64,
    row: usize,
    dim: usize,
    val_buf: &mut [u8],
    scale_buf: &mut [u8],
    dst: &mut [f32],
) -> Result<(), ModelError> {
    let groups = dim / 32;
    let v_off = val_start + (row as u64) * (dim as u64);
    let s_off = scale_start + (row as u64) * (groups as u64);
    val_file
        .read_exact_at(val_buf, v_off)
        .map_err(|e| ModelError::Device(format!("engram pread values row {row}: {e}")))?;
    scale_file
        .read_exact_at(scale_buf, s_off)
        .map_err(|e| ModelError::Device(format!("engram pread scales row {row}: {e}")))?;
    for (g, &sb) in scale_buf.iter().enumerate() {
        let scale = e8m0_to_f32(sb);
        let base = g * 32;
        for j in 0..32 {
            dst[base + j] = e4m3_to_f32(val_buf[base + j]) * scale;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek_v41::load_config;
    use crate::weights::Weights;

    #[test]
    fn positional_mxfp8_engram_reader_matches_mapped_gather_bit_for_bit() {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-deepseek-v41");
        let cfg = load_config(&dir).unwrap();
        let weights = Weights::open_dir(&dir).unwrap();
        let layer_id = cfg.engram_layer_ids[0];

        let pos_table = EngramTable::open(
            &dir,
            layer_id,
            &cfg,
            EngramOpts { mode: EngramMode::Positional, mapped_below: 0, advise_every: 4096 },
        )
        .unwrap();
        assert!(pos_table.is_positional());

        let res_table =
            EngramTable::open(&dir, layer_id, &cfg, EngramOpts { mode: EngramMode::Resident, ..EngramOpts::default() })
                .unwrap();
        assert!(!res_table.is_positional());

        let row_ids = [0usize, 7, 19, cfg.engram_num_embeddings[0] - 1];
        let mut got_pos = vec![0.0f32; row_ids.len() * cfg.engram_head_dim];
        let mut got_res = vec![0.0f32; row_ids.len() * cfg.engram_head_dim];
        let mut want = vec![0.0f32; row_ids.len() * cfg.engram_head_dim];

        pos_table.gather_rows(&row_ids, &mut got_pos).unwrap();
        res_table.gather_rows(&row_ids, &mut got_res).unwrap();
        dluth_kernels::deepseek_engram::gather_mxfp8_rows(
            weights.bytes(&format!("layers.{layer_id}.engram.embed.weight")).unwrap(),
            weights.bytes(&format!("layers.{layer_id}.engram.embed.scale")).unwrap(),
            cfg.engram_head_dim,
            &row_ids,
            &mut want,
        );
        assert_eq!(got_pos, want);
        assert_eq!(got_res, want);

        // Also exercise the parallel pread path + duplicate row deduplication (`n_uniq >= 8`).
        let n_emb = cfg.engram_num_embeddings[0];
        let mut batch_ids: Vec<usize> = (0..24).map(|i| (i * 13) % n_emb).collect();
        batch_ids.extend_from_slice(&[0, 7, 0, 19, 7, 19, 0]);
        let mut got_par = vec![0.0f32; batch_ids.len() * cfg.engram_head_dim];
        let mut want_par = vec![0.0f32; batch_ids.len() * cfg.engram_head_dim];
        pos_table.gather_rows(&batch_ids, &mut got_par).unwrap();
        dluth_kernels::deepseek_engram::gather_mxfp8_rows(
            weights.bytes(&format!("layers.{layer_id}.engram.embed.weight")).unwrap(),
            weights.bytes(&format!("layers.{layer_id}.engram.embed.scale")).unwrap(),
            cfg.engram_head_dim,
            &batch_ids,
            &mut want_par,
        );
        assert_eq!(got_par, want_par);

        // Verify shared `&EngramTable` works safely from a background thread (overlapped prefetch).
        let shared = std::sync::Arc::new(pos_table);
        let shared_bg = std::sync::Arc::clone(&shared);
        let bg_ids = batch_ids.clone();
        let bg_dim = cfg.engram_head_dim;
        let bg_got = std::thread::spawn(move || {
            let mut buf = vec![0.0f32; bg_ids.len() * bg_dim];
            shared_bg.gather_rows(&bg_ids, &mut buf).unwrap();
            buf
        })
        .join()
        .unwrap();
        assert_eq!(bg_got, want_par);
    }

    #[test]
    fn default_engram_advise_every_caps_page_cache_headroom() {
        assert!(
            EngramOpts::default().advise_every <= 512 << 20,
            "default Engram advise_every must stay <= 512 MiB per table to preserve GB10 headroom"
        );
    }
}

//! The Qwen4 PLE n-gram table, read a row at a time from the checkpoint's shard files.
//!
//! The table is the checkpoint's largest tensor group: with `split_ngram_parts` shards of
//! BF16 rows it is tens of gigabytes, and a decode step touches about
//! `(ngram_size - 1) * heads_per_ngram` rows of it. Faulting it through the weight mapping
//! would leave all of it in the page cache, which on a GB10 draws on the same physical pool
//! as the device's own allocations and competes with them. So the table is not mapped: the
//! shard files are opened directly and each row is fetched with a positional read into a
//! small staging buffer, then widened to `f32` for the device.
//!
//! The advice that keeps the page cache in bounds is `POSIX_FADV_DONTNEED`, which is
//! advisory: it frees cached pages best effort, ignores partial pages (so only whole-file
//! advice is used) and never frees a dirty one. The files are read-only here, so every page
//! it is asked to drop is clean and reclaimable. On a kernel built without
//! `CONFIG_ADVISE_SYSCALLS` the call is a no-op, which is why a failure is not an error.
//! Its size is counted in faulted pages, not in the bytes asked for: one row of a few
//! hundred bytes still faults a 4 KiB page, so a byte count would understate the cache by
//! an order of magnitude. Each file is opened with `POSIX_FADV_RANDOM` so the kernel does
//! not read ahead on reads that touch one random row.
//!
//! Small fixtures are mapped instead: below [`PleOpts::mapped_below`] bytes the cost of the
//! page cache is nil and the mapping saves the file descriptors and the reads.

use dluth_core::{bf16_to_f32, e4m3_to_f32};
use dluth_model::qwen4::config::{Qwen4Config, Qwen4WeightFormat};
use dluth_model::ModelError;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

const INDEX_FILE: &str = "model.safetensors.index.json";
const SINGLE_FILE: &str = "model.safetensors";

/// Far above any real header, the same cap the model loader uses.
const MAX_HEADER: u64 = 100 * 1024 * 1024;

/// How the table is read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleMode {
    /// [`PleOpts::mapped_below`] decides.
    Auto,
    /// Positional reads into a staging row, for a table too large to keep mapped.
    Positional,
    /// The caller's own slices, widened row by row.
    Mapped,
    /// Loaded once into a contiguous host buffer (zero syscalls per token, clean file cache
    /// advised away after loading). Used for FP8 PLE tables when unified memory headroom allows.
    Resident,
}

/// Limits and read mode for one PLE layer's table.
#[derive(Clone, Copy, Debug)]
pub struct PleOpts {
    pub mode: PleMode,
    /// A table smaller than this is read through the caller's slices.
    pub mapped_below: u64,
    /// Bytes of faulted file pages since the last page-cache advice.
    pub advise_every: u64,
}

impl Default for PleOpts {
    fn default() -> Self {
        PleOpts { mode: PleMode::Auto, mapped_below: 64 << 20, advise_every: 4 << 30 }
    }
}

/// One tensor of a shard header, as far as this reader needs it.
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    /// Byte offset relative to the shard's data section.
    start: u64,
    end: u64,
}

/// A shard file's header and where its data begins.
struct Header {
    data_start: u64,
    tensors: BTreeMap<String, Tensor>,
}

/// A checkpoint's shard files, by the index's names, or the single file without an index.
struct Shards {
    /// Tensor name to the shard file that holds it. `None` when there is no index at all;
    /// an index that names no tensors is `Some` of an empty map, and finds nothing.
    map: Option<BTreeMap<String, String>>,
    files: Vec<String>,
}

impl Shards {
    fn open(dir: &Path) -> Result<Self, ModelError> {
        let path = dir.join(INDEX_FILE);
        if !path.exists() {
            return Ok(Shards { map: None, files: vec![SINGLE_FILE.to_string()] });
        }
        let text = std::fs::read(&path).map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
        let doc: Value =
            serde_json::from_slice(&text).map_err(|e| ModelError::Format(format!("{}: {e}", path.display())))?;
        let weight_map = doc["weight_map"]
            .as_object()
            .ok_or_else(|| ModelError::Format(format!("{}: no weight_map object", path.display())))?;
        let mut map = BTreeMap::new();
        let mut files = BTreeSet::new();
        for (name, file) in weight_map {
            let file = file.as_str().ok_or_else(|| {
                ModelError::Format(format!("{}: {name}: shard file name is not a string", path.display()))
            })?;
            // The index is untrusted input: a shard must be a file directly inside the
            // model directory, the rule the model loader itself applies.
            if file.is_empty() || file == "." || file == ".." || file.contains(['/', '\\']) {
                return Err(ModelError::Format(format!(
                    "{}: {name}: shard file name {file:?} must be a plain file name",
                    path.display()
                )));
            }
            files.insert(file.to_string());
            map.insert(name.clone(), file.to_string());
        }
        Ok(Shards { map: Some(map), files: files.into_iter().collect() })
    }

    fn file_of(&self, name: &str) -> Option<&str> {
        match &self.map {
            None => Some(SINGLE_FILE),
            Some(map) => map.get(name).map(String::as_str),
        }
    }

    fn paths(&self, dir: &Path) -> Vec<PathBuf> {
        self.files.iter().map(|f| dir.join(f)).collect()
    }
}

/// The header of one shard file, with every tensor's extents checked against the file.
fn open_header(path: &Path) -> Result<Header, ModelError> {
    let io = |e| ModelError::Io { path: path.to_path_buf(), source: e };
    let file = File::open(path).map_err(io)?;
    let len = file.metadata().map_err(io)?.len();
    if len < 8 {
        return Err(ModelError::Format(format!("{}: {len} bytes is shorter than 8", path.display())));
    }
    let mut first = [0u8; 8];
    file.read_exact_at(&mut first, 0).map_err(io)?;
    let header_len = u64::from_le_bytes(first);
    if header_len > MAX_HEADER || header_len > len - 8 {
        return Err(ModelError::Format(format!(
            "{}: header length {header_len} exceeds the file ({len} bytes) or the cap",
            path.display()
        )));
    }
    let mut text = vec![0u8; header_len as usize];
    file.read_exact_at(&mut text, 8).map_err(io)?;
    let doc: Value = serde_json::from_slice(&text)
        .map_err(|e| ModelError::Format(format!("{}: header is not JSON: {e}", path.display())))?;
    let object =
        doc.as_object().ok_or_else(|| ModelError::Format(format!("{}: header is not an object", path.display())))?;
    let data_start = 8 + header_len;
    let data_len = len - data_start;
    let mut tensors = BTreeMap::new();
    for (name, entry) in object {
        if name == "__metadata__" {
            continue;
        }
        let bad = |what: &str| ModelError::Format(format!("{}: {name}: {what}", path.display()));
        let dtype = entry["dtype"].as_str().ok_or_else(|| bad("no dtype"))?.to_string();
        let shape: Vec<u64> = entry["shape"]
            .as_array()
            .ok_or_else(|| bad("no shape"))?
            .iter()
            .map(|d| d.as_u64().ok_or_else(|| bad("a shape dimension is not a count")))
            .collect::<Result<_, _>>()?;
        let offsets = entry["data_offsets"].as_array().ok_or_else(|| bad("no data_offsets"))?;
        if offsets.len() != 2 {
            return Err(bad(&format!("{} data offsets, expected a start and an end", offsets.len())));
        }
        let start = offsets[0].as_u64().ok_or_else(|| bad("no start offset"))?;
        let end = offsets[1].as_u64().ok_or_else(|| bad("no end offset"))?;
        if start > end || end > data_len {
            return Err(bad(&format!("offsets [{start}, {end}] are outside the {data_len} bytes of data")));
        }
        tensors.insert(name.clone(), Tensor { dtype, shape, start, end });
    }
    Ok(Header { data_start, tensors })
}

/// One shard's place in a file: where its first row starts.
struct Shard {
    file: usize,
    /// Absolute byte offset of the shard's first row.
    at: u64,
}

/// One PLE layer's table: the shard files and where each shard's rows live in them.
pub struct PleIo {
    /// The shard files, open for positional reads. Empty when the table is mapped.
    files: Vec<(PathBuf, File)>,
    shards: Vec<Shard>,
    rows_per_shard: usize,
    width: usize,
    mode: PleMode,
    advise_every: u64,
    /// Payload bytes fetched by positional reads since the last advice.
    read: u64,
    /// Bytes of file pages those reads faulted since the last advice.
    pages: u64,
    page_size: u64,
    advices: usize,
    /// One row's bytes, rewritten by every positional gather.
    row: Vec<u8>,
    /// Full table bytes when `mode == PleMode::Resident`; empty otherwise.
    resident: Vec<u8>,
    /// `None` for BF16 shards (2 bytes/elem); `Some(scale)` for `F8_E4M3` shards (1 byte/elem).
    fp8_scale: Option<f32>,
    /// Total byte size of the table across every shard.
    table_bytes: u64,
}

impl PleIo {
    /// Opens layer `layer`'s table. `Auto` reads through positional reads unless the whole
    /// table is under [`PleOpts::mapped_below`] bytes, in which case the caller's slices
    /// serve and this reader only knows the geometry.
    pub fn open(dir: &Path, cfg: &Qwen4Config, layer: usize, opts: PleOpts) -> Result<Self, ModelError> {
        Self::open_with_budget(dir, cfg, layer, opts, 0)
    }

    /// Like [`PleIo::open`], except `Auto` also selects [`PleMode::Resident`] when the table
    /// is at least [`PleOpts::mapped_below`] bytes and no larger than `resident_max`.
    pub fn open_with_budget(
        dir: &Path,
        cfg: &Qwen4Config,
        layer: usize,
        opts: PleOpts,
        resident_max: u64,
    ) -> Result<Self, ModelError> {
        if cfg.ple_layer_index(layer).is_none() {
            return Err(ModelError::Unsupported(format!("layer {layer} has no PLE table")));
        }
        let heads = cfg
            .ngram_size
            .saturating_sub(1)
            .checked_mul(cfg.heads_per_ngram)
            .filter(|h| *h > 0)
            .ok_or_else(|| ModelError::Unsupported("ngram_size and heads_per_ngram give no n-gram heads".into()))?;
        if cfg.ple_embed_dim == 0 {
            return Err(ModelError::Unsupported("ple_embed_dim is zero: the PLE rows are empty".into()));
        }
        if !cfg.ple_embed_dim.is_multiple_of(heads) {
            return Err(ModelError::Unsupported(format!(
                "ple_embed_dim {} is not divisible by {heads} n-gram heads",
                cfg.ple_embed_dim
            )));
        }
        let width = cfg.ple_embed_dim / heads;
        if cfg.split_ngram_parts == 0 {
            return Err(ModelError::Unsupported("split_ngram_parts is zero: the PLE table has no shards".into()));
        }
        let expected_dtype = match cfg.weight_format {
            Qwen4WeightFormat::Bf16 => "BF16",
            Qwen4WeightFormat::ModelOptNvfp4 => "F8_E4M3",
        };
        let elem_bytes: usize = match cfg.weight_format {
            Qwen4WeightFormat::Bf16 => 2,
            Qwen4WeightFormat::ModelOptNvfp4 => 1,
        };
        let index = Shards::open(dir)?;
        let mut headers: BTreeMap<String, Header> = BTreeMap::new();
        let mut located: Vec<(String, u64)> = Vec::with_capacity(cfg.split_ngram_parts);
        let mut rows_per_shard = None;
        for s in 0..cfg.split_ngram_parts {
            let name =
                format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
            let file = index.file_of(&name).ok_or_else(|| ModelError::MissingTensor(name.clone()))?.to_string();
            if !headers.contains_key(&file) {
                let path = dir.join(&file);
                headers.insert(file.clone(), open_header(&path)?);
            }
            let (data_start, dtype, shape, start, end) = {
                let header = &headers[&file];
                let tensor = header.tensors.get(&name).ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
                (header.data_start, tensor.dtype.clone(), tensor.shape.clone(), tensor.start, tensor.end)
            };
            if dtype != expected_dtype {
                return Err(ModelError::Unsupported(format!("{name}: dtype {dtype}, expected {expected_dtype}")));
            }
            if shape.len() != 2 || shape[1] != width as u64 {
                return Err(ModelError::Format(format!(
                    "{name}: shape {shape:?}, expected rows of {width} {expected_dtype} values"
                )));
            }
            let rows = usize::try_from(shape[0])
                .map_err(|_| ModelError::Format(format!("{name}: {} rows will not fit this machine", shape[0])))?;
            if rows == 0 {
                return Err(ModelError::Format(format!("{name}: no rows")));
            }
            let stored =
                rows.checked_mul(width).and_then(|v| v.checked_mul(elem_bytes)).ok_or_else(|| {
                    ModelError::Format(format!("{name}: {rows} rows of {width} {expected_dtype} values"))
                })? as u64;
            if end - start != stored {
                return Err(ModelError::Format(format!(
                    "{name}: {} bytes for {rows} rows of {width} {expected_dtype} values",
                    end - start
                )));
            }
            match rows_per_shard {
                None => rows_per_shard = Some(rows),
                Some(r) if r == rows => {}
                Some(r) => {
                    return Err(ModelError::Format(format!("{name}: {rows} rows, where every other shard has {r}")));
                }
            }
            located.push((file, data_start + start));
        }
        let fp8_scale = match cfg.weight_format {
            Qwen4WeightFormat::Bf16 => None,
            Qwen4WeightFormat::ModelOptNvfp4 => {
                let name =
                    format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight_scale");
                let file = index.file_of(&name).ok_or_else(|| ModelError::MissingTensor(name.clone()))?.to_string();
                if !headers.contains_key(&file) {
                    let path = dir.join(&file);
                    headers.insert(file.clone(), open_header(&path)?);
                }
                let header = &headers[&file];
                let tensor = header.tensors.get(&name).ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
                if tensor.dtype != "F32" {
                    return Err(ModelError::Unsupported(format!("{name}: dtype {}, expected F32", tensor.dtype)));
                }
                if tensor.end - tensor.start != 4 {
                    return Err(ModelError::Format(format!(
                        "{name}: {} bytes for one F32 scale",
                        tensor.end - tensor.start
                    )));
                }
                let path = dir.join(&file);
                let handle = File::open(&path).map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                let mut buf = [0u8; 4];
                handle
                    .read_exact_at(&mut buf, header.data_start + tensor.start)
                    .map_err(|e| ModelError::Io { path, source: e })?;
                let val = f32::from_le_bytes(buf);
                if !val.is_finite() || val <= 0.0 {
                    return Err(ModelError::Format(format!("{name}: scale {val} must be finite and positive")));
                }
                Some(val)
            }
        };
        let rows_per_shard =
            rows_per_shard.ok_or_else(|| ModelError::Format("the PLE table named no shards".into()))?;
        let total = rows_per_shard
            .checked_mul(located.len())
            .and_then(|v| v.checked_mul(width))
            .and_then(|v| v.checked_mul(elem_bytes))
            .ok_or_else(|| ModelError::Capacity(format!("a PLE table of {rows_per_shard} rows is too large")))?
            as u64;
        let mode = match opts.mode {
            PleMode::Auto if total < opts.mapped_below => PleMode::Mapped,
            PleMode::Auto if total <= resident_max => PleMode::Resident,
            PleMode::Auto => PleMode::Positional,
            explicit => explicit,
        };
        // A mapped table is read through the caller's slices, so no descriptor is opened for
        // it and none is held for the life of the model.
        let mut files: Vec<(PathBuf, File)> = Vec::new();
        let mut shards = Vec::with_capacity(located.len());
        let mut resident = Vec::new();
        if mode == PleMode::Positional {
            for (file, at) in located {
                let path = dir.join(&file);
                let slot = match files.iter().position(|(p, _)| *p == path) {
                    Some(i) => i,
                    None => {
                        let handle = File::open(&path).map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                        // Random reads of a few hundred bytes each: without this the kernel
                        // reads ahead up to its maximum on every one of them and the page
                        // cache grows by far more than the rows that were asked for.
                        advise_random(&handle);
                        files.push((path, handle));
                        files.len() - 1
                    }
                };
                shards.push(Shard { file: slot, at });
            }
        } else if mode == PleMode::Resident {
            let total_usize = usize::try_from(total)
                .map_err(|_| ModelError::Capacity("resident PLE table does not fit in memory".into()))?;
            let shard_bytes = rows_per_shard * width * elem_bytes;
            resident
                .try_reserve_exact(total_usize)
                .map_err(|_| ModelError::Capacity(format!("cannot reserve {total_usize} bytes for resident PLE")))?;
            resident.resize(total_usize, 0);
            let mut opened: BTreeMap<String, (PathBuf, File)> = BTreeMap::new();
            for (file, _) in &located {
                if !opened.contains_key(file) {
                    let path = dir.join(file);
                    let handle = File::open(&path).map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                    opened.insert(file.clone(), (path, handle));
                }
            }
            if located.len() >= 2 && total_usize >= (16 << 20) {
                std::thread::scope(|s| -> Result<(), ModelError> {
                    let mut handles = Vec::with_capacity(located.len());
                    for ((file, at), dst) in located.iter().zip(resident.chunks_mut(shard_bytes)) {
                        let (path, handle) = &opened[file];
                        let at = *at;
                        handles.push(s.spawn(move || {
                            handle.read_exact_at(dst, at).map_err(|e| ModelError::Io { path: path.clone(), source: e })
                        }));
                    }
                    for h in handles {
                        h.join().map_err(|_| ModelError::Device("PLE shard reader panicked".into()))??;
                    }
                    Ok(())
                })?;
            } else {
                for (s, (file, at)) in located.iter().enumerate() {
                    let (path, handle) = &opened[file];
                    handle
                        .read_exact_at(&mut resident[s * shard_bytes..(s + 1) * shard_bytes], *at)
                        .map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                }
            }
            // Drop clean file page cache so unified memory does not hold two copies.
            for (_, (_, handle)) in opened {
                advise_dont_need_file(&handle);
            }
        }
        Ok(PleIo {
            files,
            shards,
            rows_per_shard,
            width,
            mode,
            advise_every: opts.advise_every,
            read: 0,
            pages: 0,
            page_size: page_size(),
            advices: 0,
            row: vec![0u8; width * elem_bytes],
            resident,
            fp8_scale,
            table_bytes: total,
        })
    }

    /// Opens every PLE layer in `layers` sharing parsed shard headers and open file descriptors,
    /// reading resident tables in parallel across worker threads so cold start scales with I/O
    /// and memory bandwidth.
    pub fn open_batch_with_budget(
        dir: &Path,
        cfg: &Qwen4Config,
        layers: &[usize],
        opts: PleOpts,
        resident_budget: u64,
    ) -> Result<Vec<(usize, Self)>, ModelError> {
        if layers.is_empty() {
            return Ok(Vec::new());
        }
        let heads = cfg
            .ngram_size
            .saturating_sub(1)
            .checked_mul(cfg.heads_per_ngram)
            .filter(|h| *h > 0)
            .ok_or_else(|| ModelError::Unsupported("ngram_size and heads_per_ngram give no n-gram heads".into()))?;
        if cfg.ple_embed_dim == 0 || !cfg.ple_embed_dim.is_multiple_of(heads) || cfg.split_ngram_parts == 0 {
            return layers
                .iter()
                .map(|&l| Self::open_with_budget(dir, cfg, l, opts, resident_budget).map(|io| (l, io)))
                .collect();
        }
        let width = cfg.ple_embed_dim / heads;
        let expected_dtype = match cfg.weight_format {
            Qwen4WeightFormat::Bf16 => "BF16",
            Qwen4WeightFormat::ModelOptNvfp4 => "F8_E4M3",
        };
        let elem_bytes: usize = match cfg.weight_format {
            Qwen4WeightFormat::Bf16 => 2,
            Qwen4WeightFormat::ModelOptNvfp4 => 1,
        };
        let index = Shards::open(dir)?;
        let mut headers: BTreeMap<String, Header> = BTreeMap::new();
        let mut opened: BTreeMap<String, (PathBuf, File)> = BTreeMap::new();

        struct Plan {
            layer: usize,
            located: Vec<(String, u64)>,
            rows_per_shard: usize,
            fp8_scale: Option<f32>,
            total: u64,
            mode: PleMode,
        }

        let mut remaining_budget = resident_budget;
        let mut plans = Vec::with_capacity(layers.len());
        for &layer in layers {
            if cfg.ple_layer_index(layer).is_none() {
                return Err(ModelError::Unsupported(format!("layer {layer} has no PLE table")));
            }
            let mut located = Vec::with_capacity(cfg.split_ngram_parts);
            let mut rows_per_shard = None;
            for s in 0..cfg.split_ngram_parts {
                let name =
                    format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_{s}.weight");
                let file = index.file_of(&name).ok_or_else(|| ModelError::MissingTensor(name.clone()))?.to_string();
                if !headers.contains_key(&file) {
                    headers.insert(file.clone(), open_header(&dir.join(&file))?);
                }
                let header = &headers[&file];
                let tensor = header.tensors.get(&name).ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
                if tensor.dtype != expected_dtype {
                    return Err(ModelError::Unsupported(format!(
                        "{name}: dtype {}, expected {expected_dtype}",
                        tensor.dtype
                    )));
                }
                if tensor.shape.len() != 2 || tensor.shape[1] != width as u64 {
                    return Err(ModelError::Format(format!(
                        "{name}: shape {:?}, expected rows of {width} {expected_dtype} values",
                        tensor.shape
                    )));
                }
                let rows = usize::try_from(tensor.shape[0]).map_err(|_| {
                    ModelError::Format(format!("{name}: {} rows will not fit this machine", tensor.shape[0]))
                })?;
                if rows == 0 {
                    return Err(ModelError::Format(format!("{name}: no rows")));
                }
                let stored = rows.checked_mul(width).and_then(|v| v.checked_mul(elem_bytes)).ok_or_else(|| {
                    ModelError::Format(format!("{name}: {rows} rows of {width} {expected_dtype} values"))
                })? as u64;
                if tensor.end - tensor.start != stored {
                    return Err(ModelError::Format(format!(
                        "{name}: {} bytes for {rows} rows of {width} {expected_dtype} values",
                        tensor.end - tensor.start
                    )));
                }
                match rows_per_shard {
                    None => rows_per_shard = Some(rows),
                    Some(r) if r == rows => {}
                    Some(r) => {
                        return Err(ModelError::Format(format!(
                            "{name}: {rows} rows, where every other shard has {r}"
                        )));
                    }
                }
                located.push((file, header.data_start + tensor.start));
            }
            let fp8_scale = match cfg.weight_format {
                Qwen4WeightFormat::Bf16 => None,
                Qwen4WeightFormat::ModelOptNvfp4 => {
                    let name =
                        format!("model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.weight_scale");
                    let file = index.file_of(&name).ok_or_else(|| ModelError::MissingTensor(name.clone()))?.to_string();
                    if !headers.contains_key(&file) {
                        headers.insert(file.clone(), open_header(&dir.join(&file))?);
                    }
                    let header = &headers[&file];
                    let tensor = header.tensors.get(&name).ok_or_else(|| ModelError::MissingTensor(name.clone()))?;
                    if tensor.dtype != "F32" {
                        return Err(ModelError::Unsupported(format!("{name}: dtype {}, expected F32", tensor.dtype)));
                    }
                    if tensor.end - tensor.start != 4 {
                        return Err(ModelError::Format(format!(
                            "{name}: {} bytes for one F32 scale",
                            tensor.end - tensor.start
                        )));
                    }
                    if !opened.contains_key(&file) {
                        let path = dir.join(&file);
                        let handle = File::open(&path).map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                        opened.insert(file.clone(), (path, handle));
                    }
                    let (path, handle) = &opened[&file];
                    let mut buf = [0u8; 4];
                    handle
                        .read_exact_at(&mut buf, header.data_start + tensor.start)
                        .map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                    let val = f32::from_le_bytes(buf);
                    if !val.is_finite() || val <= 0.0 {
                        return Err(ModelError::Format(format!("{name}: scale {val} must be finite and positive")));
                    }
                    Some(val)
                }
            };
            let rows_per_shard =
                rows_per_shard.ok_or_else(|| ModelError::Format("the PLE table named no shards".into()))?;
            let total = rows_per_shard
                .checked_mul(located.len())
                .and_then(|v| v.checked_mul(width))
                .and_then(|v| v.checked_mul(elem_bytes))
                .ok_or_else(|| ModelError::Capacity(format!("a PLE table of {rows_per_shard} rows is too large")))?
                as u64;
            let mode = match opts.mode {
                PleMode::Auto if total < opts.mapped_below => PleMode::Mapped,
                PleMode::Auto if total <= remaining_budget => {
                    remaining_budget -= total;
                    PleMode::Resident
                }
                PleMode::Auto => PleMode::Positional,
                explicit => explicit,
            };
            if mode == PleMode::Resident {
                for (file, _) in &located {
                    if !opened.contains_key(file) {
                        let path = dir.join(file);
                        let handle = File::open(&path).map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                        opened.insert(file.clone(), (path, handle));
                    }
                }
            }
            plans.push(Plan { layer, located, rows_per_shard, fp8_scale, total, mode });
        }

        let ps = page_size();
        let workers = std::thread::available_parallelism().map(usize::from).unwrap_or(1).clamp(1, 8);
        let chunk = plans.len().div_ceil(workers).max(1);
        let results: Vec<(usize, Self)> = std::thread::scope(|s| -> Result<Vec<(usize, Self)>, ModelError> {
            let mut handles = Vec::new();
            let opened_ref = &opened;
            for slice in plans.chunks(chunk) {
                handles.push(s.spawn(move || -> Result<Vec<(usize, Self)>, ModelError> {
                    let mut part = Vec::with_capacity(slice.len());
                    for plan in slice {
                        let mut files: Vec<(PathBuf, File)> = Vec::new();
                        let mut shards = Vec::with_capacity(plan.located.len());
                        let mut resident = Vec::new();
                        if plan.mode == PleMode::Positional {
                            for (file, at) in &plan.located {
                                let path = dir.join(file);
                                let slot = match files.iter().position(|(p, _)| *p == path) {
                                    Some(i) => i,
                                    None => {
                                        let handle = File::open(&path)
                                            .map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                                        advise_random(&handle);
                                        files.push((path, handle));
                                        files.len() - 1
                                    }
                                };
                                shards.push(Shard { file: slot, at: *at });
                            }
                        } else if plan.mode == PleMode::Resident {
                            let total_usize = usize::try_from(plan.total).map_err(|_| {
                                ModelError::Capacity("resident PLE table does not fit in memory".into())
                            })?;
                            let shard_bytes = plan.rows_per_shard * width * elem_bytes;
                            resident.try_reserve_exact(total_usize).map_err(|_| {
                                ModelError::Capacity(format!("cannot reserve {total_usize} bytes for resident PLE"))
                            })?;
                            resident.resize(total_usize, 0);
                            for (idx, (file, at)) in plan.located.iter().enumerate() {
                                let (path, handle) = &opened_ref[file];
                                handle
                                    .read_exact_at(&mut resident[idx * shard_bytes..(idx + 1) * shard_bytes], *at)
                                    .map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
                            }
                        }
                        part.push((
                            plan.layer,
                            PleIo {
                                files,
                                shards,
                                rows_per_shard: plan.rows_per_shard,
                                width,
                                mode: plan.mode,
                                advise_every: opts.advise_every,
                                read: 0,
                                pages: 0,
                                page_size: ps,
                                advices: 0,
                                row: vec![0u8; width * elem_bytes],
                                resident,
                                fp8_scale: plan.fp8_scale,
                                table_bytes: plan.total,
                            },
                        ));
                    }
                    Ok(part)
                }));
            }
            let mut out = Vec::with_capacity(plans.len());
            for h in handles {
                out.extend(h.join().map_err(|_| ModelError::Device("PLE loader worker panicked".into()))??);
            }
            Ok(out)
        })?;

        for (_, (_, handle)) in opened {
            advise_dont_need_file(&handle);
        }
        Ok(results)
    }

    /// The shard files a checkpoint names, for page-cache advice after a weight upload.
    pub fn shard_paths(dir: &Path) -> Result<Vec<PathBuf>, ModelError> {
        Ok(Shards::open(dir)?.paths(dir))
    }

    pub fn mode(&self) -> PleMode {
        self.mode
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn rows_per_shard(&self) -> usize {
        self.rows_per_shard
    }

    /// Bytes read by positional reads since the last advice.
    pub fn read_bytes(&self) -> u64 {
        self.read
    }

    /// Bytes of file pages those reads faulted since the last advice, which is what the page
    /// cache actually holds.
    pub fn page_bytes(&self) -> u64 {
        self.pages
    }

    /// The page size the faulted-page count is charged in.
    pub fn page_size(&self) -> u64 {
        self.page_size
    }

    /// Shard files held open: every one of them in `Positional`, none in `Mapped`.
    pub fn open_files(&self) -> usize {
        self.files.len()
    }

    /// Total bytes across all shards of this PLE table.
    pub fn table_bytes(&self) -> u64 {
        self.table_bytes
    }

    /// Files advised since this table was opened.
    pub fn advices(&self) -> usize {
        self.advices
    }

    /// Fills `out` with one row of `width` values per id, widened to `f32`.
    pub fn gather(&mut self, ids: &[usize], out: &mut [f32]) -> Result<(), ModelError> {
        if self.mode == PleMode::Mapped {
            return Err(ModelError::Device("a mapped PLE table is read through its slices".into()));
        }
        if out.len() != ids.len() * self.width {
            return Err(ModelError::Capacity(format!(
                "{} values for {} PLE rows of {}",
                out.len(),
                ids.len(),
                self.width
            )));
        }
        let elem_bytes = if self.fp8_scale.is_some() { 1 } else { 2 };
        let row_bytes = self.width * elem_bytes;
        if self.mode == PleMode::Resident {
            let table = self.resident.len() / row_bytes;
            for (slot, &id) in ids.iter().enumerate() {
                let start = id
                    .checked_mul(row_bytes)
                    .filter(|&s| s + row_bytes <= self.resident.len())
                    .ok_or_else(|| ModelError::Capacity(format!("PLE row {id} is outside the table of {table}")))?;
                let bytes = &self.resident[start..start + row_bytes];
                match self.fp8_scale {
                    None => {
                        for i in 0..self.width {
                            out[slot * self.width + i] =
                                bf16_to_f32(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
                        }
                    }
                    Some(scale) => {
                        for i in 0..self.width {
                            out[slot * self.width + i] = e4m3_to_f32(bytes[i]) * scale;
                        }
                    }
                }
            }
            return Ok(());
        }
        let table = self.rows_per_shard * self.shards.len();
        let mut faulted = 0u64;
        for (slot, &id) in ids.iter().enumerate() {
            let shard = id / self.rows_per_shard;
            let shard_row = id % self.rows_per_shard;
            let s = self
                .shards
                .get(shard)
                .ok_or_else(|| ModelError::Capacity(format!("PLE row {id} is outside the table of {table}")))?;
            let at = s.at + (shard_row * row_bytes) as u64;
            let (path, file) = &self.files[s.file];
            file.read_exact_at(&mut self.row, at).map_err(|e| ModelError::Io { path: path.clone(), source: e })?;
            // Each read faults the pages it touches, whatever their number, so the page
            // cache grows by pages and not by the bytes asked for.
            faulted = faulted.saturating_add(faulted_pages(at, row_bytes as u64, self.page_size));
            match self.fp8_scale {
                None => {
                    for i in 0..self.width {
                        out[slot * self.width + i] =
                            bf16_to_f32(u16::from_le_bytes([self.row[2 * i], self.row[2 * i + 1]]));
                    }
                }
                Some(scale) => {
                    for i in 0..self.width {
                        out[slot * self.width + i] = e4m3_to_f32(self.row[i]) * scale;
                    }
                }
            }
        }
        // Both counters move only once every row has been read, so a failed read does not
        // leave them disagreeing about the same gather.
        self.read = self.read.saturating_add((ids.len() * row_bytes) as u64);
        self.pages = self.pages.saturating_add(faulted);
        Ok(())
    }

    /// Gives the page cache back once `advise_every` bytes of pages have been faulted, and
    /// reports how many files it asked about. Called after each gather; an advice that the
    /// kernel or the filesystem does not support simply does not happen.
    pub fn advise_if_due(&mut self) -> Result<usize, ModelError> {
        if self.pages < self.advise_every || self.advise_every == 0 {
            return Ok(0);
        }
        let mut advised = 0;
        for (_, file) in &self.files {
            if advise_dont_need_file(file) {
                advised += 1;
            }
        }
        self.read = 0;
        self.pages = 0;
        self.advices += advised;
        Ok(advised)
    }
}

/// The bytes of file pages one read of `len` at `at` faults. Counted per read, so two rows
/// that share a page are charged twice: an overcount only asks for the advice sooner, where
/// counting payload bytes underestimates the cache by an order of magnitude.
fn faulted_pages(at: u64, len: u64, page: u64) -> u64 {
    if len == 0 || page == 0 {
        return 0;
    }
    (at % page + len).div_ceil(page) * page
}

/// The system's page size, or 4 KiB where it cannot be asked.
pub(crate) fn page_size() -> u64 {
    // SAFETY: `sysconf` with `_SC_PAGESIZE` reads a constant of the running system.
    let size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if size > 0 {
        size as u64
    } else {
        4096
    }
}

/// Tells the kernel the file will be read in random order, so it does not read ahead.
fn advise_random(_file: &File) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: the descriptor is owned by the caller's `File` and outlives the call;
        // offset 0 with a length of 0 asks about the whole file, and the advice is advisory
        // whatever it returns.
        unsafe { libc::posix_fadvise(_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    false
}

/// Asks the kernel to drop a file's clean page cache. Opens the file for the call.
pub fn advise_dont_need(path: &Path) -> bool {
    match File::open(path) {
        Ok(file) => advise_dont_need_file(&file),
        Err(_) => false,
    }
}

/// Asks the kernel to drop the clean page cache of an open file. Whole-file advice is the
/// only form that is page-aligned by construction: a partial page is ignored.
fn advise_dont_need_file(_file: &File) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::io::AsRawFd;
        // SAFETY: the descriptor is owned by the caller's `File` and outlives the call;
        // offset 0 with a length of 0 asks for the whole file, which starts on a page
        // boundary, and the advice is advisory whatever it returns.
        unsafe { libc::posix_fadvise(_file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) == 0 }
    }
    #[cfg(not(target_os = "linux"))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn faulted_pages_counts_the_pages_a_read_touches() {
        let page = 4096;
        // A row inside one page costs that page, wherever it starts.
        assert_eq!(faulted_pages(0, 4, page), page);
        assert_eq!(faulted_pages(1234, 4, page), page);
        // A row straddling a page boundary costs both pages.
        assert_eq!(faulted_pages(4094, 4, page), 2 * page);
        // A read larger than a page costs every page it covers.
        assert_eq!(faulted_pages(0, 4096, page), page);
        assert_eq!(faulted_pages(0, 4097, page), 2 * page);
        assert_eq!(faulted_pages(4000, 5000, page), 3 * page);
        // Nothing read, nothing charged.
        assert_eq!(faulted_pages(4000, 0, page), 0);
        assert_eq!(faulted_pages(4000, 4, 0), 0);
    }
}

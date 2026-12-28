//! Reader for the safetensors file format, written from the public format description:
//! an 8-byte little-endian header length N, then N bytes of UTF-8 JSON mapping each tensor
//! name to its dtype, shape and byte range, then the tensor data. Byte ranges are relative
//! to the first byte after the header.

use crate::error::ModelError;
use dluth_core::DType;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

/// Where one tensor lives in the file. `start` and `end` are relative to the data section.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

/// A safetensors file mapped into memory, with every header entry checked against the file.
pub struct SafetensorsFile {
    mmap: memmap2::Mmap,
    #[cfg(target_os = "linux")]
    file: File,
    data_start: usize,
    tensors: BTreeMap<String, TensorInfo>,
}

/// One header entry exactly as the format describes it. Unsigned integer fields make the
/// JSON decoder refuse negative and fractional numbers for us.
#[derive(Deserialize)]
struct RawEntry {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

/// Far above any real header (a few megabytes for the largest models), and small enough
/// that a corrupt length field cannot make us parse gigabytes of JSON.
const MAX_HEADER: u64 = 100 * 1024 * 1024;

impl SafetensorsFile {
    pub fn open(path: &Path) -> Result<Self, ModelError> {
        let shown = path.display();
        let file = File::open(path).map_err(|e| ModelError::io(path, e))?;
        let file_len = file.metadata().map_err(|e| ModelError::io(path, e))?.len();
        if file_len < 8 {
            return Err(ModelError::Format(format!(
                "{shown}: {file_len} bytes is shorter than the 8-byte header length field"
            )));
        }
        // SAFETY: the mapping is read-only and private to this process. The remaining risk is
        // another process truncating the file after this point, which would fault on access;
        // model files are treated as immutable while the engine runs.
        let mmap = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| ModelError::io(path, e))?;
        // From here on the mapping's own length is the only size trusted. The size read above
        // can differ from it (a file replaced mid-open, a stale size on a network mount), and
        // every slice below is taken from the mapping.
        let mapped = mmap.len() as u64;
        if mapped < 8 {
            return Err(ModelError::Format(format!(
                "{shown}: {mapped} bytes is shorter than the 8-byte header length field"
            )));
        }

        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&mmap[..8]);
        let header_len = u64::from_le_bytes(len_bytes);
        // Compare against the bytes that remain, so a huge value cannot wrap around.
        if header_len > MAX_HEADER || header_len > mapped - 8 {
            return Err(ModelError::Format(format!(
                "{shown}: header length {header_len} exceeds the file ({mapped} bytes) or the {MAX_HEADER}-byte cap"
            )));
        }
        let data_start = 8 + header_len as usize;
        let data_len = mmap.len() - data_start;

        let header: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&mmap[8..data_start])
            .map_err(|e| ModelError::Format(format!("{shown}: header is not a JSON object: {e}")))?;

        let mut tensors = BTreeMap::new();
        for (name, value) in header {
            if name == "__metadata__" {
                continue;
            }
            let raw: RawEntry = serde_json::from_value(value)
                .map_err(|e| ModelError::Format(format!("{name}: bad header entry: {e}")))?;
            let dtype = DType::from_safetensors(&raw.dtype)
                .ok_or_else(|| ModelError::Unsupported(format!("{name}: dtype {}", raw.dtype)))?;

            let [start, end] = raw.data_offsets;
            if start > end {
                return Err(ModelError::Format(format!("{name}: data_offsets [{start}, {end}] are reversed")));
            }
            if end > data_len as u64 {
                return Err(ModelError::Format(format!(
                    "{name}: data_offsets [{start}, {end}] run past end of data ({data_len} bytes)"
                )));
            }
            // Both fit in usize now: they are no larger than the mapped data.
            let (start, end) = (start as usize, end as usize);

            let expected = raw
                .shape
                .iter()
                .try_fold(dtype.size_bytes() as u64, |acc, &dim| acc.checked_mul(dim))
                .ok_or_else(|| ModelError::Format(format!("{name}: shape {:?} overflows", raw.shape)))?;
            if expected != (end - start) as u64 {
                return Err(ModelError::Format(format!(
                    "{name}: {} bytes for shape {:?} {dtype:?}, expected {expected}",
                    end - start,
                    raw.shape
                )));
            }
            let shape =
                raw.shape.iter().map(|&d| usize::try_from(d)).collect::<Result<Vec<usize>, _>>().map_err(|_| {
                    ModelError::Format(format!(
                        "{name}: shape {:?} has a dimension too large for this machine",
                        raw.shape
                    ))
                })?;
            tensors.insert(name, TensorInfo { dtype, shape, start, end });
        }

        // No two tensors may share bytes. Empty tensors occupy nothing and cannot overlap.
        let mut ranges: Vec<(usize, usize, &str)> =
            tensors.iter().filter(|(_, t)| t.end > t.start).map(|(n, t)| (t.start, t.end, n.as_str())).collect();
        ranges.sort_unstable();
        for pair in ranges.windows(2) {
            if pair[1].0 < pair[0].1 {
                return Err(ModelError::Format(format!(
                    "tensors {} [{}, {}] and {} [{}, {}] overlap",
                    pair[0].2, pair[0].0, pair[0].1, pair[1].2, pair[1].0, pair[1].1
                )));
            }
        }

        Ok(Self {
            mmap,
            #[cfg(target_os = "linux")]
            file,
            data_start,
            tensors,
        })
    }

    pub fn tensors(&self) -> &BTreeMap<String, TensorInfo> {
        &self.tensors
    }

    /// The raw little-endian bytes of one tensor, borrowed from the mapping.
    pub fn bytes(&self, name: &str) -> Result<&[u8], ModelError> {
        let t = self.tensors.get(name).ok_or_else(|| ModelError::MissingTensor(name.to_string()))?;
        Ok(&self.mmap[self.data_start + t.start..self.data_start + t.end])
    }

    /// Advises the OS to drop clean file-backed pages for this shard mapping (`MADV_DONTNEED` on
    /// Unix, plus `POSIX_FADV_DONTNEED` on Linux to evict global file page cache), keeping
    /// unified-memory systems from thrashing page cache against GPU allocations.
    pub fn advise_dontneed(&self) {
        #[cfg(unix)]
        {
            // SAFETY: `self.mmap` is a read-only mapping of an immutable file, so `MADV_DONTNEED`
            // only evicts clean page-cache pages that re-fault identically from disk if read again.
            let _ = unsafe { self.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed) };
        }
        #[cfg(target_os = "linux")]
        {
            use std::os::fd::AsRawFd;
            const POSIX_FADV_DONTNEED: std::ffi::c_int = 4;
            extern "C" {
                fn posix_fadvise(
                    fd: std::ffi::c_int,
                    offset: i64,
                    len: i64,
                    advice: std::ffi::c_int,
                ) -> std::ffi::c_int;
            }
            // SAFETY: `self.file` is a valid open read-only descriptor; `offset = 0, len = 0`
            // advises the kernel to drop clean file page-cache pages without modifying the file.
            let _ = unsafe { posix_fadvise(self.file.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{safetensors_bytes, TempDir};

    fn open(header: &str, data: &[u8]) -> Result<SafetensorsFile, ModelError> {
        open_raw(&safetensors_bytes(header, data))
    }

    fn open_raw(bytes: &[u8]) -> Result<SafetensorsFile, ModelError> {
        let dir = TempDir::new();
        let p = dir.path().join("t.safetensors");
        std::fs::write(&p, bytes).unwrap();
        SafetensorsFile::open(&p)
    }

    fn format_message(r: Result<SafetensorsFile, ModelError>) -> String {
        match r {
            Err(ModelError::Format(m)) => m,
            Err(other) => panic!("expected a Format error, got {other:?}"),
            Ok(_) => panic!("expected a Format error, got a file"),
        }
    }

    #[test]
    fn reads_tensor_bytes_and_metadata() {
        let f = open(
            r#"{"__metadata__":{"format":"pt"},"a":{"dtype":"BF16","shape":[2],"data_offsets":[0,4]}}"#,
            &[0x80, 0x3F, 0x00, 0xC0],
        )
        .unwrap();
        let t = &f.tensors()["a"];
        assert_eq!((t.dtype, t.shape.clone()), (DType::BF16, vec![2]));
        assert_eq!(f.bytes("a").unwrap(), &[0x80, 0x3F, 0x00, 0xC0]);
        assert_eq!(f.tensors().len(), 1, "__metadata__ is not a tensor");
    }

    #[test]
    fn reads_the_second_of_two_tensors() {
        let f = open(
            r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"U8","shape":[3],"data_offsets":[2,5]}}"#,
            &[1, 2, 3, 4, 5],
        )
        .unwrap();
        assert_eq!(f.bytes("b").unwrap(), &[3, 4, 5]);
    }

    #[test]
    fn file_shorter_than_the_length_field_is_refused() {
        assert!(format_message(open_raw(&[1, 2, 3])).contains("8-byte"));
        assert!(format_message(open_raw(&[])).contains("8-byte"));
    }

    #[test]
    fn header_longer_than_file_is_refused_without_allocating() {
        let mut bytes = (u64::MAX / 2).to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert!(format_message(open_raw(&bytes)).contains("header length"));
        // u64::MAX would wrap if 8 were added to it before comparing.
        let mut bytes = u64::MAX.to_le_bytes().to_vec();
        bytes.extend_from_slice(b"{}");
        assert!(format_message(open_raw(&bytes)).contains("header length"));
    }

    #[test]
    fn header_over_the_size_cap_is_refused_even_when_the_file_is_that_large() {
        // A sparse file: the header length is honest, and over the cap.
        let dir = TempDir::new();
        let p = dir.path().join("big.safetensors");
        let claimed = MAX_HEADER + 1;
        let f = std::fs::File::create(&p).unwrap();
        std::io::Write::write_all(&mut &f, &claimed.to_le_bytes()).unwrap();
        f.set_len(8 + claimed).unwrap();
        drop(f);
        let m = format_message(SafetensorsFile::open(&p));
        assert!(m.contains("header length") && m.contains("cap"), "{m}");
    }

    #[test]
    fn deeply_nested_header_is_refused_without_overflowing_the_stack() {
        let header = format!("{{\"a\":{}{}}}", "[".repeat(100_000), "]".repeat(100_000));
        assert!(format_message(open(&header, &[])).contains("header"));
    }

    #[test]
    fn header_that_is_not_json_is_refused() {
        assert!(format_message(open("not json", &[])).contains("header"));
        assert!(format_message(open("[1,2]", &[])).contains("header"));
    }

    #[test]
    fn offsets_past_eof_are_refused() {
        let m = format_message(open(r#"{"a":{"dtype":"BF16","shape":[4],"data_offsets":[0,8]}}"#, &[0; 4]));
        assert!(m.contains("past end"), "{m}");
    }

    #[test]
    fn reversed_offsets_are_refused() {
        let m = format_message(open(r#"{"a":{"dtype":"U8","shape":[2],"data_offsets":[4,2]}}"#, &[0; 4]));
        assert!(m.contains('a'), "{m}");
    }

    #[test]
    fn size_must_match_shape_and_dtype() {
        let m = format_message(open(r#"{"a":{"dtype":"BF16","shape":[3],"data_offsets":[0,4]}}"#, &[0; 4]));
        assert!(m.contains("a:") && m.contains('6') && m.contains('4'), "{m}");
    }

    #[test]
    fn overlapping_ranges_are_refused() {
        let m = format_message(open(
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},"b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}}"#,
            &[0; 6],
        ));
        assert!(m.contains("overlap") && m.contains("a [0, 4]") && m.contains("b [2, 6]"), "{m}");
    }

    #[test]
    fn unknown_dtype_is_unsupported() {
        let r = open(r#"{"a":{"dtype":"Q4","shape":[2],"data_offsets":[0,1]}}"#, &[0; 1]);
        assert!(matches!(r, Err(ModelError::Unsupported(m)) if m.contains("Q4") && m.contains('a')));
    }

    #[test]
    fn safetensors_reads_i64_metadata() {
        let f = open(r#"{"a":{"dtype":"I64","shape":[2],"data_offsets":[0,16]}}"#, &[0; 16]).unwrap();
        let t = &f.tensors()["a"];
        assert_eq!((t.dtype, t.shape.clone()), (DType::I64, vec![2]));
        assert_eq!(f.bytes("a").unwrap().len(), 16);
    }

    #[test]
    fn missing_tensor_is_named() {
        let f = open(r#"{"a":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#, &[7]).unwrap();
        assert!(matches!(f.bytes("b"), Err(ModelError::MissingTensor(n)) if n == "b"));
    }

    #[test]
    fn entry_that_is_not_an_object_is_refused() {
        assert!(format_message(open(r#"{"a":7}"#, &[])).contains("a:"));
        assert!(format_message(open(r#"{"a":{"dtype":"U8","shape":[1]}}"#, &[0])).contains("a:"));
    }

    #[test]
    fn negative_or_fractional_offsets_are_refused() {
        assert!(
            format_message(open(r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[-1,4]}}"#, &[0; 4])).contains("a:")
        );
        assert!(
            format_message(open(r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4.5]}}"#, &[0; 8])).contains("a:")
        );
        assert!(
            format_message(open(r#"{"a":{"dtype":"U8","shape":[-4],"data_offsets":[0,4]}}"#, &[0; 4])).contains("a:")
        );
    }

    #[test]
    fn zero_sized_dimension_is_accepted_with_empty_bytes() {
        let f = open(
            r#"{"a":{"dtype":"BF16","shape":[0],"data_offsets":[0,0]},"b":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}"#,
            &[1, 2],
        )
        .unwrap();
        assert!(f.bytes("a").unwrap().is_empty());
        assert_eq!(f.bytes("b").unwrap(), &[1, 2]);
    }

    #[test]
    fn shape_product_overflow_is_refused() {
        let m = format_message(open(
            r#"{"a":{"dtype":"U8","shape":[4294967296,4294967296,4294967296],"data_offsets":[0,1]}}"#,
            &[0],
        ));
        assert!(m.contains("overflow"), "{m}");
    }

    #[test]
    fn missing_file_is_an_io_error_naming_the_path() {
        let dir = TempDir::new();
        let p = dir.path().join("absent.safetensors");
        let e = SafetensorsFile::open(&p).err().unwrap();
        assert!(matches!(e, ModelError::Io { .. }));
        assert!(e.to_string().contains("absent.safetensors"), "{e}");
    }
}

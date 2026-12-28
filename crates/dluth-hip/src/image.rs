//! Checks a kernel image before the HIP runtime sees it.
//!
//! `hipModuleLoadData` takes a bare pointer with no length and works out the extent of the
//! image from the image itself. A cut-off or made-up image would have it read past the end
//! of our slice. An unbundled HSACO is a 64-bit little-endian AMDGPU ELF file, so every
//! table, section, and segment extent it claims is verified against `image.len()` first.
//! Text images or non-AMDGPU binaries are refused outright: this engine only loads kernels
//! compiled ahead of time.

use crate::error::HipError;

/// ELF OS/ABI number for AMD HSA code objects (`ELFOSABI_AMDGPU_HSA`).
const ELFOSABI_AMDGPU_HSA: u8 = 64;
/// ELF machine number for AMD GPU device code (`EM_AMDGPU`).
const EM_AMDGPU: u16 = 224;
/// Section type of a section that occupies no bytes in the file (`SHT_NOBITS`).
const SHT_NOBITS: u32 = 8;
const ELF_HEADER: usize = 64;
const SECTION_ENTRY: usize = 64;
const SEGMENT_ENTRY: usize = 56;

fn bad<T>(why: impl Into<String>) -> Result<T, HipError> {
    Err(HipError::NotAnHsaco(why.into()))
}

fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    let mut raw = [0u8; 8];
    raw.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(raw)
}

/// The byte range `[start, start + len)` if it lies inside an image of `total` bytes.
fn range(start: u64, len: u64, total: usize) -> Option<(usize, usize)> {
    let end = start.checked_add(len)?;
    (end <= total as u64).then_some((start as usize, end as usize))
}

/// Accepts `image` only if it is a 64-bit little-endian AMDGPU HSA ELF file whose header
/// tables, sections, and segments all lie inside the slice.
///
/// This catches cut-off and corrupted images. It is not a defence against a hostile image:
/// whoever can supply a kernel image can supply a valid one that does anything.
pub(crate) fn check_hsaco(image: &[u8]) -> Result<(), HipError> {
    if image.len() < ELF_HEADER || image[..4] != *b"\x7fELF" {
        return bad("it is not an ELF file");
    }
    if image[4] != 2 || image[5] != 1 {
        return bad("it is not a 64-bit little-endian ELF file");
    }
    if image[7] != ELFOSABI_AMDGPU_HSA {
        return bad("it does not have the AMDGPU HSA OS/ABI");
    }
    if u16_at(image, 0x12) != EM_AMDGPU {
        return bad("it is not AMDGPU device code");
    }

    let tables = [
        ("section", u64_at(image, 0x28), u16_at(image, 0x3A), u16_at(image, 0x3C), SECTION_ENTRY),
        ("segment", u64_at(image, 0x20), u16_at(image, 0x36), u16_at(image, 0x38), SEGMENT_ENTRY),
    ];
    let sections = u16_at(image, 0x3C);
    if sections == 0 {
        return bad("it has no section table");
    }
    if u16_at(image, 0x3E) >= sections {
        return bad("its section name table index is outside the section table");
    }
    for (what, start, entry_size, count, expected) in tables {
        if count == 0 {
            continue;
        }
        if start < ELF_HEADER as u64 {
            return bad(format!("the {what} table overlaps the file header"));
        }
        if entry_size as usize != expected {
            return bad(format!("{what} table entries are {entry_size} bytes, expected {expected}"));
        }
        let Some((first, end)) = range(start, count as u64 * expected as u64, image.len()) else {
            return bad(format!("the {what} table runs past the end of the image"));
        };
        for (index, entry) in image[first..end].chunks_exact(expected).enumerate() {
            let (offset, size) = if what == "section" {
                if u32_at(entry, 0x28) >= sections as u32 {
                    return bad(format!("section {index} links to a section that does not exist"));
                }
                if u32_at(entry, 0x04) == SHT_NOBITS {
                    continue;
                }
                (u64_at(entry, 0x18), u64_at(entry, 0x20))
            } else {
                (u64_at(entry, 0x08), u64_at(entry, 0x20))
            };
            if range(offset, size, image.len()).is_none() {
                return bad(format!("{what} {index} runs past the end of the image"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::KERNELS_HSACO;

    fn reason(image: &[u8]) -> String {
        match check_hsaco(image) {
            Err(HipError::NotAnHsaco(why)) => why,
            other => panic!("expected NotAnHsaco, got {other:?}"),
        }
    }

    #[test]
    fn the_embedded_image_passes() {
        check_hsaco(KERNELS_HSACO).unwrap();
    }

    #[test]
    fn wrong_kinds_of_file_are_named() {
        assert!(reason(b"").contains("not an ELF"));
        assert!(reason(&[0u8; 64]).contains("not an ELF"));
        let mut wrong_abi = KERNELS_HSACO.to_vec();
        wrong_abi[7] = 0; // System V
        assert!(reason(&wrong_abi).contains("AMDGPU HSA OS/ABI"));
        let mut other_machine = KERNELS_HSACO.to_vec();
        other_machine[0x12..0x14].copy_from_slice(&62u16.to_le_bytes()); // x86-64
        assert!(reason(&other_machine).contains("not AMDGPU device code"));
        let mut wide = KERNELS_HSACO.to_vec();
        wide[4] = 1; // 32-bit class
        assert!(reason(&wide).contains("64-bit"));
    }

    #[test]
    fn a_section_that_claims_bytes_beyond_the_image_is_refused() {
        let mut image = KERNELS_HSACO.to_vec();
        let table = u64_at(&image, 0x28) as usize;
        let size_field = table + SECTION_ENTRY + 0x20;
        image[size_field..size_field + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(reason(&image).contains("section 1"));
    }

    #[test]
    fn a_segment_that_claims_bytes_beyond_the_image_is_refused() {
        let mut image = KERNELS_HSACO.to_vec();
        let table = u64_at(&image, 0x20) as usize;
        let size_field = table + SEGMENT_ENTRY + 0x20;
        image[size_field..size_field + 8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(reason(&image).contains("segment 1"));
    }

    #[test]
    fn headers_that_describe_no_usable_tables_are_refused() {
        let mut bare = KERNELS_HSACO[..ELF_HEADER].to_vec();
        bare[0x3C..0x3E].copy_from_slice(&0u16.to_le_bytes());
        bare[0x38..0x3A].copy_from_slice(&0u16.to_le_bytes());
        assert!(reason(&bare).contains("no section table"));

        let mut image = KERNELS_HSACO.to_vec();
        image[0x28..0x30].copy_from_slice(&0u64.to_le_bytes());
        assert!(reason(&image).contains("overlaps the file header"));

        let mut image = KERNELS_HSACO.to_vec();
        image[0x3A..0x3C].copy_from_slice(&32u16.to_le_bytes());
        assert!(reason(&image).contains("32 bytes"));

        let mut image = KERNELS_HSACO.to_vec();
        image[0x3E..0x40].copy_from_slice(&u16::MAX.to_le_bytes());
        assert!(reason(&image).contains("name table index"));

        let mut image = KERNELS_HSACO.to_vec();
        let link_field = u64_at(&image, 0x28) as usize + SECTION_ENTRY + 0x28;
        image[link_field..link_field + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(reason(&image).contains("section 1 links"));
    }

    #[test]
    fn a_table_that_starts_beyond_the_image_is_refused() {
        let mut image = KERNELS_HSACO.to_vec();
        let far = image.len() as u64;
        image[0x28..0x30].copy_from_slice(&far.to_le_bytes());
        assert!(reason(&image).contains("section table"));
    }
}

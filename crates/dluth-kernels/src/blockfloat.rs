//! Block-scaled weight rows and tiles: NVFP4 (4-bit, block-16 E4M3), MXFP4 (4-bit, block-32
//! UE8M0), MXFP8 (8-bit, block-32 UE8M0), and 2D block-scaled FP8 (32x32 UE8M0).
//!
//! All formats store small floats and share one scale among neighbours: 16 in NVFP4, 32 in
//! MXFP4 and MXFP8, and 32x32 tiles in DeepSeek-V4.1's dense FP8 layers. The formats are
//! described in "Pretraining Large Language Models with NVFP4" (arXiv 2509.25149) and
//! "Microscaling Data Formats for Deep Learning" (arXiv 2310.10537).

use dluth_core::{e2m1_to_f32, e4m3_to_f32, e8m0_to_f32, f32_to_e2m1, f32_to_e4m3, f32_to_ue8m0_ceil};
use rayon::prelude::*;

/// Weights per shared scale in an NVFP4 row (and in DeepSeek-V4.1 compressed KV FP4 blocks).
pub const NVFP4_BLOCK: usize = 16;
/// Weights per shared scale in an MXFP4 row (and in DeepSeek-V4.1 indexer FP4 blocks).
pub const MXFP4_BLOCK: usize = 32;
/// Weights per shared scale in an MXFP8 row.
pub const MXFP8_BLOCK: usize = 32;
/// Tile side length for 2D block-scaled FP8 weights (`[rows/32, cols/32]` UE8M0 scales).
pub const FP8_BLOCK2D: usize = 32;

/// One row of NVFP4 weights.
///
/// `codes` holds two 4-bit floats per byte, the earlier weight in the low four bits.
/// `scales` holds one 8-bit float per 16 weights. `factor` is one more multiplier shared
/// by a larger group (in Inkling checkpoints, one per expert).
#[derive(Clone, Copy)]
pub struct Nvfp4Row<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
    pub factor: f32,
}

/// One row of MXFP8 weights: one 8-bit float per weight, and one power-of-two scale
/// (stored as its exponent plus 127) per 32 weights.
#[derive(Clone, Copy)]
pub struct Mxfp8Row<'a> {
    pub values: &'a [u8],
    pub scales: &'a [u8],
}

/// One row of MXFP4 weights: two 4-bit E2M1 floats per byte (earlier weight in the low nibble),
/// and one power-of-two UE8M0 scale (`2^(code - 127)`) per 32 weights.
#[derive(Clone, Copy)]
pub struct Mxfp4Row<'a> {
    pub codes: &'a [u8],
    pub scales: &'a [u8],
}

fn check_mxfp4(row: &Mxfp4Row, width: usize) {
    assert!(
        row.codes.len() * 2 == width && row.scales.len() * MXFP4_BLOCK == width,
        "mxfp4 row: {} code bytes and {} scales do not describe {width} weights",
        row.codes.len(),
        row.scales.len()
    );
}

fn check_nvfp4(row: &Nvfp4Row, width: usize) {
    assert!(
        row.codes.len() * 2 == width && row.scales.len() * NVFP4_BLOCK == width,
        "nvfp4 row: {} code bytes and {} scales do not describe {width} weights",
        row.codes.len(),
        row.scales.len()
    );
}

fn check_mxfp8(row: &Mxfp8Row, width: usize) {
    assert!(
        row.values.len() == width && row.scales.len() * MXFP8_BLOCK == width,
        "mxfp8 row: {} values and {} scales do not describe {width} weights",
        row.values.len(),
        row.scales.len()
    );
}

/// Decodes a whole row: weight = (4-bit value x block scale) x factor.
///
/// The order of the two multiplications is part of the contract. It is the reference's
/// order, and folding the factor into the block scale first changes the last bit of some
/// weights, which the recorded checkpoint rows in the tests would catch.
pub fn decode_nvfp4_row(row: Nvfp4Row, out: &mut [f32]) {
    check_nvfp4(&row, out.len());
    let blocks = out.as_chunks_mut::<NVFP4_BLOCK>().0.iter_mut();
    let codes = row.codes.as_chunks::<{ NVFP4_BLOCK / 2 }>().0;
    for ((block, bytes), &scale) in blocks.zip(codes).zip(row.scales) {
        let scale = e4m3_to_f32(scale);
        for (pair, &byte) in block.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
            // (value x scale) x factor: the order is pinned by the recorded rows.
            pair[0] = e2m1_to_f32(byte & 0xF) * scale * row.factor;
            pair[1] = e2m1_to_f32(byte >> 4) * scale * row.factor;
        }
    }
}

/// Decodes a whole row: weight = 8-bit value x 2^(scale - 127).
pub fn decode_mxfp8_row(row: Mxfp8Row, out: &mut [f32]) {
    check_mxfp8(&row, out.len());
    let blocks = out.as_chunks_mut::<MXFP8_BLOCK>().0.iter_mut();
    let values = row.values.as_chunks::<MXFP8_BLOCK>().0;
    for ((block, values), &scale) in blocks.zip(values).zip(row.scales) {
        let scale = e8m0_to_f32(scale);
        for (o, &v) in block.iter_mut().zip(values) {
            *o = e4m3_to_f32(v) * scale;
        }
    }
}

/// Dot product of a row with `x` without decoding the row first. Each block is summed on
/// its small values and scaled once, which is also how a GPU kernel treats it.
pub fn dot_nvfp4_row(row: Nvfp4Row, x: &[f32]) -> f32 {
    check_nvfp4(&row, x.len());
    let blocks = x.as_chunks::<NVFP4_BLOCK>().0;
    let codes = row.codes.as_chunks::<{ NVFP4_BLOCK / 2 }>().0;
    let mut total = 0.0f32;
    for ((xs, bytes), &scale) in blocks.iter().zip(codes).zip(row.scales) {
        let mut partial = 0.0f32;
        for (pair, &byte) in xs.as_chunks::<2>().0.iter().zip(bytes) {
            partial += e2m1_to_f32(byte & 0xF) * pair[0] + e2m1_to_f32(byte >> 4) * pair[1];
        }
        total += partial * e4m3_to_f32(scale);
    }
    total * row.factor
}

/// Dot product of a row with `x` without decoding the row first.
pub fn dot_mxfp8_row(row: Mxfp8Row, x: &[f32]) -> f32 {
    check_mxfp8(&row, x.len());
    let blocks = x.as_chunks::<MXFP8_BLOCK>().0;
    let values = row.values.as_chunks::<MXFP8_BLOCK>().0;
    let mut total = 0.0f32;
    for ((xs, values), &scale) in blocks.iter().zip(values).zip(row.scales) {
        let partial: f32 = xs.iter().zip(values).map(|(&x, &v)| e4m3_to_f32(v) * x).sum();
        total += partial * e8m0_to_f32(scale);
    }
    total
}

/// Matrix times vector with the matrix stored as NVFP4 rows, one after another:
/// `cols / 2` code bytes and `cols / 16` scales per row. Rows are computed in parallel.
pub fn matvec_nvfp4(codes: &[u8], scales: &[u8], factor: f32, rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert!(
        rows > 0
            && cols.is_multiple_of(NVFP4_BLOCK)
            && codes.len() == rows * cols / 2
            && scales.len() == rows * cols / NVFP4_BLOCK
            && x.len() == cols
            && out.len() == rows,
        "matvec_nvfp4: {} code bytes, {} scales, x {}, out {} for {rows} x {cols}",
        codes.len(),
        scales.len(),
        x.len(),
        out.len()
    );
    out.par_iter_mut()
        .zip(codes.par_chunks_exact(cols / 2))
        .zip(scales.par_chunks_exact(cols / NVFP4_BLOCK))
        .for_each(|((o, codes), scales)| *o = dot_nvfp4_row(Nvfp4Row { codes, scales, factor }, x));
}

/// Matrix times vector with the matrix stored as MXFP8 rows, one after another:
/// `cols` values and `cols / 32` scales per row. Rows are computed in parallel.
pub fn matvec_mxfp8(values: &[u8], scales: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert!(
        rows > 0
            && cols.is_multiple_of(MXFP8_BLOCK)
            && values.len() == rows * cols
            && scales.len() == rows * cols / MXFP8_BLOCK
            && x.len() == cols
            && out.len() == rows,
        "matvec_mxfp8: {} values, {} scales, x {}, out {} for {rows} x {cols}",
        values.len(),
        scales.len(),
        x.len(),
        out.len()
    );
    out.par_iter_mut()
        .zip(values.par_chunks_exact(cols))
        .zip(scales.par_chunks_exact(cols / MXFP8_BLOCK))
        .for_each(|((o, values), scales)| *o = dot_mxfp8_row(Mxfp8Row { values, scales }, x));
}

/// Decodes a whole MXFP4 row: `weight = e2m1(code) * 2^(scale - 127)`.
pub fn decode_mxfp4_row(row: Mxfp4Row, out: &mut [f32]) {
    check_mxfp4(&row, out.len());
    let blocks = out.as_chunks_mut::<MXFP4_BLOCK>().0.iter_mut();
    let codes = row.codes.as_chunks::<{ MXFP4_BLOCK / 2 }>().0;
    for ((block, bytes), &scale) in blocks.zip(codes).zip(row.scales) {
        let scale = e8m0_to_f32(scale);
        for (pair, &byte) in block.as_chunks_mut::<2>().0.iter_mut().zip(bytes) {
            pair[0] = e2m1_to_f32(byte & 0xF) * scale;
            pair[1] = e2m1_to_f32(byte >> 4) * scale;
        }
    }
}

/// Dot product of an MXFP4 row with `x` without decoding the row first.
pub fn dot_mxfp4_row(row: Mxfp4Row, x: &[f32]) -> f32 {
    check_mxfp4(&row, x.len());
    let blocks = x.as_chunks::<MXFP4_BLOCK>().0;
    let codes = row.codes.as_chunks::<{ MXFP4_BLOCK / 2 }>().0;
    let mut total = 0.0f32;
    for ((xs, bytes), &scale) in blocks.iter().zip(codes).zip(row.scales) {
        let mut partial = 0.0f32;
        for (pair, &byte) in xs.as_chunks::<2>().0.iter().zip(bytes) {
            partial += e2m1_to_f32(byte & 0xF) * pair[0] + e2m1_to_f32(byte >> 4) * pair[1];
        }
        total += partial * e8m0_to_f32(scale);
    }
    total
}

/// Matrix times vector with the matrix stored as MXFP4 rows (`cols / 2` code bytes and
/// `cols / 32` UE8M0 scales per row). Rows are computed in parallel.
pub fn matvec_mxfp4(codes: &[u8], scales: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert!(
        rows > 0
            && cols.is_multiple_of(MXFP4_BLOCK)
            && codes.len() == rows * cols / 2
            && scales.len() == rows * cols / MXFP4_BLOCK
            && x.len() == cols
            && out.len() == rows,
        "matvec_mxfp4: {} code bytes, {} scales, x {}, out {} for {rows} x {cols}",
        codes.len(),
        scales.len(),
        x.len(),
        out.len()
    );
    out.par_iter_mut()
        .zip(codes.par_chunks_exact(cols / 2))
        .zip(scales.par_chunks_exact(cols / MXFP4_BLOCK))
        .for_each(|((o, codes), scales)| *o = dot_mxfp4_row(Mxfp4Row { codes, scales }, x));
}

/// Block-32 FP8 activation quantization with power-of-two UE8M0 scales.
///
/// Matches DeepSeek-V4.1's `act_quant(..., block_size=32, scale_fmt="ue8m0", scale_dtype=e8m0fnu)`:
/// each 32-element block clamps `amax` to at least `1e-4`, rounds `amax / 448` up to a power of
/// two, and quantizes `x / scale` to `F8_E4M3`.
pub fn act_quant_fp8_ue8m0(x: &[f32], out_q: &mut [u8], out_s: &mut [u8]) {
    assert!(
        !x.is_empty()
            && x.len().is_multiple_of(MXFP8_BLOCK)
            && out_q.len() == x.len()
            && out_s.len() == x.len() / MXFP8_BLOCK,
        "act_quant_fp8_ue8m0: x {}, q {}, s {}",
        x.len(),
        out_q.len(),
        out_s.len()
    );
    const FP8_MAX: f32 = 448.0;
    const FP8_MAX_INV: f32 = 1.0 / FP8_MAX;
    for ((xb, qb), sb) in x
        .as_chunks::<MXFP8_BLOCK>()
        .0
        .iter()
        .zip(out_q.as_chunks_mut::<MXFP8_BLOCK>().0.iter_mut())
        .zip(out_s.iter_mut())
    {
        let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-4);
        let code = f32_to_ue8m0_ceil(amax * FP8_MAX_INV);
        let scale = e8m0_to_f32(code);
        *sb = code;
        for (&v, q) in xb.iter().zip(qb.iter_mut()) {
            *q = f32_to_e4m3((v / scale).clamp(-FP8_MAX, FP8_MAX));
        }
    }
}

/// In-place block-32 FP8 UE8M0 quantize-then-dequantize (`act_quant(..., inplace=True)`).
pub fn act_quant_fp8_ue8m0_inplace(x: &mut [f32]) {
    assert!(!x.is_empty() && x.len().is_multiple_of(MXFP8_BLOCK), "act_quant_fp8_ue8m0_inplace: len {}", x.len());
    const FP8_MAX: f32 = 448.0;
    const FP8_MAX_INV: f32 = 1.0 / FP8_MAX;
    for xb in x.as_chunks_mut::<MXFP8_BLOCK>().0.iter_mut() {
        let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(1e-4);
        let scale = e8m0_to_f32(f32_to_ue8m0_ceil(amax * FP8_MAX_INV));
        for v in xb.iter_mut() {
            *v = e4m3_to_f32(f32_to_e4m3((*v / scale).clamp(-FP8_MAX, FP8_MAX))) * scale;
        }
    }
}

/// In-place block-32 FP4 E2M1 quantize-then-dequantize with UE8M0 scales (indexer Q and K).
///
/// Floors `amax` at `6 * 2^-126` to match DeepSeek-V4.1's `fp4_act_quant(..., block_size=32, e8m0fnu)`.
pub fn act_quant_fp4_ue8m0_inplace(x: &mut [f32]) {
    assert!(!x.is_empty() && x.len().is_multiple_of(MXFP4_BLOCK), "act_quant_fp4_ue8m0_inplace: len {}", x.len());
    const FP4_MAX: f32 = 6.0;
    const FP4_MAX_INV: f32 = 1.0 / FP4_MAX;
    let floor = 6.0 * 2.0f32.powi(-126);
    for xb in x.as_chunks_mut::<MXFP4_BLOCK>().0.iter_mut() {
        let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(floor);
        let scale = e8m0_to_f32(f32_to_ue8m0_ceil(amax * FP4_MAX_INV));
        for v in xb.iter_mut() {
            *v = e2m1_to_f32(f32_to_e2m1((*v / scale).clamp(-FP4_MAX, FP4_MAX))) * scale;
        }
    }
}

/// In-place block-16 FP4 E2M1 quantize-then-dequantize with E4M3 scales (compressed KV cache).
///
/// Floors `amax` at `6 * 2^-9` to match DeepSeek-V4.1's `fp4_act_quant(..., block_size=16, e4m3fn)`.
pub fn act_quant_fp4_e4m3_inplace(x: &mut [f32]) {
    assert!(!x.is_empty() && x.len().is_multiple_of(NVFP4_BLOCK), "act_quant_fp4_e4m3_inplace: len {}", x.len());
    const FP4_MAX: f32 = 6.0;
    let floor = 6.0 * 2.0f32.powi(-9);
    for xb in x.as_chunks_mut::<NVFP4_BLOCK>().0.iter_mut() {
        let amax = xb.iter().fold(0.0f32, |m, &v| m.max(v.abs())).max(floor);
        let scale = e4m3_to_f32(f32_to_e4m3(amax / FP4_MAX));
        for v in xb.iter_mut() {
            *v = e2m1_to_f32(f32_to_e2m1((*v / scale).clamp(-FP4_MAX, FP4_MAX))) * scale;
        }
    }
}

/// Decodes a 2D block-scaled FP8 weight matrix (`[rows, cols]` `F8_E4M3` with `[rows/32, cols/32]`
/// `F8_E8M0` scales) into row-major `f32`.
pub fn decode_fp8_block2d(values: &[u8], scales: &[u8], rows: usize, cols: usize, out: &mut [f32]) {
    assert!(
        rows > 0
            && cols > 0
            && rows.is_multiple_of(FP8_BLOCK2D)
            && cols.is_multiple_of(FP8_BLOCK2D)
            && values.len() == rows * cols
            && scales.len() == (rows / FP8_BLOCK2D) * (cols / FP8_BLOCK2D)
            && out.len() == rows * cols,
        "decode_fp8_block2d: {} values, {} scales, {} out for {rows} x {cols}",
        values.len(),
        scales.len(),
        out.len()
    );
    let col_blocks = cols / FP8_BLOCK2D;
    for r in 0..rows {
        let scale_row = &scales[(r / FP8_BLOCK2D) * col_blocks..(r / FP8_BLOCK2D + 1) * col_blocks];
        let val_row = &values[r * cols..(r + 1) * cols];
        let out_row = &mut out[r * cols..(r + 1) * cols];
        for ((ob, vb), &sc) in out_row
            .as_chunks_mut::<FP8_BLOCK2D>()
            .0
            .iter_mut()
            .zip(val_row.as_chunks::<FP8_BLOCK2D>().0.iter())
            .zip(scale_row)
        {
            let s = e8m0_to_f32(sc);
            for (o, &v) in ob.iter_mut().zip(vb) {
                *o = e4m3_to_f32(v) * s;
            }
        }
    }
}

/// Matrix times vector with a 2D `[32, 32]` block-scaled FP8 weight matrix and dynamic per-32
/// FP8 UE8M0 activation quantization, matching DeepSeek-V4.1's `fp8_gemm` reference.
pub fn matvec_fp8_block2d(values: &[u8], scales: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert!(
        rows > 0
            && cols > 0
            && rows.is_multiple_of(FP8_BLOCK2D)
            && cols.is_multiple_of(FP8_BLOCK2D)
            && values.len() == rows * cols
            && scales.len() == (rows / FP8_BLOCK2D) * (cols / FP8_BLOCK2D)
            && x.len() == cols
            && out.len() == rows,
        "matvec_fp8_block2d: {} values, {} scales, x {}, out {} for {rows} x {cols}",
        values.len(),
        scales.len(),
        x.len(),
        out.len()
    );
    let col_blocks = cols / FP8_BLOCK2D;
    let mut x_q = vec![0u8; cols];
    let mut x_s = vec![0u8; col_blocks];
    act_quant_fp8_ue8m0(x, &mut x_q, &mut x_s);
    out.par_iter_mut().enumerate().for_each(|(r, o)| {
        let scale_row = &scales[(r / FP8_BLOCK2D) * col_blocks..(r / FP8_BLOCK2D + 1) * col_blocks];
        let val_row = &values[r * cols..(r + 1) * cols];
        let mut total = 0.0f32;
        for (((xb, vb), &xs), &ws) in x_q
            .as_chunks::<FP8_BLOCK2D>()
            .0
            .iter()
            .zip(val_row.as_chunks::<FP8_BLOCK2D>().0.iter())
            .zip(&x_s)
            .zip(scale_row)
        {
            let partial: f32 = xb.iter().zip(vb).map(|(&a, &b)| e4m3_to_f32(a) * e4m3_to_f32(b)).sum();
            total += partial * e8m0_to_f32(xs) * e8m0_to_f32(ws);
        }
        *o = total;
    });
}

/// Matrix times vector with MXFP4 weights and dynamic per-32 FP8 UE8M0 activation quantization,
/// matching DeepSeek-V4.1's `fp4_gemm` reference.
pub fn matvec_mxfp4_quant_act(codes: &[u8], scales: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert!(
        rows > 0
            && cols.is_multiple_of(MXFP4_BLOCK)
            && codes.len() == rows * cols / 2
            && scales.len() == rows * cols / MXFP4_BLOCK
            && x.len() == cols
            && out.len() == rows,
        "matvec_mxfp4_quant_act: {} code bytes, {} scales, x {}, out {} for {rows} x {cols}",
        codes.len(),
        scales.len(),
        x.len(),
        out.len()
    );
    let col_blocks = cols / MXFP4_BLOCK;
    let mut x_q = vec![0u8; cols];
    let mut x_s = vec![0u8; col_blocks];
    act_quant_fp8_ue8m0(x, &mut x_q, &mut x_s);
    out.par_iter_mut().zip(codes.par_chunks_exact(cols / 2)).zip(scales.par_chunks_exact(col_blocks)).for_each(
        |((o, row_codes), row_scales)| {
            let mut total = 0.0f32;
            for (((xb, bytes), &xs), &ws) in x_q
                .as_chunks::<MXFP4_BLOCK>()
                .0
                .iter()
                .zip(row_codes.as_chunks::<{ MXFP4_BLOCK / 2 }>().0.iter())
                .zip(&x_s)
                .zip(row_scales)
            {
                let mut partial = 0.0f32;
                for (pair, &byte) in xb.as_chunks::<2>().0.iter().zip(bytes) {
                    partial +=
                        e2m1_to_f32(byte & 0xF) * e4m3_to_f32(pair[0]) + e2m1_to_f32(byte >> 4) * e4m3_to_f32(pair[1]);
                }
                total += partial * e8m0_to_f32(xs) * e8m0_to_f32(ws);
            }
            *o = total;
        },
    );
}

/// Quantizes row-major BF16 weights (`[rows, cols]`, `cols % 32 == 0`) into symmetric block-32
/// `Q8_0`: signed `i8` codes in `[-127, 127]` (`[rows, cols]`) and per-block `f32` scales
/// (`[rows, cols / 32]`). Uses IEEE round-ties-to-even to match GPU `rintf`.
pub fn quantize_bf16_to_q8(src_bf16: &[u8], rows: usize, cols: usize) -> (Vec<i8>, Vec<f32>) {
    assert!(cols.is_multiple_of(32), "quantize_bf16_to_q8: cols {cols} must be a multiple of 32");
    assert_eq!(src_bf16.len(), rows * cols * 2, "quantize_bf16_to_q8: byte length mismatch");
    let num_blocks = cols / 32;
    let mut codes = vec![0i8; rows * cols];
    let mut scales = vec![0.0f32; rows * num_blocks];
    let chunks = src_bf16.as_chunks::<2>().0;

    for r in 0..rows {
        let row_off = r * cols;
        for b in 0..num_blocks {
            let base = row_off + b * 32;
            let mut amax = 0.0f32;
            let mut vals = [0.0f32; 32];
            for i in 0..32 {
                let v = dluth_core::bf16_to_f32(u16::from_le_bytes(chunks[base + i]));
                vals[i] = v;
                amax = amax.max(v.abs());
            }
            let scale = if amax > 0.0 { amax / 127.0 } else { 0.0 };
            let inv_scale = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            scales[r * num_blocks + b] = scale;
            for i in 0..32 {
                let q = (vals[i] * inv_scale).round_ties_even().clamp(-127.0, 127.0) as i32;
                codes[base + i] = q as i8;
            }
        }
    }
    (codes, scales)
}

/// CPU reference matrix-vector multiply against block-32 symmetric `Q8_0` weights (`[rows, cols]`):
/// `out[r] = sum_{b} scales[r, b] * sum_{i=0..32} codes[r, b*32 + i] * x[b*32 + i]`.
pub fn matvec_q8(codes: &[i8], scales: &[f32], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    assert!(cols.is_multiple_of(32), "matvec_q8: cols {cols} must be a multiple of 32");
    let num_blocks = cols / 32;
    assert_eq!(codes.len(), rows * cols);
    assert_eq!(scales.len(), rows * num_blocks);
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);

    for (r, dst) in out.iter_mut().enumerate() {
        let row_off = r * cols;
        let sc_off = r * num_blocks;
        let mut acc = 0.0f32;
        for b in 0..num_blocks {
            let base = row_off + b * 32;
            let xb = b * 32;
            let mut dot = 0.0f32;
            for i in 0..32 {
                dot += (codes[base + i] as f32) * x[xb + i];
            }
            acc += dot * scales[sc_off + b];
        }
        *dst = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs 4-bit codes two to a byte, the earlier one in the low four bits.
    fn pack(codes: &[u8]) -> Vec<u8> {
        codes.chunks(2).map(|pair| pair[0] | (pair[1] << 4)).collect()
    }

    fn sample_nvfp4() -> (Vec<u8>, Vec<u8>, f32) {
        // Two blocks of 16. Codes 0..15 then 15..0; scales 1.0 (0x38) and 0.5 (0x30).
        let codes: Vec<u8> = (0..16).chain((0..16).rev()).collect();
        (pack(&codes), vec![0x38, 0x30], 0.25)
    }

    #[test]
    fn nvfp4_row_decodes_code_times_block_scale_times_factor() {
        let (codes, scales, factor) = sample_nvfp4();
        let mut out = [0.0f32; 32];
        decode_nvfp4_row(Nvfp4Row { codes: &codes, scales: &scales, factor }, &mut out);
        let values = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
        for i in 0..8 {
            assert_eq!(out[i], values[i] * 0.25, "element {i}");
            assert_eq!(out[8 + i], -values[i] * 0.25, "element {}", 8 + i);
            // Second block runs backwards and has half the scale.
            assert_eq!(out[31 - i], values[i] * 0.5 * 0.25, "element {}", 31 - i);
        }
    }

    #[test]
    fn low_nibble_is_the_earlier_weight() {
        // One byte 0x71: code 1 (0.5) first, then code 7 (6.0).
        let mut codes = vec![0u8; 8];
        codes[0] = 0x71;
        let mut out = [0.0f32; 16];
        decode_nvfp4_row(Nvfp4Row { codes: &codes, scales: &[0x38], factor: 1.0 }, &mut out);
        assert_eq!(&out[..3], &[0.5, 6.0, 0.0]);
    }

    #[test]
    fn mxfp8_row_decodes_value_times_power_of_two() {
        // One block of 32: element i is the 8-bit float with code i + 0x30; scale code 125 is 1/4.
        let values: Vec<u8> = (0..32).map(|i| 0x30 + i).collect();
        let mut out = [0.0f32; 32];
        decode_mxfp8_row(Mxfp8Row { values: &values, scales: &[125] }, &mut out);
        assert_eq!(out[0], 0.5 * 0.25);
        assert_eq!(out[8], 1.0 * 0.25);
        assert_eq!(out[12], 1.5 * 0.25);
        assert_eq!(out[16], 2.0 * 0.25);
    }

    #[test]
    fn dot_equals_decode_then_dot() {
        let (codes, scales, factor) = sample_nvfp4();
        let x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut w = [0.0f32; 32];
        decode_nvfp4_row(Nvfp4Row { codes: &codes, scales: &scales, factor }, &mut w);
        let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_nvfp4_row(Nvfp4Row { codes: &codes, scales: &scales, factor }, &x);
        assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "{got} vs {want}");

        let values: Vec<u8> = (0..64).map(|i| 0x20 + i).collect();
        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.11).cos()).collect();
        let mut w = [0.0f32; 64];
        decode_mxfp8_row(Mxfp8Row { values: &values, scales: &[127, 130] }, &mut w);
        let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_mxfp8_row(Mxfp8Row { values: &values, scales: &[127, 130] }, &x);
        assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "{got} vs {want}");
    }

    #[test]
    fn matvec_is_one_dot_product_per_row() {
        // Three rows of 32 weights each, in both formats.
        let codes: Vec<u8> = (0..48).map(|i| (i * 37 + 5) as u8).collect();
        let scales = [0x38, 0x30, 0x34, 0x3C, 0x38, 0x40];
        let x: Vec<f32> = (0..32).map(|i| (i as f32 * 0.21).sin()).collect();
        let mut out = [0.0f32; 3];
        matvec_nvfp4(&codes, &scales, 0.5, 3, 32, &x, &mut out);
        for r in 0..3 {
            let row =
                Nvfp4Row { codes: &codes[r * 16..(r + 1) * 16], scales: &scales[r * 2..(r + 1) * 2], factor: 0.5 };
            assert_eq!(out[r], dot_nvfp4_row(row, &x), "row {r}");
        }
        let values: Vec<u8> = (0..96).map(|i| 0x28 + (i % 40) as u8).collect();
        let scales = [127, 126, 125];
        matvec_mxfp8(&values, &scales, 3, 32, &x, &mut out);
        for r in 0..3 {
            let row = Mxfp8Row { values: &values[r * 32..(r + 1) * 32], scales: &scales[r..r + 1] };
            assert_eq!(out[r], dot_mxfp8_row(row, &x), "row {r}");
        }
    }

    #[test]
    #[should_panic(expected = "matvec_nvfp4")]
    fn matvec_checks_its_lengths() {
        let mut out = [0.0f32; 2];
        matvec_nvfp4(&[0; 16], &[0x38; 2], 1.0, 2, 32, &[0.0; 32], &mut out);
    }

    #[test]
    #[should_panic(expected = "matvec_mxfp8")]
    fn the_8_bit_matvec_checks_its_lengths_too() {
        let mut out = [0.0f32; 2];
        matvec_mxfp8(&[0; 32], &[127; 2], 2, 32, &[0.0; 32], &mut out);
    }

    #[test]
    #[should_panic(expected = "nvfp4 row")]
    fn nvfp4_lengths_must_agree() {
        let mut out = [0.0f32; 32];
        decode_nvfp4_row(Nvfp4Row { codes: &[0; 16], scales: &[0x38], factor: 1.0 }, &mut out);
    }

    #[test]
    #[should_panic(expected = "mxfp8 row")]
    fn mxfp8_lengths_must_agree() {
        let mut out = [0.0f32; 32];
        decode_mxfp8_row(Mxfp8Row { values: &[0; 32], scales: &[127, 127] }, &mut out);
    }

    #[test]
    fn mxfp4_row_decodes_and_dots_with_power_of_two_scales() {
        // Two blocks of 32 weights: block 0 has scale 2^0 (127), block 1 has scale 2^-2 (125).
        let raw_codes: Vec<u8> = (0..64).map(|i| (i % 16) as u8).collect();
        let packed = pack(&raw_codes);
        let scales = [127u8, 125u8];
        let mut w = [0.0f32; 64];
        decode_mxfp4_row(Mxfp4Row { codes: &packed, scales: &scales }, &mut w);
        assert_eq!(w[1], 0.5);
        assert_eq!(w[7], 6.0);
        assert_eq!(w[33], 0.5 * 0.25);
        assert_eq!(w[39], 6.0 * 0.25);

        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.19).sin()).collect();
        let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
        let got = dot_mxfp4_row(Mxfp4Row { codes: &packed, scales: &scales }, &x);
        assert!((got - want).abs() <= 1e-5 * want.abs().max(1.0), "{got} vs {want}");
    }

    #[test]
    fn fp8_block2d_decode_and_matvec_agree_with_dequantized_reference() {
        // 64 x 64 matrix = 2 x 2 tiles of 32x32 with distinct power-of-two scales.
        let values: Vec<u8> = (0..64 * 64).map(|i| 0x28 + (i % 40) as u8).collect();
        let scales = [125u8, 127, 126, 128];
        let mut w = vec![0.0f32; 64 * 64];
        decode_fp8_block2d(&values, &scales, 64, 64, &mut w);
        // Spot check all four tiles.
        assert_eq!(w[0], e4m3_to_f32(values[0]) * 0.25);
        assert_eq!(w[32], e4m3_to_f32(values[32]) * 1.0);
        assert_eq!(w[32 * 64], e4m3_to_f32(values[32 * 64]) * 0.5);
        assert_eq!(w[32 * 64 + 32], e4m3_to_f32(values[32 * 64 + 32]) * 2.0);

        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.13).cos()).collect();
        let mut x_deq = x.clone();
        act_quant_fp8_ue8m0_inplace(&mut x_deq);
        let mut out = vec![0.0f32; 64];
        matvec_fp8_block2d(&values, &scales, 64, 64, &x, &mut out);
        for r in 0..64 {
            let want: f32 = w[r * 64..(r + 1) * 64].iter().zip(&x_deq).map(|(a, b)| a * b).sum();
            assert!((out[r] - want).abs() <= 1e-4 * want.abs().max(1.0), "row {r}: {} vs {want}", out[r]);
        }
    }

    #[test]
    fn mxfp4_quant_act_matvec_agrees_with_dequantized_reference() {
        let codes: Vec<u8> = (0..3 * 32).map(|i| (i * 29 + 3) as u8).collect();
        let scales = [127u8, 126, 125, 128, 127, 124];
        let x: Vec<f32> = (0..64).map(|i| (i as f32 * 0.23).sin() * 2.0).collect();
        let mut x_deq = x.clone();
        act_quant_fp8_ue8m0_inplace(&mut x_deq);
        let mut out = [0.0f32; 3];
        matvec_mxfp4_quant_act(&codes, &scales, 3, 64, &x, &mut out);
        for r in 0..3 {
            let row = Mxfp4Row { codes: &codes[r * 32..(r + 1) * 32], scales: &scales[r * 2..(r + 1) * 2] };
            let want = dot_mxfp4_row(row, &x_deq);
            assert!((out[r] - want).abs() <= 1e-4 * want.abs().max(1.0), "row {r}: {} vs {want}", out[r]);
        }
    }

    #[test]
    fn fp4_activation_quantizers_preserve_exact_representables_and_handle_zeros() {
        let mut z = vec![0.0f32; 32];
        act_quant_fp4_ue8m0_inplace(&mut z);
        assert!(z.iter().all(|&v| v == 0.0));
        act_quant_fp4_e4m3_inplace(&mut z);
        assert!(z.iter().all(|&v| v == 0.0));

        // Exact E2M1 values scaled by 2.0 survive round-trip identically under both schemes.
        let orig: Vec<f32> = (0..32).map(|i| e2m1_to_f32((i % 16) as u8) * 2.0).collect();
        let mut a = orig.clone();
        act_quant_fp4_ue8m0_inplace(&mut a);
        assert_eq!(a, orig);
        let mut b = orig.clone();
        act_quant_fp4_e4m3_inplace(&mut b);
        assert_eq!(b, orig);
    }

    #[test]
    fn q8_quantize_and_matvec_agree_with_dequantized_reference() {
        let (rows, cols) = (4usize, 64usize);
        let mut w_bf16 = Vec::with_capacity(rows * cols * 2);
        let mut w_f32 = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let v = if r == 3 && c < 32 { 0.0f32 } else { ((r * 37 + c * 13) as f32 * 0.17).sin() * 1.5 };
                let bits = dluth_core::f32_to_bf16(v);
                w_bf16.extend_from_slice(&bits.to_le_bytes());
                w_f32.push(dluth_core::bf16_to_f32(bits));
            }
        }
        let (codes, scales) = quantize_bf16_to_q8(&w_bf16, rows, cols);
        assert_eq!(scales[3 * 2], 0.0, "all-zero block must produce zero scale");
        assert!(codes[3 * cols..3 * cols + 32].iter().all(|&q| q == 0));

        let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.11).cos()).collect();
        let mut out = vec![0.0f32; rows];
        matvec_q8(&codes, &scales, rows, cols, &x, &mut out);
        for r in 0..rows {
            let mut want = 0.0f32;
            for c in 0..cols {
                want += (codes[r * cols + c] as f32) * scales[r * (cols / 32) + (c / 32)] * x[c];
            }
            assert!((out[r] - want).abs() <= 1e-4, "row {r}: got {} want {want}", out[r]);
            let bf16_ref: f32 = w_f32[r * cols..(r + 1) * cols].iter().zip(&x).map(|(a, b)| a * b).sum();
            let w_norm: f32 = w_f32[r * cols..(r + 1) * cols].iter().map(|v| v * v).sum::<f32>().sqrt();
            let x_norm: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(
                (out[r] - bf16_ref).abs() <= 0.005 * w_norm * x_norm + 1e-5,
                "row {r}: Q8 {} vs BF16 {bf16_ref}",
                out[r]
            );
        }
    }
}

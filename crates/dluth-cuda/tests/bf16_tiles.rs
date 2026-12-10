//! A BF16 matrix times many vectors on the tensor cores against the CPU reference.
//! GPU tests; they need an NVIDIA GPU of the architecture the kernels were built for.

use dluth_core::{bf16_to_f32, f32_to_bf16, Backend, Buffer};
use dluth_cuda::bf16_tiles::Bf16Tiles;
use dluth_cuda::floats::Floats;
use dluth_cuda::matmat::Bf16Matrix;
use dluth_cuda::{CudaDevice, CudaError, Module};

/// A small deterministic generator, so the tests need no dependency for random numbers.
struct Lcg(u64);
impl Lcg {
    fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn bf16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|b| b.to_le_bytes()).collect()
}

fn upload(dev: &CudaDevice, bytes: &[u8]) -> Buffer {
    let buf = dev.alloc(bytes.len()).unwrap();
    dev.upload(&buf, bytes).unwrap();
    buf
}

fn download(dev: &CudaDevice, buf: &Buffer, floats: usize) -> Vec<f32> {
    dev.synchronize().unwrap();
    let mut bytes = vec![0u8; floats * 4];
    dev.download(buf, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

/// A value no product of these tests gives: what an output holds before a kernel writes it.
const UNTOUCHED: f32 = -123456.0;

/// The two BF16 values the kernel packs a float as: the nearest, and the nearest to what it
/// left. A finite value the host's rounding would take to infinity gives the largest BF16
/// first, with the rest carried by the second.
fn pieces(v: f32) -> (u16, u16) {
    let nearest = |v: f32| match f32_to_bf16(v) {
        0x7f80 if v.is_finite() => 0x7f7f,
        0xff80 if v.is_finite() => 0xff7f,
        bits => bits,
    };
    let low = nearest(v);
    let taken = bf16_to_f32(low);
    // Nothing is left of an infinity, and what is left of a value that is not a number stays
    // one, as `bf16_two` in common.cuh has it. A NaN is thus one in both pieces, at
    // whatever payload the subtraction gives it on each side.
    let left = if taken.is_finite() || v.is_nan() { v - taken } else { 0.0 };
    (low, nearest(left))
}

/// What the product multiplies an input as: its two pieces added, about 17 significant bits.
fn two_pieces(v: f32) -> f32 {
    let (low, high) = pieces(v);
    bf16_to_f32(low) + bf16_to_f32(high)
}

/// The largest BF16 value.
fn largest_bf16() -> f32 {
    bf16_to_f32(0x7f7f)
}

/// Packs `x` (`n` vectors of `cols`) and multiplies it by the `rows` by `cols` matrix that
/// starts `offset` bytes into `stored`. The output buffer has room for `spare` more floats
/// than the product fills, before and after it; all of it is returned.
fn product_with(
    dev: &CudaDevice,
    tiles: &Bf16Tiles,
    stored: &[u8],
    (rows, cols, offset): (usize, usize, usize),
    x: &[f32],
    n: usize,
    spare: usize,
) -> Vec<f32> {
    let (dw, dx) = (upload(dev, stored), upload(dev, &f32_bytes(x)));
    let packed = dev.alloc(Bf16Tiles::packed_bytes(cols, n)).unwrap();
    let dy = upload(dev, &f32_bytes(&vec![UNTOUCHED; n * rows + 2 * spare]));
    tiles.pack(Floats::first(&dx, n * cols), cols, n, &packed).unwrap();
    let y = Floats { buffer: &dy, at: spare, len: n * rows };
    tiles.product(Bf16Matrix { buffer: &dw, offset, rows, cols }, &packed, n, y).unwrap();
    let got = download(dev, &dy, n * rows + 2 * spare);
    for buf in [dw, dx, packed, dy] {
        dev.free(buf).unwrap();
    }
    got
}

/// One product on the device against the CPU reference, vector by vector, at the start of a
/// buffer and 32 bytes into one.
///
/// The inputs go in as their two BF16 pieces, so the reference is `matvec_bf16` run on the
/// sum of those pieces. The two add a row's products in different orders, so they are not
/// bit-identical. The bar is the one the kernel for small batches is held to (see
/// `matmat_bf16.rs`): 16 times what the roundings of the additions come to when they add up
/// like a random walk, relative to the sum of the products' sizes. A block adds two pieces of
/// every column, so there are twice as many additions as columns. Nothing else may differ.
fn check(dev: &CudaDevice, tiles: &Bf16Tiles, shape: (usize, usize), n: usize, seed: u64) {
    let (rows, cols) = shape;
    let mut rng = Lcg(seed);
    let bits: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(rng.next_f32() * 0.05)).collect();
    let w_bytes = bf16_bytes(&bits);
    // Inputs of every size a float's 24 bits can tell apart from its neighbours.
    let x: Vec<f32> = (0..n * cols).map(|_| rng.next_f32() * 3.0).collect();
    // The matrix at the start of a buffer and 32 bytes into another, both 32-byte aligned.
    let at_zero = w_bytes.clone();
    let mut at_thirty_two = vec![0u8; 32];
    at_thirty_two.extend_from_slice(&w_bytes);
    let spare = 40;
    for (stored, offset) in [(&at_zero, 0usize), (&at_thirty_two, 32)] {
        let got = product_with(dev, tiles, stored, (rows, cols, offset), &x, n, spare);
        let mut want = vec![0.0f32; rows];
        for v in 0..n {
            // The vector as the two pieces add up, and how much the pieces themselves weigh,
            // which is what the accumulators add.
            let mut xv = vec![0.0f32; cols];
            let mut weight = vec![0.0f32; cols];
            for c in 0..cols {
                let (low, high) = pieces(x[v * cols + c]);
                let (l, h) = (bf16_to_f32(low), bf16_to_f32(high));
                xv[c] = l + h;
                weight[c] = l.abs() + h.abs();
            }
            dluth_kernels::cpu::matvec_bf16(&w_bytes, rows, cols, &xv, &mut want);
            for r in 0..rows {
                let size: f32 = (0..cols).map(|c| bf16_to_f32(bits[r * cols + c]).abs() * weight[c]).sum();
                let bound = 16.0 * ((2 * cols + 1) as f32).sqrt() * (f32::EPSILON / 2.0) * size;
                let g = got[spare + v * rows + r];
                assert!(
                    (g - want[r]).abs() <= bound,
                    "{rows} x {cols} at byte {offset}, {n} vectors: vector {v} row {r}: {g} vs {} (bound {bound})",
                    want[r]
                );
            }
        }
        // Nothing before the first output or after the last was written.
        let outside = got[..spare].iter().chain(&got[spare + n * rows..]);
        assert!(
            outside.clone().all(|v| *v == UNTOUCHED),
            "{rows} x {cols} at byte {offset}, {n} vectors: wrote outside the output"
        );
    }
}

#[test]
fn matches_the_cpu_reference_for_every_shape_and_number_of_vectors() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    let mut seed = 1;
    // The tiny model's and the real model's shapes: one tile of columns and many, a sink
    // smaller than a block, rows that are a block, more than one and not whole blocks, the
    // key and value projections, the query projection and the output product.
    for (rows, cols) in [(1, 16), (8, 32), (24, 2304), (128, 32), (130, 48), (1024, 2304), (3072, 2304), (2304, 3072)] {
        // A vector, groups less one and more one, whole groups, and several groups and a part.
        for n in [1, 15, 31, 32, 63, 64, 65, 129, 256] {
            seed += 1;
            check(&dev, &tiles, (rows, cols), n, seed);
        }
    }
}

#[test]
fn matches_the_cpu_reference_on_the_real_models_shapes() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    // The query, key and output projections, the relative-position vectors, the sinks, the
    // router and a convolution's taps, for a sweep of 300 positions; and the widest sweep.
    for (i, (rows, cols)) in
        [(3072, 2304), (1024, 2304), (2304, 3072), (384, 2304), (24, 2304), (128, 2304), (32, 2304)].iter().enumerate()
    {
        check(&dev, &tiles, (*rows, *cols), 300, 50 + i as u64);
    }
    check(&dev, &tiles, (384, 2304), 1024, 70);
}

/// A matrix with a single weight of one in each row passes one input through to each output
/// as its two BF16 pieces added: one value an input would be 8 bits where this is 17. A value
/// beyond the largest BF16 gives the largest first, with the rest carried by the second.
#[test]
fn an_input_goes_in_as_two_bf16_values() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    let (rows, cols, n) = (48, 48, 70);
    // Row r takes column (r * 7 + 3) % cols.
    let column = |r: usize| (r * 7 + 3) % cols;
    let mut bits = vec![0u16; rows * cols];
    for r in 0..rows {
        bits[r * cols + column(r)] = f32_to_bf16(1.0);
    }
    let mut rng = Lcg(11);
    // Floats that use all 24 bits, from tiny to nearly the largest a float holds.
    let sizes = [1.0f32, 1e-3, 1e3, 1e-30, 1e30, 3e38];
    let mut x: Vec<f32> = (0..n * cols).map(|i| rng.next_f32() * sizes[i % sizes.len()]).collect();
    x[2] = 1.0;
    // Values a single BF16 cannot hold: far below half an ulp of 1.0, exactly half of it (a
    // tie, which rounds to the even neighbour), and a tie at the next power of two.
    x[3] = 1.0 + f32::EPSILON;
    x[4] = 1.0 + 1.0 / 512.0;
    x[5] = 1.0 + 1.0 / 256.0 + 1.0 / 512.0;
    x[6] = 0.0;
    x[7] = -x[3];
    // Beyond the largest BF16 (about 3.39e38) there is no nearest: the largest it is.
    let beyond = [f32::MAX, -f32::MAX, largest_bf16() * (1.0 + 1e-4), -largest_bf16() * (1.0 + 3e-3)];
    for (i, value) in beyond.iter().enumerate() {
        x[cols + i] = *value;
    }
    let got = product_with(&dev, &tiles, &bf16_bytes(&bits), (rows, cols, 0), &x, n, 0);
    for v in 0..n {
        for r in 0..rows {
            let (g, want) = (got[v * rows + r], two_pieces(x[v * cols + column(r)]));
            assert!(g == want, "vector {v} row {r}: {g:e} came out for an input of {want:e}");
        }
    }
}

/// An input below the ordinary float range goes in as its two pieces, BF16's own subnormals
/// included, and they come back added exactly: this hardware does not flush them. What such
/// an input loses is its two pieces' rounding, and less than the smallest ordinary float.
#[test]
fn an_input_below_the_ordinary_range_comes_back_as_its_two_pieces() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    let (rows, cols, n) = (16, 16, 40);
    let mut bits = vec![0u16; rows * cols];
    for r in 0..rows {
        bits[r * cols + r] = f32_to_bf16(1.0);
    }
    let mut rng = Lcg(13);
    // The smallest ordinary float, halves and 64ths of it (BF16 values below the ordinary
    // range), values that round up and down between two of those, and values below all of
    // them, which round to zero.
    let sizes = [
        f32::MIN_POSITIVE,
        f32::MIN_POSITIVE / 2.0,
        f32::MIN_POSITIVE / 64.0,
        f32::MIN_POSITIVE / 128.0,
        5e-41,
        9.2e-41,
        1e-40,
        1e-42,
        1e-45,
    ];
    let x: Vec<f32> = (0..n * cols).map(|i| rng.next_f32() * sizes[i % sizes.len()]).collect();
    let got = product_with(&dev, &tiles, &bf16_bytes(&bits), (rows, cols, 0), &x, n, 0);
    // The test is about something: some of these inputs are below the ordinary range and
    // above zero, so their rounding is the only thing between them and the output.
    let mut below = 0;
    for v in 0..n {
        for r in 0..rows {
            let (g, want) = (got[v * rows + r], two_pieces(x[v * cols + r]));
            assert!(g == want, "vector {v} row {r}: {g:e} came out for an input of {want:e}");
            if want != 0.0 && want.abs() < f32::MIN_POSITIVE {
                below += 1;
            }
        }
    }
    assert!(below > 0, "no input was below the ordinary range and above zero");
}

#[test]
fn what_is_not_a_number_stays_so_and_an_infinity_stays_infinite() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    let (rows, cols, n) = (16, 16, 3);
    // Every weight is one, so each output is the sum of its vector's inputs.
    let bits = vec![f32_to_bf16(1.0); rows * cols];
    let mut x = vec![1.0f32; n * cols];
    x[5] = f32::NAN;
    x[cols + 7] = f32::INFINITY;
    x[2 * cols + 9] = f32::NEG_INFINITY;
    let got = product_with(&dev, &tiles, &bf16_bytes(&bits), (rows, cols, 0), &x, n, 0);
    for r in 0..rows {
        assert!(got[r].is_nan(), "row {r}: {} for a vector with something that is not a number", got[r]);
        assert!(got[rows + r] == f32::INFINITY, "row {r}: {} for a vector with an infinity", got[rows + r]);
        assert!(got[2 * rows + r] == f32::NEG_INFINITY, "row {r}: {}", got[2 * rows + r]);
    }
}

#[test]
fn one_packing_serves_several_matrices_of_one_buffer() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    // Three matrices of 32 columns stacked in one buffer: 16, 5 and 20 rows.
    let (cols, n) = (32usize, 40usize);
    let shapes = [16usize, 5, 20];
    let mut rng = Lcg(21);
    let bits: Vec<u16> = (0..shapes.iter().sum::<usize>() * cols).map(|_| f32_to_bf16(rng.next_f32() * 0.5)).collect();
    let stored = bf16_bytes(&bits);
    let x: Vec<f32> = (0..n * cols).map(|_| rng.next_f32() * 2.0).collect();
    // Every vector as its two pieces add up, and how much the pieces themselves weigh.
    let (mut rounded, mut weighed) = (vec![0.0f32; n * cols], vec![0.0f32; n * cols]);
    for (i, v) in x.iter().enumerate() {
        let (low, high) = pieces(*v);
        let (l, h) = (bf16_to_f32(low), bf16_to_f32(high));
        rounded[i] = l + h;
        weighed[i] = l.abs() + h.abs();
    }
    let (dw, dx) = (upload(&dev, &stored), upload(&dev, &f32_bytes(&x)));
    let packed = dev.alloc(Bf16Tiles::packed_bytes(cols, n)).unwrap();
    tiles.pack(Floats::first(&dx, n * cols), cols, n, &packed).unwrap();
    let mut first_row = 0;
    for rows in shapes {
        let dy = dev.alloc(n * rows * 4).unwrap();
        let w = Bf16Matrix { buffer: &dw, offset: first_row * cols * 2, rows, cols };
        tiles.product(w, &packed, n, Floats::first(&dy, n * rows)).unwrap();
        let got = download(&dev, &dy, n * rows);
        let mine = &stored[first_row * cols * 2..(first_row + rows) * cols * 2];
        let mut want = vec![0.0f32; rows];
        for v in 0..n {
            let xv = &rounded[v * cols..(v + 1) * cols];
            dluth_kernels::cpu::matvec_bf16(mine, rows, cols, xv, &mut want);
            for r in 0..rows {
                let size: f32 = (0..cols)
                    .map(|c| bf16_to_f32(bits[(first_row + r) * cols + c]).abs() * weighed[v * cols + c])
                    .sum();
                let bound = 16.0 * ((2 * cols + 1) as f32).sqrt() * (f32::EPSILON / 2.0) * size;
                let g = got[v * rows + r];
                assert!(
                    (g - want[r]).abs() <= bound,
                    "the matrix of {rows} rows: vector {v} row {r}: {g} vs {}",
                    want[r]
                );
            }
        }
        dev.free(dy).unwrap();
        first_row += rows;
    }
    for buf in [dw, dx, packed] {
        dev.free(buf).unwrap();
    }
}

/// Packs `n` vectors of `cols` into a buffer poisoned with 0xFF, and checks every half of the
/// packed form: the two pieces of a vector that exists, zeros past the last.
fn check_packed_layout(dev: &CudaDevice, tiles: &Bf16Tiles<'_>, cols: usize, n: usize, seed: u64) {
    let mut rng = Lcg(seed);
    let x: Vec<f32> = (0..n * cols).map(|_| rng.next_f32() * 3.0).collect();
    let dx = upload(dev, &f32_bytes(&x));
    let packed = dev.alloc(Bf16Tiles::packed_bytes(cols, n)).unwrap();
    // A buffer as the pool might give one back: every byte of it set, so a place the packer
    // does not write cannot pass for a zero.
    dev.upload(&packed, &vec![0xFFu8; Bf16Tiles::packed_bytes(cols, n)]).unwrap();
    tiles.pack(Floats::first(&dx, n * cols), cols, n, &packed).unwrap();
    dev.synchronize().unwrap();
    let mut bytes = vec![0u8; Bf16Tiles::packed_bytes(cols, n)];
    dev.download(&packed, &mut bytes).unwrap();
    let halfs: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
    let group = 64;
    let block = n.div_ceil(group) * cols * group;
    for v in 0..n.div_ceil(group) * group {
        for c in 0..cols {
            let want = if v < n { pieces(x[v * cols + c]) } else { (0, 0) };
            let at = ((v / group) * cols + c) * group + (v % group);
            assert_eq!((halfs[at], halfs[block + at]), want, "{cols} columns, {n} vectors, vector {v} column {c}");
        }
    }
    for buf in [dx, packed] {
        dev.free(buf).unwrap();
    }
}

/// The packed form is the two pieces of every vector side by side, the second piece's block
/// after the first's: what the product's tiles read. A vector past the last is zeros, and the
/// grid covers whole groups, so a last group of one vector writes all sixty-four.
#[test]
fn the_packed_form_is_the_two_pieces_side_by_side() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    // A whole group, one vector past it, a group of fewer, and the smallest matrix.
    for (cols, n, seed) in [(48usize, 64usize, 31u64), (48, 65, 32), (48, 70, 33), (48, 31, 34), (16, 1, 35)] {
        check_packed_layout(&dev, &tiles, cols, n, seed);
    }
}

#[test]
fn requests_the_kernels_cannot_take_are_refused() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    assert!(Bf16Tiles::takes(16) && Bf16Tiles::takes(2304) && !Bf16Tiles::takes(0) && !Bf16Tiles::takes(24));
    let (rows, cols, n) = (8usize, 32usize, 40usize);
    let dw = dev.alloc(rows * cols * 2 + 64).unwrap();
    let dx = dev.alloc(n * cols * 4).unwrap();
    let dy = dev.alloc(n * rows * 4).unwrap();
    let packed = dev.alloc(Bf16Tiles::packed_bytes(cols, n)).unwrap();
    let small = dev.alloc(Bf16Tiles::packed_bytes(cols, n) - 2).unwrap();
    let x = Floats::first(&dx, n * cols);
    let y = Floats::first(&dy, n * rows);
    let w = |rows, cols, offset| Bf16Matrix { buffer: &dw, offset, rows, cols };
    for (what, result) in [
        ("packing no vectors", tiles.pack(Floats::first(&dx, 0), cols, 0, &packed)),
        ("packing no columns", tiles.pack(Floats::first(&dx, 0), 0, n, &packed)),
        ("packing columns that are not whole tiles", tiles.pack(Floats::first(&dx, n * 24), 24, n, &packed)),
        ("packing more vectors than the input holds", tiles.pack(Floats::first(&dx, n * cols), cols, n + 1, &packed)),
        ("packing into too small a buffer", tiles.pack(x, cols, n, &small)),
        ("packing into the inputs' own buffer", tiles.pack(x, cols, n, &dx)),
        ("a product from too small a packed buffer", tiles.product(w(rows, cols, 0), &small, n, y)),
        ("a product of no columns", tiles.product(w(rows, 0, 0), &packed, n, y)),
        ("more rows than the buffer holds", tiles.product(w(rows + 2, cols, 0), &packed, n, y)),
        ("an offset that pushes the matrix out", tiles.product(w(rows, cols, 96), &packed, n, y)),
        ("an offset past the far end of the buffer", tiles.product(w(rows, cols, usize::MAX), &packed, n, y)),
        ("an offset that is not 32-byte aligned", tiles.product(w(rows, cols, 16), &packed, n, y)),
        ("an empty matrix", tiles.product(w(0, cols, 0), &packed, n, y)),
        ("an output that is too short", tiles.product(w(rows, cols, 0), &packed, n, Floats::first(&dy, n * rows - 1))),
        (
            "an output in the packed inputs' buffer",
            tiles.product(w(rows, cols, 0), &packed, n, Floats::first(&packed, n * rows)),
        ),
        ("an output in the weights' buffer", tiles.product(w(rows, cols, 0), &packed, 1, Floats::first(&dw, rows))),
    ] {
        assert!(matches!(result, Err(CudaError::Refused(_))), "{what} was not refused");
    }
    // What is asked for properly is done.
    tiles.pack(x, cols, n, &packed).unwrap();
    tiles.product(w(rows, cols, 32), &packed, n, y).unwrap();
    dev.synchronize().unwrap();
}

#[test]
fn product_wide_matches_product_and_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    let mut seed = 700u64;
    for (rows, cols) in [(64usize, 16usize), (64, 48), (64, 64), (129, 96), (256, 128), (320, 256)] {
        for n in [65usize, 128, 129, 256] {
            seed += 1;
            let mut rng = Lcg(seed);
            let bits: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(rng.next_f32() * 0.1)).collect();
            let w_bytes: Vec<u8> = bits.iter().flat_map(|b| b.to_le_bytes()).collect();
            let x: Vec<f32> = (0..n * cols).map(|_| rng.next_f32() * 2.0).collect();

            let dw = upload(&dev, &w_bytes);
            let dx = upload(&dev, &f32_bytes(&x));
            let packed = dev.alloc(Bf16Tiles::packed_bytes(cols, n)).unwrap();
            let dy_ref = dev.alloc(n * rows * 4).unwrap();
            let dy_wide = dev.alloc(n * rows * 4).unwrap();

            tiles.pack(Floats::first(&dx, n * cols), cols, n, &packed).unwrap();
            tiles
                .product(
                    Bf16Matrix { buffer: &dw, offset: 0, rows, cols },
                    &packed,
                    n,
                    Floats::first(&dy_ref, n * rows),
                )
                .unwrap();
            tiles
                .product_wide(
                    Bf16Matrix { buffer: &dw, offset: 0, rows, cols },
                    &packed,
                    n,
                    Floats::first(&dy_wide, n * rows),
                )
                .unwrap();
            dev.synchronize().unwrap();

            let mut ref_b = vec![0u8; n * rows * 4];
            let mut wide_b = vec![0u8; n * rows * 4];
            dev.download(&dy_ref, &mut ref_b).unwrap();
            dev.download(&dy_wide, &mut wide_b).unwrap();
            let ref_f: Vec<f32> = ref_b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            let wide_f: Vec<f32> = wide_b.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
            for (i, (&a, &b)) in ref_f.iter().zip(&wide_f).enumerate() {
                assert!((a - b).abs() <= 1e-4, "product_wide ({rows}x{cols}, n={n}) idx {i}: wide {b} vs product {a}");
            }
            for buf in [dw, dx, packed, dy_ref, dy_wide] {
                dev.free(buf).unwrap();
            }
        }
    }
    assert_eq!(dev.live_buffers(), 0);
}

#[test]
fn product_wide_1p_matches_once_rounded_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    let mut seed = 900u64;
    let spare = 16usize;
    for (rows, cols) in [(64usize, 16usize), (129, 48), (192, 128)] {
        for n in [1usize, 65, 129] {
            seed += 1;
            let mut rng = Lcg(seed);
            let bits: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(rng.next_f32() * 0.1)).collect();
            let w_bytes = bf16_bytes(&bits);
            let x: Vec<f32> = (0..n * cols).map(|_| rng.next_f32() * 2.0).collect();

            let dw = upload(&dev, &w_bytes);
            let dx = upload(&dev, &f32_bytes(&x));
            let packed = dev.alloc(Bf16Tiles::packed_bytes(cols, n)).unwrap();
            let dy = upload(&dev, &f32_bytes(&vec![UNTOUCHED; n * rows + 2 * spare]));

            tiles.pack(Floats::first(&dx, n * cols), cols, n, &packed).unwrap();
            tiles
                .product_wide_1p(
                    Bf16Matrix { buffer: &dw, offset: 0, rows, cols },
                    &packed,
                    n,
                    Floats { buffer: &dy, at: spare, len: n * rows },
                )
                .unwrap();
            let got = download(&dev, &dy, n * rows + 2 * spare);

            let mut want = vec![0.0f32; rows];
            for v in 0..n {
                let xv: Vec<f32> = (0..cols).map(|c| bf16_to_f32(pieces(x[v * cols + c]).0)).collect();
                dluth_kernels::cpu::matvec_bf16(&w_bytes, rows, cols, &xv, &mut want);
                for r in 0..rows {
                    let size: f32 = (0..cols).map(|c| bf16_to_f32(bits[r * cols + c]).abs() * xv[c].abs()).sum();
                    let bound = 16.0 * ((cols + 1) as f32).sqrt() * (f32::EPSILON / 2.0) * size;
                    let g = got[spare + v * rows + r];
                    assert!(
                        (g - want[r]).abs() <= bound,
                        "product_wide_1p ({rows}x{cols}, n={n}) v={v} r={r}: {g} vs {} (bound {bound})",
                        want[r]
                    );
                }
            }
            assert!(
                got[..spare].iter().chain(&got[spare + n * rows..]).all(|&v| v == UNTOUCHED),
                "product_wide_1p ({rows}x{cols}, n={n}) wrote outside output"
            );
            for buf in [dw, dx, packed, dy] {
                dev.free(buf).unwrap();
            }
        }
    }
    assert_eq!(dev.live_buffers(), 0);
}

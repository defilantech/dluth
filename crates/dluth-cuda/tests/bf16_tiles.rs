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

/// Packs `x` (`n` vectors of `cols`) and multiplies it by the `rows` by `cols` matrix that
/// starts `offset` bytes into `stored`. The output buffer has room for `spare` more floats
/// than the product fills, before and after it; all of it is returned.
fn product(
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

/// One product on the device against the CPU reference, vector by vector.
///
/// The two add a row's products in different orders, so they are not bit-identical. The bar
/// is the one the kernel for small batches is held to (see `matmat_bf16.rs`): 16 times what
/// the roundings of `cols` additions come to when they add up like a random walk, relative
/// to the sum of the products' sizes. Nothing else may differ: the weights go in as stored
/// and the inputs exactly.
fn check(dev: &CudaDevice, tiles: &Bf16Tiles, shape: (usize, usize), n: usize, seed: u64) {
    let (rows, cols) = shape;
    let mut rng = Lcg(seed);
    let bits: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(rng.next_f32() * 0.05)).collect();
    let w_bytes = bf16_bytes(&bits);
    // Inputs of every size a float's 24 bits can tell apart from its neighbours.
    let x: Vec<f32> = (0..n * cols).map(|_| rng.next_f32() * 3.0).collect();
    let spare = 40;
    let got = product(dev, tiles, &w_bytes, (rows, cols, 0), &x, n, spare);
    let mut want = vec![0.0f32; rows];
    for v in 0..n {
        let xv = &x[v * cols..(v + 1) * cols];
        dluth_kernels::cpu::matvec_bf16(&w_bytes, rows, cols, xv, &mut want);
        for r in 0..rows {
            let size: f32 = (0..cols).map(|c| (bf16_to_f32(bits[r * cols + c]) * xv[c]).abs()).sum();
            let bound = 16.0 * ((cols + 1) as f32).sqrt() * (f32::EPSILON / 2.0) * size;
            let g = got[spare + v * rows + r];
            assert!(
                (g - want[r]).abs() <= bound,
                "{rows} x {cols}, {n} vectors: vector {v} row {r}: {g} vs {} (bound {bound})",
                want[r]
            );
        }
    }
    // Nothing before the first output or after the last was written.
    let outside = got[..spare].iter().chain(&got[spare + n * rows..]);
    assert!(outside.clone().all(|v| *v == UNTOUCHED), "{rows} x {cols}, {n} vectors: wrote outside the output");
}

#[test]
fn matches_the_cpu_reference_for_every_shape_and_number_of_vectors() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    let mut seed = 1;
    // One tile of columns and many; rows that are one strip, a whole set of strips, more
    // than a set, and not whole strips (1, 4, 17, 24, 70); the tiny model's shapes.
    for (rows, cols) in [(16, 16), (1, 16), (4, 32), (17, 48), (24, 64), (64, 32), (70, 160), (130, 16), (32, 32)] {
        // One vector, a group less one, a group, a group and one, several groups and a part.
        for n in [1, 31, 32, 33, 100] {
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

/// A matrix with a single weight of one in each row passes one input through to each
/// output: the three pieces of that input, added to nothing else. The output must then be
/// the input itself, to the last bit, whatever its size.
#[test]
fn an_input_goes_in_exactly() {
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
    // Floats that use all 24 bits, from tiny to nearly the largest a float holds: among them
    // ones a single BF16 holds, ones that need two pieces and ones that need three.
    let sizes = [1.0f32, 1e-3, 1e3, 1e-30, 1e30, 3e38];
    let mut x: Vec<f32> = (0..n * cols).map(|i| rng.next_f32() * sizes[i % sizes.len()]).collect();
    x[2] = 1.0;
    x[3] = 1.0 + f32::EPSILON;
    x[4] = 0.0;
    // Beyond the largest BF16 (about 3.39e38) the first piece cannot round up, and the first
    // two pieces together can exceed the largest float before the third brings them back.
    // Such an input comes out as itself or as an infinity of its sign.
    let largest_bf16 = bf16_to_f32(0x7f7f);
    let beyond = [f32::MAX, -f32::MAX, largest_bf16 * (1.0 + 1e-4), -largest_bf16 * (1.0 + 3e-3)];
    for (i, value) in beyond.iter().enumerate() {
        x[cols + i] = *value;
    }
    let got = product(&dev, &tiles, &bf16_bytes(&bits), (rows, cols, 0), &x, n, 0);
    for v in 0..n {
        for r in 0..rows {
            let (g, want) = (got[v * rows + r], x[v * cols + column(r)]);
            if want.abs() > largest_bf16 {
                assert!(g == want || g == f32::INFINITY.copysign(want), "vector {v} row {r}: {g:e} for {want:e}");
            } else {
                assert!(g == want, "vector {v} row {r}: {g:e} came out for an input of {want:e}");
            }
        }
    }
}

/// The tensor cores count a value too small to be an ordinary float (below about 1.2e-38)
/// as zero. So an input that small is lost, and so is a piece that small of a larger input:
/// the third piece of an input is about 2^-16 of it. Either way what is lost is less than
/// the smallest ordinary float.
#[test]
fn an_input_too_small_to_be_an_ordinary_float_is_off_by_less_than_the_smallest_one() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let tiles = Bf16Tiles::new(&dev, &module).unwrap();
    let (rows, cols, n) = (16, 16, 40);
    let mut bits = vec![0u16; rows * cols];
    for r in 0..rows {
        bits[r * cols + r] = f32_to_bf16(1.0);
    }
    let mut rng = Lcg(13);
    let sizes = [f32::MIN_POSITIVE, f32::MIN_POSITIVE * 64.0, f32::MIN_POSITIVE * 70000.0, 1e-42, 1e-45];
    let x: Vec<f32> = (0..n * cols).map(|i| rng.next_f32() * sizes[i % sizes.len()]).collect();
    let got = product(&dev, &tiles, &bf16_bytes(&bits), (rows, cols, 0), &x, n, 0);
    let (mut lost, mut kept) = (0, 0);
    for v in 0..n {
        for r in 0..rows {
            let (g, want) = (got[v * rows + r], x[v * cols + r]);
            assert!((g - want).abs() < f32::MIN_POSITIVE, "vector {v} row {r}: {g:e} for an input of {want:e}");
            if g == want {
                kept += 1
            } else {
                lost += 1
            }
        }
    }
    // The test is about something: some of these inputs lose a piece, and the larger keep all.
    assert!(lost > 0 && kept > 0, "{lost} inputs lost something and {kept} did not");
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
    let got = product(&dev, &tiles, &bf16_bytes(&bits), (rows, cols, 0), &x, n, 0);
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
            let xv = &x[v * cols..(v + 1) * cols];
            dluth_kernels::cpu::matvec_bf16(mine, rows, cols, xv, &mut want);
            for r in 0..rows {
                let size: f32 = (0..cols).map(|c| (bf16_to_f32(bits[(first_row + r) * cols + c]) * xv[c]).abs()).sum();
                let bound = 16.0 * ((cols + 1) as f32).sqrt() * (f32::EPSILON / 2.0) * size;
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
        ("packing columns that are not whole tiles", tiles.pack(Floats::first(&dx, n * 24), 24, n, &packed)),
        ("packing more vectors than the input holds", tiles.pack(Floats::first(&dx, n * cols), cols, n + 1, &packed)),
        ("packing into too small a buffer", tiles.pack(x, cols, n, &small)),
        ("packing into the inputs' own buffer", tiles.pack(x, cols, n, &dx)),
        ("a product from too small a packed buffer", tiles.product(w(rows, cols, 0), &small, n, y)),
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

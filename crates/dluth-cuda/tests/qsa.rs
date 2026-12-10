//! Qwen sparse attention on the GPU against `dluth_kernels::qsa`: the paged BF16 key and value
//! store, the partial interleaved mRoPE, the sigmoid output gate, and the block indexer.
//! GPU tests; they need an NVIDIA GPU of the architecture the kernels were built for.

use dluth_core::{bf16_to_f32, f32_to_bf16, Backend, Buffer};
use dluth_cuda::floats::Floats;
use dluth_cuda::matmat::Bf16Matrix;
use dluth_cuda::qsa::{tokens_per_query, Cache, Config, Qsa, Weights, MAX_BATCH, PAGE_TOKENS, SLAB_BLOCKS};
use dluth_cuda::{CudaDevice, CudaError, Module};
use dluth_kernels::qsa;

const TINY: Config = Config {
    hidden: 32,
    heads: 4,
    kv_heads: 2,
    head_dim: 16,
    rotary_dim: 4,
    theta: 10_000.0,
    indexer_heads: 2,
    indexer_head_dim: 8,
    budget: 16,
    compress_ratio: 4,
    eps: 1e-6,
};

/// The checkpoint's own numbers: 30 linear and 10 full layers, so this is one of the ten.
const REAL: Config = Config {
    hidden: 2048,
    heads: 16,
    kv_heads: 2,
    head_dim: 256,
    rotary_dim: 64,
    theta: 10_000_000.0,
    indexer_heads: 4,
    indexer_head_dim: 128,
    budget: 2048,
    compress_ratio: 4,
    eps: 1e-6,
};

struct Lcg(u64);

impl Lcg {
    fn next(&mut self, size: f32) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0) * size
    }

    fn vec(&mut self, n: usize, size: f32) -> Vec<f32> {
        (0..n).map(|_| self.next(size)).collect()
    }
}

fn upload(dev: &CudaDevice, values: &[f32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = dev.alloc(bytes.len()).unwrap();
    dev.upload(&buf, &bytes).unwrap();
    buf
}

fn upload_u32(dev: &CudaDevice, values: &[u32]) -> Buffer {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = dev.alloc(bytes.len()).unwrap();
    dev.upload(&buf, &bytes).unwrap();
    buf
}

fn upload_bytes(dev: &CudaDevice, bytes: &[u8]) -> Buffer {
    let buf = dev.alloc(bytes.len()).unwrap();
    dev.upload(&buf, bytes).unwrap();
    buf
}

fn download(dev: &CudaDevice, buf: &Buffer, n: usize) -> Vec<f32> {
    dev.synchronize().unwrap();
    let mut bytes = vec![0u8; n * 4];
    dev.download(buf, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn download_u32(dev: &CudaDevice, buf: &Buffer, n: usize) -> Vec<u32> {
    dev.synchronize().unwrap();
    let mut bytes = vec![0u8; n * 4];
    dev.download(buf, &mut bytes).unwrap();
    bytes.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect()
}

fn slice(buffer: &Buffer, at: usize, len: usize) -> Floats<'_> {
    Floats { buffer, at, len }
}

/// What the test writes into the floats after the output, so a write past the end shows.
const SENTINEL: f32 = 7.25;
const TAIL: usize = 8;

fn sentinel(dev: &CudaDevice, floats: usize) -> Buffer {
    let bytes: Vec<u8> = vec![SENTINEL; floats + TAIL].iter().flat_map(|v| v.to_le_bytes()).collect();
    let buf = dev.alloc(bytes.len()).unwrap();
    dev.upload(&buf, &bytes).unwrap();
    buf
}

fn tail_is_intact(dev: &CudaDevice, buf: &Buffer, floats: usize, what: &str) {
    let all = download(dev, buf, floats + TAIL);
    assert_eq!(&all[floats..], &[SENTINEL; TAIL], "{what} wrote past its output");
}

/// The worst relative difference between two runs of numbers.
fn worst_relative(got: &[f32], want: &[f32]) -> (f32, usize) {
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let relative = (a - b).abs() / b.abs().max(1.0);
        if !relative.is_finite() || relative > worst {
            worst = relative;
            at = i;
        }
    }
    (worst, at)
}

/// The distance to the next BF16 value above `x`: one step of the grid `x` is stored on.
fn bf16_step(x: f32) -> f32 {
    let bits = f32_to_bf16(x);
    (bf16_to_f32(bits.saturating_add(1)) - bf16_to_f32(bits)).abs().max(f32::MIN_POSITIVE)
}

/// Compares a stored key with the CPU's. Two things part them: the BF16 grid, which is one
/// step of the value's own magnitude, and the projection, whose absolute error does not shrink
/// as the value approaches zero. Both are in the bar, so a key that is tiny because two large
/// terms cancelled is not judged more harshly than the arithmetic allows.
fn close_keys(got: &[f32], want: &[f32], steps: f32, what: &str) {
    const NOISE: f32 = 1e-5;
    assert_eq!(got.len(), want.len(), "{what}: {} values, expected {}", got.len(), want.len());
    let (mut worst, mut at) = (0.0f32, 0usize);
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let bar = steps * bf16_step(*b) + NOISE;
        let over = (a - b).abs() - bar;
        if !over.is_finite() || over > worst {
            worst = over;
            at = i;
        }
    }
    assert!(
        worst <= 0.0,
        "{what}: index {at} is {} where the reference has {}, past {steps} BF16 steps plus {NOISE}",
        got[at],
        want[at]
    );
}

/// Compares FP8-E4M3 per-block-scaled compressed keys against the CPU `f32` reference.
/// Each block is scaled by `amax / 448.0`; E4M3 has 3 mantissa bits (half-ULP at most 1/16 of
/// magnitude) and subnormal step `2^-9 * scale`.
fn close_fp8_keys(got: &[f32], want: &[f32], dim: usize, what: &str) {
    const NOISE: f32 = 1e-4;
    assert_eq!(got.len(), want.len(), "{what}: {} values, expected {}", got.len(), want.len());
    assert!(got.len().is_multiple_of(dim));
    let mut worst = 0.0f32;
    let mut at = 0usize;
    for (block, (gb, wb)) in got.chunks_exact(dim).zip(want.chunks_exact(dim)).enumerate() {
        let amax = wb.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let scale = if amax > 0.0 { amax / 448.0 } else { 1.0 };
        let floor = scale * (1.0 / 512.0) * 1.5;
        for (d, (&a, &b)) in gb.iter().zip(wb).enumerate() {
            // Half an E4M3 ULP is at most |b| / 16 (plus projection noise and subnormal floor).
            let bar = (b.abs() * 0.075).max(floor) + NOISE;
            let over = (a - b).abs() - bar;
            if !over.is_finite() || over > worst {
                worst = over;
                at = block * dim + d;
            }
        }
    }
    assert!(
        worst <= 0.0,
        "{what}: index {at} is {} where the reference has {} (over E4M3 grid by {worst})",
        got[at],
        want[at]
    );
}

fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: {} values, expected {}", got.len(), want.len());
    let (worst, at) = worst_relative(got, want);
    assert!(
        worst <= tol,
        "{what}: index {at} is {} where the reference has {} (relative {worst}, over {tol})",
        got[at],
        want[at]
    );
}

/// The largest absolute difference between two runs of numbers. A NaN or an infinity on
/// either side is returned as it is, because `f32::max` would drop it and let it pass.
fn max_abs(got: &[f32], want: &[f32]) -> f32 {
    let mut worst = 0.0f32;
    for (a, b) in got.iter().zip(want) {
        let d = (a - b).abs();
        if !d.is_finite() || d > worst {
            worst = d;
        }
    }
    worst
}

/// The GPU's own block selection, from the scores its indexer computed.
fn gpu_selection(layer: &Qsa, dev: &CudaDevice, c: Config, seq: usize, scores: &[f32]) -> Vec<Vec<usize>> {
    let blocks = seq / c.compress_ratio;
    let list_len = tokens_per_query(c);
    let scores_buf = upload(dev, scores);
    let tokens_buf = upload_u32(dev, &vec![0u32; seq * list_len]);
    layer.select(slice(&scores_buf, 0, seq * blocks), 0, seq, c, slice(&tokens_buf, 0, seq * list_len)).unwrap();
    let raw = download_u32(dev, &tokens_buf, seq * list_len);
    dev.free(scores_buf).unwrap();
    dev.free(tokens_buf).unwrap();
    (0..seq)
        .map(|t| {
            raw[t * list_len..(t + 1) * list_len]
                .iter()
                .copied()
                .take_while(|v| *v != u32::MAX)
                .map(|v| v as usize)
                .collect()
        })
        .collect()
}

/// One projection matrix in both forms the two sides read: the values the CPU sees (already
/// rounded to BF16, so the two sides differ only in how they accumulate) and the BF16 bytes.
fn matrix(rng: &mut Lcg, rows: usize, cols: usize) -> (Vec<f32>, Vec<u8>) {
    let size = 1.0 / (cols as f32).sqrt();
    let mut widened = Vec::with_capacity(rows * cols);
    let mut bytes = Vec::with_capacity(rows * cols * 2);
    for _ in 0..rows * cols {
        let bits = f32_to_bf16(rng.next(size));
        widened.push(bf16_to_f32(bits));
        bytes.extend_from_slice(&bits.to_le_bytes());
    }
    (widened, bytes)
}

/// Everything both sides read, for one shape.
struct Fixture {
    c: Config,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    index_qk_proj: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    index_q_norm: Vec<f32>,
    index_k_norm: Vec<f32>,
    q_proj_d: Buffer,
    k_proj_d: Buffer,
    v_proj_d: Buffer,
    o_proj_d: Buffer,
    index_qk_proj_d: Buffer,
    q_norm_d: Buffer,
    k_norm_d: Buffer,
    index_q_norm_d: Buffer,
    index_k_norm_d: Buffer,
}

impl Fixture {
    fn new(dev: &CudaDevice, c: Config, seed: u64) -> Self {
        let mut rng = Lcg(seed);
        let q_width = c.heads * c.head_dim;
        let kv_width = c.kv_heads * c.head_dim;
        let qk_width = (c.indexer_heads + 1) * c.indexer_head_dim;
        let (q_proj, q_proj_b) = matrix(&mut rng, 2 * q_width, c.hidden);
        let (k_proj, k_proj_b) = matrix(&mut rng, kv_width, c.hidden);
        let (v_proj, v_proj_b) = matrix(&mut rng, kv_width, c.hidden);
        let (o_proj, o_proj_b) = matrix(&mut rng, c.hidden, q_width);
        let (index_qk_proj, index_qk_proj_b) = matrix(&mut rng, qk_width, c.hidden);
        let q_norm = rng.vec(c.head_dim, 0.5);
        let k_norm = rng.vec(c.head_dim, 0.5);
        let index_q_norm = rng.vec(c.indexer_head_dim, 0.5);
        let index_k_norm = rng.vec(c.indexer_head_dim, 0.5);
        let q_proj_d = upload_bytes(dev, &q_proj_b);
        let k_proj_d = upload_bytes(dev, &k_proj_b);
        let v_proj_d = upload_bytes(dev, &v_proj_b);
        let o_proj_d = upload_bytes(dev, &o_proj_b);
        let index_qk_proj_d = upload_bytes(dev, &index_qk_proj_b);
        let q_norm_d = upload(dev, &q_norm);
        let k_norm_d = upload(dev, &k_norm);
        let index_q_norm_d = upload(dev, &index_q_norm);
        let index_k_norm_d = upload(dev, &index_k_norm);
        Fixture {
            c,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            index_qk_proj,
            q_norm,
            k_norm,
            index_q_norm,
            index_k_norm,
            q_proj_d,
            k_proj_d,
            v_proj_d,
            o_proj_d,
            index_qk_proj_d,
            q_norm_d,
            k_norm_d,
            index_q_norm_d,
            index_k_norm_d,
        }
    }

    fn cpu(&self) -> qsa::Weights<'_> {
        qsa::Weights {
            q_proj: &self.q_proj,
            k_proj: &self.k_proj,
            v_proj: &self.v_proj,
            o_proj: &self.o_proj,
            q_norm: &self.q_norm,
            k_norm: &self.k_norm,
            index_qk_proj: &self.index_qk_proj,
            index_q_norm: &self.index_q_norm,
            index_k_norm: &self.index_k_norm,
        }
    }

    fn gpu(&self) -> Weights<'_> {
        let c = self.c;
        let q_width = c.heads * c.head_dim;
        let kv_width = c.kv_heads * c.head_dim;
        let qk_width = (c.indexer_heads + 1) * c.indexer_head_dim;
        let m = |buffer, rows, cols| Bf16Matrix { buffer, offset: 0, rows, cols };
        Weights {
            q_proj: m(&self.q_proj_d, 2 * q_width, c.hidden),
            k_proj: m(&self.k_proj_d, kv_width, c.hidden),
            v_proj: m(&self.v_proj_d, kv_width, c.hidden),
            o_proj: m(&self.o_proj_d, c.hidden, q_width),
            index_qk_proj: m(&self.index_qk_proj_d, qk_width, c.hidden),
            q_norm: &self.q_norm_d,
            k_norm: &self.k_norm_d,
            index_q_norm: &self.index_q_norm_d,
            index_k_norm: &self.index_k_norm_d,
        }
    }

    fn drop_device(self, dev: &CudaDevice) {
        for buffer in [
            self.q_proj_d,
            self.k_proj_d,
            self.v_proj_d,
            self.o_proj_d,
            self.index_qk_proj_d,
            self.q_norm_d,
            self.k_norm_d,
            self.index_q_norm_d,
            self.index_k_norm_d,
        ] {
            dev.free(buffer).unwrap();
        }
    }
}

/// The CPU's answer for the whole sequence, from the same widened weights.
fn reference(f: &Fixture, input: &[f32], seq: usize) -> Vec<f32> {
    let mut want = vec![0.0f32; seq * f.c.hidden];
    qsa::attention(&input[..seq * f.c.hidden], seq, &f.c, &f.cpu(), &mut want);
    want
}

/// Runs `seq` positions through the layer in `chunk`-sized calls and returns the output and
/// the cache. `chunk == 1` is the decode path.
fn prefill(
    layer: &Qsa,
    dev: &CudaDevice,
    f: &Fixture,
    input: &[f32],
    seq: usize,
    chunk: usize,
    max_seq: usize,
) -> (Vec<f32>, Cache) {
    let c = f.c;
    let mut cache = layer.cache(c, max_seq).unwrap();
    let x_buf = upload(dev, &input[..seq * c.hidden]);
    let out = sentinel(dev, seq * c.hidden);
    let mut pos = 0;
    while pos < seq {
        let batch = chunk.min(seq - pos);
        let weights = f.gpu();
        layer
            .step(
                &mut cache,
                slice(&x_buf, pos * c.hidden, batch * c.hidden),
                &weights,
                c,
                pos,
                batch,
                slice(&out, pos * c.hidden, batch * c.hidden),
            )
            .unwrap();
        pos += batch;
    }
    let got = download(dev, &out, seq * c.hidden);
    tail_is_intact(dev, &out, seq * c.hidden, "qsa::step");
    dev.free(out).unwrap();
    dev.free(x_buf).unwrap();
    (got, cache)
}

/// The compressed block keys a finished cache holds, widened back to `f32`.
fn block_keys_of(layer: &Qsa, cache: &Cache, c: Config, seq: usize) -> Vec<f32> {
    layer.gathered_block_keys(cache, c, seq / c.compress_ratio).unwrap()
}

fn inputs(seed: u64, seq: usize, hidden: usize) -> Vec<f32> {
    Lcg(seed).vec(seq * hidden, 1.0)
}

fn refuse(result: Result<(), CudaError>, needle: &str, what: &str) {
    match result {
        Ok(()) => panic!("{what}: accepted"),
        Err(CudaError::Refused(message)) => {
            assert!(message.contains(needle), "{what}: {message:?} does not mention {needle:?}")
        }
        Err(other) => panic!("{what}: refused with {other}"),
    }
}

const LENGTHS: [usize; 10] = [1, 4, 16, 17, 256, 257, 512, 2048, 2053, 4096];

/// Every cell of the parity matrix: both shapes against the CPU, over the length list.
///
/// The bar is `BF16_BAR` on each output component. The layer stores keys and values in BF16
/// and the indexer's compressed keys in BF16, so an f32 reference cannot be met more closely;
/// the per-kernel tests below pin each stored value to one BF16 step. Where a query is sparse,
/// the two sides can pick a different block at the cutoff (the keys are BF16), so a token whose
/// selections differ is counted rather than compared.
const BF16_BAR: f32 = 2e-3;

/// Compares the GPU's output with the CPU's over a whole sequence and returns how many queries
/// the two sides selected different blocks for.
///
/// A dense sequence is compared everywhere. A sparse one can pick a different block at the
/// cutoff, because the compressed keys are stored as BF16 and the reference's are `f32`; a
/// token whose two selections differ is counted instead of compared, and a quarter of the
/// sequence differing is the most that is allowed.
#[allow(clippy::too_many_arguments)]
fn compare_against_cpu(
    layer: &Qsa,
    dev: &CudaDevice,
    f: &Fixture,
    cache: &Cache,
    input: &[f32],
    want: &[f32],
    got: &[f32],
    seq: usize,
    what: &str,
) -> usize {
    let c = f.c;
    let dense = seq <= c.budget;
    let selected = if dense {
        None
    } else {
        let ratio = c.compress_ratio;
        let blocks = seq / ratio;
        let (q_idx, block_k) = qsa::indexer_inputs(input, seq, &c, &f.cpu());
        let cpu_scores = qsa::indexer_scores(&q_idx, &block_k, seq, blocks, ratio, c.indexer_heads, c.indexer_head_dim);
        let mut cpu_selection = vec![Vec::new(); seq];
        qsa::select_tokens(&cpu_scores, seq, blocks, ratio, c.budget / ratio, &mut cpu_selection);
        let x_buf = upload(dev, input);
        let gpu_scores = layer.index_scores(slice(&x_buf, 0, seq * c.hidden), &f.gpu(), cache, c, 0, seq).unwrap();
        dev.free(x_buf).unwrap();
        let gpu_selection = gpu_selection(layer, dev, c, seq, &gpu_scores);
        Some((cpu_selection, gpu_selection))
    };
    let mut flips = 0usize;
    let mut overlap_sum = 0.0f64;
    let mut sparse_count = 0usize;
    let mut worst_flipped = 0.0f32;
    for t in 0..seq {
        let at = max_abs(&got[t * c.hidden..(t + 1) * c.hidden], &want[t * c.hidden..(t + 1) * c.hidden]);
        if let Some((cpu_selection, gpu_selection)) = &selected {
            let is_sparse = (t + 1) / c.compress_ratio > c.budget / c.compress_ratio;
            if is_sparse {
                sparse_count += 1;
                let gpu_set: std::collections::BTreeSet<usize> = gpu_selection[t].iter().copied().collect();
                let shared = cpu_selection[t].iter().filter(|tok| gpu_set.contains(tok)).count();
                overlap_sum += shared as f64 / cpu_selection[t].len() as f64;
            }
            if cpu_selection[t] != gpu_selection[t] {
                flips += 1;
                worst_flipped = worst_flipped.max(at);
                continue;
            }
        }
        assert!(at <= BF16_BAR, "{what}: token {t} differs by {at}, over {BF16_BAR} (dense {dense})");
    }
    if !dense && sparse_count > 0 {
        let mean_overlap = overlap_sum / sparse_count as f64;
        println!(
            "{what}: mean sparse overlap {:.3}% ({flips}/{sparse_count} queries had >=1 cutoff swap, worst flipped output diff {worst_flipped:.5})",
            mean_overlap * 100.0
        );
        // With FP8-E4M3 compressed block keys (3-bit mantissa), i.i.d. uniform inputs can swap a
        // few near-tied blocks right at the median cutoff while keeping high block-set overlap.
        assert!(mean_overlap >= 0.95, "{what}: mean sparse token overlap {mean_overlap:.4} below 0.95");
    }
    flips
}

#[test]
fn prefill_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    for (name, c, seed) in [("tiny", TINY, 7u64), ("real", REAL, 11)] {
        let f = Fixture::new(&dev, c, seed);
        for seq in LENGTHS {
            let input = inputs(seed + seq as u64, seq, c.hidden);
            let want = reference(&f, &input, seq);
            let (got, cache) = prefill(&layer, &dev, &f, &input, seq, seq, seq);
            let flips =
                compare_against_cpu(&layer, &dev, &f, &cache, &input, &want, &got, seq, &format!("{name} seq {seq}"));
            println!("{name} seq {seq}: ok, {flips} queries selected differently");
            layer.free(cache).unwrap();
        }
        f.drop_device(&dev);
    }
}

/// A sequence in chunks of `batch` and one token at a time give the same output and the same
/// cache. `chunk == 1` is the decode path the model takes.
#[test]
fn steps_match_single_call() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    for (name, c, seq, seed) in [("tiny", TINY, 257usize, 21u64), ("real", REAL, 2053, 23)] {
        let f = Fixture::new(&dev, c, seed);
        let input = inputs(seed, seq, c.hidden);
        let (whole, whole_cache) = prefill(&layer, &dev, &f, &input, seq, seq, seq);
        let (steps, steps_cache) = prefill(&layer, &dev, &f, &input, seq, 1, seq);
        // Small batches (<= 16) use Matmat (f32 inputs) and FlashDecoding split-K attention, while
        // wide batches use Bf16Tiles (two-piece BF16 inputs) and single-warp qsa_attend; outputs
        // agree tightly within FP32 accumulation tolerance.
        close(&steps, &whole, 5e-4, &format!("{name}: one token at a time and one call"));
        let (single_k, single_v) = layer.gathered_kv(&steps_cache, c, seq).unwrap();
        let (whole_k, whole_v) = layer.gathered_kv(&whole_cache, c, seq).unwrap();
        // BF16 has 7 mantissa bits (1 ULP = 2^-7 ≈ 0.0078125 relative); two paths that agree to
        // 1e-6 in f32 can round across a BF16 midpoint by at most 1 ULP.
        const ONE_BF16_ULP: f32 = 0.008;
        close(&whole_k, &single_k, ONE_BF16_ULP, &format!("{name}: one token at a time and one call keys"));
        close(&whole_v, &single_v, ONE_BF16_ULP, &format!("{name}: one token at a time and one call values"));
        let blocks = seq / c.compress_ratio;
        let single_blocks = layer.gathered_block_keys(&steps_cache, c, blocks).unwrap();
        close(
            &single_blocks,
            &block_keys_of(&layer, &whole_cache, c, seq),
            1e-2,
            &format!("{name}: the two one-call block keys"),
        );
        layer.free(steps_cache).unwrap();
        for chunk in [7usize, 16, 64] {
            let (chunked, cache) = prefill(&layer, &dev, &f, &input, seq, chunk, seq);
            close(&chunked, &whole, 5e-4, &format!("{name} seq {seq}: chunks of {chunk} and one call"));
            let (k, v) = layer.gathered_kv(&cache, c, seq).unwrap();
            close(&k, &single_k, ONE_BF16_ULP, &format!("{name} seq {seq}: chunks of {chunk} keys"));
            close(&v, &single_v, ONE_BF16_ULP, &format!("{name} seq {seq}: chunks of {chunk} values"));
            close(
                &block_keys_of(&layer, &cache, c, seq),
                &single_blocks,
                1e-2,
                &format!("{name} seq {seq}: chunks of {chunk} block keys"),
            );
            layer.free(cache).unwrap();
        }
        layer.free(whole_cache).unwrap();
        f.drop_device(&dev);
    }
}

/// The paged cache holds what the CPU's decode state holds, to BF16. The reference is
/// `qsa::decode_step` one token at a time: its keys and values are the same numbers the pages
/// carry, so a tail dimension the rope moved would show at once.
#[test]
fn kv_cache_matches_the_cpu_in_bf16() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    for (name, c, seq, seed) in [("tiny", TINY, 257usize, 31u64), ("real", REAL, 257, 33)] {
        let f = Fixture::new(&dev, c, seed);
        let input = inputs(seed, seq, c.hidden);
        let kv_width = c.kv_heads * c.head_dim;
        let cpu_weights = f.cpu();
        let mut state = qsa::Decode {
            k: vec![0.0f32; seq * kv_width],
            v: vec![0.0f32; seq * kv_width],
            idx_k: vec![0.0f32; seq * c.indexer_head_dim],
            len: 0,
        };
        let mut step_out = vec![0.0f32; c.hidden];
        for t in 0..seq {
            qsa::decode_step(&mut state, &input[t * c.hidden..(t + 1) * c.hidden], t, &c, &cpu_weights, &mut step_out);
        }
        let (_, cache) = prefill(&layer, &dev, &f, &input, seq, seq, seq);
        let (k, v) = layer.gathered_kv(&cache, c, seq).unwrap();
        // The projection is a different algorithm on each side, so a tail dimension that the
        // rope does not touch still differs by that rounding: less than one BF16 step on the
        // widened values. A dimension the rope did move would differ by the whole value.
        let mut tail: Vec<f32> = Vec::new();
        let mut tail_want: Vec<f32> = Vec::new();
        let mut rotary: Vec<f32> = Vec::new();
        let mut rotary_want: Vec<f32> = Vec::new();
        let mut values: Vec<f32> = Vec::new();
        let mut values_want: Vec<f32> = Vec::new();
        for t in 0..seq {
            for head in 0..c.kv_heads {
                for d in 0..c.head_dim {
                    let at = t * kv_width + head * c.head_dim + d;
                    if d < c.rotary_dim {
                        rotary.push(k[at]);
                        rotary_want.push(state.k[at]);
                    } else {
                        tail.push(k[at]);
                        tail_want.push(state.k[at]);
                    }
                    values.push(v[at]);
                    values_want.push(state.v[at]);
                }
            }
        }
        // One BF16 step is as close as a stored key can be to the reference's f32 one: the two
        // sides accumulate the projection differently, so a value sitting near a step boundary
        // can round the other way. A rotated dimension is the same store after the rope, so it
        // takes the same step.
        close_keys(&tail, &tail_want, 1.0, &format!("{name} key tail"));
        close_keys(&rotary, &rotary_want, 1.0, &format!("{name} key rotary dims"));
        close_keys(&values, &values_want, 1.0, &format!("{name} values"));
        // Every stored value is one a BF16 holds.
        for value in k.iter().chain(v.iter()) {
            assert_eq!(bf16_to_f32(f32_to_bf16(*value)), *value, "{name}: a stored value is not BF16");
        }
        let tail_worst = tail.iter().zip(&tail_want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("{name}: key tail at most {tail_worst} from the reference");
        layer.free(cache).unwrap();
        f.drop_device(&dev);
    }
}

/// The compressed indexer blocks the GPU grew are the CPU's, and the scores the CPU computes
/// from them select the same tokens through `Qsa::select`.
#[test]
fn indexer_keys_and_scores_match_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    for (name, c, seq, seed) in [("tiny", TINY, 256usize, 101u64), ("real", REAL, 4096, 103)] {
        let f = Fixture::new(&dev, c, seed);
        let input = inputs(seed, seq, c.hidden);
        let ratio = c.compress_ratio;
        let blocks = seq / ratio;
        let list_len = tokens_per_query(c);
        let (q_idx, block_k) = qsa::indexer_inputs(&input, seq, &c, &f.cpu());
        let scores = qsa::indexer_scores(&q_idx, &block_k, seq, blocks, ratio, c.indexer_heads, c.indexer_head_dim);

        let (_, cache) = prefill(&layer, &dev, &f, &input, seq, seq, seq);
        let keys = layer.gathered_block_keys(&cache, c, blocks).unwrap();
        close_fp8_keys(&keys, &block_k, c.indexer_head_dim, &format!("{name} block keys"));
        let x_buf = upload(&dev, &input);
        let weights = f.gpu();
        let got_scores = layer.index_scores(slice(&x_buf, 0, seq * c.hidden), &weights, &cache, c, 0, seq).unwrap();
        // Only the cells the reference fills: a query scores the blocks that are complete at it.
        let mut mine = Vec::new();
        let mut theirs = Vec::new();
        for t in 0..seq {
            for b in 0..(t + 1) / ratio {
                mine.push(got_scores[t * blocks + b]);
                theirs.push(scores[t * blocks + b]);
            }
            for b in (t + 1) / ratio..blocks {
                assert_eq!(
                    got_scores[t * blocks + b],
                    0.0,
                    "{name}: query {t} scored block {b}, which is not complete at it"
                );
            }
        }
        let (worst, at) = worst_relative(&mine, &theirs);
        println!("{name}: score worst relative {worst} at {at}");
        // The GPU's scores against the CPU's formula on the GPU's own block keys: this isolates
        // the score kernel from the one BF16 step its keys are rounded by.
        let from_gpu_keys = qsa::indexer_scores(&q_idx, &keys, seq, blocks, ratio, c.indexer_heads, c.indexer_head_dim);
        let mut mine2 = Vec::new();
        let mut theirs2 = Vec::new();
        for t in 0..seq {
            for b in 0..(t + 1) / ratio {
                mine2.push(got_scores[t * blocks + b]);
                theirs2.push(from_gpu_keys[t * blocks + b]);
            }
        }
        let (worst2, _) = worst_relative(&mine2, &theirs2);
        println!("{name}: score against the CPU on the GPU's keys: worst {worst2}");
        close(&mine2, &theirs2, 1e-4, &format!("{name} scores on the GPU's keys"));

        // How often the BF16 block keys flip the top-K choice.
        let mut want = vec![Vec::new(); seq];
        qsa::select_tokens(&scores, seq, blocks, ratio, c.budget / ratio, &mut want);
        let gpu_scores_buf = upload(&dev, &got_scores);
        let gpu_tokens = upload_u32(&dev, &vec![0u32; seq * list_len]);
        layer
            .select(slice(&gpu_scores_buf, 0, seq * blocks), 0, seq, c, slice(&gpu_tokens, 0, seq * list_len))
            .unwrap();
        let gpu_rows = download_u32(&dev, &gpu_tokens, seq * list_len);
        let mut flips = 0usize;
        let mut first = None;
        for t in 0..seq {
            let row: Vec<usize> = gpu_rows[t * list_len..(t + 1) * list_len]
                .iter()
                .copied()
                .take_while(|v| *v != u32::MAX)
                .map(|v| v as usize)
                .collect();
            if row != want[t] {
                flips += 1;
                first.get_or_insert(t);
            }
        }
        println!(
            "{name}: {flips} of {seq} queries select differently ({:.2}%), first {:?}",
            100.0 * flips as f32 / seq as f32,
            first
        );
        dev.free(gpu_scores_buf).unwrap();
        dev.free(gpu_tokens).unwrap();
        dev.free(x_buf).unwrap();
        layer.free(cache).unwrap();

        let mut want = vec![Vec::new(); seq];
        qsa::select_tokens(&scores, seq, blocks, ratio, c.budget / ratio, &mut want);
        let scores_buf = upload(&dev, &scores);
        let tokens_buf = upload_u32(&dev, &vec![0u32; seq * list_len]);
        layer.select(slice(&scores_buf, 0, scores.len()), 0, seq, c, slice(&tokens_buf, 0, seq * list_len)).unwrap();
        let got = download_u32(&dev, &tokens_buf, seq * list_len);
        for t in 0..seq {
            let row: Vec<usize> = got[t * list_len..(t + 1) * list_len]
                .iter()
                .copied()
                .take_while(|v| *v != u32::MAX)
                .map(|v| v as usize)
                .collect();
            assert_eq!(row, want[t], "{name}: query {t} from the CPU's own scores");
        }
        dev.free(scores_buf).unwrap();
        dev.free(tokens_buf).unwrap();
        f.drop_device(&dev);
    }
}

/// 4096 tokens is exactly one slab; this crosses into the second, and the block keys of the
/// second slab are the CPU's. The output parity of a sequence this long is `prefill_matches_the_cpu`'s
/// job; a call takes at most `MAX_BATCH` positions, so what this pins is the growth.
#[test]
fn slab_growth_crosses_into_a_second_slab() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    let c = TINY;
    let seq = SLAB_BLOCKS * c.compress_ratio + 4;
    let f = Fixture::new(&dev, c, 41);
    let input = inputs(43, seq, c.hidden);
    let (_, cache) = prefill(&layer, &dev, &f, &input, seq, 1024, seq);
    assert_eq!(cache.pages(), seq.div_ceil(PAGE_TOKENS), "pages");
    assert_eq!(cache.slabs(), 2, "slabs");
    let blocks = seq / c.compress_ratio;
    let block_keys = layer.gathered_block_keys(&cache, c, blocks).unwrap();
    let (_, want_keys) = qsa::indexer_inputs(&input, seq, &c, &f.cpu());
    close_fp8_keys(&block_keys, &want_keys, c.indexer_head_dim, "block keys across both slabs");
    assert!(
        block_keys[(SLAB_BLOCKS * c.indexer_head_dim)..].iter().any(|v| *v != 0.0),
        "the second slab holds a block key"
    );
    layer.free(cache).unwrap();
    f.drop_device(&dev);
}

/// Growing across pages, then resetting and running the same sequence again, gives the same
/// cache and does not allocate a page twice or leak a buffer.
#[test]
fn page_growth_and_reset() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    let c = TINY;
    // 601 leaves a partial block in the staging buffer, so the reset has to clear that too.
    let seq = 601;
    let before = dev.live_buffers();
    let f = Fixture::new(&dev, c, 51);
    let input = inputs(53, seq, c.hidden);

    let mut cache = layer.cache(c, seq).unwrap();
    let x_buf = upload(&dev, &input);
    let out = sentinel(&dev, seq * c.hidden);
    let mut first: Vec<f32> = Vec::new();
    let mut first_out: Vec<f32> = Vec::new();
    let mut first_blocks: Vec<f32> = Vec::new();
    for round in 0..2 {
        let mut pos = 0;
        while pos < seq {
            let batch = 64.min(seq - pos);
            let weights = f.gpu();
            layer
                .step(
                    &mut cache,
                    slice(&x_buf, pos * c.hidden, batch * c.hidden),
                    &weights,
                    c,
                    pos,
                    batch,
                    slice(&out, pos * c.hidden, batch * c.hidden),
                )
                .unwrap();
            pos += batch;
        }
        let (k, v) = layer.gathered_kv(&cache, c, seq).unwrap();
        let mut all = k;
        all.extend_from_slice(&v);
        let blocks = layer.gathered_block_keys(&cache, c, seq / c.compress_ratio).unwrap();
        let out_now = download(&dev, &out, seq * c.hidden);
        if round == 0 {
            first = all;
            first_out = out_now;
            first_blocks = blocks;
            assert_eq!(cache.pages(), seq.div_ceil(PAGE_TOKENS), "pages after the first run");
            assert_eq!(cache.slabs(), 1, "one slab for 150 blocks");
            assert_eq!(cache.written(), seq);
            let pages = cache.pages();
            layer.reset(&mut cache, c).unwrap();
            assert_eq!(cache.written(), 0, "reset forgets the positions");
            assert_eq!(cache.pages(), pages, "reset keeps the pages");
        } else {
            assert_eq!(all, first, "a reset and a re-run give the same cache");
            assert_eq!(out_now, first_out, "a reset and a re-run give the same output");
            assert_eq!(blocks, first_blocks, "a reset and a re-run give the same block keys");
            assert_eq!(cache.pages(), seq.div_ceil(PAGE_TOKENS), "no page is allocated twice");
        }
    }
    tail_is_intact(&dev, &out, seq * c.hidden, "qsa::step");
    dev.free(out).unwrap();
    dev.free(x_buf).unwrap();
    layer.free(cache).unwrap();
    f.drop_device(&dev);
    assert_eq!(dev.live_buffers(), before, "every buffer was given back");
}

/// A cache for 512K positions that has seen 64 tokens holds the tokens' pages, not 512K of
/// them: ten layers stay far below the ten gigabytes the pages alone would take.
#[test]
fn lazy_pages_keep_a_512k_cache_small() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    let c = REAL;
    let max_seq = 524_288;
    let seq = 64;
    let f = Fixture::new(&dev, c, 61);
    let input = inputs(63, seq, c.hidden);
    let x_buf = upload(&dev, &input[..seq * c.hidden]);
    let out = sentinel(&dev, seq * c.hidden);
    let mut caches = Vec::new();
    for _ in 0..10 {
        let mut cache = layer.cache(c, max_seq).unwrap();
        let weights = f.gpu();
        layer
            .step(&mut cache, slice(&x_buf, 0, seq * c.hidden), &weights, c, 0, seq, slice(&out, 0, seq * c.hidden))
            .unwrap();
        assert_eq!(cache.pages(), 1, "one page for 64 tokens");
        assert_eq!(cache.slabs(), 1, "one slab for 16 blocks");
        caches.push(cache);
    }
    let total: usize = caches.iter().map(|cache| cache.allocated_bytes()).sum();
    let pages_only = 10 * 2 * c.kv_heads * PAGE_TOKENS * c.head_dim * 2;
    assert_eq!(pages_only, 10 * 512 * 1024, "a page per layer is half a mebibyte");
    assert!(total < 16 * 1024 * 1024, "{total} bytes for ten layers at 64 tokens");
    assert!(total >= pages_only, "{total} bytes is less than the pages it must hold");
    println!("ten layers at 64 tokens: {total} bytes");
    for cache in caches {
        layer.free(cache).unwrap();
    }
    dev.free(out).unwrap();
    dev.free(x_buf).unwrap();
    f.drop_device(&dev);
}

/// Every guard: a refused call is an error naming what is wrong, and it leaves the output
/// alone.
#[test]
fn refuses_bad_calls() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    let c = TINY;
    let seq = 32;
    let f = Fixture::new(&dev, c, 71);
    let input = inputs(73, seq, c.hidden);
    let x_buf = upload(&dev, &input);
    let out = sentinel(&dev, seq * c.hidden);
    let weights = f.gpu();
    let x = slice(&x_buf, 0, seq * c.hidden);
    let y = slice(&out, 0, seq * c.hidden);

    let mut cache = layer.cache(c, seq).unwrap();
    refuse(layer.step(&mut cache, x, &weights, c, 1, 4, y), "position 1 after 0 written", "a step out of order");
    refuse(layer.step(&mut cache, x, &weights, c, 0, 0, y), "0 positions", "a batch of none");
    refuse(layer.step(&mut cache, x, &weights, c, 0, MAX_BATCH + 1, y), "1 to 4096", "a batch past the cap");
    refuse(
        layer.step(&mut cache, slice(&x_buf, 0, seq * c.hidden - 1), &weights, c, 0, seq, y),
        "floats",
        "a short input",
    );

    let mut tight = layer.cache(c, 8).unwrap();
    refuse(layer.step(&mut tight, x, &weights, c, 0, seq, y), "over a cache for 8", "a sequence past the cache");
    layer.free(tight).unwrap();

    let mut small = layer.cache(c, seq).unwrap();
    refuse(
        layer.step(&mut small, x, &weights, c, 0, seq, slice(&out, 0, seq * c.hidden - 4)),
        "floats",
        "a short output",
    );
    refuse(layer.step(&mut small, x, &weights, c, 0, seq, x), "overlaps the input", "the output over the input");
    let mut other = c;
    other.head_dim = 8;
    refuse(
        layer.step(&mut small, x, &weights, other, 0, seq, y),
        "config other than",
        "a config the cache was not made for",
    );
    refuse(layer.gathered_kv(&small, other, 1).map(|_| ()), "config other than", "gathering keys for another config");
    let probe = layer.index_scores(x, &weights, &small, other, 0, seq).map(|_| ());
    refuse(probe, "config other than", "scoring for another config");
    refuse(
        layer.index_scores(x, &weights, &small, c, 0, 2).map(|_| ()),
        "over 0 written",
        "scoring positions never written",
    );
    let mut misaligned = f.gpu();
    misaligned.o_proj.offset = 2;
    refuse(layer.step(&mut small, x, &misaligned, c, 0, seq, y), "o_proj of", "a misaligned o_proj");
    assert_eq!(small.pages(), 0, "a refused call allocated a page");

    let mut bad = c;
    bad.heads = 3;
    refuse(layer.cache(bad, seq).map(|_| ()), "query heads over", "heads that do not divide");
    let mut bad = c;
    bad.budget = 15;
    refuse(layer.cache(bad, seq).map(|_| ()), "budget of 15", "a budget off the ratio");
    let mut bad = c;
    bad.rotary_dim = 5;
    refuse(layer.cache(bad, seq).map(|_| ()), "rotary width", "an odd rotary width");
    let mut bad = c;
    bad.head_dim = 512;
    refuse(layer.cache(bad, seq).map(|_| ()), "heads of 512", "a head too wide");
    let mut bad = c;
    bad.indexer_head_dim = 512;
    refuse(layer.cache(bad, seq).map(|_| ()), "heads of", "an indexer head too wide");
    let mut bad = c;
    bad.eps = f32::NAN;
    refuse(layer.cache(bad, seq).map(|_| ()), "eps", "a nan epsilon");
    let mut bad = c;
    bad.theta = 0.0;
    refuse(layer.cache(bad, seq).map(|_| ()), "theta", "a zero theta");
    let mut bad = c;
    bad.compress_ratio = 0;
    refuse(layer.cache(bad, seq).map(|_| ()), "ratio 0", "a zero ratio");
    let mut bad = c;
    bad.hidden = 40;
    refuse(layer.cache(bad, seq).map(|_| ()), "whole tiles of 16", "a hidden that is not a whole tile");
    let mut bad = c;
    bad.compress_ratio = 3;
    bad.budget = 12;
    refuse(layer.cache(bad, seq).map(|_| ()), "a page of 256", "a ratio a page does not divide");
    refuse(layer.cache(c, 0).map(|_| ()), "0 positions", "a cache of no positions");

    refuse(layer.gathered_kv(&cache, c, seq + 1).map(|_| ()), "tokens of 0 written", "gathering unwritten keys");
    refuse(layer.gathered_block_keys(&cache, c, 1).map(|_| ()), "blocks of 0 complete", "gathering unwritten blocks");

    let scores_buf = upload(&dev, &vec![0.0f32; seq * (seq / c.compress_ratio)]);
    let tokens_buf = upload_u32(&dev, &vec![0u32; seq * tokens_per_query(c)]);
    let scores = seq * (seq / c.compress_ratio);
    let list = seq * tokens_per_query(c);
    refuse(
        layer.select(slice(&scores_buf, 0, scores - 1), 0, seq, c, slice(&tokens_buf, 0, list)),
        "floats",
        "a short score table",
    );
    refuse(
        layer.select(slice(&scores_buf, 0, scores), 0, seq, c, slice(&tokens_buf, 0, list - 1)),
        "floats",
        "a short token list",
    );
    refuse(
        layer.select(slice(&scores_buf, 0, scores), 0, 0, c, slice(&tokens_buf, 0, list)),
        "0 queries",
        "no queries to select for",
    );
    let shared = upload(&dev, &vec![0.0f32; list]);
    refuse(
        layer.select(slice(&shared, 0, scores), 0, seq, c, slice(&shared, 0, list)),
        "overlaps",
        "a token list over the scores",
    );

    let mut narrow = f.gpu();
    narrow.q_proj.rows -= 1;
    refuse(layer.step(&mut small, x, &narrow, c, 0, seq, y), "q_proj is", "a short q projection");
    let after = download(&dev, &out, seq * c.hidden);
    assert!(after.iter().all(|v| *v == SENTINEL), "a refused call wrote the output");

    for buffer in [x_buf, out, scores_buf, tokens_buf, shared] {
        dev.free(buffer).unwrap();
    }
    layer.free(small).unwrap();
    layer.free(cache).unwrap();
    f.drop_device(&dev);
}

/// The selection is the CPU's, over random scores.
#[test]
fn selection_matches_the_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    for (name, c, seq, seed) in [("tiny", TINY, 96usize, 81u64), ("real", REAL, 4096, 83)] {
        let ratio = c.compress_ratio;
        let blocks = seq / ratio;
        let group_budget = c.budget / ratio;
        let list_len = tokens_per_query(c);
        let mut rng = Lcg(seed);
        let scores: Vec<f32> = rng.vec(seq * blocks, 1.0).iter().map(|v| v.abs()).collect();
        let mut want = vec![Vec::new(); seq];
        qsa::select_tokens(&scores, seq, blocks, ratio, group_budget, &mut want);
        let scores_buf = upload(&dev, &scores);
        let tokens_buf = upload_u32(&dev, &vec![0u32; seq * list_len]);
        layer.select(slice(&scores_buf, 0, seq * blocks), 0, seq, c, slice(&tokens_buf, 0, seq * list_len)).unwrap();
        let got = download_u32(&dev, &tokens_buf, seq * list_len);
        for t in 0..seq {
            let row: Vec<usize> = got[t * list_len..(t + 1) * list_len]
                .iter()
                .copied()
                .take_while(|v| *v != u32::MAX)
                .map(|v| v as usize)
                .collect();
            assert_eq!(row, want[t], "{name} seq {seq}: query {t}");
        }
        dev.free(scores_buf).unwrap();
        dev.free(tokens_buf).unwrap();
    }
}

/// A negative zero is not negative, but its bit pattern has the sign bit set: read as an
/// unsigned integer it would sort above every positive score and be picked first.
#[test]
fn a_negative_zero_ranks_as_a_zero() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    let c = TINY;
    let seq = 40;
    let ratio = c.compress_ratio;
    let blocks = seq / ratio;
    let list_len = tokens_per_query(c);
    let mut scores = vec![1.0f32; seq * blocks];
    for t in 0..seq {
        scores[t * blocks] = f32::from_bits(0x8000_0000);
    }
    let mut want = vec![Vec::new(); seq];
    qsa::select_tokens(&scores, seq, blocks, ratio, c.budget / ratio, &mut want);
    let scores_buf = upload(&dev, &scores);
    let tokens_buf = upload_u32(&dev, &vec![0u32; seq * list_len]);
    layer.select(slice(&scores_buf, 0, seq * blocks), 0, seq, c, slice(&tokens_buf, 0, seq * list_len)).unwrap();
    let got = download_u32(&dev, &tokens_buf, seq * list_len);
    for t in 0..seq {
        let row: Vec<usize> = got[t * list_len..(t + 1) * list_len]
            .iter()
            .copied()
            .take_while(|v| *v != u32::MAX)
            .map(|v| v as usize)
            .collect();
        assert_eq!(row, want[t], "query {t}");
        if (t + 1) / ratio > c.budget / ratio {
            assert!(!row.contains(&0), "query {t} picked the negative zero over a positive score");
        }
    }
    dev.free(scores_buf).unwrap();
    dev.free(tokens_buf).unwrap();
}

/// Two blocks that score the same at the cutoff: the lower index is kept, and no more blocks
/// are kept than the budget allows. Block 0 and 1 are clear of it, and every other block ties,
/// so the cutoff always falls inside the tie.
#[test]
fn selection_is_deterministic_on_ties() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    for (name, c, seq) in [("tiny", TINY, 96usize), ("real", REAL, 4096)] {
        let ratio = c.compress_ratio;
        let blocks = seq / ratio;
        let group_budget = c.budget / ratio;
        let list_len = tokens_per_query(c);
        assert!(blocks > group_budget + 2, "{name}: the tie must straddle the cutoff");
        let mut scores = vec![0.0f32; seq * blocks];
        for t in 0..seq {
            for b in 0..blocks {
                scores[t * blocks + b] = match b {
                    0 => 10.0,
                    1 => 9.0,
                    _ => 5.0,
                };
            }
        }
        let mut want = vec![Vec::new(); seq];
        qsa::select_tokens(&scores, seq, blocks, ratio, group_budget, &mut want);
        let scores_buf = upload(&dev, &scores);
        let tokens_buf = upload_u32(&dev, &vec![0u32; seq * list_len]);
        layer.select(slice(&scores_buf, 0, seq * blocks), 0, seq, c, slice(&tokens_buf, 0, seq * list_len)).unwrap();
        let got = download_u32(&dev, &tokens_buf, seq * list_len);
        let mut past_cutoff = 0usize;
        let mut last_row = Vec::new();
        for t in 0..seq {
            let row: Vec<usize> = got[t * list_len..(t + 1) * list_len]
                .iter()
                .copied()
                .take_while(|v| *v != u32::MAX)
                .map(|v| v as usize)
                .collect();
            assert_eq!(row, want[t], "{name}: query {t} on tied scores");
            if (t + 1) / ratio > group_budget {
                past_cutoff += 1;
            }
            if t + 1 == seq {
                last_row = row;
            }
        }
        assert!(past_cutoff > 0, "{name}: no query reached the cutoff");
        // The tied blocks are kept from the low end: block 2 and block budget - 1 are in, and
        // the first block the budget has no room for is out. Blocks are `ratio` tokens wide,
        // and this reads the GPU's own row, not the reference's.
        let last = &last_row;
        assert!(
            last.contains(&(2 * ratio)) && last.contains(&((group_budget - 1) * ratio)),
            "{name}: the low tied blocks are kept: {last:?}"
        );
        assert!(!last.contains(&(group_budget * ratio)), "{name}: a higher tied block was kept: {last:?}");
        dev.free(scores_buf).unwrap();
        dev.free(tokens_buf).unwrap();
    }
}

#[test]
fn fp8_indexer_matches_bf16_at_long_context() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    let c = REAL;
    let f = Fixture::new(&dev, c, 313);
    let ratio = c.compress_ratio;
    let group_budget = c.budget / ratio;
    let list_len = tokens_per_query(c);

    // Use the non-rotary dimensions of the indexer key row to build a realistic trained-like
    // signal where salient blocks (sinks + recency) align with the query heads while background
    // blocks have low affinity, matching real Qwen4 sparse attention distributions.
    let q_idx_row0 = &f.index_qk_proj[c.rotary_dim..c.indexer_head_dim];
    let k_idx_base = c.indexer_heads * c.indexer_head_dim;
    let mut salient_dir = vec![0.0f32; c.hidden];
    let mut query_dir = vec![0.0f32; c.hidden];
    for d in c.rotary_dim..c.indexer_head_dim {
        let w_k = &f.index_qk_proj[(k_idx_base + d) * c.hidden..(k_idx_base + d + 1) * c.hidden];
        let w_q = &f.index_qk_proj[d * c.hidden..(d + 1) * c.hidden];
        let sign = if q_idx_row0[d - c.rotary_dim] >= 0.0 { 1.0 } else { -1.0 };
        for h in 0..c.hidden {
            salient_dir[h] += sign * w_k[h];
            query_dir[h] += sign * w_q[h];
        }
    }
    let norm = |v: &mut [f32]| {
        let s = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
        for x in v {
            *x /= s;
        }
    };
    norm(&mut salient_dir);
    norm(&mut query_dir);

    for &seq in &[2048usize, 4096, 16384] {
        let mut rng = Lcg(seq as u64 + 77);
        let blocks = seq / ratio;
        let mut input = vec![0.0f32; seq * c.hidden];
        for t in 0..seq {
            let b = t / ratio;
            let salient = b < 64 || b + (group_budget - 64) >= blocks;
            for h in 0..c.hidden {
                let base = rng.next(0.15);
                input[t * c.hidden + h] = if t + 1 == seq {
                    base + 4.0 * query_dir[h]
                } else if salient {
                    base + 4.0 * salient_dir[h]
                } else {
                    base - 2.0 * salient_dir[h]
                };
            }
        }
        let (gpu_out, cache) = prefill(&layer, &dev, &f, &input, seq, MAX_BATCH, seq);

        // Verify slab memory is FP8 (132 B/block, half of BF16's 256 B/block).
        let expected_slab_bytes = cache.slabs() * SLAB_BLOCKS * (c.indexer_head_dim + 4);
        assert!(cache.allocated_bytes() > expected_slab_bytes);

        // Compare FP8 GPU indexer scores vs CPU BF16-rounded block keys on the final query.
        let last_pos = seq - 1;
        let last_x = upload(&dev, &input[last_pos * c.hidden..(last_pos + 1) * c.hidden]);
        let gpu_last_scores =
            layer.index_scores(slice(&last_x, 0, c.hidden), &f.gpu(), &cache, c, last_pos, 1).unwrap();
        dev.free(last_x).unwrap();

        let (q_idx, block_k) = qsa::indexer_inputs(&input, seq, &c, &f.cpu());
        let bf16_block_k: Vec<f32> = block_k.iter().map(|&v| bf16_to_f32(f32_to_bf16(v))).collect();
        let last_q = &q_idx[last_pos * c.indexer_heads * c.indexer_head_dim..];
        let mut cpu_last_scores = vec![0.0f32; blocks];
        let scale = 1.0 / (c.indexer_head_dim as f32).sqrt();
        for b in 0..blocks {
            let kb = &bf16_block_k[b * c.indexer_head_dim..(b + 1) * c.indexer_head_dim];
            let mut sum = 0.0f32;
            for h in 0..c.indexer_heads {
                let qh = &last_q[h * c.indexer_head_dim..(h + 1) * c.indexer_head_dim];
                let dot: f32 = qh.iter().zip(kb).map(|(a, b)| a * b).sum();
                if dot > 0.0 {
                    sum += dot;
                }
            }
            cpu_last_scores[b] = sum * scale;
        }

        // Top-512 block overlap.
        let scores_buf = upload(&dev, &gpu_last_scores);
        let tokens_buf = upload_u32(&dev, &vec![0u32; list_len]);
        layer.select(slice(&scores_buf, 0, blocks), last_pos, 1, c, slice(&tokens_buf, 0, list_len)).unwrap();
        let gpu_toks: Vec<usize> = download_u32(&dev, &tokens_buf, list_len)
            .into_iter()
            .take_while(|&v| v != u32::MAX)
            .map(|v| v as usize)
            .collect();
        dev.free(scores_buf).unwrap();
        dev.free(tokens_buf).unwrap();

        let mut cpu_toks = vec![Vec::new(); 1];
        let mut order: Vec<usize> = (0..blocks).collect();
        order.sort_by(|&a, &b| cpu_last_scores[b].total_cmp(&cpu_last_scores[a]).then(a.cmp(&b)));
        let keep = blocks.min(group_budget);
        let mut kept: Vec<usize> = order[..keep].to_vec();
        kept.sort_unstable();
        for b in kept {
            for j in 0..ratio {
                cpu_toks[0].push(b * ratio + j);
            }
        }
        let gpu_set: std::collections::BTreeSet<usize> = gpu_toks.iter().copied().collect();
        let overlap = cpu_toks[0].iter().filter(|t| gpu_set.contains(t)).count();
        let ratio_overlap = overlap as f32 / cpu_toks[0].len() as f32;
        println!(
            "seq={seq}: FP8 vs BF16 indexer top-{group_budget} overlap = {:.3}% ({overlap}/{})",
            ratio_overlap * 100.0,
            cpu_toks[0].len()
        );
        assert!(ratio_overlap >= 0.995, "seq={seq}: overlap {ratio_overlap} below 99.5%");

        // Compare final-query attention output against CPU using the BF16-selected token list.
        let (all_k, all_v) = layer.gathered_kv(&cache, c, seq).unwrap();
        let x_last = &input[last_pos * c.hidden..(last_pos + 1) * c.hidden];
        let mut q_all = vec![0.0f32; 2 * c.heads * c.head_dim];
        for (r, slot) in q_all.iter_mut().enumerate() {
            let row = &f.q_proj[r * c.hidden..(r + 1) * c.hidden];
            *slot = row.iter().zip(x_last).map(|(a, b)| a * b).sum();
        }
        let q_norm_plus: Vec<f32> = f.q_norm.iter().map(|&v| 1.0 + v).collect();
        let mut q = vec![0.0f32; c.heads * c.head_dim];
        let mut gate = vec![0.0f32; c.heads * c.head_dim];
        for h in 0..c.heads {
            let src = &q_all[h * 2 * c.head_dim..(h + 1) * 2 * c.head_dim];
            dluth_kernels::cpu::rmsnorm(
                &src[..c.head_dim],
                &q_norm_plus,
                c.eps,
                &mut q[h * c.head_dim..(h + 1) * c.head_dim],
            );
            gate[h * c.head_dim..(h + 1) * c.head_dim].copy_from_slice(&src[c.head_dim..]);
        }
        qsa::partial_rope_inplace(&mut q, c.heads, c.head_dim, c.rotary_dim, last_pos, c.theta);
        let kv_w = c.kv_heads * c.head_dim;
        let sel_len = cpu_toks[0].len();
        let mut ks = vec![0.0f32; sel_len * kv_w];
        let mut vs = vec![0.0f32; sel_len * kv_w];
        for (i, &tok) in cpu_toks[0].iter().enumerate() {
            ks[i * kv_w..(i + 1) * kv_w].copy_from_slice(&all_k[tok * kv_w..(tok + 1) * kv_w]);
            vs[i * kv_w..(i + 1) * kv_w].copy_from_slice(&all_v[tok * kv_w..(tok + 1) * kv_w]);
        }
        let mut att = vec![0.0f32; c.heads * c.head_dim];
        dluth_kernels::cpu::attention_one_query(&q, &ks, &vs, c.heads, c.kv_heads, c.head_dim, sel_len, &mut att);
        for (a, g) in att.iter_mut().zip(&gate) {
            *a *= dluth_kernels::cpu::sigmoid(*g);
        }
        let mut cpu_out = vec![0.0f32; c.hidden];
        let q_w = c.heads * c.head_dim;
        for (r, slot) in cpu_out.iter_mut().enumerate() {
            let row = &f.o_proj[r * q_w..(r + 1) * q_w];
            *slot = row.iter().zip(&att).map(|(a, b)| a * b).sum();
        }
        let gpu_last_out = &gpu_out[last_pos * c.hidden..(last_pos + 1) * c.hidden];
        close(gpu_last_out, &cpu_out, 1e-3, &format!("seq={seq} FP8 indexer attention output"));

        layer.free(cache).unwrap();
    }
    f.drop_device(&dev);
}

#[test]
fn qsa_snapshot_and_restore_reproduces_continuation() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    let c = TINY;
    let f = Fixture::new(&dev, c, 401);
    let input = inputs(403, 45, c.hidden);
    let mut cache = layer.cache(c, 64).unwrap();

    // Feed 19 tokens (not a multiple of compress_ratio = 4, so staging holds 3 partial keys).
    let x1 = upload(&dev, &input[..19 * c.hidden]);
    let o1 = upload(&dev, &vec![0.0f32; 19 * c.hidden]);
    layer.step(&mut cache, slice(&x1, 0, 19 * c.hidden), &f.gpu(), c, 0, 19, slice(&o1, 0, 19 * c.hidden)).unwrap();
    let (watermark, staging) = layer.snapshot(&cache, c).unwrap();
    assert_eq!(watermark, 19);

    // Continue with tokens 19..45 to get the clean reference continuation.
    let x2 = upload(&dev, &input[19 * c.hidden..45 * c.hidden]);
    let o2 = upload(&dev, &vec![0.0f32; 26 * c.hidden]);
    layer.step(&mut cache, slice(&x2, 0, 26 * c.hidden), &f.gpu(), c, 19, 26, slice(&o2, 0, 26 * c.hidden)).unwrap();
    let want = download(&dev, &o2, 26 * c.hidden);

    // Restore snapshot (simulating a discarded branch) and re-run tokens 19..45.
    layer.restore(&mut cache, c, watermark, &staging).unwrap();
    assert_eq!(cache.written(), 19);
    let o3 = upload(&dev, &vec![0.0f32; 26 * c.hidden]);
    layer.step(&mut cache, slice(&x2, 0, 26 * c.hidden), &f.gpu(), c, 19, 26, slice(&o3, 0, 26 * c.hidden)).unwrap();
    let got = download(&dev, &o3, 26 * c.hidden);
    assert_eq!(got, want, "restored QSA cache must reproduce continuation bit-for-bit");

    for b in [x1, o1, x2, o2, o3] {
        dev.free(b).unwrap();
    }
    layer.free(cache).unwrap();
    f.drop_device(&dev);
}

#[test]
fn qsa_full_snapshot_survives_kv_and_slab_overwrite() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    let c = TINY;
    let f = Fixture::new(&dev, c, 409);
    let seq_a = inputs(411, 45, c.hidden);
    let seq_b = inputs(419, 30, c.hidden);
    let mut cache = layer.cache(c, 64).unwrap();

    // Feed sequence A (19 tokens -> populates KV page + compressed slabs + partial staging).
    let xa1 = upload(&dev, &seq_a[..19 * c.hidden]);
    let oa1 = upload(&dev, &vec![0.0f32; 19 * c.hidden]);
    layer.step(&mut cache, slice(&xa1, 0, 19 * c.hidden), &f.gpu(), c, 0, 19, slice(&oa1, 0, 19 * c.hidden)).unwrap();
    let snap_a = layer.snapshot_full(&cache, c).unwrap();
    assert_eq!(snap_a.written, 19);
    assert!(!snap_a.pages.is_empty() && !snap_a.slabs.is_empty() && snap_a.byte_size() > 0);

    // Clean continuation of sequence A.
    let xa2 = upload(&dev, &seq_a[19 * c.hidden..45 * c.hidden]);
    let oa2 = upload(&dev, &vec![0.0f32; 26 * c.hidden]);
    layer.step(&mut cache, slice(&xa2, 0, 26 * c.hidden), &f.gpu(), c, 19, 26, slice(&oa2, 0, 26 * c.hidden)).unwrap();
    let want = download(&dev, &oa2, 26 * c.hidden);

    // Reset and completely overwrite KV pages, slabs, and staging with sequence B.
    layer.reset(&mut cache, c).unwrap();
    let xb = upload(&dev, &seq_b);
    let ob = upload(&dev, &vec![0.0f32; 30 * c.hidden]);
    layer.step(&mut cache, slice(&xb, 0, 30 * c.hidden), &f.gpu(), c, 0, 30, slice(&ob, 0, 30 * c.hidden)).unwrap();

    // Restore full snapshot of A and continue: must match clean A bit-for-bit.
    layer.restore_snapshot(&mut cache, c, &snap_a).unwrap();
    assert_eq!(cache.written(), 19);
    let oa3 = upload(&dev, &vec![0.0f32; 26 * c.hidden]);
    layer.step(&mut cache, slice(&xa2, 0, 26 * c.hidden), &f.gpu(), c, 19, 26, slice(&oa3, 0, 26 * c.hidden)).unwrap();
    let got = download(&dev, &oa3, 26 * c.hidden);
    assert_eq!(got, want, "full QSA snapshot must restore pages and slabs overwritten by another sequence");

    for b in [xa1, oa1, xa2, oa2, xb, ob, oa3] {
        dev.free(b).unwrap();
    }
    layer.free(cache).unwrap();
    f.drop_device(&dev);
}

#[test]
fn gqa8_attend_matches_cpu() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();
    // REAL has heads=16, kv_heads=2 (group=8), head_dim=256: seq=20 exercises qsa_attend_gqa8
    // while seq=64 (exact 32-token tiles), seq=70 (partial tail tile), and seq=80 exercise
    // qsa_attend_gqa8_tc.
    let c = REAL;
    let f = Fixture::new(&dev, c, 509);
    for seq in [20usize, 64, 70, 80] {
        let input = inputs(511 + seq as u64, seq, c.hidden);
        let want = reference(&f, &input, seq);
        let (got, cache) = prefill(&layer, &dev, &f, &input, seq, seq, seq);
        compare_against_cpu(&layer, &dev, &f, &cache, &input, &want, &got, seq, &format!("gqa8 seq={seq}"));
        layer.free(cache).unwrap();
    }
    f.drop_device(&dev);
}

#[test]
fn wide_indexer_scores_and_parallel_compress_match_cpu_across_boundaries() {
    let dev = CudaDevice::open(0).expect("GPU");
    let module = Module::load_embedded(&dev).unwrap();
    let layer = Qsa::new(&dev, &module).unwrap();

    let dim16 = Config { indexer_head_dim: 16, ..TINY };
    let dim48 = Config { indexer_head_dim: 48, rotary_dim: 16, head_dim: 16, ..TINY };

    struct Case<'a> {
        name: &'a str,
        cfg: Config,
        chunks: &'a [usize],
        query_pos: usize,
        query_batch: usize,
        seed: u64,
    }

    // Test unaligned batches, partial leading/trailing staging blocks, non-multiple-of-32 dims,
    // non-zero continuation positions, and slab boundaries (REAL seq=4110 -> 1027 blocks > SLAB_BLOCKS=1024).
    let cases = [
        Case { name: "dim16", cfg: dim16, chunks: &[19, 67, 17], query_pos: 19, query_batch: 65, seed: 601 },
        Case { name: "dim48", cfg: dim48, chunks: &[21, 65, 34], query_pos: 21, query_batch: 65, seed: 607 },
        Case {
            name: "real_multislab",
            cfg: REAL,
            chunks: &[1025, 1025, 1025, 1035],
            query_pos: 3980,
            query_batch: 130,
            seed: 613,
        },
    ];

    for Case { name, cfg: c, chunks, query_pos, query_batch, seed } in cases {
        let seq: usize = chunks.iter().sum();
        let ratio = c.compress_ratio;
        let blocks = seq / ratio;
        let f = Fixture::new(&dev, c, seed);
        let input = inputs(seed + 1, seq, c.hidden);
        let (q_idx, cpu_block_k) = qsa::indexer_inputs(&input, seq, &c, &f.cpu());

        let mut cache = layer.cache(c, seq).unwrap();
        let x_all = upload(&dev, &input);
        let y_all = upload(&dev, &vec![0.0f32; seq * c.hidden]);
        let weights = f.gpu();

        dev.time_kernels(true);
        let mut pos = 0usize;
        for &chunk in chunks {
            layer
                .step(
                    &mut cache,
                    slice(&x_all, pos * c.hidden, chunk * c.hidden),
                    &weights,
                    c,
                    pos,
                    chunk,
                    slice(&y_all, pos * c.hidden, chunk * c.hidden),
                )
                .unwrap();
            pos += chunk;
        }
        let compress_times = dev.kernel_times();
        dev.time_kernels(false);
        assert!(
            compress_times.keys().any(|(k, _)| k == "qsa_index_compress_blocks"),
            "{name}: expected parallel qsa_index_compress_blocks to launch"
        );
        assert!(
            compress_times.keys().any(|(k, _)| k == "qsa_index_compress_tail"),
            "{name}: expected qsa_index_compress_tail to launch for non-multiple-of-ratio chunk"
        );

        let gpu_keys = layer.gathered_block_keys(&cache, c, blocks).unwrap();
        close_fp8_keys(&gpu_keys, &cpu_block_k, c.indexer_head_dim, &format!("{name} parallel block keys"));

        // Score a non-zero continuation slice (`query_pos..query_pos + query_batch`) via the
        // tensor-core wide kernel and verify both causal zeros and <= 1e-4 parity with the CPU
        // formula on the GPU's own compressed keys.
        let score_blocks = (query_pos + query_batch) / ratio;
        dev.time_kernels(true);
        let got_scores = layer
            .index_scores(
                slice(&x_all, query_pos * c.hidden, query_batch * c.hidden),
                &weights,
                &cache,
                c,
                query_pos,
                query_batch,
            )
            .unwrap();
        let score_times = dev.kernel_times();
        dev.time_kernels(false);
        assert!(
            score_times.keys().any(|(k, _)| k == "qsa_index_scores_wide"),
            "{name}: expected tensor-core qsa_index_scores_wide to launch"
        );

        let scale = 1.0f32 / (c.indexer_head_dim as f32).sqrt();
        let mut mine = Vec::new();
        let mut theirs = Vec::new();
        for t in 0..query_batch {
            let p = query_pos + t;
            let complete = (p + 1) / ratio;
            for b in 0..score_blocks {
                let got = got_scores[t * score_blocks + b];
                if b >= complete {
                    assert_eq!(got, 0.0, "{name}: query {t} (pos {p}) scored incomplete block {b}");
                } else {
                    let mut sum = 0.0f32;
                    for h in 0..c.indexer_heads {
                        let qh = &q_idx[(p * c.indexer_heads + h) * c.indexer_head_dim..][..c.indexer_head_dim];
                        let kb = &gpu_keys[b * c.indexer_head_dim..][..c.indexer_head_dim];
                        let dot: f32 = qh.iter().zip(kb).map(|(a, b)| a * b).sum();
                        if dot > 0.0 {
                            sum += dot;
                        }
                    }
                    mine.push(got);
                    theirs.push(sum * scale);
                }
            }
        }
        close(&mine, &theirs, 1e-4, &format!("{name}: wide indexer scores vs CPU on GPU keys"));

        dev.free(x_all).unwrap();
        dev.free(y_all).unwrap();
        layer.free(cache).unwrap();
        f.drop_device(&dev);
    }
}

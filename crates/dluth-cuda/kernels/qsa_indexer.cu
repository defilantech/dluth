// The Qwen sparse-attention indexer: the compressed block keys grown one slab at a time, the
// clamped head-summed score of every complete block against a query, and the top-budget block
// selection with its trailing incomplete block. The reference is `dluth_kernels::qsa`.

#include "common.cuh"

// Round an f32 to the nearest finite FP8 E4M3FN byte (bias 7, max 448.0, round-to-nearest-even),
// matching `dluth_core::e4m3_to_f32`.
__device__ __forceinline__ unsigned char qsa_f32_to_e4m3(float x) {
    unsigned int bits = __float_as_uint(x);
    unsigned char sign = (unsigned char)((bits >> 24) & 0x80u);
    float ax = fabsf(x);
    if (!(ax > 0.0f)) return sign;
    if (ax >= 448.0f) return (unsigned char)(sign | 0x7eu);
    if (ax < 0.015625f) {
        // Subnormal range: representable values are m * 2^-9 for m in 0..=7; m == 8 rounds up to 0x08.
        int m = __float2int_rn(ax * 512.0f);
        if (m >= 8) return (unsigned char)(sign | 0x08u);
        return (unsigned char)(sign | (unsigned char)m);
    }
    unsigned int abits = bits & 0x7fffffffu;
    int exp = (int)((abits >> 23) & 0xffu) - 127 + 7;
    unsigned int frac = abits & 0x7fffffu;
    unsigned int m = frac >> 20;
    unsigned int rem = frac & 0xfffffu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) {
        ++m;
        if (m == 8u) {
            m = 0u;
            ++exp;
        }
    }
    if (exp > 15 || (exp == 15 && m > 6u)) return (unsigned char)(sign | 0x7eu);
    return (unsigned char)(sign | ((unsigned int)exp << 3) | m);
}

// A non-negative score's bit pattern orders it as its value does, except for negative zero,
// whose sign bit puts it above every positive score. It is folded onto positive zero.
__device__ __forceinline__ unsigned int qsa_score_key(float score) {
    unsigned int key = __float_as_uint(score);
    return key == 0x80000000u ? 0u : key;
}

__device__ __forceinline__ void qsa_idx_angle(unsigned int i, unsigned int rotary_dim, float theta,
                                              unsigned long long pos, float* sn, float* cs) {
    float frequency = 1.0f / powf(theta, (2.0f * (float)i) / (float)rotary_dim);
    float angle = (float)pos * frequency;
    *sn = sinf(angle);
    *cs = cosf(angle);
}

// Normalizes each indexer query head by its root mean square scaled by `1 + weight` and
// rotates its first `rotary_dim` elements. `qk` holds `heads + 1` vectors of `dim` per token;
// the last one is the raw key and is not read here. CPU reference: qsa::indexer_inputs.
extern "C" __global__ void qsa_index_q(const float* qk, const float* weight, float* q_idx,
                                       unsigned int heads, unsigned int dim, unsigned int rotary_dim,
                                       float theta, float eps, unsigned long long pos,
                                       const unsigned long long* d_pos) {
    __shared__ float xs[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int width = (heads + 1) * dim;
    const float* src = qk + (size_t)t * width + head * dim;
    float squares = 0.0f;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) squares += src[i] * src[i];
    part[threadIdx.x] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int k = 0; k < blockDim.x; ++k) total += part[k];
        part[0] = 1.0f / sqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = part[0];
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) xs[i] = src[i] * inv * (1.0f + weight[i]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    unsigned long long at = (d_pos ? *d_pos : pos) + t;
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        float sn, cs;
        qsa_idx_angle(i, rotary_dim, theta, at, &sn, &cs);
        float a = xs[i];
        float b = xs[i + half];
        xs[i] = a * cs - b * sn;
        xs[i + half] = a * sn + b * cs;
    }
    __syncthreads();
    float* dst = q_idx + ((size_t)t * heads + head) * dim;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = xs[i];
}

// Normalizes `mean[0..dim]` by its RMS scaled by `1 + weight`, rotates its first `rotary_dim`
// elements at `block * ratio`, quantizes to per-block-scaled FP8 E4M3FN, and writes the
// compressed block key and scale into the slab table. Shared by `qsa_index_compress` and
// `qsa_index_compress_blocks` so both paths stay bit-identical.
__device__ __forceinline__ void qsa_compress_finalize_block(float* mean, float* part, const float* weight,
                                                            unsigned long long* slab_table, unsigned int dim,
                                                            unsigned int ratio, unsigned int rotary_dim, float theta,
                                                            float eps, unsigned long long block,
                                                            unsigned long long slab_blocks) {
    float squares = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) squares += mean[d] * mean[d];
    part[threadIdx.x] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int k = 0; k < blockDim.x; ++k) total += part[k];
        part[0] = 1.0f / sqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = part[0];
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) mean[d] = mean[d] * inv * (1.0f + weight[d]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        float sn, cs;
        qsa_idx_angle(i, rotary_dim, theta, block * (unsigned long long)ratio, &sn, &cs);
        float a = mean[i];
        float c = mean[i + half];
        mean[i] = a * cs - c * sn;
        mean[i + half] = a * sn + c * cs;
    }
    __syncthreads();
    // Quantize the completed block key to FP8-E4M3 with one f32 per-block scale:
    // each slab stores `slab_blocks * dim` E4M3 bytes followed by `slab_blocks` f32 scales.
    float local_max = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float a = fabsf(mean[d]);
        if (a > local_max) local_max = a;
    }
    part[threadIdx.x] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float amax = 0.0f;
        for (unsigned int k = 0; k < blockDim.x; ++k) {
            if (part[k] > amax) amax = part[k];
        }
        part[0] = amax > 0.0f ? (amax / 448.0f) : 1.0f;
    }
    __syncthreads();
    float k_scale = part[0];
    float inv_scale = 1.0f / k_scale;
    unsigned long long slab = block / slab_blocks;
    unsigned long long within = block % slab_blocks;
    unsigned char* slab_base = (unsigned char*)slab_table[slab];
    unsigned char* dst = slab_base + (size_t)within * dim;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = qsa_f32_to_e4m3(mean[d] * inv_scale);
    if (threadIdx.x == 0) {
        float* scales = (float*)(slab_base + (size_t)slab_blocks * dim);
        scales[within] = k_scale;
    }
}

// Rolls the raw index keys of a batch through a staging buffer of `ratio` slots and, each
// time a block of `ratio` tokens completes, writes its compressed key: the mean of the raw
// keys, normalized by `1 + weight`, rotated at the block's first position, and stored as
// FP8 E4M3FN with a per-block f32 scale in the slab that holds that block. Used for small
// batches and CUDA-graph-captured steps (`d_pos != nullptr`). CPU reference: qsa::indexer_inputs.
extern "C" __global__ void qsa_index_compress(const float* qk, const float* weight,
                                              unsigned long long* slab_table, float* staging,
                                              unsigned int heads, unsigned int dim, unsigned int ratio,
                                              unsigned int rotary_dim, float theta, float eps,
                                              unsigned long long pos, unsigned int batch,
                                              unsigned long long slab_blocks, const unsigned long long* d_pos) {
    __shared__ float mean[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int width = (heads + 1) * dim;
    unsigned long long base_pos = d_pos ? *d_pos : pos;
    for (unsigned int b = 0; b < batch; ++b) {
        unsigned long long p = base_pos + b;
        unsigned int slot = (unsigned int)(p % (unsigned long long)ratio);
        for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x)
            staging[(size_t)slot * dim + d] = qk[(size_t)b * width + heads * dim + d];
        __syncthreads();
        if ((p + 1) % (unsigned long long)ratio != 0) continue;
        unsigned long long block = p / (unsigned long long)ratio;
        for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
            float sum = 0.0f;
            for (unsigned int j = 0; j < ratio; ++j) sum += staging[(size_t)j * dim + d];
            mean[d] = sum / (float)ratio;
        }
        __syncthreads();
        qsa_compress_finalize_block(mean, part, weight, slab_table, dim, ratio, rotary_dim, theta, eps,
                                    block, slab_blocks);
    }
}

// Parallel wide-batch block compressor: one 256-thread block per completed block in
// `[pos / ratio, (pos + batch) / ratio)`. When `pos % ratio != 0`, block 0 reads its leading
// `pos % ratio` raw keys from `staging` and the rest from `qk`; every other block reads directly
// from `qk`. Never writes `staging` so all blocks run concurrently with zero race conditions;
// `qsa_index_compress_tail` copies any trailing incomplete tokens to `staging` afterward.
// Grid: (num_complete_blocks, 1, 1), block: (256, 1, 1).
extern "C" __global__ void qsa_index_compress_blocks(const float* qk, const float* weight,
                                                     unsigned long long* slab_table, const float* staging,
                                                     unsigned int heads, unsigned int dim, unsigned int ratio,
                                                     unsigned int rotary_dim, float theta, float eps,
                                                     unsigned long long pos, unsigned int batch,
                                                     unsigned long long slab_blocks) {
    __shared__ float mean[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned long long first_block = pos / (unsigned long long)ratio;
    unsigned long long block = first_block + (unsigned long long)blockIdx.x;
    unsigned long long block_start = block * (unsigned long long)ratio;
    unsigned int width = (heads + 1) * dim;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (unsigned int j = 0; j < ratio; ++j) {
            unsigned long long p = block_start + j;
            if (p < pos) {
                sum += staging[(size_t)j * dim + d];
            } else {
                unsigned long long b = p - pos;
                if (b < (unsigned long long)batch) sum += qk[(size_t)b * width + heads * dim + d];
            }
        }
        mean[d] = sum / (float)ratio;
    }
    __syncthreads();
    qsa_compress_finalize_block(mean, part, weight, slab_table, dim, ratio, rotary_dim, theta, eps,
                                block, slab_blocks);
}

// Copies the trailing incomplete raw index keys starting at `trail_pos` into `staging` after
// `qsa_index_compress_blocks` finishes.
// Grid: (tail_count, 1, 1), block: (256, 1, 1).
extern "C" __global__ void qsa_index_compress_tail(const float* qk, float* staging, unsigned int heads,
                                                   unsigned int dim, unsigned int ratio,
                                                   unsigned long long pos, unsigned long long trail_pos) {
    unsigned long long p = trail_pos + (unsigned long long)blockIdx.x;
    unsigned long long b = p - pos;
    unsigned int slot = (unsigned int)(p % (unsigned long long)ratio);
    unsigned int width = (heads + 1) * dim;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        staging[(size_t)slot * dim + d] = qk[(size_t)b * width + heads * dim + d];
    }
}

// The clamped head sums of every complete block against every query, divided by `sqrt(dim)`.
// Parallelized across both blocks (`blockIdx.x`) and queries (`blockIdx.y`): one warp per
// `(query, block)` loads the FP8 block key once into registers and scores all `heads` against it.
// CPU reference: qsa::indexer_scores.
extern "C" __global__ void qsa_index_scores(const float* q_idx, const unsigned long long* slab_table,
                                            const float* e4m3, float* scores, unsigned int heads, unsigned int dim,
                                            unsigned long long blocks, unsigned int ratio, float scale,
                                            unsigned long long pos, unsigned int batch,
                                            unsigned long long slab_blocks, const unsigned long long* d_pos) {
    unsigned int warp = threadIdx.x / QSA_LANES;
    unsigned int lane = threadIdx.x % QSA_LANES;
    unsigned int t = blockIdx.y;
    unsigned long long b = (unsigned long long)blockIdx.x * (blockDim.x / QSA_LANES) + warp;
    if (t >= batch || b >= blocks) return;
    unsigned long long base_pos = d_pos ? *d_pos : pos;
    unsigned long long complete = (base_pos + t + 1) / (unsigned long long)ratio;
    if (b >= complete) {
        if (lane == 0) scores[(size_t)t * blocks + b] = 0.0f;
        return;
    }
    const unsigned char* slab_base = (const unsigned char*)slab_table[b / slab_blocks];
    unsigned long long within = b % slab_blocks;
    const unsigned char* base = slab_base + (size_t)within * dim;
    float k_scale = ((const float*)(slab_base + (size_t)slab_blocks * dim))[within];
    float kv[QSA_DIM_MAX / QSA_LANES];
    unsigned int slot = 0;
    for (unsigned int d = lane; d < dim; d += QSA_LANES) kv[slot++] = e4m3[base[d]];
    float sum = 0.0f;
    for (unsigned int h = 0; h < heads; ++h) {
        const float* qh = q_idx + ((size_t)t * heads + h) * dim;
        float dot = 0.0f;
        unsigned int s = 0;
        for (unsigned int d = lane; d < dim; d += QSA_LANES) dot += qh[d] * kv[s++];
        for (int o = QSA_LANES / 2; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        if (dot > 0.0f) sum += dot;
    }
    if (lane == 0) scores[(size_t)t * blocks + b] = sum * (scale * k_scale);
}

// The tokens each query attends to: the complete blocks with the highest scores, up to
// `group_budget` of them, ties broken by the lower block index, then the trailing tokens of
// the incomplete block that ends at the query. Written ascending and padded with
// `0xffffffff`. CPU reference: qsa::select_for_query.
//
// A query whose complete blocks all fit keeps all of them, which is every token up to it, so
// the dense path writes 0..=p without scoring. Beyond that the cutoff is the `group_budget`-th
// largest score, found by four passes of 8-bit radix selection over the non-negative floats'
// bit patterns, which are ordered as their values are.
extern "C" __global__ void qsa_select(const float* scores, unsigned int* tokens,
                                      unsigned long long blocks, unsigned int ratio,
                                      unsigned int group_budget, unsigned long long pos,
                                      unsigned int list_len, const unsigned long long* d_pos) {
    __shared__ unsigned int hist[256];
    __shared__ unsigned int chosen;
    __shared__ unsigned int above;
    __shared__ unsigned int counts[256];
    __shared__ unsigned int offsets[256];
    __shared__ unsigned int ties[256];
    __shared__ unsigned int tie_offsets[256];
    __shared__ unsigned int wanted;
    unsigned int t = blockIdx.x;
    unsigned long long p = (d_pos ? *d_pos : pos) + t;
    unsigned long long complete = (p + 1) / ratio;
    unsigned int* out = tokens + (size_t)t * list_len;

    if (complete <= group_budget) {
        for (unsigned long long i = threadIdx.x; i <= p; i += blockDim.x) out[i] = (unsigned int)i;
        for (unsigned long long i = p + 1 + threadIdx.x; i < list_len; i += blockDim.x) out[i] = 0xffffffffu;
        return;
    }

    unsigned int need = group_budget;
    unsigned int prefix = 0;
    for (int pass = 0; pass < 4; ++pass) {
        int shift = 24 - 8 * pass;
        if (threadIdx.x < 256) hist[threadIdx.x] = 0;
        __syncthreads();
        unsigned int mask = shift >= 24 ? 0u : (0xffffffffu << (shift + 8));
        for (unsigned long long b = threadIdx.x; b < complete; b += blockDim.x) {
            unsigned int key = qsa_score_key(scores[(size_t)t * blocks + b]);
            if ((key & mask) == prefix) atomicAdd(&hist[(key >> shift) & 0xffu], 1);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            unsigned int cumulative = 0;
            int pick = 0;
            unsigned int below = 0;
            for (int k = 255; k >= 0; --k) {
                unsigned int count = hist[k];
                if (cumulative + count >= need) {
                    pick = k;
                    below = cumulative;
                    break;
                }
                cumulative += count;
            }
            chosen = (unsigned int)pick;
            above = below;
        }
        __syncthreads();
        prefix |= chosen << shift;
        need -= above;
        __syncthreads();
    }

    // The selected set in ascending block order: every block above the cutoff, then the tied
    // ones until the budget is met. One contiguous chunk of blocks per thread keeps each
    // thread's run in order, and a prefix sum over the chunks places the runs.
    unsigned long long chunk = (complete + blockDim.x - 1) / blockDim.x;
    unsigned long long start = (unsigned long long)threadIdx.x * chunk;
    unsigned long long end = start + chunk < complete ? start + chunk : complete;
    if (start >= complete) start = end = complete;

    unsigned int high = 0;
    unsigned int tied = 0;
    for (unsigned long long b = start; b < end; ++b) {
        unsigned int key = qsa_score_key(scores[(size_t)t * blocks + b]);
        if (key > prefix) ++high;
        else if (key == prefix) ++tied;
    }
    counts[threadIdx.x] = high;
    ties[threadIdx.x] = tied;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned int running = 0;
        for (unsigned int i = 0; i < blockDim.x; ++i) {
            offsets[i] = running;
            running += counts[i];
        }
        unsigned int tie_run = 0;
        for (unsigned int i = 0; i < blockDim.x; ++i) {
            tie_offsets[i] = tie_run;
            tie_run += ties[i];
        }
        above = running;
        wanted = group_budget - running;
    }
    __syncthreads();
    unsigned int at = offsets[threadIdx.x] + (tie_offsets[threadIdx.x] < wanted ? tie_offsets[threadIdx.x] : wanted);
    unsigned int tie_seen = tie_offsets[threadIdx.x];
    for (unsigned long long b = start; b < end; ++b) {
        unsigned int key = qsa_score_key(scores[(size_t)t * blocks + b]);
        if (key > prefix) {
            for (unsigned int j = 0; j < ratio; ++j) out[at * ratio + j] = (unsigned int)(b * ratio + j);
            ++at;
        } else if (key == prefix) {
            if (tie_seen < wanted) {
                for (unsigned int j = 0; j < ratio; ++j) out[at * ratio + j] = (unsigned int)(b * ratio + j);
                ++at;
            }
            ++tie_seen;
        }
    }
    __syncthreads();

    // Exactly the budget of blocks was kept, so the trailing run starts after them.
    unsigned int written = group_budget * ratio;
    unsigned long long trailing = (p + 1) - complete * ratio;
    if (threadIdx.x == 0) {
        for (unsigned long long i = 0; i < trailing; ++i) out[written + i] = (unsigned int)(complete * ratio + i);
    }
    written += (unsigned int)trailing;
    for (unsigned int i = written + threadIdx.x; i < list_len; i += blockDim.x) out[i] = 0xffffffffu;
}

// Tiled BF16 tensor-core indexer scoring for wide batches (`batch >= 16`, `blocks >= 16`,
// `dim <= 128`, `dim % 16 == 0`). Each 256-thread CTA scores a 64-query by 64-block tile:
//   - Causal tiles entirely past the last query's complete block exit after zeroing `scores`.
//   - All 64 FP8 E4M3FN block keys are dequantized ONCE into exact BF16 in shared memory
//     (`e4m3` has 3 mantissa bits so `float_bits >> 16` is bit-exact in BF16) and reused across
//     every indexer head and all 64 queries in the tile.
//   - Each f32 query vector is split into two BF16 pieces (`bf16_two`, ~17 significant bits)
//     and multiplied against the exact BF16 keys via `mma.sync.aligned.m16n8k16.row.col`.
//   - Each head's dot product is ReLU-clamped in registers before summing into `scores`.
// Static shared memory: ~28.3 KB (< 48 KB).
// Grid: (ceil(blocks / 64), ceil(batch / 64), 1), block: (256, 1, 1).
#define QIS_BM 64
#define QIS_BN 64
#define QIS_BK 32
#define QIS_K_MAX 128
#define QIS_K_STRIDE 136
#define QIS_Q_STRIDE 40

__device__ __forceinline__ void qsa_idx_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3,
                                                          unsigned int a0, unsigned int a1, unsigned int a2,
                                                          unsigned int a3, unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void qsa_index_scores_wide(const float* q_idx, const unsigned long long* slab_table,
                                                 const float* e4m3, float* scores, unsigned int heads,
                                                 unsigned int dim, unsigned long long blocks, unsigned int ratio,
                                                 float scale, unsigned long long pos, unsigned int batch,
                                                 unsigned long long slab_blocks, const unsigned long long* d_pos) {
    __shared__ unsigned short s_e4m3[256];
    __shared__ float k_scale_sh[QIS_BN];
    __shared__ const unsigned char* k_ptr_sh[QIS_BN];
    __shared__ __align__(16) unsigned short k_sh[QIS_BN][QIS_K_STRIDE];
    __shared__ __align__(16) unsigned short q_hi[QIS_BM][QIS_Q_STRIDE];
    __shared__ __align__(16) unsigned short q_lo[QIS_BM][QIS_Q_STRIDE];

    unsigned int tid = threadIdx.x;
    unsigned int t0 = blockIdx.y * QIS_BM;
    unsigned long long b0 = (unsigned long long)blockIdx.x * QIS_BN;
    if (t0 >= batch || b0 >= blocks) return;

    unsigned long long base_pos = d_pos ? *d_pos : pos;
    unsigned int last_t = (t0 + QIS_BM < batch) ? (t0 + QIS_BM - 1u) : (batch - 1u);
    unsigned long long max_complete = (base_pos + (unsigned long long)last_t + 1ULL) / (unsigned long long)ratio;

    // Whole tile lies above the causal diagonal: zero valid entries and exit immediately.
    if (b0 >= max_complete) {
        unsigned int t_rows = (t0 + QIS_BM <= batch) ? QIS_BM : (batch - t0);
        unsigned int b_cols = (b0 + QIS_BN <= blocks) ? QIS_BN : (unsigned int)(blocks - b0);
        for (unsigned int idx = tid; idx < t_rows * b_cols; idx += 256u) {
            unsigned int tr = idx / b_cols;
            unsigned int bc = idx % b_cols;
            scores[(size_t)(t0 + tr) * blocks + (b0 + bc)] = 0.0f;
        }
        return;
    }

    // Every FP8 E4M3FN value has 3 mantissa bits, so its upper 16 IEEE-754 bits are exact BF16.
    s_e4m3[tid] = (unsigned short)(__float_as_uint(e4m3[tid]) >> 16);

    unsigned long long k_limit = (blocks < max_complete) ? blocks : max_complete;
    if (tid < QIS_BN) {
        unsigned long long b = b0 + (unsigned long long)tid;
        if (b < k_limit) {
            const unsigned char* slab_base = (const unsigned char*)slab_table[b / slab_blocks];
            unsigned long long within = b % slab_blocks;
            k_ptr_sh[tid] = slab_base + (size_t)within * dim;
            k_scale_sh[tid] = ((const float*)(slab_base + (size_t)slab_blocks * dim))[within];
        } else {
            k_ptr_sh[tid] = nullptr;
            k_scale_sh[tid] = 0.0f;
        }
    }
    __syncthreads();

    // Cooperatively load and dequantize the 64 block keys once across all heads.
    unsigned int words = dim >> 2;
    unsigned int total_words = QIS_BN * words;
    for (unsigned int idx = tid; idx < total_words; idx += 256u) {
        unsigned int br = idx / words;
        unsigned int wc = idx % words;
        unsigned int d4 = wc << 2;
        const unsigned char* base = k_ptr_sh[br];
        if (base != nullptr) {
            unsigned int packed = *reinterpret_cast<const unsigned int*>(base + d4);
            k_sh[br][d4 + 0u] = s_e4m3[packed & 0xffu];
            k_sh[br][d4 + 1u] = s_e4m3[(packed >> 8) & 0xffu];
            k_sh[br][d4 + 2u] = s_e4m3[(packed >> 16) & 0xffu];
            k_sh[br][d4 + 3u] = s_e4m3[(packed >> 24) & 0xffu];
        } else {
            k_sh[br][d4 + 0u] = 0u;
            k_sh[br][d4 + 1u] = 0u;
            k_sh[br][d4 + 2u] = 0u;
            k_sh[br][d4 + 3u] = 0u;
        }
    }
    __syncthreads();

    float sum[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        sum[nt][0] = 0.0f;
        sum[nt][1] = 0.0f;
        sum[nt][2] = 0.0f;
        sum[nt][3] = 0.0f;
    }

    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_m = warp >> 1;  // 0..3 -> 16 queries per warp
    unsigned int warp_n = warp & 1u;  // 0..1 -> 32 blocks per warp
    unsigned int group = lane >> 2;   // 0..7
    unsigned int tin = lane & 3u;     // 0..3
    unsigned int m_base = warp_m * 16u;
    unsigned int n_base = warp_n * 32u;

    for (unsigned int h = 0u; h < heads; ++h) {
        float dot[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            dot[nt][0] = 0.0f;
            dot[nt][1] = 0.0f;
            dot[nt][2] = 0.0f;
            dot[nt][3] = 0.0f;
        }

        for (unsigned int d0 = 0u; d0 < dim; d0 += QIS_BK) {
            unsigned int d_tile = (dim - d0 < QIS_BK) ? (dim - d0) : QIS_BK;
            for (unsigned int idx = tid; idx < QIS_BM * QIS_BK; idx += 256u) {
                unsigned int tr = idx >> 5;
                unsigned int dc = idx & 31u;
                unsigned int t = t0 + tr;
                if (t < batch && dc < d_tile) {
                    float v = q_idx[((size_t)t * heads + h) * dim + d0 + dc];
                    unsigned short hi, lo;
                    bf16_two(v, &hi, &lo);
                    q_hi[tr][dc] = hi;
                    q_lo[tr][dc] = lo;
                } else {
                    q_hi[tr][dc] = 0u;
                    q_lo[tr][dc] = 0u;
                }
            }
            __syncthreads();

            for (unsigned int ks = 0u; ks < d_tile; ks += 16u) {
                unsigned int k_full = d0 + ks;
                unsigned int a_hi0 = *reinterpret_cast<const unsigned int*>(&q_hi[m_base + group][ks + tin * 2u]);
                unsigned int a_hi1 = *reinterpret_cast<const unsigned int*>(&q_hi[m_base + group + 8u][ks + tin * 2u]);
                unsigned int a_hi2 =
                    *reinterpret_cast<const unsigned int*>(&q_hi[m_base + group][ks + tin * 2u + 8u]);
                unsigned int a_hi3 =
                    *reinterpret_cast<const unsigned int*>(&q_hi[m_base + group + 8u][ks + tin * 2u + 8u]);

                unsigned int a_lo0 = *reinterpret_cast<const unsigned int*>(&q_lo[m_base + group][ks + tin * 2u]);
                unsigned int a_lo1 = *reinterpret_cast<const unsigned int*>(&q_lo[m_base + group + 8u][ks + tin * 2u]);
                unsigned int a_lo2 =
                    *reinterpret_cast<const unsigned int*>(&q_lo[m_base + group][ks + tin * 2u + 8u]);
                unsigned int a_lo3 =
                    *reinterpret_cast<const unsigned int*>(&q_lo[m_base + group + 8u][ks + tin * 2u + 8u]);

#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    unsigned int nb = n_base + (unsigned int)nt * 8u + group;
                    unsigned int b0_w = *reinterpret_cast<const unsigned int*>(&k_sh[nb][k_full + tin * 2u]);
                    unsigned int b1_w = *reinterpret_cast<const unsigned int*>(&k_sh[nb][k_full + tin * 2u + 8u]);
                    qsa_idx_mma_m16n8k16_bf16(dot[nt][0], dot[nt][1], dot[nt][2], dot[nt][3], a_hi0, a_hi1, a_hi2,
                                              a_hi3, b0_w, b1_w);
                    qsa_idx_mma_m16n8k16_bf16(dot[nt][0], dot[nt][1], dot[nt][2], dot[nt][3], a_lo0, a_lo1, a_lo2,
                                              a_lo3, b0_w, b1_w);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            if (dot[nt][0] > 0.0f) sum[nt][0] += dot[nt][0];
            if (dot[nt][1] > 0.0f) sum[nt][1] += dot[nt][1];
            if (dot[nt][2] > 0.0f) sum[nt][2] += dot[nt][2];
            if (dot[nt][3] > 0.0f) sum[nt][3] += dot[nt][3];
        }
    }

    unsigned int row0 = t0 + m_base + group;
    unsigned int row1 = row0 + 8u;
    unsigned long long comp0 =
        (row0 < batch) ? (base_pos + (unsigned long long)row0 + 1ULL) / (unsigned long long)ratio : 0ULL;
    unsigned long long comp1 =
        (row1 < batch) ? (base_pos + (unsigned long long)row1 + 1ULL) / (unsigned long long)ratio : 0ULL;

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        unsigned int col_local0 = n_base + (unsigned int)nt * 8u + tin * 2u;
        unsigned int col_local1 = col_local0 + 1u;
        unsigned long long b_col0 = b0 + (unsigned long long)col_local0;
        unsigned long long b_col1 = b0 + (unsigned long long)col_local1;
        float s0 = scale * k_scale_sh[col_local0];
        float s1 = scale * k_scale_sh[col_local1];
        if (row0 < batch) {
            if (b_col0 < blocks) scores[(size_t)row0 * blocks + b_col0] = (b_col0 < comp0) ? (sum[nt][0] * s0) : 0.0f;
            if (b_col1 < blocks) scores[(size_t)row0 * blocks + b_col1] = (b_col1 < comp0) ? (sum[nt][1] * s1) : 0.0f;
        }
        if (row1 < batch) {
            if (b_col0 < blocks) scores[(size_t)row1 * blocks + b_col0] = (b_col0 < comp1) ? (sum[nt][2] * s0) : 0.0f;
            if (b_col1 < blocks) scores[(size_t)row1 * blocks + b_col1] = (b_col1 < comp1) ? (sum[nt][3] * s1) : 0.0f;
        }
    }
}

__device__ __forceinline__ unsigned long long qsa_idx_mrope_coord(unsigned int i, unsigned int pt,
                                                                  unsigned int ph, unsigned int pw,
                                                                  unsigned int sec_h, unsigned int sec_w) {
    if (i % 3u == 1u && i < sec_h * 3u) return (unsigned long long)ph;
    if (i % 3u == 2u && i < sec_w * 3u) return (unsigned long long)pw;
    return (unsigned long long)pt;
}

// Like `qsa_index_q`, rotating indexer queries with 3D interleaved mRoPE coordinates
// `pos_thw[(pos + t) * 3 + 0..3]`. CPU reference: `qsa::decode_step_mrope`.
extern "C" __global__ void qsa_index_q_mrope(const float* qk, const float* weight, float* q_idx,
                                             const unsigned int* pos_thw, unsigned int heads, unsigned int dim,
                                             unsigned int rotary_dim, unsigned int sec_h, unsigned int sec_w,
                                             float theta, float eps, unsigned long long pos) {
    __shared__ float xs[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int width = (heads + 1) * dim;
    const float* src = qk + (size_t)t * width + head * dim;
    float squares = 0.0f;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) squares += src[i] * src[i];
    part[threadIdx.x] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int k = 0; k < blockDim.x; ++k) total += part[k];
        part[0] = 1.0f / sqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = part[0];
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) xs[i] = src[i] * inv * (1.0f + weight[i]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    size_t p_off = (size_t)(pos + t) * 3;
    unsigned int pt = pos_thw[p_off];
    unsigned int ph = pos_thw[p_off + 1];
    unsigned int pw = pos_thw[p_off + 2];
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        unsigned long long at = qsa_idx_mrope_coord(i, pt, ph, pw, sec_h, sec_w);
        float sn, cs;
        qsa_idx_angle(i, rotary_dim, theta, at, &sn, &cs);
        float a = xs[i];
        float b = xs[i + half];
        xs[i] = a * cs - b * sn;
        xs[i + half] = a * sn + b * cs;
    }
    __syncthreads();
    float* dst = q_idx + ((size_t)t * heads + head) * dim;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) dst[i] = xs[i];
}

// Like `qsa_compress_finalize_block`, rotating the compressed block key with group-start 3D
// mRoPE coordinate `pos_thw[(block * ratio) * 3 + 0..3]`.
__device__ __forceinline__ void qsa_compress_finalize_block_mrope(
    float* mean, float* part, const float* weight, unsigned long long* slab_table,
    const unsigned int* pos_thw, unsigned int dim, unsigned int ratio, unsigned int rotary_dim,
    unsigned int sec_h, unsigned int sec_w, float theta, float eps, unsigned long long block,
    unsigned long long slab_blocks) {
    float squares = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) squares += mean[d] * mean[d];
    part[threadIdx.x] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int k = 0; k < blockDim.x; ++k) total += part[k];
        part[0] = 1.0f / sqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = part[0];
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) mean[d] = mean[d] * inv * (1.0f + weight[d]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    size_t p_off = (size_t)(block * (unsigned long long)ratio) * 3;
    unsigned int pt = pos_thw[p_off];
    unsigned int ph = pos_thw[p_off + 1];
    unsigned int pw = pos_thw[p_off + 2];
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        unsigned long long at = qsa_idx_mrope_coord(i, pt, ph, pw, sec_h, sec_w);
        float sn, cs;
        qsa_idx_angle(i, rotary_dim, theta, at, &sn, &cs);
        float a = mean[i];
        float c = mean[i + half];
        mean[i] = a * cs - c * sn;
        mean[i + half] = a * sn + c * cs;
    }
    __syncthreads();
    float local_max = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float a = fabsf(mean[d]);
        if (a > local_max) local_max = a;
    }
    part[threadIdx.x] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float amax = 0.0f;
        for (unsigned int k = 0; k < blockDim.x; ++k) {
            if (part[k] > amax) amax = part[k];
        }
        part[0] = amax > 0.0f ? (amax / 448.0f) : 1.0f;
    }
    __syncthreads();
    float k_scale = part[0];
    float inv_scale = 1.0f / k_scale;
    unsigned long long slab = block / slab_blocks;
    unsigned long long within = block % slab_blocks;
    unsigned char* slab_base = (unsigned char*)slab_table[slab];
    unsigned char* dst = slab_base + (size_t)within * dim;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = qsa_f32_to_e4m3(mean[d] * inv_scale);
    if (threadIdx.x == 0) {
        float* scales = (float*)(slab_base + (size_t)slab_blocks * dim);
        scales[within] = k_scale;
    }
}

// Like `qsa_index_compress`, rotating completed blocks with group-start 3D mRoPE coordinates.
extern "C" __global__ void qsa_index_compress_mrope(
    const float* qk, const float* weight, unsigned long long* slab_table, float* staging,
    const unsigned int* pos_thw, unsigned int heads, unsigned int dim, unsigned int ratio,
    unsigned int rotary_dim, unsigned int sec_h, unsigned int sec_w, float theta, float eps,
    unsigned long long pos, unsigned int batch, unsigned long long slab_blocks) {
    __shared__ float mean[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int width = (heads + 1) * dim;
    for (unsigned int b = 0; b < batch; ++b) {
        unsigned long long p = pos + b;
        unsigned int slot = (unsigned int)(p % (unsigned long long)ratio);
        for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x)
            staging[(size_t)slot * dim + d] = qk[(size_t)b * width + heads * dim + d];
        __syncthreads();
        if ((p + 1) % (unsigned long long)ratio != 0) continue;
        unsigned long long block = p / (unsigned long long)ratio;
        for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
            float sum = 0.0f;
            for (unsigned int j = 0; j < ratio; ++j) sum += staging[(size_t)j * dim + d];
            mean[d] = sum / (float)ratio;
        }
        __syncthreads();
        qsa_compress_finalize_block_mrope(mean, part, weight, slab_table, pos_thw, dim, ratio, rotary_dim,
                                          sec_h, sec_w, theta, eps, block, slab_blocks);
    }
}

// Parallel wide-batch block compressor with group-start 3D mRoPE coordinates.
extern "C" __global__ void qsa_index_compress_blocks_mrope(
    const float* qk, const float* weight, unsigned long long* slab_table, const float* staging,
    const unsigned int* pos_thw, unsigned int heads, unsigned int dim, unsigned int ratio,
    unsigned int rotary_dim, unsigned int sec_h, unsigned int sec_w, float theta, float eps,
    unsigned long long pos, unsigned int batch, unsigned long long slab_blocks) {
    __shared__ float mean[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned long long first_block = pos / (unsigned long long)ratio;
    unsigned long long block = first_block + (unsigned long long)blockIdx.x;
    unsigned long long block_start = block * (unsigned long long)ratio;
    unsigned int width = (heads + 1) * dim;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float sum = 0.0f;
        for (unsigned int j = 0; j < ratio; ++j) {
            unsigned long long p = block_start + j;
            if (p < pos) {
                sum += staging[(size_t)j * dim + d];
            } else {
                unsigned long long b = p - pos;
                if (b < (unsigned long long)batch) sum += qk[(size_t)b * width + heads * dim + d];
            }
        }
        mean[d] = sum / (float)ratio;
    }
    __syncthreads();
    qsa_compress_finalize_block_mrope(mean, part, weight, slab_table, pos_thw, dim, ratio, rotary_dim,
                                      sec_h, sec_w, theta, eps, block, slab_blocks);
}

// Like `qsa_compress_finalize_block`, rotating the completed block key with an explicit
// scalar RoPE coordinate `rope_start` instead of `block * ratio`.
__device__ __forceinline__ void qsa_compress_finalize_block_at(float* mean, float* part, const float* weight,
                                                               unsigned long long* slab_table, unsigned int dim,
                                                               unsigned int rotary_dim, float theta, float eps,
                                                               unsigned long long block, unsigned long long rope_start,
                                                               unsigned long long slab_blocks) {
    float squares = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) squares += mean[d] * mean[d];
    part[threadIdx.x] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int k = 0; k < blockDim.x; ++k) total += part[k];
        part[0] = 1.0f / sqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = part[0];
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) mean[d] = mean[d] * inv * (1.0f + weight[d]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        float sn, cs;
        qsa_idx_angle(i, rotary_dim, theta, rope_start, &sn, &cs);
        float a = mean[i];
        float c = mean[i + half];
        mean[i] = a * cs - c * sn;
        mean[i + half] = a * sn + c * cs;
    }
    __syncthreads();
    float local_max = 0.0f;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
        float a = fabsf(mean[d]);
        if (a > local_max) local_max = a;
    }
    part[threadIdx.x] = local_max;
    __syncthreads();
    if (threadIdx.x == 0) {
        float amax = 0.0f;
        for (unsigned int k = 0; k < blockDim.x; ++k) {
            if (part[k] > amax) amax = part[k];
        }
        part[0] = amax > 0.0f ? (amax / 448.0f) : 1.0f;
    }
    __syncthreads();
    float k_scale = part[0];
    float inv_scale = 1.0f / k_scale;
    unsigned long long slab = block / slab_blocks;
    unsigned long long within = block % slab_blocks;
    unsigned char* slab_base = (unsigned char*)slab_table[slab];
    unsigned char* dst = slab_base + (size_t)within * dim;
    for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) dst[d] = qsa_f32_to_e4m3(mean[d] * inv_scale);
    if (threadIdx.x == 0) {
        float* scales = (float*)(slab_base + (size_t)slab_blocks * dim);
        scales[within] = k_scale;
    }
}

// Like `qsa_index_compress`, rotating each completed block key at
// `rope_start = (base_rope + b) - (ratio - 1)` so post-image text decode and speculative
// verification remain inside CUDA graphs for arbitrary `rope_delta`.
extern "C" __global__ void qsa_index_compress_shifted(
    const float* qk, const float* weight, unsigned long long* slab_table, float* staging,
    unsigned int heads, unsigned int dim, unsigned int ratio, unsigned int rotary_dim, float theta,
    float eps, unsigned long long pos, unsigned long long rope_pos, unsigned int batch,
    unsigned long long slab_blocks, const unsigned long long* d_pos, const unsigned long long* d_rope_pos) {
    __shared__ float mean[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int width = (heads + 1) * dim;
    unsigned long long base_pos = d_pos ? *d_pos : pos;
    unsigned long long base_rope = d_rope_pos ? *d_rope_pos : rope_pos;
    for (unsigned int b = 0; b < batch; ++b) {
        unsigned long long p = base_pos + b;
        unsigned int slot = (unsigned int)(p % (unsigned long long)ratio);
        for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x)
            staging[(size_t)slot * dim + d] = qk[(size_t)b * width + heads * dim + d];
        __syncthreads();
        if ((p + 1) % (unsigned long long)ratio != 0) continue;
        unsigned long long block = p / (unsigned long long)ratio;
        unsigned long long rope_start = base_rope + b - (unsigned long long)(ratio - 1u);
        for (unsigned int d = threadIdx.x; d < dim; d += blockDim.x) {
            float sum = 0.0f;
            for (unsigned int j = 0; j < ratio; ++j) sum += staging[(size_t)j * dim + d];
            mean[d] = sum / (float)ratio;
        }
        __syncthreads();
        qsa_compress_finalize_block_at(mean, part, weight, slab_table, dim, rotary_dim, theta, eps, block,
                                       rope_start, slab_blocks);
    }
}

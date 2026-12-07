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

// Rolls the raw index keys of a batch through a staging buffer of `ratio` slots and, each
// time a block of `ratio` tokens completes, writes its compressed key: the mean of the raw
// keys, normalized by `1 + weight`, rotated at the block's first position, and stored as
// BF16 in the slab that holds that block. Blocks complete in position order, so one block
// watches the whole batch in order. CPU reference: qsa::indexer_inputs' block loop.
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

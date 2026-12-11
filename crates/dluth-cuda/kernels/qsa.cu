// Qwen sparse attention: partial interleaved mRoPE, the split of the q projection into the
// query and its sigmoid gate, and the attention itself over a page table of BF16 keys and
// values. The reference is `dluth_kernels::qsa`, token after token.

#include "common.cuh"

// Elements of a head each lane holds, the head being `QSA_DIM_MAX` wide and a warp
// `QSA_LANES` lanes.
#define QSA_GROUP (QSA_DIM_MAX / QSA_LANES)

// A BF16 bit pattern widened back to a float. `bf16_to_f32` on the host is the same shift.
__device__ __forceinline__ float qsa_f32(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// The angle and its sine and cosine for element pair `i` at absolute position `pos`.
//
// The mRoPE layout for text repeats its frequency vector, so element `i` and element
// `i + rotary_dim / 2` share one frequency, and only the first `rotary_dim` elements of a
// head move. CPU reference: qsa::partial_rope_inplace.
__device__ __forceinline__ void qsa_angle(unsigned int i, unsigned int rotary_dim, float theta,
                                          unsigned long long pos, float* sn, float* cs) {
    float frequency = 1.0f / powf(theta, (2.0f * (float)i) / (float)rotary_dim);
    float angle = (float)pos * frequency;
    *sn = sinf(angle);
    *cs = cosf(angle);
}

// `part[0]` becomes `1 / sqrt(mean(x^2) + eps)` for the `dim` values of `x`. Every thread of
// the block takes part, so `part` must have `blockDim.x` entries.
__device__ __forceinline__ float qsa_rms_inv(const float* x, unsigned int dim, float eps, float* part) {
    float squares = 0.0f;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) squares += x[i] * x[i];
    part[threadIdx.x] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        for (unsigned int t = 0; t < blockDim.x; ++t) total += part[t];
        part[0] = 1.0f / sqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    return part[0];
}

// Splits the `q_proj` output of one (token, head) into the query and its gate, normalizes the
// query by its own root mean square scaled by `1 + weight`, and rotates its first
// `rotary_dim` elements. The value at `src[dim + i]` is the gate and is copied unchanged.
// CPU reference: qsa::attention's q/gate split followed by qsa::per_head_norm.
extern "C" __global__ void qsa_prep_q(const float* qg, const float* weight, float* q, float* gate,
                                      unsigned int heads, unsigned int dim, unsigned int rotary_dim,
                                      float theta, float eps, unsigned long long pos,
                                      const unsigned long long* d_pos) {
    __shared__ float xs[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    const float* src = qg + ((size_t)t * heads + head) * 2 * dim;
    float inv = qsa_rms_inv(src, dim, eps, part);
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) xs[i] = src[i] * inv * (1.0f + weight[i]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    unsigned long long at = (d_pos ? *d_pos : pos) + t;
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        float sn, cs;
        qsa_angle(i, rotary_dim, theta, at, &sn, &cs);
        float a = xs[i];
        float b = xs[i + half];
        xs[i] = a * cs - b * sn;
        xs[i + half] = a * sn + b * cs;
    }
    __syncthreads();
    float* dst = q + ((size_t)t * heads + head) * dim;
    float* gdst = gate + ((size_t)t * heads + head) * dim;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = xs[i];
        gdst[i] = src[dim + i];
    }
}

// Normalizes one (token, key head) of the `k_proj` output the same way and rotates it, and
// copies the matching value. The value is not normalized. CPU reference: qsa::attention's
// per_head_norm on k, and the raw copy of v.
extern "C" __global__ void qsa_prep_kv(const float* k_raw, const float* v_raw, const float* weight,
                                       float* k, float* v, unsigned int kv_heads, unsigned int dim,
                                       unsigned int rotary_dim, float theta, float eps, unsigned long long pos,
                                       const unsigned long long* d_pos) {
    __shared__ float xs[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int kv_head = blockIdx.x;
    unsigned int t = blockIdx.y;
    const float* src = k_raw + ((size_t)t * kv_heads + kv_head) * dim;
    float inv = qsa_rms_inv(src, dim, eps, part);
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) xs[i] = src[i] * inv * (1.0f + weight[i]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    unsigned long long at = (d_pos ? *d_pos : pos) + t;
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        float sn, cs;
        qsa_angle(i, rotary_dim, theta, at, &sn, &cs);
        float a = xs[i];
        float b = xs[i + half];
        xs[i] = a * cs - b * sn;
        xs[i + half] = a * sn + b * cs;
    }
    __syncthreads();
    float* kdst = k + ((size_t)t * kv_heads + kv_head) * dim;
    float* vdst = v + ((size_t)t * kv_heads + kv_head) * dim;
    const float* vsrc = v_raw + ((size_t)t * kv_heads + kv_head) * dim;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        kdst[i] = xs[i];
        vdst[i] = vsrc[i];
    }
}

// Appends a batch of prepared keys and values to the page table as BF16.
//
// Page `p / page_tokens` of the table holds both, K first: element `d` of head `h` at slot
// `s` is at `((h * page_tokens + s) * dim + d)`, and the value's copy starts `kv_heads *
// page_tokens * dim` elements later.
extern "C" __global__ void qsa_append(const float* k, const float* v, unsigned long long* table,
                                      unsigned int kv_heads, unsigned int dim, unsigned int page_tokens,
                                      unsigned long long pos, unsigned int batch, const unsigned long long* d_pos) {
    unsigned int heads_width = kv_heads * dim;
    size_t total = (size_t)batch * heads_width;
    unsigned long long base_pos = d_pos ? *d_pos : pos;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total;
         e += (size_t)gridDim.x * blockDim.x) {
        unsigned int b = (unsigned int)(e / heads_width);
        unsigned int rest = (unsigned int)(e % heads_width);
        unsigned int h = rest / dim;
        unsigned int d = rest % dim;
        unsigned long long p = base_pos + b;
        unsigned long long page = p / page_tokens;
        unsigned long long slot = p % page_tokens;
        unsigned short* base = (unsigned short*)table[page];
        size_t at = ((size_t)h * page_tokens + (size_t)slot) * dim + d;
        base[at] = bf16_nearest(k[e]);
        base[at + (size_t)kv_heads * page_tokens * dim] = bf16_nearest(v[e]);
    }
}

// Helper: load 8 BF16 elements via one 16-byte uint4 load, compute dot with 8 q floats.
__device__ __forceinline__ float qsa_dot8_bf16(const uint4 bits, const float4 qlo, const float4 qhi) {
    return __uint_as_float(bits.x << 16) * qlo.x + __uint_as_float(bits.x & 0xffff0000u) * qlo.y
         + __uint_as_float(bits.y << 16) * qlo.z + __uint_as_float(bits.y & 0xffff0000u) * qlo.w
         + __uint_as_float(bits.z << 16) * qhi.x + __uint_as_float(bits.z & 0xffff0000u) * qhi.y
         + __uint_as_float(bits.w << 16) * qhi.z + __uint_as_float(bits.w & 0xffff0000u) * qhi.w;
}

__device__ __forceinline__ void qsa_acc8_bf16(const uint4 bits, float corr, float w, float* acc) {
    acc[0] = acc[0] * corr + w * __uint_as_float(bits.x << 16);
    acc[1] = acc[1] * corr + w * __uint_as_float(bits.x & 0xffff0000u);
    acc[2] = acc[2] * corr + w * __uint_as_float(bits.y << 16);
    acc[3] = acc[3] * corr + w * __uint_as_float(bits.y & 0xffff0000u);
    acc[4] = acc[4] * corr + w * __uint_as_float(bits.z << 16);
    acc[5] = acc[5] * corr + w * __uint_as_float(bits.z & 0xffff0000u);
    acc[6] = acc[6] * corr + w * __uint_as_float(bits.w << 16);
    acc[7] = acc[7] * corr + w * __uint_as_float(bits.w & 0xffff0000u);
}

// One query head's attention over the tokens `tokens` names, read from the page table, with
// an online softmax so the list is seen once. One warp per (token, head).
//
// The token list is ascending and padded with `0xffffffff`, the same list `qsa_select`
// writes; the softmax's running maximum is rescaled as the list grows, which is the plain
// softmax of the same scores. CPU reference: qsa::attention's softmax and value sum.
extern "C" __global__ void qsa_attend(const float* q, const unsigned int* tokens,
                                      const unsigned long long* table, float* out,
                                      unsigned int heads, unsigned int kv_heads, unsigned int dim,
                                      unsigned long long page_tokens, unsigned int list_len,
                                      float scale) {
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int lane = threadIdx.x;
    unsigned int group = heads / kv_heads;
    unsigned int kv_head = head / group;
    const float* qv = q + ((size_t)t * heads + head) * dim;
    const unsigned int* list = tokens + (size_t)t * list_len;
    size_t kv_stride = (size_t)kv_heads * page_tokens * dim;
    float* dst = out + ((size_t)t * heads + head) * dim;

    if (dim == 256) {
        unsigned int d0 = lane * 8;
        float4 qlo = *reinterpret_cast<const float4*>(qv + d0);
        float4 qhi = *reinterpret_cast<const float4*>(qv + d0 + 4);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float running_max = -INFINITY;
        float running_sum = 0.0f;
        for (unsigned int i = 0; i < list_len; ++i) {
            unsigned int p = list[i];
            if (p == 0xffffffffu) break;
            unsigned long long page = p / page_tokens;
            unsigned long long slot = p % page_tokens;
            const unsigned short* base = (const unsigned short*)table[page];
            size_t at = ((size_t)kv_head * page_tokens + (size_t)slot) * 256 + d0;
            uint4 kbits = *reinterpret_cast<const uint4*>(base + at);
            float dot = qsa_dot8_bf16(kbits, qlo, qhi);
            for (int o = QSA_LANES / 2; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            float score = dot * scale;
            float next = fmaxf(running_max, score);
            float correction = expf(running_max - next);
            float weight = expf(score - next);
            running_sum = running_sum * correction + weight;
            uint4 vbits = *reinterpret_cast<const uint4*>(base + at + kv_stride);
            qsa_acc8_bf16(vbits, correction, weight, acc);
            running_max = next;
        }
        float inv = 1.0f / running_sum;
        float4 olo = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
        float4 ohi = make_float4(acc[4] * inv, acc[5] * inv, acc[6] * inv, acc[7] * inv);
        *reinterpret_cast<float4*>(dst + d0) = olo;
        *reinterpret_cast<float4*>(dst + d0 + 4) = ohi;
        return;
    }

    float qreg[QSA_GROUP];
    float acc[QSA_GROUP];
#pragma unroll
    for (int j = 0; j < QSA_GROUP; ++j) {
        unsigned int d = lane + QSA_LANES * j;
        qreg[j] = d < dim ? qv[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    for (unsigned int i = 0; i < list_len; ++i) {
        unsigned int p = list[i];
        if (p == 0xffffffffu) break;
        unsigned long long page = p / page_tokens;
        unsigned long long slot = p % page_tokens;
        const unsigned short* base = (const unsigned short*)table[page];
        size_t at = ((size_t)kv_head * page_tokens + (size_t)slot) * dim;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < QSA_GROUP; ++j) {
            unsigned int d = lane + QSA_LANES * j;
            if (d < dim) dot += qreg[j] * qsa_f32(base[at + d]);
        }
        for (int o = QSA_LANES / 2; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        float score = dot * scale;
        float next = fmaxf(running_max, score);
        float correction = expf(running_max - next);
        float weight = expf(score - next);
        running_sum = running_sum * correction + weight;
#pragma unroll
        for (int j = 0; j < QSA_GROUP; ++j) {
            unsigned int d = lane + QSA_LANES * j;
            if (d < dim) acc[j] = acc[j] * correction + weight * qsa_f32(base[at + kv_stride + d]);
        }
        running_max = next;
    }

#pragma unroll
    for (int j = 0; j < QSA_GROUP; ++j) {
        unsigned int d = lane + QSA_LANES * j;
        if (d < dim) dst[d] = acc[j] / running_sum;
    }
}

// FlashDecoding split-K stage 1: each warp handles a slice of `list_len` tokens and writes
// its partial online-softmax state `(partial_m, partial_l, partial_o)`.
// Grid: (heads, batch, splits), block: (32, 1, 1).
extern "C" __global__ void qsa_attend_split(const float* q, const unsigned int* tokens,
                                            const unsigned long long* table, float* partial_m,
                                            float* partial_l, float* partial_o, unsigned int heads,
                                            unsigned int kv_heads, unsigned int dim,
                                            unsigned long long page_tokens, unsigned int list_len,
                                            unsigned int active_len, unsigned int splits, float scale,
                                            const unsigned long long* d_pos, unsigned int batch) {
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int split = blockIdx.z;
    unsigned int lane = threadIdx.x;
    unsigned int group = heads / kv_heads;
    unsigned int kv_head = head / group;
    const float* qv = q + ((size_t)t * heads + head) * dim;
    const unsigned int* list = tokens + (size_t)t * list_len;
    size_t kv_stride = (size_t)kv_heads * page_tokens * dim;

    unsigned int eff_active = active_len;
    if (d_pos) {
        unsigned long long end_pos = *d_pos + (unsigned long long)batch;
        eff_active = end_pos < (unsigned long long)list_len ? (unsigned int)end_pos : list_len;
    }
    unsigned int chunk = (eff_active + splits - 1) / splits;
    unsigned int start = split * chunk;
    unsigned int end = start + chunk;
    if (end > eff_active) end = eff_active;

    size_t slot_idx = ((size_t)t * heads + head) * splits + split;
    float* odst = partial_o + slot_idx * dim;

    if (dim == 256) {
        unsigned int d0 = lane * 8;
        float4 qlo = *reinterpret_cast<const float4*>(qv + d0);
        float4 qhi = *reinterpret_cast<const float4*>(qv + d0 + 4);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float running_max = -INFINITY;
        float running_sum = 0.0f;
        for (unsigned int i = start; i < end; ++i) {
            unsigned int p = list[i];
            if (p == 0xffffffffu) break;
            unsigned long long page = p / page_tokens;
            unsigned long long slot = p % page_tokens;
            const unsigned short* base = (const unsigned short*)table[page];
            size_t at = ((size_t)kv_head * page_tokens + (size_t)slot) * 256 + d0;
            uint4 kbits = *reinterpret_cast<const uint4*>(base + at);
            float dot = qsa_dot8_bf16(kbits, qlo, qhi);
            for (int o = QSA_LANES / 2; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            float score = dot * scale;
            float next = fmaxf(running_max, score);
            float correction = expf(running_max - next);
            float weight = expf(score - next);
            running_sum = running_sum * correction + weight;
            uint4 vbits = *reinterpret_cast<const uint4*>(base + at + kv_stride);
            qsa_acc8_bf16(vbits, correction, weight, acc);
            running_max = next;
        }
        if (lane == 0) {
            partial_m[slot_idx] = running_max;
            partial_l[slot_idx] = running_sum;
        }
        *reinterpret_cast<float4*>(odst + d0) = make_float4(acc[0], acc[1], acc[2], acc[3]);
        *reinterpret_cast<float4*>(odst + d0 + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
        return;
    }

    float qreg[QSA_GROUP];
    float acc[QSA_GROUP];
#pragma unroll
    for (int j = 0; j < QSA_GROUP; ++j) {
        unsigned int d = lane + QSA_LANES * j;
        qreg[j] = d < dim ? qv[d] : 0.0f;
        acc[j] = 0.0f;
    }
    float running_max = -INFINITY;
    float running_sum = 0.0f;
    for (unsigned int i = start; i < end; ++i) {
        unsigned int p = list[i];
        if (p == 0xffffffffu) break;
        unsigned long long page = p / page_tokens;
        unsigned long long slot = p % page_tokens;
        const unsigned short* base = (const unsigned short*)table[page];
        size_t at = ((size_t)kv_head * page_tokens + (size_t)slot) * dim;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < QSA_GROUP; ++j) {
            unsigned int d = lane + QSA_LANES * j;
            if (d < dim) dot += qreg[j] * qsa_f32(base[at + d]);
        }
        for (int o = QSA_LANES / 2; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        float score = dot * scale;
        float next = fmaxf(running_max, score);
        float correction = expf(running_max - next);
        float weight = expf(score - next);
        running_sum = running_sum * correction + weight;
#pragma unroll
        for (int j = 0; j < QSA_GROUP; ++j) {
            unsigned int d = lane + QSA_LANES * j;
            if (d < dim) acc[j] = acc[j] * correction + weight * qsa_f32(base[at + kv_stride + d]);
        }
        running_max = next;
    }
    if (lane == 0) {
        partial_m[slot_idx] = running_max;
        partial_l[slot_idx] = running_sum;
    }
#pragma unroll
    for (int j = 0; j < QSA_GROUP; ++j) {
        unsigned int d = lane + QSA_LANES * j;
        if (d < dim) odst[d] = acc[j];
    }
}

// FlashDecoding split-K stage 2: combines `splits` partial online-softmax states in ascending
// order and writes the normalized output head.
// Grid: (heads, batch, 1), block: (32, 1, 1).
extern "C" __global__ void qsa_attend_reduce(const float* partial_m, const float* partial_l,
                                             const float* partial_o, float* out, unsigned int heads,
                                             unsigned int dim, unsigned int splits) {
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int lane = threadIdx.x;
    size_t base_slot = ((size_t)t * heads + head) * splits;
    float* dst = out + ((size_t)t * heads + head) * dim;

    float running_max = -INFINITY;
    float running_sum = 0.0f;
    float acc[QSA_GROUP];
#pragma unroll
    for (int j = 0; j < QSA_GROUP; ++j) acc[j] = 0.0f;

    for (unsigned int s = 0; s < splits; ++s) {
        float ls = partial_l[base_slot + s];
        if (ls <= 0.0f) continue;
        float ms = partial_m[base_slot + s];
        float next = fmaxf(running_max, ms);
        float corr = running_sum > 0.0f ? expf(running_max - next) : 0.0f;
        float w = expf(ms - next);
        running_sum = running_sum * corr + ls * w;
        const float* po = partial_o + (base_slot + s) * dim;
#pragma unroll
        for (int j = 0; j < QSA_GROUP; ++j) {
            unsigned int d = lane + QSA_LANES * j;
            if (d < dim) acc[j] = acc[j] * corr + po[d] * w;
        }
        running_max = next;
    }

    float inv = 1.0f / running_sum;
#pragma unroll
    for (int j = 0; j < QSA_GROUP; ++j) {
        unsigned int d = lane + QSA_LANES * j;
        if (d < dim) dst[d] = acc[j] * inv;
    }
}

// Splits a fused `[batch, qg_w + 2 * kv_w + qk_w]` input projection into its four contiguous
// `[batch, width]` buffers so all four projections run in a single matmul / tensor-core launch.
extern "C" __global__ void qsa_split_qkv_idx(const float* fused, float* qg, float* k, float* v, float* qk,
                                             unsigned int batch, unsigned int qg_w, unsigned int kv_w,
                                             unsigned int qk_w) {
    unsigned int total_w = qg_w + 2u * kv_w + qk_w;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * total_w;
    if (idx >= total) return;
    unsigned int t = (unsigned int)(idx / total_w);
    unsigned int c = (unsigned int)(idx % total_w);
    float val = fused[idx];
    if (c < qg_w) {
        qg[(size_t)t * qg_w + c] = val;
    } else if (c < qg_w + kv_w) {
        k[(size_t)t * kv_w + (c - qg_w)] = val;
    } else if (c < qg_w + 2u * kv_w) {
        v[(size_t)t * kv_w + (c - qg_w - kv_w)] = val;
    } else {
        qk[(size_t)t * qk_w + (c - qg_w - 2u * kv_w)] = val;
    }
}

// GQA-grouped sparse attention for `dim == 256` and `heads / kv_heads == 8`: all 8 query heads
// sharing one `(kv_head, token)` run in one 256-thread block and cooperatively stage 16-token
// BF16 K/V tiles into shared memory, cutting global KV reads and page-table lookups by 8x while
// executing the exact same per-warp online softmax summation order as `qsa_attend`.
// Grid: `(kv_heads, batch, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void qsa_attend_gqa8(const float* q, const unsigned int* tokens,
                                           const unsigned long long* table, float* out,
                                           unsigned int heads, unsigned int kv_heads, unsigned int dim,
                                           unsigned long long page_tokens, unsigned int list_len,
                                           float scale) {
    __shared__ uint4 k_sh[16][32];
    __shared__ uint4 v_sh[16][32];
    __shared__ unsigned int p_sh[16];

    unsigned int kv_head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int head = kv_head * 8u + warp;

    const float* qv = q + ((size_t)t * heads + head) * 256u;
    const unsigned int* list = tokens + (size_t)t * list_len;
    size_t kv_stride = (size_t)kv_heads * (size_t)page_tokens * 256u;
    float* dst = out + ((size_t)t * heads + head) * 256u;

    unsigned int d0 = lane * 8u;
    float4 qlo = *reinterpret_cast<const float4*>(qv + d0);
    float4 qhi = *reinterpret_cast<const float4*>(qv + d0 + 4u);
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    bool pow2_page = (page_tokens & (page_tokens - 1ULL)) == 0ULL;
    unsigned int page_shift = pow2_page ? (unsigned int)(__ffsll((long long)page_tokens) - 1) : 0u;
    unsigned long long page_mask = page_tokens - 1ULL;

    for (unsigned int i0 = 0u; i0 < list_len; i0 += 16u) {
        if (tid < 16u) {
            unsigned int idx = i0 + tid;
            p_sh[tid] = (idx < list_len) ? list[idx] : 0xffffffffu;
        }
        __syncthreads();

        // If the very first token of this tile is already the sentinel, all remaining entries are too.
        if (p_sh[0] == 0xffffffffu) break;

        // 8 warps cooperatively load up to 16 K/V rows (2 rows per warp).
#pragma unroll
        for (unsigned int pass = 0u; pass < 2u; ++pass) {
            unsigned int local_i = warp + pass * 8u;
            unsigned int p = p_sh[local_i];
            if (p != 0xffffffffu) {
                unsigned long long page = pow2_page ? ((unsigned long long)p >> page_shift)
                                                    : ((unsigned long long)p / page_tokens);
                unsigned long long slot = pow2_page ? ((unsigned long long)p & page_mask)
                                                    : ((unsigned long long)p % page_tokens);
                const unsigned short* base = (const unsigned short*)table[page];
                size_t at = ((size_t)kv_head * (size_t)page_tokens + (size_t)slot) * 256u + d0;
                k_sh[local_i][lane] = *reinterpret_cast<const uint4*>(base + at);
                v_sh[local_i][lane] = *reinterpret_cast<const uint4*>(base + at + kv_stride);
            }
        }
        __syncthreads();

        for (unsigned int k = 0u; k < 16u; ++k) {
            if (p_sh[k] == 0xffffffffu) break;
            uint4 kbits = k_sh[k][lane];
            float dot = qsa_dot8_bf16(kbits, qlo, qhi);
            for (int o = QSA_LANES / 2; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            float score = dot * scale;
            uint4 vbits = v_sh[k][lane];
            if (score > running_max) {
                float correction = expf(running_max - score);
                running_sum = running_sum * correction + 1.0f;
                qsa_acc8_bf16(vbits, correction, 1.0f, acc);
                running_max = score;
            } else {
                float weight = expf(score - running_max);
                running_sum += weight;
                acc[0] += weight * __uint_as_float(vbits.x << 16);
                acc[1] += weight * __uint_as_float(vbits.x & 0xffff0000u);
                acc[2] += weight * __uint_as_float(vbits.y << 16);
                acc[3] += weight * __uint_as_float(vbits.y & 0xffff0000u);
                acc[4] += weight * __uint_as_float(vbits.z << 16);
                acc[5] += weight * __uint_as_float(vbits.z & 0xffff0000u);
                acc[6] += weight * __uint_as_float(vbits.w << 16);
                acc[7] += weight * __uint_as_float(vbits.w & 0xffff0000u);
            }
        }
        if (p_sh[15] == 0xffffffffu) break;
        __syncthreads();
    }

    float inv = 1.0f / running_sum;
    float4 olo = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    float4 ohi = make_float4(acc[4] * inv, acc[5] * inv, acc[6] * inv, acc[7] * inv);
    *reinterpret_cast<float4*>(dst + d0) = olo;
    *reinterpret_cast<float4*>(dst + d0 + 4u) = ohi;
}

__device__ __forceinline__ void qsa_cp_async_16(void* smem_ptr, const void* gmem_ptr, int src_size) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void qsa_ldmatrix_x4(unsigned int& r0, unsigned int& r1, unsigned int& r2,
                                                unsigned int& r3, const void* smem_ptr) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void qsa_ldmatrix_x4_trans(unsigned int& r0, unsigned int& r1, unsigned int& r2,
                                                      unsigned int& r3, const void* smem_ptr) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void qsa_ldmatrix_x2(unsigned int& r0, unsigned int& r1, const void* smem_ptr) {
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(smem_addr));
}

__device__ __forceinline__ void qsa_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, unsigned int a0,
                                                      unsigned int a1, unsigned int a2, unsigned int a3,
                                                      unsigned int b0, unsigned int b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ const unsigned short* qsa_resolve_k_ptr(unsigned int p, const unsigned long long* table,
                                                                   unsigned int kv_head,
                                                                   unsigned long long page_tokens, bool pow2_page,
                                                                   unsigned int page_shift,
                                                                   unsigned long long page_mask) {
    if (p == 0xffffffffu) return nullptr;
    unsigned long long page = pow2_page ? ((unsigned long long)p >> page_shift) : ((unsigned long long)p / page_tokens);
    unsigned long long slot = pow2_page ? ((unsigned long long)p & page_mask) : ((unsigned long long)p % page_tokens);
    return (const unsigned short*)table[page] + ((size_t)kv_head * (size_t)page_tokens + (size_t)slot) * 256u;
}

// Tensor-core GQA-8 FlashAttention over paged BF16 keys and values for `dim == 256` and
// `heads / kv_heads == 8`. One 256-thread block covers all 8 query heads of one `(kv_head, token)`
// pair in 32-token KV tiles. Both `Q` and softmax weights `W` use 2-piece BF16 splitting
// (`bf16_two`), matching the precision of `bf16_tiles_g128` while reading cached BF16 K/V directly
// via `cp.async` and computing `K @ Q^T` and `V^T @ W^T` on `mma.sync.aligned.m16n8k16`.
// Grid: `(kv_heads, batch, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void qsa_attend_gqa8_tc(const float* q, const unsigned int* tokens,
                                              const unsigned long long* table, float* out,
                                              unsigned int heads, unsigned int kv_heads, unsigned int dim,
                                              unsigned long long page_tokens, unsigned int list_len,
                                              float scale) {
    __shared__ __align__(16) unsigned short q_sh[2][8][264];
    __shared__ __align__(16) union {
        unsigned short kv[32][264];
        float o_stage[8][260];
    } kv_u;
    __shared__ float s_part[4][32][9];
    __shared__ __align__(16) unsigned short w_sh[2][8][40];
    __shared__ const unsigned short* k_ptr_sh[2][32];
    __shared__ float corr_sh[8];
    __shared__ float l_sh[8];

    unsigned int kv_head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int group = lane >> 2;
    unsigned int tin = lane & 3u;
    unsigned int sub = lane >> 3;
    unsigned int sub_r = lane & 7u;

    const unsigned int* list = tokens + (size_t)t * list_len;
    size_t kv_stride = (size_t)kv_heads * (size_t)page_tokens * 256u;

    bool pow2_page = (page_tokens & (page_tokens - 1ULL)) == 0ULL;
    unsigned int page_shift = pow2_page ? (unsigned int)(__ffsll((long long)page_tokens) - 1) : 0u;
    unsigned long long page_mask = page_tokens - 1ULL;

    // Load and 2-piece BF16-pack all 8 query heads once (warp h owns query head kv_head * 8 + h).
    {
        const float* qv = q + ((size_t)t * heads + (kv_head * 8u + warp)) * 256u;
        unsigned int d0 = lane * 8u;
        float4 qlo = *reinterpret_cast<const float4*>(qv + d0);
        float4 qhi = *reinterpret_cast<const float4*>(qv + d0 + 4u);
        float qvals[8] = {qlo.x, qlo.y, qlo.z, qlo.w, qhi.x, qhi.y, qhi.z, qhi.w};
        unsigned short hi[8], lo[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            bf16_two(qvals[j], &hi[j], &lo[j]);
        }
        uint4 p_hi = make_uint4((unsigned int)hi[0] | ((unsigned int)hi[1] << 16),
                                (unsigned int)hi[2] | ((unsigned int)hi[3] << 16),
                                (unsigned int)hi[4] | ((unsigned int)hi[5] << 16),
                                (unsigned int)hi[6] | ((unsigned int)hi[7] << 16));
        uint4 p_lo = make_uint4((unsigned int)lo[0] | ((unsigned int)lo[1] << 16),
                                (unsigned int)lo[2] | ((unsigned int)lo[3] << 16),
                                (unsigned int)lo[4] | ((unsigned int)lo[5] << 16),
                                (unsigned int)lo[6] | ((unsigned int)lo[7] << 16));
        *reinterpret_cast<uint4*>(&q_sh[0][warp][d0]) = p_hi;
        *reinterpret_cast<uint4*>(&q_sh[1][warp][d0]) = p_lo;
    }

    // Resolve the first 32 token pointers into k_ptr_sh[0].
    if (tid < 32u) {
        unsigned int p = (tid < list_len) ? list[tid] : 0xffffffffu;
        k_ptr_sh[0][tid] = qsa_resolve_k_ptr(p, table, kv_head, page_tokens, pow2_page, page_shift, page_mask);
    }
    __syncthreads();

    // Per-warp online softmax state: warp h owns query head h during softmax.
    float running_m = -INFINITY;
    float running_l = 0.0f;

    // Per-warp output accumulator: warp w owns output dims [w * 32, w * 32 + 32) across all 8 heads.
    float o_acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        o_acc[mt][0] = 0.0f;
        o_acc[mt][1] = 0.0f;
        o_acc[mt][2] = 0.0f;
        o_acc[mt][3] = 0.0f;
    }

    unsigned int d0 = lane * 8u;
    unsigned int m_strip = warp >> 2;
    unsigned int k_slice = warp & 3u;
    unsigned int m0 = m_strip * 16u;
    unsigned int k0 = k_slice * 64u;
    unsigned int out_d_base = warp * 32u;

    unsigned int cur = 0u;
    for (unsigned int i0 = 0u; i0 < list_len; i0 += 32u, cur ^= 1u) {
        const unsigned short* first_k = k_ptr_sh[cur][0];
        if (first_k == nullptr) break;

        // 1. Async-load 32 BF16 K rows into kv_u.kv[32][264] (4 rows per warp, 16B per lane).
#pragma unroll
        for (unsigned int pass = 0u; pass < 4u; ++pass) {
            unsigned int local_i = warp + pass * 8u;
            const unsigned short* kp = k_ptr_sh[cur][local_i];
            const unsigned short* src = kp ? kp : first_k;
            qsa_cp_async_16(&kv_u.kv[local_i][d0], src + d0, kp ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        // Overlap resolving the next tile's K pointers while K loads are in flight.
        if (tid < 32u) {
            unsigned int idx = i0 + 32u + tid;
            unsigned int p = (idx < list_len) ? list[idx] : 0xffffffffu;
            k_ptr_sh[cur ^ 1u][tid] =
                qsa_resolve_k_ptr(p, table, kv_head, page_tokens, pow2_page, page_shift, page_mask);
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // 2. Compute S = K[32, 256] @ Q[8, 256]^T using all 8 warps (2 M-strips x 4 K-slices).
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (unsigned int ks = 0u; ks < 64u; ks += 16u) {
            unsigned int col = k0 + ks;
            unsigned int a0, a1, a2, a3;
            qsa_ldmatrix_x4(a0, a1, a2, a3, &kv_u.kv[m0 + (sub & 1u) * 8u + sub_r][col + (sub >> 1) * 8u]);
            unsigned int b_hi0, b_hi1, b_lo0, b_lo1;
            unsigned int q_col = col + ((lane >> 3) & 1u) * 8u;
            qsa_ldmatrix_x2(b_hi0, b_hi1, &q_sh[0][sub_r][q_col]);
            qsa_ldmatrix_x2(b_lo0, b_lo1, &q_sh[1][sub_r][q_col]);
            qsa_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b_hi0, b_hi1);
            qsa_mma_m16n8k16_bf16(s0, s1, s2, s3, a0, a1, a2, a3, b_lo0, b_lo1);
        }
        s_part[k_slice][m0 + group][tin * 2u] = s0;
        s_part[k_slice][m0 + group][tin * 2u + 1u] = s1;
        s_part[k_slice][m0 + 8u + group][tin * 2u] = s2;
        s_part[k_slice][m0 + 8u + group][tin * 2u + 1u] = s3;
        __syncthreads();

        // 3. Issue async V loads into kv_u.kv[32][264] (K is no longer needed) so V transfer
        //    overlaps with online softmax across all 8 query heads.
#pragma unroll
        for (unsigned int pass = 0u; pass < 4u; ++pass) {
            unsigned int local_i = warp + pass * 8u;
            const unsigned short* kp = k_ptr_sh[cur][local_i];
            const unsigned short* vsrc = (kp ? kp : first_k) + kv_stride;
            qsa_cp_async_16(&kv_u.kv[local_i][d0], vsrc + d0, kp ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");

        // 4. Online softmax: warp h handles query head h across all 32 KV tokens (1 token/lane).
        bool valid = (k_ptr_sh[cur][lane] != nullptr);
        float score = -INFINITY;
        if (valid) {
            float dot = (s_part[0][lane][warp] + s_part[1][lane][warp]) +
                        (s_part[2][lane][warp] + s_part[3][lane][warp]);
            score = dot * scale;
        }
        float tile_m = score;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, o));
        }
        float next_m = fmaxf(running_m, tile_m);
        float corr = (running_m == -INFINITY) ? 0.0f : expf(running_m - next_m);
        float w = valid ? expf(score - next_m) : 0.0f;
        float tile_l = w;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            tile_l += __shfl_xor_sync(0xffffffffu, tile_l, o);
        }
        running_l = running_l * corr + tile_l;
        running_m = next_m;
        unsigned short w_hi, w_lo;
        bf16_two(w, &w_hi, &w_lo);
        w_sh[0][warp][lane] = w_hi;
        w_sh[1][warp][lane] = w_lo;
        if (lane == 0u) {
            corr_sh[warp] = corr;
            l_sh[warp] = running_l;
        }

        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        __syncthreads();

        // 5. Rescale running accumulators and compute O += V^T[256, 32] @ W^T[32, 8].
        float c0 = corr_sh[tin * 2u];
        float c1 = corr_sh[tin * 2u + 1u];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            o_acc[mt][0] *= c0;
            o_acc[mt][1] *= c1;
            o_acc[mt][2] *= c0;
            o_acc[mt][3] *= c1;
        }
#pragma unroll
        for (unsigned int kb = 0u; kb < 32u; kb += 16u) {
            unsigned int b_hi0, b_hi1, b_lo0, b_lo1;
            unsigned int w_col = kb + ((lane >> 3) & 1u) * 8u;
            qsa_ldmatrix_x2(b_hi0, b_hi1, &w_sh[0][sub_r][w_col]);
            qsa_ldmatrix_x2(b_lo0, b_lo1, &w_sh[1][sub_r][w_col]);
            unsigned int row_k = kb + (sub >> 1) * 8u + sub_r;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                unsigned int d_tile = out_d_base + (unsigned int)mt * 16u;
                unsigned int a0, a1, a2, a3;
                qsa_ldmatrix_x4_trans(a0, a1, a2, a3, &kv_u.kv[row_k][d_tile + (sub & 1u) * 8u]);
                qsa_mma_m16n8k16_bf16(o_acc[mt][0], o_acc[mt][1], o_acc[mt][2], o_acc[mt][3], a0, a1, a2, a3, b_hi0,
                                      b_hi1);
                qsa_mma_m16n8k16_bf16(o_acc[mt][0], o_acc[mt][1], o_acc[mt][2], o_acc[mt][3], a0, a1, a2, a3, b_lo0,
                                      b_lo1);
            }
        }

        if (k_ptr_sh[cur][31] == nullptr) break;
        __syncthreads();
    }

    // 6. Normalize by final running_l and stage through kv_u.o_stage for coalesced float4 stores.
    float inv0 = 1.0f / l_sh[tin * 2u];
    float inv1 = 1.0f / l_sh[tin * 2u + 1u];
    __syncthreads();
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        unsigned int d_tile = out_d_base + (unsigned int)mt * 16u;
        kv_u.o_stage[tin * 2u][d_tile + group] = o_acc[mt][0] * inv0;
        kv_u.o_stage[tin * 2u + 1u][d_tile + group] = o_acc[mt][1] * inv1;
        kv_u.o_stage[tin * 2u][d_tile + 8u + group] = o_acc[mt][2] * inv0;
        kv_u.o_stage[tin * 2u + 1u][d_tile + 8u + group] = o_acc[mt][3] * inv1;
    }
    __syncthreads();

    float* dst = out + ((size_t)t * heads + (kv_head * 8u + warp)) * 256u;
    *reinterpret_cast<float4*>(dst + d0) = *reinterpret_cast<const float4*>(&kv_u.o_stage[warp][d0]);
    *reinterpret_cast<float4*>(dst + d0 + 4u) = *reinterpret_cast<const float4*>(&kv_u.o_stage[warp][d0 + 4u]);
}

// Selects the 3D interleaved mRoPE coordinate for frequency pair `i` from `(pt, ph, pw)`.
// Matches `dluth_kernels::qsa::partial_mrope_inplace`.
__device__ __forceinline__ unsigned long long qsa_mrope_coord(unsigned int i, unsigned int pt,
                                                              unsigned int ph, unsigned int pw,
                                                              unsigned int sec_h, unsigned int sec_w) {
    if (i % 3u == 1u && i < sec_h * 3u) return (unsigned long long)ph;
    if (i % 3u == 2u && i < sec_w * 3u) return (unsigned long long)pw;
    return (unsigned long long)pt;
}

// Like `qsa_prep_q`, rotating each query head with 3D interleaved mRoPE coordinates
// `pos_thw[(pos + t) * 3 + 0..3]`. CPU reference: `qsa::decode_step_mrope`.
extern "C" __global__ void qsa_prep_q_mrope(const float* qg, const float* weight, float* q, float* gate,
                                            const unsigned int* pos_thw, unsigned int heads, unsigned int dim,
                                            unsigned int rotary_dim, unsigned int sec_h, unsigned int sec_w,
                                            float theta, float eps, unsigned long long pos) {
    __shared__ float xs[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    const float* src = qg + ((size_t)t * heads + head) * 2 * dim;
    float inv = qsa_rms_inv(src, dim, eps, part);
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) xs[i] = src[i] * inv * (1.0f + weight[i]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    size_t p_off = (size_t)(pos + t) * 3;
    unsigned int pt = pos_thw[p_off];
    unsigned int ph = pos_thw[p_off + 1];
    unsigned int pw = pos_thw[p_off + 2];
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        unsigned long long at = qsa_mrope_coord(i, pt, ph, pw, sec_h, sec_w);
        float sn, cs;
        qsa_angle(i, rotary_dim, theta, at, &sn, &cs);
        float a = xs[i];
        float b = xs[i + half];
        xs[i] = a * cs - b * sn;
        xs[i + half] = a * sn + b * cs;
    }
    __syncthreads();
    float* dst = q + ((size_t)t * heads + head) * dim;
    float* gdst = gate + ((size_t)t * heads + head) * dim;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        dst[i] = xs[i];
        gdst[i] = src[dim + i];
    }
}

// Like `qsa_prep_kv`, rotating each key head with 3D interleaved mRoPE coordinates
// `pos_thw[(pos + t) * 3 + 0..3]`. CPU reference: `qsa::decode_step_mrope`.
extern "C" __global__ void qsa_prep_kv_mrope(const float* k_raw, const float* v_raw, const float* weight,
                                             float* k, float* v, const unsigned int* pos_thw,
                                             unsigned int kv_heads, unsigned int dim, unsigned int rotary_dim,
                                             unsigned int sec_h, unsigned int sec_w, float theta, float eps,
                                             unsigned long long pos) {
    __shared__ float xs[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int kv_head = blockIdx.x;
    unsigned int t = blockIdx.y;
    const float* src = k_raw + ((size_t)t * kv_heads + kv_head) * dim;
    float inv = qsa_rms_inv(src, dim, eps, part);
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) xs[i] = src[i] * inv * (1.0f + weight[i]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    size_t p_off = (size_t)(pos + t) * 3;
    unsigned int pt = pos_thw[p_off];
    unsigned int ph = pos_thw[p_off + 1];
    unsigned int pw = pos_thw[p_off + 2];
    for (unsigned int i = threadIdx.x; i < half; i += blockDim.x) {
        unsigned long long at = qsa_mrope_coord(i, pt, ph, pw, sec_h, sec_w);
        float sn, cs;
        qsa_angle(i, rotary_dim, theta, at, &sn, &cs);
        float a = xs[i];
        float b = xs[i + half];
        xs[i] = a * cs - b * sn;
        xs[i + half] = a * sn + b * cs;
    }
    __syncthreads();
    float* kdst = k + ((size_t)t * kv_heads + kv_head) * dim;
    float* vdst = v + ((size_t)t * kv_heads + kv_head) * dim;
    const float* vsrc = v_raw + ((size_t)t * kv_heads + kv_head) * dim;
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) {
        kdst[i] = xs[i];
        vdst[i] = vsrc[i];
    }
}

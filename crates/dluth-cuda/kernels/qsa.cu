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

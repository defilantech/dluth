// Qwen sparse attention: partial interleaved mRoPE, the split of the q projection into the
// query and its sigmoid gate, and the attention itself over a page table of BF16 keys and
// values. The reference is `dluth_kernels::qsa`, token after token.

#include "common.cuh"

// The widest head these kernels take: one warp of 32 lanes holds eight elements each.
#define QSA_DIM_MAX 256
#define QSA_LANES 32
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
    float inv = part[0];
    __syncthreads();
    return inv;
}

// Splits the `q_proj` output of one (token, head) into the query and its gate, normalizes the
// query by its own root mean square scaled by `1 + weight`, and rotates its first
// `rotary_dim` elements. The value at `src[dim + i]` is the gate and is copied unchanged.
// CPU reference: qsa::attention's q/gate split followed by qsa::per_head_norm.
extern "C" __global__ void qsa_prep_q(const float* qg, const float* weight, float* q, float* gate,
                                      unsigned int heads, unsigned int dim, unsigned int rotary_dim,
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
    unsigned long long at = pos + t;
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
                                       unsigned int rotary_dim, float theta, float eps, unsigned long long pos) {
    __shared__ float xs[QSA_DIM_MAX];
    __shared__ float part[256];
    unsigned int kv_head = blockIdx.x;
    unsigned int t = blockIdx.y;
    const float* src = k_raw + ((size_t)t * kv_heads + kv_head) * dim;
    float inv = qsa_rms_inv(src, dim, eps, part);
    for (unsigned int i = threadIdx.x; i < dim; i += blockDim.x) xs[i] = src[i] * inv * (1.0f + weight[i]);
    __syncthreads();
    unsigned int half = rotary_dim / 2;
    unsigned long long at = pos + t;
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
                                      unsigned long long pos, unsigned int batch) {
    unsigned int heads_width = kv_heads * dim;
    size_t total = (size_t)batch * heads_width;
    for (size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x; e < total;
         e += (size_t)gridDim.x * blockDim.x) {
        unsigned int b = (unsigned int)(e / heads_width);
        unsigned int rest = (unsigned int)(e % heads_width);
        unsigned int h = rest / dim;
        unsigned int d = rest % dim;
        unsigned long long p = pos + b;
        unsigned long long page = p / page_tokens;
        unsigned long long slot = p % page_tokens;
        unsigned short* base = (unsigned short*)table[page];
        size_t at = ((size_t)h * page_tokens + (size_t)slot) * dim + d;
        base[at] = bf16_nearest(k[e]);
        base[at + (size_t)kv_heads * page_tokens * dim] = bf16_nearest(v[e]);
    }
}

// One query head's attention over the tokens `tokens` names, read from the page table, with
// an online softmax so the list is seen once. One warp per (token, head): lane `l` holds
// elements `l`, `l + 32`, ... of the head, up to `QSA_GROUP`.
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

    float* dst = out + ((size_t)t * heads + head) * dim;
#pragma unroll
    for (int j = 0; j < QSA_GROUP; ++j) {
        unsigned int d = lane + QSA_LANES * j;
        if (d < dim) dst[d] = acc[j] / running_sum;
    }
}

// DFlash2 parallel block-diffusion drafter kernels:
// - target-layer tap scattering (`dflash2_scatter_tap`),
// - standard Qwen3 RMSNorm (`dflash2_rmsnorm`),
// - grouped dynamic causal convolution (`dflash2_grouped_conv`),
// - per-head QK RMSNorm + NeoX RoPE (`dflash2_qk_norm_rope`),
// - sliding-window BF16 KV ring append (`dflash2_ring_write`),
// - causal sliding-window GQA attention (`dflash2_attend`),
// - SwiGLU (`dflash2_silu_mul`),
// - two-stage deterministic per-row top-k (`dflash2_topk_stage1` / `dflash2_topk_stage2`),
// - sequential low-rank bilinear candidate selector (`dflash2_candidate_select`).
//
// CPU reference: `dluth_kernels::dflash2` and `dluth_model::qwen4::dflash2::CpuDFlash2Drafter`.

#include "common.cuh"

#define DFLASH_MAX_HD 256
#define DFLASH_LANES 32
#define DFLASH_GROUP (DFLASH_MAX_HD / DFLASH_LANES)
#define DFLASH_ATTEND_TILE 16u
#define DFLASH_ATTEND_WARPS 8u
#define DFLASH_ATTEND_MAX_HD 128u
#define DFLASH_TOPK_MAX 32
#define DFLASH_TOPK_CHUNK 2048

__device__ __forceinline__ float dflash2_bf16_f32(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

// Copies `src[batch, hidden]` into column slice `tap_slot` of `dst[batch, num_taps * hidden]`.
// Grid: `((batch * hidden + 255) / 256, 1, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void dflash2_scatter_tap(const float* src, float* dst, unsigned int batch,
                                               unsigned int hidden, unsigned int num_taps,
                                               unsigned int tap_slot) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * hidden;
    if (idx >= total) return;
    size_t t = idx / hidden;
    size_t c = idx % hidden;
    dst[(t * num_taps + tap_slot) * hidden + c] = src[idx];
}

// Standard RMSNorm: `out[t, i] = x[t, i] / sqrt(mean(x[t]^2) + eps) * w[i]`.
// Grid: `(batch, 1, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void dflash2_rmsnorm(const float* x, const float* w, float* out, unsigned int hidden,
                                           float eps) {
    __shared__ float warp_sum[8];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    const float* src = x + (size_t)blockIdx.x * hidden;
    float* dst = out + (size_t)blockIdx.x * hidden;

    float sq = 0.0f;
    for (unsigned int i = tid; i < hidden; i += blockDim.x) {
        float v = src[i];
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) warp_sum[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int k = 0; k < 8; ++k) total += warp_sum[k];
        warp_sum[0] = 1.0f / sqrtf(total / (float)hidden + eps);
    }
    __syncthreads();
    float inv = warp_sum[0];
    for (unsigned int i = tid; i < hidden; i += blockDim.x) {
        dst[i] = src[i] * inv * w[i];
    }
}

// Grouped dynamic causal convolution across one draft block (`block_size` tokens).
// - `x`: `[block_size, hidden]`
// - `proj`: `[block_size, 2, kernel_size, num_groups]` (direct output of `kernel_projection`)
// - `base`: `[2, kernel_size, hidden]`
// - `residual`: optional `[block_size, hidden]` added to output when non-null.
// Grid: `((block_size * hidden + 255) / 256, 1, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void dflash2_grouped_conv(const float* x, const float* proj, const float* base,
                                                const float* residual, float* out, unsigned int block_size,
                                                unsigned int hidden, unsigned int kernel_size,
                                                unsigned int group_size, unsigned int side) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = block_size * hidden;
    if (idx >= total) return;
    unsigned int t = idx / hidden;
    unsigned int c = idx % hidden;
    unsigned int num_groups = hidden / group_size;
    unsigned int g = c / group_size;
    const float* base_side = base + (size_t)side * kernel_size * hidden;

    float sum = 0.0f;
    unsigned int taps = (t + 1u) < kernel_size ? (t + 1u) : kernel_size;
    for (unsigned int tap = 0; tap < taps; ++tap) {
        float b = base_side[(size_t)tap * hidden + c];
        float d = proj[(((size_t)t * 2u + side) * kernel_size + tap) * num_groups + g];
        sum += (b + d) * x[(size_t)(t - tap) * hidden + c];
    }
    out[idx] = residual ? (residual[idx] + sum) : sum;
}

// Per-head standard RMSNorm (`w[d]`) + NeoX half-split RoPE in place on `q` and/or `k`.
// If `q != nullptr`, `blockIdx.x` in `0..heads` processes Q and `heads..heads+kv_heads` processes K.
// If `q == nullptr`, `blockIdx.x` in `0..kv_heads` processes K only.
// Grid: `((q ? heads : 0) + kv_heads, batch, 1)`, block: `(128, 1, 1)`.
extern "C" __global__ void dflash2_qk_norm_rope(float* q, float* k, const float* q_norm, const float* k_norm,
                                                unsigned int heads, unsigned int kv_heads, unsigned int head_dim,
                                                float theta, float eps, unsigned long long pos,
                                                const unsigned long long* d_pos) {
    __shared__ float xs[DFLASH_MAX_HD];
    __shared__ float warp_sum[4];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int t = blockIdx.y;
    bool is_q = (q != nullptr) && (blockIdx.x < heads);
    unsigned int h = is_q ? blockIdx.x : (q != nullptr ? (blockIdx.x - heads) : blockIdx.x);
    float* vec = is_q ? (q + ((size_t)t * heads + h) * head_dim) : (k + ((size_t)t * kv_heads + h) * head_dim);
    const float* nw = is_q ? q_norm : k_norm;

    float sq = 0.0f;
    for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
        float v = vec[i];
        xs[i] = v;
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) warp_sum[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float total = warp_sum[0] + warp_sum[1] + warp_sum[2] + warp_sum[3];
        warp_sum[0] = 1.0f / sqrtf(total / (float)head_dim + eps);
    }
    __syncthreads();
    float inv = warp_sum[0];
    for (unsigned int i = tid; i < head_dim; i += blockDim.x) {
        xs[i] = xs[i] * inv * nw[i];
    }
    __syncthreads();

    unsigned int half = head_dim / 2u;
    unsigned long long at = (d_pos ? *d_pos : pos) + (unsigned long long)t;
    for (unsigned int i = tid; i < half; i += blockDim.x) {
        float freq = 1.0f / powf(theta, (2.0f * (float)i) / (float)head_dim);
        float angle = (float)at * freq;
        float sn = sinf(angle);
        float cs = cosf(angle);
        float a = xs[i];
        float b = xs[i + half];
        vec[i] = a * cs - b * sn;
        vec[i + half] = a * sn + b * cs;
    }
}

// Appends `batch` prepared K/V rows (`[batch, kv_width]`) into a BF16 sliding-window ring buffer
// (`[window, kv_width]`) at positions `(base_pos + t) % window`.
// Grid: `((batch * kv_width + 255) / 256, 1, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void dflash2_ring_write(const float* k, const float* v, unsigned short* k_ring,
                                              unsigned short* v_ring, unsigned int kv_width, unsigned int window,
                                              unsigned long long pos, const unsigned long long* d_pos,
                                              unsigned int batch) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)batch * kv_width;
    if (idx >= total) return;
    unsigned int t = (unsigned int)(idx / kv_width);
    unsigned int c = (unsigned int)(idx % kv_width);
    unsigned long long base_pos = d_pos ? *d_pos : pos;
    unsigned long long slot = (base_pos + (unsigned long long)t) % (unsigned long long)window;
    size_t dst = (size_t)slot * kv_width + c;
    k_ring[dst] = bf16_nearest(k[idx]);
    v_ring[dst] = bf16_nearest(v[idx]);
}

// Causal sliding-window GQA attention for one draft block (`block_size` queries) over
// `[K_ring(ctx_start..base_pos), K_draft(0..=t)]`. One warp per `(head, draft_slot)`.
// Grid: `(heads, block_size, 1)`, block: `(32, 1, 1)`.
extern "C" __global__ void dflash2_attend(const float* q, const unsigned short* k_ring,
                                          const unsigned short* v_ring, const float* k_draft,
                                          const float* v_draft, float* out, unsigned int heads,
                                          unsigned int kv_heads, unsigned int head_dim, unsigned int window,
                                          unsigned long long pos, const unsigned long long* d_pos) {
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int lane = threadIdx.x;
    unsigned int group = heads / kv_heads;
    unsigned int kv_head = head / group;
    unsigned int kv_width = kv_heads * head_dim;
    const float* qv = q + ((size_t)t * heads + head) * head_dim;
    float* dst = out + ((size_t)t * heads + head) * head_dim;
    float scale = rsqrtf((float)head_dim);

    unsigned long long base_pos = d_pos ? *d_pos : pos;
    unsigned long long q_pos = base_pos + (unsigned long long)t;
    unsigned long long ctx_start = (q_pos + 1ull > (unsigned long long)window)
                                       ? (q_pos + 1ull - (unsigned long long)window)
                                       : 0ull;
    if (ctx_start > base_pos) ctx_start = base_pos;

    float qreg[DFLASH_GROUP];
    float acc[DFLASH_GROUP];
#pragma unroll
    for (int j = 0; j < DFLASH_GROUP; ++j) {
        unsigned int d = lane + DFLASH_LANES * j;
        qreg[j] = d < head_dim ? qv[d] : 0.0f;
        acc[j] = 0.0f;
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    // 1. Committed target context keys in the BF16 ring buffer (single modulo before loop).
    unsigned int slot = (ctx_start < base_pos) ? (unsigned int)(ctx_start % (unsigned long long)window) : 0u;
    for (unsigned long long p = ctx_start; p < base_pos; ++p) {
        size_t base = (size_t)slot * kv_width + (size_t)kv_head * head_dim;
        if (++slot == window) slot = 0u;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < DFLASH_GROUP; ++j) {
            unsigned int d = lane + DFLASH_LANES * j;
            if (d < head_dim) dot += qreg[j] * dflash2_bf16_f32(k_ring[base + d]);
        }
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        float score = dot * scale;
        float next = fmaxf(running_max, score);
        float corr = expf(running_max - next);
        float weight = expf(score - next);
        running_sum = running_sum * corr + weight;
#pragma unroll
        for (int j = 0; j < DFLASH_GROUP; ++j) {
            unsigned int d = lane + DFLASH_LANES * j;
            if (d < head_dim) acc[j] = acc[j] * corr + weight * dflash2_bf16_f32(v_ring[base + d]);
        }
        running_max = next;
    }

    // 2. Causal draft-block keys `0..=t` in f32.
    for (unsigned int j_tok = 0; j_tok <= t; ++j_tok) {
        size_t base = (size_t)j_tok * kv_width + (size_t)kv_head * head_dim;
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j < DFLASH_GROUP; ++j) {
            unsigned int d = lane + DFLASH_LANES * j;
            if (d < head_dim) dot += qreg[j] * k_draft[base + d];
        }
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
        dot = __shfl_sync(0xffffffffu, dot, 0);
        float score = dot * scale;
        float next = fmaxf(running_max, score);
        float corr = expf(running_max - next);
        float weight = expf(score - next);
        running_sum = running_sum * corr + weight;
#pragma unroll
        for (int j = 0; j < DFLASH_GROUP; ++j) {
            unsigned int d = lane + DFLASH_LANES * j;
            if (d < head_dim) acc[j] = acc[j] * corr + weight * v_draft[base + d];
        }
        running_max = next;
    }

    float inv = 1.0f / running_sum;
#pragma unroll
    for (int j = 0; j < DFLASH_GROUP; ++j) {
        unsigned int d = lane + DFLASH_LANES * j;
        if (d < head_dim) dst[d] = acc[j] * inv;
    }
}

// Split-K FlashDecoding GQA attention stage 1 for `head_dim <= 128`:
// Each 256-thread block (8 warps) serves up to 8 Q heads sharing one `kv_head`, one draft
// query slot `t`, and one split `s` of the BF16 sliding-window ring, cooperatively loading
// 16-token KV tiles into shared memory with 128-bit `uint4` loads (when `head_dim == 128`)
// and zero per-token 64-bit modulo. Split 0 also includes the causal draft-block keys `0..=t`.
// Grid: `(kv_heads * ceil(group / 8), block_size, splits)`, block: `(256, 1, 1)`.
extern "C" __global__ void dflash2_attend_split(const float* q, const unsigned short* k_ring,
                                                const unsigned short* v_ring, const float* k_draft,
                                                const float* v_draft, float* part_m, float* part_l, float* part_o,
                                                unsigned int heads, unsigned int kv_heads, unsigned int head_dim,
                                                unsigned int window, unsigned int splits, unsigned long long pos,
                                                const unsigned long long* d_pos) {
    __shared__ float k_smem[DFLASH_ATTEND_TILE][DFLASH_ATTEND_MAX_HD];
    __shared__ float v_smem[DFLASH_ATTEND_TILE][DFLASH_ATTEND_MAX_HD];

    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int group = heads / kv_heads;
    unsigned int g_blocks = (group + DFLASH_ATTEND_WARPS - 1u) / DFLASH_ATTEND_WARPS;
    unsigned int kv_head = blockIdx.x / g_blocks;
    unsigned int g_blk = blockIdx.x % g_blocks;
    unsigned int local_g = g_blk * DFLASH_ATTEND_WARPS + warp;
    bool active = local_g < group;
    unsigned int head = kv_head * group + local_g;
    unsigned int t = blockIdx.y;
    unsigned int s = blockIdx.z;

    unsigned long long base_pos = d_pos ? *d_pos : pos;
    unsigned long long q_pos = base_pos + (unsigned long long)t;
    unsigned long long ctx_start = (q_pos + 1ull > (unsigned long long)window)
                                       ? (q_pos + 1ull - (unsigned long long)window)
                                       : 0ull;
    if (ctx_start > base_pos) ctx_start = base_pos;
    unsigned long long ctx_len = base_pos - ctx_start;
    unsigned long long chunk = (ctx_len + (unsigned long long)splits - 1ull) / (unsigned long long)splits;
    unsigned long long p_start = ctx_start + (unsigned long long)s * chunk;
    unsigned long long p_end = p_start + chunk;
    if (p_start > base_pos) p_start = base_pos;
    if (p_end > base_pos) p_end = base_pos;

    if (p_start >= p_end && s > 0u) {
        if (active && lane == 0u) {
            size_t part_idx = ((size_t)t * heads + head) * splits + s;
            part_m[part_idx] = -INFINITY;
            part_l[part_idx] = 0.0f;
        }
        return;
    }

    unsigned int kv_width = kv_heads * head_dim;
    size_t kv_off = (size_t)kv_head * head_dim;
    float scale = rsqrtf((float)head_dim);

    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const float* qv = q + ((size_t)t * heads + head) * head_dim;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int d = lane + 32u * j;
            if (d < head_dim) qreg[j] = qv[d];
        }
    }

    float running_max = -INFINITY;
    float running_sum = 0.0f;

    unsigned int split_len = (unsigned int)(p_end - p_start);
    unsigned int slot0 = (split_len > 0u) ? (unsigned int)(p_start % (unsigned long long)window) : 0u;
    for (unsigned int tile_base = 0u; tile_base < split_len; tile_base += DFLASH_ATTEND_TILE) {
        unsigned int tile_len = split_len - tile_base;
        if (tile_len > DFLASH_ATTEND_TILE) tile_len = DFLASH_ATTEND_TILE;
        unsigned int slot_tile = slot0 + tile_base;
        if (slot_tile >= window) slot_tile -= window;

        if (head_dim == 128u) {
            unsigned int tok = tid >> 4;
            unsigned int col = (tid & 15u) << 3;
            if (tok < tile_len) {
                unsigned int slot = slot_tile + tok;
                if (slot >= window) slot -= window;
                size_t base = (size_t)slot * kv_width + kv_off + col;
                uint4 kb = *reinterpret_cast<const uint4*>(k_ring + base);
                uint4 vb = *reinterpret_cast<const uint4*>(v_ring + base);
                float* kd = &k_smem[tok][col];
                float* vd = &v_smem[tok][col];
                kd[0] = __uint_as_float(kb.x << 16);
                kd[1] = __uint_as_float(kb.x & 0xffff0000u);
                kd[2] = __uint_as_float(kb.y << 16);
                kd[3] = __uint_as_float(kb.y & 0xffff0000u);
                kd[4] = __uint_as_float(kb.z << 16);
                kd[5] = __uint_as_float(kb.z & 0xffff0000u);
                kd[6] = __uint_as_float(kb.w << 16);
                kd[7] = __uint_as_float(kb.w & 0xffff0000u);
                vd[0] = __uint_as_float(vb.x << 16);
                vd[1] = __uint_as_float(vb.x & 0xffff0000u);
                vd[2] = __uint_as_float(vb.y << 16);
                vd[3] = __uint_as_float(vb.y & 0xffff0000u);
                vd[4] = __uint_as_float(vb.z << 16);
                vd[5] = __uint_as_float(vb.z & 0xffff0000u);
                vd[6] = __uint_as_float(vb.w << 16);
                vd[7] = __uint_as_float(vb.w & 0xffff0000u);
            }
        } else {
            unsigned int total = tile_len * head_dim;
            for (unsigned int elem = tid; elem < total; elem += 256u) {
                unsigned int tok = elem / head_dim;
                unsigned int d = elem % head_dim;
                unsigned int slot = slot_tile + tok;
                if (slot >= window) slot -= window;
                size_t base = (size_t)slot * kv_width + kv_off + d;
                k_smem[tok][d] = dflash2_bf16_f32(k_ring[base]);
                v_smem[tok][d] = dflash2_bf16_f32(v_ring[base]);
            }
        }
        __syncthreads();

        if (active) {
            if (head_dim == 128u) {
                for (unsigned int tok = 0u; tok < tile_len; ++tok) {
                    const float* ks = k_smem[tok];
                    const float* vs = v_smem[tok];
                    float dot = qreg[0] * ks[lane] + qreg[1] * ks[lane + 32u] + qreg[2] * ks[lane + 64u]
                                + qreg[3] * ks[lane + 96u];
                    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                    float score = dot * scale;
                    float next = fmaxf(running_max, score);
                    float corr = expf(running_max - next);
                    float weight = expf(score - next);
                    running_sum = running_sum * corr + weight;
                    acc[0] = acc[0] * corr + weight * vs[lane];
                    acc[1] = acc[1] * corr + weight * vs[lane + 32u];
                    acc[2] = acc[2] * corr + weight * vs[lane + 64u];
                    acc[3] = acc[3] * corr + weight * vs[lane + 96u];
                    running_max = next;
                }
            } else {
                for (unsigned int tok = 0u; tok < tile_len; ++tok) {
                    float dot = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        unsigned int d = lane + 32u * j;
                        if (d < head_dim) dot += qreg[j] * k_smem[tok][d];
                    }
                    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
                    float score = dot * scale;
                    float next = fmaxf(running_max, score);
                    float corr = expf(running_max - next);
                    float weight = expf(score - next);
                    running_sum = running_sum * corr + weight;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        unsigned int d = lane + 32u * j;
                        if (d < head_dim) acc[j] = acc[j] * corr + weight * v_smem[tok][d];
                    }
                    running_max = next;
                }
            }
        }
        __syncthreads();
    }

    if (s == 0u && active) {
        for (unsigned int j_tok = 0u; j_tok <= t; ++j_tok) {
            size_t base = (size_t)j_tok * kv_width + kv_off;
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned int d = lane + 32u * j;
                if (d < head_dim) dot += qreg[j] * k_draft[base + d];
            }
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
            float score = dot * scale;
            float next = fmaxf(running_max, score);
            float corr = expf(running_max - next);
            float weight = expf(score - next);
            running_sum = running_sum * corr + weight;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned int d = lane + 32u * j;
                if (d < head_dim) acc[j] = acc[j] * corr + weight * v_draft[base + d];
            }
            running_max = next;
        }
    }

    if (active) {
        size_t part_idx = ((size_t)t * heads + head) * splits + s;
        if (lane == 0u) {
            part_m[part_idx] = running_max;
            part_l[part_idx] = running_sum;
        }
        if (running_sum > 0.0f) {
            float* po = part_o + part_idx * head_dim;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned int d = lane + 32u * j;
                if (d < head_dim) po[d] = acc[j];
            }
        }
    }
}

// Split-K FlashDecoding GQA attention stage 2: merges `splits` partial log-sum-exp states
// into the final normalized attention output for each `(head, t)`.
// Grid: `(heads, block_size, 1)`, block: `(32, 1, 1)`.
extern "C" __global__ void dflash2_attend_reduce(const float* part_m, const float* part_l, const float* part_o,
                                                 float* out, unsigned int heads, unsigned int head_dim,
                                                 unsigned int splits) {
    unsigned int head = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int lane = threadIdx.x;
    size_t base_idx = ((size_t)t * heads + head) * splits;

    float gmax = -INFINITY;
    for (unsigned int s = 0u; s < splits; ++s) {
        if (part_l[base_idx + s] > 0.0f) {
            gmax = fmaxf(gmax, part_m[base_idx + s]);
        }
    }

    float total_sum = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (unsigned int s = 0u; s < splits; ++s) {
        float l_s = part_l[base_idx + s];
        if (l_s <= 0.0f) continue;
        float w = expf(part_m[base_idx + s] - gmax);
        total_sum += l_s * w;
        const float* po = part_o + (base_idx + s) * head_dim;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned int d = lane + 32u * j;
            if (d < head_dim) acc[j] += w * po[d];
        }
    }

    float inv = 1.0f / total_sum;
    float* dst = out + ((size_t)t * heads + head) * head_dim;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned int d = lane + 32u * j;
        if (d < head_dim) dst[d] = acc[j] * inv;
    }
}

// Elementwise SwiGLU: `out[i] = silu(gate[i]) * up[i]`.
extern "C" __global__ void dflash2_silu_mul(const float* gate, const float* up, float* out, unsigned int n) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

// SwiGLU over packed `[batch, 2 * inter]` gate+up projection -> `[batch, inter]`.
extern "C" __global__ void dflash2_silu_mul_packed(const float* gate_up, float* out, unsigned int batch,
                                                   unsigned int inter) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = batch * inter;
    if (idx >= total) return;
    unsigned int t = idx / inter;
    unsigned int c = idx % inter;
    const float* row = gate_up + (size_t)t * (2u * inter);
    float g = row[c];
    out[idx] = (g / (1.0f + expf(-g))) * row[inter + c];
}

// Splits packed `[batch, q_w + 2 * kv_w]` QKV projection into separate `q`, `k`, `v` buffers.
extern "C" __global__ void dflash2_split_qkv(const float* qkv, float* q, float* k, float* v, unsigned int batch,
                                             unsigned int q_w, unsigned int kv_w) {
    unsigned int stride = q_w + 2u * kv_w;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int total = batch * stride;
    if (idx >= total) return;
    unsigned int t = idx / stride;
    unsigned int c = idx % stride;
    float val = qkv[idx];
    if (c < q_w) {
        q[(size_t)t * q_w + c] = val;
    } else if (c < q_w + kv_w) {
        k[(size_t)t * kv_w + (c - q_w)] = val;
    } else {
        v[(size_t)t * kv_w + (c - q_w - kv_w)] = val;
    }
}

// Deterministic per-row top-k stage 1: each block covers up to `DFLASH_TOPK_CHUNK = 2048`
// vocabulary entries (8 registers per thread) and emits the top `k` `(id, val)` pairs
// sorted descending with lower-index tie-breaking.
//
// When `penalty_meta != nullptr` and `penalty = __uint_as_float(penalty_meta[0]) != 0.0f`,
// each slot `s` reads 10 metadata words at `penalty_meta + 1 + s * 10`:
//   [0] = use_base (0 or 1: check `seen_words[idx >> 5] & (1u << (idx & 31u))`),
//   [1] = extra_len (0..=8 accepted draft tokens since base or last reset),
//   [2..10] = extra token ids.
// Every seen token has `penalty` subtracted before ranking so top-k matches full-vocab
// `presence_penalty` sampling bit-for-bit without transferring the full vocabulary.
// Grid: `(blocks_per_row, num_slots, 1)`, block: `(256, 1, 1)`.
#define DFLASH_PENALTY_ROW_WORDS 10u
#define DFLASH_PENALTY_MAX_EXTRA 8u

extern "C" __global__ void dflash2_topk_stage1(const float* logits, unsigned int* part_ids, float* part_vals,
                                               unsigned int vocab, unsigned int k, unsigned int blocks_per_row,
                                               const unsigned int* seen_words, const unsigned int* penalty_meta) {
    __shared__ float warp_v[8];
    __shared__ unsigned int warp_i[8];
    __shared__ unsigned int win_idx;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int blk = blockIdx.x;
    unsigned int slot = blockIdx.y;
    unsigned int base = blk * DFLASH_TOPK_CHUNK;
    const float* row = logits + (size_t)slot * vocab;

    float penalty = 0.0f;
    unsigned int use_base = 0u;
    unsigned int extra_len = 0u;
    unsigned int extra[DFLASH_PENALTY_MAX_EXTRA];
    if (penalty_meta != nullptr) {
        penalty = __uint_as_float(penalty_meta[0]);
        if (penalty != 0.0f) {
            const unsigned int* row_meta = penalty_meta + 1u + slot * DFLASH_PENALTY_ROW_WORDS;
            use_base = row_meta[0];
            extra_len = row_meta[1];
            if (extra_len > DFLASH_PENALTY_MAX_EXTRA) extra_len = DFLASH_PENALTY_MAX_EXTRA;
#pragma unroll
            for (unsigned int e = 0u; e < DFLASH_PENALTY_MAX_EXTRA; ++e) {
                extra[e] = (e < extra_len) ? row_meta[2u + e] : 0xffffffffu;
            }
        }
    }

    float reg_v[8];
    unsigned int reg_i[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        unsigned int idx = base + tid + (unsigned int)(r * 256);
        reg_i[r] = idx;
        if (idx < vocab) {
            float v = row[idx];
            if (isnan(v)) {
                reg_v[r] = -INFINITY;
            } else {
                if (penalty != 0.0f) {
                    bool seen =
                        (use_base != 0u) && (seen_words != nullptr) && ((seen_words[idx >> 5] & (1u << (idx & 31u))) != 0u);
                    if (!seen) {
                        for (unsigned int e = 0u; e < extra_len; ++e) {
                            if (extra[e] == idx) {
                                seen = true;
                                break;
                            }
                        }
                    }
                    if (seen) v -= penalty;
                }
                reg_v[r] = v;
            }
        } else {
            reg_v[r] = -INFINITY;
        }
    }

    size_t out_base = ((size_t)slot * blocks_per_row + blk) * k;
    for (unsigned int pass = 0; pass < k; ++pass) {
        float bv = -INFINITY;
        unsigned int bi = 0xffffffffu;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            float v = reg_v[r];
            unsigned int id = reg_i[r];
            if (id < vocab && (v > bv || (v == bv && id < bi))) {
                bv = v;
                bi = id;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            warp_v[warp] = bv;
            warp_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float tv = warp_v[0];
            unsigned int ti = warp_i[0];
            for (int w = 1; w < 8; ++w) {
                float ov = warp_v[w];
                unsigned int oi = warp_i[w];
                if (ov > tv || (ov == tv && oi < ti)) {
                    tv = ov;
                    ti = oi;
                }
            }
            part_ids[out_base + pass] = ti;
            part_vals[out_base + pass] = tv;
            win_idx = ti;
        }
        __syncthreads();
        unsigned int w = win_idx;
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (reg_i[r] == w) {
                reg_v[r] = -INFINITY;
                reg_i[r] = 0xffffffffu;
            }
        }
    }
}

// Deterministic per-row top-k stage 2: merges `total_parts = blocks_per_row * k` partials per
// slot into the exact final sorted top-`k` `(cand_ids, unary_logits)`.
// Grid: `(num_slots, 1, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void dflash2_topk_stage2(const unsigned int* part_ids, const float* part_vals,
                                               unsigned int* out_ids, float* out_vals, unsigned int total_parts,
                                               unsigned int k) {
    __shared__ float warp_v[8];
    __shared__ unsigned int warp_i[8];
    __shared__ unsigned int chosen_ids[DFLASH_TOPK_MAX];
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    unsigned int slot = blockIdx.x;
    const unsigned int* pids = part_ids + (size_t)slot * total_parts;
    const float* pvals = part_vals + (size_t)slot * total_parts;

    for (unsigned int pass = 0; pass < k; ++pass) {
        float bv = -INFINITY;
        unsigned int bi = 0xffffffffu;
        for (unsigned int j = tid; j < total_parts; j += blockDim.x) {
            unsigned int id = pids[j];
            if (id == 0xffffffffu) continue;
            bool used = false;
            for (unsigned int p = 0; p < pass; ++p) {
                if (chosen_ids[p] == id) {
                    used = true;
                    break;
                }
            }
            if (used) continue;
            float v = pvals[j];
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            unsigned int oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            warp_v[warp] = bv;
            warp_i[warp] = bi;
        }
        __syncthreads();
        if (tid == 0) {
            float tv = warp_v[0];
            unsigned int ti = warp_i[0];
            for (int w = 1; w < 8; ++w) {
                float ov = warp_v[w];
                unsigned int oi = warp_i[w];
                if (ov > tv || (ov == tv && oi < ti)) {
                    tv = ov;
                    ti = oi;
                }
            }
            chosen_ids[pass] = ti;
            out_ids[(size_t)slot * k + pass] = ti;
            out_vals[(size_t)slot * k + pass] = tv;
        }
        __syncthreads();
    }
}

// Sequential low-rank bilinear candidate selector across `num_slots` proposal slots.
// Starting from `anchor = d_anchor ? *d_anchor : anchor_val`, at each slot computes:
//   `score[c] = unary_logits[slot, c] + sum_r (pred_cb[pred, r] * h_proj[slot, r]) * succ_cb[cand_ids[slot, c], r]`
// and selects the argmax candidate (ties broken by lower candidate index).
// Grid: `(1, 1, 1)`, block: `(256, 1, 1)`.
extern "C" __global__ void dflash2_candidate_select(const unsigned int* cand_ids, const float* unary_logits,
                                                    const float* h_proj, const unsigned short* pred_cb,
                                                    const unsigned short* succ_cb, unsigned int* out_tokens,
                                                    unsigned int anchor_val, const unsigned int* d_anchor,
                                                    unsigned int num_slots, unsigned int k, unsigned int rank) {
    __shared__ float warp_sum[8];
    __shared__ unsigned int cur_pred;
    unsigned int tid = threadIdx.x;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;
    if (tid == 0) cur_pred = d_anchor ? *d_anchor : anchor_val;
    __syncthreads();

    for (unsigned int slot = 0; slot < num_slots; ++slot) {
        unsigned int pred = cur_pred;
        const unsigned short* prow = pred_cb + (size_t)pred * rank;
        const float* hp = h_proj + (size_t)slot * rank;
        const unsigned int* cids = cand_ids + (size_t)slot * k;
        const float* uvals = unary_logits + (size_t)slot * k;

        float best_score = -INFINITY;
        unsigned int best_cand = 0u;
        for (unsigned int c = 0; c < k; ++c) {
            unsigned int cid = cids[c];
            const unsigned short* srow = succ_cb + (size_t)cid * rank;
            float dot = 0.0f;
            for (unsigned int r = tid; r < rank; r += blockDim.x) {
                dot += (dflash2_bf16_f32(prow[r]) * hp[r]) * dflash2_bf16_f32(srow[r]);
            }
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            if (lane == 0) warp_sum[warp] = dot;
            __syncthreads();
            if (tid == 0) {
                float total = 0.0f;
                for (int w = 0; w < 8; ++w) total += warp_sum[w];
                float score = uvals[c] + total;
                if (score > best_score) {
                    best_score = score;
                    best_cand = c;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            unsigned int chosen = cids[best_cand];
            out_tokens[slot] = chosen;
            cur_pred = chosen;
        }
        __syncthreads();
    }
}

// Gathers `block_size` token embeddings (`[anchor, mask, ..., mask]`) from a BF16 embedding row
// table on the host/device — here we upload the 8 f32 rows or gather on device from BF16 table.
// Wait: for target `embed_tokens` (kept on host in `Qwen4`), uploading 8 rows (64 KB) takes < 4 us,
// or gathering from a small device copy. We upload the 1 anchor row into `embed_in[0]` (8 KB) and
// keep the 7 mask rows pre-populated in `embed_in[1..block_size]`!

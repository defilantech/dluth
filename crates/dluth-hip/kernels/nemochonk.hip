// AOT HIP kernels for Mistral 5 Nano / NemoChonk on AMD Strix Halo (gfx1151, Wave32).
//
// Compiled ahead of time into `kernels.hsaco` by `build.rs`. Every kernel runs in Wave32
// (`WARP_SIZE = 32`) using FP32 accumulation to match the CPU reference oracle in
// `dluth-kernels::nemochonk`.

#include <stdint.h>
#include <math.h>

namespace nemochonk_hip {

constexpr int WARP = 32;

__device__ __forceinline__ float bf16_to_f32(uint16_t bits) {
    uint32_t u = static_cast<uint32_t>(bits) << 16;
    return __uint_as_float(u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

__device__ __forceinline__ uint32_t pack_bf16_pair(float lo, float hi) {
    return static_cast<uint32_t>(f32_to_bf16_rne(lo))
         | (static_cast<uint32_t>(f32_to_bf16_rne(hi)) << 16);
}

__device__ __forceinline__ float sigmoidf_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float siluf_f32(float x) {
    return x * sigmoidf_f32(x);
}

__device__ __forceinline__ float softplus_f32(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float clamped_relu2_f32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    return c * c;
}

// Bit-exact zero-VMEM E2M1 -> FP32 decode via RDNA 3.5 `v_perm_b32` over `2 * e2m1(mag) = {0,1,2,3,4,6,8,12}`.
__device__ __forceinline__ float e2m1_x2_to_f32(uint32_t code) {
    uint32_t c = code & 0xFu;
    uint32_t m2 = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, 0x0C0C0C00u | (c & 7u));
    return __uint_as_float(__float_as_uint(static_cast<float>(m2)) | ((c & 8u) << 28));
}

__device__ __forceinline__ float e2m1_to_f32(uint32_t code) {
    return e2m1_x2_to_f32(code) * 0.5f;
}

// Branchless ALU E2M1 -> FP32 decode (exact match with `e2m1_to_f32`, zero constant-cache load).
__device__ __forceinline__ float e2m1_to_f32_alu(uint32_t code) {
    uint32_t c = code & 0xFu;
    uint32_t sign = (c & 8u) << 28;
    uint32_t mag = c & 7u;
    uint32_t normal = ((126u + (mag >> 1)) << 23) | ((mag & 1u) << 22);
    uint32_t bits = (mag == 0u) ? 0u : ((mag == 1u) ? 0x3F000000u : normal);
    return __uint_as_float(sign | bits);
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t code) {
    if (code == 0) return __uint_as_float(0x00400000u); // 2^-127
    if (code == 255) return __uint_as_float(0x7FC00000u); // NaN
    return __uint_as_float(static_cast<uint32_t>(code) << 23);
}

__device__ __forceinline__ float f32_to_e4m3_dequant(float v) {
    // Round-to-nearest-even to OCP FP8 E4M3 (max 448.0), then decode back to f32.
    const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    uint32_t bits = __float_as_uint(clamped);
    uint32_t sign = bits & 0x80000000u;
    float av = fabsf(clamped);
    if (av == 0.0f) return __uint_as_float(sign);
    // Normal E4M3 range: [2^-6, 448], subnormal step: 2^-9.
    if (av < (1.0f / 64.0f)) {
        // Subnormal: multiples of 2^-9 (0..7).
        float scaled = av * 512.0f;
        int m = static_cast<int>(rintf(scaled));
        if (m >= 8) {
            return __uint_as_float(sign | __float_as_uint(1.0f / 64.0f));
        }
        return __uint_as_float(sign | __float_as_uint(static_cast<float>(m) * (1.0f / 512.0f)));
    }
    uint32_t abits = __float_as_uint(av);
    // Keep 3 mantissa bits with round-to-nearest-even (bit 20 is LSB of 3-bit mantissa).
    uint32_t lsb = (abits >> 20) & 1u;
    uint32_t rounded = (abits + 0x0007FFFFu + lsb) & 0xFFF00000u;
    float out = __uint_as_float(rounded);
    if (out > 448.0f) out = 448.0f;
    return sign ? -out : out;
}

__device__ __forceinline__ uint8_t f32_to_e4m3_code(float v) {
    // Round-to-nearest-even to OCP FP8 E4M3 (max 448.0 -> 0x7E, no NaN), bit-exact with f32_to_e4m3_dequant.
    const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    uint32_t bits = __float_as_uint(clamped);
    uint8_t sign_bit = static_cast<uint8_t>((bits >> 24) & 0x80u);
    float av = fabsf(clamped);
    if (av == 0.0f) return sign_bit;
    if (av < (1.0f / 64.0f)) {
        int m = static_cast<int>(rintf(av * 512.0f));
        if (m >= 8) return static_cast<uint8_t>(sign_bit | 0x08u);
        return static_cast<uint8_t>(sign_bit | static_cast<uint8_t>(m));
    }
    uint32_t abits = __float_as_uint(av);
    uint32_t lsb = (abits >> 20) & 1u;
    uint32_t rounded = (abits + 0x0007FFFFu + lsb) & 0xFFF00000u;
    if (rounded >= 0x43E00000u) return static_cast<uint8_t>(sign_bit | 0x7Eu);
    uint32_t e4 = ((rounded >> 23) & 0xFFu) - 120u;
    uint32_t m3 = (rounded >> 20) & 7u;
    return static_cast<uint8_t>(sign_bit | static_cast<uint8_t>((e4 << 3) | m3));
}

__device__ __forceinline__ float e4m3_code_to_f32(uint8_t code) {
    uint32_t sign = static_cast<uint32_t>(code & 0x80u) << 24;
    uint32_t mag = code & 0x7Fu;
    uint32_t e4 = mag >> 3;
    uint32_t m3 = mag & 7u;
    if (e4 == 0u) {
        return __uint_as_float(sign | __float_as_uint(static_cast<float>(m3) * (1.0f / 512.0f)));
    }
    return __uint_as_float(sign | ((e4 + 120u) << 23) | (m3 << 20));
}

__device__ __forceinline__ float ue8m0_ceil_scale(float raw_scale) {
    if (raw_scale <= 0.0f) return 0.0f;
    uint32_t bits = __float_as_uint(raw_scale);
    uint32_t exp = ((bits + 0x007FFFFFu) & 0x7F800000u) >> 23;
    if (exp < 1u) exp = 1u;
    if (exp > 254u) exp = 254u;
    return __uint_as_float(exp << 23);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, WARP);
    }
    return v;
}

__device__ __forceinline__ float warp_sum8(float v) {
    v += __shfl_down(v, 4, 8);
    v += __shfl_down(v, 2, 8);
    v += __shfl_down(v, 1, 8);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_down(v, offset, WARP));
    }
    return v;
}

// Circular per-row K-tile index rotation helpers (`64`-element tiles, `32` phases = `2048` elems).
// Used when `cols >= 4096 && cols % 4096 == 0` to eliminate RDNA 3.5 L2/channel bank-camping
// across rows with zero extra memory.
__device__ __forceinline__ uint32_t rot_idx(uint32_t k, uint32_t rot, uint32_t limit) {
    uint32_t p = k + rot;
    return (p >= limit) ? (p - limit) : p;
}

__device__ __forceinline__ uint32_t unrot_idx(uint32_t k, uint32_t rot, uint32_t limit) {
    return (k >= rot) ? (k - rot) : (k + limit - rot);
}

} // namespace nemochonk_hip

using namespace nemochonk_hip;

// 1. Read BF16 token embedding row `token_id` and broadcast into `streams[num_streams, dim]`.
extern "C" __global__ void nemochonk_embed_broadcast_bf16(
    const uint16_t* __restrict__ table,
    float* __restrict__ streams,
    uint32_t token_id,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float v = bf16_to_f32(table[static_cast<uint64_t>(token_id) * dim + i]);
    for (uint32_t s = 0; s < num_streams; ++s) {
        streams[static_cast<uint64_t>(s) * dim + i] = v;
    }
}

// 2. Fused wide_residual_read + rmsnorm: 1 workgroup of 256 threads (8 waves).
extern "C" __global__ void nemochonk_wide_read_rmsnorm(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t num_streams,
    uint32_t dim,
    float eps
) {
    __shared__ float sh_factors[16];
    __shared__ float sh_warp[8];
    uint32_t tid = threadIdx.x;
    if (tid < num_streams) {
        sh_factors[tid] = sigmoidf_f32(read_logit[tid]);
    }
    __syncthreads();

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < num_streams; ++s) {
            acc += sh_factors[s] * streams[static_cast<uint64_t>(s) * dim + i];
        }
        out[i] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if ((tid & 31u) == 0u) sh_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_warp[w];
        sh_warp[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float scale = sh_warp[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out[i] = out[i] * scale * norm_w[i];
    }
}

// 3. In-place wide_residual_write (optionally adding `extra_update` when non-null).
extern "C" __global__ void nemochonk_wide_write(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= dim) return;
    float u = update[i];
    if (extra_update != nullptr) {
        u += extra_update[i];
    }
    for (uint32_t s = 0; s < num_streams; ++s) {
        float w = 2.0f * sigmoidf_f32(write_logit[s]);
        float r = 1.0f - max_forget * sigmoidf_f32(-retention_logit[s]);
        uint64_t off = static_cast<uint64_t>(s) * dim + i;
        streams[off] = streams[off] * r + u * w;
    }
}

// 4. Wave32 BF16 matvec (4 waves = 4 rows per workgroup, 2x K-unrolled 16-byte uint4 loads).
//    When `apply_clamped_relu2 != 0`, applies `relu(clamp_scale * tanh(val / clamp_scale))^2`.
extern "C" __global__ void nemochonk_matvec_bf16(
    const uint16_t* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;

    const uint16_t* row_ptr = weight + static_cast<uint64_t>(row) * cols;
    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t w_rot = apply_clamped_relu2 & 2u;
    float acc = 0.0f;

    if ((cols & 7u) == 0u && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
        const uint4* w4 = reinterpret_cast<const uint4*>(row_ptr);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        uint32_t nvec = cols >> 3; // 8 BF16s per uint4
        uint32_t rot_v = (w_rot != 0u) ? ((row & 31u) * 8u) : 0u;
        uint32_t k = lane;
        for (; k + WARP < nvec; k += 2u * WARP) {
            uint4 p0 = w4[k];
            uint4 p1 = w4[k + WARP];
            uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
            uint32_t kx1 = (rot_v != 0u) ? unrot_idx(k + WARP, rot_v, nvec) : (k + WARP);
            float4 xa0 = x4[kx0 * 2u];
            float4 xb0 = x4[kx0 * 2u + 1u];
            float4 xa1 = x4[kx1 * 2u];
            float4 xb1 = x4[kx1 * 2u + 1u];
            acc += bf16_to_f32(p0.x & 0xFFFFu) * xa0.x
                 + bf16_to_f32(p0.x >> 16) * xa0.y
                 + bf16_to_f32(p0.y & 0xFFFFu) * xa0.z
                 + bf16_to_f32(p0.y >> 16) * xa0.w
                 + bf16_to_f32(p0.z & 0xFFFFu) * xb0.x
                 + bf16_to_f32(p0.z >> 16) * xb0.y
                 + bf16_to_f32(p0.w & 0xFFFFu) * xb0.z
                 + bf16_to_f32(p0.w >> 16) * xb0.w;
            acc += bf16_to_f32(p1.x & 0xFFFFu) * xa1.x
                 + bf16_to_f32(p1.x >> 16) * xa1.y
                 + bf16_to_f32(p1.y & 0xFFFFu) * xa1.z
                 + bf16_to_f32(p1.y >> 16) * xa1.w
                 + bf16_to_f32(p1.z & 0xFFFFu) * xb1.x
                 + bf16_to_f32(p1.z >> 16) * xb1.y
                 + bf16_to_f32(p1.w & 0xFFFFu) * xb1.z
                 + bf16_to_f32(p1.w >> 16) * xb1.w;
        }
        if (k < nvec) {
            uint4 pack = w4[k];
            uint32_t kx = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
            float4 xa = x4[kx * 2u];
            float4 xb = x4[kx * 2u + 1u];
            acc += bf16_to_f32(pack.x & 0xFFFFu) * xa.x
                 + bf16_to_f32(pack.x >> 16) * xa.y
                 + bf16_to_f32(pack.y & 0xFFFFu) * xa.z
                 + bf16_to_f32(pack.y >> 16) * xa.w
                 + bf16_to_f32(pack.z & 0xFFFFu) * xb.x
                 + bf16_to_f32(pack.z >> 16) * xb.y
                 + bf16_to_f32(pack.w & 0xFFFFu) * xb.z
                 + bf16_to_f32(pack.w >> 16) * xb.w;
        }
    } else {
        uint32_t rot_e = (w_rot != 0u) ? ((row & 31u) * 64u) : 0u;
        for (uint32_t k = lane; k < cols; k += WARP) {
            uint32_t kx = (rot_e != 0u) ? unrot_idx(k, rot_e, cols) : k;
            acc += bf16_to_f32(row_ptr[k]) * x[kx];
        }
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        if (do_relu != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[row] = acc;
    }
}

// 5. GDP causal depthwise conv1d + SiLU, updating rolling history `[channels, kernel - 1]`.
extern "C" __global__ void nemochonk_gdp_conv1d_silu(
    float* __restrict__ history,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    uint32_t channels,
    uint32_t kernel
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint32_t taps = kernel - 1u;
    const float* w = weight + static_cast<uint64_t>(c) * kernel;
    float* h = history + static_cast<uint64_t>(c) * taps;
    float xc = x[c];
    float sum = w[kernel - 1u] * xc;
    for (uint32_t j = 0; j < taps; ++j) {
        sum += w[j] * h[j];
    }
    out[c] = siluf_f32(sum);
    if (taps > 0u) {
        for (uint32_t j = 0; j + 1u < taps; ++j) {
            h[j] = h[j + 1u];
        }
        h[taps - 1u] = xc;
    }
}

// 7. Standard LayerNorm with weight and bias (1 workgroup of 256 threads).
extern "C" __global__ void nemochonk_layernorm(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    uint32_t dim,
    float eps
) {
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) sum += x[i];
    sum = warp_sum(sum);
    if (lane == 0u) sh_red[wave] = sum;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_red[w];
        sh_red[0] = total / static_cast<float>(dim);
    }
    __syncthreads();
    float mean = sh_red[0];

    float var = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float d = x[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    if (lane == 0u) sh_red[wave] = var;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_std = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out[i] = (x[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

// 8. Optional per-group (128) FP8 E4M3 + UE8M0 quantize/dequantize in place.
//    Grid: (num_groups, 1, 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_fp8_roundtrip_128(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t num_groups,
    float amax_floor
) {
    uint32_t g = blockIdx.x;
    if (g >= num_groups) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_max[4];

    float v = src[g * 128u + tid];
    float m = warp_max(fabsf(v));
    if (lane == 0u) sh_max[wave] = m;
    __syncthreads();
    if (tid == 0u) {
        float amax = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
        amax = fmaxf(amax, amax_floor);
        sh_max[0] = (amax == 0.0f) ? 0.0f : ue8m0_ceil_scale(amax / 448.0f);
    }
    __syncthreads();
    float scale = sh_max[0];
    if (scale == 0.0f) {
        dst[g * 128u + tid] = 0.0f;
    } else {
        dst[g * 128u + tid] = f32_to_e4m3_dequant(v / scale) * scale;
    }
}

// 9. DSA lightning indexer: score every causal position `0..seq_len` (when `seq_len > topk`).
//    Grid: (ceil(seq_len / 4), 1, 1), Block: (128, 1, 1) (1 wave per position `t`).
extern "C" __global__ void nemochonk_dsa_indexer_scores(
    const float* __restrict__ idx_q,
    const float* __restrict__ idx_w,
    const float* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    uint32_t seq_len,
    uint32_t n_heads,
    uint32_t head_dim,
    float w_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t t = blockIdx.x * 4u + wave;
    if (t >= seq_len) return;

    const float* kt = idx_k_cache + static_cast<uint64_t>(t) * head_dim;
    float total = 0.0f;
    for (uint32_t h = 0; h < n_heads; ++h) {
        const float* qh = idx_q + static_cast<uint64_t>(h) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += WARP) {
            dot += qh[d] * kt[d];
        }
        dot = warp_sum(dot);
        if (lane == 0u && dot > 0.0f) {
            total += (idx_w[h] * w_scale) * dot;
        }
    }
    if (lane == 0u) {
        scores[t] = total;
    }
}

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f;
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// 4-pass 8-bit IEEE-754 radix histogram top-k with exact lowest-index tie-breaking (256 threads).
// Runs in O(seq_len) (~400x faster than iterative O(topk * seq_len) selection at >2K context).
// When `out_scores != nullptr`, writes `(scores[t], base_idx + t)` in ascending `t` order within
// `gt` and `eq` buckets so multi-block Stage-2 reduction preserves exact lowest-index tie-breaking.
__device__ __forceinline__ void dsa_select_topk_radix_256_impl(
    const float* __restrict__ scores,
    uint32_t* __restrict__ selected,
    float* __restrict__ out_scores,
    uint32_t base_idx,
    const uint32_t* __restrict__ in_indices,
    uint32_t seq_len,
    uint32_t topk
) {
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    __shared__ uint32_t sh_hist[8][256];
    __shared__ uint32_t sh_prefix;
    __shared__ uint32_t sh_rem;
    __shared__ uint32_t sh_exact_no_ties;
    __shared__ uint32_t sh_out_cnt;
    __shared__ uint32_t sh_gt_w[8];
    __shared__ uint32_t sh_eq_w[8];
    __shared__ uint32_t sh_gt_off[8];
    __shared__ uint32_t sh_eq_off[8];
    __shared__ uint32_t sh_gt_chunk;
    __shared__ uint32_t sh_eq_chunk;

    uint32_t n4 = seq_len >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(scores);
    uint32_t prefix = 0u;
    uint32_t rem = topk;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        uint32_t shift = 24u - pass * 8u;
        uint32_t mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            sh_hist[w][tid] = 0u;
        }
        __syncthreads();

        auto tally = [&](float f, bool valid) {
            uint32_t key = valid ? f32_to_sortable_u32(f) : 0u;
            bool hit = valid && ((key & mask) == prefix);
            uint32_t bucket = (key >> shift) & 0xFFu;
            uint32_t m_hit = static_cast<uint32_t>(__ballot(hit));
            if (m_hit == 0u) return;
            if (m_hit == 0xFFFFFFFFu) {
                uint32_t b0 = __shfl(bucket, 0, WARP);
                if (__all(bucket == b0)) {
                    if (lane == 0u) sh_hist[wave][b0] += 32u;
                    return;
                }
            }
            if (hit) {
                atomicAdd(&sh_hist[wave][bucket], 1u);
            }
        };

        for (uint32_t i0 = 0u; i0 < n4; i0 += 256u) {
            uint32_t i = i0 + tid;
            bool valid = (i < n4);
            float4 v = valid ? s4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            tally(v.x, valid);
            tally(v.y, valid);
            tally(v.z, valid);
            tally(v.w, valid);
        }
        uint32_t tail_t = (n4 << 2) + tid;
        if (tail_t < seq_len) {
            uint32_t key = f32_to_sortable_u32(scores[tail_t]);
            if ((key & mask) == prefix) {
                atomicAdd(&sh_hist[wave][(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();

        uint32_t total_b = sh_hist[0][tid] + sh_hist[1][tid] + sh_hist[2][tid] + sh_hist[3][tid]
                         + sh_hist[4][tid] + sh_hist[5][tid] + sh_hist[6][tid] + sh_hist[7][tid];
        sh_hist[0][tid] = total_b;
        __syncthreads();

        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            uint32_t chosen_c = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = sh_hist[0][b];
                if (acc + c >= rem) {
                    chosen = static_cast<uint32_t>(b);
                    chosen_c = c;
                    rem -= acc;
                    break;
                }
                acc += c;
            }
            prefix |= (chosen << shift);
            sh_prefix = prefix;
            sh_rem = rem;
            if (pass == 3u) {
                sh_exact_no_ties = (chosen_c == rem && out_scores == nullptr) ? 1u : 0u;
                sh_out_cnt = 0u;
            }
        }
        __syncthreads();
        prefix = sh_prefix;
        rem = sh_rem;
    }

    uint32_t thresh = prefix;
    uint32_t lane_mask = (1u << lane) - 1u;

    // Fast zero-barrier Pass 5 when every element with `key >= thresh` belongs in top-k (no ties).
    if (sh_exact_no_ties != 0u) {
        auto emit = [&](float f, uint32_t idx, bool valid) {
            bool take = valid && (f32_to_sortable_u32(f) >= thresh);
            uint32_t m = static_cast<uint32_t>(__ballot(take));
            if (m == 0u) return;
            uint32_t base = (lane == 0u) ? atomicAdd(&sh_out_cnt, __popc(m)) : 0u;
            base = __shfl(base, 0, WARP);
            if (take) {
                uint32_t out_idx = (in_indices != nullptr) ? in_indices[idx] : (base_idx + idx);
                selected[base + __popc(m & lane_mask)] = out_idx;
            }
        };
        for (uint32_t i0 = 0u; i0 < n4; i0 += 256u) {
            uint32_t i = i0 + tid;
            bool valid = (i < n4);
            float4 v = valid ? s4[i] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            uint32_t t_base = i << 2;
            emit(v.x, t_base, valid);
            emit(v.y, t_base + 1u, valid);
            emit(v.z, t_base + 2u, valid);
            emit(v.w, t_base + 3u, valid);
        }
        uint32_t tail_t = (n4 << 2) + tid;
        emit((tail_t < seq_len) ? scores[tail_t] : 0.0f, tail_t, tail_t < seq_len);
        return;
    }

    uint32_t gt_total = topk - rem;
    uint32_t gt_written = 0u;
    uint32_t eq_written = 0u;

    for (uint32_t t0 = 0u; t0 < seq_len; t0 += 256u) {
        if (gt_written == gt_total && eq_written >= rem) break;
        uint32_t t = t0 + tid;
        bool is_gt = false;
        bool is_eq = false;
        float sv = 0.0f;
        if (t < seq_len) {
            sv = scores[t];
            uint32_t key = f32_to_sortable_u32(sv);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }
        uint32_t w_gt = static_cast<uint32_t>(__ballot(is_gt));
        uint32_t w_eq = static_cast<uint32_t>(__ballot(is_eq));
        if (lane == 0u) {
            sh_gt_w[wave] = __popc(w_gt);
            sh_eq_w[wave] = __popc(w_eq);
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t g_acc = 0u;
            uint32_t e_acc = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) {
                sh_gt_off[w] = g_acc;
                sh_eq_off[w] = e_acc;
                g_acc += sh_gt_w[w];
                e_acc += sh_eq_w[w];
            }
            sh_gt_chunk = g_acc;
            sh_eq_chunk = e_acc;
        }
        __syncthreads();

        if (is_gt) {
            uint32_t pos = gt_written + sh_gt_off[wave] + __popc(w_gt & lane_mask);
            selected[pos] = (in_indices != nullptr) ? in_indices[t] : (base_idx + t);
            if (out_scores != nullptr) out_scores[pos] = sv;
        } else if (is_eq) {
            uint32_t rank = eq_written + sh_eq_off[wave] + __popc(w_eq & lane_mask);
            if (rank < rem) {
                uint32_t pos = gt_total + rank;
                selected[pos] = (in_indices != nullptr) ? in_indices[t] : (base_idx + t);
                if (out_scores != nullptr) out_scores[pos] = sv;
            }
        }
        gt_written += sh_gt_chunk;
        eq_written += sh_eq_chunk;
        __syncthreads();
    }
}

__device__ __forceinline__ void dsa_select_topk_radix_256(
    const float* __restrict__ scores,
    uint32_t* __restrict__ selected,
    uint32_t seq_len,
    uint32_t topk
) {
    dsa_select_topk_radix_256_impl(scores, selected, nullptr, 0u, nullptr, seq_len, topk);
}

// 10. DSA top-k selection on GPU (O(seq_len) radix histogram with exact lowest-index tie-breaking).
extern "C" __global__ void nemochonk_dsa_select_topk(
    const float* __restrict__ scores,
    uint32_t* __restrict__ selected,
    uint32_t seq_len,
    uint32_t topk
) {
    uint32_t tid = threadIdx.x;
    if (seq_len <= topk) {
        for (uint32_t i = tid; i < seq_len; i += blockDim.x) {
            selected[i] = i;
        }
        return;
    }
    dsa_select_topk_radix_256(scores, selected, seq_len, topk);
}

// 11. Sparse MQA attention over `selected[0..n_sel]` positions.
//     Grid: (n_heads, 1, 1), Block: (256, 1, 1) (8 waves cooperate across `n_sel` positions).
extern "C" __global__ void nemochonk_sparse_mqa(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const uint32_t* __restrict__ selected,
    float* __restrict__ out,
    uint32_t n_sel,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim
) {
    uint32_t hq = blockIdx.x;
    if (hq >= n_heads) return;
    uint32_t ratio = n_heads / n_kv_heads;
    uint32_t hkv = hq / ratio;
    uint32_t kv_stride = n_kv_heads * head_dim;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    constexpr uint32_t NWAVES = 8u;

    __shared__ float sh_q[256];      // head_dim <= 256
    __shared__ float sh_max[NWAVES];
    __shared__ float sh_sum[NWAVES];
    __shared__ float sh_out[NWAVES * 256];

    float scale = rsqrtf(static_cast<float>(head_dim));
    const float* qh = q + static_cast<uint64_t>(hq) * head_dim;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        sh_q[d] = qh[d] * scale;
    }
    for (uint32_t d = lane; d < head_dim; d += WARP) {
        sh_out[wave * head_dim + d] = 0.0f;
    }
    __syncthreads();

    // Online softmax per wave over its strided slice of `selected[0..n_sel]`.
    float m = -INFINITY;
    float l = 0.0f;
    for (uint32_t s = wave; s < n_sel; s += NWAVES) {
        uint32_t pos = selected[s];
        const float* kh = k_cache + static_cast<uint64_t>(pos) * kv_stride + hkv * head_dim;
        const float* vh = v_cache + static_cast<uint64_t>(pos) * kv_stride + hkv * head_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += WARP) {
            dot += sh_q[d] * kh[d];
        }
        dot = warp_sum(dot);
        float score = __shfl(dot, 0, WARP);
        float m_new = fmaxf(m, score);
        float alpha = (l == 0.0f) ? 0.0f : expf(m - m_new);
        float p = expf(score - m_new);
        for (uint32_t d = lane; d < head_dim; d += WARP) {
            sh_out[wave * head_dim + d] = sh_out[wave * head_dim + d] * alpha + p * vh[d];
        }
        l = l * alpha + p;
        m = m_new;
    }
    if (lane == 0u) {
        sh_max[wave] = m;
        sh_sum[wave] = l;
    }
    __syncthreads();

    // Merge the 8 wave accumulators.
    if (tid == 0u) {
        float gm = -INFINITY;
        for (uint32_t w = 0; w < NWAVES; ++w) gm = fmaxf(gm, sh_max[w]);
        float gl = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) {
            float factor = (sh_sum[w] == 0.0f) ? 0.0f : expf(sh_max[w] - gm);
            sh_max[w] = factor;
            gl += sh_sum[w] * factor;
        }
        sh_sum[0] = 1.0f / gl;
    }
    __syncthreads();

    float inv_gl = sh_sum[0];
    float* oh = out + static_cast<uint64_t>(hq) * head_dim;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) {
            acc += sh_out[w * head_dim + d] * sh_max[w];
        }
        oh[d] = acc * inv_gl;
    }
}

// 12. NORMALIZED_SIGMOID + score-space bias MoE router (1 workgroup of 256 threads).
//     Outputs `topk_ids[top_k]` and `topk_weights[top_k]` directly in device memory.
extern "C" __global__ void nemochonk_sigmoid_score_bias_route(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t num_experts,
    uint32_t top_k,
    float routed_scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_val[8];
    __shared__ uint32_t sh_idx[8];
    __shared__ float sh_best_v;
    __shared__ uint32_t sh_best_i;
    __shared__ float sh_w[32];

    float prev_v = INFINITY;
    uint32_t prev_i = 0u;
    for (uint32_t k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
            float key = sigmoidf_f32(logits[e]) + bias[e];
            if (isnan(key)) key = INFINITY;
            bool eligible = (k == 0u) || (key < prev_v) || (key == prev_v && e > prev_i);
            if (eligible && (key > best_v || (key == best_v && e < best_i))) {
                best_v = key;
                best_i = e;
            }
        }
        for (int off = WARP / 2; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off, WARP);
            uint32_t oi = __shfl_down(best_i, off, WARP);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sh_val[wave] = best_v;
            sh_idx[wave] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t w = 0; w < 8u; ++w) {
                if (sh_val[w] > bv || (sh_val[w] == bv && sh_idx[w] < bi)) {
                    bv = sh_val[w];
                    bi = sh_idx[w];
                }
            }
            sh_best_v = bv;
            sh_best_i = bi;
            topk_ids[k] = bi;
            sh_w[k] = sigmoidf_f32(logits[bi]);
        }
        __syncthreads();
        prev_v = sh_best_v;
        prev_i = sh_best_i;
    }

    if (tid == 0u) {
        float sum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) sum += sh_w[k];
        float scale = routed_scale / sum;
        for (uint32_t k = 0; k < top_k; ++k) {
            topk_weights[k] = sh_w[k] * scale;
        }
    }
}

// 13. Batched MoE MXFP4 GEMV across all `top_k` chosen experts in one launch!
//     Grid: (ceil(rows / 4), top_k, 1), Block: (128, 1, 1) (1 wave = 1 output row).
//     - `x_is_per_slot == 0`: reads shared `x[0..cols]` (for w1);
//     - `x_is_per_slot != 0`: reads `x[slot * cols .. (slot+1) * cols]` (for w2).
extern "C" __global__ void nemochonk_moe_mxfp4_matvec(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t slot = blockIdx.y;
    if (row >= rows) return;

    uint32_t eid = topk_ids[slot];
    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint8_t* row_codes =
        all_codes + (static_cast<uint64_t>(eid) * rows + row) * code_row_bytes;
    const uint8_t* row_scales =
        all_scales + (static_cast<uint64_t>(eid) * rows + row) * scale_row_bytes;
    uint32_t per_slot = x_is_per_slot & 1u;
    uint32_t w_rot = x_is_per_slot & 4u;
    uint32_t do_relu = apply_clamped_relu2 & 1u;
    const float* x_ptr = per_slot ? (x + static_cast<uint64_t>(slot) * cols) : x;

    uint32_t num_blocks = cols >> 5; // 32 weights per MXFP4 block
    uint32_t b_rot = (w_rot != 0u) ? ((row & 31u) * 2u) : 0u;
    float acc = 0.0f;
    // Each lane processes whole 32-weight MXFP4 blocks (16 code bytes = one uint4 load!).
    const uint4* codes_v4 = reinterpret_cast<const uint4*>(row_codes);
    const float4* x_v4 = reinterpret_cast<const float4*>(x_ptr);
    for (uint32_t b = lane; b < num_blocks; b += WARP) {
        float sc = e8m0_to_f32(row_scales[b]);
        uint4 pack = codes_v4[b];
        uint32_t bx = (b_rot != 0u) ? unrot_idx(b, b_rot, num_blocks) : b;
        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            uint32_t u = words[w];
            float4 xa = x_v4[bx * 8u + w * 2u];
            float4 xb = x_v4[bx * 8u + w * 2u + 1u];
            partial += e2m1_to_f32(u & 0xFu) * xa.x;
            partial += e2m1_to_f32((u >> 4) & 0xFu) * xa.y;
            partial += e2m1_to_f32((u >> 8) & 0xFu) * xa.z;
            partial += e2m1_to_f32((u >> 12) & 0xFu) * xa.w;
            partial += e2m1_to_f32((u >> 16) & 0xFu) * xb.x;
            partial += e2m1_to_f32((u >> 20) & 0xFu) * xb.y;
            partial += e2m1_to_f32((u >> 24) & 0xFu) * xb.z;
            partial += e2m1_to_f32((u >> 28) & 0xFu) * xb.w;
        }
        acc += partial * sc;
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        if (do_relu != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[static_cast<uint64_t>(slot) * rows + row] = acc;
    }
}

// 14. Batched MoE BF16 GEMV across `top_k` chosen experts (for BF16 checkpoints / fixtures).
extern "C" __global__ void nemochonk_moe_bf16_matvec(
    const uint16_t* __restrict__ all_weights,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t slot = blockIdx.y;
    if (row >= rows) return;

    uint32_t eid = topk_ids[slot];
    const uint16_t* row_ptr = all_weights + (static_cast<uint64_t>(eid) * rows + row) * cols;
    const float* x_ptr = x_is_per_slot ? (x + static_cast<uint64_t>(slot) * cols) : x;

    float acc = 0.0f;
    for (uint32_t k = lane; k < cols; k += WARP) {
        acc += bf16_to_f32(row_ptr[k]) * x_ptr[k];
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[static_cast<uint64_t>(slot) * rows + row] = acc;
    }
}

// 15. Weighted sum across `top_k` expert outputs + RMSNorm (`routed_expert_norm`).
//     1 workgroup of 256 threads over `latent_dim`.
extern "C" __global__ void nemochonk_moe_reduce_rmsnorm(
    const float* __restrict__ slot_outs,
    const float* __restrict__ topk_weights,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t top_k,
    uint32_t latent_dim,
    float eps
) {
    __shared__ float sh_w[32];
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    if (tid < top_k) sh_w[tid] = topk_weights[tid];
    __syncthreads();

    float ss = 0.0f;
    for (uint32_t i = tid; i < latent_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            acc += sh_w[k] * slot_outs[static_cast<uint64_t>(k) * latent_dim + i];
        }
        out[i] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0u) sh_red[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(latent_dim) + eps);
    }
    __syncthreads();
    float scale = sh_red[0];
    for (uint32_t i = tid; i < latent_dim; i += blockDim.x) {
        out[i] = out[i] * scale * norm_w[i];
    }
}

// ============================================================================
// Batched (prefill + MTP verification) and MTP-specific Wave32 kernels
// ============================================================================

// 17. Batched BF16 embedding lookup broadcast across `num_streams` wide-residual streams.
//     Grid: (ceil(dim / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_embed_broadcast_bf16_batch(
    const uint16_t* __restrict__ tok_embeddings,
    const uint32_t* __restrict__ token_ids,
    float* __restrict__ streams,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i >= dim || b >= batch) return;
    uint32_t tid = token_ids[b];
    float v = bf16_to_f32(tok_embeddings[static_cast<uint64_t>(tid) * dim + i]);
    float* dst = streams + static_cast<uint64_t>(b) * num_streams * dim;
    for (uint32_t s = 0; s < num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * dim + i] = v;
    }
}

// 18. Batched wide_residual_read + RMSNorm (`float4` vectorized when `dim % 4 == 0`).
//     Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_wide_read_rmsnorm_batch(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_factors[16];
    __shared__ float sh_warp[8];
    uint32_t tid = threadIdx.x;
    if (tid < num_streams) {
        sh_factors[tid] = sigmoidf_f32(read_logit[tid]);
    }
    __syncthreads();

    const float* sb = streams + static_cast<uint64_t>(b) * num_streams * dim;
    float* ob = out + static_cast<uint64_t>(b) * dim;

    float ss = 0.0f;
    if ((dim & 3u) == 0u) {
        uint32_t dim4 = dim >> 2;
        const float4* sb4 = reinterpret_cast<const float4*>(sb);
        float4* ob4 = reinterpret_cast<float4*>(ob);
        if (dim4 <= 3u * 256u && blockDim.x == 256u) {
            float4 regs[3];
            uint32_t cnt = 0u;
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                uint32_t i = tid + k * 256u;
                if (i < dim4) {
                    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    for (uint32_t s = 0; s < num_streams; ++s) {
                        float f = sh_factors[s];
                        float4 v = sb4[static_cast<uint64_t>(s) * dim4 + i];
                        acc.x += f * v.x;
                        acc.y += f * v.y;
                        acc.z += f * v.z;
                        acc.w += f * v.w;
                    }
                    regs[k] = acc;
                    ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
                    cnt = k + 1u;
                }
            }
            ss = warp_sum(ss);
            if ((tid & 31u) == 0u) sh_warp[tid >> 5] = ss;
            __syncthreads();
            if (tid == 0u) {
                float total = 0.0f;
                for (uint32_t w = 0; w < 8u; ++w) total += sh_warp[w];
                sh_warp[0] = rsqrtf(total / static_cast<float>(dim) + eps);
            }
            __syncthreads();
            float scale = sh_warp[0];
            const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                if (k < cnt) {
                    uint32_t i = tid + k * 256u;
                    float4 v = regs[k];
                    float4 w = nw4[i];
                    ob4[i] = make_float4(v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w);
                }
            }
            return;
        }
        for (uint32_t i = tid; i < dim4; i += blockDim.x) {
            float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t s = 0; s < num_streams; ++s) {
                float f = sh_factors[s];
                float4 v = sb4[static_cast<uint64_t>(s) * dim4 + i];
                acc.x += f * v.x;
                acc.y += f * v.y;
                acc.z += f * v.z;
                acc.w += f * v.w;
            }
            ob4[i] = acc;
            ss += acc.x * acc.x + acc.y * acc.y + acc.z * acc.z + acc.w * acc.w;
        }
        ss = warp_sum(ss);
        if ((tid & 31u) == 0u) sh_warp[tid >> 5] = ss;
        __syncthreads();
        if (tid == 0u) {
            float total = 0.0f;
            for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_warp[w];
            sh_warp[0] = rsqrtf(total / static_cast<float>(dim) + eps);
        }
        __syncthreads();
        float scale = sh_warp[0];
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        for (uint32_t i = tid; i < dim4; i += blockDim.x) {
            float4 v = ob4[i];
            float4 w = nw4[i];
            ob4[i] = make_float4(v.x * scale * w.x, v.y * scale * w.y, v.z * scale * w.z, v.w * scale * w.w);
        }
        return;
    }

    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t s = 0; s < num_streams; ++s) {
            acc += sh_factors[s] * sb[static_cast<uint64_t>(s) * dim + i];
        }
        ob[i] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if ((tid & 31u) == 0u) sh_warp[tid >> 5] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_warp[w];
        sh_warp[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float scale = sh_warp[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        ob[i] = ob[i] * scale * norm_w[i];
    }
}

// 19. Batched in-place wide_residual_write (with optional `extra_update`, `float4` when `dim % 4 == 0`).
//     Grid: (ceil(units / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_wide_write_batch(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (b >= batch) return;
    __shared__ float sh_w[16];
    __shared__ float sh_r[16];
    if (threadIdx.x < num_streams) {
        sh_w[threadIdx.x] = 2.0f * sigmoidf_f32(write_logit[threadIdx.x]);
        sh_r[threadIdx.x] = 1.0f - max_forget * sigmoidf_f32(-retention_logit[threadIdx.x]);
    }
    __syncthreads();
    if ((dim & 3u) == 0u) {
        uint32_t dim4 = dim >> 2;
        if (i >= dim4) return;
        float4 u = reinterpret_cast<const float4*>(update)[static_cast<uint64_t>(b) * dim4 + i];
        if (extra_update != nullptr) {
            float4 e = reinterpret_cast<const float4*>(extra_update)[static_cast<uint64_t>(b) * dim4 + i];
            u.x += e.x; u.y += e.y; u.z += e.z; u.w += e.w;
        }
        float4* sb4 = reinterpret_cast<float4*>(streams) + static_cast<uint64_t>(b) * num_streams * dim4;
        for (uint32_t s = 0; s < num_streams; ++s) {
            float w = sh_w[s];
            float r = sh_r[s];
            uint64_t off = static_cast<uint64_t>(s) * dim4 + i;
            float4 cur = sb4[off];
            sb4[off] = make_float4(cur.x * r + u.x * w, cur.y * r + u.y * w, cur.z * r + u.z * w, cur.w * r + u.w * w);
        }
        return;
    }
    if (i >= dim) return;
    float u = update[static_cast<uint64_t>(b) * dim + i];
    if (extra_update != nullptr) {
        u += extra_update[static_cast<uint64_t>(b) * dim + i];
    }
    float* sb = streams + static_cast<uint64_t>(b) * num_streams * dim;
    for (uint32_t s = 0; s < num_streams; ++s) {
        float w = sh_w[s];
        float r = sh_r[s];
        uint64_t off = static_cast<uint64_t>(s) * dim + i;
        sb[off] = sb[off] * r + u * w;
    }
}

// 20. Barrier-free batched Wave32 BF16 matmul (`BT = 4`, 4 waves = 4 rows/workgroup, zero-spill
//     scalar accumulators `a0..a3` + 2x prefetched 16-byte `uint4` weight loads).
//     Grid: (ceil(rows / 4), ceil(batch / 4), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void nemochonk_matmul_bf16(
    const uint16_t* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t b0 = blockIdx.y * 4u;
    if (row >= rows || b0 >= batch) return;
    uint32_t nb = (batch - b0 < 4u) ? (batch - b0) : 4u;

    const uint16_t* row_ptr = weight + static_cast<uint64_t>(row) * cols;
    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t w_rot = apply_clamped_relu2 & 2u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if ((cols & 7u) == 0u && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
        const uint4* w4 = reinterpret_cast<const uint4*>(row_ptr);
        const float4* x0 = reinterpret_cast<const float4*>(x + static_cast<uint64_t>(b0) * cols);
        uint64_t stride4 = static_cast<uint64_t>(cols >> 2);
        const float4* x1 = x0 + stride4;
        const float4* x2 = x0 + 2u * stride4;
        const float4* x3 = x0 + 3u * stride4;
        uint32_t nvec = cols >> 3;
        uint32_t rot_v = (w_rot != 0u) ? ((row & 31u) * 8u) : 0u;

        #define DOT_PACK_X(pack_v, k2_v, xp, acc_v) do { \
            float4 xa = (xp)[(k2_v)]; \
            float4 xb = (xp)[(k2_v) + 1u]; \
            (acc_v) += bf16_to_f32((pack_v).x & 0xFFFFu) * xa.x \
                     + bf16_to_f32((pack_v).x >> 16) * xa.y \
                     + bf16_to_f32((pack_v).y & 0xFFFFu) * xa.z \
                     + bf16_to_f32((pack_v).y >> 16) * xa.w \
                     + bf16_to_f32((pack_v).z & 0xFFFFu) * xb.x \
                     + bf16_to_f32((pack_v).z >> 16) * xb.y \
                     + bf16_to_f32((pack_v).w & 0xFFFFu) * xb.z \
                     + bf16_to_f32((pack_v).w >> 16) * xb.w; \
        } while (0)

        #define UNPACK_AND_DOT4(pack_v, k2_v) do { \
            float w0 = bf16_to_f32((pack_v).x & 0xFFFFu); \
            float w1 = bf16_to_f32((pack_v).x >> 16); \
            float w2 = bf16_to_f32((pack_v).y & 0xFFFFu); \
            float w3 = bf16_to_f32((pack_v).y >> 16); \
            float w4v = bf16_to_f32((pack_v).z & 0xFFFFu); \
            float w5 = bf16_to_f32((pack_v).z >> 16); \
            float w6 = bf16_to_f32((pack_v).w & 0xFFFFu); \
            float w7 = bf16_to_f32((pack_v).w >> 16); \
            { float4 xa = x0[(k2_v)], xb = x0[(k2_v) + 1u]; a0 += w0*xa.x + w1*xa.y + w2*xa.z + w3*xa.w + w4v*xb.x + w5*xb.y + w6*xb.z + w7*xb.w; } \
            { float4 xa = x1[(k2_v)], xb = x1[(k2_v) + 1u]; a1 += w0*xa.x + w1*xa.y + w2*xa.z + w3*xa.w + w4v*xb.x + w5*xb.y + w6*xb.z + w7*xb.w; } \
            { float4 xa = x2[(k2_v)], xb = x2[(k2_v) + 1u]; a2 += w0*xa.x + w1*xa.y + w2*xa.z + w3*xa.w + w4v*xb.x + w5*xb.y + w6*xb.z + w7*xb.w; } \
            { float4 xa = x3[(k2_v)], xb = x3[(k2_v) + 1u]; a3 += w0*xa.x + w1*xa.y + w2*xa.z + w3*xa.w + w4v*xb.x + w5*xb.y + w6*xb.z + w7*xb.w; } \
        } while (0)

        if (nb == 4u) {
            uint32_t k = lane;
            for (; k + WARP < nvec; k += 2u * WARP) {
                uint4 p0 = w4[k];
                uint4 p1 = w4[k + WARP];
                uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
                uint32_t kx1 = (rot_v != 0u) ? unrot_idx(k + WARP, rot_v, nvec) : (k + WARP);
                UNPACK_AND_DOT4(p0, static_cast<uint64_t>(kx0) * 2u);
                UNPACK_AND_DOT4(p1, static_cast<uint64_t>(kx1) * 2u);
            }
            if (k < nvec) {
                uint4 p0 = w4[k];
                uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
                UNPACK_AND_DOT4(p0, static_cast<uint64_t>(kx0) * 2u);
            }
        } else if (nb == 3u) {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                uint4 p0 = w4[k];
                uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
                uint64_t k2a = static_cast<uint64_t>(kx0) * 2u;
                DOT_PACK_X(p0, k2a, x0, a0); DOT_PACK_X(p0, k2a, x1, a1); DOT_PACK_X(p0, k2a, x2, a2);
            }
        } else if (nb == 2u) {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                uint4 p0 = w4[k];
                uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
                uint64_t k2a = static_cast<uint64_t>(kx0) * 2u;
                DOT_PACK_X(p0, k2a, x0, a0); DOT_PACK_X(p0, k2a, x1, a1);
            }
        } else {
            for (uint32_t k = lane; k < nvec; k += WARP) {
                uint4 p0 = w4[k];
                uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
                uint64_t k2a = static_cast<uint64_t>(kx0) * 2u;
                DOT_PACK_X(p0, k2a, x0, a0);
            }
        }
        #undef UNPACK_AND_DOT4
        #undef DOT_PACK_X
    } else {
        uint32_t rot_e = (w_rot != 0u) ? ((row & 31u) * 64u) : 0u;
        for (uint32_t k = lane; k < cols; k += WARP) {
            float wv = bf16_to_f32(row_ptr[k]);
            uint32_t kx = (rot_e != 0u) ? unrot_idx(k, rot_e, cols) : k;
            a0 += wv * x[static_cast<uint64_t>(b0) * cols + kx];
            if (nb > 1u) a1 += wv * x[static_cast<uint64_t>(b0 + 1u) * cols + kx];
            if (nb > 2u) a2 += wv * x[static_cast<uint64_t>(b0 + 2u) * cols + kx];
            if (nb > 3u) a3 += wv * x[static_cast<uint64_t>(b0 + 3u) * cols + kx];
        }
    }

    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;
    float v0 = warp_sum(a0);
    if (lane == 0u) {
        if (do_relu != 0u) v0 = clamped_relu2_f32(v0, clamp_scale, inv_clamp);
        out[static_cast<uint64_t>(b0) * rows + row] = v0;
    }
    if (nb > 1u) {
        float v1 = warp_sum(a1);
        if (lane == 0u) {
            if (do_relu != 0u) v1 = clamped_relu2_f32(v1, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(b0 + 1u) * rows + row] = v1;
        }
    }
    if (nb > 2u) {
        float v2 = warp_sum(a2);
        if (lane == 0u) {
            if (do_relu != 0u) v2 = clamped_relu2_f32(v2, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(b0 + 2u) * rows + row] = v2;
        }
    }
    if (nb > 3u) {
        float v3 = warp_sum(a3);
        if (lane == 0u) {
            if (do_relu != 0u) v3 = clamped_relu2_f32(v3, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(b0 + 3u) * rows + row] = v3;
        }
    }
}

// 20b. Single-weight-pass BF16 matmul for speculative verification batches `5 <= batch <= 15`
//      (streams each weight row ONCE for up to 8 tokens instead of twice at `B = 5..8`).
//      Compile-time `NB` specialization keeps all `a[0..NB-1]` accumulators strictly in VGPRs
//      (avoiding dynamic register-file indexing that doubles latency at `nb = 5, 6, 7`).
//      Grid: (ceil(rows / 4), ceil(batch / 8), 1), Block: (128, 1, 1).
template <uint32_t NB>
__device__ __forceinline__ void matmul_bf16_b8_specialized(
    const uint4* __restrict__ w4,
    const float4* __restrict__ xbase,
    uint64_t stride4,
    uint32_t nvec,
    uint32_t lane,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t row,
    uint32_t b0,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    float a[NB];
    #pragma unroll
    for (uint32_t bi = 0u; bi < NB; ++bi) a[bi] = 0.0f;

    #define DOT_B8_STEP(pack_v, k2_v) do { \
        float w0 = bf16_to_f32((pack_v).x & 0xFFFFu); \
        float w1 = bf16_to_f32((pack_v).x >> 16); \
        float w2 = bf16_to_f32((pack_v).y & 0xFFFFu); \
        float w3 = bf16_to_f32((pack_v).y >> 16); \
        float w4v = bf16_to_f32((pack_v).z & 0xFFFFu); \
        float w5 = bf16_to_f32((pack_v).z >> 16); \
        float w6 = bf16_to_f32((pack_v).w & 0xFFFFu); \
        float w7 = bf16_to_f32((pack_v).w >> 16); \
        _Pragma("unroll") \
        for (uint32_t bi = 0u; bi < NB; ++bi) { \
            const float4* xb_ptr = xbase + bi * stride4; \
            float4 xa = xb_ptr[(k2_v)]; \
            float4 xb = xb_ptr[(k2_v) + 1u]; \
            a[bi] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w \
                   + w4v * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w; \
        } \
    } while (0)

    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t rot_v = ((apply_clamped_relu2 & 2u) != 0u) ? ((row & 31u) * 8u) : 0u;
    uint32_t k = lane;
    for (; k + WARP < nvec; k += 2u * WARP) {
        uint4 p0 = w4[k];
        uint4 p1 = w4[k + WARP];
        uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
        uint32_t kx1 = (rot_v != 0u) ? unrot_idx(k + WARP, rot_v, nvec) : (k + WARP);
        DOT_B8_STEP(p0, static_cast<uint64_t>(kx0) * 2u);
        DOT_B8_STEP(p1, static_cast<uint64_t>(kx1) * 2u);
    }
    if (k < nvec) {
        uint4 p0 = w4[k];
        uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
        DOT_B8_STEP(p0, static_cast<uint64_t>(kx0) * 2u);
    }
    #undef DOT_B8_STEP

    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;
    #pragma unroll
    for (uint32_t bi = 0u; bi < NB; ++bi) {
        float v = warp_sum(a[bi]);
        if (lane == 0u) {
            if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(b0 + bi) * rows + row] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_matmul_bf16_b8(
    const uint16_t* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t b0 = blockIdx.y * 8u;
    if (row >= rows || b0 >= batch) return;
    uint32_t nb = (batch - b0 < 8u) ? (batch - b0) : 8u;

    const uint16_t* row_ptr = weight + static_cast<uint64_t>(row) * cols;
    if ((cols & 7u) == 0u && ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) == 0u)) {
        const uint4* w4 = reinterpret_cast<const uint4*>(row_ptr);
        const float4* xbase = reinterpret_cast<const float4*>(x + static_cast<uint64_t>(b0) * cols);
        uint64_t stride4 = static_cast<uint64_t>(cols >> 2);
        uint32_t nvec = cols >> 3;
        switch (nb) {
            case 8u: matmul_bf16_b8_specialized<8u>(w4, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); return;
            case 7u: matmul_bf16_b8_specialized<7u>(w4, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); return;
            case 6u: matmul_bf16_b8_specialized<6u>(w4, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); return;
            case 5u: matmul_bf16_b8_specialized<5u>(w4, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); return;
            case 4u: matmul_bf16_b8_specialized<4u>(w4, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); return;
            case 3u: matmul_bf16_b8_specialized<3u>(w4, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); return;
            case 2u: matmul_bf16_b8_specialized<2u>(w4, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); return;
            default: matmul_bf16_b8_specialized<1u>(w4, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); return;
        }
    }

    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t rot_e = ((apply_clamped_relu2 & 2u) != 0u) ? ((row & 31u) * 64u) : 0u;
    float a[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint32_t k = lane; k < cols; k += WARP) {
        float wv = bf16_to_f32(row_ptr[k]);
        uint32_t kx = (rot_e != 0u) ? unrot_idx(k, rot_e, cols) : k;
        for (uint32_t bi = 0u; bi < nb; ++bi) {
            a[bi] += wv * x[static_cast<uint64_t>(b0 + bi) * cols + kx];
        }
    }
    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;
    for (uint32_t bi = 0u; bi < nb; ++bi) {
        float v = warp_sum(a[bi]);
        if (lane == 0u) {
            if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(b0 + bi) * rows + row] = v;
        }
    }
}

// 21. Batched standard LayerNorm: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_layernorm_batch(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    const float* xb = x + static_cast<uint64_t>(b) * dim;
    float* ob = out + static_cast<uint64_t>(b) * dim;

    float sum = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) sum += xb[i];
    sum = warp_sum(sum);
    if (lane == 0u) sh_red[wave] = sum;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_red[w];
        sh_red[0] = total / static_cast<float>(dim);
    }
    __syncthreads();
    float mean = sh_red[0];

    float var = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float d = xb[i] - mean;
        var += d * d;
    }
    var = warp_sum(var);
    if (lane == 0u) sh_red[wave] = var;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < (blockDim.x >> 5); ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float inv_std = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        ob[i] = (xb[i] - mean) * inv_std * weight[i] + bias[i];
    }
}

// 22. Batched NORMALIZED_SIGMOID + score-space bias router: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_sigmoid_score_bias_route_batch(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    uint32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t batch,
    uint32_t num_experts,
    uint32_t top_k,
    float routed_scale
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t src_stride = num_experts >> 16;
    uint32_t ne = num_experts & 0xFFFFu;
    uint32_t lb_stride = (src_stride != 0u) ? src_stride : ne;

    const float* lb = router_logits + static_cast<uint64_t>(b) * lb_stride;
    uint32_t* id_out = topk_ids + static_cast<uint64_t>(b) * top_k;
    float* w_out = topk_weights + static_cast<uint64_t>(b) * top_k;

    __shared__ float sh_scores[1024];
    __shared__ float sh_raw[1024];
    __shared__ float sh_bv[8];
    __shared__ uint32_t sh_bi[8];
    __shared__ float sh_picked_w[32];

    for (uint32_t e = tid; e < ne; e += blockDim.x) {
        float s = sigmoidf_f32(lb[e]);
        sh_raw[e] = s;
        sh_scores[e] = s + router_biases[e];
    }
    __syncthreads();

    for (uint32_t k = 0; k < top_k; ++k) {
        float best_v = -INFINITY;
        uint32_t best_i = 0xFFFFFFFFu;
        for (uint32_t e = tid; e < ne; e += blockDim.x) {
            float v = sh_scores[e];
            if (v > best_v || (v == best_v && e < best_i)) {
                best_v = v;
                best_i = e;
            }
        }
        for (int off = WARP / 2; off > 0; off >>= 1) {
            float ov = __shfl_down(best_v, off, WARP);
            uint32_t oi = __shfl_down(best_i, off, WARP);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sh_bv[wave] = best_v;
            sh_bi[wave] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv = -INFINITY;
            uint32_t bi = 0xFFFFFFFFu;
            for (uint32_t w = 0; w < 8u; ++w) {
                if (sh_bv[w] > bv || (sh_bv[w] == bv && sh_bi[w] < bi)) {
                    bv = sh_bv[w];
                    bi = sh_bi[w];
                }
            }
            id_out[k] = bi;
            sh_picked_w[k] = sh_raw[bi];
            sh_scores[bi] = -INFINITY;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        float denom = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) denom += sh_picked_w[k];
        float scale = (denom > 0.0f) ? (routed_scale / denom) : 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) w_out[k] = sh_picked_w[k] * scale;
    }
}

// 23. Batched MoE MXFP4 GEMV across `(top_k, batch)`: Grid (ceil(rows/4), top_k, batch), Block 128.
extern "C" __global__ void nemochonk_moe_mxfp4_matvec_batch(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t slot = blockIdx.y;
    uint32_t b = blockIdx.z;
    if (row >= rows) return;

    uint64_t bslot = static_cast<uint64_t>(b) * top_k + slot;
    uint32_t eid = topk_ids[bslot];
    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint8_t* row_codes =
        all_codes + (static_cast<uint64_t>(eid) * rows + row) * code_row_bytes;
    const uint8_t* row_scales =
        all_scales + (static_cast<uint64_t>(eid) * rows + row) * scale_row_bytes;
    uint32_t per_slot = x_is_per_slot & 1u;
    uint32_t w_rot = x_is_per_slot & 4u;
    const float* x_ptr = per_slot
        ? (x + bslot * cols)
        : (x + static_cast<uint64_t>(b) * cols);

    uint32_t num_blocks = cols >> 5;
    uint32_t b_rot = (w_rot != 0u) ? ((row & 31u) * 2u) : 0u;
    float acc = 0.0f;
    const uint4* codes_v4 = reinterpret_cast<const uint4*>(row_codes);
    const float4* x_v4 = reinterpret_cast<const float4*>(x_ptr);
    for (uint32_t blk = lane; blk < num_blocks; blk += WARP) {
        float sc = e8m0_to_f32(row_scales[blk]);
        uint4 pack = codes_v4[blk];
        uint32_t bx = (b_rot != 0u) ? unrot_idx(blk, b_rot, num_blocks) : blk;
        uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
        float partial = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            uint32_t u = words[w];
            float4 xa = x_v4[bx * 8u + w * 2u];
            float4 xb = x_v4[bx * 8u + w * 2u + 1u];
            partial += e2m1_to_f32(u & 0xFu) * xa.x;
            partial += e2m1_to_f32((u >> 4) & 0xFu) * xa.y;
            partial += e2m1_to_f32((u >> 8) & 0xFu) * xa.z;
            partial += e2m1_to_f32((u >> 12) & 0xFu) * xa.w;
            partial += e2m1_to_f32((u >> 16) & 0xFu) * xb.x;
            partial += e2m1_to_f32((u >> 20) & 0xFu) * xb.y;
            partial += e2m1_to_f32((u >> 24) & 0xFu) * xb.z;
            partial += e2m1_to_f32((u >> 28) & 0xFu) * xb.w;
        }
        acc += partial * sc;
    }

    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[bslot * rows + row] = acc;
    }
}

// 24. Batched MoE BF16 GEMV across `(top_k, batch)`: Grid (ceil(rows/4), top_k, batch), Block 128.
extern "C" __global__ void nemochonk_moe_bf16_matvec_batch(
    const uint16_t* __restrict__ all_weights,
    const uint32_t* __restrict__ topk_ids,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t slot = blockIdx.y;
    uint32_t b = blockIdx.z;
    if (row >= rows) return;

    uint64_t bslot = static_cast<uint64_t>(b) * top_k + slot;
    uint32_t eid = topk_ids[bslot];
    const uint16_t* row_ptr = all_weights + (static_cast<uint64_t>(eid) * rows + row) * cols;
    const float* x_ptr = x_is_per_slot
        ? (x + bslot * cols)
        : (x + static_cast<uint64_t>(b) * cols);

    float acc = 0.0f;
    for (uint32_t k = lane; k < cols; k += WARP) {
        acc += bf16_to_f32(row_ptr[k]) * x_ptr[k];
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[bslot * rows + row] = acc;
    }
}

// 25. Batched MoE weighted reduce + RMSNorm: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_moe_reduce_rmsnorm_batch(
    const float* __restrict__ slot_outs,
    const float* __restrict__ topk_weights,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint16_t* __restrict__ out_bf16,
    uint32_t batch,
    uint32_t top_k,
    uint32_t latent_dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_w[32];
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    const float* wb = topk_weights + static_cast<uint64_t>(b) * top_k;
    const float* sb = slot_outs + static_cast<uint64_t>(b) * top_k * latent_dim;
    float* ob = (out != nullptr) ? (out + static_cast<uint64_t>(b) * latent_dim) : nullptr;
    uint16_t* ob16 = (out_bf16 != nullptr) ? (out_bf16 + static_cast<uint64_t>(b) * latent_dim) : nullptr;

    if (tid < top_k) sh_w[tid] = wb[tid];
    __syncthreads();

    if (latent_dim <= 3u * 256u && blockDim.x == 256u) {
        float regs[3];
        uint32_t cnt = 0u;
        float ss = 0.0f;
        #pragma unroll
        for (uint32_t r = 0u; r < 3u; ++r) {
            uint32_t i = tid + r * 256u;
            if (i < latent_dim) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < top_k; ++k) {
                    acc += sh_w[k] * sb[static_cast<uint64_t>(k) * latent_dim + i];
                }
                regs[r] = acc;
                ss += acc * acc;
                cnt = r + 1u;
            }
        }
        ss = warp_sum(ss);
        if (lane == 0u) sh_red[wave] = ss;
        __syncthreads();
        if (tid == 0u) {
            float total = 0.0f;
            for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
            sh_red[0] = rsqrtf(total / static_cast<float>(latent_dim) + eps);
        }
        __syncthreads();
        float scale = sh_red[0];
        #pragma unroll
        for (uint32_t r = 0u; r < 3u; ++r) {
            if (r < cnt) {
                uint32_t i = tid + r * 256u;
                float v = regs[r] * scale * norm_w[i];
                if (ob != nullptr) ob[i] = v;
                if (ob16 != nullptr) ob16[i] = f32_to_bf16_rne(v);
            }
        }
        return;
    }

    float ss = 0.0f;
    for (uint32_t i = tid; i < latent_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            acc += sh_w[k] * sb[static_cast<uint64_t>(k) * latent_dim + i];
        }
        if (ob != nullptr) ob[i] = acc;
        ss += acc * acc;
    }
    ss = warp_sum(ss);
    if (lane == 0u) sh_red[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(latent_dim) + eps);
    }
    __syncthreads();
    float scale = sh_red[0];
    for (uint32_t i = tid; i < latent_dim; i += blockDim.x) {
        float acc = 0.0f;
        if (ob != nullptr) {
            acc = ob[i];
        } else {
            for (uint32_t k = 0; k < top_k; ++k) {
                acc += sh_w[k] * sb[static_cast<uint64_t>(k) * latent_dim + i];
            }
        }
        float v = acc * scale * norm_w[i];
        if (ob != nullptr) ob[i] = v;
        if (ob16 != nullptr) ob16[i] = f32_to_bf16_rne(v);
    }
}

// 25b. Fused wide_residual_write (optional, when `update != nullptr`) + up to two wide_residual_read
//      + RMSNorm operations (with optional direct FP32 and/or BF16 outputs) in ONE single pass over
//      `streams[batch, num_streams, dim]`!
//      Eliminates 100 separate `wide_read_rmsnorm_batch` passes (~14.3 GB of `streams` DRAM traffic
//      per 4K tokens) and 72 `f32_to_bf16` round-trips across the 72-sublayer backbone.
//      Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_wide_write_read_rmsnorm_batch(
    float* __restrict__ streams,
    const float* __restrict__ update,
    const float* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit_1,
    const float* __restrict__ norm_w_1,
    float* __restrict__ out1_f32,
    uint16_t* __restrict__ out1_bf16,
    const float* __restrict__ read_logit_2,
    const float* __restrict__ norm_w_2,
    float* __restrict__ out2_f32,
    uint16_t* __restrict__ out2_bf16,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_w[16];
    __shared__ float sh_r[16];
    __shared__ float sh_f1[16];
    __shared__ float sh_f2[16];
    __shared__ float sh_warp1[8];
    __shared__ float sh_warp2[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    bool do_write = (update != nullptr);
    bool do_read1 = (read_logit_1 != nullptr);
    bool do_read2 = (read_logit_2 != nullptr);

    if (tid < num_streams) {
        if (do_write) {
            sh_w[tid] = 2.0f * sigmoidf_f32(write_logit[tid]);
            sh_r[tid] = 1.0f - max_forget * sigmoidf_f32(-retention_logit[tid]);
        }
        if (do_read1) sh_f1[tid] = sigmoidf_f32(read_logit_1[tid]);
        if (do_read2) sh_f2[tid] = sigmoidf_f32(read_logit_2[tid]);
    }
    __syncthreads();

    float* sb = streams + static_cast<uint64_t>(b) * num_streams * dim;
    float* o1f = (out1_f32 != nullptr) ? (out1_f32 + static_cast<uint64_t>(b) * dim) : nullptr;
    uint16_t* o1b = (out1_bf16 != nullptr) ? (out1_bf16 + static_cast<uint64_t>(b) * dim) : nullptr;
    float* o2f = (out2_f32 != nullptr) ? (out2_f32 + static_cast<uint64_t>(b) * dim) : nullptr;
    uint16_t* o2b = (out2_bf16 != nullptr) ? (out2_bf16 + static_cast<uint64_t>(b) * dim) : nullptr;

    if ((dim & 3u) == 0u && (dim >> 2) <= 3u * 256u && blockDim.x == 256u) {
        uint32_t dim4 = dim >> 2;
        float4* sb4 = reinterpret_cast<float4*>(sb);
        const float4* u4 = do_write ? (reinterpret_cast<const float4*>(update) + static_cast<uint64_t>(b) * dim4) : nullptr;
        const float4* e4 = (do_write && extra_update != nullptr)
            ? (reinterpret_cast<const float4*>(extra_update) + static_cast<uint64_t>(b) * dim4)
            : nullptr;

        float4 r1[3];
        float4 r2[3];
        float ss1 = 0.0f;
        float ss2 = 0.0f;
        uint32_t cnt = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 3u; ++k) {
            uint32_t i = tid + k * 256u;
            if (i < dim4) {
                float4 uv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (do_write) {
                    uv = u4[i];
                    if (e4 != nullptr) {
                        float4 ev = e4[i];
                        uv.x += ev.x; uv.y += ev.y; uv.z += ev.z; uv.w += ev.w;
                    }
                }
                float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (uint32_t s = 0u; s < num_streams; ++s) {
                    uint64_t off = static_cast<uint64_t>(s) * dim4 + i;
                    float4 cur = sb4[off];
                    if (do_write) {
                        float w = sh_w[s];
                        float r = sh_r[s];
                        cur = make_float4(cur.x * r + uv.x * w, cur.y * r + uv.y * w, cur.z * r + uv.z * w, cur.w * r + uv.w * w);
                        sb4[off] = cur;
                    }
                    if (do_read1) {
                        float f = sh_f1[s];
                        a1.x += f * cur.x; a1.y += f * cur.y; a1.z += f * cur.z; a1.w += f * cur.w;
                    }
                    if (do_read2) {
                        float f = sh_f2[s];
                        a2.x += f * cur.x; a2.y += f * cur.y; a2.z += f * cur.z; a2.w += f * cur.w;
                    }
                }
                r1[k] = a1;
                r2[k] = a2;
                if (do_read1) ss1 += a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
                if (do_read2) ss2 += a2.x * a2.x + a2.y * a2.y + a2.z * a2.z + a2.w * a2.w;
                cnt = k + 1u;
            }
        }
        if (!do_read1 && !do_read2) return;

        if (do_read1) {
            ss1 = warp_sum(ss1);
            if (lane == 0u) sh_warp1[wave] = ss1;
        }
        if (do_read2) {
            ss2 = warp_sum(ss2);
            if (lane == 0u) sh_warp2[wave] = ss2;
        }
        __syncthreads();
        if (tid == 0u) {
            if (do_read1) {
                float t1 = 0.0f;
                for (uint32_t w = 0u; w < 8u; ++w) t1 += sh_warp1[w];
                sh_warp1[0] = rsqrtf(t1 / static_cast<float>(dim) + eps);
            }
            if (do_read2) {
                float t2 = 0.0f;
                for (uint32_t w = 0u; w < 8u; ++w) t2 += sh_warp2[w];
                sh_warp2[0] = rsqrtf(t2 / static_cast<float>(dim) + eps);
            }
        }
        __syncthreads();

        if (do_read1) {
            float sc = sh_warp1[0];
            const float4* nw4 = reinterpret_cast<const float4*>(norm_w_1);
            float4* o1f4 = reinterpret_cast<float4*>(o1f);
            uint2* o1b2 = reinterpret_cast<uint2*>(o1b);
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                if (k < cnt) {
                    uint32_t i = tid + k * 256u;
                    float4 v = r1[k];
                    float4 w = nw4[i];
                    float4 nv = make_float4(v.x * sc * w.x, v.y * sc * w.y, v.z * sc * w.z, v.w * sc * w.w);
                    if (o1f4 != nullptr) o1f4[i] = nv;
                    if (o1b2 != nullptr) o1b2[i] = make_uint2(pack_bf16_pair(nv.x, nv.y), pack_bf16_pair(nv.z, nv.w));
                }
            }
        }
        if (do_read2) {
            float sc = sh_warp2[0];
            const float4* nw4 = reinterpret_cast<const float4*>(norm_w_2);
            float4* o2f4 = reinterpret_cast<float4*>(o2f);
            uint2* o2b2 = reinterpret_cast<uint2*>(o2b);
            #pragma unroll
            for (uint32_t k = 0u; k < 3u; ++k) {
                if (k < cnt) {
                    uint32_t i = tid + k * 256u;
                    float4 v = r2[k];
                    float4 w = nw4[i];
                    float4 nv = make_float4(v.x * sc * w.x, v.y * sc * w.y, v.z * sc * w.z, v.w * sc * w.w);
                    if (o2f4 != nullptr) o2f4[i] = nv;
                    if (o2b2 != nullptr) o2b2[i] = make_uint2(pack_bf16_pair(nv.x, nv.y), pack_bf16_pair(nv.z, nv.w));
                }
            }
        }
        return;
    }

    // General fallback for any `dim`.
    const float* ub = do_write ? (update + static_cast<uint64_t>(b) * dim) : nullptr;
    const float* eb = (do_write && extra_update != nullptr) ? (extra_update + static_cast<uint64_t>(b) * dim) : nullptr;
    float ss1 = 0.0f;
    float ss2 = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float u = do_write ? (ub[i] + (eb != nullptr ? eb[i] : 0.0f)) : 0.0f;
        float a1 = 0.0f;
        float a2 = 0.0f;
        for (uint32_t s = 0u; s < num_streams; ++s) {
            uint64_t off = static_cast<uint64_t>(s) * dim + i;
            float cur = sb[off];
            if (do_write) {
                cur = cur * sh_r[s] + u * sh_w[s];
                sb[off] = cur;
            }
            if (do_read1) a1 += sh_f1[s] * cur;
            if (do_read2) a2 += sh_f2[s] * cur;
        }
        if (do_read1) ss1 += a1 * a1;
        if (do_read2) ss2 += a2 * a2;
    }
    if (!do_read1 && !do_read2) return;
    if (do_read1) {
        ss1 = warp_sum(ss1);
        if (lane == 0u) sh_warp1[wave] = ss1;
    }
    if (do_read2) {
        ss2 = warp_sum(ss2);
        if (lane == 0u) sh_warp2[wave] = ss2;
    }
    __syncthreads();
    if (tid == 0u) {
        if (do_read1) {
            float t1 = 0.0f;
            for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) t1 += sh_warp1[w];
            sh_warp1[0] = rsqrtf(t1 / static_cast<float>(dim) + eps);
        }
        if (do_read2) {
            float t2 = 0.0f;
            for (uint32_t w = 0u; w < (blockDim.x >> 5); ++w) t2 += sh_warp2[w];
            sh_warp2[0] = rsqrtf(t2 / static_cast<float>(dim) + eps);
        }
    }
    __syncthreads();
    float sc1 = do_read1 ? sh_warp1[0] : 0.0f;
    float sc2 = do_read2 ? sh_warp2[0] : 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float a1 = 0.0f;
        float a2 = 0.0f;
        for (uint32_t s = 0u; s < num_streams; ++s) {
            float cur = sb[static_cast<uint64_t>(s) * dim + i];
            if (do_read1) a1 += sh_f1[s] * cur;
            if (do_read2) a2 += sh_f2[s] * cur;
        }
        if (do_read1) {
            float v = a1 * sc1 * norm_w_1[i];
            if (o1f != nullptr) o1f[i] = v;
            if (o1b != nullptr) o1b[i] = f32_to_bf16_rne(v);
        }
        if (do_read2) {
            float v = a2 * sc2 * norm_w_2[i];
            if (o2f != nullptr) o2f[i] = v;
            if (o2b != nullptr) o2b[i] = f32_to_bf16_rne(v);
        }
    }
}

// 26. MTP input fusion: concat `[rmsnorm(emb[token_ids[b]], norm_e), rmsnorm(prev_h[b], norm_h)]`.
//     Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_mtp_fuse_norm(
    const uint16_t* __restrict__ tok_embeddings,
    const uint32_t* __restrict__ token_ids,
    const float* __restrict__ prev_h,
    const float* __restrict__ norm_e,
    const float* __restrict__ norm_h,
    float* __restrict__ concat_out,
    uint32_t batch,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    uint32_t tok = token_ids[b];
    const uint16_t* emb_row = tok_embeddings + static_cast<uint64_t>(tok) * dim;
    const float* hb = prev_h + static_cast<uint64_t>(b) * dim;
    float* out_e = concat_out + static_cast<uint64_t>(b) * (2u * dim);
    float* out_h = out_e + dim;

    float ss_e = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = bf16_to_f32(emb_row[i]);
        out_e[i] = v;
        ss_e += v * v;
    }
    ss_e = warp_sum(ss_e);
    if (lane == 0u) sh_red[wave] = ss_e;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc_e = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_e[i] = out_e[i] * sc_e * norm_e[i];
    }

    float ss_h = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = hb[i];
        ss_h += v * v;
    }
    ss_h = warp_sum(ss_h);
    if (lane == 0u) sh_red[wave] = ss_h;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc_h = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_h[i] = hb[i] * sc_h * norm_h[i];
    }
}

// 27. Batched single-stream RMSNorm: Grid (batch, 1, 1), Block (256, 1, 1).
extern "C" __global__ void nemochonk_rmsnorm_batch(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    const float* xb = x + static_cast<uint64_t>(b) * dim;
    float* ob = out + static_cast<uint64_t>(b) * dim;

    float ss = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = xb[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    if (lane == 0u) sh_red[wave] = ss;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        ob[i] = xb[i] * sc * norm_w[i];
    }
}

// 28. Elementwise residual accumulate: `dst[i] += a[i] + (b ? b[i] : 0)`.
//     Grid: (ceil(n / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_add_inplace(
    float* __restrict__ dst,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = a[i];
    if (b != nullptr) v += b[i];
    dst[i] += v;
}

// ============================================================================
// Vision encoder (Pixtral 30-layer ViT + PatchMerger + Adapter) & Multimodal kernels
// ============================================================================

// 30. In-place 2D complex RoPE for Pixtral ViT Q and K.
//     `q`, `k`: `[n_tok, n_heads * head_dim]`, `cos_sin`: `[n_tok, head_dim / 2]` float2.
//     Grid: (n_tok, n_heads, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_vit_rope_2d(
    float* __restrict__ q,
    float* __restrict__ k,
    const float2* __restrict__ cos_sin,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t head_dim
) {
    uint32_t t = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (t >= n_tok || h >= n_heads) return;
    uint32_t half = head_dim >> 1;
    uint64_t base = (static_cast<uint64_t>(t) * n_heads + h) * head_dim;
    const float2* cs = cos_sin + static_cast<uint64_t>(t) * half;

    for (uint32_t pair = threadIdx.x; pair < half; pair += blockDim.x) {
        float2 f = cs[pair];
        float c = f.x;
        float s = f.y;
        float qr = q[base + 2u * pair];
        float qi = q[base + 2u * pair + 1u];
        q[base + 2u * pair] = qr * c - qi * s;
        q[base + 2u * pair + 1u] = qr * s + qi * c;

        float kr = k[base + 2u * pair];
        float ki = k[base + 2u * pair + 1u];
        k[base + 2u * pair] = kr * c - ki * s;
        k[base + 2u * pair + 1u] = kr * s + ki * c;
    }
}

// 31. Full bidirectional multi-head self-attention for Pixtral ViT (online streaming softmax,
//     zero O(N^2) scratch memory, supports `head_dim <= 256` and arbitrary `n_tok`).
//     Grid: (n_tok, n_heads, 1), Block: (256, 1, 1) (8 Wave32 waves per (query, head)).
extern "C" __global__ void nemochonk_vit_attn(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    uint32_t n_tok,
    uint32_t n_heads,
    uint32_t head_dim
) {
    uint32_t tq = blockIdx.x;
    uint32_t h = blockIdx.y;
    if (tq >= n_tok || h >= n_heads) return;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    constexpr uint32_t NWAVES = 8u;
    uint64_t dv = static_cast<uint64_t>(n_heads) * head_dim;
    float scale = rsqrtf(static_cast<float>(head_dim));

    __shared__ float sh_q[256];
    __shared__ float sh_m[8];
    __shared__ float sh_l[8];
    __shared__ float sh_o[8][256];

    const float* qh = q + static_cast<uint64_t>(tq) * dv + static_cast<uint64_t>(h) * head_dim;
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
        sh_q[i] = qh[i];
    }
    __syncthreads();

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f}; // up to 8*32 = 256 head_dim

    for (uint32_t tk = wave; tk < n_tok; tk += NWAVES) {
        const float* kh = k + static_cast<uint64_t>(tk) * dv + static_cast<uint64_t>(h) * head_dim;
        const float* vh = v + static_cast<uint64_t>(tk) * dv + static_cast<uint64_t>(h) * head_dim;
        float dot = 0.0f;
        for (uint32_t i = lane; i < head_dim; i += WARP) {
            dot += sh_q[i] * kh[i];
        }
        dot = __shfl(warp_sum(dot), 0, WARP) * scale;
        float new_m = fmaxf(m_w, dot);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - new_m);
        float beta = expf(dot - new_m);
        l_w = l_w * alpha + beta;
        m_w = new_m;

        uint32_t slot = 0u;
        for (uint32_t i = lane; i < head_dim; i += WARP) {
            o_reg[slot] = o_reg[slot] * alpha + beta * vh[i];
            slot += 1u;
        }
    }

    if (lane == 0u) {
        sh_m[wave] = m_w;
        sh_l[wave] = l_w;
    }
    {
        uint32_t slot = 0u;
        for (uint32_t i = lane; i < head_dim; i += WARP) {
            sh_o[wave][i] = o_reg[slot];
            slot += 1u;
        }
    }
    __syncthreads();

    // Merge the 8 wave accumulators across `0..head_dim`.
    float global_m = -INFINITY;
    for (uint32_t w = 0; w < NWAVES; ++w) {
        if (sh_m[w] > global_m) global_m = sh_m[w];
    }
    float global_l = 0.0f;
    float w_scales[NWAVES];
    for (uint32_t w = 0; w < NWAVES; ++w) {
        float sc = (sh_m[w] == -INFINITY) ? 0.0f : expf(sh_m[w] - global_m);
        w_scales[w] = sc;
        global_l += sh_l[w] * sc;
    }
    float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    float* oh = out + static_cast<uint64_t>(tq) * dv + static_cast<uint64_t>(h) * head_dim;
    for (uint32_t i = tid; i < head_dim; i += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) {
            acc += sh_o[w][i] * w_scales[w];
        }
        oh[i] = acc * inv_l;
    }
}

// 32. SwiGLU elementwise gate*up: `out[i] = silu(gate[i]) * up[i]`.
extern "C" __global__ void nemochonk_vit_swiglu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = siluf_f32(gate[i]) * up[i];
}

// 33. In-place tanh-approximate GELU (`VisionLanguageAdapter`).
extern "C" __global__ void nemochonk_vit_gelu_tanh(
    float* __restrict__ x,
    uint32_t n
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = x[i];
    x[i] = 0.5f * v * (1.0f + tanhf(0.7978845608f * (v + 0.044715f * v * v * v)));
}

// 34. Pixtral PatchMerger spatial unfold permutation: channel-outer, (dy, dx)-inner.
//     `src`: `[grid_h * grid_w, dv]`, `dst`: `[merged_h * merged_w, dv * merge * merge]`.
//     Grid: (merged_h * merged_w, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_vit_patch_merge(
    const float* __restrict__ src,
    float* __restrict__ dst,
    uint32_t grid_h,
    uint32_t grid_w,
    uint32_t dv,
    uint32_t merge
) {
    uint32_t mw = grid_w / merge;
    uint32_t merged_idx = blockIdx.x;
    uint32_t by = merged_idx / mw;
    uint32_t bx = merged_idx % mw;
    uint32_t m2 = merge * merge;
    uint32_t merged_dim = dv * m2;
    float* out_row = dst + static_cast<uint64_t>(merged_idx) * merged_dim;

    for (uint32_t idx = threadIdx.x; idx < merged_dim; idx += blockDim.x) {
        uint32_t c = idx / m2;
        uint32_t sub = idx % m2;
        uint32_t dy = sub / merge;
        uint32_t dx = sub % merge;
        uint32_t tok_i = (by * merge + dy) * grid_w + (bx * merge + dx);
        out_row[idx] = src[static_cast<uint64_t>(tok_i) * dv + c];
    }
}

// 35. Mixed text + image embedding broadcast across `num_streams` wide-residual streams.
//     If `img_slot_ids[b] != 0xFFFFFFFFu`, reads `img_embeds[slot, i]`; else reads BF16
//     `tok_embeddings[token_ids[b], i]`. Optionally writes flat `[batch, dim]` to `flat_out`.
//     Grid: (ceil(dim / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_embed_mixed_batch(
    const uint16_t* __restrict__ tok_embeddings,
    const uint32_t* __restrict__ token_ids,
    const uint32_t* __restrict__ img_slot_ids,
    const float* __restrict__ img_embeds,
    float* __restrict__ streams,
    float* __restrict__ flat_out,
    uint32_t batch,
    uint32_t num_streams,
    uint32_t dim
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (i >= dim || b >= batch) return;
    uint32_t slot = img_slot_ids[b];
    float v = (slot != 0xFFFFFFFFu)
        ? img_embeds[static_cast<uint64_t>(slot) * dim + i]
        : bf16_to_f32(tok_embeddings[static_cast<uint64_t>(token_ids[b]) * dim + i]);
    float* dst = streams + static_cast<uint64_t>(b) * num_streams * dim;
    for (uint32_t s = 0; s < num_streams; ++s) {
        dst[static_cast<uint64_t>(s) * dim + i] = v;
    }
    if (flat_out != nullptr) {
        flat_out[static_cast<uint64_t>(b) * dim + i] = v;
    }
}

// 36. MTP input fusion from F32 flat embeddings (used during multimodal prefill).
//     Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_mtp_fuse_norm_f32(
    const float* __restrict__ flat_embeds,
    const float* __restrict__ prev_h,
    const float* __restrict__ norm_e,
    const float* __restrict__ norm_h,
    float* __restrict__ concat_out,
    uint32_t batch,
    uint32_t dim,
    float eps
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    __shared__ float sh_red[8];
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;

    const float* eb = flat_embeds + static_cast<uint64_t>(b) * dim;
    const float* hb = prev_h + static_cast<uint64_t>(b) * dim;
    float* out_e = concat_out + static_cast<uint64_t>(b) * (2u * dim);
    float* out_h = out_e + dim;

    float ss_e = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = eb[i];
        ss_e += v * v;
    }
    ss_e = warp_sum(ss_e);
    if (lane == 0u) sh_red[wave] = ss_e;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc_e = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_e[i] = eb[i] * sc_e * norm_e[i];
    }

    float ss_h = 0.0f;
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        float v = hb[i];
        ss_h += v * v;
    }
    ss_h = warp_sum(ss_h);
    if (lane == 0u) sh_red[wave] = ss_h;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (uint32_t w = 0; w < 8u; ++w) total += sh_red[w];
        sh_red[0] = rsqrtf(total / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    float sc_h = sh_red[0];
    for (uint32_t i = tid; i < dim; i += blockDim.x) {
        out_h[i] = hb[i] * sc_h * norm_h[i];
    }
}


// ============================================================================
// Strix Halo (gfx1151) performance kernels: Q8_0 (block-32 INT8 + FP32 scale),
// RDNA 3.5 WMMA BF16/Q8_0 prefill GEMM, register-resident chunked GDP,
// GPU-grouped MXFP4 MoE, and device-side `d_pos` kernels for HIP Graph replay.
// ============================================================================

namespace nemochonk_hip {

typedef short v16bf16 __attribute__((ext_vector_type(16)));
typedef float v8f32 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v16bf16 load_v16bf16_lds(const uint16_t* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4 u0 = q[0];
    uint4 u1 = q[1];
    v16bf16 v;
    uint32_t* dst = reinterpret_cast<uint32_t*>(&v);
    dst[0] = u0.x; dst[1] = u0.y; dst[2] = u0.z; dst[3] = u0.w;
    dst[4] = u1.x; dst[5] = u1.y; dst[6] = u1.z; dst[7] = u1.w;
    return v;
}

__device__ __forceinline__ float sbfe_i8_f32(uint32_t word, uint32_t bit_off) {
    return static_cast<float>(static_cast<int8_t>((word >> bit_off) & 0xFFu));
}

} // namespace nemochonk_hip

// 37. Quantize BF16 `[rows, cols]` (cols % 32 == 0) into Q8_0:
//     `codes[rows, cols]` (int8) + `scales[rows, cols / 32]` (f32).
//     Grid: (rows, ceil((cols / 32) / 8), 1), Block: (256, 1, 1) (1 wave = 1 block of 32).
extern "C" __global__ void nemochonk_quantize_bf16_to_q8(
    const uint16_t* __restrict__ src_bf16,
    int8_t* __restrict__ dst_codes,
    float* __restrict__ dst_scales,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t row = blockIdx.x;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t num_blocks = cols >> 5;
    uint32_t blk = blockIdx.y * 8u + wave;
    if (row >= rows || blk >= num_blocks) return;

    uint64_t idx = static_cast<uint64_t>(row) * cols + static_cast<uint64_t>(blk) * 32u + lane;
    float v = bf16_to_f32(src_bf16[idx]);
    float amax = __shfl(warp_max(fabsf(v)), 0, WARP);
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    if (lane == 0u) {
        dst_scales[static_cast<uint64_t>(row) * num_blocks + blk] = scale;
    }
    int q = static_cast<int>(rintf(v * inv_scale));
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst_codes[idx] = static_cast<int8_t>(q);
}

// 38. Wave32 Q8_0 GEMV (4 waves = 4 rows/workgroup, 2x prefetched contiguous uint4 = 16 int8
//     weights per lane so all 32 lanes read 512 contiguous bytes with full cacheline utilization).
//     Grid: (ceil(rows / 4), 1, 1), Block: (128, 1, 1). Requires `cols % 32 == 0`.
extern "C" __global__ __launch_bounds__(128, 6) void nemochonk_matvec_q8(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;

    uint32_t num_blocks = cols >> 5;
    uint32_t nvec = cols >> 4;
    const uint4* q4 = reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(row) * cols);
    const float* sc_row = scales + static_cast<uint64_t>(row) * num_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    #define DOT_Q8_VEC16(pack_v, sc_v, k_idx) do { \
        uint32_t xb = (k_idx) * 4u; \
        float4 x0 = x4[xb + 0u]; \
        float4 x1 = x4[xb + 1u]; \
        float4 x2 = x4[xb + 2u]; \
        float4 x3 = x4[xb + 3u]; \
        float p = sbfe_i8_f32((pack_v).x, 0) * x0.x + sbfe_i8_f32((pack_v).x, 8) * x0.y \
                + sbfe_i8_f32((pack_v).x, 16) * x0.z + sbfe_i8_f32((pack_v).x, 24) * x0.w \
                + sbfe_i8_f32((pack_v).y, 0) * x1.x + sbfe_i8_f32((pack_v).y, 8) * x1.y \
                + sbfe_i8_f32((pack_v).y, 16) * x1.z + sbfe_i8_f32((pack_v).y, 24) * x1.w \
                + sbfe_i8_f32((pack_v).z, 0) * x2.x + sbfe_i8_f32((pack_v).z, 8) * x2.y \
                + sbfe_i8_f32((pack_v).z, 16) * x2.z + sbfe_i8_f32((pack_v).z, 24) * x2.w \
                + sbfe_i8_f32((pack_v).w, 0) * x3.x + sbfe_i8_f32((pack_v).w, 8) * x3.y \
                + sbfe_i8_f32((pack_v).w, 16) * x3.z + sbfe_i8_f32((pack_v).w, 24) * x3.w; \
        acc = fmaf(p, (sc_v), acc); \
    } while (0)

    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t rot_v = ((apply_clamped_relu2 & 2u) != 0u) ? ((row & 31u) * 4u) : 0u;
    float acc = 0.0f;
    uint32_t k = lane;
    for (; k + WARP < nvec; k += 2u * WARP) {
        uint4 p0 = q4[k];
        float sc0 = sc_row[k >> 1];
        uint4 p1 = q4[k + WARP];
        float sc1 = sc_row[(k + WARP) >> 1];
        uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
        uint32_t kx1 = (rot_v != 0u) ? unrot_idx(k + WARP, rot_v, nvec) : (k + WARP);
        DOT_Q8_VEC16(p0, sc0, kx0);
        DOT_Q8_VEC16(p1, sc1, kx1);
    }
    if (k < nvec) {
        uint4 p0 = q4[k];
        float sc0 = sc_row[k >> 1];
        uint32_t kx0 = (rot_v != 0u) ? unrot_idx(k, rot_v, nvec) : k;
        DOT_Q8_VEC16(p0, sc0, kx0);
    }
    #undef DOT_Q8_VEC16

    acc = warp_sum(acc);
    if (lane == 0u) {
        if (do_relu != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[row] = acc;
    }
}

// 38a. Compile-time specialized single-weight-pass Q8_0 matmul for speculative verification batches
//      (`2 <= batch <= 8` and fallback). Streams each Q8_0 row ONCE for up to 8 tokens with 2x
//      prefetched contiguous uint2 loads (`8` int8 weights/lane = `256` bytes coalesced per wave,
//      matching `matmul_bf16_b8`'s 8-element step and 32B `x` coalescing with zero VGPR spill).
//      Grid: (ceil(rows / 4), ceil(batch / 8), 1), Block: (128, 1, 1). Requires `cols % 32 == 0`.
template <uint32_t NB>
__device__ __forceinline__ void matmul_q8_b8_specialized(
    const uint2* __restrict__ q2,
    const float* __restrict__ sc_row,
    const float4* __restrict__ xbase,
    uint64_t stride4,
    uint32_t nvec,
    uint32_t lane,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t row,
    uint32_t b0,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    float a[NB];
    #pragma unroll
    for (uint32_t bi = 0u; bi < NB; ++bi) a[bi] = 0.0f;

    #define DOT_Q8_B8_STEP(pack_v, sc_v, k2_off) do { \
        float w0 = sbfe_i8_f32((pack_v).x, 0) * (sc_v); \
        float w1 = sbfe_i8_f32((pack_v).x, 8) * (sc_v); \
        float w2 = sbfe_i8_f32((pack_v).x, 16) * (sc_v); \
        float w3 = sbfe_i8_f32((pack_v).x, 24) * (sc_v); \
        float w4 = sbfe_i8_f32((pack_v).y, 0) * (sc_v); \
        float w5 = sbfe_i8_f32((pack_v).y, 8) * (sc_v); \
        float w6 = sbfe_i8_f32((pack_v).y, 16) * (sc_v); \
        float w7 = sbfe_i8_f32((pack_v).y, 24) * (sc_v); \
        _Pragma("unroll") \
        for (uint32_t bi = 0u; bi < NB; ++bi) { \
            const float4* xp = xbase + bi * stride4; \
            float4 xa = xp[(k2_off)]; \
            float4 xb = xp[(k2_off) + 1u]; \
            a[bi] += w0 * xa.x + w1 * xa.y + w2 * xa.z + w3 * xa.w \
                   + w4 * xb.x + w5 * xb.y + w6 * xb.z + w7 * xb.w; \
        } \
    } while (0)

    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t rot_v = ((apply_clamped_relu2 & 2u) != 0u) ? ((row & 31u) * 8u) : 0u;
    if (rot_v == 0u) {
        uint32_t k = lane;
        for (; k + WARP < nvec; k += 2u * WARP) {
            uint2 p0 = q2[k];
            float sc0 = sc_row[k >> 2];
            uint2 p1 = q2[k + WARP];
            float sc1 = sc_row[(k + WARP) >> 2];
            DOT_Q8_B8_STEP(p0, sc0, static_cast<uint64_t>(k) * 2u);
            DOT_Q8_B8_STEP(p1, sc1, static_cast<uint64_t>(k + WARP) * 2u);
        }
        if (k < nvec) {
            uint2 p0 = q2[k];
            float sc0 = sc_row[k >> 2];
            DOT_Q8_B8_STEP(p0, sc0, static_cast<uint64_t>(k) * 2u);
        }
    } else {
        uint32_t k = lane;
        for (; k + WARP < nvec; k += 2u * WARP) {
            uint2 p0 = q2[k];
            float sc0 = sc_row[k >> 2];
            uint2 p1 = q2[k + WARP];
            float sc1 = sc_row[(k + WARP) >> 2];
            uint32_t kx0 = unrot_idx(k, rot_v, nvec);
            uint32_t kx1 = unrot_idx(k + WARP, rot_v, nvec);
            DOT_Q8_B8_STEP(p0, sc0, static_cast<uint64_t>(kx0) * 2u);
            DOT_Q8_B8_STEP(p1, sc1, static_cast<uint64_t>(kx1) * 2u);
        }
        if (k < nvec) {
            uint2 p0 = q2[k];
            float sc0 = sc_row[k >> 2];
            uint32_t kx0 = unrot_idx(k, rot_v, nvec);
            DOT_Q8_B8_STEP(p0, sc0, static_cast<uint64_t>(kx0) * 2u);
        }
    }
    #undef DOT_Q8_B8_STEP

    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;
    #pragma unroll
    for (uint32_t bi = 0u; bi < NB; ++bi) {
        float v = warp_sum(a[bi]);
        if (lane == 0u) {
            if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(b0 + bi) * rows + row] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_matmul_q8_b8(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t b0 = blockIdx.y * 8u;
    if (row >= rows || b0 >= batch) return;
    uint32_t nb = (batch - b0 < 8u) ? (batch - b0) : 8u;

    uint32_t num_blocks = cols >> 5;
    uint32_t nvec = cols >> 3;
    const uint2* q2 = reinterpret_cast<const uint2*>(codes + static_cast<uint64_t>(row) * cols);
    const float* sc_row = scales + static_cast<uint64_t>(row) * num_blocks;
    const float4* xbase = reinterpret_cast<const float4*>(x + static_cast<uint64_t>(b0) * cols);
    uint64_t stride4 = cols >> 2;

    switch (nb) {
        case 1u: matmul_q8_b8_specialized<1u>(q2, sc_row, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); break;
        case 2u: matmul_q8_b8_specialized<2u>(q2, sc_row, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); break;
        case 3u: matmul_q8_b8_specialized<3u>(q2, sc_row, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); break;
        case 4u: matmul_q8_b8_specialized<4u>(q2, sc_row, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); break;
        case 5u: matmul_q8_b8_specialized<5u>(q2, sc_row, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); break;
        case 6u: matmul_q8_b8_specialized<6u>(q2, sc_row, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); break;
        case 7u: matmul_q8_b8_specialized<7u>(q2, sc_row, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); break;
        default: matmul_q8_b8_specialized<8u>(q2, sc_row, xbase, stride4, nvec, lane, out, rows, row, b0, apply_clamped_relu2, clamp_scale); break;
    }
}

// 38b. Draft-only symmetric per-32-block Q4_0 quantizer (BF16 -> packed 4-bit codes + BF16 scales).
//      Used strictly for speculative MTP drafting (`lm_head_q4`), cutting draft head DRAM by ~1.89x
//      vs Q8_0 (`226 MB` vs `428 MB`) and saving ~202 MB unified memory with zero target quality loss.
//      Grid: (rows, ceil((cols / 32) / 8), 1), Block: (256, 1, 1) (1 wave = 1 block of 32).
extern "C" __global__ void nemochonk_quantize_bf16_to_q4(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_codes,
    uint16_t* __restrict__ dst_scales,
    uint32_t rows,
    uint32_t cols
) {
    uint32_t row = blockIdx.x;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t num_blocks = cols >> 5;
    uint32_t blk = blockIdx.y * 8u + wave;
    if (row >= rows || blk >= num_blocks) return;

    uint64_t idx = static_cast<uint64_t>(row) * cols + static_cast<uint64_t>(blk) * 32u + lane;
    float v = bf16_to_f32(src_bf16[idx]);
    float amax = __shfl(warp_max(fabsf(v)), 0, WARP);
    uint16_t sc_bf16 = f32_to_bf16_rne((amax > 0.0f) ? (amax / 7.0f) : 0.0f);
    float sc = bf16_to_f32(sc_bf16);
    float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (lane == 0u) {
        dst_scales[static_cast<uint64_t>(row) * num_blocks + blk] = sc_bf16;
    }
    int q = static_cast<int>(rintf(v * inv_sc));
    if (q > 7) q = 7;
    if (q < -8) q = -8;
    uint32_t uq = static_cast<uint32_t>(q + 8);
    uint32_t hi = __shfl_xor(uq, 1, WARP);
    if ((lane & 1u) == 0u) {
        uint64_t dst_off = static_cast<uint64_t>(row) * (cols >> 1) + static_cast<uint64_t>(blk) * 16u + (lane >> 1);
        dst_codes[dst_off] = static_cast<uint8_t>((uq & 0xFu) | ((hi & 0xFu) << 4));
    }
}

// 38c. Wave32 Q4_0 GEMV (4 waves = 4 rows/WG, 2x prefetched coalesced uint4 = 32 Q4 weights/block,
//      factored zero-point `- 8 * sum(x)` to eliminate 32 subtracts per block).
//      Grid: (ceil(rows / 4), 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 6) void nemochonk_matvec_q4(
    const uint8_t* __restrict__ codes,
    const uint16_t* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;

    uint32_t num_blocks = cols >> 5;
    const uint4* q4 = reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(row) * (cols >> 1));
    const uint16_t* sc_row = scales + static_cast<uint64_t>(row) * num_blocks;
    const float4* x4 = reinterpret_cast<const float4*>(x);

    #define Q4_WORD_DOT(word_v, xa, xb, dot_acc, sx_acc) do { \
        (sx_acc) += (xa).x + (xa).y + (xa).z + (xa).w + (xb).x + (xb).y + (xb).z + (xb).w; \
        (dot_acc) += static_cast<float>((word_v) & 0xFu) * (xa).x \
                   + static_cast<float>(((word_v) >> 4) & 0xFu) * (xa).y \
                   + static_cast<float>(((word_v) >> 8) & 0xFu) * (xa).z \
                   + static_cast<float>(((word_v) >> 12) & 0xFu) * (xa).w \
                   + static_cast<float>(((word_v) >> 16) & 0xFu) * (xb).x \
                   + static_cast<float>(((word_v) >> 20) & 0xFu) * (xb).y \
                   + static_cast<float>(((word_v) >> 24) & 0xFu) * (xb).z \
                   + static_cast<float>(((word_v) >> 28) & 0xFu) * (xb).w; \
    } while (0)

    #define Q4_BLK_ACCUM(pack_v, sc_v, blk_idx) do { \
        uint32_t xb = (blk_idx) * 8u; \
        float p = 0.0f; \
        float sx = 0.0f; \
        Q4_WORD_DOT((pack_v).x, x4[xb + 0u], x4[xb + 1u], p, sx); \
        Q4_WORD_DOT((pack_v).y, x4[xb + 2u], x4[xb + 3u], p, sx); \
        Q4_WORD_DOT((pack_v).z, x4[xb + 4u], x4[xb + 5u], p, sx); \
        Q4_WORD_DOT((pack_v).w, x4[xb + 6u], x4[xb + 7u], p, sx); \
        acc += (p - 8.0f * sx) * (sc_v); \
    } while (0)

    float acc = 0.0f;
    uint32_t b = lane;
    for (; b + WARP < num_blocks; b += 2u * WARP) {
        uint4 p0 = q4[b];
        float s0 = bf16_to_f32(sc_row[b]);
        uint4 p1 = q4[b + WARP];
        float s1 = bf16_to_f32(sc_row[b + WARP]);
        Q4_BLK_ACCUM(p0, s0, b);
        Q4_BLK_ACCUM(p1, s1, b + WARP);
    }
    if (b < num_blocks) {
        uint4 p0 = q4[b];
        float s0 = bf16_to_f32(sc_row[b]);
        Q4_BLK_ACCUM(p0, s0, b);
    }

    #undef Q4_BLK_ACCUM
    #undef Q4_WORD_DOT

    acc = warp_sum(acc);
    if (lane == 0u) {
        if (apply_clamped_relu2 != 0u) {
            acc = clamped_relu2_f32(acc, clamp_scale, 1.0f / clamp_scale);
        }
        out[row] = acc;
    }
}

// 39. Batched Wave32 Q8_0 matmul (`BT = 16`, specialized `nb = 2, 3, 4, 8, 16`).
//     Grid: (ceil(rows / 4), ceil(batch / 16), 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_matmul_q8(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    uint32_t b0 = blockIdx.y * 16u;
    if (row >= rows || b0 >= batch) return;
    uint32_t nb = (batch - b0 < 16u) ? (batch - b0) : 16u;

    uint32_t num_blocks = cols >> 5;
    const uint4* q4 = reinterpret_cast<const uint4*>(codes + static_cast<uint64_t>(row) * cols);
    const float* sc_row = scales + static_cast<uint64_t>(row) * num_blocks;
    const float4* x_base = reinterpret_cast<const float4*>(x + static_cast<uint64_t>(b0) * cols);
    uint64_t stride4 = static_cast<uint64_t>(cols >> 2);

    float acc[16];
    #pragma unroll
    for (uint32_t j = 0; j < 16u; ++j) acc[j] = 0.0f;

    #define LOAD_Q32() \
        float sc = sc_row[b]; \
        uint4 p0 = q4[b * 2u]; \
        uint4 p1 = q4[b * 2u + 1u]; \
        float f00 = sbfe_i8_f32(p0.x, 0) * sc, f01 = sbfe_i8_f32(p0.x, 8) * sc, \
              f02 = sbfe_i8_f32(p0.x, 16) * sc, f03 = sbfe_i8_f32(p0.x, 24) * sc; \
        float f04 = sbfe_i8_f32(p0.y, 0) * sc, f05 = sbfe_i8_f32(p0.y, 8) * sc, \
              f06 = sbfe_i8_f32(p0.y, 16) * sc, f07 = sbfe_i8_f32(p0.y, 24) * sc; \
        float f08 = sbfe_i8_f32(p0.z, 0) * sc, f09 = sbfe_i8_f32(p0.z, 8) * sc, \
              f10 = sbfe_i8_f32(p0.z, 16) * sc, f11 = sbfe_i8_f32(p0.z, 24) * sc; \
        float f12 = sbfe_i8_f32(p0.w, 0) * sc, f13 = sbfe_i8_f32(p0.w, 8) * sc, \
              f14 = sbfe_i8_f32(p0.w, 16) * sc, f15 = sbfe_i8_f32(p0.w, 24) * sc; \
        float f16 = sbfe_i8_f32(p1.x, 0) * sc, f17 = sbfe_i8_f32(p1.x, 8) * sc, \
              f18 = sbfe_i8_f32(p1.x, 16) * sc, f19 = sbfe_i8_f32(p1.x, 24) * sc; \
        float f20 = sbfe_i8_f32(p1.y, 0) * sc, f21 = sbfe_i8_f32(p1.y, 8) * sc, \
              f22 = sbfe_i8_f32(p1.y, 16) * sc, f23 = sbfe_i8_f32(p1.y, 24) * sc; \
        float f24 = sbfe_i8_f32(p1.z, 0) * sc, f25 = sbfe_i8_f32(p1.z, 8) * sc, \
              f26 = sbfe_i8_f32(p1.z, 16) * sc, f27 = sbfe_i8_f32(p1.z, 24) * sc; \
        float f28 = sbfe_i8_f32(p1.w, 0) * sc, f29 = sbfe_i8_f32(p1.w, 8) * sc, \
              f30 = sbfe_i8_f32(p1.w, 16) * sc, f31 = sbfe_i8_f32(p1.w, 24) * sc; \
        uint64_t xb = static_cast<uint64_t>(b) * 8u

    #define DOT_Q32(idx) do { \
        const float4* xr = x_base + static_cast<uint64_t>(idx) * stride4 + xb; \
        float4 x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3]; \
        float4 x4v = xr[4], x5 = xr[5], x6 = xr[6], x7 = xr[7]; \
        acc[idx] += f00 * x0.x + f01 * x0.y + f02 * x0.z + f03 * x0.w \
                  + f04 * x1.x + f05 * x1.y + f06 * x1.z + f07 * x1.w \
                  + f08 * x2.x + f09 * x2.y + f10 * x2.z + f11 * x2.w \
                  + f12 * x3.x + f13 * x3.y + f14 * x3.z + f15 * x3.w \
                  + f16 * x4v.x + f17 * x4v.y + f18 * x4v.z + f19 * x4v.w \
                  + f20 * x5.x + f21 * x5.y + f22 * x5.z + f23 * x5.w \
                  + f24 * x6.x + f25 * x6.y + f26 * x6.z + f27 * x6.w \
                  + f28 * x7.x + f29 * x7.y + f30 * x7.z + f31 * x7.w; \
    } while (0)

    if (nb == 4u) {
        for (uint32_t b = lane; b < num_blocks; b += WARP) {
            LOAD_Q32();
            DOT_Q32(0); DOT_Q32(1); DOT_Q32(2); DOT_Q32(3);
        }
    } else if (nb == 3u) {
        for (uint32_t b = lane; b < num_blocks; b += WARP) {
            LOAD_Q32();
            DOT_Q32(0); DOT_Q32(1); DOT_Q32(2);
        }
    } else if (nb == 2u) {
        for (uint32_t b = lane; b < num_blocks; b += WARP) {
            LOAD_Q32();
            DOT_Q32(0); DOT_Q32(1);
        }
    } else {
        for (uint32_t b = lane; b < num_blocks; b += WARP) {
            LOAD_Q32();
            for (uint32_t j = 0; j < nb; ++j) { DOT_Q32(j); }
        }
    }
    #undef DOT_Q32
    #undef LOAD_Q32

    float inv_clamp = apply_clamped_relu2 ? (1.0f / clamp_scale) : 0.0f;
    for (uint32_t j = 0; j < nb; ++j) {
        float v = warp_sum(acc[j]);
        if (lane == 0u) {
            if (apply_clamped_relu2 != 0u) {
                v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
            }
            out[static_cast<uint64_t>(b0 + j) * rows + row] = v;
        }
    }
}

// 40. RDNA 3.5 (gfx1151) WMMA BF16->FP32 tiled GEMM (`BM=128, BN=64, BK=64`, 8 Wave32 waves
//     in a 4x2 wave grid, each wave computing 32x32 = 4 WMMA tiles):
//     - Reads pre-cast BF16 `x_bf16[batch, cols]` directly (2x lower activation bandwidth, zero
//       per-block FP32->BF16 conversion ALU!).
//     - L2/MALL-friendly grid `(ceil(batch / 128), ceil(rows / 64), 1)` keeps active weight rows
//       hot in L2 across all batch tiles instead of re-reading weights `ceil(batch / 128)` times!
//     Grid: (ceil(batch / 128), ceil(rows / 64), 1), Block: (256, 1, 1). Requires `cols % 64 == 0`.
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_matmul_bf16_wmma(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1; // 0..3 (each covers 32 M rows = 2 WMMA 16-row strips)
    uint32_t wave_n = wave & 1u; // 0..1 (each covers 32 N rows = 2 WMMA 16-row strips)
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;

    uint32_t num_m = (batch + 127u) >> 7;
    uint32_t num_n = (rows + 63u) >> 6;
    // Group 4 M-tiles (512 tokens) together while sweeping N so activations stay hot in L2/MALL.
    constexpr uint32_t GROUP_M = 4u;
    uint32_t pid = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t tiles_per_group = GROUP_M * num_n;
    uint32_t grp = pid / tiles_per_group;
    uint32_t first_m = grp * GROUP_M;
    uint32_t cur_gm = (first_m + GROUP_M <= num_m) ? GROUP_M : (num_m - first_m);
    uint32_t rem = pid - grp * tiles_per_group;
    uint32_t b0 = (first_m + (rem % cur_gm)) * 128u;
    uint32_t r0 = (rem / cur_gm) * 64u;

    // 72 uint16s = 144 bytes per row: 16-byte aligned for `ds_write_b128` / `ds_read_b128`.
    // Total LDS = 18.4 KB + 9.2 KB = 27.6 KB (fits 2 workgroups/CU = 16 waves/CU!).
    __shared__ uint16_t sh_a[128][72];
    __shared__ uint16_t sh_b[64][72];

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc11 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;         // 0..31
    uint32_t a_k = (tid & 7u) * 8u;  // 0, 8, 16, 24, 32, 40, 48, 56
    uint32_t wm0 = wave_m * 32u;
    uint32_t wn0 = wave_n * 32u;

    // Software-pipelined K-loop: load `k0 = 0` into registers -> LDS, then overlap `k0 + 64`
    // global `uint4` loads (`pa[4], pb[2]`) with the 16 WMMA instructions of `k0`.
    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t w_rot = apply_clamped_relu2 & 2u;
    uint32_t x_rot = apply_clamped_relu2 & 4u;
    uint4 pa[4];
    uint4 pb[2];
    auto prefetch_tile = [&](uint32_t kb) {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            uint32_t mm = i * 32u + a_m;
            if (b0 + mm < batch) {
                uint32_t kb_x = (x_rot != 0u) ? rot_idx(kb, ((b0 + mm) & 31u) << 6, cols) : kb;
                pa[i] = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<uint64_t>(b0 + mm) * cols + kb_x + a_k);
            } else {
                pa[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            uint32_t rn = i * 32u + a_m;
            if (r0 + rn < rows) {
                uint32_t kb_w = (w_rot != 0u) ? rot_idx(kb, ((r0 + rn) & 31u) << 6, cols) : kb;
                pb[i] = *reinterpret_cast<const uint4*>(weight + static_cast<uint64_t>(r0 + rn) * cols + kb_w + a_k);
            } else {
                pb[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_tile_lds = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            *reinterpret_cast<uint4*>(&sh_a[i * 32u + a_m][a_k]) = pa[i];
        }
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            *reinterpret_cast<uint4*>(&sh_b[i * 32u + a_m][a_k]) = pb[i];
        }
    };

    prefetch_tile(0u);
    store_tile_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) {
            prefetch_tile(k0 + 64u);
        }

        #pragma unroll 1
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
            v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
            v16bf16 va0 = load_v16bf16_lds(&sh_a[wm0 + 0u + r_lane][ks]);
            vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
            vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
            v16bf16 va1 = load_v16bf16_lds(&sh_a[wm0 + 16u + r_lane][ks]);
            vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
            vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
        }

        if (k0 + 64u < cols) {
            __syncthreads();
            store_tile_lds();
            __syncthreads();
        }
    }

    uint32_t out_r0 = r0 + wave_n * 32u + r_lane;
    uint32_t out_r1 = out_r0 + 16u;
    uint32_t bm0 = b0 + wave_m * 32u;
    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;

    #define STORE_PAIR(m_idx, v_lo, v_hi) do { \
        if ((m_idx) < batch) { \
            if (out_r0 < rows) { \
                float v = (v_lo); \
                if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); \
                out[static_cast<uint64_t>(m_idx) * rows + out_r0] = v; \
            } \
            if (out_r1 < rows) { \
                float v = (v_hi); \
                if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); \
                out[static_cast<uint64_t>(m_idx) * rows + out_r1] = v; \
            } \
        } \
    } while (0)

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t m0 = bm0 + i * 2u + half;
        STORE_PAIR(m0,       vc00[i], vc01[i]);
        STORE_PAIR(m0 + 16u, vc10[i], vc11[i]);
    }
    #undef STORE_PAIR
}

// 40b. RDNA 3.5 (gfx1151) high-throughput WMMA BF16->FP32 tiled GEMM (`BM=128, BN=128, BK=64`,
//      4x2 wave grid, each wave computing 32x64 = 8 WMMA tiles, 4-wide M-group L2/MALL swizzle):
//      - Halves activation passes and boosts arithmetic intensity 1.5x over `BM=128, BN=64, BK=64`,
//        sustaining ~38-41 TFLOPS at `batch = 4096` across FFN, GDP, and DSA projections.
//      Grid: (ceil(batch / 128), ceil(rows / 128), 1), Block: (256, 1, 1). Requires `cols % 64 == 0`.
extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_matmul_bf16_wmma_128(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ x_bf16,
    void* __restrict__ out_raw,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale,
    uint32_t out_is_bf16
) {
    uint32_t num_m = (batch + 127u) >> 7;
    uint32_t num_n = (rows + 127u) >> 7;
    constexpr uint32_t GROUP_M = 4u;
    uint32_t pid = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t tiles_per_group = GROUP_M * num_n;
    uint32_t grp = pid / tiles_per_group;
    uint32_t first_m = grp * GROUP_M;
    uint32_t cur_gm = (first_m + GROUP_M <= num_m) ? GROUP_M : (num_m - first_m);
    uint32_t rem = pid - grp * tiles_per_group;
    uint32_t b0 = (first_m + (rem % cur_gm)) * 128u;
    uint32_t r0 = (rem / cur_gm) * 128u;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1; // 0..3 (32 M rows each -> 128 total)
    uint32_t wave_n = wave & 1u; // 0..1 (64 N rows each -> 128 total)
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;

    // 72 uint16s = 144 bytes/row (16-byte aligned for ds_write_b128/ds_read_b128): 36.9 KB LDS.
    __shared__ uint16_t sh_a[128][72];
    __shared__ uint16_t sh_b[128][72];

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc02 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc03 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc11 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc12 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc13 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;         // 0..31
    uint32_t a_k = (tid & 7u) * 8u;  // 0, 8, ..., 56
    uint32_t wm0 = wave_m * 32u;
    uint32_t wn0 = wave_n * 64u;

    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t w_rot = apply_clamped_relu2 & 2u;
    uint32_t x_rot = apply_clamped_relu2 & 4u;
    uint4 pa[4];
    uint4 pb[4];
    auto prefetch_tile = [&](uint32_t kb) {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            uint32_t mm = i * 32u + a_m;
            if (b0 + mm < batch) {
                uint32_t kb_x = (x_rot != 0u) ? rot_idx(kb, ((b0 + mm) & 31u) << 6, cols) : kb;
                pa[i] = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<uint64_t>(b0 + mm) * cols + kb_x + a_k);
            } else {
                pa[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            uint32_t rn = i * 32u + a_m;
            if (r0 + rn < rows) {
                uint32_t kb_w = (w_rot != 0u) ? rot_idx(kb, ((r0 + rn) & 31u) << 6, cols) : kb;
                pb[i] = *reinterpret_cast<const uint4*>(weight + static_cast<uint64_t>(r0 + rn) * cols + kb_w + a_k);
            } else {
                pb[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_tile_lds = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            *reinterpret_cast<uint4*>(&sh_a[i * 32u + a_m][a_k]) = pa[i];
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            *reinterpret_cast<uint4*>(&sh_b[i * 32u + a_m][a_k]) = pb[i];
        }
    };

    prefetch_tile(0u);
    store_tile_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) {
            prefetch_tile(k0 + 64u);
        }

        #pragma unroll 1
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            v16bf16 va0 = load_v16bf16_lds(&sh_a[wm0 + 0u + r_lane][ks]);
            v16bf16 va1 = load_v16bf16_lds(&sh_a[wm0 + 16u + r_lane][ks]);
            v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
            vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
            vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
            v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
            vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
            vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
            v16bf16 vb2 = load_v16bf16_lds(&sh_b[wn0 + 32u + r_lane][ks]);
            vc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb2, vc02);
            vc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb2, vc12);
            v16bf16 vb3 = load_v16bf16_lds(&sh_b[wn0 + 48u + r_lane][ks]);
            vc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb3, vc03);
            vc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb3, vc13);
        }

        if (k0 + 64u < cols) {
            __syncthreads();
            store_tile_lds();
            __syncthreads();
        }
    }

    uint32_t out_r0 = r0 + wn0 + r_lane;
    uint32_t bm0 = b0 + wm0;
    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;

    if (out_is_bf16 != 0u) {
        uint16_t* out_bf16 = reinterpret_cast<uint16_t*>(out_raw);
        uint32_t out_rot = (out_is_bf16 == 2u) ? 1u : 0u;
        #define STORE_QUAD_BF16(m_idx, v0, v1, v2, v3) do { \
            if ((m_idx) < batch) { \
                uint64_t row_base = static_cast<uint64_t>(m_idx) * rows; \
                uint32_t rshift = out_rot ? (((m_idx) & 31u) << 6) : 0u; \
                if (out_r0 < rows) { float v = (v0); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[row_base + (rshift ? rot_idx(out_r0, rshift, rows) : out_r0)] = f32_to_bf16_rne(v); } \
                if (out_r0 + 16u < rows) { float v = (v1); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[row_base + (rshift ? rot_idx(out_r0 + 16u, rshift, rows) : (out_r0 + 16u))] = f32_to_bf16_rne(v); } \
                if (out_r0 + 32u < rows) { float v = (v2); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[row_base + (rshift ? rot_idx(out_r0 + 32u, rshift, rows) : (out_r0 + 32u))] = f32_to_bf16_rne(v); } \
                if (out_r0 + 48u < rows) { float v = (v3); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[row_base + (rshift ? rot_idx(out_r0 + 48u, rshift, rows) : (out_r0 + 48u))] = f32_to_bf16_rne(v); } \
            } \
        } while (0)

        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = bm0 + i * 2u + half;
            STORE_QUAD_BF16(m0,       vc00[i], vc01[i], vc02[i], vc03[i]);
            STORE_QUAD_BF16(m0 + 16u, vc10[i], vc11[i], vc12[i], vc13[i]);
        }
        #undef STORE_QUAD_BF16
    } else {
        float* out = reinterpret_cast<float*>(out_raw);
        #define STORE_QUAD(m_idx, v0, v1, v2, v3) do { \
            if ((m_idx) < batch) { \
                uint64_t row_base = static_cast<uint64_t>(m_idx) * rows; \
                if (out_r0 < rows) { \
                    float v = (v0); \
                    if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); \
                    out[row_base + out_r0] = v; \
                } \
                if (out_r0 + 16u < rows) { \
                    float v = (v1); \
                    if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); \
                    out[row_base + out_r0 + 16u] = v; \
                } \
                if (out_r0 + 32u < rows) { \
                    float v = (v2); \
                    if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); \
                    out[row_base + out_r0 + 32u] = v; \
                } \
                if (out_r0 + 48u < rows) { \
                    float v = (v3); \
                    if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); \
                    out[row_base + out_r0 + 48u] = v; \
                } \
            } \
        } while (0)

        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = bm0 + i * 2u + half;
            STORE_QUAD(m0,       vc00[i], vc01[i], vc02[i], vc03[i]);
            STORE_QUAD(m0 + 16u, vc10[i], vc11[i], vc12[i], vc13[i]);
        }
        #undef STORE_QUAD
    }
}

// 40c. RDNA 3.5 (gfx1151) high-throughput WMMA Q8_0->BF16->FP32 tiled GEMM (`BM=128, BN=128, BK=64`,
//      4x2 wave grid, 4-wide M-group L2/MALL swizzle):
//      - Halves global weight traffic by reading `uint2` (8 int8 weights) + 1 shared block-32 scale
//        per thread and dequantizing directly into BF16 LDS tiles for `v_wmma_f32_16x16x16_bf16`.
//      - Supports fused BF16 epilogue (`out_is_bf16`) and clamped squared-ReLU activation.
//      Grid: (ceil(batch / 128), ceil(rows / 128), 1), Block: (256, 1, 1). Requires `cols % 64 == 0`.
extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_matmul_q8_wmma_128(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const uint16_t* __restrict__ x_bf16,
    void* __restrict__ out_raw,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale,
    uint32_t out_is_bf16
) {
    uint32_t num_m = (batch + 127u) >> 7;
    uint32_t num_n = (rows + 127u) >> 7;
    constexpr uint32_t GROUP_M = 4u;
    uint32_t pid = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t tiles_per_group = GROUP_M * num_n;
    uint32_t grp = pid / tiles_per_group;
    uint32_t first_m = grp * GROUP_M;
    uint32_t cur_gm = (first_m + GROUP_M <= num_m) ? GROUP_M : (num_m - first_m);
    uint32_t rem = pid - grp * tiles_per_group;
    uint32_t b0 = (first_m + (rem % cur_gm)) * 128u;
    uint32_t r0 = (rem / cur_gm) * 128u;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1;
    uint32_t wave_n = wave & 1u;
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;

    __shared__ uint16_t sh_a[128][72];
    __shared__ uint16_t sh_b[128][72];

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc02 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc03 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc11 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc12 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc13 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;         // 0..31
    uint32_t a_k = (tid & 7u) * 8u;  // 0, 8, ..., 56
    uint32_t wm0 = wave_m * 32u;
    uint32_t wn0 = wave_n * 64u;
    uint32_t num_blocks = cols >> 5;

    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t w_rot = apply_clamped_relu2 & 2u;
    uint32_t x_rot = apply_clamped_relu2 & 4u;
    uint4 pa[4];
    uint2 pb_q[4];
    float pb_sc[4];
    uint4 pb_bf16[4];
    auto prefetch_tile = [&](uint32_t kb) {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            uint32_t mm = i * 32u + a_m;
            if (b0 + mm < batch) {
                uint32_t kb_x = (x_rot != 0u) ? rot_idx(kb, ((b0 + mm) & 31u) << 6, cols) : kb;
                pa[i] = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<uint64_t>(b0 + mm) * cols + kb_x + a_k);
            } else {
                pa[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            uint32_t rn = i * 32u + a_m;
            if (r0 + rn < rows) {
                uint64_t row_idx = static_cast<uint64_t>(r0 + rn);
                uint32_t kb_w = (w_rot != 0u) ? rot_idx(kb, ((r0 + rn) & 31u) << 6, cols) : kb;
                uint32_t blk = (kb_w + a_k) >> 5;
                pb_q[i] = *reinterpret_cast<const uint2*>(codes + row_idx * cols + kb_w + a_k);
                pb_sc[i] = scales[row_idx * num_blocks + blk];
            } else {
                pb_q[i] = make_uint2(0u, 0u);
                pb_sc[i] = 0.0f;
            }
        }
    };
    auto dequant_pair = [](float f0, float f1) -> uint32_t {
        uint32_t u0 = __float_as_uint(f0) + 0x7FFFu;
        uint32_t u1 = __float_as_uint(f1) + 0x7FFFu;
        return __builtin_amdgcn_perm(u1, u0, 0x07060302u);
    };
    auto dequant_tile = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            float sc = pb_sc[i];
            uint32_t u0 = pb_q[i].x;
            uint32_t u1 = pb_q[i].y;
            uint32_t b01 = dequant_pair(sbfe_i8_f32(u0, 0) * sc, sbfe_i8_f32(u0, 8) * sc);
            uint32_t b23 = dequant_pair(sbfe_i8_f32(u0, 16) * sc, sbfe_i8_f32(u0, 24) * sc);
            uint32_t b45 = dequant_pair(sbfe_i8_f32(u1, 0) * sc, sbfe_i8_f32(u1, 8) * sc);
            uint32_t b67 = dequant_pair(sbfe_i8_f32(u1, 16) * sc, sbfe_i8_f32(u1, 24) * sc);
            pb_bf16[i] = make_uint4(b01, b23, b45, b67);
        }
    };
    auto store_tile_lds = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            *reinterpret_cast<uint4*>(&sh_a[i * 32u + a_m][a_k]) = pa[i];
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            *reinterpret_cast<uint4*>(&sh_b[i * 32u + a_m][a_k]) = pb_bf16[i];
        }
    };

    prefetch_tile(0u);
    dequant_tile();
    store_tile_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) {
            prefetch_tile(k0 + 64u);
        }

        #pragma unroll 1
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            v16bf16 va0 = load_v16bf16_lds(&sh_a[wm0 + 0u + r_lane][ks]);
            v16bf16 va1 = load_v16bf16_lds(&sh_a[wm0 + 16u + r_lane][ks]);
            v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
            vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
            vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
            v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
            vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
            vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
            v16bf16 vb2 = load_v16bf16_lds(&sh_b[wn0 + 32u + r_lane][ks]);
            vc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb2, vc02);
            vc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb2, vc12);
            v16bf16 vb3 = load_v16bf16_lds(&sh_b[wn0 + 48u + r_lane][ks]);
            vc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb3, vc03);
            vc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb3, vc13);
        }

        if (k0 + 64u < cols) {
            dequant_tile();
            __syncthreads();
            store_tile_lds();
            __syncthreads();
        }
    }

    uint32_t out_r0 = r0 + wn0 + r_lane;
    uint32_t bm0 = b0 + wm0;
    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;

    if (out_is_bf16 != 0u) {
        uint16_t* out_bf16 = reinterpret_cast<uint16_t*>(out_raw);
        uint32_t out_rot = (out_is_bf16 == 2u) ? 1u : 0u;
        #define STORE_QUAD_Q8_BF16(m_idx, v0, v1, v2, v3) do { \
            if ((m_idx) < batch) { \
                uint64_t row_base = static_cast<uint64_t>(m_idx) * rows; \
                uint32_t rshift = out_rot ? (((m_idx) & 31u) << 6) : 0u; \
                if (out_r0 < rows) { float v = (v0); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[row_base + (rshift ? rot_idx(out_r0, rshift, rows) : out_r0)] = f32_to_bf16_rne(v); } \
                if (out_r0 + 16u < rows) { float v = (v1); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[row_base + (rshift ? rot_idx(out_r0 + 16u, rshift, rows) : (out_r0 + 16u))] = f32_to_bf16_rne(v); } \
                if (out_r0 + 32u < rows) { float v = (v2); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[row_base + (rshift ? rot_idx(out_r0 + 32u, rshift, rows) : (out_r0 + 32u))] = f32_to_bf16_rne(v); } \
                if (out_r0 + 48u < rows) { float v = (v3); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[row_base + (rshift ? rot_idx(out_r0 + 48u, rshift, rows) : (out_r0 + 48u))] = f32_to_bf16_rne(v); } \
            } \
        } while (0)

        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = bm0 + i * 2u + half;
            STORE_QUAD_Q8_BF16(m0,       vc00[i], vc01[i], vc02[i], vc03[i]);
            STORE_QUAD_Q8_BF16(m0 + 16u, vc10[i], vc11[i], vc12[i], vc13[i]);
        }
        #undef STORE_QUAD_Q8_BF16
    } else {
        float* out = reinterpret_cast<float*>(out_raw);
        #define STORE_QUAD_Q8(m_idx, v0, v1, v2, v3) do { \
            if ((m_idx) < batch) { \
                uint64_t row_base = static_cast<uint64_t>(m_idx) * rows; \
                if (out_r0 < rows) { float v = (v0); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out[row_base + out_r0] = v; } \
                if (out_r0 + 16u < rows) { float v = (v1); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out[row_base + out_r0 + 16u] = v; } \
                if (out_r0 + 32u < rows) { float v = (v2); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out[row_base + out_r0 + 32u] = v; } \
                if (out_r0 + 48u < rows) { float v = (v3); if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out[row_base + out_r0 + 48u] = v; } \
            } \
        } while (0)

        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = bm0 + i * 2u + half;
            STORE_QUAD_Q8(m0,       vc00[i], vc01[i], vc02[i], vc03[i]);
            STORE_QUAD_Q8(m0 + 16u, vc10[i], vc11[i], vc12[i], vc13[i]);
        }
        #undef STORE_QUAD_Q8
    }
}

// 41. RDNA 3.5 (gfx1151) WMMA Q8_0->BF16->FP32 tiled GEMM (`BM=64, BN=64, BK=32`).
//     Grid: (ceil(rows / 64), ceil(batch / 64), 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_matmul_q8_wmma(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1;
    uint32_t wave_n = wave & 1u;
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;

    uint32_t r0 = blockIdx.x * 64u;
    uint32_t b0 = blockIdx.y * 64u;
    uint32_t num_blocks = cols >> 5;

    __shared__ uint16_t sh_a[64][34];
    __shared__ uint16_t sh_b[64][34];

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc11 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 2;
    uint32_t a_k = (tid & 3u) * 8u;
    uint32_t b_row = tid & 63u;
    uint32_t b_half = (tid >> 6) * 16u;

    for (uint32_t k0 = 0; k0 < cols; k0 += 32u) {
        #pragma unroll
        for (uint32_t m_off = 0; m_off < 64u; m_off += 32u) {
            uint32_t mm = m_off + a_m;
            if (b0 + mm < batch) {
                const float4* xp = reinterpret_cast<const float4*>(
                    x + static_cast<uint64_t>(b0 + mm) * cols + k0 + a_k);
                float4 v0 = xp[0];
                float4 v1 = xp[1];
                sh_a[mm][a_k + 0u] = f32_to_bf16_rne(v0.x);
                sh_a[mm][a_k + 1u] = f32_to_bf16_rne(v0.y);
                sh_a[mm][a_k + 2u] = f32_to_bf16_rne(v0.z);
                sh_a[mm][a_k + 3u] = f32_to_bf16_rne(v0.w);
                sh_a[mm][a_k + 4u] = f32_to_bf16_rne(v1.x);
                sh_a[mm][a_k + 5u] = f32_to_bf16_rne(v1.y);
                sh_a[mm][a_k + 6u] = f32_to_bf16_rne(v1.z);
                sh_a[mm][a_k + 7u] = f32_to_bf16_rne(v1.w);
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < 8u; ++j) sh_a[mm][a_k + j] = 0u;
            }
        }

        if (r0 + b_row < rows) {
            float sc = scales[static_cast<uint64_t>(r0 + b_row) * num_blocks + (k0 >> 5)];
            uint4 pack = *reinterpret_cast<const uint4*>(
                codes + static_cast<uint64_t>(r0 + b_row) * cols + k0 + b_half);
            uint32_t ws[4] = {pack.x, pack.y, pack.z, pack.w};
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t u = ws[w];
                sh_b[b_row][b_half + w * 4u + 0u] = f32_to_bf16_rne(sbfe_i8_f32(u, 0) * sc);
                sh_b[b_row][b_half + w * 4u + 1u] = f32_to_bf16_rne(sbfe_i8_f32(u, 8) * sc);
                sh_b[b_row][b_half + w * 4u + 2u] = f32_to_bf16_rne(sbfe_i8_f32(u, 16) * sc);
                sh_b[b_row][b_half + w * 4u + 3u] = f32_to_bf16_rne(sbfe_i8_f32(u, 24) * sc);
            }
        } else {
            #pragma unroll
            for (uint32_t j = 0; j < 16u; ++j) sh_b[b_row][b_half + j] = 0u;
        }
        __syncthreads();

        uint32_t wm0 = wave_m * 32u;
        uint32_t wn0 = wave_n * 32u;
        #pragma unroll
        for (uint32_t ks = 0; ks < 32u; ks += 16u) {
            v16bf16 va0, va1, vb0, vb1;
            #pragma unroll
            for (uint32_t k = 0; k < 16u; ++k) {
                va0[k] = static_cast<short>(sh_a[wm0 + r_lane][ks + k]);
                va1[k] = static_cast<short>(sh_a[wm0 + 16u + r_lane][ks + k]);
                vb0[k] = static_cast<short>(sh_b[wn0 + r_lane][ks + k]);
                vb1[k] = static_cast<short>(sh_b[wn0 + 16u + r_lane][ks + k]);
            }
            vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
            vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
            vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
            vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
        }
        __syncthreads();
    }

    uint32_t out_r0 = r0 + wave_n * 32u + r_lane;
    uint32_t out_r1 = out_r0 + 16u;
    uint32_t bm0 = b0 + wave_m * 32u;
    float inv_clamp = apply_clamped_relu2 ? (1.0f / clamp_scale) : 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t m0 = bm0 + i * 2u + half;
        uint32_t m1 = m0 + 16u;
        if (m0 < batch) {
            if (out_r0 < rows) {
                float v = vc00[i];
                if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                out[static_cast<uint64_t>(m0) * rows + out_r0] = v;
            }
            if (out_r1 < rows) {
                float v = vc01[i];
                if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                out[static_cast<uint64_t>(m0) * rows + out_r1] = v;
            }
        }
        if (m1 < batch) {
            if (out_r0 < rows) {
                float v = vc10[i];
                if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                out[static_cast<uint64_t>(m1) * rows + out_r0] = v;
            }
            if (out_r1 < rows) {
                float v = vc11[i];
                if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                out[static_cast<uint64_t>(m1) * rows + out_r1] = v;
            }
        }
    }
}

// 42. Fused batched GDP depthwise causal conv1d + SiLU across `0..batch` tokens.
//     Grid: (ceil(channels / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_gdp_conv1d_silu_batch(
    float* __restrict__ history,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    float* __restrict__ snap_base,
    uint32_t max_snaps,
    uint32_t channels,
    uint32_t kernel,
    uint32_t batch
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    uint32_t taps = kernel - 1u;
    const float* w = weight + static_cast<uint64_t>(c) * kernel;
    float* h_ptr = history + static_cast<uint64_t>(c) * taps;
    uint64_t snap_stride = static_cast<uint64_t>(channels) * taps;

    float w_reg[8];
    float h_reg[7];
    for (uint32_t j = 0; j < kernel; ++j) w_reg[j] = w[j];
    for (uint32_t j = 0; j < taps; ++j) h_reg[j] = h_ptr[j];

    for (uint32_t b = 0; b < batch; ++b) {
        float xc = x[static_cast<uint64_t>(b) * channels + c];
        float sum = w_reg[kernel - 1u] * xc;
        for (uint32_t j = 0; j < taps; ++j) sum += w_reg[j] * h_reg[j];
        out[static_cast<uint64_t>(b) * channels + c] = siluf_f32(sum);
        if (taps > 0u) {
            for (uint32_t j = 0; j + 1u < taps; ++j) h_reg[j] = h_reg[j + 1u];
            h_reg[taps - 1u] = xc;
        }
        if (snap_base != nullptr && b < max_snaps && b + 1u < batch) {
            float* sh = snap_base + static_cast<uint64_t>(b) * snap_stride + static_cast<uint64_t>(c) * taps;
            for (uint32_t j = 0; j < taps; ++j) sh[j] = h_reg[j];
        }
    }
    for (uint32_t j = 0; j < taps; ++j) h_ptr[j] = h_reg[j];
}

// 42a. Single-launch fused strided Q/K/V GDP depthwise causal conv1d + SiLU across `0..batch`
//      tokens reading directly from `fused_out` (eliminates `deinterleave_6` + 2 of 3 conv
//      launches per GDP layer during decode/verification!).
//      Grid: (ceil((q_dim + k_dim + v_dim) / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_gdp_conv1d_silu_fused_batch(
    const float* __restrict__ fused_out,
    float* __restrict__ q_hist,
    float* __restrict__ k_hist,
    float* __restrict__ v_hist,
    const float* __restrict__ q_w,
    const float* __restrict__ k_w,
    const float* __restrict__ v_w,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ q_snap,
    float* __restrict__ k_snap,
    float* __restrict__ v_snap,
    uint32_t max_snaps,
    uint32_t q_dim,
    uint32_t k_dim,
    uint32_t v_dim,
    uint32_t fused_stride,
    uint32_t kernel,
    uint32_t batch
) {
    uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = q_dim + k_dim + v_dim;
    if (gid >= total) return;

    float* history;
    const float* weight;
    float* out;
    float* snap_base;
    uint32_t channels;
    uint32_t c;
    uint32_t src_off;
    if (gid < q_dim) {
        history = q_hist; weight = q_w; out = q_out; snap_base = q_snap;
        channels = q_dim; c = gid; src_off = 0u;
    } else if (gid < q_dim + k_dim) {
        history = k_hist; weight = k_w; out = k_out; snap_base = k_snap;
        channels = k_dim; c = gid - q_dim; src_off = q_dim;
    } else {
        history = v_hist; weight = v_w; out = v_out; snap_base = v_snap;
        channels = v_dim; c = gid - q_dim - k_dim; src_off = q_dim + k_dim;
    }

    uint32_t taps = kernel - 1u;
    const float* w = weight + static_cast<uint64_t>(c) * kernel;
    float* h_ptr = history + static_cast<uint64_t>(c) * taps;
    uint64_t snap_stride = static_cast<uint64_t>(channels) * taps;

    float w_reg[8];
    float h_reg[7];
    for (uint32_t j = 0; j < kernel; ++j) w_reg[j] = w[j];
    for (uint32_t j = 0; j < taps; ++j) h_reg[j] = h_ptr[j];

    for (uint32_t b = 0; b < batch; ++b) {
        float xc = fused_out[static_cast<uint64_t>(b) * fused_stride + src_off + c];
        float sum = w_reg[kernel - 1u] * xc;
        for (uint32_t j = 0; j < taps; ++j) sum += w_reg[j] * h_reg[j];
        out[static_cast<uint64_t>(b) * channels + c] = siluf_f32(sum);
        if (taps > 0u) {
            for (uint32_t j = 0; j + 1u < taps; ++j) h_reg[j] = h_reg[j + 1u];
            h_reg[taps - 1u] = xc;
        }
        if (snap_base != nullptr && b < max_snaps && b + 1u < batch) {
            float* sh = snap_base + static_cast<uint64_t>(b) * snap_stride + static_cast<uint64_t>(c) * taps;
            for (uint32_t j = 0; j < taps; ++j) sh[j] = h_reg[j];
        }
    }
    for (uint32_t j = 0; j < taps; ++j) h_ptr[j] = h_reg[j];
}

// 43. Register-resident batched GDP recurrent update + Mamba2 SiLU post-gate RMSNorm!
//     `gdb_stride`: 0 = contiguous `(o_stride, heads_v, b_stride)` for `(gate, decay, beta)`,
//     non-zero = strided `fused_stride` reading directly from `fused_out`.
//     Grid: (heads_v, 1, 1), Block: (256, 1, 1) (8 Wave32 waves per value head).
extern "C" __global__ void nemochonk_gdp_recurrent_norm_batch(
    float* __restrict__ recurrent,
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ gate_all,
    const float* __restrict__ decay_all,
    const float* __restrict__ beta_all,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ o_norm_w,
    float* __restrict__ normed_all,
    float* __restrict__ snap_base,
    uint32_t max_snaps,
    uint32_t heads_qk,
    uint32_t heads_v,
    uint32_t qk_dim,
    uint32_t v_dim,
    uint32_t num_householder,
    uint32_t batch,
    float norm_eps,
    uint32_t gdb_stride
) {
    uint32_t hv = blockIdx.x;
    if (hv >= heads_v) return;
    uint32_t ratio = heads_v / heads_qk;
    uint32_t hk = hv / ratio;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    constexpr uint32_t NWAVES = 8u;

    __shared__ float sh_vec[256];
    __shared__ float sh_gated[256];
    __shared__ float sh_red[8];
    __shared__ float sh_decay;
    __shared__ float sh_beta;

    float* S = recurrent + static_cast<uint64_t>(hv) * v_dim * qk_dim;
    uint64_t q_stride = static_cast<uint64_t>(heads_qk) * qk_dim;
    uint64_t k_stride = static_cast<uint64_t>(heads_qk) * num_householder * qk_dim;
    uint64_t v_stride = static_cast<uint64_t>(heads_v) * num_householder * v_dim;
    uint64_t o_stride = static_cast<uint64_t>(heads_v) * v_dim;
    uint64_t b_stride = static_cast<uint64_t>(heads_v) * num_householder;
    uint64_t g_st = (gdb_stride != 0u) ? static_cast<uint64_t>(gdb_stride) : o_stride;
    uint64_t d_st = (gdb_stride != 0u) ? static_cast<uint64_t>(gdb_stride) : static_cast<uint64_t>(heads_v);
    uint64_t bt_st = (gdb_stride != 0u) ? static_cast<uint64_t>(gdb_stride) : b_stride;
    float inv_sqrt_qk = rsqrtf(static_cast<float>(qk_dim));
    float a_val = -expf(a_log[hv]);
    float dt_b = dt_bias[hv];

    if (v_dim == 64u && qk_dim == 128u && num_householder == 3u) {
        // Zero-spill, 1-barrier/token compile-time-unrolled register-resident path for 95.2B
        // NemoChonk (`v_dim=64, qk_dim=128, num_householder=3`): all `s_reg[8][4]` (32 VGPRs)
        // stay strictly in VGPRs across the entire `0..batch` chunk with ZERO scratch memory spills!
        __shared__ float sh_red2[2][8];
        float s_reg[8][4];

        #pragma unroll
        for (uint32_t r = 0; r < 8u; ++r) {
            uint32_t dv = wave + r * NWAVES;
            const float* row = S + static_cast<uint64_t>(dv) * 128u;
            #pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) {
                s_reg[r][c] = row[lane + c * WARP];
            }
        }

        for (uint32_t b = 0; b < batch; ++b) {
            const float* q = q_all + static_cast<uint64_t>(b) * q_stride;
            const float* k = k_all + static_cast<uint64_t>(b) * k_stride;
            const float* v = v_all + static_cast<uint64_t>(b) * v_stride;
            const float* gate = gate_all + static_cast<uint64_t>(b) * g_st;
            const float* decay_raw = decay_all + static_cast<uint64_t>(b) * d_st;
            const float* beta_raw = beta_all + static_cast<uint64_t>(b) * bt_st;
            float* normed_out = normed_all + static_cast<uint64_t>(b) * o_stride;

            float decay = expf(a_val * softplus_f32(decay_raw[hv] + dt_b));
            #pragma unroll
            for (uint32_t r = 0; r < 8u; ++r) {
                #pragma unroll
                for (uint32_t c = 0; c < 4u; ++c) {
                    s_reg[r][c] *= decay;
                }
            }

            #pragma unroll
            for (uint32_t u = 0; u < 3u; ++u) {
                uint32_t k_off = (hk * 3u + u) * 128u;
                uint32_t v_off = (hv * 3u + u) * 64u;

                float kh0 = k[k_off + lane];
                float kh1 = k[k_off + lane + 32u];
                float kh2 = k[k_off + lane + 64u];
                float kh3 = k[k_off + lane + 96u];
                float k_ss = kh0 * kh0 + kh1 * kh1 + kh2 * kh2 + kh3 * kh3;
                float inv_k = __shfl(rsqrtf(warp_sum(k_ss) + 1e-6f), 0, WARP);
                kh0 *= inv_k; kh1 *= inv_k; kh2 *= inv_k; kh3 *= inv_k;
                float beta = sigmoidf_f32(beta_raw[hv * 3u + u]);

                #pragma unroll
                for (uint32_t r = 0; r < 8u; ++r) {
                    uint32_t dv = wave + r * NWAVES;
                    float v_pred = s_reg[r][0] * kh0 + s_reg[r][1] * kh1
                                 + s_reg[r][2] * kh2 + s_reg[r][3] * kh3;
                    v_pred = warp_sum(v_pred);
                    float delta = __shfl(beta * (v[v_off + dv] - v_pred), 0, WARP);
                    s_reg[r][0] += delta * kh0;
                    s_reg[r][1] += delta * kh1;
                    s_reg[r][2] += delta * kh2;
                    s_reg[r][3] += delta * kh3;
                }
            }

            uint32_t q_off = hk * 128u;
            float qh0 = q[q_off + lane];
            float qh1 = q[q_off + lane + 32u];
            float qh2 = q[q_off + lane + 64u];
            float qh3 = q[q_off + lane + 96u];
            float q_ss = qh0 * qh0 + qh1 * qh1 + qh2 * qh2 + qh3 * qh3;
            float inv_q = __shfl(rsqrtf(warp_sum(q_ss) + 1e-6f) * inv_sqrt_qk, 0, WARP);
            qh0 *= inv_q; qh1 *= inv_q; qh2 *= inv_q; qh3 *= inv_q;

            uint32_t o_base = hv * 64u;
            float gv_reg[8];
            float wave_o_ss = 0.0f;
            #pragma unroll
            for (uint32_t r = 0; r < 8u; ++r) {
                uint32_t dv = wave + r * NWAVES;
                float acc = s_reg[r][0] * qh0 + s_reg[r][1] * qh1
                          + s_reg[r][2] * qh2 + s_reg[r][3] * qh3;
                acc = warp_sum(acc);
                if (lane == 0u) {
                    float gv = acc * siluf_f32(gate[o_base + dv]);
                    gv_reg[r] = gv;
                    wave_o_ss += gv * gv;
                }
            }
            uint32_t buf_idx = b & 1u;
            if (lane == 0u) sh_red2[buf_idx][wave] = wave_o_ss;
            __syncthreads();

            if (lane == 0u) {
                float total = sh_red2[buf_idx][0] + sh_red2[buf_idx][1] + sh_red2[buf_idx][2] + sh_red2[buf_idx][3]
                            + sh_red2[buf_idx][4] + sh_red2[buf_idx][5] + sh_red2[buf_idx][6] + sh_red2[buf_idx][7];
                float o_scale = rsqrtf(total * (1.0f / 64.0f) + norm_eps);
                #pragma unroll
                for (uint32_t r = 0; r < 8u; ++r) {
                    uint32_t dv = wave + r * NWAVES;
                    normed_out[o_base + dv] = gv_reg[r] * o_scale * o_norm_w[o_base + dv];
                }
            }

            if (snap_base != nullptr && b < max_snaps && b + 1u < batch) {
                uint64_t snap_stride = static_cast<uint64_t>(heads_v) * (64u * 128u);
                float* S_snap = snap_base + static_cast<uint64_t>(b) * snap_stride + static_cast<uint64_t>(hv) * (64u * 128u);
                #pragma unroll
                for (uint32_t r = 0; r < 8u; ++r) {
                    uint32_t dv = wave + r * NWAVES;
                    float* row = S_snap + static_cast<uint64_t>(dv) * 128u;
                    #pragma unroll
                    for (uint32_t c = 0; c < 4u; ++c) {
                        row[lane + c * WARP] = s_reg[r][c];
                    }
                }
            }
        }

        #pragma unroll
        for (uint32_t r = 0; r < 8u; ++r) {
            uint32_t dv = wave + r * NWAVES;
            float* row = S + static_cast<uint64_t>(dv) * 128u;
            #pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) {
                row[lane + c * WARP] = s_reg[r][c];
            }
        }
        return;
    }

    uint32_t s_elems = v_dim * qk_dim;
    for (uint32_t b = 0; b < batch; ++b) {
        const float* q = q_all + static_cast<uint64_t>(b) * q_stride;
        const float* k = k_all + static_cast<uint64_t>(b) * k_stride;
        const float* v = v_all + static_cast<uint64_t>(b) * v_stride;
        const float* gate = gate_all + static_cast<uint64_t>(b) * g_st;
        const float* decay_raw = decay_all + static_cast<uint64_t>(b) * d_st;
        const float* beta_raw = beta_all + static_cast<uint64_t>(b) * bt_st;
        float* normed_out = normed_all + static_cast<uint64_t>(b) * o_stride;

        if (tid == 0u) sh_decay = expf(a_val * softplus_f32(decay_raw[hv] + dt_b));
        __syncthreads();
        float decay = sh_decay;
        for (uint32_t idx = tid; idx < s_elems; idx += blockDim.x) S[idx] *= decay;
        __syncthreads();

        for (uint32_t u = 0; u < num_householder; ++u) {
            uint32_t k_off = (hk * num_householder + u) * qk_dim;
            uint32_t v_off = (hv * num_householder + u) * v_dim;
            float k_ss = 0.0f;
            for (uint32_t dk = tid; dk < qk_dim; dk += blockDim.x) {
                float kv = k[k_off + dk];
                sh_vec[dk] = kv;
                k_ss += kv * kv;
            }
            k_ss = warp_sum(k_ss);
            if (lane == 0u) sh_red[wave] = k_ss;
            __syncthreads();
            if (tid == 0u) {
                float total = 0.0f;
                for (uint32_t w = 0; w < NWAVES; ++w) total += sh_red[w];
                sh_red[0] = rsqrtf(total + 1e-6f);
                sh_beta = sigmoidf_f32(beta_raw[hv * num_householder + u]);
            }
            __syncthreads();
            float inv_k = sh_red[0], beta = sh_beta;
            for (uint32_t dk = tid; dk < qk_dim; dk += blockDim.x) sh_vec[dk] *= inv_k;
            __syncthreads();
            for (uint32_t dv = wave; dv < v_dim; dv += NWAVES) {
                float* row = S + static_cast<uint64_t>(dv) * qk_dim;
                float v_pred = 0.0f;
                for (uint32_t dk = lane; dk < qk_dim; dk += WARP) v_pred += row[dk] * sh_vec[dk];
                v_pred = warp_sum(v_pred);
                float delta = __shfl(beta * (v[v_off + dv] - v_pred), 0, WARP);
                for (uint32_t dk = lane; dk < qk_dim; dk += WARP) row[dk] += delta * sh_vec[dk];
            }
            __syncthreads();
        }

        uint32_t q_off = hk * qk_dim;
        float q_ss = 0.0f;
        for (uint32_t dk = tid; dk < qk_dim; dk += blockDim.x) {
            float qv = q[q_off + dk];
            sh_vec[dk] = qv;
            q_ss += qv * qv;
        }
        q_ss = warp_sum(q_ss);
        if (lane == 0u) sh_red[wave] = q_ss;
        __syncthreads();
        if (tid == 0u) {
            float total = 0.0f;
            for (uint32_t w = 0; w < NWAVES; ++w) total += sh_red[w];
            sh_red[0] = rsqrtf(total + 1e-6f) * inv_sqrt_qk;
        }
        __syncthreads();
        float inv_q = sh_red[0];
        for (uint32_t dk = tid; dk < qk_dim; dk += blockDim.x) sh_vec[dk] *= inv_q;
        __syncthreads();

        uint32_t o_base = hv * v_dim;
        for (uint32_t dv = wave; dv < v_dim; dv += NWAVES) {
            const float* row = S + static_cast<uint64_t>(dv) * qk_dim;
            float acc = 0.0f;
            for (uint32_t dk = lane; dk < qk_dim; dk += WARP) acc += row[dk] * sh_vec[dk];
            acc = warp_sum(acc);
            if (lane == 0u) sh_gated[dv] = acc * siluf_f32(gate[o_base + dv]);
        }
        __syncthreads();
        float o_ss = 0.0f;
        for (uint32_t dv = tid; dv < v_dim; dv += blockDim.x) {
            float gv = sh_gated[dv];
            o_ss += gv * gv;
        }
        o_ss = warp_sum(o_ss);
        if (lane == 0u) sh_red[wave] = o_ss;
        __syncthreads();
        if (tid == 0u) {
            float total = 0.0f;
            for (uint32_t w = 0; w < NWAVES; ++w) total += sh_red[w];
            sh_red[0] = rsqrtf(total / static_cast<float>(v_dim) + norm_eps);
        }
        __syncthreads();
        float o_scale = sh_red[0];
        for (uint32_t dv = tid; dv < v_dim; dv += blockDim.x) {
            normed_out[o_base + dv] = sh_gated[dv] * o_scale * o_norm_w[o_base + dv];
        }
        if (snap_base != nullptr && b < max_snaps && b + 1u < batch) {
            uint64_t snap_stride = static_cast<uint64_t>(heads_v) * s_elems;
            float* S_snap = snap_base + static_cast<uint64_t>(b) * snap_stride + static_cast<uint64_t>(hv) * s_elems;
            for (uint32_t idx = tid; idx < s_elems; idx += blockDim.x) S_snap[idx] = S[idx];
        }
        __syncthreads();
    }
}

// 44. Zero-host-sync GPU MoE expert grouping + load-balanced tile worklist (`num_experts <= 512`):
//     compacts active expert IDs into `active_experts[0..*n_active_out]` and, when `tile_m > 0`,
//     flattens hot experts into parallel `(tile_eid, tile_start, tile_count)` tiles of up to
//     `tile_m` tokens so no single CU stalls on hot experts during long prefill!
//     Grid: (1, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_moe_group_slots(
    const uint32_t* __restrict__ topk_ids,
    uint32_t* __restrict__ offsets,
    uint32_t* __restrict__ sorted_slots,
    uint32_t* __restrict__ active_experts,
    uint32_t* __restrict__ n_active_out,
    uint32_t* __restrict__ tile_eid,
    uint32_t* __restrict__ tile_start,
    uint32_t* __restrict__ tile_count,
    uint32_t* __restrict__ n_tiles_out,
    uint32_t total_slots,
    uint32_t num_experts,
    uint32_t tile_m
) {
    __shared__ uint32_t sh_counts[512];
    __shared__ uint32_t sh_cursor[512];
    uint32_t tid = threadIdx.x;
    for (uint32_t e = tid; e < num_experts; e += blockDim.x) {
        sh_counts[e] = 0u;
    }
    __syncthreads();
    for (uint32_t s = tid; s < total_slots; s += blockDim.x) {
        atomicAdd(&sh_counts[topk_ids[s]], 1u);
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t sum = 0u;
        uint32_t n_act = 0u;
        uint32_t n_tiles = 0u;
        for (uint32_t e = 0; e < num_experts; ++e) {
            offsets[e] = sum;
            sh_cursor[e] = sum;
            uint32_t c = sh_counts[e];
            if (c > 0u) {
                active_experts[n_act] = e;
                n_act += 1u;
                if (tile_m > 0u) {
                    for (uint32_t off = 0u; off < c; off += tile_m) {
                        uint32_t cnt = (c - off < tile_m) ? (c - off) : tile_m;
                        tile_eid[n_tiles] = e;
                        tile_start[n_tiles] = sum + off;
                        tile_count[n_tiles] = cnt;
                        n_tiles += 1u;
                    }
                }
            }
            sum += c;
        }
        offsets[num_experts] = sum;
        *n_active_out = n_act;
        if (n_tiles_out != nullptr) *n_tiles_out = n_tiles;
    }
    __syncthreads();
    for (uint32_t s = tid; s < total_slots; s += blockDim.x) {
        uint32_t eid = topk_ids[s];
        uint32_t dst = atomicAdd(&sh_cursor[eid], 1u);
        sorted_slots[dst] = s;
    }
}

// 45. Compacted, low-VGPR expert-grouped MXFP4 MoE GEMM (`126` VGPRs, `0` spill):
//     - Dedicated `count == 1` fast path with 2x-prefetched `uint4` loads (covers ~89% of active
//       experts on 512-expert `B <= 6` decode) and 2-slot chunking for `count >= 2`.
//     - Iterates logical blocks (contiguous `x`) and reads staggered `codes_v4[rot_idx(b, b_rot)]`
//       when `w_rot` is set so `cols = 4096` (`2048 B` stride) never bank-camps across waves.
//     - Zero-VMEM `e2m1_x2_to_f32` (`v_perm_b32`) folds `* 0.5f` into the block scale.
template <uint32_t LANES_PER_ROW>
__device__ __forceinline__ void moe_mxfp4_grouped_impl(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ n_active_ptr,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted_slots,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t act_idx = blockIdx.y;
    if (act_idx >= *n_active_ptr) return;
    constexpr uint32_t ROWS_PER_WG = 128u / LANES_PER_ROW;
    uint32_t sub = threadIdx.x / LANES_PER_ROW;
    uint32_t slane = threadIdx.x & (LANES_PER_ROW - 1u);
    uint32_t row = blockIdx.x * ROWS_PER_WG + sub;
    if (row >= rows) return;

    uint32_t eid = active_experts[act_idx];
    uint32_t start = offsets[eid];
    uint32_t end = offsets[eid + 1u];
    uint32_t count = end - start;
    if (count == 0u) return;

    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint4* codes_v4 = reinterpret_cast<const uint4*>(
        all_codes + (static_cast<uint64_t>(eid) * rows + row) * code_row_bytes);
    const uint8_t* row_scales =
        all_scales + (static_cast<uint64_t>(eid) * rows + row) * scale_row_bytes;
    uint32_t num_blocks = cols >> 5;
    uint32_t per_slot = x_is_per_slot & 1u;
    uint32_t b_rot = ((x_is_per_slot & 4u) != 0u) ? ((row & 31u) * 2u) : 0u;
    uint32_t x_stride_override = x_is_per_slot >> 16;
    uint64_t stride4 = static_cast<uint64_t>((x_stride_override != 0u ? x_stride_override : cols) >> 2);
    float inv_clamp = apply_clamped_relu2 ? (1.0f / clamp_scale) : 0.0f;

    auto reduce_sub = [](float v) {
        #pragma unroll
        for (int off = LANES_PER_ROW >> 1; off > 0; off >>= 1) {
            v += __shfl_down(v, off, LANES_PER_ROW);
        }
        return v;
    };

    #define DOT_MXFP4_BLK_1(pack, sc_half, x_v4, blk_idx, acc_var) do { \
        uint32_t ws[4] = {(pack).x, (pack).y, (pack).z, (pack).w}; \
        float p_ = 0.0f; \
        _Pragma("unroll") \
        for (uint32_t w = 0u; w < 4u; ++w) { \
            uint32_t u = ws[w]; \
            float4 xa = (x_v4)[static_cast<uint64_t>(blk_idx) * 8u + w * 2u]; \
            float4 xb = (x_v4)[static_cast<uint64_t>(blk_idx) * 8u + w * 2u + 1u]; \
            p_ += e2m1_x2_to_f32(u) * xa.x + e2m1_x2_to_f32(u >> 4) * xa.y \
                + e2m1_x2_to_f32(u >> 8) * xa.z + e2m1_x2_to_f32(u >> 12) * xa.w \
                + e2m1_x2_to_f32(u >> 16) * xb.x + e2m1_x2_to_f32(u >> 20) * xb.y \
                + e2m1_x2_to_f32(u >> 24) * xb.z + e2m1_x2_to_f32(u >> 28) * xb.w; \
        } \
        (acc_var) += p_ * (sc_half); \
    } while (0)

    #define SLOT_XP(s_var) (reinterpret_cast<const float4*>(x) + static_cast<uint64_t>(per_slot ? (s_var) : ((s_var) / top_k)) * stride4)

    if (count == 1u) {
        uint32_t s0 = sorted_slots[start];
        const float4* xp0 = SLOT_XP(s0);
        float a0 = 0.0f;
        uint32_t b = slane;
        for (; b + LANES_PER_ROW < num_blocks; b += 2u * LANES_PER_ROW) {
            uint32_t bw0 = (b_rot != 0u) ? rot_idx(b, b_rot, num_blocks) : b;
            uint32_t bw1 = (b_rot != 0u) ? rot_idx(b + LANES_PER_ROW, b_rot, num_blocks) : (b + LANES_PER_ROW);
            uint4 pA = codes_v4[bw0];
            float scA = e8m0_to_f32(row_scales[bw0]) * 0.5f;
            uint4 pB = codes_v4[bw1];
            float scB = e8m0_to_f32(row_scales[bw1]) * 0.5f;
            DOT_MXFP4_BLK_1(pA, scA, xp0, b, a0);
            DOT_MXFP4_BLK_1(pB, scB, xp0, b + LANES_PER_ROW, a0);
        }
        if (b < num_blocks) {
            uint32_t bw0 = (b_rot != 0u) ? rot_idx(b, b_rot, num_blocks) : b;
            uint4 pA = codes_v4[bw0];
            float scA = e8m0_to_f32(row_scales[bw0]) * 0.5f;
            DOT_MXFP4_BLK_1(pA, scA, xp0, b, a0);
        }
        a0 = reduce_sub(a0);
        if (slane == 0u) {
            if (apply_clamped_relu2 != 0u) a0 = clamped_relu2_f32(a0, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(s0) * rows + row] = a0;
        }
        return;
    }

    for (uint32_t t0 = start; t0 < end; t0 += 2u) {
        uint32_t ns = (end - t0 >= 2u) ? 2u : 1u;
        uint32_t s0 = sorted_slots[t0];
        uint32_t s1 = (ns == 2u) ? sorted_slots[t0 + 1u] : s0;
        const float4* xp0 = SLOT_XP(s0);
        const float4* xp1 = SLOT_XP(s1);
        float a0 = 0.0f, a1 = 0.0f;
        for (uint32_t b = slane; b < num_blocks; b += LANES_PER_ROW) {
            uint32_t bw = (b_rot != 0u) ? rot_idx(b, b_rot, num_blocks) : b;
            uint4 pack = codes_v4[bw];
            float sc_half = e8m0_to_f32(row_scales[bw]) * 0.5f;
            uint32_t ws[4] = {pack.x, pack.y, pack.z, pack.w};
            uint64_t xb = static_cast<uint64_t>(b) * 8u;
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                uint32_t u = ws[w];
                float w0 = e2m1_x2_to_f32(u), w1 = e2m1_x2_to_f32(u >> 4);
                float w2 = e2m1_x2_to_f32(u >> 8), w3 = e2m1_x2_to_f32(u >> 12);
                float w4 = e2m1_x2_to_f32(u >> 16), w5 = e2m1_x2_to_f32(u >> 20);
                float w6 = e2m1_x2_to_f32(u >> 24), w7 = e2m1_x2_to_f32(u >> 28);
                float4 xa0 = xp0[xb + w * 2u], xb0 = xp0[xb + w * 2u + 1u];
                p0 += w0 * xa0.x + w1 * xa0.y + w2 * xa0.z + w3 * xa0.w
                    + w4 * xb0.x + w5 * xb0.y + w6 * xb0.z + w7 * xb0.w;
                if (ns == 2u) {
                    float4 xa1 = xp1[xb + w * 2u], xb1 = xp1[xb + w * 2u + 1u];
                    p1 += w0 * xa1.x + w1 * xa1.y + w2 * xa1.z + w3 * xa1.w
                        + w4 * xb1.x + w5 * xb1.y + w6 * xb1.z + w7 * xb1.w;
                }
            }
            a0 += p0 * sc_half;
            if (ns == 2u) a1 += p1 * sc_half;
        }
        a0 = reduce_sub(a0);
        if (slane == 0u) {
            if (apply_clamped_relu2 != 0u) a0 = clamped_relu2_f32(a0, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(s0) * rows + row] = a0;
        }
        if (ns == 2u) {
            a1 = reduce_sub(a1);
            if (slane == 0u) {
                if (apply_clamped_relu2 != 0u) a1 = clamped_relu2_f32(a1, clamp_scale, inv_clamp);
                out[static_cast<uint64_t>(s1) * rows + row] = a1;
            }
        }
    }
    #undef SLOT_XP
    #undef DOT_MXFP4_BLK_1
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_moe_mxfp4_grouped(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ n_active_ptr,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted_slots,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    moe_mxfp4_grouped_impl<32u>(
        all_codes, all_scales, active_experts, n_active_ptr, offsets, sorted_slots,
        x, out, rows, cols, top_k, x_is_per_slot, apply_clamped_relu2, clamp_scale);
}

// 45a. Narrow-K 8-lanes-per-row expert-grouped MXFP4 MoE GEMM (`16` rows/workgroup, `127` VGPRs, `0` spill):
//      Eliminates idle lanes on `w1` (`cols = 768 -> 24` blocks = 3 blocks/lane with 8 lanes/row).
//      Grid: (ceil(rows / 16), min(batch * top_k, num_experts), 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_moe_mxfp4_grouped_8l(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ active_experts,
    const uint32_t* __restrict__ n_active_ptr,
    const uint32_t* __restrict__ offsets,
    const uint32_t* __restrict__ sorted_slots,
    const float* __restrict__ x,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    moe_mxfp4_grouped_impl<8u>(
        all_codes, all_scales, active_experts, n_active_ptr, offsets, sorted_slots,
        x, out, rows, cols, top_k, x_is_per_slot, apply_clamped_relu2, clamp_scale);
}

// 45b. Load-balanced RDNA 3.5 WMMA expert-grouped MXFP4 MoE GEMM (`BM=64, BN=64, BK=64`,
//      8 Wave32 waves in a 4x2 wave grid, each wave computing 16x32 = 2 WMMA tiles):
//      - ALL 256 threads cooperate on BOTH `sh_a[64][64]` (direct BF16 `uint4` loads!) and
//        `sh_b[64][64]` (16 MXFP4 weights / `uint2` per thread -> zero idle waves, 2x faster dequant!).
//      - L2-friendly grid `(max_tiles, ceil(rows / 64), 1)` keeps hot expert weights in L2 across
//        sibling tiles, and `out_is_bf16` writes `exp_mid` in BF16 (2x less DRAM traffic!).
//      Grid: (max_tiles, ceil(rows / 64), 1), Block: (256, 1, 1). Requires `cols % 64 == 0`.
// 45b. Load-balanced WMMA MXFP4 grouped MoE prefill GEMM (`BM=32, BN=128, BK=64`):
//      Matches the real 512-expert routing distribution (~19 tokens/expert at B=1024 -> all 8 waves
//      active, zero idle M-waves!), cuts row-tile launches and activation traffic in half (`BN=128`),
//      maps exactly 1 thread per 32-element MXFP4 block (single 16B `uint4` load + 1 scale byte),
//      and keeps `r0` on `blockIdx.x` so all row tiles of an expert reuse `x_bf16`/`exp_mid` in L2!
//      Grid: (ceil(rows / 128), max_tiles, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_moe_mxfp4_grouped_wmma(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ tile_eid,
    const uint32_t* __restrict__ tile_start,
    const uint32_t* __restrict__ tile_count,
    const uint32_t* __restrict__ n_tiles_ptr,
    const uint32_t* __restrict__ sorted_slots,
    const uint16_t* __restrict__ x_bf16,
    void* __restrict__ out_raw,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale,
    uint32_t out_is_bf16
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    uint32_t eid = tile_eid[tile_idx];
    uint32_t t0 = tile_start[tile_idx];
    uint32_t nb = tile_count[tile_idx];

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 2; // 0..1 (each covers 16 M rows -> 32 total)
    uint32_t wave_n = wave & 3u; // 0..3 (each covers 32 N rows = 2 WMMA strips -> 128 total)
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;
    uint32_t r0 = blockIdx.x * 128u;

    // Total LDS = 4.6 KB + 18.4 KB + 128 B = 23.2 KB (fits 2 workgroups/CU = 16 waves/CU).
    __shared__ uint16_t sh_a[32][72];
    __shared__ uint16_t sh_b[128][72];
    __shared__ uint32_t sh_slots[32];

    if (tid < nb) {
        sh_slots[tid] = sorted_slots[t0 + tid];
    }
    __syncthreads();

    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint8_t* exp_codes = all_codes + static_cast<uint64_t>(eid) * rows * code_row_bytes;
    const uint8_t* exp_scales = all_scales + static_cast<uint64_t>(eid) * rows * scale_row_bytes;

    v8f32 vc0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc1 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;         // 0..31 (1 pass covers all 32 rows!)
    uint32_t a_k = (tid & 7u) * 8u;  // 0, 8, ..., 56
    uint32_t b_row = tid >> 1;       // 0..127 (1 thread per 32-element MXFP4 block!)
    uint32_t b_blk = tid & 1u;       // 0..1
    uint32_t gr = r0 + b_row;
    uint32_t bk_off = b_blk * 32u;
    uint32_t wm0 = wave_m * 16u;
    uint32_t wn0 = wave_n * 32u;

    uint32_t per_slot = x_is_per_slot & 1u;
    uint32_t w_rot = x_is_per_slot & 4u;
    uint32_t num_blocks = cols >> 5;
    uint32_t b_rot = (w_rot != 0u) ? ((gr & 31u) * 2u) : 0u;
    const uint16_t* a_row_ptr = nullptr;
    if (a_m < nb) {
        uint32_t s = sh_slots[a_m];
        uint32_t x_row = per_slot ? s : (s / top_k);
        a_row_ptr = x_bf16 + static_cast<uint64_t>(x_row) * cols + a_k;
    }
    const uint4* codes_row = (gr < rows)
        ? reinterpret_cast<const uint4*>(exp_codes + static_cast<uint64_t>(gr) * code_row_bytes)
        : nullptr;
    const uint8_t* scales_row = (gr < rows)
        ? (exp_scales + static_cast<uint64_t>(gr) * scale_row_bytes)
        : nullptr;

    // Software-pipelined K-loop: prefetch `next_pa`, `next_pack`, and `next_sc` from global DRAM
    // BEFORE running the 8 WMMA ops of the current K-tile so VMEM latency hides behind Matrix/VALU!
    uint4 pa = (a_row_ptr != nullptr) ? *reinterpret_cast<const uint4*>(a_row_ptr) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t blk0 = (b_rot != 0u) ? rot_idx(b_blk, b_rot, num_blocks) : b_blk;
    uint4 pack = (codes_row != nullptr) ? codes_row[blk0] : make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_byte = (scales_row != nullptr) ? scales_row[blk0] : 0u;

    auto dequant_store_lds = [&]() {
        *reinterpret_cast<uint4*>(&sh_a[a_m][a_k]) = pa;
        if (codes_row != nullptr) {
            float sc = e8m0_to_f32(sc_byte);
            uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
            // MXFP4 `e2m1 * 2^e8m0` has <=2 mantissa bits -> low 16 FP32 bits are 0 (bit-exact).
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t u = words[w];
                uint4 pb;
                float f0 = e2m1_to_f32(u & 0xFu) * sc, f1 = e2m1_to_f32((u >> 4) & 0xFu) * sc;
                float f2 = e2m1_to_f32((u >> 8) & 0xFu) * sc, f3 = e2m1_to_f32((u >> 12) & 0xFu) * sc;
                float f4 = e2m1_to_f32((u >> 16) & 0xFu) * sc, f5 = e2m1_to_f32((u >> 20) & 0xFu) * sc;
                float f6 = e2m1_to_f32((u >> 24) & 0xFu) * sc, f7 = e2m1_to_f32((u >> 28) & 0xFu) * sc;
                pb.x = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
                pb.y = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xFFFF0000u);
                pb.z = (__float_as_uint(f4) >> 16) | (__float_as_uint(f5) & 0xFFFF0000u);
                pb.w = (__float_as_uint(f6) >> 16) | (__float_as_uint(f7) & 0xFFFF0000u);
                *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + w * 8u]) = pb;
            }
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 0u]) = z;
            *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 8u]) = z;
            *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 16u]) = z;
            *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 24u]) = z;
        }
    };

    dequant_store_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) {
            uint32_t next_k = k0 + 64u;
            uint32_t next_blk = (next_k >> 5) + b_blk;
            if (b_rot != 0u) next_blk = rot_idx(next_blk, b_rot, num_blocks);
            if (a_row_ptr != nullptr) {
                pa = *reinterpret_cast<const uint4*>(a_row_ptr + next_k);
            }
            if (codes_row != nullptr) {
                pack = codes_row[next_blk];
                sc_byte = scales_row[next_blk];
            }
        }

        #pragma unroll 1
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            v16bf16 va = load_v16bf16_lds(&sh_a[wm0 + r_lane][ks]);
            v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
            vc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb0, vc0);
            v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
            vc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb1, vc1);
        }

        if (k0 + 64u < cols) {
            __syncthreads();
            dequant_store_lds();
            __syncthreads();
        }
    }

    uint32_t out_r0 = r0 + wave_n * 32u + r_lane;
    uint32_t out_r1 = out_r0 + 16u;
    float inv_clamp = apply_clamped_relu2 ? (1.0f / clamp_scale) : 0.0f;
    if (out_is_bf16 != 0u) {
        uint16_t* out_bf16 = reinterpret_cast<uint16_t*>(out_raw);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m = wm0 + i * 2u + half;
            if (m < nb) {
                uint64_t slot_base = static_cast<uint64_t>(sh_slots[m]) * rows;
                if (out_r0 < rows) {
                    float v = vc0[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_bf16[slot_base + out_r0] = f32_to_bf16_rne(v);
                }
                if (out_r1 < rows) {
                    float v = vc1[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_bf16[slot_base + out_r1] = f32_to_bf16_rne(v);
                }
            }
        }
    } else {
        float* out_f32 = reinterpret_cast<float*>(out_raw);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m = wm0 + i * 2u + half;
            if (m < nb) {
                uint64_t slot_base = static_cast<uint64_t>(sh_slots[m]) * rows;
                if (out_r0 < rows) {
                    float v = vc0[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[slot_base + out_r0] = v;
                }
                if (out_r1 < rows) {
                    float v = vc1[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[slot_base + out_r1] = v;
                }
            }
        }
    }
}

// 45c. Load-balanced WMMA MXFP4 grouped MoE prefill GEMM (`BM=64, BN=128, BK=64`, 2x4 waves,
//      4 WMMAs/wave, 27.9 KB LDS -> 2 WGs/CU): optimal for `1280 <= batch < 2560` (~40 tok/expert).
//      Grid: (ceil(rows / 128), max_tiles, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_moe_mxfp4_grouped_wmma_m64(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ tile_eid,
    const uint32_t* __restrict__ tile_start,
    const uint32_t* __restrict__ tile_count,
    const uint32_t* __restrict__ n_tiles_ptr,
    const uint32_t* __restrict__ sorted_slots,
    const uint16_t* __restrict__ x_bf16,
    void* __restrict__ out_raw,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale,
    uint32_t out_is_bf16
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    uint32_t eid = tile_eid[tile_idx];
    uint32_t t0 = tile_start[tile_idx];
    uint32_t nb = tile_count[tile_idx];

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 2; // 0..1 (32 M rows each -> 64 total)
    uint32_t wave_n = wave & 3u; // 0..3 (32 N rows each -> 128 total)
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;
    uint32_t r0 = blockIdx.x * 128u;

    __shared__ uint16_t sh_a[64][72];
    __shared__ uint16_t sh_b[128][72];
    __shared__ uint32_t sh_slots[64];

    if (tid < nb) {
        sh_slots[tid] = sorted_slots[t0 + tid];
    }
    __syncthreads();

    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint8_t* exp_codes = all_codes + static_cast<uint64_t>(eid) * rows * code_row_bytes;
    const uint8_t* exp_scales = all_scales + static_cast<uint64_t>(eid) * rows * scale_row_bytes;

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc11 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;         // 0..31
    uint32_t a_k = (tid & 7u) * 8u;  // 0, 8, ..., 56
    uint32_t b_row = tid >> 1;       // 0..127
    uint32_t b_blk = tid & 1u;       // 0..1
    uint32_t gr = r0 + b_row;
    uint32_t bk_off = b_blk * 32u;
    uint32_t wm0 = wave_m * 32u;
    uint32_t wn0 = wave_n * 32u;

    uint32_t per_slot = x_is_per_slot & 1u;
    uint32_t w_rot = x_is_per_slot & 4u;
    uint32_t num_blocks = cols >> 5;
    uint32_t b_rot = (w_rot != 0u) ? ((gr & 31u) * 2u) : 0u;
    const uint16_t* a_row_ptr0 = nullptr;
    const uint16_t* a_row_ptr1 = nullptr;
    if (a_m < nb) {
        uint32_t s = sh_slots[a_m];
        uint32_t x_row = per_slot ? s : (s / top_k);
        a_row_ptr0 = x_bf16 + static_cast<uint64_t>(x_row) * cols + a_k;
    }
    if (a_m + 32u < nb) {
        uint32_t s = sh_slots[a_m + 32u];
        uint32_t x_row = per_slot ? s : (s / top_k);
        a_row_ptr1 = x_bf16 + static_cast<uint64_t>(x_row) * cols + a_k;
    }
    const uint4* codes_row = (gr < rows)
        ? reinterpret_cast<const uint4*>(exp_codes + static_cast<uint64_t>(gr) * code_row_bytes)
        : nullptr;
    const uint8_t* scales_row = (gr < rows)
        ? (exp_scales + static_cast<uint64_t>(gr) * scale_row_bytes)
        : nullptr;

    uint4 pa0 = (a_row_ptr0 != nullptr) ? *reinterpret_cast<const uint4*>(a_row_ptr0) : make_uint4(0u, 0u, 0u, 0u);
    uint4 pa1 = (a_row_ptr1 != nullptr) ? *reinterpret_cast<const uint4*>(a_row_ptr1) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t blk0 = (b_rot != 0u) ? rot_idx(b_blk, b_rot, num_blocks) : b_blk;
    uint4 pack = (codes_row != nullptr) ? codes_row[blk0] : make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_byte = (scales_row != nullptr) ? scales_row[blk0] : 0u;

    auto dequant_store_lds = [&]() {
        *reinterpret_cast<uint4*>(&sh_a[a_m][a_k]) = pa0;
        *reinterpret_cast<uint4*>(&sh_a[a_m + 32u][a_k]) = pa1;
        if (codes_row != nullptr) {
            float sc = e8m0_to_f32(sc_byte);
            uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t u = words[w];
                uint4 pb;
                float f0 = e2m1_to_f32(u & 0xFu) * sc, f1 = e2m1_to_f32((u >> 4) & 0xFu) * sc;
                float f2 = e2m1_to_f32((u >> 8) & 0xFu) * sc, f3 = e2m1_to_f32((u >> 12) & 0xFu) * sc;
                float f4 = e2m1_to_f32((u >> 16) & 0xFu) * sc, f5 = e2m1_to_f32((u >> 20) & 0xFu) * sc;
                float f6 = e2m1_to_f32((u >> 24) & 0xFu) * sc, f7 = e2m1_to_f32((u >> 28) & 0xFu) * sc;
                pb.x = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
                pb.y = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xFFFF0000u);
                pb.z = (__float_as_uint(f4) >> 16) | (__float_as_uint(f5) & 0xFFFF0000u);
                pb.w = (__float_as_uint(f6) >> 16) | (__float_as_uint(f7) & 0xFFFF0000u);
                *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + w * 8u]) = pb;
            }
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 0u]) = z;
            *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 8u]) = z;
            *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 16u]) = z;
            *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 24u]) = z;
        }
    };

    dequant_store_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) {
            uint32_t next_k = k0 + 64u;
            uint32_t next_blk = (next_k >> 5) + b_blk;
            if (b_rot != 0u) next_blk = rot_idx(next_blk, b_rot, num_blocks);
            if (a_row_ptr0 != nullptr) pa0 = *reinterpret_cast<const uint4*>(a_row_ptr0 + next_k);
            if (a_row_ptr1 != nullptr) pa1 = *reinterpret_cast<const uint4*>(a_row_ptr1 + next_k);
            if (codes_row != nullptr) {
                pack = codes_row[next_blk];
                sc_byte = scales_row[next_blk];
            }
        }

        #pragma unroll 1
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
            v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
            v16bf16 va0 = load_v16bf16_lds(&sh_a[wm0 + 0u + r_lane][ks]);
            vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
            vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
            v16bf16 va1 = load_v16bf16_lds(&sh_a[wm0 + 16u + r_lane][ks]);
            vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
            vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
        }

        if (k0 + 64u < cols) {
            __syncthreads();
            dequant_store_lds();
            __syncthreads();
        }
    }

    uint32_t out_r0 = r0 + wn0 + r_lane;
    uint32_t out_r1 = out_r0 + 16u;
    float inv_clamp = apply_clamped_relu2 ? (1.0f / clamp_scale) : 0.0f;
    if (out_is_bf16 != 0u) {
        uint16_t* out_bf16 = reinterpret_cast<uint16_t*>(out_raw);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = wm0 + i * 2u + half;
            if (m0 < nb) {
                uint64_t slot_base = static_cast<uint64_t>(sh_slots[m0]) * rows;
                if (out_r0 < rows) {
                    float v = vc00[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_bf16[slot_base + out_r0] = f32_to_bf16_rne(v);
                }
                if (out_r1 < rows) {
                    float v = vc01[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_bf16[slot_base + out_r1] = f32_to_bf16_rne(v);
                }
            }
            if (m0 + 16u < nb) {
                uint64_t slot_base = static_cast<uint64_t>(sh_slots[m0 + 16u]) * rows;
                if (out_r0 < rows) {
                    float v = vc10[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_bf16[slot_base + out_r0] = f32_to_bf16_rne(v);
                }
                if (out_r1 < rows) {
                    float v = vc11[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_bf16[slot_base + out_r1] = f32_to_bf16_rne(v);
                }
            }
        }
    } else {
        float* out_f32 = reinterpret_cast<float*>(out_raw);
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = wm0 + i * 2u + half;
            if (m0 < nb) {
                uint64_t slot_base = static_cast<uint64_t>(sh_slots[m0]) * rows;
                if (out_r0 < rows) {
                    float v = vc00[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[slot_base + out_r0] = v;
                }
                if (out_r1 < rows) {
                    float v = vc01[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[slot_base + out_r1] = v;
                }
            }
            if (m0 + 16u < nb) {
                uint64_t slot_base = static_cast<uint64_t>(sh_slots[m0 + 16u]) * rows;
                if (out_r0 < rows) {
                    float v = vc10[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[slot_base + out_r0] = v;
                }
                if (out_r1 < rows) {
                    float v = vc11[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[slot_base + out_r1] = v;
                }
            }
        }
    }
}

// 45d. Load-balanced WMMA MXFP4 grouped MoE prefill GEMM (`BM=128, BN=128, BK=64`, 4x2 waves,
//      8 WMMAs/wave with inactive M-strip skipping, 37.4 KB LDS): optimal for `batch >= 2560`
//      (~80 tokens/expert at `batch = 4096` -> reads each expert's MXFP4 weights ~1x instead of ~3x!).
//      Grid: (ceil(rows / 128), max_tiles, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_moe_mxfp4_grouped_wmma_m128(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ tile_eid,
    const uint32_t* __restrict__ tile_start,
    const uint32_t* __restrict__ tile_count,
    const uint32_t* __restrict__ n_tiles_ptr,
    const uint32_t* __restrict__ sorted_slots,
    const uint16_t* __restrict__ x_bf16,
    void* __restrict__ out_raw,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale,
    uint32_t out_is_bf16
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    uint32_t eid = tile_eid[tile_idx];
    uint32_t t0 = tile_start[tile_idx];
    uint32_t nb = tile_count[tile_idx];

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 1; // 0..3 (32 M rows each -> 128 total)
    uint32_t wave_n = wave & 1u; // 0..1 (64 N rows each -> 128 total)
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;
    uint32_t r0 = blockIdx.x * 128u;

    __shared__ uint16_t sh_a[128][72];
    __shared__ uint16_t sh_b[128][72];
    __shared__ uint32_t sh_slots[128];

    if (tid < nb) {
        sh_slots[tid] = sorted_slots[t0 + tid];
    }
    __syncthreads();

    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint8_t* exp_codes = all_codes + static_cast<uint64_t>(eid) * rows * code_row_bytes;
    const uint8_t* exp_scales = all_scales + static_cast<uint64_t>(eid) * rows * scale_row_bytes;

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc02 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc03 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc11 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc12 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc13 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;         // 0..31
    uint32_t a_k = (tid & 7u) * 8u;  // 0, 8, ..., 56
    uint32_t b_row = tid >> 1;       // 0..127
    uint32_t b_blk = tid & 1u;       // 0..1
    uint32_t gr = r0 + b_row;
    uint32_t bk_off = b_blk * 32u;
    uint32_t wm0 = wave_m * 32u;
    uint32_t wn0 = wave_n * 64u;
    bool active0 = (wm0 < nb);
    bool active1 = (wm0 + 16u < nb);

    uint32_t per_slot = x_is_per_slot & 1u;
    uint32_t x_rot = x_is_per_slot & 2u;
    uint32_t w_rot = x_is_per_slot & 4u;
    uint32_t num_blocks = cols >> 5;
    uint32_t b_rot = (w_rot != 0u) ? ((gr & 31u) * 2u) : 0u;

    const uint16_t* ap[4];
    uint32_t a_rot[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        uint32_t m = i * 32u + a_m;
        if (m < nb) {
            uint32_t s = sh_slots[m];
            uint32_t x_row = per_slot ? s : (s / top_k);
            ap[i] = x_bf16 + static_cast<uint64_t>(x_row) * cols + a_k;
            a_rot[i] = (x_rot != 0u) ? ((x_row & 31u) << 6) : 0u;
        } else {
            ap[i] = nullptr;
            a_rot[i] = 0u;
        }
    }
    const uint4* codes_row = (gr < rows)
        ? reinterpret_cast<const uint4*>(exp_codes + static_cast<uint64_t>(gr) * code_row_bytes)
        : nullptr;
    const uint8_t* scales_row = (gr < rows)
        ? (exp_scales + static_cast<uint64_t>(gr) * scale_row_bytes)
        : nullptr;

    uint4 pa[4];
    #pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        if (ap[i] != nullptr) {
            uint32_t kx0 = (x_rot != 0u) ? a_rot[i] : 0u;
            pa[i] = *reinterpret_cast<const uint4*>(ap[i] + kx0);
        } else {
            pa[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    uint32_t blk0 = (b_rot != 0u) ? rot_idx(b_blk, b_rot, num_blocks) : b_blk;
    uint4 pack = (codes_row != nullptr) ? codes_row[blk0] : make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_byte = (scales_row != nullptr) ? scales_row[blk0] : 0u;
    uint4 pb_bf16[4];

    auto dequant_b = [&]() {
        if (codes_row != nullptr) {
            float sc = e8m0_to_f32(sc_byte);
            uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t u = words[w];
                float f0 = e2m1_to_f32(u & 0xFu) * sc, f1 = e2m1_to_f32((u >> 4) & 0xFu) * sc;
                float f2 = e2m1_to_f32((u >> 8) & 0xFu) * sc, f3 = e2m1_to_f32((u >> 12) & 0xFu) * sc;
                float f4 = e2m1_to_f32((u >> 16) & 0xFu) * sc, f5 = e2m1_to_f32((u >> 20) & 0xFu) * sc;
                float f6 = e2m1_to_f32((u >> 24) & 0xFu) * sc, f7 = e2m1_to_f32((u >> 28) & 0xFu) * sc;
                pb_bf16[w].x = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
                pb_bf16[w].y = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
                pb_bf16[w].z = __builtin_amdgcn_perm(__float_as_uint(f5), __float_as_uint(f4), 0x07060302u);
                pb_bf16[w].w = __builtin_amdgcn_perm(__float_as_uint(f7), __float_as_uint(f6), 0x07060302u);
            }
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            pb_bf16[0] = z; pb_bf16[1] = z; pb_bf16[2] = z; pb_bf16[3] = z;
        }
    };
    auto store_lds = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            *reinterpret_cast<uint4*>(&sh_a[i * 32u + a_m][a_k]) = pa[i];
        }
        *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 0u]) = pb_bf16[0];
        *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 8u]) = pb_bf16[1];
        *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 16u]) = pb_bf16[2];
        *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 24u]) = pb_bf16[3];
    };

    dequant_b();
    store_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) {
            uint32_t next_k = k0 + 64u;
            uint32_t next_blk = (next_k >> 5) + b_blk;
            if (b_rot != 0u) next_blk = rot_idx(next_blk, b_rot, num_blocks);
            #pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                if (ap[i] != nullptr) {
                    uint32_t kx = (x_rot != 0u) ? rot_idx(next_k, a_rot[i], cols) : next_k;
                    pa[i] = *reinterpret_cast<const uint4*>(ap[i] + kx);
                }
            }
            if (codes_row != nullptr) {
                pack = codes_row[next_blk];
                sc_byte = scales_row[next_blk];
            }
        }

        if (active0) {
            #pragma unroll 1
            for (uint32_t ks = 0; ks < 64u; ks += 16u) {
                v16bf16 va0 = load_v16bf16_lds(&sh_a[wm0 + 0u + r_lane][ks]);
                v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
                vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
                v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
                vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
                v16bf16 vb2 = load_v16bf16_lds(&sh_b[wn0 + 32u + r_lane][ks]);
                vc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb2, vc02);
                v16bf16 vb3 = load_v16bf16_lds(&sh_b[wn0 + 48u + r_lane][ks]);
                vc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb3, vc03);
                if (active1) {
                    v16bf16 va1 = load_v16bf16_lds(&sh_a[wm0 + 16u + r_lane][ks]);
                    vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
                    vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
                    vc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb2, vc12);
                    vc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb3, vc13);
                }
            }
        }

        if (k0 + 64u < cols) {
            dequant_b();
            __syncthreads();
            store_lds();
            __syncthreads();
        }
    }

    if (!active0) return;
    uint32_t out_r0 = r0 + wn0 + r_lane;
    float inv_clamp = apply_clamped_relu2 ? (1.0f / clamp_scale) : 0.0f;
    if (out_is_bf16 != 0u) {
        uint16_t* out_bf16 = reinterpret_cast<uint16_t*>(out_raw);
        uint32_t out_rot = (out_is_bf16 == 2u) ? 1u : 0u;
        #define STORE_M128_BF16(m_idx, v0, v1, v2, v3) do { \
            if ((m_idx) < nb) { \
                uint32_t s_id = sh_slots[(m_idx)]; \
                uint64_t sb = static_cast<uint64_t>(s_id) * rows; \
                uint32_t rshift = out_rot ? ((s_id & 31u) << 6) : 0u; \
                if (out_r0 < rows) { float v = (v0); if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[sb + (rshift ? rot_idx(out_r0, rshift, rows) : out_r0)] = f32_to_bf16_rne(v); } \
                if (out_r0 + 16u < rows) { float v = (v1); if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[sb + (rshift ? rot_idx(out_r0 + 16u, rshift, rows) : (out_r0 + 16u))] = f32_to_bf16_rne(v); } \
                if (out_r0 + 32u < rows) { float v = (v2); if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[sb + (rshift ? rot_idx(out_r0 + 32u, rshift, rows) : (out_r0 + 32u))] = f32_to_bf16_rne(v); } \
                if (out_r0 + 48u < rows) { float v = (v3); if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_bf16[sb + (rshift ? rot_idx(out_r0 + 48u, rshift, rows) : (out_r0 + 48u))] = f32_to_bf16_rne(v); } \
            } \
        } while (0)
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = wm0 + i * 2u + half;
            STORE_M128_BF16(m0, vc00[i], vc01[i], vc02[i], vc03[i]);
            if (active1) STORE_M128_BF16(m0 + 16u, vc10[i], vc11[i], vc12[i], vc13[i]);
        }
        #undef STORE_M128_BF16
    } else {
        float* out_f32 = reinterpret_cast<float*>(out_raw);
        #define STORE_M128_F32(m_idx, v0, v1, v2, v3) do { \
            if ((m_idx) < nb) { \
                uint64_t sb = static_cast<uint64_t>(sh_slots[(m_idx)]) * rows; \
                if (out_r0 < rows) { float v = (v0); if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_f32[sb + out_r0] = v; } \
                if (out_r0 + 16u < rows) { float v = (v1); if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_f32[sb + out_r0 + 16u] = v; } \
                if (out_r0 + 32u < rows) { float v = (v2); if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_f32[sb + out_r0 + 32u] = v; } \
                if (out_r0 + 48u < rows) { float v = (v3); if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp); out_f32[sb + out_r0 + 48u] = v; } \
            } \
        } while (0)
        #pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = wm0 + i * 2u + half;
            STORE_M128_F32(m0, vc00[i], vc01[i], vc02[i], vc03[i]);
            if (active1) STORE_M128_F32(m0 + 16u, vc10[i], vc11[i], vc12[i], vc13[i]);
        }
        #undef STORE_M128_F32
    }
}

// 46. Device-position (`d_pos`) DSA cache writer (with optional per-128 UE8M0 FP8 round-trip).
//     Grid: (ceil(batch * dim / 128), 1, 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_dsa_cache_write_dpos(
    const float* __restrict__ src,
    float* __restrict__ cache,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t pos_offset,
    uint32_t batch,
    uint32_t dim,
    uint32_t do_fp8_128,
    float amax_floor
) {
    uint32_t start_pos = (pos_ptr != nullptr ? *pos_ptr : 0u) + pos_offset;
    uint32_t total = batch * dim;
    if (do_fp8_128 != 0u) {
        uint32_t g = blockIdx.x;
        uint32_t tid = threadIdx.x;
        uint32_t n_groups = total >> 7;
        if (g >= n_groups) return;
        uint64_t src_off = static_cast<uint64_t>(g) * 128u + tid;
        uint64_t dst_off = static_cast<uint64_t>(start_pos) * dim + src_off;
        float v = src[src_off];
        float am = fabsf(v);
        __shared__ float sh_max[4];
        uint32_t wave = tid >> 5;
        uint32_t lane = tid & 31u;
        am = warp_max(am);
        if (lane == 0u) sh_max[wave] = am;
        __syncthreads();
        if (tid == 0u) {
            float m = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
            m = fmaxf(m, amax_floor);
            sh_max[0] = (m > 0.0f) ? ue8m0_ceil_scale(m / 448.0f) : 0.0f;
        }
        __syncthreads();
        float sc = sh_max[0];
        cache[dst_off] = (sc > 0.0f) ? (f32_to_e4m3_dequant(v / sc) * sc) : 0.0f;
    } else {
        uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total) return;
        cache[static_cast<uint64_t>(start_pos) * dim + idx] = src[idx];
    }
}

// 47. Device-position (`d_pos`) DSA sparse MQA attention (HIP Graph capturable across all pos!).
//     Grid: (n_heads, batch, 1), Block: (256, 1, 1) (8 Wave32 waves per head).
extern "C" __global__ void nemochonk_dsa_sparse_mqa_dpos(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const uint32_t* __restrict__ selected,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t pos_offset,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t topk,
    uint32_t n_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim
) {
    uint32_t hq = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (hq >= n_heads || b >= batch) return;
    uint32_t seq_len = (pos_ptr != nullptr ? *pos_ptr : 0u) + pos_offset + b + 1u;
    uint32_t n_sel = (seq_len < topk) ? seq_len : topk;
    bool use_sel = (seq_len > topk) && (selected != nullptr);

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    constexpr uint32_t NWAVES = 8u;
    uint32_t kv_ratio = n_heads / n_kv_heads;
    uint32_t hkv = hq / kv_ratio;
    uint64_t kv_stride = static_cast<uint64_t>(n_kv_heads) * head_dim;
    uint64_t q_stride = static_cast<uint64_t>(n_heads) * head_dim;
    float scale = rsqrtf(static_cast<float>(head_dim));

    __shared__ float sh_q[256];
    __shared__ float sh_max[8];
    __shared__ float sh_sum[8];
    __shared__ float sh_out[8 * 256];

    const float* qh = q + static_cast<uint64_t>(b) * q_stride + static_cast<uint64_t>(hq) * head_dim;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) sh_q[d] = qh[d];
    __syncthreads();

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* sel_b = use_sel ? (selected + static_cast<uint64_t>(b) * topk) : nullptr;

    for (uint32_t i = wave; i < n_sel; i += NWAVES) {
        uint32_t t = use_sel ? sel_b[i] : i;
        const float* kh = k_cache + static_cast<uint64_t>(t) * kv_stride + static_cast<uint64_t>(hkv) * head_dim;
        const float* vh = v_cache + static_cast<uint64_t>(t) * kv_stride + static_cast<uint64_t>(hkv) * head_dim;
        float dot = 0.0f;
        for (uint32_t d = lane; d < head_dim; d += WARP) dot += sh_q[d] * kh[d];
        dot = __shfl(warp_sum(dot), 0, WARP) * scale;
        float new_m = fmaxf(m_w, dot);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - new_m);
        float beta = expf(dot - new_m);
        l_w = l_w * alpha + beta;
        m_w = new_m;
        uint32_t slot = 0u;
        for (uint32_t d = lane; d < head_dim; d += WARP) {
            o_reg[slot] = o_reg[slot] * alpha + beta * vh[d];
            slot += 1u;
        }
    }

    if (lane == 0u) {
        sh_max[wave] = m_w;
        sh_sum[wave] = l_w;
    }
    {
        uint32_t slot = 0u;
        for (uint32_t d = lane; d < head_dim; d += WARP) {
            sh_out[wave * head_dim + d] = o_reg[slot];
            slot += 1u;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float gm = -INFINITY;
        for (uint32_t w = 0; w < NWAVES; ++w) gm = fmaxf(gm, sh_max[w]);
        float gl = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) {
            float factor = (sh_sum[w] == 0.0f) ? 0.0f : expf(sh_max[w] - gm);
            sh_max[w] = factor;
            gl += sh_sum[w] * factor;
        }
        sh_sum[0] = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
    }
    __syncthreads();

    float inv_gl = sh_sum[0];
    float* oh = out + static_cast<uint64_t>(b) * q_stride + static_cast<uint64_t>(hq) * head_dim;
    for (uint32_t d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (uint32_t w = 0; w < NWAVES; ++w) acc += sh_out[w * head_dim + d] * sh_max[w];
        oh[d] = acc * inv_gl;
    }
}

// 48. Deinterleave a fused `[batch, total_cols]` matmul output into up to 6 contiguous `[batch, d_i]`
//     buffers (used when `batch > 1`; uses coalesced `float4` when all `d_i` are multiples of 4).
//     Grid: (ceil(units / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_deinterleave_6(
    const float* __restrict__ src,
    float* __restrict__ dst0, uint32_t d0,
    float* __restrict__ dst1, uint32_t d1,
    float* __restrict__ dst2, uint32_t d2,
    float* __restrict__ dst3, uint32_t d3,
    float* __restrict__ dst4, uint32_t d4,
    float* __restrict__ dst5, uint32_t d5,
    uint32_t batch,
    uint32_t total_cols
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b = blockIdx.y;
    if (b >= batch) return;
    if (((d0 | d1 | d2 | d3 | d4 | d5) & 3u) == 0u) {
        uint32_t tot4 = total_cols >> 2;
        if (i >= tot4) return;
        float4 v = reinterpret_cast<const float4*>(src)[static_cast<uint64_t>(b) * tot4 + i];
        uint32_t off = i;
        uint32_t n0 = d0 >> 2;
        if (off < n0) { reinterpret_cast<float4*>(dst0)[static_cast<uint64_t>(b) * n0 + off] = v; return; }
        off -= n0;
        uint32_t n1 = d1 >> 2;
        if (off < n1) { reinterpret_cast<float4*>(dst1)[static_cast<uint64_t>(b) * n1 + off] = v; return; }
        off -= n1;
        uint32_t n2 = d2 >> 2;
        if (off < n2) { reinterpret_cast<float4*>(dst2)[static_cast<uint64_t>(b) * n2 + off] = v; return; }
        off -= n2;
        uint32_t n3 = d3 >> 2;
        if (off < n3) { reinterpret_cast<float4*>(dst3)[static_cast<uint64_t>(b) * n3 + off] = v; return; }
        off -= n3;
        uint32_t n4 = d4 >> 2;
        if (off < n4) { reinterpret_cast<float4*>(dst4)[static_cast<uint64_t>(b) * n4 + off] = v; return; }
        off -= n4;
        uint32_t n5 = d5 >> 2;
        if (off < n5) { reinterpret_cast<float4*>(dst5)[static_cast<uint64_t>(b) * n5 + off] = v; }
        return;
    }
    if (i >= total_cols) return;
    float v = src[static_cast<uint64_t>(b) * total_cols + i];
    uint32_t off = i;
    if (off < d0) { dst0[static_cast<uint64_t>(b) * d0 + off] = v; return; }
    off -= d0;
    if (off < d1) { dst1[static_cast<uint64_t>(b) * d1 + off] = v; return; }
    off -= d1;
    if (off < d2) { dst2[static_cast<uint64_t>(b) * d2 + off] = v; return; }
    off -= d2;
    if (off < d3) { dst3[static_cast<uint64_t>(b) * d3 + off] = v; return; }
    off -= d3;
    if (off < d4) { dst4[static_cast<uint64_t>(b) * d4 + off] = v; return; }
    off -= d4;
    if (off < d5) { dst5[static_cast<uint64_t>(b) * d5 + off] = v; }
}

// 49. Two-stage parallel argmax over `[batch, vocab_size]` FP32 logits (64 blocks/row -> ~0.015 ms).
//     Stage 1 Grid: (64, batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_argmax_part(
    const float* __restrict__ logits,
    float* __restrict__ part_v,
    uint32_t* __restrict__ part_i,
    uint32_t batch,
    uint32_t vocab_size
) {
    uint32_t blk = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_v[8];
    __shared__ uint32_t sh_i[8];

    const float* lb = logits + static_cast<uint64_t>(b) * vocab_size;
    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blk * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = lb[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    for (int off = WARP / 2; off > 0; off >>= 1) {
        float ov = __shfl_down(best_v, off, WARP);
        uint32_t oi = __shfl_down(best_i, off, WARP);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sh_v[wave] = best_v;
        sh_i[wave] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = -INFINITY;
        uint32_t bi = 0xFFFFFFFFu;
        for (uint32_t w = 0; w < 8u; ++w) {
            if (sh_v[w] > bv || (sh_v[w] == bv && sh_i[w] < bi)) {
                bv = sh_v[w];
                bi = sh_i[w];
            }
        }
        uint32_t out_idx = b * gridDim.x + blk;
        part_v[out_idx] = bv;
        part_i[out_idx] = bi;
    }
}

// 50. Stage 2 parallel argmax reduction across 64 partial maxima.
//     Grid: (batch, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void nemochonk_argmax_reduce(
    const float* __restrict__ part_v,
    const uint32_t* __restrict__ part_i,
    uint32_t* __restrict__ out_tokens,
    uint32_t batch,
    uint32_t num_parts
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_v[2];
    __shared__ uint32_t sh_i[2];

    float best_v = -INFINITY;
    uint32_t best_i = 0xFFFFFFFFu;
    if (tid < num_parts) {
        uint32_t idx = b * num_parts + tid;
        best_v = part_v[idx];
        best_i = part_i[idx];
    }
    for (int off = WARP / 2; off > 0; off >>= 1) {
        float ov = __shfl_down(best_v, off, WARP);
        uint32_t oi = __shfl_down(best_i, off, WARP);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        sh_v[wave] = best_v;
        sh_i[wave] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv = sh_v[0];
        uint32_t bi = sh_i[0];
        if (sh_v[1] > bv || (sh_v[1] == bv && sh_i[1] < bi)) {
            bi = sh_i[1];
        }
        out_tokens[b] = bi;
    }
}

// 50b. Two-stage parallel top-2 argmax reporting `(top1_token, top1 - top2)` logit margin for
//      adaptive confidence-gated MTP drafting (zero extra DRAM pass over vocab logits).
//      Stage 1 Grid: (64, batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_argmax_part_top2(
    const float* __restrict__ logits,
    float* __restrict__ part_v1,
    uint32_t* __restrict__ part_i1,
    float* __restrict__ part_v2,
    uint32_t batch,
    uint32_t vocab_size
) {
    uint32_t blk = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_v1[8];
    __shared__ uint32_t sh_i1[8];
    __shared__ float sh_v2[8];

    const float* lb = logits + static_cast<uint64_t>(b) * vocab_size;
    float v1 = -INFINITY;
    uint32_t i1 = 0xFFFFFFFFu;
    float v2 = -INFINITY;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blk * blockDim.x + tid; i < vocab_size; i += stride) {
        float v = lb[i];
        if (v > v1 || (v == v1 && i < i1)) {
            v2 = v1;
            v1 = v;
            i1 = i;
        } else if (v > v2) {
            v2 = v;
        }
    }
    for (int off = WARP / 2; off > 0; off >>= 1) {
        float ov1 = __shfl_down(v1, off, WARP);
        uint32_t oi1 = __shfl_down(i1, off, WARP);
        float ov2 = __shfl_down(v2, off, WARP);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
            v2 = fmaxf(v1, ov2);
            v1 = ov1;
            i1 = oi1;
        } else if (ov1 > v2) {
            v2 = ov1;
        }
    }
    if (lane == 0u) {
        sh_v1[wave] = v1;
        sh_i1[wave] = i1;
        sh_v2[wave] = v2;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = -INFINITY;
        uint32_t bi1 = 0xFFFFFFFFu;
        float bv2 = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            float cv1 = sh_v1[w];
            uint32_t ci1 = sh_i1[w];
            float cv2 = sh_v2[w];
            if (cv1 > bv1 || (cv1 == bv1 && ci1 < bi1)) {
                bv2 = fmaxf(bv1, cv2);
                bv1 = cv1;
                bi1 = ci1;
            } else if (cv1 > bv2) {
                bv2 = cv1;
            }
        }
        uint32_t out_idx = b * gridDim.x + blk;
        part_v1[out_idx] = bv1;
        part_i1[out_idx] = bi1;
        part_v2[out_idx] = bv2;
    }
}

// 50c. Stage 2 top-2 argmax reduction across 64 partial pairs -> `(out_tokens[b], out_margins[b])`.
//      Grid: (batch, 1, 1), Block: (64, 1, 1).
extern "C" __global__ void nemochonk_argmax_reduce_top2(
    const float* __restrict__ part_v1,
    const uint32_t* __restrict__ part_i1,
    const float* __restrict__ part_v2,
    uint32_t* __restrict__ out_tokens,
    float* __restrict__ out_margins,
    uint32_t batch,
    uint32_t num_parts
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_v1[2];
    __shared__ uint32_t sh_i1[2];
    __shared__ float sh_v2[2];

    float v1 = -INFINITY;
    uint32_t i1 = 0xFFFFFFFFu;
    float v2 = -INFINITY;
    if (tid < num_parts) {
        uint32_t idx = b * num_parts + tid;
        v1 = part_v1[idx];
        i1 = part_i1[idx];
        v2 = part_v2[idx];
    }
    for (int off = WARP / 2; off > 0; off >>= 1) {
        float ov1 = __shfl_down(v1, off, WARP);
        uint32_t oi1 = __shfl_down(i1, off, WARP);
        float ov2 = __shfl_down(v2, off, WARP);
        if (ov1 > v1 || (ov1 == v1 && oi1 < i1)) {
            v2 = fmaxf(v1, ov2);
            v1 = ov1;
            i1 = oi1;
        } else if (ov1 > v2) {
            v2 = ov1;
        }
    }
    if (lane == 0u) {
        sh_v1[wave] = v1;
        sh_i1[wave] = i1;
        sh_v2[wave] = v2;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv1 = sh_v1[0];
        uint32_t bi1 = sh_i1[0];
        float bv2 = sh_v2[0];
        if (sh_v1[1] > bv1 || (sh_v1[1] == bv1 && sh_i1[1] < bi1)) {
            bv2 = fmaxf(bv1, sh_v2[1]);
            bv1 = sh_v1[1];
            bi1 = sh_i1[1];
        } else if (sh_v1[1] > bv2) {
            bv2 = sh_v1[1];
        }
        out_tokens[b] = bi1;
        out_margins[b] = isfinite(bv2) ? (bv1 - bv2) : 100.0f;
    }
}

// 51. 2D-parallel prefill causal conv1d + SiLU (`batch >= 32`, `!save_snapshots`):
//     reads frozen `old_history` (`[channels, taps]`) so all `(channel, b_tile)` workgroups run
//     across all 40 CUs simultaneously; the last `b_tile` updates `history` for future chunks.
//     Grid: (ceil(channels / 256), ceil(batch / 16), 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_gdp_conv1d_silu_prefill(
    const float* __restrict__ old_history,
    float* __restrict__ history,
    const float* __restrict__ x,
    const float* __restrict__ weight,
    float* __restrict__ out,
    uint32_t channels,
    uint32_t kernel,
    uint32_t batch
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t b0 = blockIdx.y * 16u;
    if (c >= channels || b0 >= batch) return;
    uint32_t b_end = (b0 + 16u < batch) ? (b0 + 16u) : batch;
    uint32_t taps = kernel - 1u;
    const float* w = weight + static_cast<uint64_t>(c) * kernel;
    const float* oh = old_history + static_cast<uint64_t>(c) * taps;

    if (kernel == 4u) {
        float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
        int32_t sb0 = static_cast<int32_t>(b0) - 3;
        int32_t sb1 = static_cast<int32_t>(b0) - 2;
        int32_t sb2 = static_cast<int32_t>(b0) - 1;
        float h0 = (sb0 < 0) ? oh[static_cast<uint32_t>(sb0 + 3)] : x[static_cast<uint64_t>(sb0) * channels + c];
        float h1 = (sb1 < 0) ? oh[static_cast<uint32_t>(sb1 + 3)] : x[static_cast<uint64_t>(sb1) * channels + c];
        float h2 = (sb2 < 0) ? oh[static_cast<uint32_t>(sb2 + 3)] : x[static_cast<uint64_t>(sb2) * channels + c];
        for (uint32_t b = b0; b < b_end; ++b) {
            float xv = x[static_cast<uint64_t>(b) * channels + c];
            float sum = w0 * h0 + w1 * h1 + w2 * h2 + w3 * xv;
            out[static_cast<uint64_t>(b) * channels + c] = siluf_f32(sum);
            h0 = h1;
            h1 = h2;
            h2 = xv;
        }
        if (b_end == batch) {
            float* nh = history + static_cast<uint64_t>(c) * 3u;
            nh[0] = h0;
            nh[1] = h1;
            nh[2] = h2;
        }
        return;
    }

    float w_reg[8];
    for (uint32_t j = 0; j < kernel; ++j) w_reg[j] = w[j];

    for (uint32_t b = b0; b < b_end; ++b) {
        float sum = 0.0f;
        for (uint32_t j = 0; j < taps; ++j) {
            int32_t src_b = static_cast<int32_t>(b) - static_cast<int32_t>(taps - j);
            float xv = (src_b < 0)
                ? oh[static_cast<uint32_t>(src_b + static_cast<int32_t>(taps))]
                : x[static_cast<uint64_t>(src_b) * channels + c];
            sum += w_reg[j] * xv;
        }
        sum += w_reg[taps] * x[static_cast<uint64_t>(b) * channels + c];
        out[static_cast<uint64_t>(b) * channels + c] = siluf_f32(sum);
    }

    if (b_end == batch && taps > 0u) {
        float* nh = history + static_cast<uint64_t>(c) * taps;
        for (uint32_t j = 0; j < taps; ++j) {
            nh[j] = x[static_cast<uint64_t>(batch - taps + j) * channels + c];
        }
    }
}

// 52. Pre-normalize Q, K (x3), decay, and beta (x3) in-place across all `(batch, heads)`
//     BEFORE `nemochonk_gdp_prefill_split` so the 16 row-groups never repeat `expf`/`softplus`/
//     `rsqrtf`/`warp_sum` 16 times per token (`n_qk_heads == n_v_heads, qk_dim == 128, nh == 3`).
//     Grid: (batch, heads_v, 1), Block: (128, 1, 1) (4 waves: wave 0 = q, waves 1..3 = k[0..2]).
// 52a. Vectorized (`float4`) pre-normalization for GDP prefill (`q`, `k[0..2]`, `decay`, `beta[0..2]`):
//      Grid: (heads_v, batch, 1) (contiguous in memory within each token!), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_gdp_prep_prefill(
    float* __restrict__ q_all,
    float* __restrict__ k_all,
    float* __restrict__ decay_all,
    float* __restrict__ beta_all,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    uint32_t heads_v,
    uint32_t batch
) {
    uint32_t hv = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (b >= batch || hv >= heads_v) return;
    uint32_t wave = threadIdx.x >> 5; // 0..3
    uint32_t lane = threadIdx.x & 31u;

    if (wave == 0u) {
        if (lane == 0u) {
            uint64_t di = static_cast<uint64_t>(b) * heads_v + hv;
            float a_val = -expf(a_log[hv]);
            decay_all[di] = expf(a_val * softplus_f32(decay_all[di] + dt_bias[hv]));
            uint64_t bi = (static_cast<uint64_t>(b) * heads_v + hv) * 3u;
            beta_all[bi + 0u] = sigmoidf_f32(beta_all[bi + 0u]);
            beta_all[bi + 1u] = sigmoidf_f32(beta_all[bi + 1u]);
            beta_all[bi + 2u] = sigmoidf_f32(beta_all[bi + 2u]);
        }
        float4* q4 = reinterpret_cast<float4*>(q_all + (static_cast<uint64_t>(b) * heads_v + hv) * 128u);
        float4 qv = q4[lane];
        float ss = qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w;
        float inv_q = __shfl(rsqrtf(warp_sum(ss) + 1e-6f) * rsqrtf(128.0f), 0, WARP);
        q4[lane] = make_float4(qv.x * inv_q, qv.y * inv_q, qv.z * inv_q, qv.w * inv_q);
    } else {
        uint32_t u = wave - 1u;
        float4* k4 = reinterpret_cast<float4*>(k_all + ((static_cast<uint64_t>(b) * heads_v + hv) * 3u + u) * 128u);
        float4 kv = k4[lane];
        float ss = kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w;
        float inv_k = __shfl(rsqrtf(warp_sum(ss) + 1e-6f), 0, WARP);
        k4[lane] = make_float4(kv.x * inv_k, kv.y * inv_k, kv.z * inv_k, kv.w * inv_k);
    }
}

// 52b. Zero-barrier, zero-transcendental, `float4`-vectorized split-row GDP prefill recurrence:
//      Grid: (16, heads_v, 1) (`rg = blockIdx.x` so all 16 row-groups of head `hv` run together and
//      broadcast `q`/`k` out of L2!), Block: (32, 1, 1).
extern "C" __global__ void nemochonk_gdp_prefill_split(
    float* __restrict__ recurrent,
    const float* __restrict__ q_all,
    const float* __restrict__ k_all,
    const float* __restrict__ v_all,
    const float* __restrict__ gate_all,
    const float* __restrict__ decay_all,
    const float* __restrict__ beta_all,
    float* __restrict__ gated_out,
    uint32_t heads_v,
    uint32_t batch
) {
    uint32_t rg = blockIdx.x; // 0..15 (4 rows per block -> 64 rows total)
    uint32_t hv = blockIdx.y;
    if (hv >= heads_v || rg >= 16u) return;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t dv0 = rg * 4u;

    float* S = recurrent + static_cast<uint64_t>(hv) * (64u * 128u);
    uint64_t q_stride = static_cast<uint64_t>(heads_v) * 128u;
    uint64_t k_stride = static_cast<uint64_t>(heads_v) * (3u * 128u);
    uint64_t v_stride = static_cast<uint64_t>(heads_v) * (3u * 64u);
    uint64_t o_stride = static_cast<uint64_t>(heads_v) * 64u;
    uint64_t b_stride = static_cast<uint64_t>(heads_v) * 3u;

    float4 s_reg[4];
    #pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        s_reg[r] = reinterpret_cast<const float4*>(S + static_cast<uint64_t>(dv0 + r) * 128u)[lane];
    }

    for (uint32_t b = 0; b < batch; ++b) {
        const float4* q4 = reinterpret_cast<const float4*>(q_all + static_cast<uint64_t>(b) * q_stride + hv * 128u);
        const float* k = k_all + static_cast<uint64_t>(b) * k_stride + (hv * 3u) * 128u;
        const float* v = v_all + static_cast<uint64_t>(b) * v_stride + (hv * 3u) * 64u;
        float4 g4 = *reinterpret_cast<const float4*>(gate_all + static_cast<uint64_t>(b) * o_stride + hv * 64u + dv0);
        float decay = decay_all[static_cast<uint64_t>(b) * heads_v + hv];
        const float* beta_b = beta_all + static_cast<uint64_t>(b) * b_stride + hv * 3u;
        float4* go4 = reinterpret_cast<float4*>(gated_out + static_cast<uint64_t>(b) * o_stride + hv * 64u + dv0);

        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            s_reg[r].x *= decay; s_reg[r].y *= decay; s_reg[r].z *= decay; s_reg[r].w *= decay;
        }

        #pragma unroll 1
        for (uint32_t u = 0; u < 3u; ++u) {
            float4 kh = reinterpret_cast<const float4*>(k + u * 128u)[lane];
            float4 v4 = *reinterpret_cast<const float4*>(v + u * 64u + dv0);
            float vv[4] = {v4.x, v4.y, v4.z, v4.w};
            float beta = beta_b[u];

            #pragma unroll
            for (uint32_t r = 0; r < 4u; ++r) {
                float vp = s_reg[r].x * kh.x + s_reg[r].y * kh.y + s_reg[r].z * kh.z + s_reg[r].w * kh.w;
                vp = warp_sum(vp);
                float delta = __shfl(beta * (vv[r] - vp), 0, WARP);
                s_reg[r].x += delta * kh.x;
                s_reg[r].y += delta * kh.y;
                s_reg[r].z += delta * kh.z;
                s_reg[r].w += delta * kh.w;
            }
        }

        float4 qh = q4[lane];
        float out_v[4];
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            float acc = s_reg[r].x * qh.x + s_reg[r].y * qh.y + s_reg[r].z * qh.z + s_reg[r].w * qh.w;
            out_v[r] = warp_sum(acc);
        }
        if (lane == 0u) {
            *go4 = make_float4(
                out_v[0] * siluf_f32(g4.x),
                out_v[1] * siluf_f32(g4.y),
                out_v[2] * siluf_f32(g4.z),
                out_v[3] * siluf_f32(g4.w)
            );
        }
    }

    #pragma unroll
    for (uint32_t r = 0; r < 4u; ++r) {
        reinterpret_cast<float4*>(S + static_cast<uint64_t>(dv0 + r) * 128u)[lane] = s_reg[r];
    }
}

// 55. Vectorized FP32 -> BF16 (RNE) conversion for WMMA activation pre-casting (`n % 8 == 0` fast path).
//     Grid: (ceil(units / 256), 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_f32_to_bf16(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t n
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 7u) == 0u) {
        uint32_t n8 = n >> 3;
        if (idx >= n8) return;
        const float4* s4 = reinterpret_cast<const float4*>(src) + static_cast<uint64_t>(idx) * 2u;
        float4 v0 = s4[0];
        float4 v1 = s4[1];
        uint4 p;
        p.x = pack_bf16_pair(v0.x, v0.y);
        p.y = pack_bf16_pair(v0.z, v0.w);
        p.z = pack_bf16_pair(v1.x, v1.y);
        p.w = pack_bf16_pair(v1.z, v1.w);
        reinterpret_cast<uint4*>(dst)[idx] = p;
        return;
    }
    if (idx < n) {
        dst[idx] = f32_to_bf16_rne(src[idx]);
    }
}

// 53. Per-head in-place RMSNorm epilogue for `nemochonk_gdp_prefill_split` (`v_dim == 64`):
//     1 Wave32 per `(b, hv)` -> 2 floats/lane, ZERO `__syncthreads()`!
//     Grid: (batch, ceil(heads_v / 4), 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_gdp_post_norm_batch(
    float* __restrict__ x_inout,
    const float* __restrict__ o_norm_w,
    uint32_t heads_v,
    uint32_t batch,
    float eps
) {
    uint32_t b = blockIdx.x;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t hv = blockIdx.y * 4u + wave;
    if (b >= batch || hv >= heads_v) return;
    uint64_t base = static_cast<uint64_t>(b) * (heads_v * 64u) + hv * 64u;
    uint32_t w_base = hv * 64u;
    float v0 = x_inout[base + lane];
    float v1 = x_inout[base + lane + 32u];
    float ss = warp_sum(v0 * v0 + v1 * v1);
    float sc = __shfl(rsqrtf(ss * (1.0f / 64.0f) + eps), 0, WARP);
    x_inout[base + lane] = v0 * sc * o_norm_w[w_base + lane];
    x_inout[base + lane + 32u] = v1 * sc * o_norm_w[w_base + lane + 32u];
}

// 53b. Zero-copy strided GDP conv1d(k=4)+SiLU + per-head L2-norm + log-decay/beta prep into
//      contiguous head-major BF16 (`q_hm`, `k_hm`, `v_hm`) and FP32 (`ld_hm`, `bt_hm`) buffers.
//      Reads directly from `fused_out[batch, fused_stride]` (eliminating `deinterleave_6`, 3 separate
//      conv1d launches, and `gdp_prep_prefill`). Requires `n_qk_heads == n_v_heads`, `qk_dim == 128`,
//      `v_dim == 64`, `num_householder == 3`, `conv_kernel_size == 4`, `batch >= 3`.
//      Grid: (heads_v, ceil(batch / 16), 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_gdp_conv1d_prep_hm(
    const float* __restrict__ fused_out,
    const float* __restrict__ q_hist_in,
    const float* __restrict__ k_hist_in,
    const float* __restrict__ v_hist_in,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ q_hist_out,
    float* __restrict__ k_hist_out,
    float* __restrict__ v_hist_out,
    uint16_t* __restrict__ q_hm,
    uint16_t* __restrict__ k_hm,
    uint16_t* __restrict__ v_hm,
    float* __restrict__ ld_hm,
    float* __restrict__ bt_hm,
    uint32_t heads_v,
    uint32_t batch,
    uint32_t fused_stride
) {
    uint32_t hv = blockIdx.x;
    uint32_t b0 = blockIdx.y * 16u;
    if (hv >= heads_v || b0 >= batch) return;
    uint32_t b_end = (b0 + 16u < batch) ? (b0 + 16u) : batch;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;

    uint32_t q_off = 0u;
    uint32_t k_off = heads_v * 128u;
    uint32_t v_off = k_off + heads_v * 384u;
    uint32_t gate_off = v_off + heads_v * 192u;
    uint32_t dec_off = gate_off + heads_v * 64u;
    uint32_t bet_off = dec_off + heads_v;

    if (wave == 0u) {
        uint32_t ch0 = hv * 128u + lane * 4u;
        float w0[4], w1[4], w2[4], w3[4];
        float h0[4], h1[4], h2[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            uint32_t c = ch0 + j;
            const float* wc = q_conv_w + static_cast<uint64_t>(c) * 4u;
            w0[j] = wc[0]; w1[j] = wc[1]; w2[j] = wc[2]; w3[j] = wc[3];
            for (int tap = 0; tap < 3; ++tap) {
                int src_t = static_cast<int>(b0) - (3 - tap);
                float val = (src_t < 0)
                    ? q_hist_in[static_cast<uint64_t>(c) * 3u + static_cast<uint32_t>(src_t + 3)]
                    : fused_out[static_cast<uint64_t>(src_t) * fused_stride + q_off + c];
                if (tap == 0) h0[j] = val; else if (tap == 1) h1[j] = val; else h2[j] = val;
            }
        }
        float a_val = (lane == 0u) ? (-expf(a_log[hv])) : 0.0f;
        float dtb = (lane == 0u) ? dt_bias[hv] : 0.0f;
        uint16_t* q_dst = q_hm + static_cast<uint64_t>(hv) * batch * 128u;
        float* ld_dst = ld_hm + static_cast<uint64_t>(hv) * batch;
        float* bt_dst = bt_hm + static_cast<uint64_t>(hv) * batch * 3u;

        for (uint32_t t = b0; t < b_end; ++t) {
            uint64_t row = static_cast<uint64_t>(t) * fused_stride;
            float4 cur = *reinterpret_cast<const float4*>(fused_out + row + q_off + ch0);
            float x[4] = {cur.x, cur.y, cur.z, cur.w};
            float y[4];
            float ss = 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                float s = w0[j] * h0[j] + w1[j] * h1[j] + w2[j] * h2[j] + w3[j] * x[j];
                y[j] = siluf_f32(s);
                ss += y[j] * y[j];
                h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = x[j];
            }
            float inv = __shfl(rsqrtf(warp_sum(ss) + 1e-6f) * rsqrtf(128.0f), 0, WARP);
            uint16_t* dst_t = q_dst + static_cast<uint64_t>(t) * 128u + lane * 4u;
            *reinterpret_cast<uint2*>(dst_t) = make_uint2(
                pack_bf16_pair(y[0] * inv, y[1] * inv),
                pack_bf16_pair(y[2] * inv, y[3] * inv)
            );
            if (lane == 0u) {
                ld_dst[t] = a_val * softplus_f32(fused_out[row + dec_off + hv] + dtb);
                const float* bp = fused_out + row + bet_off + hv * 3u;
                bt_dst[t * 3u + 0u] = sigmoidf_f32(bp[0]);
                bt_dst[t * 3u + 1u] = sigmoidf_f32(bp[1]);
                bt_dst[t * 3u + 2u] = sigmoidf_f32(bp[2]);
            }
        }
        if (b_end == batch) {
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                float* ho = q_hist_out + static_cast<uint64_t>(ch0 + j) * 3u;
                ho[0] = h0[j]; ho[1] = h1[j]; ho[2] = h2[j];
            }
        }
    } else {
        uint32_t u = wave - 1u;
        uint32_t kch0 = (hv * 3u + u) * 128u + lane * 4u;
        uint32_t vch0 = (hv * 3u + u) * 64u + lane * 2u;
        float kw0[4], kw1[4], kw2[4], kw3[4], kh0[4], kh1[4], kh2[4];
        float vw0[2], vw1[2], vw2[2], vw3[2], vh0[2], vh1[2], vh2[2];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            uint32_t c = kch0 + j;
            const float* wc = k_conv_w + static_cast<uint64_t>(c) * 4u;
            kw0[j] = wc[0]; kw1[j] = wc[1]; kw2[j] = wc[2]; kw3[j] = wc[3];
            for (int tap = 0; tap < 3; ++tap) {
                int src_t = static_cast<int>(b0) - (3 - tap);
                float val = (src_t < 0)
                    ? k_hist_in[static_cast<uint64_t>(c) * 3u + static_cast<uint32_t>(src_t + 3)]
                    : fused_out[static_cast<uint64_t>(src_t) * fused_stride + k_off + c];
                if (tap == 0) kh0[j] = val; else if (tap == 1) kh1[j] = val; else kh2[j] = val;
            }
        }
        #pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            uint32_t c = vch0 + j;
            const float* wc = v_conv_w + static_cast<uint64_t>(c) * 4u;
            vw0[j] = wc[0]; vw1[j] = wc[1]; vw2[j] = wc[2]; vw3[j] = wc[3];
            for (int tap = 0; tap < 3; ++tap) {
                int src_t = static_cast<int>(b0) - (3 - tap);
                float val = (src_t < 0)
                    ? v_hist_in[static_cast<uint64_t>(c) * 3u + static_cast<uint32_t>(src_t + 3)]
                    : fused_out[static_cast<uint64_t>(src_t) * fused_stride + v_off + c];
                if (tap == 0) vh0[j] = val; else if (tap == 1) vh1[j] = val; else vh2[j] = val;
            }
        }
        uint16_t* k_dst = k_hm + static_cast<uint64_t>(hv) * batch * 384u;
        uint16_t* v_dst = v_hm + static_cast<uint64_t>(hv) * batch * 192u;
        for (uint32_t t = b0; t < b_end; ++t) {
            uint64_t row = static_cast<uint64_t>(t) * fused_stride;
            float4 curk = *reinterpret_cast<const float4*>(fused_out + row + k_off + kch0);
            float xk[4] = {curk.x, curk.y, curk.z, curk.w};
            float yk[4];
            float ss = 0.0f;
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                float s = kw0[j] * kh0[j] + kw1[j] * kh1[j] + kw2[j] * kh2[j] + kw3[j] * xk[j];
                yk[j] = siluf_f32(s);
                ss += yk[j] * yk[j];
                kh0[j] = kh1[j]; kh1[j] = kh2[j]; kh2[j] = xk[j];
            }
            float inv = __shfl(rsqrtf(warp_sum(ss) + 1e-6f), 0, WARP);
            *reinterpret_cast<uint2*>(k_dst + (static_cast<uint64_t>(t) * 3u + u) * 128u + lane * 4u) = make_uint2(
                pack_bf16_pair(yk[0] * inv, yk[1] * inv),
                pack_bf16_pair(yk[2] * inv, yk[3] * inv)
            );

            float2 curv = *reinterpret_cast<const float2*>(fused_out + row + v_off + vch0);
            float xv[2] = {curv.x, curv.y};
            float yv[2];
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                float s = vw0[j] * vh0[j] + vw1[j] * vh1[j] + vw2[j] * vh2[j] + vw3[j] * xv[j];
                yv[j] = siluf_f32(s);
                vh0[j] = vh1[j]; vh1[j] = vh2[j]; vh2[j] = xv[j];
            }
            *reinterpret_cast<uint32_t*>(v_dst + (static_cast<uint64_t>(t) * 3u + u) * 64u + lane * 2u) =
                pack_bf16_pair(yv[0], yv[1]);
        }
        if (b_end == batch) {
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                float* ho = k_hist_out + static_cast<uint64_t>(kch0 + j) * 3u;
                ho[0] = kh0[j]; ho[1] = kh1[j]; ho[2] = kh2[j];
            }
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                float* ho = v_hist_out + static_cast<uint64_t>(vch0 + j) * 3u;
                ho[0] = vh0[j]; ho[1] = vh1[j]; ho[2] = vh2[j];
            }
        }
    }
}

// 53c. Single-kernel all-in-LDS WMMA Chunked WY GDP prefill (`C = 16` tokens -> `N = 48` Householder
//      steps per chunk) with fused `silu(gate)` + per-head `o_norm` RMSNorm + optional BF16 output:
//      - Keeps all WY factors (`A`, `T`, `W`, `U`, `Attn`, `Vnew`, `Kdec`) inside 64 KB LDS (zero
//        intermediate DRAM allocations or writes!).
//      - Maintains FP32 recurrent state `S[64, 128]` in 4 `v8f32` accumulators per wave, matching
//        sequential FP32 `gdp_step` within ~2e-5 over 4,096 tokens.
//      Grid: (heads_v, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_gdp_wy_all_in_one_c16(
    float* __restrict__ recurrent,
    const uint16_t* __restrict__ q_hm,
    const uint16_t* __restrict__ k_hm,
    const uint16_t* __restrict__ v_hm,
    const float* __restrict__ gate_all,
    const float* __restrict__ ld_hm,
    const float* __restrict__ bt_hm,
    const float* __restrict__ o_norm_w,
    void* __restrict__ out_raw,
    uint32_t heads_v,
    uint32_t batch,
    uint32_t gate_stride,
    uint32_t gate_offset,
    float norm_eps,
    uint32_t out_is_bf16
) {
    uint32_t hv = blockIdx.x;
    if (hv >= heads_v) return;
    uint32_t tid = threadIdx.x, wave = tid >> 5, wm = wave >> 2, wn = wave & 3u;
    uint32_t lane = tid & 31u, rl = lane & 15u, half = lane >> 4;
    uint32_t wm0 = wm * 32u, wn0 = wn * 32u;

    __shared__ uint16_t sh_k[48][136];
    __shared__ uint16_t sh_q[16][136];
    __shared__ uint16_t sh_w[48][136];
    __shared__ uint16_t sh_U[48][64];
    __shared__ uint16_t sh_at[16][56];
    __shared__ float sh_G[48];
    __shared__ float sh_expG[48];
    __shared__ float sh_invExpG[48];
    __shared__ float sh_beta[48];
    __shared__ float sh_onw[64];
    __shared__ union {
        struct { float A[48][48]; uint16_t t_bf[48][56]; } p1;
        uint16_t s[64][136];
        struct { uint16_t vn[64][56]; uint16_t kd[128][56]; } p3;
        float out_f32[16][64];
    } u;

    if (tid < 64u) sh_onw[tid] = o_norm_w[hv * 64u + tid];
    float* S = recurrent + static_cast<uint64_t>(hv) * (64u * 128u);
    const uint16_t* q_h = q_hm + static_cast<uint64_t>(hv) * batch * 128u;
    const uint16_t* k_h = k_hm + static_cast<uint64_t>(hv) * batch * 384u;
    const uint16_t* v_h = v_hm + static_cast<uint64_t>(hv) * batch * 192u;
    const float* ld_h = ld_hm + static_cast<uint64_t>(hv) * batch;
    const float* bt_h = bt_hm + static_cast<uint64_t>(hv) * batch * 3u;
    uint64_t os = static_cast<uint64_t>(heads_v) * 64u;

    v8f32 vs00, vs01, vs10, vs11;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t r0 = wm0 + i * 2u + half;
        vs00[i] = S[r0 * 128u + wn0 + rl];
        vs01[i] = S[r0 * 128u + wn0 + 16u + rl];
        vs10[i] = S[(r0 + 16u) * 128u + wn0 + rl];
        vs11[i] = S[(r0 + 16u) * 128u + wn0 + 16u + rl];
    }

    uint32_t num_chunks = (batch + 15u) >> 4;
    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint32_t b0 = c * 16u;
        uint32_t c_len = (batch - b0 < 16u) ? (batch - b0) : 16u;
        uint32_t n_steps = c_len * 3u;

        if (tid == 0u) {
            float acc = 0.0f;
            for (uint32_t t = 0; t < 16u; ++t) {
                if (t < c_len) acc += ld_h[b0 + t];
                sh_G[t * 3u + 0u] = acc;
                sh_G[t * 3u + 1u] = acc;
                sh_G[t * 3u + 2u] = acc;
            }
        }
        if (tid < 48u) sh_beta[tid] = (tid < n_steps) ? bt_h[b0 * 3u + tid] : 0.0f;
        const uint4* k4 = reinterpret_cast<const uint4*>(k_h + static_cast<uint64_t>(b0) * 384u);
        for (uint32_t idx = tid; idx < 48u * 16u; idx += 256u) {
            uint32_t s = idx >> 4, d8 = idx & 15u;
            *reinterpret_cast<uint4*>(&sh_k[s][d8 * 8u]) = (s < n_steps) ? k4[idx] : make_uint4(0u, 0u, 0u, 0u);
        }
        {
            uint32_t t = tid >> 4, d8 = tid & 15u;
            const uint4* q4 = reinterpret_cast<const uint4*>(q_h + static_cast<uint64_t>(b0) * 128u);
            *reinterpret_cast<uint4*>(&sh_q[t][d8 * 8u]) = (t < c_len) ? q4[tid] : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        if (tid < 16u) {
            float g = sh_G[tid * 3u], eg = expf(g), ieg = expf(-g);
            sh_expG[tid * 3u + 0u] = eg; sh_expG[tid * 3u + 1u] = eg; sh_expG[tid * 3u + 2u] = eg;
            sh_invExpG[tid * 3u + 0u] = ieg; sh_invExpG[tid * 3u + 1u] = ieg; sh_invExpG[tid * 3u + 2u] = ieg;
        }
        __syncthreads();
        bool fast_exp = (sh_G[n_steps - 1u] > -40.0f);

        static constexpr uint8_t K_BI[6] = {0, 1, 1, 2, 2, 2};
        static constexpr uint8_t K_BJ[6] = {0, 0, 1, 0, 1, 2};
        if (wave < 6u) {
            uint32_t bi = K_BI[wave] * 16u, bj = K_BJ[wave] * 16u;
            v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 1
            for (uint32_t ks0 = 0; ks0 < 128u; ks0 += 16u) {
                v16bf16 va = load_v16bf16_lds(&sh_k[bi + rl][ks0]);
                v16bf16 vb = load_v16bf16_lds(&sh_k[bj + rl][ks0]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc);
            }
            uint32_t j = bj + rl;
            float ieg_j = sh_invExpG[j];
            for (uint32_t ii = 0; ii < 8u; ++ii) {
                uint32_t i = bi + ii * 2u + half;
                float ratio = fast_exp ? (sh_expG[i] * ieg_j) : expf(sh_G[i] - sh_G[j]);
                u.p1.A[i][j] = (j < i && i < n_steps) ? (sh_beta[i] * ratio * acc[ii]) : ((i == j) ? 1.0f : 0.0f);
            }
        }
        if (wave >= 6u || wave == 0u) {
            uint32_t kb = (wave == 0u) ? 2u : (wave - 6u);
            uint32_t bj = kb * 16u;
            v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 1
            for (uint32_t ks0 = 0; ks0 < 128u; ks0 += 16u) {
                v16bf16 va = load_v16bf16_lds(&sh_q[rl][ks0]);
                v16bf16 vb = load_v16bf16_lds(&sh_k[bj + rl][ks0]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc);
            }
            uint32_t j = bj + rl;
            float ieg_j = sh_invExpG[j];
            for (uint32_t ii = 0; ii < 8u; ++ii) {
                uint32_t t = ii * 2u + half;
                float ratio = fast_exp ? (sh_expG[t * 3u] * ieg_j) : expf(sh_G[t * 3u] - sh_G[j]);
                sh_at[t][j] = f32_to_bf16_rne((t < c_len && j <= t * 3u + 2u) ? (ratio * acc[ii]) : 0.0f);
            }
        }
        if (wave >= 1u && wave <= 3u) {
            static constexpr uint8_t U_BI[3] = {0, 0, 1};
            static constexpr uint8_t U_BJ[3] = {1, 2, 2};
            uint32_t bi = U_BI[wave - 1u] * 16u, bj = U_BJ[wave - 1u] * 16u;
            for (uint32_t idx = lane; idx < 256u; idx += 32u) u.p1.A[bi + (idx >> 4)][bj + (idx & 15u)] = 0.0f;
        }
        __syncthreads();

        if (wave < 3u) {
            uint32_t off = wave * 16u;
            for (uint32_t i = 1u; i < 16u; ++i) {
                if (lane < i) {
                    float sum = u.p1.A[off + i][off + lane];
                    for (uint32_t m = lane + 1u; m < i; ++m) sum += u.p1.A[off + i][off + m] * u.p1.A[off + m][off + lane];
                    u.p1.A[off + i][off + lane] = -sum;
                }
                __syncwarp();
            }
        }
        __syncthreads();
        {
            float (*tmp)[16][16] = reinterpret_cast<float (*)[16][16]>(u.p1.t_bf);
            uint32_t which = wave >> 2, bi = (which == 0u) ? 16u : 32u, bj = (which == 0u) ? 0u : 16u, sub_tid = tid & 127u;
            for (uint32_t idx = sub_tid; idx < 256u; idx += 128u) {
                uint32_t r = idx >> 4, col = idx & 15u; float s = 0.0f;
                for (uint32_t m = col; m < 16u; ++m) s += u.p1.A[bi + r][bj + m] * u.p1.A[bj + m][bj + col];
                tmp[which][r][col] = s;
            }
            __syncthreads();
            for (uint32_t idx = sub_tid; idx < 256u; idx += 128u) {
                uint32_t r = idx >> 4, col = idx & 15u; float s = 0.0f;
                for (uint32_t m = 0; m <= r; ++m) s += u.p1.A[bi + r][bi + m] * tmp[which][m][col];
                if (which == 0u) {
                    u.p1.A[16u + r][col] = -s;
                } else {
                    // Hold T21 in tmp[2] so original A21 stays intact for T20 = -T22 * (A20 * T00 + A21 * T10).
                    tmp[2][r][col] = -s;
                }
            }
            __syncthreads();
            {
                uint32_t r = tid >> 4, col = tid & 15u; float s = 0.0f;
                for (uint32_t m = col; m < 16u; ++m) s += u.p1.A[32u + r][m] * u.p1.A[m][col];
                for (uint32_t m = 0; m < 16u; ++m) s += u.p1.A[32u + r][16u + m] * u.p1.A[16u + m][col];
                tmp[0][r][col] = s;
            }
            __syncthreads();
            {
                uint32_t r = tid >> 4, col = tid & 15u; float s = 0.0f;
                for (uint32_t m = 0; m <= r; ++m) s += u.p1.A[32u + r][32u + m] * tmp[0][m][col];
                u.p1.A[32u + r][col] = -s;
                u.p1.A[32u + r][16u + col] = tmp[2][r][col];
            }
            __syncthreads();
        }
        for (uint32_t idx = tid; idx < 48u * 48u; idx += 256u) {
            uint32_t r = idx / 48u, col = idx - r * 48u;
            u.p1.t_bf[r][col] = f32_to_bf16_rne(u.p1.A[r][col]);
        }
        __syncthreads();

        uint16_t (*sh_bt)[56] = reinterpret_cast<uint16_t (*)[56]>(u.p1.A);
        const uint4* v4 = reinterpret_cast<const uint4*>(v_h + static_cast<uint64_t>(b0) * 192u);
        for (uint32_t idx = tid; idx < 48u * 8u; idx += 256u) {
            uint32_t s = idx >> 3, d8 = idx & 7u;
            if (s < n_steps) {
                float b_s = sh_beta[s]; uint4 vv = v4[idx]; uint32_t w4[4] = {vv.x, vv.y, vv.z, vv.w};
                for (uint32_t k = 0; k < 4u; ++k) {
                    sh_bt[d8 * 8u + k * 2u + 0u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] & 0xFFFFu) * b_s);
                    sh_bt[d8 * 8u + k * 2u + 1u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] >> 16) * b_s);
                }
            } else {
                for (uint32_t k = 0; k < 8u; ++k) sh_bt[d8 * 8u + k][s] = 0u;
            }
        }
        __syncthreads();
        {
            uint32_t m0 = wm * 32u, n0 = wn * 16u;
            v8f32 c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 1
            for (uint32_t ks0 = 0; ks0 < 48u; ks0 += 16u) {
                v16bf16 vb = load_v16bf16_lds(&sh_bt[n0 + rl][ks0]);
                v16bf16 va0 = load_v16bf16_lds(&u.p1.t_bf[m0 + rl][ks0]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb, c0);
                if (wm == 0u) {
                    v16bf16 va1 = load_v16bf16_lds(&u.p1.t_bf[16u + rl][ks0]);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb, c1);
                }
            }
            uint32_t dv = n0 + rl;
            for (uint32_t i = 0; i < 8u; ++i) {
                sh_U[m0 + i * 2u + half][dv] = f32_to_bf16_rne(c0[i]);
                if (wm == 0u) sh_U[16u + i * 2u + half][dv] = f32_to_bf16_rne(c1[i]);
            }
        }
        __syncthreads();
        for (uint32_t khalf = 0u; khalf < 2u; ++khalf) {
            uint32_t col_off = khalf * 64u;
            for (uint32_t idx = tid; idx < 48u * 8u; idx += 256u) {
                uint32_t s = idx >> 3, d8 = idx & 7u;
                if (s < n_steps) {
                    float w_s = sh_beta[s] * sh_expG[s];
                    uint4 kv = *reinterpret_cast<const uint4*>(&sh_k[s][col_off + d8 * 8u]);
                    uint32_t w4[4] = {kv.x, kv.y, kv.z, kv.w};
                    for (uint32_t k = 0; k < 4u; ++k) {
                        sh_bt[d8 * 8u + k * 2u + 0u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] & 0xFFFFu) * w_s);
                        sh_bt[d8 * 8u + k * 2u + 1u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] >> 16) * w_s);
                    }
                } else {
                    for (uint32_t k = 0; k < 8u; ++k) sh_bt[d8 * 8u + k][s] = 0u;
                }
            }
            __syncthreads();
            uint32_t m0 = wm * 32u, n0 = wn * 16u;
            v8f32 c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 1
            for (uint32_t ks0 = 0; ks0 < 48u; ks0 += 16u) {
                v16bf16 vb = load_v16bf16_lds(&sh_bt[n0 + rl][ks0]);
                v16bf16 va0 = load_v16bf16_lds(&u.p1.t_bf[m0 + rl][ks0]);
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb, c0);
                if (wm == 0u) {
                    v16bf16 va1 = load_v16bf16_lds(&u.p1.t_bf[16u + rl][ks0]);
                    c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb, c1);
                }
            }
            uint32_t dk = col_off + n0 + rl;
            for (uint32_t i = 0; i < 8u; ++i) {
                sh_w[m0 + i * 2u + half][dk] = f32_to_bf16_rne(c0[i]);
                if (wm == 0u) sh_w[16u + i * 2u + half][dk] = f32_to_bf16_rne(c1[i]);
            }
            __syncthreads();
        }

        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t r0 = wm0 + i * 2u + half;
            u.s[r0][wn0 + rl] = f32_to_bf16_rne(vs00[i]);
            u.s[r0][wn0 + 16u + rl] = f32_to_bf16_rne(vs01[i]);
            u.s[r0 + 16u][wn0 + rl] = f32_to_bf16_rne(vs10[i]);
            u.s[r0 + 16u][wn0 + 16u + rl] = f32_to_bf16_rne(vs11[i]);
        }
        __syncthreads();

        v8f32 vv0 = {0, 0, 0, 0, 0, 0, 0, 0}, vv1 = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t v_n0 = wn * 16u, v_m0 = wm * 32u;
        #pragma unroll 1
        for (uint32_t ks0 = 0; ks0 < 128u; ks0 += 16u) {
            v16bf16 vb = load_v16bf16_lds(&u.s[v_n0 + rl][ks0]);
            v16bf16 va0 = load_v16bf16_lds(&sh_w[v_m0 + rl][ks0]);
            vv0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb, vv0);
            v16bf16 va1 = (wm == 0u) ? load_v16bf16_lds(&sh_w[16u + rl][ks0]) : load_v16bf16_lds(&sh_q[rl][ks0]);
            vv1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb, vv1);
        }
        __syncthreads();

        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t s0 = v_m0 + i * 2u + half, dv = v_n0 + rl;
            u.p3.vn[dv][s0] = f32_to_bf16_rne((s0 < n_steps) ? (bf16_to_f32(sh_U[s0][dv]) - vv0[i]) : 0.0f);
            if (wm == 0u) {
                uint32_t s1 = 16u + i * 2u + half;
                u.p3.vn[dv][s1] = f32_to_bf16_rne((s1 < n_steps) ? (bf16_to_f32(sh_U[s1][dv]) - vv1[i]) : 0.0f);
            }
        }
        float g_last = sh_G[n_steps - 1u], eg_last = sh_expG[n_steps - 1u];
        for (uint32_t idx = tid; idx < 48u * 16u; idx += 256u) {
            uint32_t s = idx >> 4, d8 = idx & 15u;
            if (s < n_steps) {
                float dec_s = fast_exp ? (eg_last * sh_invExpG[s]) : expf(g_last - sh_G[s]);
                uint4 kv = *reinterpret_cast<const uint4*>(&sh_k[s][d8 * 8u]);
                uint32_t w4[4] = {kv.x, kv.y, kv.z, kv.w};
                for (uint32_t k = 0; k < 4u; ++k) {
                    u.p3.kd[d8 * 8u + k * 2u + 0u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] & 0xFFFFu) * dec_s);
                    u.p3.kd[d8 * 8u + k * 2u + 1u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] >> 16) * dec_s);
                }
            } else {
                for (uint32_t k = 0; k < 8u; ++k) u.p3.kd[d8 * 8u + k][s] = 0u;
            }
        }
        __syncthreads();

        for (uint32_t i = 0; i < 8u; ++i) {
            vs00[i] *= eg_last; vs01[i] *= eg_last; vs10[i] *= eg_last; vs11[i] *= eg_last;
        }
        if (wm == 1u) {
            for (uint32_t i = 0; i < 8u; ++i) vv1[i] *= sh_expG[(i * 2u + half) * 3u];
        }
        #pragma unroll 1
        for (uint32_t ks0 = 0; ks0 < 48u; ks0 += 16u) {
            v16bf16 va0 = load_v16bf16_lds(&u.p3.vn[wm0 + rl][ks0]);
            v16bf16 va1 = load_v16bf16_lds(&u.p3.vn[wm0 + 16u + rl][ks0]);
            v16bf16 vb0 = load_v16bf16_lds(&u.p3.kd[wn0 + rl][ks0]);
            v16bf16 vb1 = load_v16bf16_lds(&u.p3.kd[wn0 + 16u + rl][ks0]);
            vs00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vs00);
            vs01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vs01);
            vs10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vs10);
            vs11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vs11);
            if (wm == 1u) {
                v16bf16 vat = load_v16bf16_lds(&sh_at[rl][ks0]);
                v16bf16 vvn = load_v16bf16_lds(&u.p3.vn[v_n0 + rl][ks0]);
                vv1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vat, vvn, vv1);
            }
        }
        __syncthreads();
        if (wm == 1u) {
            uint32_t dv = v_n0 + rl;
            for (uint32_t i = 0; i < 8u; ++i) {
                uint32_t t = i * 2u + half;
                if (t < c_len) {
                    float g = gate_all[static_cast<uint64_t>(b0 + t) * gate_stride + gate_offset + hv * 64u + dv];
                    u.out_f32[t][dv] = vv1[i] * siluf_f32(g);
                }
            }
        }
        __syncthreads();
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            uint32_t t = pass * 8u + wave;
            if (t < c_len) {
                float v0 = u.out_f32[t][lane], v1 = u.out_f32[t][lane + 32u];
                float ss = warp_sum(v0 * v0 + v1 * v1);
                float sc = __shfl(rsqrtf(ss * (1.0f / 64.0f) + norm_eps), 0, WARP);
                float r0 = v0 * sc * sh_onw[lane];
                float r1 = v1 * sc * sh_onw[lane + 32u];
                uint64_t base = static_cast<uint64_t>(b0 + t) * os + hv * 64u;
                if (out_is_bf16 != 0u) {
                    uint16_t* ob = reinterpret_cast<uint16_t*>(out_raw);
                    ob[base + lane] = f32_to_bf16_rne(r0);
                    ob[base + lane + 32u] = f32_to_bf16_rne(r1);
                } else {
                    float* of = reinterpret_cast<float*>(out_raw);
                    of[base + lane] = r0;
                    of[base + lane + 32u] = r1;
                }
            }
        }
        __syncthreads();
    }

    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t r0 = wm0 + i * 2u + half;
        S[r0 * 128u + wn0 + rl] = vs00[i];
        S[r0 * 128u + wn0 + 16u + rl] = vs01[i];
        S[(r0 + 16u) * 128u + wn0 + rl] = vs10[i];
        S[(r0 + 16u) * 128u + wn0 + 16u + rl] = vs11[i];
    }
}

// 54. 16-wave Shared-KV FlashAttention MQA for causal DSA prefill (`n_heads == 16, n_kv_heads == 1,
//     head_dim == 256, start_pos + batch <= topk`): loads each 16-position KV cache tile ONCE into
//     LDS and shares it across all 16 query heads simultaneously (16x less KV DRAM reads!).
//     Grid: (batch, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void nemochonk_dsa_mqa_prefill(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    uint32_t start_pos,
    uint32_t batch
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t hq = tid >> 5;   // 0..15 (1 wave per query head!)
    uint32_t lane = tid & 31u;
    uint32_t seq_len = start_pos + b + 1u;
    float scale = rsqrtf(256.0f);

    __shared__ float sh_k[16][256];
    __shared__ float sh_v[16][256];

    const float* qh = q + static_cast<uint64_t>(b) * (16u * 256u) + static_cast<uint64_t>(hq) * 256u;
    float q_reg[8];
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (uint32_t c = 0; c < 8u; ++c) {
        q_reg[c] = qh[lane + c * WARP] * scale;
    }

    float m = -INFINITY;
    float l = 0.0f;

    uint32_t load_t = tid >> 6;         // 0..7 (2 passes -> 0..15)
    uint32_t load_d4 = tid & 63u;       // 0..63 float4s = 256 floats!

    for (uint32_t t0 = 0; t0 < seq_len; t0 += 16u) {
        uint32_t tn = (seq_len - t0 < 16u) ? (seq_len - t0) : 16u;
        #pragma unroll
        for (uint32_t pass = 0; pass < 2u; ++pass) {
            uint32_t j = pass * 8u + load_t;
            if (j < tn) {
                uint64_t row4 = static_cast<uint64_t>(t0 + j) * 64u + load_d4;
                reinterpret_cast<float4*>(sh_k[j])[load_d4] = reinterpret_cast<const float4*>(k_cache)[row4];
                reinterpret_cast<float4*>(sh_v[j])[load_d4] = reinterpret_cast<const float4*>(v_cache)[row4];
            }
        }
        __syncthreads();

        for (uint32_t j = 0; j < tn; ++j) {
            const float* kj = sh_k[j];
            const float* vj = sh_v[j];
            float dot = q_reg[0] * kj[lane] + q_reg[1] * kj[lane + 32u]
                      + q_reg[2] * kj[lane + 64u] + q_reg[3] * kj[lane + 96u]
                      + q_reg[4] * kj[lane + 128u] + q_reg[5] * kj[lane + 160u]
                      + q_reg[6] * kj[lane + 192u] + q_reg[7] * kj[lane + 224u];
            float score = __shfl(warp_sum(dot), 0, WARP);
            float new_m = fmaxf(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
            float beta = expf(score - new_m);
            l = l * alpha + beta;
            m = new_m;
            #pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) {
                o_reg[c] = o_reg[c] * alpha + beta * vj[lane + c * WARP];
            }
        }
        __syncthreads();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out + static_cast<uint64_t>(b) * (16u * 256u) + static_cast<uint64_t>(hq) * 256u;
    #pragma unroll
    for (uint32_t c = 0; c < 8u; ++c) {
        oh[lane + c * WARP] = o_reg[c] * inv_l;
    }
}

// 56. Batched DSA lightning indexer scores across `sub` tokens simultaneously (`float4` fast path
//     for `head_dim == 128`). Grid: (ceil(max_sl / 4), sub, 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_dsa_indexer_scores_batch(
    const float* __restrict__ idx_q_batch,
    const float* __restrict__ idx_w_batch,
    const float* __restrict__ idx_k_cache,
    float* __restrict__ scores_batch,
    uint32_t start_pos,
    uint32_t sub,
    uint32_t score_stride,
    uint32_t topk,
    uint32_t n_heads,
    uint32_t head_dim,
    float w_scale
) {
    uint32_t b = blockIdx.y;
    if (b >= sub) return;
    uint32_t sl = start_pos + b + 1u;
    if (sl <= topk) return;
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t t = blockIdx.x * 4u + wave;
    if (t >= sl) return;

    const float* iq = idx_q_batch + static_cast<uint64_t>(b) * n_heads * head_dim;
    const float* iw = idx_w_batch + static_cast<uint64_t>(b) * n_heads;
    float total = 0.0f;
    if (head_dim == 128u) {
        float4 kt = reinterpret_cast<const float4*>(idx_k_cache + static_cast<uint64_t>(t) * 128u)[lane];
        for (uint32_t h = 0u; h < n_heads; ++h) {
            float4 qh = reinterpret_cast<const float4*>(iq + static_cast<uint64_t>(h) * 128u)[lane];
            float dot = qh.x * kt.x + qh.y * kt.y + qh.z * kt.z + qh.w * kt.w;
            dot = warp_sum(dot);
            if (lane == 0u && dot > 0.0f) {
                total += (iw[h] * w_scale) * dot;
            }
        }
    } else {
        const float* kt = idx_k_cache + static_cast<uint64_t>(t) * head_dim;
        for (uint32_t h = 0u; h < n_heads; ++h) {
            const float* qh = iq + static_cast<uint64_t>(h) * head_dim;
            float dot = 0.0f;
            for (uint32_t d = lane; d < head_dim; d += WARP) {
                dot += qh[d] * kt[d];
            }
            dot = warp_sum(dot);
            if (lane == 0u && dot > 0.0f) {
                total += (iw[h] * w_scale) * dot;
            }
        }
    }
    if (lane == 0u) {
        scores_batch[static_cast<uint64_t>(b) * score_stride + t] = total;
    }
}

// 57. Batched O(seq_len) radix top-k selection across `sub` tokens simultaneously (all 40 CUs!).
//     Grid: (sub, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_dsa_select_topk_batch(
    const float* __restrict__ scores_batch,
    uint32_t* __restrict__ selected_batch,
    uint32_t start_pos,
    uint32_t sub,
    uint32_t score_stride,
    uint32_t topk
) {
    uint32_t b = blockIdx.x;
    if (b >= sub) return;
    uint32_t sl = start_pos + b + 1u;
    uint32_t* sel = selected_batch + static_cast<uint64_t>(b) * topk;
    if (sl <= topk) {
        for (uint32_t i = threadIdx.x; i < sl; i += blockDim.x) {
            sel[i] = i;
        }
        return;
    }
    dsa_select_topk_radix_256(scores_batch + static_cast<uint64_t>(b) * score_stride, sel, sl, topk);
}

// 58. Batched 16-wave Shared-KV FlashAttention MQA over sparse `selected_batch` indices
//     (`n_heads == 16, n_kv_heads == 1, head_dim == 256`). Grid: (sub, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void nemochonk_dsa_mqa_selected_batch(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    const uint32_t* __restrict__ selected_batch,
    float* __restrict__ out,
    uint32_t start_pos,
    uint32_t sub,
    uint32_t topk
) {
    uint32_t b = blockIdx.x;
    if (b >= sub) return;
    uint32_t tid = threadIdx.x;
    uint32_t hq = tid >> 5;   // 0..15 (1 wave per query head!)
    uint32_t lane = tid & 31u;
    uint32_t sl = start_pos + b + 1u;
    uint32_t n_sel = (sl < topk) ? sl : topk;
    const uint32_t* sel_b = selected_batch + static_cast<uint64_t>(b) * topk;
    float scale = rsqrtf(256.0f);

    __shared__ float sh_k[16][256];
    __shared__ float sh_v[16][256];

    const float* qh = q + static_cast<uint64_t>(b) * (16u * 256u) + static_cast<uint64_t>(hq) * 256u;
    float q_reg[8];
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (uint32_t c = 0; c < 8u; ++c) {
        q_reg[c] = qh[lane + c * WARP] * scale;
    }

    float m = -INFINITY;
    float l = 0.0f;

    uint32_t load_t = tid >> 6;     // 0..7 (2 passes -> 0..15)
    uint32_t load_d4 = tid & 63u;   // 0..63 float4s = 256 floats!

    for (uint32_t t0 = 0u; t0 < n_sel; t0 += 16u) {
        uint32_t tn = (n_sel - t0 < 16u) ? (n_sel - t0) : 16u;
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            uint32_t j = pass * 8u + load_t;
            if (j < tn) {
                uint32_t pos = (sl <= topk) ? (t0 + j) : sel_b[t0 + j];
                uint64_t row4 = static_cast<uint64_t>(pos) * 64u + load_d4;
                reinterpret_cast<float4*>(sh_k[j])[load_d4] = reinterpret_cast<const float4*>(k_cache)[row4];
                reinterpret_cast<float4*>(sh_v[j])[load_d4] = reinterpret_cast<const float4*>(v_cache)[row4];
            }
        }
        __syncthreads();

        for (uint32_t j = 0u; j < tn; ++j) {
            const float* kj = sh_k[j];
            const float* vj = sh_v[j];
            float dot = q_reg[0] * kj[lane] + q_reg[1] * kj[lane + 32u]
                      + q_reg[2] * kj[lane + 64u] + q_reg[3] * kj[lane + 96u]
                      + q_reg[4] * kj[lane + 128u] + q_reg[5] * kj[lane + 160u]
                      + q_reg[6] * kj[lane + 192u] + q_reg[7] * kj[lane + 224u];
            float score = __shfl(warp_sum(dot), 0, WARP);
            float new_m = fmaxf(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
            float beta = expf(score - new_m);
            l = l * alpha + beta;
            m = new_m;
            #pragma unroll
            for (uint32_t c = 0; c < 8u; ++c) {
                o_reg[c] = o_reg[c] * alpha + beta * vj[lane + c * WARP];
            }
        }
        __syncthreads();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out + static_cast<uint64_t>(b) * (16u * 256u) + static_cast<uint64_t>(hq) * 256u;
    #pragma unroll
    for (uint32_t c = 0; c < 8u; ++c) {
        oh[lane + c * WARP] = o_reg[c] * inv_l;
    }
}

// 59. Native packed FP8-E4M3 + UE8M0 DSA cache writer (per-128 group, bit-exact with FP8 round-trip).
//     Supports both fixed `pos_offset` (`pos_ptr == nullptr`) and device-position HIP Graph replay.
//     Grid: (batch * (dim / 128), 1, 1), Block: (128, 1, 1).
extern "C" __global__ void nemochonk_dsa_cache_write_fp8_128(
    const float* __restrict__ src,
    uint8_t* __restrict__ cache_q,
    float* __restrict__ cache_sc,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t pos_offset,
    uint32_t batch,
    uint32_t dim,
    float amax_floor
) {
    uint32_t groups_per_row = dim >> 7;
    uint32_t total_groups = batch * groups_per_row;
    uint32_t g = blockIdx.x;
    if (g >= total_groups) return;
    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    __shared__ float sh_max[4];

    float v = src[static_cast<uint64_t>(g) * 128u + tid];
    float am = warp_max(fabsf(v));
    if (lane == 0u) sh_max[wave] = am;
    __syncthreads();
    if (tid == 0u) {
        float m = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
        m = fmaxf(m, amax_floor);
        sh_max[0] = (m > 0.0f) ? ue8m0_ceil_scale(m / 448.0f) : 0.0f;
    }
    __syncthreads();

    uint32_t start_pos = (pos_ptr != nullptr ? *pos_ptr : 0u) + pos_offset;
    uint64_t dst_g = static_cast<uint64_t>(start_pos) * groups_per_row + g;
    float sc = sh_max[0];
    if (tid == 0u) {
        cache_sc[dst_g] = sc;
    }
    cache_q[dst_g * 128u + tid] = (sc > 0.0f) ? f32_to_e4m3_code(v / sc) : 0u;
}

// 60. RDNA 3.5 (gfx1151) BF16 WMMA tiled DSA lightning indexer for `n_heads == 4, head_dim == 128`
//     (exact NemoChonk-Nano-95B target + MTP dims!). Groups 4 consecutive tokens x 4 heads into
//     one 16x128 WMMA matrix A tile (coalesced load into LDS `sh_q`), reads each 64-key packed FP8
//     tile ONCE into LDS `sh_k[64][136]`, and computes 4 tokens x 16 keys per wave in 8 WMMA ops
//     with zero cross-wave reduction!
//     - Prefill (`pos_ptr == nullptr`): Grid `(ceil(max_sl / 64), ceil(sub / 64), 1)`, Block `(256, 1, 1)`.
//     - HIP Graph `d_pos` (`pos_ptr != nullptr`, `batch <= 4`): persistent Grid `(160, 1, 1)`, Block `(256, 1, 1)`
//       loading `sh_q[16][136]` ONCE outside the grid-strided key loop!
extern "C" __global__ __launch_bounds__(256, 2) void nemochonk_dsa_indexer_scores_wmma(
    const uint16_t* __restrict__ idx_q_bf16,
    const float* __restrict__ idx_w_batch,
    const uint8_t* __restrict__ idx_k_q,
    const float* __restrict__ idx_k_sc,
    const float* __restrict__ idx_k_f32,
    float* __restrict__ scores_batch,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t pos_offset,
    uint32_t batch,
    uint32_t score_stride,
    uint32_t topk,
    float w_scale
) {
    uint32_t start_pos = (pos_ptr != nullptr ? *pos_ptr : 0u) + pos_offset;
    uint32_t max_sl = start_pos + batch;
    if (max_sl <= topk) return;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;
    uint32_t wk = wave & 3u;   // 0..3 -> 16-key strip inside 64-key tile
    uint32_t wq = wave >> 2;   // 0..1 -> 4-token quad (2 quads = 8 tokens per iter!)

    uint32_t b_start = (pos_ptr != nullptr) ? 0u : (blockIdx.y * 64u);
    uint32_t b_end = (pos_ptr != nullptr) ? batch : ((b_start + 64u < batch) ? (b_start + 64u) : batch);
    if (b_start >= b_end) return;

    // 136 uint16s = 272 bytes (17 * 16 B): 16-byte aligned for uint4 LDS ops without bank conflicts.
    // Total LDS = 17.4 KiB + 8.7 KiB = 26.1 KiB -> fits 2 workgroups/CU (16 waves/CU)!
    __shared__ uint16_t sh_k[64][136];
    __shared__ uint16_t sh_q[32][136];

    uint32_t k_row = tid >> 2;         // 0..63
    uint32_t k_d0 = (tid & 3u) * 32u;  // 0, 32, 64, 96

    // Persistent d_pos decode/verify path (arbitrary `batch`, `grid = (160, ceil(batch / 8), 1)`,
    // `blockDim.x == 128` = 4 waves, 1 wave per 16 keys): load up to 8 tokens (`32` query rows)
    // once into `sh_q[32][136]` before the key loop, running 1 WMMA for `nb_sub <= 4` or 2 WMMAs
    // for `nb_sub = 5..8` on the same loaded `sh_k[64][136]`.
    if (pos_ptr != nullptr) {
        uint32_t b_off = blockIdx.y * 8u;
        if (b_off >= batch) return;
        uint32_t nb_sub = (batch - b_off < 8u) ? (batch - b_off) : 8u;
        uint32_t q_rows = nb_sub * 4u;
        uint32_t qr0 = tid >> 3;        // 0..15
        uint32_t qd = (tid & 7u) * 16u; // 0, 16, ..., 112 (16 bf16 = 32 B = 2x uint4)
        #pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            uint32_t qr = pass * 16u + qr0;
            uint4* dst4 = reinterpret_cast<uint4*>(&sh_q[qr][qd]);
            if (qr < q_rows) {
                const uint4* src4 = reinterpret_cast<const uint4*>(
                    idx_q_bf16 + (static_cast<uint64_t>(b_off) * 4u + qr) * 128u + qd
                );
                dst4[0] = src4[0];
                dst4[1] = src4[1];
            } else {
                dst4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        float w_reg[8][2];
        #pragma unroll
        for (uint32_t qt = 0u; qt < 8u; ++qt) {
            if (qt < nb_sub) {
                const float* iw = idx_w_batch + static_cast<uint64_t>(b_off + qt) * 4u;
                w_reg[qt][0] = iw[half] * w_scale;
                w_reg[qt][1] = iw[2u + half] * w_scale;
            } else {
                w_reg[qt][0] = 0.0f;
                w_reg[qt][1] = 0.0f;
            }
        }

        uint32_t ld_row = tid >> 1;          // 0..63 (2 threads per row -> 64 elements each)
        uint32_t ld_d0 = (tid & 1u) * 64u;   // 0 or 64
        uint32_t k_idx = wave * 16u + r_lane;

        for (uint32_t t0 = blockIdx.x * 64u; t0 < max_sl; t0 += gridDim.x * 64u) {
            uint32_t tn = (max_sl - t0 < 64u) ? (max_sl - t0) : 64u;
            uint16_t* sh_dst = &sh_k[ld_row][ld_d0];
            if (ld_row < tn) {
                uint64_t key_pos = static_cast<uint64_t>(t0 + ld_row);
                if (idx_k_sc != nullptr) {
                    float sc = idx_k_sc[key_pos];
                    const uint4* q4 = reinterpret_cast<const uint4*>(idx_k_q + key_pos * 128u + ld_d0);
                    uint4* dst4 = reinterpret_cast<uint4*>(sh_dst);
                    #pragma unroll
                    for (uint32_t chunk = 0u; chunk < 2u; ++chunk) {
                        uint4 raw0 = q4[chunk * 2u];
                        uint4 raw1 = q4[chunk * 2u + 1u];
                        uint32_t words[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
                        uint32_t out_pairs[16];
                        #pragma unroll
                        for (uint32_t w = 0u; w < 8u; ++w) {
                            uint32_t ww = words[w];
                            float f0 = e4m3_code_to_f32(static_cast<uint8_t>(ww & 0xFFu)) * sc;
                            float f1 = e4m3_code_to_f32(static_cast<uint8_t>((ww >> 8) & 0xFFu)) * sc;
                            float f2 = e4m3_code_to_f32(static_cast<uint8_t>((ww >> 16) & 0xFFu)) * sc;
                            float f3 = e4m3_code_to_f32(static_cast<uint8_t>((ww >> 24) & 0xFFu)) * sc;
                            out_pairs[w * 2u] = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
                            out_pairs[w * 2u + 1u] = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xFFFF0000u);
                        }
                        dst4[chunk * 4u + 0u] = make_uint4(out_pairs[0], out_pairs[1], out_pairs[2], out_pairs[3]);
                        dst4[chunk * 4u + 1u] = make_uint4(out_pairs[4], out_pairs[5], out_pairs[6], out_pairs[7]);
                        dst4[chunk * 4u + 2u] = make_uint4(out_pairs[8], out_pairs[9], out_pairs[10], out_pairs[11]);
                        dst4[chunk * 4u + 3u] = make_uint4(out_pairs[12], out_pairs[13], out_pairs[14], out_pairs[15]);
                    }
                } else {
                    const float4* f4 = reinterpret_cast<const float4*>(idx_k_f32 + key_pos * 128u + ld_d0);
                    uint4* dst4 = reinterpret_cast<uint4*>(sh_dst);
                    #pragma unroll
                    for (uint32_t c = 0u; c < 8u; ++c) {
                        float4 v0 = f4[c * 2u];
                        float4 v1 = f4[c * 2u + 1u];
                        dst4[c] = make_uint4(
                            pack_bf16_pair(v0.x, v0.y),
                            pack_bf16_pair(v0.z, v0.w),
                            pack_bf16_pair(v1.x, v1.y),
                            pack_bf16_pair(v1.z, v1.w)
                        );
                    }
                }
            } else {
                uint4* dst4 = reinterpret_cast<uint4*>(sh_dst);
                uint4 z = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) dst4[c] = z;
            }
            __syncthreads();

            v8f32 acc0 = {0, 0, 0, 0, 0, 0, 0, 0};
            v8f32 acc1 = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                v16bf16 vb = load_v16bf16_lds(&sh_k[k_idx][ks]);
                v16bf16 va0 = load_v16bf16_lds(&sh_q[r_lane][ks]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb, acc0);
                if (nb_sub > 4u) {
                    v16bf16 va1 = load_v16bf16_lds(&sh_q[16u + r_lane][ks]);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb, acc1);
                }
            }
            uint32_t t = t0 + k_idx;
            #pragma unroll
            for (uint32_t qt = 0u; qt < 4u; ++qt) {
                if (qt < nb_sub) {
                    float s = 0.0f;
                    float d0 = acc0[qt * 2u];
                    float d1 = acc0[qt * 2u + 1u];
                    if (d0 > 0.0f) s += d0 * w_reg[qt][0];
                    if (d1 > 0.0f) s += d1 * w_reg[qt][1];
                    s += __shfl_xor(s, 16, WARP);
                    uint32_t b = b_off + qt;
                    uint32_t sl_b = start_pos + b + 1u;
                    if (half == 0u && sl_b > topk && t < sl_b) {
                        scores_batch[static_cast<uint64_t>(b) * score_stride + t] = s;
                    }
                }
            }
            if (nb_sub > 4u) {
                #pragma unroll
                for (uint32_t qt = 0u; qt < 4u; ++qt) {
                    uint32_t q_loc = 4u + qt;
                    if (q_loc < nb_sub) {
                        float s = 0.0f;
                        float d0 = acc1[qt * 2u];
                        float d1 = acc1[qt * 2u + 1u];
                        if (d0 > 0.0f) s += d0 * w_reg[q_loc][0];
                        if (d1 > 0.0f) s += d1 * w_reg[q_loc][1];
                        s += __shfl_xor(s, 16, WARP);
                        uint32_t b = b_off + q_loc;
                        uint32_t sl_b = start_pos + b + 1u;
                        if (half == 0u && sl_b > topk && t < sl_b) {
                            scores_batch[static_cast<uint64_t>(b) * score_stride + t] = s;
                        }
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    // Prefill path (`pos_ptr == nullptr`, `blockDim.x == 256`, 8 waves = 2 quads x 4 key strips):
    // Load 64 keys ONCE into `sh_k[64][136]`, then stream up to 64 query tokens in 8-token chunks!
    uint32_t t0 = blockIdx.x * 64u;
    if (t0 >= max_sl) return;
    uint32_t tn = (max_sl - t0 < 64u) ? (max_sl - t0) : 64u;
    uint16_t* sh_dst = &sh_k[k_row][k_d0];
    if (k_row < tn) {
        uint64_t key_pos = static_cast<uint64_t>(t0 + k_row);
        if (idx_k_sc != nullptr) {
            float sc = idx_k_sc[key_pos];
            const uint4* q4 = reinterpret_cast<const uint4*>(idx_k_q + key_pos * 128u + k_d0);
            uint4 raw0 = q4[0];
            uint4 raw1 = q4[1];
            uint32_t words[8] = {raw0.x, raw0.y, raw0.z, raw0.w, raw1.x, raw1.y, raw1.z, raw1.w};
            uint32_t out_pairs[16];
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                uint32_t ww = words[w];
                float f0 = e4m3_code_to_f32(static_cast<uint8_t>(ww & 0xFFu)) * sc;
                float f1 = e4m3_code_to_f32(static_cast<uint8_t>((ww >> 8) & 0xFFu)) * sc;
                float f2 = e4m3_code_to_f32(static_cast<uint8_t>((ww >> 16) & 0xFFu)) * sc;
                float f3 = e4m3_code_to_f32(static_cast<uint8_t>((ww >> 24) & 0xFFu)) * sc;
                out_pairs[w * 2u] = (__float_as_uint(f0) >> 16) | (__float_as_uint(f1) & 0xFFFF0000u);
                out_pairs[w * 2u + 1u] = (__float_as_uint(f2) >> 16) | (__float_as_uint(f3) & 0xFFFF0000u);
            }
            uint4* dst4 = reinterpret_cast<uint4*>(sh_dst);
            dst4[0] = make_uint4(out_pairs[0], out_pairs[1], out_pairs[2], out_pairs[3]);
            dst4[1] = make_uint4(out_pairs[4], out_pairs[5], out_pairs[6], out_pairs[7]);
            dst4[2] = make_uint4(out_pairs[8], out_pairs[9], out_pairs[10], out_pairs[11]);
            dst4[3] = make_uint4(out_pairs[12], out_pairs[13], out_pairs[14], out_pairs[15]);
        } else {
            const float4* f4 = reinterpret_cast<const float4*>(idx_k_f32 + key_pos * 128u + k_d0);
            uint32_t out_pairs[16];
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                float4 v = f4[c];
                out_pairs[c * 2u] = pack_bf16_pair(v.x, v.y);
                out_pairs[c * 2u + 1u] = pack_bf16_pair(v.z, v.w);
            }
            uint4* dst4 = reinterpret_cast<uint4*>(sh_dst);
            dst4[0] = make_uint4(out_pairs[0], out_pairs[1], out_pairs[2], out_pairs[3]);
            dst4[1] = make_uint4(out_pairs[4], out_pairs[5], out_pairs[6], out_pairs[7]);
            dst4[2] = make_uint4(out_pairs[8], out_pairs[9], out_pairs[10], out_pairs[11]);
            dst4[3] = make_uint4(out_pairs[12], out_pairs[13], out_pairs[14], out_pairs[15]);
        }
    } else {
        uint4* dst4 = reinterpret_cast<uint4*>(sh_dst);
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;
    }

    uint32_t qr_ld = tid >> 3;          // 0..31 (32 rows = 8 tokens x 4 heads)
    uint32_t qd_ld = (tid & 7u) * 16u;  // 0, 16, ..., 112 (2x uint4 = 32 B per thread -> 100% coalesced!)
    uint32_t k_idx = wk * 16u + r_lane;
    uint32_t t = t0 + k_idx;

    for (uint32_t b0 = b_start; b0 < b_end; b0 += 8u) {
        uint32_t chunk_end = (b0 + 8u < b_end) ? (b0 + 8u) : b_end;
        uint32_t last_sl = start_pos + chunk_end;
        if (last_sl <= topk || t0 >= last_sl) continue;

        uint32_t q_rows = (chunk_end - b0) * 4u;
        if (qr_ld < q_rows) {
            const uint4* src4 = reinterpret_cast<const uint4*>(
                idx_q_bf16 + (static_cast<uint64_t>(b0) * 4u + qr_ld) * 128u + qd_ld
            );
            uint4* dst4 = reinterpret_cast<uint4*>(&sh_q[qr_ld][qd_ld]);
            dst4[0] = src4[0];
            dst4[1] = src4[1];
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&sh_q[qr_ld][qd_ld]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst4[1] = make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        uint32_t b_quad = b0 + wq * 4u;
        if (b_quad < chunk_end) {
            v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
            uint32_t q_off = wq * 16u + r_lane;
            #pragma unroll 1
            for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
                v16bf16 va = load_v16bf16_lds(&sh_q[q_off][ks]);
                v16bf16 vb = load_v16bf16_lds(&sh_k[k_idx][ks]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc);
            }
            #pragma unroll
            for (uint32_t qt = 0u; qt < 4u; ++qt) {
                uint32_t b = b_quad + qt;
                if (b < chunk_end) {
                    const float* iw = idx_w_batch + static_cast<uint64_t>(b) * 4u;
                    float s = 0.0f;
                    float d0 = acc[qt * 2u];
                    float d1 = acc[qt * 2u + 1u];
                    if (d0 > 0.0f) s += d0 * (iw[half] * w_scale);
                    if (d1 > 0.0f) s += d1 * (iw[2u + half] * w_scale);
                    s += __shfl_xor(s, 16, WARP);
                    uint32_t sl_b = start_pos + b + 1u;
                    if (half == 0u && sl_b > topk && t < sl_b) {
                        scores_batch[static_cast<uint64_t>(b) * score_stride + t] = s;
                    }
                }
            }
        }
        __syncthreads();
    }
}

// 61a. Two-stage 8-way parallel device-position (`d_pos`) radix top-k for HIP Graph decode/verify
//      (saturates 32 CUs on `b=4` verify instead of 4 CUs -> ~6-8x faster at 250K context!).
//      Stage 1 Grid: (8, batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_dsa_select_topk_dpos_s1(
    const float* __restrict__ scores_batch,
    float* __restrict__ s1_scores,
    uint32_t* __restrict__ s1_indices,
    uint32_t* __restrict__ selected_batch,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t pos_offset,
    uint32_t batch,
    uint32_t score_stride,
    uint32_t topk
) {
    uint32_t s = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (b >= batch) return;
    uint32_t sl = *pos_ptr + pos_offset + b + 1u;
    if (sl <= topk) return;
    const float* sb = scores_batch + static_cast<uint64_t>(b) * score_stride;
    // Below 8 * topk (16K), single-block radix top-k on slice 0 is already fast and skips Stage 2.
    if (sl <= 8u * topk) {
        if (s == 0u) {
            uint32_t* sel = selected_batch + static_cast<uint64_t>(b) * topk;
            dsa_select_topk_radix_256(sb, sel, sl, topk);
        }
        return;
    }
    uint32_t chunk = (sl + 7u) >> 3;
    uint32_t s_start = s * chunk;
    uint32_t s_end = (s_start + chunk < sl) ? (s_start + chunk) : sl;
    uint32_t s_len = (s_end > s_start) ? (s_end - s_start) : 0u;
    uint64_t out_off = (static_cast<uint64_t>(b) * 8u + s) * topk;
    float* dst_sc = s1_scores + out_off;
    uint32_t* dst_idx = s1_indices + out_off;
    if (s_len <= topk) {
        for (uint32_t i = threadIdx.x; i < topk; i += blockDim.x) {
            if (i < s_len) {
                dst_sc[i] = sb[s_start + i];
                dst_idx[i] = s_start + i;
            } else {
                dst_sc[i] = -INFINITY;
                dst_idx[i] = 0xFFFFFFFFu;
            }
        }
        return;
    }
    dsa_select_topk_radix_256_impl(sb + s_start, dst_idx, dst_sc, s_start, nullptr, s_len, topk);
}

// 61b. Stage 2 merges the 8 * topk (16,384) surviving Stage-1 candidates per token into exact top-k.
//      Grid: (batch, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_dsa_select_topk_dpos(
    const float* __restrict__ s1_scores,
    const uint32_t* __restrict__ s1_indices,
    uint32_t* __restrict__ selected_batch,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t pos_offset,
    uint32_t batch,
    uint32_t topk
) {
    uint32_t b = blockIdx.x;
    if (b >= batch) return;
    uint32_t sl = *pos_ptr + pos_offset + b + 1u;
    if (sl <= 8u * topk) return;
    uint64_t in_off = static_cast<uint64_t>(b) * 8u * topk;
    uint32_t* sel = selected_batch + static_cast<uint64_t>(b) * topk;
    dsa_select_topk_radix_256_impl(s1_scores + in_off, sel, nullptr, 0u, s1_indices + in_off, 8u * topk, topk);
}

// 62. Device-position (`d_pos`) sparse MQA reading packed FP8-E4M3+UE8M0 KV cache (`n_kv_heads == 1,
//     head_dim == 256`). Coalesced 8-byte `uint2` loads per lane shrink 2,048 sparse positions to
//     1.08 MB (100% L2-resident across all 16 query heads!).
//     Grid: (n_heads, batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_dsa_sparse_mqa_dpos_fp8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_q,
    const float* __restrict__ k_sc,
    const uint8_t* __restrict__ v_q,
    const float* __restrict__ v_sc,
    const uint32_t* __restrict__ selected,
    const uint32_t* __restrict__ pos_ptr,
    uint32_t pos_offset,
    float* __restrict__ out,
    uint32_t batch,
    uint32_t topk,
    uint32_t n_heads
) {
    uint32_t hq = blockIdx.x;
    uint32_t b = blockIdx.y;
    if (hq >= n_heads || b >= batch) return;
    uint32_t seq_len = (pos_ptr != nullptr ? *pos_ptr : 0u) + pos_offset + b + 1u;
    uint32_t n_sel = (seq_len < topk) ? seq_len : topk;
    bool use_sel = (seq_len > topk) && (selected != nullptr);

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t lane = tid & 31u;
    constexpr uint32_t NWAVES = 8u;
    uint32_t g_idx = lane >> 4; // 0 for d in 0..127, 1 for d in 128..255
    uint32_t d_base = lane * 8u;
    float scale = rsqrtf(256.0f);

    __shared__ float sh_max[8];
    __shared__ float sh_sum[8];
    __shared__ float sh_out[8 * 256];

    const float* qh = q + (static_cast<uint64_t>(b) * n_heads + hq) * 256u;
    float4 q0 = *reinterpret_cast<const float4*>(qh + d_base);
    float4 q1 = *reinterpret_cast<const float4*>(qh + d_base + 4u);
    q0.x *= scale; q0.y *= scale; q0.z *= scale; q0.w *= scale;
    q1.x *= scale; q1.y *= scale; q1.z *= scale; q1.w *= scale;

    float m_w = -INFINITY;
    float l_w = 0.0f;
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t* sel_b = use_sel ? (selected + static_cast<uint64_t>(b) * topk) : nullptr;

    for (uint32_t i = wave; i < n_sel; i += NWAVES) {
        uint32_t t = use_sel ? sel_b[i] : i;
        uint64_t row_off = static_cast<uint64_t>(t) * 256u + d_base;
        float ks = k_sc[static_cast<uint64_t>(t) * 2u + g_idx];
        uint2 kpack = *reinterpret_cast<const uint2*>(k_q + row_off);
        float dot = q0.x * (e4m3_code_to_f32(static_cast<uint8_t>(kpack.x & 0xFFu)) * ks)
                  + q0.y * (e4m3_code_to_f32(static_cast<uint8_t>((kpack.x >> 8) & 0xFFu)) * ks)
                  + q0.z * (e4m3_code_to_f32(static_cast<uint8_t>((kpack.x >> 16) & 0xFFu)) * ks)
                  + q0.w * (e4m3_code_to_f32(static_cast<uint8_t>((kpack.x >> 24) & 0xFFu)) * ks)
                  + q1.x * (e4m3_code_to_f32(static_cast<uint8_t>(kpack.y & 0xFFu)) * ks)
                  + q1.y * (e4m3_code_to_f32(static_cast<uint8_t>((kpack.y >> 8) & 0xFFu)) * ks)
                  + q1.z * (e4m3_code_to_f32(static_cast<uint8_t>((kpack.y >> 16) & 0xFFu)) * ks)
                  + q1.w * (e4m3_code_to_f32(static_cast<uint8_t>((kpack.y >> 24) & 0xFFu)) * ks);
        dot = __shfl(warp_sum(dot), 0, WARP);
        float new_m = fmaxf(m_w, dot);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - new_m);
        float beta = expf(dot - new_m);
        l_w = l_w * alpha + beta;
        m_w = new_m;

        float vs = v_sc[static_cast<uint64_t>(t) * 2u + g_idx] * beta;
        uint2 vpack = *reinterpret_cast<const uint2*>(v_q + row_off);
        o_reg[0] = o_reg[0] * alpha + vs * e4m3_code_to_f32(static_cast<uint8_t>(vpack.x & 0xFFu));
        o_reg[1] = o_reg[1] * alpha + vs * e4m3_code_to_f32(static_cast<uint8_t>((vpack.x >> 8) & 0xFFu));
        o_reg[2] = o_reg[2] * alpha + vs * e4m3_code_to_f32(static_cast<uint8_t>((vpack.x >> 16) & 0xFFu));
        o_reg[3] = o_reg[3] * alpha + vs * e4m3_code_to_f32(static_cast<uint8_t>((vpack.x >> 24) & 0xFFu));
        o_reg[4] = o_reg[4] * alpha + vs * e4m3_code_to_f32(static_cast<uint8_t>(vpack.y & 0xFFu));
        o_reg[5] = o_reg[5] * alpha + vs * e4m3_code_to_f32(static_cast<uint8_t>((vpack.y >> 8) & 0xFFu));
        o_reg[6] = o_reg[6] * alpha + vs * e4m3_code_to_f32(static_cast<uint8_t>((vpack.y >> 16) & 0xFFu));
        o_reg[7] = o_reg[7] * alpha + vs * e4m3_code_to_f32(static_cast<uint8_t>((vpack.y >> 24) & 0xFFu));
    }

    if (lane == 0u) {
        sh_max[wave] = m_w;
        sh_sum[wave] = l_w;
    }
    float* sw = sh_out + wave * 256u + d_base;
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        sw[c] = o_reg[c];
    }
    __syncthreads();

    float global_m = -INFINITY;
    for (uint32_t w = 0u; w < NWAVES; ++w) global_m = fmaxf(global_m, sh_max[w]);
    float global_l = 0.0f;
    float w_scale[8];
    for (uint32_t w = 0u; w < NWAVES; ++w) {
        float ws = (sh_max[w] == -INFINITY) ? 0.0f : expf(sh_max[w] - global_m);
        w_scale[w] = ws;
        global_l += sh_sum[w] * ws;
    }
    float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    float* oh = out + (static_cast<uint64_t>(b) * n_heads + hq) * 256u;
    float acc = 0.0f;
    for (uint32_t w = 0u; w < NWAVES; ++w) {
        acc += sh_out[w * 256u + tid] * w_scale[w];
    }
    oh[tid] = acc * inv_l;
}

// 63. 16-wave Shared-KV FlashAttention MQA for causal DSA prefill reading packed FP8-E4M3+UE8M0 KV
//     (`n_heads == 16, n_kv_heads == 1, head_dim == 256`). Handles both `<= topk` (`selected_batch == nullptr`)
//     and `> topk` (`selected_batch != nullptr`) in one unified 1-pass `uint2` loader!
//     Grid: (sub, 1, 1), Block: (512, 1, 1).
extern "C" __global__ void nemochonk_dsa_mqa_shared_fp8(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_q,
    const float* __restrict__ k_sc,
    const uint8_t* __restrict__ v_q,
    const float* __restrict__ v_sc,
    const uint32_t* __restrict__ selected_batch,
    float* __restrict__ out,
    uint32_t start_pos,
    uint32_t sub,
    uint32_t topk
) {
    uint32_t b = blockIdx.x;
    if (b >= sub) return;
    uint32_t tid = threadIdx.x;
    uint32_t hq = tid >> 5;
    uint32_t lane = tid & 31u;
    uint32_t sl = start_pos + b + 1u;
    uint32_t n_sel = (selected_batch != nullptr && sl > topk) ? topk : sl;
    const uint32_t* sel_b = (selected_batch != nullptr && sl > topk)
        ? (selected_batch + static_cast<uint64_t>(b) * topk)
        : nullptr;
    float scale = rsqrtf(256.0f);

    __shared__ float sh_k[16][256];
    __shared__ float sh_v[16][256];

    const float* qh = q + static_cast<uint64_t>(b) * (16u * 256u) + static_cast<uint64_t>(hq) * 256u;
    float q_reg[8];
    float o_reg[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        q_reg[c] = qh[lane + c * WARP] * scale;
    }

    float m = -INFINITY;
    float l = 0.0f;

    uint32_t load_t = tid >> 5;        // 0..15 (all 16 rows in 1 pass!)
    uint32_t load_c = tid & 31u;       // 0..31 -> 8 elements each = 256 elements
    uint32_t load_g = load_c >> 4;     // 0 for d < 128, 1 for d >= 128
    uint32_t load_d = load_c * 8u;

    for (uint32_t t0 = 0u; t0 < n_sel; t0 += 16u) {
        uint32_t tn = (n_sel - t0 < 16u) ? (n_sel - t0) : 16u;
        if (load_t < tn) {
            uint32_t pos = (sel_b != nullptr) ? sel_b[t0 + load_t] : (t0 + load_t);
            uint64_t row_off = static_cast<uint64_t>(pos) * 256u + load_d;
            float ks = k_sc[static_cast<uint64_t>(pos) * 2u + load_g];
            float vs = v_sc[static_cast<uint64_t>(pos) * 2u + load_g];
            uint2 kp = *reinterpret_cast<const uint2*>(k_q + row_off);
            uint2 vp = *reinterpret_cast<const uint2*>(v_q + row_off);
            float* kd = &sh_k[load_t][load_d];
            float* vd = &sh_v[load_t][load_d];
            *reinterpret_cast<float4*>(kd) = make_float4(
                e4m3_code_to_f32(static_cast<uint8_t>(kp.x & 0xFFu)) * ks,
                e4m3_code_to_f32(static_cast<uint8_t>((kp.x >> 8) & 0xFFu)) * ks,
                e4m3_code_to_f32(static_cast<uint8_t>((kp.x >> 16) & 0xFFu)) * ks,
                e4m3_code_to_f32(static_cast<uint8_t>((kp.x >> 24) & 0xFFu)) * ks
            );
            *reinterpret_cast<float4*>(kd + 4u) = make_float4(
                e4m3_code_to_f32(static_cast<uint8_t>(kp.y & 0xFFu)) * ks,
                e4m3_code_to_f32(static_cast<uint8_t>((kp.y >> 8) & 0xFFu)) * ks,
                e4m3_code_to_f32(static_cast<uint8_t>((kp.y >> 16) & 0xFFu)) * ks,
                e4m3_code_to_f32(static_cast<uint8_t>((kp.y >> 24) & 0xFFu)) * ks
            );
            *reinterpret_cast<float4*>(vd) = make_float4(
                e4m3_code_to_f32(static_cast<uint8_t>(vp.x & 0xFFu)) * vs,
                e4m3_code_to_f32(static_cast<uint8_t>((vp.x >> 8) & 0xFFu)) * vs,
                e4m3_code_to_f32(static_cast<uint8_t>((vp.x >> 16) & 0xFFu)) * vs,
                e4m3_code_to_f32(static_cast<uint8_t>((vp.x >> 24) & 0xFFu)) * vs
            );
            *reinterpret_cast<float4*>(vd + 4u) = make_float4(
                e4m3_code_to_f32(static_cast<uint8_t>(vp.y & 0xFFu)) * vs,
                e4m3_code_to_f32(static_cast<uint8_t>((vp.y >> 8) & 0xFFu)) * vs,
                e4m3_code_to_f32(static_cast<uint8_t>((vp.y >> 16) & 0xFFu)) * vs,
                e4m3_code_to_f32(static_cast<uint8_t>((vp.y >> 24) & 0xFFu)) * vs
            );
        }
        __syncthreads();

        for (uint32_t j = 0u; j < tn; ++j) {
            const float* kj = sh_k[j];
            const float* vj = sh_v[j];
            float dot = q_reg[0] * kj[lane] + q_reg[1] * kj[lane + 32u]
                      + q_reg[2] * kj[lane + 64u] + q_reg[3] * kj[lane + 96u]
                      + q_reg[4] * kj[lane + 128u] + q_reg[5] * kj[lane + 160u]
                      + q_reg[6] * kj[lane + 192u] + q_reg[7] * kj[lane + 224u];
            float score = __shfl(warp_sum(dot), 0, WARP);
            float new_m = fmaxf(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : expf(m - new_m);
            float beta = expf(score - new_m);
            l = l * alpha + beta;
            m = new_m;
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                o_reg[c] = o_reg[c] * alpha + beta * vj[lane + c * WARP];
            }
        }
        __syncthreads();
    }

    float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float* oh = out + static_cast<uint64_t>(b) * (16u * 256u) + static_cast<uint64_t>(hq) * 256u;
    #pragma unroll
    for (uint32_t c = 0u; c < 8u; ++c) {
        oh[lane + c * WARP] = o_reg[c] * inv_l;
    }
}

// 64. RDNA 3.5 BF16 WMMA Shared-KV FlashAttention MQA for causal/sparse DSA prefill reading
//     packed FP8-E4M3 + UE8M0 KV (`n_heads == 16, n_kv_heads == 1, head_dim == 256`).
//     Maps all 16 query heads to a single 16-row WMMA M-tile and processes `BKV = 32` keys per
//     outer step across 4 Wave32 waves (`128` threads, 31.7 KB LDS -> 2 WGs/CU):
//       - `S[16, 32] = Q[16, 256] @ K[32, 256]^T` in BF16 WMMA (2x2 wave split over N and K_dim),
//       - FP32 online softmax (4 waves x 4 heads x 32 lanes),
//       - `O[16, 256] += P[16, 32] @ V[32, 256]` in BF16 WMMA (4 waves x 64 output cols in VGPRs).
//     FP8-E4M3 * UE8M0 is bit-exact in BF16 (`v_perm_b32` with zero rounding error).
//     Grid: (sub, 1, 1), Block: (128, 1, 1).
extern "C" __global__ __launch_bounds__(128, 2) void nemochonk_dsa_mqa_shared_fp8_wmma(
    const float* __restrict__ q,
    const uint8_t* __restrict__ k_q,
    const float* __restrict__ k_sc,
    const uint8_t* __restrict__ v_q,
    const float* __restrict__ v_sc,
    const uint32_t* __restrict__ selected_batch,
    float* __restrict__ out,
    uint32_t start_pos,
    uint32_t sub,
    uint32_t topk
) {
    uint32_t b = blockIdx.x;
    if (b >= sub) return;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;     // 0..3
    uint32_t lane = tid & 31u;    // 0..31
    uint32_t r_lane = lane & 15u; // 0..15
    uint32_t half = lane >> 4;    // 0..1

    uint32_t sl = start_pos + b + 1u;
    uint32_t n_sel = (selected_batch != nullptr && sl > topk) ? topk : sl;
    const uint32_t* sel_b = (selected_batch != nullptr && sl > topk)
        ? (selected_batch + static_cast<uint64_t>(b) * topk)
        : nullptr;

    // 8,448 + 20,480 + 2,048 + 1,280 + 192 = 32,448 B <= 32,768 B (2 WGs/WGP).
    // When `k_sc == nullptr`, `k_q` and `v_q` are FP32 KV caches (`[max_seq, 256]`) used by MTP.
    __shared__ uint16_t sh_q[16][264];
    __shared__ union {
        uint16_t k[32][264];
        uint16_t vt[256][40];
    } sh_kv;
    __shared__ float sh_s[16][32];
    __shared__ uint16_t sh_p[16][40];
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];
    __shared__ float sh_alpha[16];

    // Load and scale Q[16, 256] once into BF16 LDS (`rsqrtf(256) == 0.0625f`).
    constexpr float scale = 0.0625f;
    const float* q_base = q + static_cast<uint64_t>(b) * (16u * 256u);
    {
        uint32_t qh = tid >> 3;          // 0..15 (16 heads)
        uint32_t qc0 = (tid & 7u) * 32u; // 8 threads per head x 32 elems = 256
        const float4* q4 = reinterpret_cast<const float4*>(q_base + static_cast<uint64_t>(qh) * 256u + qc0);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(&sh_q[qh][qc0]);
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float4 v = q4[i];
            uint32_t p0 = static_cast<uint32_t>(f32_to_bf16_rne(v.x * scale))
                        | (static_cast<uint32_t>(f32_to_bf16_rne(v.y * scale)) << 16);
            uint32_t p1 = static_cast<uint32_t>(f32_to_bf16_rne(v.z * scale))
                        | (static_cast<uint32_t>(f32_to_bf16_rne(v.w * scale)) << 16);
            dst_u32[i * 2u] = p0;
            dst_u32[i * 2u + 1u] = p1;
        }
    }
    if (tid < 16u) {
        sh_m[tid] = -INFINITY;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    // Register-resident FP32 output accumulators: wave `w` owns cols `[w*64 .. w*64 + 63]`.
    v8f32 vo0 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vo1 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vo2 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vo3 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t k_row = tid >> 2;        // 0..31 (32 keys)
    uint32_t k_qtr = tid & 3u;        // 0..3 (64 elems each -> 256)
    uint32_t k_grp = k_qtr >> 1;      // 0 for d < 128, 1 for d >= 128
    uint32_t k_d0 = k_qtr * 64u;
    uint32_t wave_n = wave >> 1;      // 0..1 (keys 0..15 or 16..31)
    uint32_t wave_k = wave & 1u;      // 0..1 (dim 0..127 or 128..255)
    uint32_t c0 = wave * 64u;
    bool fp8_kv = (k_sc != nullptr);
    const float* k_f32 = fp8_kv ? nullptr : reinterpret_cast<const float*>(k_q);
    const float* v_f32 = fp8_kv ? nullptr : reinterpret_cast<const float*>(v_q);

    for (uint32_t t0 = 0u; t0 < n_sel; t0 += 32u) {
        uint32_t tn = (n_sel - t0 < 32u) ? (n_sel - t0) : 32u;

        // 1. Load & convert K[tn, 256] (FP8-E4M3*UE8M0 or FP32 -> BF16) into sh_kv.k[32][264],
        //    prefetching FP8 V into registers (no sh_pos barrier; 4 threads broadcast sel_b via L1).
        uint32_t pos = (k_row < tn) ? ((sel_b != nullptr) ? sel_b[t0 + k_row] : (t0 + k_row)) : 0u;
        uint4 vp_buf[4];
        float vs_val = 0.0f;
        if (k_row < tn) {
            if (fp8_kv) {
                float ks = k_sc[static_cast<uint64_t>(pos) * 2u + k_grp];
                vs_val = v_sc[static_cast<uint64_t>(pos) * 2u + k_grp];
                const uint4* kp4 = reinterpret_cast<const uint4*>(k_q + static_cast<uint64_t>(pos) * 256u + k_d0);
                const uint4* vp4 = reinterpret_cast<const uint4*>(v_q + static_cast<uint64_t>(pos) * 256u + k_d0);
                uint4 pks[4] = {kp4[0], kp4[1], kp4[2], kp4[3]};
                vp_buf[0] = vp4[0]; vp_buf[1] = vp4[1]; vp_buf[2] = vp4[2]; vp_buf[3] = vp4[3];
                uint4* dst_k = reinterpret_cast<uint4*>(&sh_kv.k[k_row][k_d0]);
                #pragma unroll
                for (uint32_t q4i = 0u; q4i < 4u; ++q4i) {
                    uint4 pk = pks[q4i];
                    uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
                    uint32_t out_u32[8];
                    #pragma unroll
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        uint32_t u = ws[wi];
                        float f0 = e4m3_code_to_f32(static_cast<uint8_t>(u & 0xFFu)) * ks;
                        float f1 = e4m3_code_to_f32(static_cast<uint8_t>((u >> 8) & 0xFFu)) * ks;
                        float f2 = e4m3_code_to_f32(static_cast<uint8_t>((u >> 16) & 0xFFu)) * ks;
                        float f3 = e4m3_code_to_f32(static_cast<uint8_t>((u >> 24) & 0xFFu)) * ks;
                        out_u32[wi * 2u] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
                        out_u32[wi * 2u + 1u] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
                    }
                    dst_k[q4i * 2u] = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
                    dst_k[q4i * 2u + 1u] = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
                }
            } else {
                const float4* kf4 = reinterpret_cast<const float4*>(k_f32 + static_cast<uint64_t>(pos) * 256u + k_d0);
                uint32_t* dst_k = reinterpret_cast<uint32_t*>(&sh_kv.k[k_row][k_d0]);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    float4 v = kf4[i];
                    dst_k[i * 2u] = static_cast<uint32_t>(f32_to_bf16_rne(v.x))
                                  | (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16);
                    dst_k[i * 2u + 1u] = static_cast<uint32_t>(f32_to_bf16_rne(v.z))
                                       | (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16);
                }
            }
        } else {
            uint4* dst_k = reinterpret_cast<uint4*>(&sh_kv.k[k_row][k_d0]);
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) dst_k[i] = z;
        }
        __syncthreads();

        // 2. S[16, 32] = Q[16, 256] @ K[32, 256]^T via BF16 WMMA (4 waves: 2 N-halves x 2 K-halves).
        v8f32 vs = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t ks_start = wave_k * 128u;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 128u; ks += 16u) {
            v16bf16 vq = load_v16bf16_lds(&sh_q[r_lane][ks_start + ks]);
            v16bf16 vk = load_v16bf16_lds(&sh_kv.k[wave_n * 16u + r_lane][ks_start + ks]);
            vs = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vq, vk, vs);
        }
        if (wave_k == 0u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                sh_s[i * 2u + half][wave_n * 16u + r_lane] = vs[i];
            }
        }
        __syncthreads();
        if (wave_k == 1u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                sh_s[i * 2u + half][wave_n * 16u + r_lane] += vs[i];
            }
        }
        // 3. sh_kv.k is dead after the barrier above: unpack/convert V[tn, 256] transposed into
        //    sh_kv.vt[256][40] in the same barrier epoch as the sh_s accumulation!
        if (k_row < tn) {
            if (fp8_kv) {
                #pragma unroll
                for (uint32_t q4i = 0u; q4i < 4u; ++q4i) {
                    uint4 pk = vp_buf[q4i];
                    uint32_t ws[4] = {pk.x, pk.y, pk.z, pk.w};
                    uint32_t d_base = k_d0 + q4i * 16u;
                    #pragma unroll
                    for (uint32_t wi = 0u; wi < 4u; ++wi) {
                        uint32_t u = ws[wi];
                        uint32_t dd = d_base + wi * 4u;
                        sh_kv.vt[dd + 0u][k_row] = static_cast<uint16_t>(__float_as_uint(e4m3_code_to_f32(static_cast<uint8_t>(u & 0xFFu)) * vs_val) >> 16);
                        sh_kv.vt[dd + 1u][k_row] = static_cast<uint16_t>(__float_as_uint(e4m3_code_to_f32(static_cast<uint8_t>((u >> 8) & 0xFFu)) * vs_val) >> 16);
                        sh_kv.vt[dd + 2u][k_row] = static_cast<uint16_t>(__float_as_uint(e4m3_code_to_f32(static_cast<uint8_t>((u >> 16) & 0xFFu)) * vs_val) >> 16);
                        sh_kv.vt[dd + 3u][k_row] = static_cast<uint16_t>(__float_as_uint(e4m3_code_to_f32(static_cast<uint8_t>((u >> 24) & 0xFFu)) * vs_val) >> 16);
                    }
                }
            } else {
                const float4* vf4 = reinterpret_cast<const float4*>(v_f32 + static_cast<uint64_t>(pos) * 256u + k_d0);
                #pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    float4 v = vf4[i];
                    uint32_t dd = k_d0 + i * 4u;
                    sh_kv.vt[dd + 0u][k_row] = f32_to_bf16_rne(v.x);
                    sh_kv.vt[dd + 1u][k_row] = f32_to_bf16_rne(v.y);
                    sh_kv.vt[dd + 2u][k_row] = f32_to_bf16_rne(v.z);
                    sh_kv.vt[dd + 3u][k_row] = f32_to_bf16_rne(v.w);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t e = 0u; e < 64u; ++e) {
                sh_kv.vt[k_d0 + e][k_row] = 0u;
            }
        }
        __syncthreads();

        // 4. Exact FP32 online softmax: each of 4 waves updates 4 heads across all 32 keys.
        #pragma unroll
        for (uint32_t hi = 0u; hi < 4u; ++hi) {
            uint32_t h = wave * 4u + hi;
            float s = (lane < tn) ? sh_s[h][lane] : -INFINITY;
            float tile_m = __shfl(warp_max(s), 0, WARP);
            float old_m = sh_m[h];
            float new_m = fmaxf(old_m, tile_m);
            float alpha = (old_m == -INFINITY) ? 0.0f : expf(old_m - new_m);
            float p = (lane < tn) ? expf(s - new_m) : 0.0f;
            float tile_l = __shfl(warp_sum(p), 0, WARP);
            if (lane == 0u) {
                sh_m[h] = new_m;
                sh_l[h] = sh_l[h] * alpha + tile_l;
                sh_alpha[h] = alpha;
            }
            sh_p[h][lane] = f32_to_bf16_rne(p);
        }
        __syncthreads();

        // 5. Rescale running O accumulators by alpha and accumulate O += P[16, 32] @ V[32, 256] via WMMA.
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            float a = sh_alpha[i * 2u + half];
            vo0[i] *= a;
            vo1[i] *= a;
            vo2[i] *= a;
            vo3[i] *= a;
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 32u; ks += 16u) {
            v16bf16 vp = load_v16bf16_lds(&sh_p[r_lane][ks]);
            v16bf16 vv0 = load_v16bf16_lds(&sh_kv.vt[c0 + 0u + r_lane][ks]);
            vo0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vp, vv0, vo0);
            v16bf16 vv1 = load_v16bf16_lds(&sh_kv.vt[c0 + 16u + r_lane][ks]);
            vo1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vp, vv1, vo1);
            v16bf16 vv2 = load_v16bf16_lds(&sh_kv.vt[c0 + 32u + r_lane][ks]);
            vo2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vp, vv2, vo2);
            v16bf16 vv3 = load_v16bf16_lds(&sh_kv.vt[c0 + 48u + r_lane][ks]);
            vo3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vp, vv3, vo3);
        }
        __syncthreads();
    }

    // Final normalization and coalesced store to out[b, 16, 256].
    float* o_base = out + static_cast<uint64_t>(b) * (16u * 256u);
    #pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        uint32_t h = i * 2u + half;
        float inv_l = (sh_l[h] > 0.0f) ? (1.0f / sh_l[h]) : 0.0f;
        float* oh = o_base + static_cast<uint64_t>(h) * 256u;
        oh[c0 + 0u + r_lane] = vo0[i] * inv_l;
        oh[c0 + 16u + r_lane] = vo1[i] * inv_l;
        oh[c0 + 32u + r_lane] = vo2[i] * inv_l;
        oh[c0 + 48u + r_lane] = vo3[i] * inv_l;
    }
}

// 65. In-place per-row circular right-shift for zero-byte L2/channel de-camping on
//     `cols >= 4096 && cols % 4096 == 0` weights (`BF16`, `Q8_0`, and `MXFP4`).
//     Each row `r` (`local_r = r % rows_per_matrix`) shifts right by `(local_r & 31) * unit_bytes`
//     inside LDS (`row_bytes <= 24576`), so logical column `k` lands at `(k + rot) % cols`.
//     Grid: (total_rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_rotate_rows_in_place(
    uint8_t* __restrict__ data,
    uint32_t total_rows,
    uint32_t rows_per_matrix,
    uint32_t row_bytes,
    uint32_t unit_bytes
) {
    uint32_t r = blockIdx.x;
    if (r >= total_rows) return;
    uint32_t local_r = r % rows_per_matrix;
    uint32_t shift = (local_r & 31u) * unit_bytes;
    if (shift == 0u || row_bytes > 24576u) return;

    __shared__ alignas(4) uint8_t sh_row[24576];
    uint8_t* row_ptr = data + static_cast<uint64_t>(r) * row_bytes;
    if ((row_bytes & 3u) == 0u && (shift & 3u) == 0u) {
        uint32_t n4 = row_bytes >> 2;
        uint32_t s4 = shift >> 2;
        uint32_t* row_u32 = reinterpret_cast<uint32_t*>(row_ptr);
        uint32_t* sh_u32 = reinterpret_cast<uint32_t*>(sh_row);
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            sh_u32[i] = row_u32[i];
        }
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
            uint32_t dst = i + s4;
            if (dst >= n4) dst -= n4;
            row_u32[dst] = sh_u32[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
            sh_row[i] = row_ptr[i];
        }
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < row_bytes; i += blockDim.x) {
            uint32_t dst = i + shift;
            if (dst >= row_bytes) dst -= row_bytes;
            row_ptr[dst] = sh_row[i];
        }
    }
}

// 66. Convert FP32 `[batch, cols]` -> BF16 `[batch, cols]` with per-row circular right-shift
//     `(b & 31) * 64` (used before rotated `wmma_128` projections such as `DSA wo`).
//     Grid: (ceil(cols / 256), batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_f32_to_bf16_rot(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t batch,
    uint32_t cols
) {
    uint32_t b = blockIdx.y;
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= batch || c >= cols) return;
    uint32_t shift = (b & 31u) << 6;
    uint32_t phys_c = shift ? rot_idx(c, shift, cols) : c;
    dst[static_cast<uint64_t>(b) * cols + phys_c] = f32_to_bf16_rne(src[static_cast<uint64_t>(b) * cols + c]);
}

// 67. 512-thread (16-wave = 4 M-waves x 4 N-waves) `BM=128, BN=256, BK=64` MXFP4 MoE WMMA
//     (`148` VGPRs, `0` spill, `55,808 B` LDS): doubles N-tile reuse of `sh_a`, halves `exp_mid`
//     reads on `w2`, uses zero-VMEM `v_perm_b32` E2M1 dequant, and supports `x_rot`/`w_rot`/
//     `out_is_bf16 == 2` circular row-K rotation.
//     Grid: (ceil(rows / 256), max_tiles, 1), Block: (512, 1, 1).
extern "C" __global__ __launch_bounds__(512, 1) void nemochonk_moe_mxfp4_grouped_wmma_m128_n256(
    const uint8_t* __restrict__ all_codes,
    const uint8_t* __restrict__ all_scales,
    const uint32_t* __restrict__ tile_eid,
    const uint32_t* __restrict__ tile_start,
    const uint32_t* __restrict__ tile_count,
    const uint32_t* __restrict__ n_tiles_ptr,
    const uint32_t* __restrict__ sorted_slots,
    const uint16_t* __restrict__ x_bf16,
    void* __restrict__ out_raw,
    uint32_t rows,
    uint32_t cols,
    uint32_t top_k,
    uint32_t x_is_per_slot,
    uint32_t apply_clamped_relu2,
    float clamp_scale,
    uint32_t out_is_bf16
) {
    uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= *n_tiles_ptr) return;
    uint32_t eid = tile_eid[tile_idx];
    uint32_t t0 = tile_start[tile_idx];
    uint32_t nb = tile_count[tile_idx];

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wave_m = wave >> 2; // 0..3 (32 M rows each -> 128)
    uint32_t wave_n = wave & 3u; // 0..3 (64 N rows each -> 256)
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;
    uint32_t r0 = blockIdx.x * 256u;

    __shared__ uint16_t sh_a[128][72];
    __shared__ uint16_t sh_b[256][72];
    __shared__ uint32_t sh_slots[128];

    if (tid < nb) sh_slots[tid] = sorted_slots[t0 + tid];
    __syncthreads();

    uint64_t code_row_bytes = cols >> 1;
    uint64_t scale_row_bytes = cols >> 5;
    const uint8_t* exp_codes = all_codes + static_cast<uint64_t>(eid) * rows * code_row_bytes;
    const uint8_t* exp_scales = all_scales + static_cast<uint64_t>(eid) * rows * scale_row_bytes;

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0}, vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc02 = {0, 0, 0, 0, 0, 0, 0, 0}, vc03 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0}, vc11 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc12 = {0, 0, 0, 0, 0, 0, 0, 0}, vc13 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;        // 0..63
    uint32_t a_k = (tid & 7u) * 8u; // 0, 8, ..., 56
    uint32_t b_row = tid >> 1;      // 0..255
    uint32_t b_blk = tid & 1u;      // 0..1
    uint32_t gr = r0 + b_row;
    uint32_t bk_off = b_blk * 32u;
    uint32_t wm0 = wave_m * 32u;
    uint32_t wn0 = wave_n * 64u;
    bool active0 = (wm0 < nb);
    bool active1 = (wm0 + 16u < nb);

    uint32_t per_slot = x_is_per_slot & 1u;
    uint32_t x_rot = x_is_per_slot & 2u;
    uint32_t w_rot = x_is_per_slot & 4u;
    uint32_t num_blocks = cols >> 5;
    uint32_t b_rot = (w_rot != 0u) ? ((gr & 31u) * 2u) : 0u;

    const uint16_t* ap[2];
    uint32_t a_rot[2];
    #pragma unroll
    for (uint32_t i = 0; i < 2u; ++i) {
        uint32_t m = i * 64u + a_m;
        if (m < nb) {
            uint32_t s = sh_slots[m];
            uint32_t x_row = per_slot ? s : (s / top_k);
            ap[i] = x_bf16 + static_cast<uint64_t>(x_row) * cols + a_k;
            a_rot[i] = (x_rot != 0u) ? ((x_row & 31u) << 6) : 0u;
        } else {
            ap[i] = nullptr;
            a_rot[i] = 0u;
        }
    }
    const uint4* codes_row = (gr < rows)
        ? reinterpret_cast<const uint4*>(exp_codes + static_cast<uint64_t>(gr) * code_row_bytes)
        : nullptr;
    const uint8_t* scales_row = (gr < rows)
        ? (exp_scales + static_cast<uint64_t>(gr) * scale_row_bytes)
        : nullptr;

    uint4 pa[2];
    #pragma unroll
    for (uint32_t i = 0; i < 2u; ++i) {
        if (ap[i] != nullptr) {
            uint32_t kx0 = (x_rot != 0u) ? a_rot[i] : 0u;
            pa[i] = *reinterpret_cast<const uint4*>(ap[i] + kx0);
        } else {
            pa[i] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    uint32_t blk0 = (b_rot != 0u) ? rot_idx(b_blk, b_rot, num_blocks) : b_blk;
    uint4 pack = (codes_row != nullptr) ? codes_row[blk0] : make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc_byte = (scales_row != nullptr) ? scales_row[blk0] : 0u;
    uint4 pb_bf16[4];

    auto dequant_b = [&]() {
        if (codes_row != nullptr) {
            float sc_half = e8m0_to_f32(sc_byte) * 0.5f;
            uint32_t words[4] = {pack.x, pack.y, pack.z, pack.w};
            #pragma unroll
            for (uint32_t w = 0; w < 4u; ++w) {
                uint32_t u = words[w];
                float f0 = e2m1_x2_to_f32(u) * sc_half, f1 = e2m1_x2_to_f32(u >> 4) * sc_half;
                float f2 = e2m1_x2_to_f32(u >> 8) * sc_half, f3 = e2m1_x2_to_f32(u >> 12) * sc_half;
                float f4 = e2m1_x2_to_f32(u >> 16) * sc_half, f5 = e2m1_x2_to_f32(u >> 20) * sc_half;
                float f6 = e2m1_x2_to_f32(u >> 24) * sc_half, f7 = e2m1_x2_to_f32(u >> 28) * sc_half;
                pb_bf16[w].x = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
                pb_bf16[w].y = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
                pb_bf16[w].z = __builtin_amdgcn_perm(__float_as_uint(f5), __float_as_uint(f4), 0x07060302u);
                pb_bf16[w].w = __builtin_amdgcn_perm(__float_as_uint(f7), __float_as_uint(f6), 0x07060302u);
            }
        } else {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            pb_bf16[0] = z; pb_bf16[1] = z; pb_bf16[2] = z; pb_bf16[3] = z;
        }
    };
    auto store_lds = [&]() {
        *reinterpret_cast<uint4*>(&sh_a[a_m][a_k]) = pa[0];
        *reinterpret_cast<uint4*>(&sh_a[64u + a_m][a_k]) = pa[1];
        *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 0u]) = pb_bf16[0];
        *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 8u]) = pb_bf16[1];
        *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 16u]) = pb_bf16[2];
        *reinterpret_cast<uint4*>(&sh_b[b_row][bk_off + 24u]) = pb_bf16[3];
    };

    dequant_b();
    store_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) {
            uint32_t next_k = k0 + 64u;
            uint32_t next_blk = (next_k >> 5) + b_blk;
            if (b_rot != 0u) next_blk = rot_idx(next_blk, b_rot, num_blocks);
            #pragma unroll
            for (uint32_t i = 0; i < 2u; ++i) {
                if (ap[i] != nullptr) {
                    uint32_t kx = (x_rot != 0u) ? rot_idx(next_k, a_rot[i], cols) : next_k;
                    pa[i] = *reinterpret_cast<const uint4*>(ap[i] + kx);
                }
            }
            if (codes_row != nullptr) {
                pack = codes_row[next_blk];
                sc_byte = scales_row[next_blk];
            }
        }

        if (active0) {
            #pragma unroll 1
            for (uint32_t ks = 0; ks < 64u; ks += 16u) {
                v16bf16 va0 = load_v16bf16_lds(&sh_a[wm0 + r_lane][ks]);
                v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
                vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
                v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
                vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
                v16bf16 vb2 = load_v16bf16_lds(&sh_b[wn0 + 32u + r_lane][ks]);
                vc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb2, vc02);
                v16bf16 vb3 = load_v16bf16_lds(&sh_b[wn0 + 48u + r_lane][ks]);
                vc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb3, vc03);
                if (active1) {
                    v16bf16 va1 = load_v16bf16_lds(&sh_a[wm0 + 16u + r_lane][ks]);
                    vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
                    vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
                    vc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb2, vc12);
                    vc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb3, vc13);
                }
            }
        }

        if (k0 + 64u < cols) {
            dequant_b();
            __syncthreads();
            store_lds();
            __syncthreads();
        }
    }

    if (!active0) return;
    uint32_t out_r0 = r0 + wn0 + r_lane;
    float inv_clamp = apply_clamped_relu2 ? (1.0f / clamp_scale) : 0.0f;
    if (out_is_bf16 != 0u) {
        uint16_t* out_bf16 = reinterpret_cast<uint16_t*>(out_raw);
        uint32_t out_rot = (out_is_bf16 == 2u) ? 1u : 0u;
        #pragma unroll 1
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = wm0 + i * 2u + half;
            if (m0 < nb) {
                uint32_t s_id = sh_slots[m0];
                uint64_t sb = static_cast<uint64_t>(s_id) * rows;
                uint32_t rshift = out_rot ? ((s_id & 31u) << 6) : 0u;
                float vals[4] = {vc00[i], vc01[i], vc02[i], vc03[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out_bf16[sb + (rshift ? rot_idx(oc, rshift, rows) : oc)] = f32_to_bf16_rne(v);
                    }
                }
            }
            if (active1 && (m0 + 16u) < nb) {
                uint32_t s_id = sh_slots[m0 + 16u];
                uint64_t sb = static_cast<uint64_t>(s_id) * rows;
                uint32_t rshift = out_rot ? ((s_id & 31u) << 6) : 0u;
                float vals[4] = {vc10[i], vc11[i], vc12[i], vc13[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out_bf16[sb + (rshift ? rot_idx(oc, rshift, rows) : oc)] = f32_to_bf16_rne(v);
                    }
                }
            }
        }
    } else {
        float* out_f32 = reinterpret_cast<float*>(out_raw);
        #pragma unroll 1
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = wm0 + i * 2u + half;
            if (m0 < nb) {
                uint64_t sb = static_cast<uint64_t>(sh_slots[m0]) * rows;
                if (out_r0 < rows) {
                    float v = vc00[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[sb + out_r0] = v;
                }
                if (out_r0 + 16u < rows) {
                    float v = vc01[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[sb + out_r0 + 16u] = v;
                }
                if (out_r0 + 32u < rows) {
                    float v = vc02[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[sb + out_r0 + 32u] = v;
                }
                if (out_r0 + 48u < rows) {
                    float v = vc03[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[sb + out_r0 + 48u] = v;
                }
            }
            if (active1 && (m0 + 16u) < nb) {
                uint64_t sb = static_cast<uint64_t>(sh_slots[m0 + 16u]) * rows;
                if (out_r0 < rows) {
                    float v = vc10[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[sb + out_r0] = v;
                }
                if (out_r0 + 16u < rows) {
                    float v = vc11[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[sb + out_r0 + 16u] = v;
                }
                if (out_r0 + 32u < rows) {
                    float v = vc12[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[sb + out_r0 + 32u] = v;
                }
                if (out_r0 + 48u < rows) {
                    float v = vc13[i];
                    if (apply_clamped_relu2 != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                    out_f32[sb + out_r0 + 48u] = v;
                }
            }
        }
    }
}

// 68. Fused conv1d+SiLU+L2norm+decay/beta + parallel Phase-1 Chunked WY GDP (`C = 16`, `N = 48`):
//     Runs across ALL `(heads_v, ceil(batch / 16))` chunks in parallel (6,144 WGs at `B = 4096`),
//     keeping `k`, `v`, `G`, and `beta` in LDS without writing/reading them through DRAM.
//     Writes Phase-2 inputs: `q_hm`, `kd_hm`, `u0_hm`, `expg_hm`, `w_out`, and `at_out`
//     (where `w_out` + `at_out` reuse `scratch.exp_mid`, zero extra VRAM).
//     Templated on `FUSED_BF16` to eliminate runtime branches and VGPR pressure inside the conv loop.
//     Grid: (heads_v, ceil(batch / 16), 1), Block: (256, 1, 1).
template <bool FUSED_BF16>
__device__ __forceinline__ void gdp_prep_wy_p1_c16_impl(
    const float* __restrict__ fused_out,
    const float* __restrict__ q_hist_in,
    const float* __restrict__ k_hist_in,
    const float* __restrict__ v_hist_in,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ q_hist_out,
    float* __restrict__ k_hist_out,
    float* __restrict__ v_hist_out,
    uint16_t* __restrict__ q_hm,
    uint16_t* __restrict__ kd_hm,
    uint16_t* __restrict__ u0_hm,
    float* __restrict__ expg_hm,
    uint16_t* __restrict__ w_out,
    uint16_t* __restrict__ at_out,
    uint32_t heads_v,
    uint32_t batch,
    uint32_t fused_stride
) {
    uint32_t hv = blockIdx.x;
    uint32_t c = blockIdx.y;
    uint32_t num_chunks = (batch + 15u) >> 4;
    if (hv >= heads_v || c >= num_chunks) return;

    uint32_t tid = threadIdx.x, wave = tid >> 5, wm = wave >> 2, wn = wave & 3u;
    uint32_t lane = tid & 31u, rl = lane & 15u, half = lane >> 4;
    uint32_t b0 = c * 16u;
    uint32_t c_len = (batch - b0 < 16u) ? (batch - b0) : 16u;
    uint32_t b_end = b0 + c_len;
    uint32_t n_steps = c_len * 3u;

    __shared__ uint16_t sh_k[48][136];
    __shared__ uint16_t sh_q[16][136];
    __shared__ uint16_t sh_v[48][64];
    __shared__ float sh_G[48];
    __shared__ float sh_expG[48];
    __shared__ float sh_invExpG[48];
    __shared__ float sh_beta[48];
    __shared__ float sh_A[48][48];
    __shared__ uint16_t sh_t_bf[48][56];

    uint32_t q_off = 0u;
    uint32_t k_off = heads_v * 128u;
    uint32_t v_off = k_off + heads_v * 384u;
    uint32_t gate_off = v_off + heads_v * 192u;
    uint32_t dec_off = gate_off + heads_v * 64u;
    uint32_t bet_off = dec_off + heads_v;
    uint32_t fstride = fused_stride & 0x7FFFFFFFu;
    const uint16_t* fused_u16 = reinterpret_cast<const uint16_t*>(fused_out);
    auto load_f = [&](uint64_t idx) -> float {
        if constexpr (FUSED_BF16) {
            return bf16_to_f32(fused_u16[idx]);
        } else {
            return fused_out[idx];
        }
    };
    auto load_f4 = [&](uint64_t idx) -> float4 {
        if constexpr (FUSED_BF16) {
            uint2 v = *reinterpret_cast<const uint2*>(fused_u16 + idx);
            return make_float4(
                bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(v.x >> 16)),
                bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(v.y >> 16))
            );
        } else {
            return *reinterpret_cast<const float4*>(fused_out + idx);
        }
    };
    auto load_f2 = [&](uint64_t idx) -> float2 {
        if constexpr (FUSED_BF16) {
            uint32_t v = *reinterpret_cast<const uint32_t*>(fused_u16 + idx);
            return make_float2(
                bf16_to_f32(static_cast<uint16_t>(v & 0xFFFFu)),
                bf16_to_f32(static_cast<uint16_t>(v >> 16))
            );
        } else {
            return *reinterpret_cast<const float2*>(fused_out + idx);
        }
    };

    // Step 1: Fused strided conv1d + SiLU + L2-norm + decay/beta across 7 waves in parallel.
    if (wave == 0u) {
        uint32_t ch0 = hv * 128u + lane * 4u;
        float w0[4], w1[4], w2[4], w3[4], h0[4], h1[4], h2[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            uint32_t ch = ch0 + j;
            const float* wc = q_conv_w + static_cast<uint64_t>(ch) * 4u;
            w0[j] = wc[0]; w1[j] = wc[1]; w2[j] = wc[2]; w3[j] = wc[3];
            for (int tap = 0; tap < 3; ++tap) {
                int src_t = static_cast<int>(b0) - (3 - tap);
                float val = (src_t < 0)
                    ? q_hist_in[static_cast<uint64_t>(ch) * 3u + static_cast<uint32_t>(src_t + 3)]
                    : load_f(static_cast<uint64_t>(src_t) * fstride + q_off + ch);
                if (tap == 0) h0[j] = val; else if (tap == 1) h1[j] = val; else h2[j] = val;
            }
        }
        float a_val = (lane == 0u) ? (-expf(a_log[hv])) : 0.0f;
        float dtb = (lane == 0u) ? dt_bias[hv] : 0.0f;
        float g_acc = 0.0f;
        uint16_t* q_dst = q_hm + static_cast<uint64_t>(hv) * batch * 128u;
        float* eg_dst = expg_hm + static_cast<uint64_t>(hv) * batch;

        for (uint32_t lt = 0; lt < 16u; ++lt) {
            if (lt < c_len) {
                uint32_t t = b0 + lt;
                uint64_t row = static_cast<uint64_t>(t) * fstride;
                float4 cur = load_f4(row + q_off + ch0);
                float x[4] = {cur.x, cur.y, cur.z, cur.w};
                float y[4];
                float ss = 0.0f;
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    float s = w0[j] * h0[j] + w1[j] * h1[j] + w2[j] * h2[j] + w3[j] * x[j];
                    y[j] = siluf_f32(s);
                    ss += y[j] * y[j];
                    h0[j] = h1[j]; h1[j] = h2[j]; h2[j] = x[j];
                }
                float inv = __shfl(rsqrtf(warp_sum(ss) + 1e-6f) * rsqrtf(128.0f), 0, WARP);
                uint2 packed = make_uint2(
                    pack_bf16_pair(y[0] * inv, y[1] * inv),
                    pack_bf16_pair(y[2] * inv, y[3] * inv)
                );
                *reinterpret_cast<uint2*>(&sh_q[lt][lane * 4u]) = packed;
                *reinterpret_cast<uint2*>(q_dst + static_cast<uint64_t>(t) * 128u + lane * 4u) = packed;
                if (lane == 0u) {
                    g_acc += a_val * softplus_f32(load_f(row + dec_off + hv) + dtb);
                    float eg = expf(g_acc), ieg = expf(-g_acc);
                    eg_dst[t] = eg;
                    sh_G[lt * 3u + 0u] = g_acc; sh_G[lt * 3u + 1u] = g_acc; sh_G[lt * 3u + 2u] = g_acc;
                    sh_expG[lt * 3u + 0u] = eg; sh_expG[lt * 3u + 1u] = eg; sh_expG[lt * 3u + 2u] = eg;
                    sh_invExpG[lt * 3u + 0u] = ieg; sh_invExpG[lt * 3u + 1u] = ieg; sh_invExpG[lt * 3u + 2u] = ieg;
                    uint64_t b_base = row + bet_off + hv * 3u;
                    sh_beta[lt * 3u + 0u] = sigmoidf_f32(load_f(b_base + 0u));
                    sh_beta[lt * 3u + 1u] = sigmoidf_f32(load_f(b_base + 1u));
                    sh_beta[lt * 3u + 2u] = sigmoidf_f32(load_f(b_base + 2u));
                }
            } else {
                *reinterpret_cast<uint2*>(&sh_q[lt][lane * 4u]) = make_uint2(0u, 0u);
                if (lane == 0u) {
                    float eg = expf(g_acc), ieg = expf(-g_acc);
                    sh_G[lt * 3u + 0u] = g_acc; sh_G[lt * 3u + 1u] = g_acc; sh_G[lt * 3u + 2u] = g_acc;
                    sh_expG[lt * 3u + 0u] = eg; sh_expG[lt * 3u + 1u] = eg; sh_expG[lt * 3u + 2u] = eg;
                    sh_invExpG[lt * 3u + 0u] = ieg; sh_invExpG[lt * 3u + 1u] = ieg; sh_invExpG[lt * 3u + 2u] = ieg;
                    sh_beta[lt * 3u + 0u] = 0.0f; sh_beta[lt * 3u + 1u] = 0.0f; sh_beta[lt * 3u + 2u] = 0.0f;
                }
            }
        }
        if (b_end == batch) {
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                float* ho = q_hist_out + static_cast<uint64_t>(ch0 + j) * 3u;
                ho[0] = h0[j]; ho[1] = h1[j]; ho[2] = h2[j];
            }
        }
    } else if (wave <= 3u) {
        uint32_t u = wave - 1u;
        uint32_t kch0 = (hv * 3u + u) * 128u + lane * 4u;
        float kw0[4], kw1[4], kw2[4], kw3[4], kh0[4], kh1[4], kh2[4];
        #pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            uint32_t ch = kch0 + j;
            const float* wc = k_conv_w + static_cast<uint64_t>(ch) * 4u;
            kw0[j] = wc[0]; kw1[j] = wc[1]; kw2[j] = wc[2]; kw3[j] = wc[3];
            for (int tap = 0; tap < 3; ++tap) {
                int src_t = static_cast<int>(b0) - (3 - tap);
                float val = (src_t < 0)
                    ? k_hist_in[static_cast<uint64_t>(ch) * 3u + static_cast<uint32_t>(src_t + 3)]
                    : load_f(static_cast<uint64_t>(src_t) * fstride + k_off + ch);
                if (tap == 0) kh0[j] = val; else if (tap == 1) kh1[j] = val; else kh2[j] = val;
            }
        }
        for (uint32_t lt = 0; lt < 16u; ++lt) {
            if (lt < c_len) {
                uint64_t row = static_cast<uint64_t>(b0 + lt) * fstride;
                float4 curk = load_f4(row + k_off + kch0);
                float xk[4] = {curk.x, curk.y, curk.z, curk.w};
                float yk[4];
                float ss = 0.0f;
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    float s = kw0[j] * kh0[j] + kw1[j] * kh1[j] + kw2[j] * kh2[j] + kw3[j] * xk[j];
                    yk[j] = siluf_f32(s);
                    ss += yk[j] * yk[j];
                    kh0[j] = kh1[j]; kh1[j] = kh2[j]; kh2[j] = xk[j];
                }
                float inv = __shfl(rsqrtf(warp_sum(ss) + 1e-6f), 0, WARP);
                *reinterpret_cast<uint2*>(&sh_k[lt * 3u + u][lane * 4u]) = make_uint2(
                    pack_bf16_pair(yk[0] * inv, yk[1] * inv),
                    pack_bf16_pair(yk[2] * inv, yk[3] * inv)
                );
            } else {
                *reinterpret_cast<uint2*>(&sh_k[lt * 3u + u][lane * 4u]) = make_uint2(0u, 0u);
            }
        }
        if (b_end == batch) {
            #pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                float* ho = k_hist_out + static_cast<uint64_t>(kch0 + j) * 3u;
                ho[0] = kh0[j]; ho[1] = kh1[j]; ho[2] = kh2[j];
            }
        }
    } else if (wave <= 6u) {
        uint32_t u = wave - 4u;
        uint32_t vch0 = (hv * 3u + u) * 64u + lane * 2u;
        float vw0[2], vw1[2], vw2[2], vw3[2], vh0[2], vh1[2], vh2[2];
        #pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            uint32_t ch = vch0 + j;
            const float* wc = v_conv_w + static_cast<uint64_t>(ch) * 4u;
            vw0[j] = wc[0]; vw1[j] = wc[1]; vw2[j] = wc[2]; vw3[j] = wc[3];
            for (int tap = 0; tap < 3; ++tap) {
                int src_t = static_cast<int>(b0) - (3 - tap);
                float val = (src_t < 0)
                    ? v_hist_in[static_cast<uint64_t>(ch) * 3u + static_cast<uint32_t>(src_t + 3)]
                    : load_f(static_cast<uint64_t>(src_t) * fstride + v_off + ch);
                if (tap == 0) vh0[j] = val; else if (tap == 1) vh1[j] = val; else vh2[j] = val;
            }
        }
        for (uint32_t lt = 0; lt < 16u; ++lt) {
            if (lt < c_len) {
                uint64_t row = static_cast<uint64_t>(b0 + lt) * fstride;
                float2 curv = load_f2(row + v_off + vch0);
                float xv[2] = {curv.x, curv.y};
                float yv[2];
                #pragma unroll
                for (uint32_t j = 0; j < 2u; ++j) {
                    float s = vw0[j] * vh0[j] + vw1[j] * vh1[j] + vw2[j] * vh2[j] + vw3[j] * xv[j];
                    yv[j] = siluf_f32(s);
                    vh0[j] = vh1[j]; vh1[j] = vh2[j]; vh2[j] = xv[j];
                }
                *reinterpret_cast<uint32_t*>(&sh_v[lt * 3u + u][lane * 2u]) = pack_bf16_pair(yv[0], yv[1]);
            } else {
                *reinterpret_cast<uint32_t*>(&sh_v[lt * 3u + u][lane * 2u]) = 0u;
            }
        }
        if (b_end == batch) {
            #pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                float* ho = v_hist_out + static_cast<uint64_t>(vch0 + j) * 3u;
                ho[0] = vh0[j]; ho[1] = vh1[j]; ho[2] = vh2[j];
            }
        }
    }
    __syncthreads();

    // Step 2: Parallel Phase-1 WY (`K@K^T`, `Q@K^T -> at_out`, `48x48` inversion, `U_0`, `W`, `K_d`).
    bool fast_exp = (sh_G[n_steps - 1u] > -40.0f);
    uint16_t* at_h = at_out + (static_cast<uint64_t>(hv) * num_chunks + c) * (16u * 48u);

    static constexpr uint8_t K_BI[6] = {0, 1, 1, 2, 2, 2};
    static constexpr uint8_t K_BJ[6] = {0, 0, 1, 0, 1, 2};
    if (wave < 6u) {
        uint32_t bi = K_BI[wave] * 16u, bj = K_BJ[wave] * 16u;
        v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 1
        for (uint32_t ks0 = 0; ks0 < 128u; ks0 += 16u) {
            v16bf16 va = load_v16bf16_lds(&sh_k[bi + rl][ks0]);
            v16bf16 vb = load_v16bf16_lds(&sh_k[bj + rl][ks0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc);
        }
        uint32_t j = bj + rl;
        float ieg_j = sh_invExpG[j];
        for (uint32_t ii = 0; ii < 8u; ++ii) {
            uint32_t i = bi + ii * 2u + half;
            float ratio = fast_exp ? (sh_expG[i] * ieg_j) : expf(sh_G[i] - sh_G[j]);
            sh_A[i][j] = (j < i && i < n_steps) ? (sh_beta[i] * ratio * acc[ii]) : ((i == j) ? 1.0f : 0.0f);
        }
    }
    if (wave >= 6u || wave == 0u) {
        uint32_t kb = (wave == 0u) ? 2u : (wave - 6u);
        uint32_t bj = kb * 16u;
        v8f32 acc = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 1
        for (uint32_t ks0 = 0; ks0 < 128u; ks0 += 16u) {
            v16bf16 va = load_v16bf16_lds(&sh_q[rl][ks0]);
            v16bf16 vb = load_v16bf16_lds(&sh_k[bj + rl][ks0]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va, vb, acc);
        }
        uint32_t j = bj + rl;
        float ieg_j = sh_invExpG[j];
        for (uint32_t ii = 0; ii < 8u; ++ii) {
            uint32_t t = ii * 2u + half;
            float ratio = fast_exp ? (sh_expG[t * 3u] * ieg_j) : expf(sh_G[t * 3u] - sh_G[j]);
            at_h[t * 48u + j] = f32_to_bf16_rne((t < c_len && j <= t * 3u + 2u) ? (ratio * acc[ii]) : 0.0f);
        }
    }
    if (wave >= 1u && wave <= 3u) {
        static constexpr uint8_t U_BI[3] = {0, 0, 1};
        static constexpr uint8_t U_BJ[3] = {1, 2, 2};
        uint32_t bi = U_BI[wave - 1u] * 16u, bj = U_BJ[wave - 1u] * 16u;
        for (uint32_t idx = lane; idx < 256u; idx += 32u) sh_A[bi + (idx >> 4)][bj + (idx & 15u)] = 0.0f;
    }
    __syncthreads();

    if (wave < 3u) {
        uint32_t off = wave * 16u;
        for (uint32_t i = 1u; i < 16u; ++i) {
            if (lane < i) {
                float sum = sh_A[off + i][off + lane];
                for (uint32_t m = lane + 1u; m < i; ++m) sum += sh_A[off + i][off + m] * sh_A[off + m][off + lane];
                sh_A[off + i][off + lane] = -sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    {
        float (*tmp)[16][16] = reinterpret_cast<float (*)[16][16]>(sh_t_bf);
        uint32_t which = wave >> 2, bi = (which == 0u) ? 16u : 32u, bj = (which == 0u) ? 0u : 16u, sub_tid = tid & 127u;
        for (uint32_t idx = sub_tid; idx < 256u; idx += 128u) {
            uint32_t r = idx >> 4, col = idx & 15u; float s = 0.0f;
            for (uint32_t m = col; m < 16u; ++m) s += sh_A[bi + r][bj + m] * sh_A[bj + m][bj + col];
            tmp[which][r][col] = s;
        }
        __syncthreads();
        for (uint32_t idx = sub_tid; idx < 256u; idx += 128u) {
            uint32_t r = idx >> 4, col = idx & 15u; float s = 0.0f;
            for (uint32_t m = 0; m <= r; ++m) s += sh_A[bi + r][bi + m] * tmp[which][m][col];
            if (which == 0u) sh_A[16u + r][col] = -s; else tmp[2][r][col] = -s;
        }
        __syncthreads();
        {
            uint32_t r = tid >> 4, col = tid & 15u; float s = 0.0f;
            for (uint32_t m = col; m < 16u; ++m) s += sh_A[32u + r][m] * sh_A[m][col];
            for (uint32_t m = 0; m < 16u; ++m) s += sh_A[32u + r][16u + m] * sh_A[16u + m][col];
            tmp[0][r][col] = s;
        }
        __syncthreads();
        {
            uint32_t r = tid >> 4, col = tid & 15u; float s = 0.0f;
            for (uint32_t m = 0; m <= r; ++m) s += sh_A[32u + r][32u + m] * tmp[0][m][col];
            sh_A[32u + r][col] = -s;
            sh_A[32u + r][16u + col] = tmp[2][r][col];
        }
        __syncthreads();
    }
    for (uint32_t idx = tid; idx < 48u * 48u; idx += 256u) {
        uint32_t r = idx / 48u, col = idx - r * 48u;
        sh_t_bf[r][col] = f32_to_bf16_rne(sh_A[r][col]);
    }
    __syncthreads();

    uint16_t (*sh_bt)[56] = reinterpret_cast<uint16_t (*)[56]>(sh_A);
    for (uint32_t idx = tid; idx < 48u * 8u; idx += 256u) {
        uint32_t s = idx >> 3, d8 = idx & 7u;
        if (s < n_steps) {
            float b_s = sh_beta[s];
            uint4 vv = *reinterpret_cast<const uint4*>(&sh_v[s][d8 * 8u]);
            uint32_t w4[4] = {vv.x, vv.y, vv.z, vv.w};
            for (uint32_t k = 0; k < 4u; ++k) {
                sh_bt[d8 * 8u + k * 2u + 0u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] & 0xFFFFu) * b_s);
                sh_bt[d8 * 8u + k * 2u + 1u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] >> 16) * b_s);
            }
        } else {
            for (uint32_t k = 0; k < 8u; ++k) sh_bt[d8 * 8u + k][s] = 0u;
        }
    }
    __syncthreads();
    uint16_t* u0_chunk = u0_hm + (static_cast<uint64_t>(hv) * batch + b0) * 192u;
    {
        uint32_t m0 = wm * 32u, n0 = wn * 16u;
        v8f32 c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 1
        for (uint32_t ks0 = 0; ks0 < 48u; ks0 += 16u) {
            v16bf16 vb = load_v16bf16_lds(&sh_bt[n0 + rl][ks0]);
            v16bf16 va0 = load_v16bf16_lds(&sh_t_bf[m0 + rl][ks0]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb, c0);
            if (wm == 0u) {
                v16bf16 va1 = load_v16bf16_lds(&sh_t_bf[16u + rl][ks0]);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb, c1);
            }
        }
        uint32_t dv = n0 + rl;
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t s0 = m0 + i * 2u + half;
            if (s0 < n_steps) u0_chunk[s0 * 64u + dv] = f32_to_bf16_rne(c0[i]);
            if (wm == 0u) {
                uint32_t s1 = 16u + i * 2u + half;
                if (s1 < n_steps) u0_chunk[s1 * 64u + dv] = f32_to_bf16_rne(c1[i]);
            }
        }
    }
    __syncthreads();
    uint16_t* w_chunk = w_out + (static_cast<uint64_t>(hv) * batch + b0) * 384u;
    for (uint32_t khalf = 0u; khalf < 2u; ++khalf) {
        uint32_t col_off = khalf * 64u;
        for (uint32_t idx = tid; idx < 48u * 8u; idx += 256u) {
            uint32_t s = idx >> 3, d8 = idx & 7u;
            if (s < n_steps) {
                float w_s = sh_beta[s] * sh_expG[s];
                uint4 kv = *reinterpret_cast<const uint4*>(&sh_k[s][col_off + d8 * 8u]);
                uint32_t w4[4] = {kv.x, kv.y, kv.z, kv.w};
                for (uint32_t k = 0; k < 4u; ++k) {
                    sh_bt[d8 * 8u + k * 2u + 0u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] & 0xFFFFu) * w_s);
                    sh_bt[d8 * 8u + k * 2u + 1u][s] = f32_to_bf16_rne(bf16_to_f32(w4[k] >> 16) * w_s);
                }
            } else {
                for (uint32_t k = 0; k < 8u; ++k) sh_bt[d8 * 8u + k][s] = 0u;
            }
        }
        __syncthreads();
        uint32_t m0 = wm * 32u, n0 = wn * 16u;
        v8f32 c0 = {0, 0, 0, 0, 0, 0, 0, 0}, c1 = {0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll 1
        for (uint32_t ks0 = 0; ks0 < 48u; ks0 += 16u) {
            v16bf16 vb = load_v16bf16_lds(&sh_bt[n0 + rl][ks0]);
            v16bf16 va0 = load_v16bf16_lds(&sh_t_bf[m0 + rl][ks0]);
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb, c0);
            if (wm == 0u) {
                v16bf16 va1 = load_v16bf16_lds(&sh_t_bf[16u + rl][ks0]);
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb, c1);
            }
        }
        uint32_t dk = col_off + n0 + rl;
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t s0 = m0 + i * 2u + half;
            if (s0 < n_steps) w_chunk[s0 * 128u + dk] = f32_to_bf16_rne(c0[i]);
            if (wm == 0u) {
                uint32_t s1 = 16u + i * 2u + half;
                if (s1 < n_steps) w_chunk[s1 * 128u + dk] = f32_to_bf16_rne(c1[i]);
            }
        }
        __syncthreads();
    }
    uint4* kd4 = reinterpret_cast<uint4*>(kd_hm + (static_cast<uint64_t>(hv) * batch + b0) * 384u);
    float g_last = sh_G[n_steps - 1u], eg_last = sh_expG[n_steps - 1u];
    for (uint32_t idx = tid; idx < 48u * 16u; idx += 256u) {
        uint32_t s = idx >> 4, d8 = idx & 15u;
        if (s < n_steps) {
            float dec_s = fast_exp ? (eg_last * sh_invExpG[s]) : expf(g_last - sh_G[s]);
            uint4 kv = *reinterpret_cast<const uint4*>(&sh_k[s][d8 * 8u]);
            uint32_t w4[4] = {kv.x, kv.y, kv.z, kv.w};
            uint32_t o4[4];
            for (uint32_t k = 0; k < 4u; ++k) {
                uint32_t lo = f32_to_bf16_rne(bf16_to_f32(w4[k] & 0xFFFFu) * dec_s);
                uint32_t hi = f32_to_bf16_rne(bf16_to_f32(w4[k] >> 16) * dec_s);
                o4[k] = lo | (hi << 16);
            }
            kd4[idx] = make_uint4(o4[0], o4[1], o4[2], o4[3]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_gdp_prep_wy_p1_c16(
    const float* __restrict__ fused_out,
    const float* __restrict__ q_hist_in,
    const float* __restrict__ k_hist_in,
    const float* __restrict__ v_hist_in,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ q_hist_out,
    float* __restrict__ k_hist_out,
    float* __restrict__ v_hist_out,
    uint16_t* __restrict__ q_hm,
    uint16_t* __restrict__ kd_hm,
    uint16_t* __restrict__ u0_hm,
    float* __restrict__ expg_hm,
    uint16_t* __restrict__ w_out,
    uint16_t* __restrict__ at_out,
    uint32_t heads_v,
    uint32_t batch,
    uint32_t fused_stride
) {
    gdp_prep_wy_p1_c16_impl<false>(
        fused_out, q_hist_in, k_hist_in, v_hist_in, q_conv_w, k_conv_w, v_conv_w, a_log, dt_bias,
        q_hist_out, k_hist_out, v_hist_out, q_hm, kd_hm, u0_hm, expg_hm, w_out, at_out,
        heads_v, batch, fused_stride
    );
}

extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_gdp_prep_wy_p1_c16_bf16(
    const float* __restrict__ fused_out,
    const float* __restrict__ q_hist_in,
    const float* __restrict__ k_hist_in,
    const float* __restrict__ v_hist_in,
    const float* __restrict__ q_conv_w,
    const float* __restrict__ k_conv_w,
    const float* __restrict__ v_conv_w,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    float* __restrict__ q_hist_out,
    float* __restrict__ k_hist_out,
    float* __restrict__ v_hist_out,
    uint16_t* __restrict__ q_hm,
    uint16_t* __restrict__ kd_hm,
    uint16_t* __restrict__ u0_hm,
    float* __restrict__ expg_hm,
    uint16_t* __restrict__ w_out,
    uint16_t* __restrict__ at_out,
    uint32_t heads_v,
    uint32_t batch,
    uint32_t fused_stride
) {
    gdp_prep_wy_p1_c16_impl<true>(
        fused_out, q_hist_in, k_hist_in, v_hist_in, q_conv_w, k_conv_w, v_conv_w, a_log, dt_bias,
        q_hist_out, k_hist_out, v_hist_out, q_hm, kd_hm, u0_hm, expg_hm, w_out, at_out,
        heads_v, batch, fused_stride
    );
}

// 69. Slim Phase-2 Chunked WY GDP recurrent scan + fused `silu(gate)` + per-head `o_norm`:
//     Consumes precomputed `(q_hm, kd_hm, u0_hm, w_hm, at_hm, expg_hm)` from `nemochonk_gdp_prep_wy_p1_c16`,
//     removing all WY inversion and intra-chunk factorizations from the serial chunk loop.
//     Grid: (heads_v, 1, 1), Block: (256, 1, 1).
extern "C" __global__ __launch_bounds__(256, 1) void nemochonk_gdp_wy_p2_c16(
    float* __restrict__ recurrent,
    const uint16_t* __restrict__ q_hm,
    const uint16_t* __restrict__ kd_hm,
    const uint16_t* __restrict__ u0_hm,
    const uint16_t* __restrict__ w_hm,
    const uint16_t* __restrict__ at_hm,
    const float* __restrict__ gate_all,
    const float* __restrict__ expg_hm,
    const float* __restrict__ o_norm_w,
    void* __restrict__ out_raw,
    uint32_t heads_v,
    uint32_t batch,
    uint32_t gate_stride,
    uint32_t gate_offset,
    float norm_eps,
    uint32_t out_is_bf16
) {
    uint32_t hv = blockIdx.x;
    if (hv >= heads_v) return;
    uint32_t tid = threadIdx.x, wave = tid >> 5, wm = wave >> 2, wn = wave & 3u;
    uint32_t lane = tid & 31u, rl = lane & 15u, half = lane >> 4;
    uint32_t wm0 = wm * 32u, wn0 = wn * 32u;

    __shared__ uint16_t sh_w[48][136];
    __shared__ uint16_t sh_q[16][136];
    __shared__ uint16_t sh_U[48][64];
    __shared__ uint16_t sh_at[16][56];
    __shared__ float sh_expG[16];
    __shared__ float sh_onw[64];
    __shared__ union {
        uint16_t s[64][136];
        struct { uint16_t vn[64][56]; uint16_t kd[128][56]; } p3;
        float out_f32[16][64];
    } u;

    if (tid < 64u) sh_onw[tid] = o_norm_w[hv * 64u + tid];
    float* S = recurrent + static_cast<uint64_t>(hv) * (64u * 128u);
    const uint16_t* q_h = q_hm + static_cast<uint64_t>(hv) * batch * 128u;
    const uint16_t* kd_h = kd_hm + static_cast<uint64_t>(hv) * batch * 384u;
    const uint16_t* u0_h = u0_hm + static_cast<uint64_t>(hv) * batch * 192u;
    const uint16_t* w_h = w_hm + static_cast<uint64_t>(hv) * batch * 384u;
    uint32_t num_chunks = (batch + 15u) >> 4;
    const uint16_t* at_h = at_hm + static_cast<uint64_t>(hv) * num_chunks * (16u * 48u);
    const float* eg_h = expg_hm + static_cast<uint64_t>(hv) * batch;
    uint64_t os = static_cast<uint64_t>(heads_v) * 64u;

    v8f32 vs00, vs01, vs10, vs11;
    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t r0 = wm0 + i * 2u + half;
        vs00[i] = S[r0 * 128u + wn0 + rl];
        vs01[i] = S[r0 * 128u + wn0 + 16u + rl];
        vs10[i] = S[(r0 + 16u) * 128u + wn0 + rl];
        vs11[i] = S[(r0 + 16u) * 128u + wn0 + 16u + rl];
    }

    for (uint32_t c = 0; c < num_chunks; ++c) {
        uint32_t b0 = c * 16u;
        uint32_t c_len = (batch - b0 < 16u) ? (batch - b0) : 16u;
        uint32_t n_steps = c_len * 3u;

        if (tid < 16u) sh_expG[tid] = (tid < c_len) ? eg_h[b0 + tid] : 1.0f;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_h + static_cast<uint64_t>(b0) * 384u);
        for (uint32_t idx = tid; idx < 48u * 16u; idx += 256u) {
            uint32_t s = idx >> 4, d8 = idx & 15u;
            *reinterpret_cast<uint4*>(&sh_w[s][d8 * 8u]) = (s < n_steps) ? w4[idx] : make_uint4(0u, 0u, 0u, 0u);
        }
        {
            uint32_t t = tid >> 4, d8 = tid & 15u;
            const uint4* q4 = reinterpret_cast<const uint4*>(q_h + static_cast<uint64_t>(b0) * 128u);
            *reinterpret_cast<uint4*>(&sh_q[t][d8 * 8u]) = (t < c_len) ? q4[tid] : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint4* u4 = reinterpret_cast<const uint4*>(u0_h + static_cast<uint64_t>(b0) * 192u);
        for (uint32_t idx = tid; idx < 48u * 8u; idx += 256u) {
            uint32_t s = idx >> 3, d8 = idx & 7u;
            *reinterpret_cast<uint4*>(&sh_U[s][d8 * 8u]) = (s < n_steps) ? u4[idx] : make_uint4(0u, 0u, 0u, 0u);
        }
        const uint16_t* at_c = at_h + static_cast<uint64_t>(c) * (16u * 48u);
        for (uint32_t idx = tid; idx < 16u * 48u; idx += 256u) {
            uint32_t r = idx / 48u, col = idx - r * 48u;
            sh_at[r][col] = at_c[idx];
        }
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t r0 = wm0 + i * 2u + half;
            u.s[r0][wn0 + rl] = f32_to_bf16_rne(vs00[i]);
            u.s[r0][wn0 + 16u + rl] = f32_to_bf16_rne(vs01[i]);
            u.s[r0 + 16u][wn0 + rl] = f32_to_bf16_rne(vs10[i]);
            u.s[r0 + 16u][wn0 + 16u + rl] = f32_to_bf16_rne(vs11[i]);
        }
        __syncthreads();

        v8f32 vv0 = {0, 0, 0, 0, 0, 0, 0, 0}, vv1 = {0, 0, 0, 0, 0, 0, 0, 0};
        uint32_t v_n0 = wn * 16u, v_m0 = wm * 32u;
        #pragma unroll 1
        for (uint32_t ks0 = 0; ks0 < 128u; ks0 += 16u) {
            v16bf16 vb = load_v16bf16_lds(&u.s[v_n0 + rl][ks0]);
            v16bf16 va0 = load_v16bf16_lds(&sh_w[v_m0 + rl][ks0]);
            vv0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb, vv0);
            v16bf16 va1 = (wm == 0u) ? load_v16bf16_lds(&sh_w[16u + rl][ks0]) : load_v16bf16_lds(&sh_q[rl][ks0]);
            vv1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb, vv1);
        }
        __syncthreads();

        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t s0 = v_m0 + i * 2u + half, dv = v_n0 + rl;
            u.p3.vn[dv][s0] = f32_to_bf16_rne((s0 < n_steps) ? (bf16_to_f32(sh_U[s0][dv]) - vv0[i]) : 0.0f);
            if (wm == 0u) {
                uint32_t s1 = 16u + i * 2u + half;
                u.p3.vn[dv][s1] = f32_to_bf16_rne((s1 < n_steps) ? (bf16_to_f32(sh_U[s1][dv]) - vv1[i]) : 0.0f);
            }
        }
        const uint4* kd4 = reinterpret_cast<const uint4*>(kd_h + static_cast<uint64_t>(b0) * 384u);
        for (uint32_t idx = tid; idx < 48u * 16u; idx += 256u) {
            uint32_t s = idx >> 4, d8 = idx & 15u;
            if (s < n_steps) {
                uint4 kv = kd4[idx]; uint32_t w4[4] = {kv.x, kv.y, kv.z, kv.w};
                for (uint32_t k = 0; k < 4u; ++k) {
                    u.p3.kd[d8 * 8u + k * 2u + 0u][s] = static_cast<uint16_t>(w4[k] & 0xFFFFu);
                    u.p3.kd[d8 * 8u + k * 2u + 1u][s] = static_cast<uint16_t>(w4[k] >> 16);
                }
            } else {
                for (uint32_t k = 0; k < 8u; ++k) u.p3.kd[d8 * 8u + k][s] = 0u;
            }
        }
        __syncthreads();

        float eg_last = sh_expG[c_len - 1u];
        for (uint32_t i = 0; i < 8u; ++i) {
            vs00[i] *= eg_last; vs01[i] *= eg_last; vs10[i] *= eg_last; vs11[i] *= eg_last;
        }
        if (wm == 1u) {
            for (uint32_t i = 0; i < 8u; ++i) vv1[i] *= sh_expG[i * 2u + half];
        }
        #pragma unroll 1
        for (uint32_t ks0 = 0; ks0 < 48u; ks0 += 16u) {
            v16bf16 va0 = load_v16bf16_lds(&u.p3.vn[wm0 + rl][ks0]);
            v16bf16 va1 = load_v16bf16_lds(&u.p3.vn[wm0 + 16u + rl][ks0]);
            v16bf16 vb0 = load_v16bf16_lds(&u.p3.kd[wn0 + rl][ks0]);
            v16bf16 vb1 = load_v16bf16_lds(&u.p3.kd[wn0 + 16u + rl][ks0]);
            vs00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vs00);
            vs01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vs01);
            vs10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vs10);
            vs11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vs11);
            if (wm == 1u) {
                v16bf16 vat = load_v16bf16_lds(&sh_at[rl][ks0]);
                v16bf16 vvn = load_v16bf16_lds(&u.p3.vn[wn * 16u + rl][ks0]);
                vv1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(vat, vvn, vv1);
            }
        }
        __syncthreads();

        if (wm == 1u) {
            uint32_t dv = wn * 16u + rl;
            for (uint32_t i = 0; i < 8u; ++i) u.out_f32[i * 2u + half][dv] = vv1[i];
        }
        __syncthreads();

        bool gate_bf16 = (gate_stride & 0x80000000u) != 0u;
        uint32_t gstride = gate_stride & 0x7FFFFFFFu;
        const uint16_t* gate_u16 = reinterpret_cast<const uint16_t*>(gate_all);
        for (uint32_t t = wave; t < c_len; t += 8u) {
            uint32_t g_tok = b0 + t;
            uint64_t g_off = static_cast<uint64_t>(g_tok) * gstride + gate_offset + hv * 64u;
            float g0 = gate_bf16 ? bf16_to_f32(gate_u16[g_off + lane]) : gate_all[g_off + lane];
            float g1 = gate_bf16 ? bf16_to_f32(gate_u16[g_off + lane + 32u]) : gate_all[g_off + lane + 32u];
            float v0 = u.out_f32[t][lane] * siluf_f32(g0);
            float v1 = u.out_f32[t][lane + 32u] * siluf_f32(g1);
            float ss = __shfl(warp_sum(v0 * v0 + v1 * v1), 0, WARP);
            float inv = rsqrtf(ss * (1.0f / 64.0f) + norm_eps);
            float o0 = v0 * inv * sh_onw[lane];
            float o1 = v1 * inv * sh_onw[lane + 32u];
            uint64_t dst_off = static_cast<uint64_t>(g_tok) * os + hv * 64u;
            if (out_is_bf16 != 0u) {
                uint16_t* ob = reinterpret_cast<uint16_t*>(out_raw) + dst_off;
                ob[lane] = f32_to_bf16_rne(o0);
                ob[lane + 32u] = f32_to_bf16_rne(o1);
            } else {
                float* of = reinterpret_cast<float*>(out_raw) + dst_off;
                of[lane] = o0;
                of[lane + 32u] = o1;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t r0 = wm0 + i * 2u + half;
        S[r0 * 128u + wn0 + rl] = vs00[i];
        S[r0 * 128u + wn0 + 16u + rl] = vs01[i];
        S[(r0 + 16u) * 128u + wn0 + rl] = vs10[i];
        S[(r0 + 16u) * 128u + wn0 + 16u + rl] = vs11[i];
    }
}

// 70. 512-thread (16-wave = 4 M-waves x 4 N-waves) `BM=128, BN=256, BK=64` BF16 WMMA GEMM for wide
//     target projections (`rows >= 8192`, `batch >= 1536`, e.g. GDP `w_qkvgdb [18528, 3072]` and
//     Dense `w1 [12288, 3072]`): doubles active waves/CU (8 -> 16) and halves A activation reads.
//     Grid: (ceil(batch / 128), ceil(rows / 256), 1), Block: (512, 1, 1). Requires `cols % 64 == 0`.
extern "C" __global__ __launch_bounds__(512, 1) void nemochonk_matmul_bf16_wmma_256(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ x_bf16,
    void* __restrict__ out_raw,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale,
    uint32_t out_is_bf16
) {
    uint32_t num_m = (batch + 127u) >> 7;
    uint32_t num_n = (rows + 255u) >> 8;
    constexpr uint32_t GROUP_M = 4u;
    uint32_t pid = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t tiles_per_group = GROUP_M * num_n;
    uint32_t grp = pid / tiles_per_group;
    uint32_t first_m = grp * GROUP_M;
    uint32_t cur_gm = (first_m + GROUP_M <= num_m) ? GROUP_M : (num_m - first_m);
    uint32_t rem = pid - grp * tiles_per_group;
    uint32_t b0 = (first_m + (rem % cur_gm)) * 128u;
    uint32_t r0 = (rem / cur_gm) * 256u;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wm0 = (wave >> 2) * 32u;
    uint32_t wn0 = (wave & 3u) * 64u;
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;

    __shared__ uint16_t sh_a[128][72];
    __shared__ uint16_t sh_b[256][72];

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0}, vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc02 = {0, 0, 0, 0, 0, 0, 0, 0}, vc03 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0}, vc11 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc12 = {0, 0, 0, 0, 0, 0, 0, 0}, vc13 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;        // 0..63
    uint32_t a_k = (tid & 7u) * 8u; // 0, 8, ..., 56
    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t w_rot = apply_clamped_relu2 & 2u;
    uint32_t x_rot = apply_clamped_relu2 & 4u;

    uint4 pa[2];
    uint4 pb[4];
    auto prefetch_tile = [&](uint32_t kb) {
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            uint32_t mm = i * 64u + a_m;
            if (b0 + mm < batch) {
                uint32_t kb_x = (x_rot != 0u) ? rot_idx(kb, ((b0 + mm) & 31u) << 6, cols) : kb;
                pa[i] = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<uint64_t>(b0 + mm) * cols + kb_x + a_k);
            } else {
                pa[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            uint32_t rn = i * 64u + a_m;
            if (r0 + rn < rows) {
                uint32_t kb_w = (w_rot != 0u) ? rot_idx(kb, ((r0 + rn) & 31u) << 6, cols) : kb;
                pb[i] = *reinterpret_cast<const uint4*>(weight + static_cast<uint64_t>(r0 + rn) * cols + kb_w + a_k);
            } else {
                pb[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_tile_lds = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) *reinterpret_cast<uint4*>(&sh_a[i * 64u + a_m][a_k]) = pa[i];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) *reinterpret_cast<uint4*>(&sh_b[i * 64u + a_m][a_k]) = pb[i];
    };

    prefetch_tile(0u);
    store_tile_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) prefetch_tile(k0 + 64u);
        #pragma unroll 1
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            v16bf16 va0 = load_v16bf16_lds(&sh_a[wm0 + 0u + r_lane][ks]);
            v16bf16 va1 = load_v16bf16_lds(&sh_a[wm0 + 16u + r_lane][ks]);
            v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
            vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
            vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
            v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
            vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
            vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
            v16bf16 vb2 = load_v16bf16_lds(&sh_b[wn0 + 32u + r_lane][ks]);
            vc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb2, vc02);
            vc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb2, vc12);
            v16bf16 vb3 = load_v16bf16_lds(&sh_b[wn0 + 48u + r_lane][ks]);
            vc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb3, vc03);
            vc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb3, vc13);
        }
        if (k0 + 64u < cols) {
            __syncthreads();
            store_tile_lds();
            __syncthreads();
        }
    }

    uint32_t out_r0 = r0 + wn0 + r_lane;
    uint32_t bm0 = b0 + wm0;
    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;
    if (out_is_bf16 != 0u) {
        uint16_t* out_bf16 = reinterpret_cast<uint16_t*>(out_raw);
        uint32_t out_rot = (out_is_bf16 == 2u) ? 1u : 0u;
        #pragma unroll 1
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = bm0 + i * 2u + half;
            if (m0 < batch) {
                uint64_t rb = static_cast<uint64_t>(m0) * rows;
                uint32_t rshift = out_rot ? ((m0 & 31u) << 6) : 0u;
                float vals[4] = {vc00[i], vc01[i], vc02[i], vc03[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out_bf16[rb + (rshift ? rot_idx(oc, rshift, rows) : oc)] = f32_to_bf16_rne(v);
                    }
                }
            }
            if (m0 + 16u < batch) {
                uint32_t m1 = m0 + 16u;
                uint64_t rb = static_cast<uint64_t>(m1) * rows;
                uint32_t rshift = out_rot ? ((m1 & 31u) << 6) : 0u;
                float vals[4] = {vc10[i], vc11[i], vc12[i], vc13[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out_bf16[rb + (rshift ? rot_idx(oc, rshift, rows) : oc)] = f32_to_bf16_rne(v);
                    }
                }
            }
        }
    } else {
        float* out = reinterpret_cast<float*>(out_raw);
        #pragma unroll 1
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = bm0 + i * 2u + half;
            if (m0 < batch) {
                uint64_t rb = static_cast<uint64_t>(m0) * rows;
                float vals[4] = {vc00[i], vc01[i], vc02[i], vc03[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out[rb + oc] = v;
                    }
                }
            }
            if (m0 + 16u < batch) {
                uint64_t rb = static_cast<uint64_t>(m0 + 16u) * rows;
                float vals[4] = {vc10[i], vc11[i], vc12[i], vc13[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out[rb + oc] = v;
                    }
                }
            }
        }
    }
}

// 71. 512-thread `BM=128, BN=256, BK=64` Q8_0->BF16 WMMA GEMM for wide target projections.
//     Grid: (ceil(batch / 128), ceil(rows / 256), 1), Block: (512, 1, 1). Requires `cols % 64 == 0`.
extern "C" __global__ __launch_bounds__(512, 1) void nemochonk_matmul_q8_wmma_256(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const uint16_t* __restrict__ x_bf16,
    void* __restrict__ out_raw,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale,
    uint32_t out_is_bf16
) {
    uint32_t num_m = (batch + 127u) >> 7;
    uint32_t num_n = (rows + 255u) >> 8;
    constexpr uint32_t GROUP_M = 4u;
    uint32_t pid = blockIdx.y * gridDim.x + blockIdx.x;
    uint32_t tiles_per_group = GROUP_M * num_n;
    uint32_t grp = pid / tiles_per_group;
    uint32_t first_m = grp * GROUP_M;
    uint32_t cur_gm = (first_m + GROUP_M <= num_m) ? GROUP_M : (num_m - first_m);
    uint32_t rem = pid - grp * tiles_per_group;
    uint32_t b0 = (first_m + (rem % cur_gm)) * 128u;
    uint32_t r0 = (rem / cur_gm) * 256u;

    uint32_t tid = threadIdx.x;
    uint32_t wave = tid >> 5;
    uint32_t wm0 = (wave >> 2) * 32u;
    uint32_t wn0 = (wave & 3u) * 64u;
    uint32_t lane = tid & 31u;
    uint32_t r_lane = lane & 15u;
    uint32_t half = lane >> 4;

    __shared__ uint16_t sh_a[128][72];
    __shared__ uint16_t sh_b[256][72];

    v8f32 vc00 = {0, 0, 0, 0, 0, 0, 0, 0}, vc01 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc02 = {0, 0, 0, 0, 0, 0, 0, 0}, vc03 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc10 = {0, 0, 0, 0, 0, 0, 0, 0}, vc11 = {0, 0, 0, 0, 0, 0, 0, 0};
    v8f32 vc12 = {0, 0, 0, 0, 0, 0, 0, 0}, vc13 = {0, 0, 0, 0, 0, 0, 0, 0};

    uint32_t a_m = tid >> 3;
    uint32_t a_k = (tid & 7u) * 8u;
    uint32_t num_blocks = cols >> 5;
    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t w_rot = apply_clamped_relu2 & 2u;
    uint32_t x_rot = apply_clamped_relu2 & 4u;

    uint4 pa[2];
    uint2 pb_q[4];
    float pb_sc[4];
    uint4 pb_bf16[4];
    auto prefetch_tile = [&](uint32_t kb) {
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) {
            uint32_t mm = i * 64u + a_m;
            if (b0 + mm < batch) {
                uint32_t kb_x = (x_rot != 0u) ? rot_idx(kb, ((b0 + mm) & 31u) << 6, cols) : kb;
                pa[i] = *reinterpret_cast<const uint4*>(x_bf16 + static_cast<uint64_t>(b0 + mm) * cols + kb_x + a_k);
            } else {
                pa[i] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            uint32_t rn = i * 64u + a_m;
            if (r0 + rn < rows) {
                uint64_t row_idx = static_cast<uint64_t>(r0 + rn);
                uint32_t kb_w = (w_rot != 0u) ? rot_idx(kb, ((r0 + rn) & 31u) << 6, cols) : kb;
                uint32_t blk = (kb_w + a_k) >> 5;
                pb_q[i] = *reinterpret_cast<const uint2*>(codes + row_idx * cols + kb_w + a_k);
                pb_sc[i] = scales[row_idx * num_blocks + blk];
            } else {
                pb_q[i] = make_uint2(0u, 0u);
                pb_sc[i] = 0.0f;
            }
        }
    };
    auto dequant_pair = [](float f0, float f1) -> uint32_t {
        uint32_t u0 = __float_as_uint(f0) + 0x7FFFu;
        uint32_t u1 = __float_as_uint(f1) + 0x7FFFu;
        return __builtin_amdgcn_perm(u1, u0, 0x07060302u);
    };
    auto dequant_tile = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            float sc = pb_sc[i];
            uint32_t u0 = pb_q[i].x;
            uint32_t u1 = pb_q[i].y;
            uint32_t b01 = dequant_pair(sbfe_i8_f32(u0, 0) * sc, sbfe_i8_f32(u0, 8) * sc);
            uint32_t b23 = dequant_pair(sbfe_i8_f32(u0, 16) * sc, sbfe_i8_f32(u0, 24) * sc);
            uint32_t b45 = dequant_pair(sbfe_i8_f32(u1, 0) * sc, sbfe_i8_f32(u1, 8) * sc);
            uint32_t b67 = dequant_pair(sbfe_i8_f32(u1, 16) * sc, sbfe_i8_f32(u1, 24) * sc);
            pb_bf16[i] = make_uint4(b01, b23, b45, b67);
        }
    };
    auto store_tile_lds = [&]() {
        #pragma unroll
        for (uint32_t i = 0; i < 2u; ++i) *reinterpret_cast<uint4*>(&sh_a[i * 64u + a_m][a_k]) = pa[i];
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) *reinterpret_cast<uint4*>(&sh_b[i * 64u + a_m][a_k]) = pb_bf16[i];
    };

    prefetch_tile(0u);
    dequant_tile();
    store_tile_lds();
    __syncthreads();

    for (uint32_t k0 = 0; k0 < cols; k0 += 64u) {
        if (k0 + 64u < cols) prefetch_tile(k0 + 64u);
        #pragma unroll 1
        for (uint32_t ks = 0; ks < 64u; ks += 16u) {
            v16bf16 va0 = load_v16bf16_lds(&sh_a[wm0 + 0u + r_lane][ks]);
            v16bf16 va1 = load_v16bf16_lds(&sh_a[wm0 + 16u + r_lane][ks]);
            v16bf16 vb0 = load_v16bf16_lds(&sh_b[wn0 + 0u + r_lane][ks]);
            vc00 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb0, vc00);
            vc10 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb0, vc10);
            v16bf16 vb1 = load_v16bf16_lds(&sh_b[wn0 + 16u + r_lane][ks]);
            vc01 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb1, vc01);
            vc11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb1, vc11);
            v16bf16 vb2 = load_v16bf16_lds(&sh_b[wn0 + 32u + r_lane][ks]);
            vc02 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb2, vc02);
            vc12 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb2, vc12);
            v16bf16 vb3 = load_v16bf16_lds(&sh_b[wn0 + 48u + r_lane][ks]);
            vc03 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va0, vb3, vc03);
            vc13 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(va1, vb3, vc13);
        }
        if (k0 + 64u < cols) {
            dequant_tile();
            __syncthreads();
            store_tile_lds();
            __syncthreads();
        }
    }

    uint32_t out_r0 = r0 + wn0 + r_lane;
    uint32_t bm0 = b0 + wm0;
    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;
    if (out_is_bf16 != 0u) {
        uint16_t* out_bf16 = reinterpret_cast<uint16_t*>(out_raw);
        uint32_t out_rot = (out_is_bf16 == 2u) ? 1u : 0u;
        #pragma unroll 1
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = bm0 + i * 2u + half;
            if (m0 < batch) {
                uint64_t rb = static_cast<uint64_t>(m0) * rows;
                uint32_t rshift = out_rot ? ((m0 & 31u) << 6) : 0u;
                float vals[4] = {vc00[i], vc01[i], vc02[i], vc03[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out_bf16[rb + (rshift ? rot_idx(oc, rshift, rows) : oc)] = f32_to_bf16_rne(v);
                    }
                }
            }
            if (m0 + 16u < batch) {
                uint32_t m1 = m0 + 16u;
                uint64_t rb = static_cast<uint64_t>(m1) * rows;
                uint32_t rshift = out_rot ? ((m1 & 31u) << 6) : 0u;
                float vals[4] = {vc10[i], vc11[i], vc12[i], vc13[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out_bf16[rb + (rshift ? rot_idx(oc, rshift, rows) : oc)] = f32_to_bf16_rne(v);
                    }
                }
            }
        }
    } else {
        float* out = reinterpret_cast<float*>(out_raw);
        #pragma unroll 1
        for (uint32_t i = 0; i < 8u; ++i) {
            uint32_t m0 = bm0 + i * 2u + half;
            if (m0 < batch) {
                uint64_t rb = static_cast<uint64_t>(m0) * rows;
                float vals[4] = {vc00[i], vc01[i], vc02[i], vc03[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out[rb + oc] = v;
                    }
                }
            }
            if (m0 + 16u < batch) {
                uint64_t rb = static_cast<uint64_t>(m0 + 16u) * rows;
                float vals[4] = {vc10[i], vc11[i], vc12[i], vc13[i]};
                #pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    uint32_t oc = out_r0 + j * 16u;
                    if (oc < rows) {
                        float v = vals[j];
                        if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
                        out[rb + oc] = v;
                    }
                }
            }
        }
    }
}

// 72. Strided FP32 -> BF16 row copy (`[batch, cols]` from `src` with row stride `src_stride` into
//     packed `[batch, cols]` BF16 `dst`), replacing `deinterleave_6` + `f32_to_bf16` on MoE prefill.
//     Grid: (ceil((batch * (cols / 8)) / 256), 1, 1), Block: (256, 1, 1). Requires `cols % 8 == 0`.
extern "C" __global__ void nemochonk_f32_to_bf16_strided(
    const float* __restrict__ src,
    uint16_t* __restrict__ dst,
    uint32_t batch,
    uint32_t cols,
    uint32_t src_stride
) {
    uint32_t c8 = cols >> 3;
    uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    uint64_t total = static_cast<uint64_t>(batch) * c8;
    if (idx >= total) return;
    uint32_t b = static_cast<uint32_t>(idx / c8);
    uint32_t k8 = static_cast<uint32_t>(idx - static_cast<uint64_t>(b) * c8);
    const float4* s4 = reinterpret_cast<const float4*>(src + static_cast<uint64_t>(b) * src_stride + k8 * 8u);
    float4 v0 = s4[0];
    float4 v1 = s4[1];
    reinterpret_cast<uint4*>(dst)[idx] = make_uint4(
        pack_bf16_pair(v0.x, v0.y),
        pack_bf16_pair(v0.z, v0.w),
        pack_bf16_pair(v1.x, v1.y),
        pack_bf16_pair(v1.z, v1.w)
    );
}

// 73. Hardware `v_dot2_f32_bf16` Q8_0 decode/verify GEMM (`B = 1..8` at <= 59 VGPRs, `B = 9..16` at
//     <= 96 VGPRs, single weight pass up to 16 tokens): reads BF16 activations (halving L1 traffic)
//     and executes 2 BF16 FMAs per instruction, pushing `B = 6` to ~214 GB/s and `B = 12..16` suffix
//     verification to 2.2x-3.1x faster than `matmul_q8_b8` / `matmul_q8_wmma_128`.
using v2bf16 = short __attribute__((ext_vector_type(2)));

template <uint32_t NB>
__device__ __forceinline__ void matmul_q8_dot2_specialized(
    const uint2* __restrict__ q2,
    const float* __restrict__ sc_row,
    const uint4* __restrict__ xbase,
    uint64_t stride8,
    uint32_t nvec,
    uint32_t lane,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t row,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint32_t bi = 0u; bi < NB; ++bi) a[bi] = 0.0f;

    auto pack_pair = [](float f0, float f1) -> uint32_t {
        uint32_t u0 = __float_as_uint(f0) + 0x7FFFu;
        uint32_t u1 = __float_as_uint(f1) + 0x7FFFu;
        return __builtin_amdgcn_perm(u1, u0, 0x07060302u);
    };
    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t rot_v = ((apply_clamped_relu2 & 2u) != 0u) ? ((row & 31u) * 8u) : 0u;
    if (rot_v == 0u) {
        for (uint32_t k = lane; k < nvec; k += WARP) {
            uint2 p = q2[k];
            float sc = sc_row[k >> 2];
            v2bf16 vw0 = __builtin_bit_cast(v2bf16, pack_pair(sbfe_i8_f32(p.x, 0) * sc, sbfe_i8_f32(p.x, 8) * sc));
            v2bf16 vw1 = __builtin_bit_cast(v2bf16, pack_pair(sbfe_i8_f32(p.x, 16) * sc, sbfe_i8_f32(p.x, 24) * sc));
            v2bf16 vw2 = __builtin_bit_cast(v2bf16, pack_pair(sbfe_i8_f32(p.y, 0) * sc, sbfe_i8_f32(p.y, 8) * sc));
            v2bf16 vw3 = __builtin_bit_cast(v2bf16, pack_pair(sbfe_i8_f32(p.y, 16) * sc, sbfe_i8_f32(p.y, 24) * sc));
            #pragma clang loop unroll(full)
            for (uint32_t b0 = 0u; b0 < NB; b0 += 4u) {
                uint4 xv0 = xbase[b0 * stride8 + k];
                uint4 xv1 = (b0 + 1u < NB) ? xbase[(b0 + 1u) * stride8 + k] : make_uint4(0u, 0u, 0u, 0u);
                uint4 xv2 = (b0 + 2u < NB) ? xbase[(b0 + 2u) * stride8 + k] : make_uint4(0u, 0u, 0u, 0u);
                uint4 xv3 = (b0 + 3u < NB) ? xbase[(b0 + 3u) * stride8 + k] : make_uint4(0u, 0u, 0u, 0u);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv0.x), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv0.y), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv0.z), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv0.w), a[b0], false);
                if (b0 + 1u < NB) {
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv1.x), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv1.y), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv1.z), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv1.w), a[b0 + 1u], false);
                }
                if (b0 + 2u < NB) {
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv2.x), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv2.y), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv2.z), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv2.w), a[b0 + 2u], false);
                }
                if (b0 + 3u < NB) {
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv3.x), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv3.y), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv3.z), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv3.w), a[b0 + 3u], false);
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < nvec; k += WARP) {
            uint2 p = q2[k];
            float sc = sc_row[k >> 2];
            uint32_t kx = unrot_idx(k, rot_v, nvec);
            v2bf16 vw0 = __builtin_bit_cast(v2bf16, pack_pair(sbfe_i8_f32(p.x, 0) * sc, sbfe_i8_f32(p.x, 8) * sc));
            v2bf16 vw1 = __builtin_bit_cast(v2bf16, pack_pair(sbfe_i8_f32(p.x, 16) * sc, sbfe_i8_f32(p.x, 24) * sc));
            v2bf16 vw2 = __builtin_bit_cast(v2bf16, pack_pair(sbfe_i8_f32(p.y, 0) * sc, sbfe_i8_f32(p.y, 8) * sc));
            v2bf16 vw3 = __builtin_bit_cast(v2bf16, pack_pair(sbfe_i8_f32(p.y, 16) * sc, sbfe_i8_f32(p.y, 24) * sc));
            #pragma clang loop unroll(full)
            for (uint32_t b0 = 0u; b0 < NB; b0 += 4u) {
                uint4 xv0 = xbase[b0 * stride8 + kx];
                uint4 xv1 = (b0 + 1u < NB) ? xbase[(b0 + 1u) * stride8 + kx] : make_uint4(0u, 0u, 0u, 0u);
                uint4 xv2 = (b0 + 2u < NB) ? xbase[(b0 + 2u) * stride8 + kx] : make_uint4(0u, 0u, 0u, 0u);
                uint4 xv3 = (b0 + 3u < NB) ? xbase[(b0 + 3u) * stride8 + kx] : make_uint4(0u, 0u, 0u, 0u);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv0.x), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv0.y), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv0.z), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv0.w), a[b0], false);
                if (b0 + 1u < NB) {
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv1.x), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv1.y), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv1.z), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv1.w), a[b0 + 1u], false);
                }
                if (b0 + 2u < NB) {
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv2.x), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv2.y), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv2.z), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv2.w), a[b0 + 2u], false);
                }
                if (b0 + 3u < NB) {
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv3.x), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv3.y), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv3.z), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv3.w), a[b0 + 3u], false);
                }
            }
        }
    }

    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint32_t bi = 0u; bi < NB; ++bi) {
        float v = warp_sum(a[bi]);
        if (lane == 0u) {
            if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(bi) * rows + row] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 6) void nemochonk_matmul_q8_dot2_b8(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;
    uint32_t num_blocks = cols >> 5;
    uint32_t nvec = cols >> 3;
    const uint2* q2 = reinterpret_cast<const uint2*>(codes + static_cast<uint64_t>(row) * cols);
    const float* sc_row = scales + static_cast<uint64_t>(row) * num_blocks;
    const uint4* xbase = reinterpret_cast<const uint4*>(x_bf16);
    uint64_t stride8 = cols >> 3;
    switch (batch) {
        case 1u: matmul_q8_dot2_specialized<1u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 2u: matmul_q8_dot2_specialized<2u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 3u: matmul_q8_dot2_specialized<3u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 4u: matmul_q8_dot2_specialized<4u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 5u: matmul_q8_dot2_specialized<5u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 6u: matmul_q8_dot2_specialized<6u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 7u: matmul_q8_dot2_specialized<7u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        default: matmul_q8_dot2_specialized<8u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_matmul_q8_dot2_b12(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;
    uint32_t num_blocks = cols >> 5;
    uint32_t nvec = cols >> 3;
    const uint2* q2 = reinterpret_cast<const uint2*>(codes + static_cast<uint64_t>(row) * cols);
    const float* sc_row = scales + static_cast<uint64_t>(row) * num_blocks;
    const uint4* xbase = reinterpret_cast<const uint4*>(x_bf16);
    uint64_t stride8 = cols >> 3;
    switch (batch) {
        case 9u:  matmul_q8_dot2_specialized<9u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 10u: matmul_q8_dot2_specialized<10u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 11u: matmul_q8_dot2_specialized<11u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        default:  matmul_q8_dot2_specialized<12u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
    }
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
__attribute__((amdgpu_waves_per_eu(2, 8))) void nemochonk_matmul_q8_dot2_b16(
    const int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;
    uint32_t num_blocks = cols >> 5;
    uint32_t nvec = cols >> 3;
    const uint2* q2 = reinterpret_cast<const uint2*>(codes + static_cast<uint64_t>(row) * cols);
    const float* sc_row = scales + static_cast<uint64_t>(row) * num_blocks;
    const uint4* xbase = reinterpret_cast<const uint4*>(x_bf16);
    uint64_t stride8 = cols >> 3;
    switch (batch) {
        case 13u: matmul_q8_dot2_specialized<13u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 14u: matmul_q8_dot2_specialized<14u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 15u: matmul_q8_dot2_specialized<15u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        default:  matmul_q8_dot2_specialized<16u>(q2, sc_row, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
    }
}

// 74. Hardware `v_dot2_f32_bf16` BF16 single-pass verify GEMM for `B = 9..16` (15-token suffix
//     verification at ~200-210 GB/s instead of two `b8` passes or 7/8-empty `BM=128` WMMA).
template <uint32_t NB>
__device__ __forceinline__ void matmul_bf16_dot2_specialized(
    const uint4* __restrict__ w4,
    const uint4* __restrict__ xbase,
    uint64_t stride8,
    uint32_t nvec,
    uint32_t lane,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t row,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint32_t bi = 0u; bi < NB; ++bi) a[bi] = 0.0f;

    uint32_t do_relu = apply_clamped_relu2 & 1u;
    uint32_t rot_v = ((apply_clamped_relu2 & 2u) != 0u) ? ((row & 31u) * 8u) : 0u;
    if (rot_v == 0u) {
        for (uint32_t k = lane; k < nvec; k += WARP) {
            uint4 wv = w4[k];
            v2bf16 vw0 = __builtin_bit_cast(v2bf16, wv.x);
            v2bf16 vw1 = __builtin_bit_cast(v2bf16, wv.y);
            v2bf16 vw2 = __builtin_bit_cast(v2bf16, wv.z);
            v2bf16 vw3 = __builtin_bit_cast(v2bf16, wv.w);
            #pragma clang loop unroll(full)
            for (uint32_t b0 = 0u; b0 < NB; b0 += 4u) {
                uint4 xv0 = xbase[b0 * stride8 + k];
                uint4 xv1 = (b0 + 1u < NB) ? xbase[(b0 + 1u) * stride8 + k] : make_uint4(0u, 0u, 0u, 0u);
                uint4 xv2 = (b0 + 2u < NB) ? xbase[(b0 + 2u) * stride8 + k] : make_uint4(0u, 0u, 0u, 0u);
                uint4 xv3 = (b0 + 3u < NB) ? xbase[(b0 + 3u) * stride8 + k] : make_uint4(0u, 0u, 0u, 0u);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv0.x), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv0.y), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv0.z), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv0.w), a[b0], false);
                if (b0 + 1u < NB) {
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv1.x), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv1.y), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv1.z), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv1.w), a[b0 + 1u], false);
                }
                if (b0 + 2u < NB) {
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv2.x), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv2.y), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv2.z), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv2.w), a[b0 + 2u], false);
                }
                if (b0 + 3u < NB) {
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv3.x), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv3.y), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv3.z), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv3.w), a[b0 + 3u], false);
                }
            }
        }
    } else {
        for (uint32_t k = lane; k < nvec; k += WARP) {
            uint4 wv = w4[k];
            uint32_t kx = unrot_idx(k, rot_v, nvec);
            v2bf16 vw0 = __builtin_bit_cast(v2bf16, wv.x);
            v2bf16 vw1 = __builtin_bit_cast(v2bf16, wv.y);
            v2bf16 vw2 = __builtin_bit_cast(v2bf16, wv.z);
            v2bf16 vw3 = __builtin_bit_cast(v2bf16, wv.w);
            #pragma clang loop unroll(full)
            for (uint32_t b0 = 0u; b0 < NB; b0 += 4u) {
                uint4 xv0 = xbase[b0 * stride8 + kx];
                uint4 xv1 = (b0 + 1u < NB) ? xbase[(b0 + 1u) * stride8 + kx] : make_uint4(0u, 0u, 0u, 0u);
                uint4 xv2 = (b0 + 2u < NB) ? xbase[(b0 + 2u) * stride8 + kx] : make_uint4(0u, 0u, 0u, 0u);
                uint4 xv3 = (b0 + 3u < NB) ? xbase[(b0 + 3u) * stride8 + kx] : make_uint4(0u, 0u, 0u, 0u);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv0.x), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv0.y), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv0.z), a[b0], false);
                a[b0] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv0.w), a[b0], false);
                if (b0 + 1u < NB) {
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv1.x), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv1.y), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv1.z), a[b0 + 1u], false);
                    a[b0 + 1u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv1.w), a[b0 + 1u], false);
                }
                if (b0 + 2u < NB) {
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv2.x), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv2.y), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv2.z), a[b0 + 2u], false);
                    a[b0 + 2u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv2.w), a[b0 + 2u], false);
                }
                if (b0 + 3u < NB) {
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw0, __builtin_bit_cast(v2bf16, xv3.x), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw1, __builtin_bit_cast(v2bf16, xv3.y), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw2, __builtin_bit_cast(v2bf16, xv3.z), a[b0 + 3u], false);
                    a[b0 + 3u] = __builtin_amdgcn_fdot2_f32_bf16(vw3, __builtin_bit_cast(v2bf16, xv3.w), a[b0 + 3u], false);
                }
            }
        }
    }

    float inv_clamp = do_relu ? (1.0f / clamp_scale) : 0.0f;
    #pragma clang loop unroll(full)
    for (uint32_t bi = 0u; bi < NB; ++bi) {
        float v = warp_sum(a[bi]);
        if (lane == 0u) {
            if (do_relu != 0u) v = clamped_relu2_f32(v, clamp_scale, inv_clamp);
            out[static_cast<uint64_t>(bi) * rows + row] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void nemochonk_matmul_bf16_dot2_b12(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;
    uint32_t nvec = cols >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + static_cast<uint64_t>(row) * cols);
    const uint4* xbase = reinterpret_cast<const uint4*>(x_bf16);
    uint64_t stride8 = cols >> 3;
    switch (batch) {
        case 9u:  matmul_bf16_dot2_specialized<9u>(w4, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 10u: matmul_bf16_dot2_specialized<10u>(w4, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 11u: matmul_bf16_dot2_specialized<11u>(w4, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        default:  matmul_bf16_dot2_specialized<12u>(w4, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
    }
}

extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(128, 128)))
__attribute__((amdgpu_waves_per_eu(2, 8))) void nemochonk_matmul_bf16_dot2_b16(
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ x_bf16,
    float* __restrict__ out,
    uint32_t rows,
    uint32_t cols,
    uint32_t batch,
    uint32_t apply_clamped_relu2,
    float clamp_scale
) {
    uint32_t wave = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t row = blockIdx.x * 4u + wave;
    if (row >= rows) return;
    uint32_t nvec = cols >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(weight + static_cast<uint64_t>(row) * cols);
    const uint4* xbase = reinterpret_cast<const uint4*>(x_bf16);
    uint64_t stride8 = cols >> 3;
    switch (batch) {
        case 13u: matmul_bf16_dot2_specialized<13u>(w4, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 14u: matmul_bf16_dot2_specialized<14u>(w4, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        case 15u: matmul_bf16_dot2_specialized<15u>(w4, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
        default:  matmul_bf16_dot2_specialized<16u>(w4, xbase, stride8, nvec, lane, out, rows, row, apply_clamped_relu2, clamp_scale); break;
    }
}

// 75. Device-side near-best candidate filter for bit-exact sampled `verify_batch`:
//     Reads `argmax_part_v[b, 0..num_parts)` to get row maximum `best_v`, then collects every
//     `(token_id, logit)` pair with `logit >= best_v - delta - 1e-3f` into `out_pairs[b, 0..cap)`.
//     If `!isfinite(best_v)` or count exceeds `cap`, `out_counts[b] > cap` signals the host to
//     fall back to downloading that row directly from `logits`.
//     Grid: (64, batch, 1), Block: (256, 1, 1).
extern "C" __global__ void nemochonk_filter_near_logits(
    const float* __restrict__ logits,
    const float* __restrict__ part_v,
    uint2* __restrict__ out_pairs,
    uint32_t* __restrict__ out_counts,
    uint32_t batch,
    uint32_t vocab,
    uint32_t num_parts,
    float delta,
    uint32_t cap
) {
    uint32_t b = blockIdx.y;
    if (b >= batch) return;
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u;

    __shared__ float sh_best;
    if (tid < WARP) {
        float bv = -INFINITY;
        for (uint32_t p = tid; p < num_parts; p += WARP) {
            float v = part_v[static_cast<uint64_t>(b) * num_parts + p];
            if (v > bv) bv = v;
        }
        for (int off = WARP / 2; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off, WARP);
            if (ov > bv) bv = ov;
        }
        if (tid == 0u) sh_best = bv;
    }
    __syncthreads();

    float best_v = sh_best;
    if (!isfinite(best_v)) {
        if (blockIdx.x == 0u && tid == 0u) out_counts[b] = cap + 1u;
        return;
    }
    float floor_v = best_v - delta - 1e-3f;
    const float* row = logits + static_cast<uint64_t>(b) * vocab;
    uint2* dst = out_pairs + static_cast<uint64_t>(b) * cap;
    uint32_t stride = gridDim.x * blockDim.x;
    uint32_t start = blockIdx.x * blockDim.x + tid;

    for (uint32_t i = start; i < vocab; i += stride) {
        float v = row[i];
        bool keep = (v >= floor_v);
        unsigned long long mask = __ballot(keep);
        if (mask != 0ULL) {
            uint32_t cnt = __popcll(mask);
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(&out_counts[b], cnt);
            base = __shfl(base, 0, WARP);
            if (keep) {
                uint32_t rank = __popcll(mask & ((1ULL << lane) - 1ULL));
                uint32_t pos = base + rank;
                if (pos < cap) {
                    dst[pos] = make_uint2(i, __float_as_uint(v));
                }
            }
        }
    }
}

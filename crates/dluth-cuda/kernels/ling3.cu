// Ling-3.3-flash (`bailing_moe_v3_vl` / `bailing_hybrid`) ahead-of-time Blackwell (sm_121a) CUDA kernels.
//
// Self-contained translation unit (`l3_` prefix on all symbols) covering:
// - 2D block-wise FP8 E4M3 (`[br, bc]` + F32 `weight_scale_inv`) and BF16 linear projections + fused SwiGLU,
// - Kimi Delta Attention (KDA): causal depthwise conv1d + SiLU, register-resident recurrent state update
//   with lower-bound decay gate `lower_bound * sigmoid(exp(A_log) * (f + dt_bias))` and sigmoid-gated RMSNorm,
// - Compressed Sparse Attention (CSA): absorbed MLA (`w_kc`, `w_vc`), interleaved RoPE, 4x softmax-weighted
//   pooling indexer (`LayerNorm` + leading-channel RoPE + top-k complete blocks), head-wise sigmoid gating,
// - Group-limited sigmoid MoE router (`n_group`, `topk_group`, `expert_bias`, `routed_scaling_factor`),
// - EP-sharded routed MoE in NVFP4 (`block=16` E4M3 + F32 factor), MXFP4 (`block=32` UE8M0), 2D FP8, and BF16,
// - GPU streaming FP8 -> NVFP4 / MXFP4 expert quantizers matching `dluth_kernels::ling3` bit-for-bit.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>

static __device__ __forceinline__ float l3_bf16_to_f32(unsigned short bits) {
    return __uint_as_float((unsigned int)bits << 16);
}

static __device__ __forceinline__ float l3_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float l3_silu(float x) {
    return x * l3_sigmoid(x);
}

static __device__ __forceinline__ float l3_e8m0_to_f32(unsigned char code) {
    if (code == 0xffu) return NAN;
    if (code == 0u) return ldexpf(1.0f, -127);
    return __uint_as_float((unsigned int)code << 23);
}

static __device__ __forceinline__ float l3_e4m3_to_f32(unsigned char code) {
    unsigned short packed = (unsigned short)code;
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(packed));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2)).x;
}

static __device__ __forceinline__ void l3_decode_e4m3x4(unsigned int word, float2& p0, float2& p1) {
    unsigned short lo = (unsigned short)(word & 0xffffu);
    unsigned short hi = (unsigned short)(word >> 16);
    unsigned int h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
}

static __device__ __forceinline__ void l3_decode_e2m1x8(
    unsigned int word, float2& p0, float2& p1, float2& p2, float2& p3
) {
    unsigned int h0, h1, h2, h3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3)
        : "r"(word));
    p0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    p1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    p2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    p3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
}

static __device__ __forceinline__ unsigned char l3_f32_to_e4m3_u8(float x) {
    if (isnan(x)) return 0x7fu;
    float ax = fminf(fabsf(x), 448.0f);
    unsigned short packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(ax), "f"(0.0f));
    unsigned char code = (unsigned char)(packed & 0x7fu);
    if (code == 0x7fu) code = 0x7eu;
    return signbit(x) ? (unsigned char)(code | 0x80u) : code;
}

static __device__ __forceinline__ unsigned char l3_f32_to_ue8m0_ceil(float x) {
    if (!isfinite(x) || x <= 0.0f) {
        return (isinf(x) && !signbit(x)) ? 254u : 0u;
    }
    unsigned int bits = __float_as_uint(x);
    unsigned int exp = (bits >> 23) & 0xffu;
    unsigned int man = bits & 0x7fffffu;
    if (exp == 0u) return (man > (1u << 22)) ? 1u : 0u;
    unsigned int code = exp + (man != 0u ? 1u : 0u);
    return (unsigned char)(code > 254u ? 254u : code);
}

static __device__ __forceinline__ unsigned char l3_f32_to_e2m1_u4(float x) {
    unsigned char sign = signbit(x) ? 8u : 0u;
    float mag = fabsf(x);
    unsigned char code;
    if (mag <= 0.25f) code = 0u;
    else if (mag < 0.75f) code = 1u;
    else if (mag <= 1.25f) code = 2u;
    else if (mag < 1.75f) code = 3u;
    else if (mag <= 2.5f) code = 4u;
    else if (mag < 3.5f) code = 5u;
    else if (mag <= 5.0f) code = 6u;
    else code = 7u;
    return sign | code;
}

static __device__ __forceinline__ float l3_dot_nvfp4_block16(unsigned int w0, unsigned int w1, const float4* xb) {
    float2 p0, p1, p2, p3;
    float s = 0.0f;
    l3_decode_e2m1x8(w0, p0, p1, p2, p3);
    float4 x0 = __ldg(&xb[0]);
    float4 x1 = __ldg(&xb[1]);
    s = fmaf(p0.x, x0.x, s); s = fmaf(p0.y, x0.y, s);
    s = fmaf(p1.x, x0.z, s); s = fmaf(p1.y, x0.w, s);
    s = fmaf(p2.x, x1.x, s); s = fmaf(p2.y, x1.y, s);
    s = fmaf(p3.x, x1.z, s); s = fmaf(p3.y, x1.w, s);
    l3_decode_e2m1x8(w1, p0, p1, p2, p3);
    float4 x2 = __ldg(&xb[2]);
    float4 x3 = __ldg(&xb[3]);
    s = fmaf(p0.x, x2.x, s); s = fmaf(p0.y, x2.y, s);
    s = fmaf(p1.x, x2.z, s); s = fmaf(p1.y, x2.w, s);
    s = fmaf(p2.x, x3.x, s); s = fmaf(p2.y, x3.y, s);
    s = fmaf(p3.x, x3.z, s); s = fmaf(p3.y, x3.w, s);
    return s;
}

static __device__ __forceinline__ float l3_dot_mxfp4_block32(const uint4& cw, const float4* xb) {
    return l3_dot_nvfp4_block16(cw.x, cw.y, xb) + l3_dot_nvfp4_block16(cw.z, cw.w, xb + 4);
}

static __device__ __forceinline__ float l3_warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float l3_warp_max(float v) {
    for (int off = 16; off > 0; off >>= 1) {
        float o = __shfl_xor_sync(0xffffffffu, v, off);
        if (o > v) v = o;
    }
    return v;
}

// ============================================================================
// 1. Embeddings, RMSNorm, Residual Add
// ============================================================================

// Grid: ((hidden + 255) / 256, batch, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_embed_lookup_batch(
    const unsigned short* __restrict__ embed,
    const unsigned int* __restrict__ token_ids,
    float* __restrict__ out,
    unsigned int hidden
) {
    unsigned int c = blockIdx.x * 256u + threadIdx.x;
    unsigned int b = blockIdx.y;
    if (c >= hidden) return;
    unsigned int tok = token_ids[b];
    out[(size_t)b * hidden + c] = l3_bf16_to_f32(embed[(size_t)tok * hidden + c]);
}

// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_rmsnorm_batch(
    const float* __restrict__ x,
    const unsigned short* __restrict__ w_bf16,
    float* __restrict__ out,
    unsigned int dim,
    float eps
) {
    __shared__ float warp_s[8];
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const float* xr = x + (size_t)b * dim;
    float* orow = out + (size_t)b * dim;

    float sq = 0.0f;
    for (unsigned int i = tid; i < dim; i += 256u) {
        float v = xr[i];
        sq = fmaf(v, v, sq);
    }
    sq = l3_warp_sum(sq);
    if ((tid & 31u) == 0u) warp_s[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_s[w];
        warp_s[0] = rsqrtf(total / (float)dim + eps);
    }
    __syncthreads();
    float inv = warp_s[0];
    for (unsigned int i = tid; i < dim; i += 256u) {
        orow[i] = xr[i] * inv * l3_bf16_to_f32(w_bf16[i]);
    }
}

// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_add_residual(
    float* __restrict__ dst,
    const float* __restrict__ src,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

// ============================================================================
// 2. BF16 and 2D Block-Wise FP8 Linear Projections + Fused Clamped SwiGLU
// ============================================================================

// 4 warps per block = 4 output rows per block.
// Grid: ((rows + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_bf16_matvec_batch(
    const unsigned short* __restrict__ w,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int b = blockIdx.y;
    if (r >= rows) return;

    const unsigned short* wrow = w + (size_t)r * cols;
    const float* xrow = x + (size_t)b * cols;
    float acc = 0.0f;

    if ((cols & 7u) == 0u) {
        const uint4* wv = reinterpret_cast<const uint4*>(wrow);
        const float4* xv = reinterpret_cast<const float4*>(xrow);
        unsigned int n8 = cols >> 3;
        for (unsigned int i = lane; i < n8; i += 32u) {
            uint4 wb = __ldg(&wv[i]);
            float4 x0 = __ldg(&xv[i * 2u]);
            float4 x1 = __ldg(&xv[i * 2u + 1u]);
            acc = fmaf(l3_bf16_to_f32((unsigned short)(wb.x & 0xffffu)), x0.x, acc);
            acc = fmaf(l3_bf16_to_f32((unsigned short)(wb.x >> 16)), x0.y, acc);
            acc = fmaf(l3_bf16_to_f32((unsigned short)(wb.y & 0xffffu)), x0.z, acc);
            acc = fmaf(l3_bf16_to_f32((unsigned short)(wb.y >> 16)), x0.w, acc);
            acc = fmaf(l3_bf16_to_f32((unsigned short)(wb.z & 0xffffu)), x1.x, acc);
            acc = fmaf(l3_bf16_to_f32((unsigned short)(wb.z >> 16)), x1.y, acc);
            acc = fmaf(l3_bf16_to_f32((unsigned short)(wb.w & 0xffffu)), x1.z, acc);
            acc = fmaf(l3_bf16_to_f32((unsigned short)(wb.w >> 16)), x1.w, acc);
        }
    } else {
        for (unsigned int c = lane; c < cols; c += 32u) {
            acc = fmaf(l3_bf16_to_f32(__ldg(&wrow[c])), __ldg(&xrow[c]), acc);
        }
    }
    acc = l3_warp_sum(acc);
    if (lane == 0u) out[(size_t)b * rows + r] = acc;
}

// Fused BF16 gate + up + clamped SwiGLU.
// Grid: ((inter + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_bf16_gate_up_swiglu_batch(
    const unsigned short* __restrict__ wg,
    const unsigned short* __restrict__ wu,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int inter,
    unsigned int cols,
    float limit
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int b = blockIdx.y;
    if (r >= inter) return;

    const unsigned short* grow = wg + (size_t)r * cols;
    const unsigned short* urow = wu + (size_t)r * cols;
    const float* xrow = x + (size_t)b * cols;
    float ga = 0.0f, ua = 0.0f;
    for (unsigned int c = lane; c < cols; c += 32u) {
        float xv = __ldg(&xrow[c]);
        ga = fmaf(l3_bf16_to_f32(__ldg(&grow[c])), xv, ga);
        ua = fmaf(l3_bf16_to_f32(__ldg(&urow[c])), xv, ua);
    }
    ga = l3_warp_sum(ga);
    ua = l3_warp_sum(ua);
    if (lane == 0u) {
        float g = l3_silu(ga);
        float u = ua;
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(limit, u));
        }
        out[(size_t)b * inter + r] = g * u;
    }
}

// Block-wise 2D FP8 E4M3 matvec (`[rows, cols]` F8_E4M3 + `[ceil(rows/br), ceil(cols/bc)]` F32 scales).
// `cols` must be a multiple of 16 and `block_cols` must be a multiple of 16.
// Grid: ((rows + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_fp8_b2d_matvec_batch(
    const unsigned char* __restrict__ w,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int block_rows,
    unsigned int block_cols
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int b = blockIdx.y;
    if (r >= rows) return;

    unsigned int sc_cols = (cols + block_cols - 1u) / block_cols;
    const float* srow = scales + (size_t)(r / block_rows) * sc_cols;
    const uint4* wv = reinterpret_cast<const uint4*>(w + (size_t)r * cols);
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t)b * cols);
    unsigned int n16 = cols >> 4;
    unsigned int bc16 = block_cols >> 4;
    float acc = 0.0f;

    for (unsigned int i = lane; i < n16; i += 32u) {
        float sc = __ldg(&srow[i / bc16]);
        uint4 wb = __ldg(&wv[i]);
        float4 x0 = __ldg(&xv[i * 4u + 0u]);
        float4 x1 = __ldg(&xv[i * 4u + 1u]);
        float4 x2 = __ldg(&xv[i * 4u + 2u]);
        float4 x3 = __ldg(&xv[i * 4u + 3u]);
        float2 p0, p1;
        float s = 0.0f;
        l3_decode_e4m3x4(wb.x, p0, p1);
        s = fmaf(p0.x, x0.x, s); s = fmaf(p0.y, x0.y, s);
        s = fmaf(p1.x, x0.z, s); s = fmaf(p1.y, x0.w, s);
        l3_decode_e4m3x4(wb.y, p0, p1);
        s = fmaf(p0.x, x1.x, s); s = fmaf(p0.y, x1.y, s);
        s = fmaf(p1.x, x1.z, s); s = fmaf(p1.y, x1.w, s);
        l3_decode_e4m3x4(wb.z, p0, p1);
        s = fmaf(p0.x, x2.x, s); s = fmaf(p0.y, x2.y, s);
        s = fmaf(p1.x, x2.z, s); s = fmaf(p1.y, x2.w, s);
        l3_decode_e4m3x4(wb.w, p0, p1);
        s = fmaf(p0.x, x3.x, s); s = fmaf(p0.y, x3.y, s);
        s = fmaf(p1.x, x3.z, s); s = fmaf(p1.y, x3.w, s);
        acc = fmaf(s, sc, acc);
    }
    acc = l3_warp_sum(acc);
    if (lane == 0u) out[(size_t)b * rows + r] = acc;
}

// Fused 2D FP8 gate + up + clamped SwiGLU.
// Grid: ((inter + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_fp8_b2d_gate_up_swiglu_batch(
    const unsigned char* __restrict__ wg,
    const float* __restrict__ sg,
    const unsigned char* __restrict__ wu,
    const float* __restrict__ su,
    const float* __restrict__ x,
    float* __restrict__ out,
    unsigned int inter,
    unsigned int cols,
    unsigned int block_rows,
    unsigned int block_cols,
    float limit
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int b = blockIdx.y;
    if (r >= inter) return;

    unsigned int sc_cols = (cols + block_cols - 1u) / block_cols;
    unsigned int br = r / block_rows;
    const float* sgrow = sg + (size_t)br * sc_cols;
    const float* surow = su + (size_t)br * sc_cols;
    const uint4* wgv = reinterpret_cast<const uint4*>(wg + (size_t)r * cols);
    const uint4* wuv = reinterpret_cast<const uint4*>(wu + (size_t)r * cols);
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t)b * cols);
    unsigned int n16 = cols >> 4;
    unsigned int bc16 = block_cols >> 4;
    float ga = 0.0f, ua = 0.0f;

    for (unsigned int i = lane; i < n16; i += 32u) {
        unsigned int bc = i / bc16;
        float scg = __ldg(&sgrow[bc]);
        float scu = __ldg(&surow[bc]);
        uint4 gb = __ldg(&wgv[i]);
        uint4 ub = __ldg(&wuv[i]);
        float4 x0 = __ldg(&xv[i * 4u + 0u]);
        float4 x1 = __ldg(&xv[i * 4u + 1u]);
        float4 x2 = __ldg(&xv[i * 4u + 2u]);
        float4 x3 = __ldg(&xv[i * 4u + 3u]);
        float2 p0, p1;
        float gs = 0.0f, us = 0.0f;

        l3_decode_e4m3x4(gb.x, p0, p1);
        gs = fmaf(p0.x, x0.x, gs); gs = fmaf(p0.y, x0.y, gs); gs = fmaf(p1.x, x0.z, gs); gs = fmaf(p1.y, x0.w, gs);
        l3_decode_e4m3x4(gb.y, p0, p1);
        gs = fmaf(p0.x, x1.x, gs); gs = fmaf(p0.y, x1.y, gs); gs = fmaf(p1.x, x1.z, gs); gs = fmaf(p1.y, x1.w, gs);
        l3_decode_e4m3x4(gb.z, p0, p1);
        gs = fmaf(p0.x, x2.x, gs); gs = fmaf(p0.y, x2.y, gs); gs = fmaf(p1.x, x2.z, gs); gs = fmaf(p1.y, x2.w, gs);
        l3_decode_e4m3x4(gb.w, p0, p1);
        gs = fmaf(p0.x, x3.x, gs); gs = fmaf(p0.y, x3.y, gs); gs = fmaf(p1.x, x3.z, gs); gs = fmaf(p1.y, x3.w, gs);

        l3_decode_e4m3x4(ub.x, p0, p1);
        us = fmaf(p0.x, x0.x, us); us = fmaf(p0.y, x0.y, us); us = fmaf(p1.x, x0.z, us); us = fmaf(p1.y, x0.w, us);
        l3_decode_e4m3x4(ub.y, p0, p1);
        us = fmaf(p0.x, x1.x, us); us = fmaf(p0.y, x1.y, us); us = fmaf(p1.x, x1.z, us); us = fmaf(p1.y, x1.w, us);
        l3_decode_e4m3x4(ub.z, p0, p1);
        us = fmaf(p0.x, x2.x, us); us = fmaf(p0.y, x2.y, us); us = fmaf(p1.x, x2.z, us); us = fmaf(p1.y, x2.w, us);
        l3_decode_e4m3x4(ub.w, p0, p1);
        us = fmaf(p0.x, x3.x, us); us = fmaf(p0.y, x3.y, us); us = fmaf(p1.x, x3.z, us); us = fmaf(p1.y, x3.w, us);

        ga = fmaf(gs, scg, ga);
        ua = fmaf(us, scu, ua);
    }
    ga = l3_warp_sum(ga);
    ua = l3_warp_sum(ua);
    if (lane == 0u) {
        float g = l3_silu(ga);
        float u = ua;
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(limit, u));
        }
        out[(size_t)b * inter + r] = g * u;
    }
}

// ============================================================================
// 3. Kimi Delta Attention (KDA) Kernels
// ============================================================================

// Depthwise causal conv1d + SiLU over `batch` tokens, updating `state[channels, k-1]` in place.
// Grid: ((channels + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_kda_conv1d_silu_batch(
    const float* __restrict__ x,
    const unsigned short* __restrict__ weight_bf16,
    float* __restrict__ state,
    float* __restrict__ out,
    unsigned int batch,
    unsigned int channels,
    unsigned int kernel_size
) {
    unsigned int c = blockIdx.x * 256u + threadIdx.x;
    if (c >= channels) return;
    unsigned int hist = kernel_size - 1u;
    const unsigned short* wc = weight_bf16 + (size_t)c * kernel_size;
    float* st = state + (size_t)c * hist;

    float w[8];
    float h[7];
    for (unsigned int j = 0; j < kernel_size; ++j) w[j] = l3_bf16_to_f32(wc[j]);
    for (unsigned int j = 0; j < hist; ++j) h[j] = st[j];

    for (unsigned int t = 0; t < batch; ++t) {
        float xt = x[(size_t)t * channels + c];
        float acc = 0.0f;
        for (unsigned int j = 0; j < hist; ++j) acc = fmaf(h[j], w[j], acc);
        acc = fmaf(xt, w[hist], acc);
        if (hist > 0u) {
            for (unsigned int j = 0; j + 1u < hist; ++j) h[j] = h[j + 1u];
            h[hist - 1u] = xt;
        }
        out[(size_t)t * channels + c] = l3_silu(acc);
    }
    for (unsigned int j = 0; j < hist; ++j) st[j] = h[j];
}

// Register-resident KDA recurrent update + FusedRMSNormGated(sigmoid) for `head_dim == 128`.
// 256 threads per block: `j = tid & 127` (V column), `half = tid >> 7` (0: K rows 0..64, 1: K rows 64..128).
// Loads S[h] ONCE, steps through all `batch` tokens in registers, stores S[h] ONCE.
// Grid: (num_heads, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_kda_recurrent_d128_batch(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ f,
    const float* __restrict__ b_raw,
    const float* __restrict__ g_out,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const unsigned short* __restrict__ o_norm_bf16,
    float* __restrict__ state,
    float* __restrict__ out,
    unsigned int batch,
    unsigned int num_heads,
    float lower_bound,
    float rms_norm_eps
) {
    constexpr unsigned int D = 128u;
    constexpr unsigned int HALF = 64u;
    unsigned int h = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int j = tid & 127u;
    unsigned int half = tid >> 7;
    unsigned int row0 = half * HALF;
    unsigned int total_dim = num_heads * D;

    __shared__ float sq[D];
    __shared__ float sk[D];
    __shared__ float sv[D];
    __shared__ float sdec[D];
    __shared__ float sg[D];
    __shared__ float spred_half[D];
    __shared__ float so_half[D];
    __shared__ float sw[D];
    __shared__ float sreduce[8];

    if (half == 0u) sw[j] = l3_bf16_to_f32(o_norm_bf16[j]);

    float* sh = state + (size_t)h * D * D;
    float s_reg[HALF];
    #pragma unroll 4
    for (unsigned int i = 0; i < HALF; ++i) {
        s_reg[i] = sh[(row0 + i) * D + j];
    }

    float a_exp = expf(a_log[h]);
    float dt_j = dt_bias[h * D + j];
    float q_scale = rsqrtf((float)D);
    __syncthreads();

    for (unsigned int t = 0; t < batch; ++t) {
        size_t base = (size_t)t * total_dim + (size_t)h * D;
        if (half == 0u) {
            float qv = q[base + j];
            float kv = k[base + j];
            sq[j] = qv;
            sk[j] = kv;
            sv[j] = v[base + j];
            sg[j] = g_out[base + j];
            float gk = lower_bound * l3_sigmoid(a_exp * (f[base + j] + dt_j));
            sdec[j] = expf(gk);

            float qsq = l3_warp_sum(qv * qv);
            float ksq = l3_warp_sum(kv * kv);
            if ((j & 31u) == 0u) {
                sreduce[j >> 5] = qsq;
                sreduce[4u + (j >> 5)] = ksq;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            float qt = sreduce[0] + sreduce[1] + sreduce[2] + sreduce[3];
            float kt = sreduce[4] + sreduce[5] + sreduce[6] + sreduce[7];
            sreduce[0] = rsqrtf(qt + 1e-6f) * q_scale;
            sreduce[1] = rsqrtf(kt + 1e-6f);
            sreduce[2] = l3_sigmoid(b_raw[(size_t)t * num_heads + h]);
        }
        __syncthreads();

        if (half == 0u) {
            sq[j] *= sreduce[0];
            sk[j] *= sreduce[1];
        }
        float beta = sreduce[2];
        __syncthreads();

        // 1. Row-wise decay + partial prediction dot product.
        float p_pred = 0.0f;
        #pragma unroll 4
        for (unsigned int i = 0; i < HALF; ++i) {
            float val = s_reg[i] * sdec[row0 + i];
            s_reg[i] = val;
            p_pred = fmaf(sk[row0 + i], val, p_pred);
        }
        if (half == 1u) spred_half[j] = p_pred;
        __syncthreads();
        if (half == 0u) spred_half[j] = beta * (sv[j] - (p_pred + spred_half[j]));
        __syncthreads();

        // 2. Delta rule update + output dot product.
        float delta_j = spred_half[j];
        float p_o = 0.0f;
        #pragma unroll 4
        for (unsigned int i = 0; i < HALF; ++i) {
            float val = fmaf(sk[row0 + i], delta_j, s_reg[i]);
            s_reg[i] = val;
            p_o = fmaf(sq[row0 + i], val, p_o);
        }
        if (half == 1u) so_half[j] = p_o;
        __syncthreads();

        if (half == 0u) {
            float oj = p_o + so_half[j];
            so_half[j] = oj;
            float osq = l3_warp_sum(oj * oj);
            if ((j & 31u) == 0u) sreduce[j >> 5] = osq;
        }
        __syncthreads();
        if (tid == 0u) {
            float ot = sreduce[0] + sreduce[1] + sreduce[2] + sreduce[3];
            sreduce[0] = rsqrtf(ot / (float)D + rms_norm_eps);
        }
        __syncthreads();
        if (half == 0u) {
            out[base + j] = (so_half[j] * sreduce[0] * sw[j]) * l3_sigmoid(sg[j]);
        }
        __syncthreads();
    }

    #pragma unroll 4
    for (unsigned int i = 0; i < HALF; ++i) {
        sh[(row0 + i) * D + j] = s_reg[i];
    }
}

// General KDA recurrent kernel for any `head_dim <= 64` (e.g. `head_dim == 16` in `tiny-ling3`).
// Grid: (num_heads, 1, 1), Block: (head_dim, 1, 1)
extern "C" __global__ void l3_kda_recurrent_generic_batch(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ f,
    const float* __restrict__ b_raw,
    const float* __restrict__ g_out,
    const float* __restrict__ a_log,
    const float* __restrict__ dt_bias,
    const unsigned short* __restrict__ o_norm_bf16,
    float* __restrict__ state,
    float* __restrict__ out,
    unsigned int batch,
    unsigned int num_heads,
    unsigned int head_dim,
    float lower_bound,
    float rms_norm_eps
) {
    unsigned int h = blockIdx.x;
    unsigned int j = threadIdx.x;
    unsigned int total_dim = num_heads * head_dim;

    __shared__ float sq[64];
    __shared__ float sk[64];
    __shared__ float sdec[64];
    __shared__ float so[64];
    __shared__ float sscalar[3];

    float* sh = state + (size_t)h * head_dim * head_dim;
    float s_reg[64];
    for (unsigned int i = 0; i < head_dim; ++i) s_reg[i] = sh[i * head_dim + j];

    float a_exp = expf(a_log[h]);
    float dt_j = dt_bias[h * head_dim + j];
    float ow_j = l3_bf16_to_f32(o_norm_bf16[j]);
    float q_scale = rsqrtf((float)head_dim);

    for (unsigned int t = 0; t < batch; ++t) {
        size_t base = (size_t)t * total_dim + (size_t)h * head_dim;
        sq[j] = q[base + j];
        sk[j] = k[base + j];
        float vj = v[base + j];
        float gj = g_out[base + j];
        sdec[j] = expf(lower_bound * l3_sigmoid(a_exp * (f[base + j] + dt_j)));
        __syncthreads();

        if (j == 0u) {
            float qsq = 0.0f, ksq = 0.0f;
            for (unsigned int i = 0; i < head_dim; ++i) {
                qsq = fmaf(sq[i], sq[i], qsq);
                ksq = fmaf(sk[i], sk[i], ksq);
            }
            sscalar[0] = rsqrtf(qsq + 1e-6f) * q_scale;
            sscalar[1] = rsqrtf(ksq + 1e-6f);
            sscalar[2] = l3_sigmoid(b_raw[(size_t)t * num_heads + h]);
        }
        __syncthreads();
        sq[j] *= sscalar[0];
        sk[j] *= sscalar[1];
        float beta = sscalar[2];
        __syncthreads();

        float pred = 0.0f;
        for (unsigned int i = 0; i < head_dim; ++i) {
            float val = s_reg[i] * sdec[i];
            s_reg[i] = val;
            pred = fmaf(sk[i], val, pred);
        }
        float delta_j = beta * (vj - pred);
        float oj = 0.0f;
        for (unsigned int i = 0; i < head_dim; ++i) {
            float val = fmaf(sk[i], delta_j, s_reg[i]);
            s_reg[i] = val;
            oj = fmaf(sq[i], val, oj);
        }
        so[j] = oj;
        __syncthreads();

        if (j == 0u) {
            float osq = 0.0f;
            for (unsigned int i = 0; i < head_dim; ++i) osq = fmaf(so[i], so[i], osq);
            sscalar[0] = rsqrtf(osq / (float)head_dim + rms_norm_eps);
        }
        __syncthreads();
        out[base + j] = (oj * sscalar[0] * ow_j) * l3_sigmoid(gj);
        __syncthreads();
    }

    for (unsigned int i = 0; i < head_dim; ++i) sh[i * head_dim + j] = s_reg[i];
}

// ============================================================================
// 4. Compressed Sparse Attention (CSA / Absorbed MLA + Weighted-Pooling Indexer)
// ============================================================================

static __device__ __forceinline__ void l3_rope_pair(
    float& even, float& odd, unsigned int pos, unsigned int pair_idx, unsigned int rotary_dim, float rope_theta
) {
    float inv_freq = 1.0f / powf(rope_theta, (float)(2u * pair_idx) / (float)rotary_dim);
    float ang = (float)pos * inv_freq;
    float s, c;
    sincosf(ang, &s, &c);
    float e = even, o = odd;
    even = e * c - o * s;
    odd = o * c + e * s;
}

// Writes `kv_cache[pos + t] = [RMSNorm(kv_a[..kvlora]), RoPE_interleave(kv_a[kvlora..])]`.
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_csa_kv_norm_rope_cache_batch(
    const float* __restrict__ kv_a,
    const unsigned short* __restrict__ kv_a_norm_bf16,
    float* __restrict__ kv_cache,
    unsigned int pos,
    unsigned int kv_lora_rank,
    unsigned int qk_rope_head_dim,
    float eps,
    float rope_theta
) {
    __shared__ float warp_s[8];
    unsigned int t = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int kv_stride = kv_lora_rank + qk_rope_head_dim;
    const float* src = kv_a + (size_t)t * kv_stride;
    float* dst = kv_cache + (size_t)(pos + t) * kv_stride;

    float sq = 0.0f;
    for (unsigned int i = tid; i < kv_lora_rank; i += 256u) {
        float v = src[i];
        sq = fmaf(v, v, sq);
    }
    sq = l3_warp_sum(sq);
    if ((tid & 31u) == 0u) warp_s[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0u) {
        float total = 0.0f;
        for (int w = 0; w < 8; ++w) total += warp_s[w];
        warp_s[0] = rsqrtf(total / (float)kv_lora_rank + eps);
    }
    __syncthreads();
    float inv = warp_s[0];
    for (unsigned int i = tid; i < kv_lora_rank; i += 256u) {
        dst[i] = src[i] * inv * l3_bf16_to_f32(kv_a_norm_bf16[i]);
    }
    unsigned int half_rope = qk_rope_head_dim >> 1;
    if (tid < half_rope) {
        float e = src[kv_lora_rank + 2u * tid];
        float o = src[kv_lora_rank + 2u * tid + 1u];
        l3_rope_pair(e, o, pos + t, tid, qk_rope_head_dim, rope_theta);
        dst[kv_lora_rank + 2u * tid] = e;
        dst[kv_lora_rank + 2u * tid + 1u] = o;
    }
}

// Absorbs `w_kc[h, nope, kvlora]` into `q_b[t, h, nope+rope]` and applies interleaved RoPE to `q_rot`,
// producing contiguous `q_abs_rot[t, h, kvlora + rope]`.
// Grid: (local_num_heads, batch, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_csa_q_absorb_rope_batch(
    const float* __restrict__ q_b,
    const unsigned short* __restrict__ w_kc_bf16,
    float* __restrict__ q_abs_rot,
    unsigned int pos,
    unsigned int local_num_heads,
    unsigned int qk_nope_head_dim,
    unsigned int qk_rope_head_dim,
    unsigned int kv_lora_rank,
    float rope_theta
) {
    unsigned int h = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int qk_hd = qk_nope_head_dim + qk_rope_head_dim;
    unsigned int q_out_stride = kv_lora_rank + qk_rope_head_dim;

    const float* qbh = q_b + ((size_t)t * local_num_heads + h) * qk_hd;
    const unsigned short* wkc_h = w_kc_bf16 + (size_t)h * qk_nope_head_dim * kv_lora_rank;
    float* dst = q_abs_rot + ((size_t)t * local_num_heads + h) * q_out_stride;

    __shared__ float sqp[128];
    for (unsigned int d = tid; d < qk_nope_head_dim; d += 256u) sqp[d] = qbh[d];
    __syncthreads();

    for (unsigned int r = tid; r < kv_lora_rank; r += 256u) {
        float acc = 0.0f;
        for (unsigned int d = 0; d < qk_nope_head_dim; ++d) {
            acc = fmaf(sqp[d], l3_bf16_to_f32(wkc_h[(size_t)d * kv_lora_rank + r]), acc);
        }
        dst[r] = acc;
    }
    unsigned int half_rope = qk_rope_head_dim >> 1;
    if (tid < half_rope) {
        float e = qbh[qk_nope_head_dim + 2u * tid];
        float o = qbh[qk_nope_head_dim + 2u * tid + 1u];
        l3_rope_pair(e, o, pos + t, tid, qk_rope_head_dim, rope_theta);
        dst[kv_lora_rank + 2u * tid] = e;
        dst[kv_lora_rank + 2u * tid + 1u] = o;
    }
}

// Pushes `batch` tokens' `(wk, wk_gate)` into the unfinished `ratio`-token indexer ring and pools every
// completed block into `pooled_keys[block_idx, index_head_dim]`.
// Grid: (1, 1, 1), Block: (128, 1, 1) (where `index_head_dim <= 128`).
extern "C" __global__ void l3_csa_indexer_pool_batch(
    const float* __restrict__ wk_batch,
    const float* __restrict__ wk_gate_batch,
    const unsigned short* __restrict__ wk_gate_ape_bf16,
    const unsigned short* __restrict__ k_norm_w_bf16,
    const unsigned short* __restrict__ k_norm_b_bf16,
    float* __restrict__ raw_wk,
    float* __restrict__ raw_wk_gate,
    unsigned int* __restrict__ raw_pos0,
    unsigned int* __restrict__ raw_count_ptr,
    float* __restrict__ pooled_keys,
    unsigned int pos,
    unsigned int batch,
    unsigned int ratio,
    unsigned int idim,
    unsigned int rotary_dim,
    float eps,
    float rope_theta
) {
    unsigned int d = threadIdx.x;
    __shared__ float spooled[128];
    __shared__ float sstats[2];

    unsigned int raw_count = raw_count_ptr[0];
    unsigned int p0 = raw_pos0[0];

    for (unsigned int t = 0; t < batch; ++t) {
        if (raw_count == 0u) p0 = pos + t;
        if (d < idim) {
            raw_wk[raw_count * idim + d] = wk_batch[(size_t)t * idim + d];
            raw_wk_gate[raw_count * idim + d] = wk_gate_batch[(size_t)t * idim + d];
        }
        raw_count += 1u;
        __syncthreads();

        if (raw_count == ratio) {
            if (d < idim) {
                float max_l = -3.402823466e+38f;
                for (unsigned int r = 0; r < ratio; ++r) {
                    float l = raw_wk_gate[r * idim + d] + l3_bf16_to_f32(wk_gate_ape_bf16[r * idim + d]);
                    if (l > max_l) max_l = l;
                }
                float sum_e = 0.0f;
                float acc = 0.0f;
                for (unsigned int r = 0; r < ratio; ++r) {
                    float l = raw_wk_gate[r * idim + d] + l3_bf16_to_f32(wk_gate_ape_bf16[r * idim + d]);
                    float e = expf(l - max_l);
                    sum_e += e;
                    acc = fmaf(raw_wk[r * idim + d], e, acc);
                }
                spooled[d] = acc / sum_e;
            }
            __syncthreads();

            if (d == 0u) {
                float mean = 0.0f;
                for (unsigned int i = 0; i < idim; ++i) mean += spooled[i];
                mean /= (float)idim;
                float var = 0.0f;
                for (unsigned int i = 0; i < idim; ++i) {
                    float diff = spooled[i] - mean;
                    var = fmaf(diff, diff, var);
                }
                var /= (float)idim;
                sstats[0] = mean;
                sstats[1] = rsqrtf(var + eps);
            }
            __syncthreads();

            if (d < idim) {
                spooled[d] = (spooled[d] - sstats[0]) * sstats[1] * l3_bf16_to_f32(k_norm_w_bf16[d])
                           + l3_bf16_to_f32(k_norm_b_bf16[d]);
            }
            __syncthreads();

            unsigned int half_rope = rotary_dim >> 1;
            if (d < half_rope) {
                float e = spooled[2u * d];
                float o = spooled[2u * d + 1u];
                l3_rope_pair(e, o, p0, d, rotary_dim, rope_theta);
                spooled[2u * d] = e;
                spooled[2u * d + 1u] = o;
            }
            __syncthreads();

            unsigned int blk_idx = p0 / ratio;
            if (d < idim) {
                pooled_keys[(size_t)blk_idx * idim + d] = spooled[d];
            }
            raw_count = 0u;
            __syncthreads();
        }
    }
    if (d == 0u) {
        raw_count_ptr[0] = raw_count;
        raw_pos0[0] = p0;
    }
}

// Applies leading-`rotary_dim` interleaved RoPE in place to `iq[batch, index_n_heads, index_head_dim]`.
// Grid: (index_n_heads, batch, 1), Block: (64, 1, 1)
extern "C" __global__ void l3_csa_iq_rope_batch(
    float* __restrict__ iq,
    unsigned int pos,
    unsigned int index_n_heads,
    unsigned int idim,
    unsigned int rotary_dim,
    float rope_theta
) {
    unsigned int ih = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int pair = threadIdx.x;
    unsigned int half_rope = rotary_dim >> 1;
    if (pair >= half_rope) return;
    float* row = iq + ((size_t)t * index_n_heads + ih) * idim;
    float e = row[2u * pair];
    float o = row[2u * pair + 1u];
    l3_rope_pair(e, o, pos + t, pair, rotary_dim, rope_theta);
    row[2u * pair] = e;
    row[2u * pair + 1u] = o;
}

// Scores every complete pooled block `b in 0..max_complete_blocks` for each token `t in 0..batch`:
// `block_scores[t, b] = sum_{h} relu(dot(iq[t, h], pooled_keys[b])) * iw[t, h]`.
// Grid: ((max_blocks + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_csa_indexer_score_blocks_batch(
    const float* __restrict__ iq,
    const float* __restrict__ iw,
    const float* __restrict__ pooled_keys,
    float* __restrict__ block_scores,
    unsigned int pos,
    unsigned int ratio,
    unsigned int max_blocks,
    unsigned int index_n_heads,
    unsigned int idim
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int blk = blockIdx.x * 4u + warp;
    unsigned int t = blockIdx.y;
    if (blk >= max_blocks) return;

    unsigned int complete = (pos + t + 1u) / ratio;
    if (blk >= complete) {
        if (lane == 0u) block_scores[(size_t)t * max_blocks + blk] = -3.402823466e+38f;
        return;
    }

    const float* kb = pooled_keys + (size_t)blk * idim;
    const float* iqt = iq + (size_t)t * index_n_heads * idim;
    const float* iwt = iw + (size_t)t * index_n_heads;

    float total = 0.0f;
    for (unsigned int ih = 0; ih < index_n_heads; ++ih) {
        const float* qh = iqt + (size_t)ih * idim;
        float dot = 0.0f;
        for (unsigned int d = lane; d < idim; d += 32u) {
            dot = fmaf(qh[d], kb[d], dot);
        }
        dot = l3_warp_sum(dot);
        if (lane == 0u && dot > 0.0f) {
            total = fmaf(dot, iwt[ih], total);
        }
    }
    if (lane == 0u) {
        block_scores[(size_t)t * max_blocks + blk] = total;
    }
}

// Selects top-`budget` complete blocks for each token `t` and expands them + trailing incomplete tokens
// into `selected_tokens[t, 0..selected_counts[t]]` (ascending token order).
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_csa_indexer_select_topk_batch(
    float* __restrict__ block_scores,
    unsigned int* __restrict__ selected_tokens,
    unsigned int* __restrict__ selected_counts,
    unsigned int pos,
    unsigned int ratio,
    unsigned int budget,
    unsigned int max_blocks,
    unsigned int max_selected
) {
    unsigned int t = blockIdx.x;
    unsigned int tid = threadIdx.x;
    unsigned int total = pos + t + 1u;
    unsigned int complete = total / ratio;
    unsigned int* out_tok = selected_tokens + (size_t)t * max_selected;

    if (total < (budget + 1u) * ratio || complete <= budget) {
        for (unsigned int i = tid; i < total; i += 256u) out_tok[i] = i;
        if (tid == 0u) selected_counts[t] = total;
        return;
    }

    __shared__ float warp_v[8];
    __shared__ unsigned int warp_i[8];
    __shared__ unsigned int chosen[512]; // budget <= 512 on Ling-3.3-flash (`2048 / 4`)

    float* sc = block_scores + (size_t)t * max_blocks;
    unsigned int lane = tid & 31u;
    unsigned int warp = tid >> 5;

    for (unsigned int s = 0; s < budget; ++s) {
        float best_v = -3.402823466e+38f;
        unsigned int best_i = 0xffffffffu;
        for (unsigned int b = tid; b < complete; b += 256u) {
            float v = sc[b];
            if (v > best_v || (v == best_v && b < best_i)) {
                best_v = v;
                best_i = b;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            unsigned int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            warp_v[warp] = best_v;
            warp_i[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0u) {
            float mv = warp_v[0];
            unsigned int mi = warp_i[0];
            for (unsigned int w = 1u; w < 8u; ++w) {
                if (warp_v[w] > mv || (warp_v[w] == mv && warp_i[w] < mi)) {
                    mv = warp_v[w];
                    mi = warp_i[w];
                }
            }
            chosen[s] = mi;
            sc[mi] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    // Sort `chosen[0..budget]` ascending (bitonic/insertion for small budget, single-thread insertion is tiny).
    if (tid == 0u) {
        for (unsigned int i = 1u; i < budget; ++i) {
            unsigned int key = chosen[i];
            int j = (int)i - 1;
            while (j >= 0 && chosen[j] > key) {
                chosen[j + 1] = chosen[j];
                --j;
            }
            chosen[j + 1] = key;
        }
    }
    __syncthreads();

    unsigned int kept_blk_toks = budget * ratio;
    for (unsigned int idx = tid; idx < kept_blk_toks; idx += 256u) {
        unsigned int b = chosen[idx / ratio];
        out_tok[idx] = b * ratio + (idx % ratio);
    }
    unsigned int tail_start = complete * ratio;
    unsigned int tail_len = total - tail_start;
    for (unsigned int i = tid; i < tail_len; i += 256u) {
        out_tok[kept_blk_toks + i] = tail_start + i;
    }
    if (tid == 0u) selected_counts[t] = kept_blk_toks + tail_len;
}

// Absorbed MLA attention + head-wise sigmoid gate + `w_vc` output projection.
// When `use_sparse == 0`, attends over all causal tokens `0..=(pos + t)` without reading `selected_tokens`.
// Grid: (local_num_heads, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_csa_mla_attn_gate_batch(
    const float* __restrict__ q_abs_rot,
    const float* __restrict__ kv_cache,
    const unsigned short* __restrict__ w_vc_bf16,
    const float* __restrict__ g_head,
    const unsigned int* __restrict__ selected_tokens,
    const unsigned int* __restrict__ selected_counts,
    float* __restrict__ out,
    unsigned int pos,
    unsigned int local_num_heads,
    unsigned int kv_lora_rank,
    unsigned int qk_rope_head_dim,
    unsigned int v_head_dim,
    unsigned int max_selected,
    unsigned int use_sparse,
    float scale
) {
    unsigned int h = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int tid = threadIdx.x;
    unsigned int kv_stride = kv_lora_rank + qk_rope_head_dim;

    const float* qh = q_abs_rot + ((size_t)t * local_num_heads + h) * kv_stride;
    unsigned int n_tok = use_sparse ? selected_counts[t] : (pos + t + 1u);
    const unsigned int* sel = use_sparse ? (selected_tokens + (size_t)t * max_selected) : nullptr;

    __shared__ float sq[576];   // kv_lora_rank (<=512) + qk_rope_head_dim (<=64)
    __shared__ float sctx[512]; // kv_lora_rank (<=512)
    __shared__ float sdot[4];

    for (unsigned int i = tid; i < kv_stride; i += 128u) sq[i] = qh[i];
    for (unsigned int r = tid; r < kv_lora_rank; r += 128u) sctx[r] = 0.0f;
    __syncthreads();

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;

    for (unsigned int idx = 0; idx < n_tok; ++idx) {
        unsigned int tok_pos = use_sparse ? sel[idx] : idx;
        const float* kt = kv_cache + (size_t)tok_pos * kv_stride;

        float partial = 0.0f;
        for (unsigned int i = tid; i < kv_stride; i += 128u) {
            partial = fmaf(sq[i], kt[i], partial);
        }
        partial = l3_warp_sum(partial);
        if ((tid & 31u) == 0u) sdot[tid >> 5] = partial;
        __syncthreads();
        if (tid == 0u) sdot[0] = (sdot[0] + sdot[1] + sdot[2] + sdot[3]) * scale;
        __syncthreads();

        float sc = sdot[0];
        float new_max = fmaxf(m_max, sc);
        float alpha = (idx == 0u) ? 0.0f : expf(m_max - new_max);
        float w = expf(sc - new_max);
        l_sum = l_sum * alpha + w;
        m_max = new_max;

        for (unsigned int r = tid; r < kv_lora_rank; r += 128u) {
            sctx[r] = fmaf(w, kt[r], sctx[r] * alpha);
        }
        __syncthreads();
    }

    float inv_l = 1.0f / l_sum;
    float gate = l3_sigmoid(g_head[(size_t)t * local_num_heads + h]);
    float factor = inv_l * gate;
    for (unsigned int r = tid; r < kv_lora_rank; r += 128u) {
        sctx[r] *= factor;
    }
    __syncthreads();

    const unsigned short* wvc_h = w_vc_bf16 + (size_t)h * kv_lora_rank * v_head_dim;
    float* oh = out + ((size_t)t * local_num_heads + h) * v_head_dim;
    for (unsigned int d = tid; d < v_head_dim; d += 128u) {
        float acc = 0.0f;
        for (unsigned int r = 0; r < kv_lora_rank; ++r) {
            acc = fmaf(sctx[r], l3_bf16_to_f32(wvc_h[(size_t)r * v_head_dim + d]), acc);
        }
        oh[d] = acc;
    }
}

// ============================================================================
// 5. Group-Limited Sigmoid MoE Router & EP-Sharded Routed Experts
// ============================================================================

// GPU-side `BailingMoeV3Gate` router (supports up to 512 experts, n_group <= 32, top_k <= 16).
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_moe_router_topk_batch(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    unsigned int* __restrict__ out_ids,
    float* __restrict__ out_weights,
    unsigned int num_experts,
    unsigned int n_group,
    unsigned int topk_group,
    unsigned int top_k,
    float routed_scaling_factor
) {
    unsigned int t = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const float* row = logits + (size_t)t * num_experts;

    __shared__ float s_scores[512];
    __shared__ float s_routing[512];
    __shared__ float g_scores[32];
    __shared__ unsigned char g_allowed[32];
    __shared__ unsigned int picked_id[16];
    __shared__ float picked_sc[16];

    for (unsigned int e = tid; e < num_experts; e += 256u) {
        float sc = l3_sigmoid(row[e]);
        s_scores[e] = sc;
        s_routing[e] = sc + expert_bias[e];
    }
    __syncthreads();

    unsigned int grp_size = num_experts / n_group;
    if (tid < n_group) {
        if (n_group > 0u && topk_group > 0u && topk_group < n_group) {
            float m1 = -3.402823466e+38f;
            float m2 = -3.402823466e+38f;
            unsigned int base = tid * grp_size;
            for (unsigned int i = 0; i < grp_size; ++i) {
                float v = s_routing[base + i];
                if (v > m1) { m2 = m1; m1 = v; }
                else if (v > m2) { m2 = v; }
            }
            g_scores[tid] = m1 + m2;
            g_allowed[tid] = 0u;
        } else {
            g_allowed[tid] = 1u;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        if (n_group > 0u && topk_group > 0u && topk_group < n_group) {
            for (unsigned int k = 0; k < topk_group; ++k) {
                float bv = -3.402823466e+38f;
                unsigned int bi = 0u;
                for (unsigned int g = 0; g < n_group; ++g) {
                    if (!g_allowed[g] && (g_scores[g] > bv)) {
                        bv = g_scores[g];
                        bi = g;
                    }
                }
                g_allowed[bi] = 1u;
            }
        }
    }
    __syncthreads();

    for (unsigned int e = tid; e < num_experts; e += 256u) {
        if (!g_allowed[e / grp_size]) s_routing[e] = -3.402823466e+38f;
    }
    __syncthreads();

    if (tid == 0u) {
        float wsum = 0.0f;
        for (unsigned int k = 0; k < top_k; ++k) {
            float bv = -3.402823466e+38f;
            unsigned int bi = 0u;
            for (unsigned int e = 0; e < num_experts; ++e) {
                float v = s_routing[e];
                if (v > bv) {
                    bv = v;
                    bi = e;
                }
            }
            picked_id[k] = bi;
            picked_sc[k] = s_scores[bi];
            wsum += s_scores[bi];
            s_routing[bi] = -3.402823466e+38f;
        }
        float inv = (top_k > 1u) ? (routed_scaling_factor / (wsum + 1e-20f)) : routed_scaling_factor;
        size_t base = (size_t)t * top_k;
        for (unsigned int k = 0; k < top_k; ++k) {
            out_ids[base + k] = picked_id[k];
            out_weights[base + k] = picked_sc[k] * inv;
        }
    }
}

// --- NVFP4 Routed MoE (`block=16` E4M3 scales + per-expert F32 factor) ---
// Grid: ((inter + 3) / 4, top_k, batch), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_nvfp4_gate_up_swiglu_batch(
    const unsigned char* __restrict__ gate_codes,
    const unsigned char* __restrict__ gate_scales,
    const float* __restrict__ gate_factors,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    const float* __restrict__ up_factors,
    const float* __restrict__ x,
    const unsigned int* __restrict__ expert_ids,
    float* __restrict__ act_out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count,
    float limit
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int slot = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= inter) return;

    unsigned int eid = expert_ids[(size_t)t * top_k + slot];
    if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) return;
    unsigned int le = eid - local_exp_start;

    size_t c_exp_stride = (size_t)inter * (hidden >> 1);
    size_t s_exp_stride = (size_t)inter * (hidden >> 4);
    const unsigned int* gcv = reinterpret_cast<const unsigned int*>(gate_codes + le * c_exp_stride + (size_t)r * (hidden >> 1));
    const unsigned char* gsv = gate_scales + le * s_exp_stride + (size_t)r * (hidden >> 4);
    const unsigned int* ucv = reinterpret_cast<const unsigned int*>(up_codes + le * c_exp_stride + (size_t)r * (hidden >> 1));
    const unsigned char* usv = up_scales + le * s_exp_stride + (size_t)r * (hidden >> 4);
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * hidden);

    unsigned int n16 = hidden >> 4;
    float ga = 0.0f, ua = 0.0f;
    for (unsigned int b = lane; b < n16; b += 32u) {
        const float4* xb = xv + b * 4u;
        float gs = l3_dot_nvfp4_block16(__ldg(&gcv[b * 2u]), __ldg(&gcv[b * 2u + 1u]), xb);
        float us = l3_dot_nvfp4_block16(__ldg(&ucv[b * 2u]), __ldg(&ucv[b * 2u + 1u]), xb);
        ga = fmaf(gs, l3_e4m3_to_f32(__ldg(&gsv[b])), ga);
        ua = fmaf(us, l3_e4m3_to_f32(__ldg(&usv[b])), ua);
    }
    ga = l3_warp_sum(ga) * gate_factors[le];
    ua = l3_warp_sum(ua) * up_factors[le];
    if (lane == 0u) {
        float g = l3_silu(ga);
        float u = ua;
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(limit, u));
        }
        act_out[((size_t)t * top_k + slot) * inter + r] = g * u;
    }
}

// Accumulates all local chosen experts' NVFP4 down projections into `mlp_out[batch, hidden]`.
// Grid: ((hidden + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_nvfp4_down_accum_batch(
    const unsigned char* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    const float* __restrict__ down_factors,
    const float* __restrict__ act_in,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    float* __restrict__ mlp_out,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int t = blockIdx.y;
    if (r >= hidden) return;

    size_t c_exp_stride = (size_t)hidden * (inter >> 1);
    size_t s_exp_stride = (size_t)hidden * (inter >> 4);
    unsigned int n16 = inter >> 4;
    float sum = 0.0f;

    for (unsigned int slot = 0; slot < top_k; ++slot) {
        unsigned int eid = expert_ids[(size_t)t * top_k + slot];
        if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) continue;
        unsigned int le = eid - local_exp_start;
        float wt = expert_weights[(size_t)t * top_k + slot] * down_factors[le];
        const unsigned int* dcv = reinterpret_cast<const unsigned int*>(down_codes + le * c_exp_stride + (size_t)r * (inter >> 1));
        const unsigned char* dsv = down_scales + le * s_exp_stride + (size_t)r * (inter >> 4);
        const float4* av = reinterpret_cast<const float4*>(act_in + ((size_t)t * top_k + slot) * inter);
        float acc = 0.0f;
        for (unsigned int b = lane; b < n16; b += 32u) {
            float ds = l3_dot_nvfp4_block16(__ldg(&dcv[b * 2u]), __ldg(&dcv[b * 2u + 1u]), av + b * 4u);
            acc = fmaf(ds, l3_e4m3_to_f32(__ldg(&dsv[b])), acc);
        }
        acc = l3_warp_sum(acc);
        sum = fmaf(acc, wt, sum);
    }
    if (lane == 0u) mlp_out[(size_t)t * hidden + r] += sum;
}

// --- MXFP4 Routed MoE (`block=32` UE8M0 scales) ---
// Grid: ((inter + 3) / 4, top_k, batch), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_mxfp4_gate_up_swiglu_batch(
    const unsigned char* __restrict__ gate_codes,
    const unsigned char* __restrict__ gate_scales,
    const unsigned char* __restrict__ up_codes,
    const unsigned char* __restrict__ up_scales,
    const float* __restrict__ x,
    const unsigned int* __restrict__ expert_ids,
    float* __restrict__ act_out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count,
    float limit
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int slot = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= inter) return;

    unsigned int eid = expert_ids[(size_t)t * top_k + slot];
    if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) return;
    unsigned int le = eid - local_exp_start;

    size_t c_exp_stride = (size_t)inter * (hidden >> 1);
    size_t s_exp_stride = (size_t)inter * (hidden >> 5);
    const uint4* gcv = reinterpret_cast<const uint4*>(gate_codes + le * c_exp_stride + (size_t)r * (hidden >> 1));
    const unsigned char* gsv = gate_scales + le * s_exp_stride + (size_t)r * (hidden >> 5);
    const uint4* ucv = reinterpret_cast<const uint4*>(up_codes + le * c_exp_stride + (size_t)r * (hidden >> 1));
    const unsigned char* usv = up_scales + le * s_exp_stride + (size_t)r * (hidden >> 5);
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * hidden);

    unsigned int n32 = hidden >> 5;
    float ga = 0.0f, ua = 0.0f;
    for (unsigned int b = lane; b < n32; b += 32u) {
        const float4* xb = xv + b * 8u;
        float gs = l3_dot_mxfp4_block32(__ldg(&gcv[b]), xb);
        float us = l3_dot_mxfp4_block32(__ldg(&ucv[b]), xb);
        ga = fmaf(gs, l3_e8m0_to_f32(__ldg(&gsv[b])), ga);
        ua = fmaf(us, l3_e8m0_to_f32(__ldg(&usv[b])), ua);
    }
    ga = l3_warp_sum(ga);
    ua = l3_warp_sum(ua);
    if (lane == 0u) {
        float g = l3_silu(ga);
        float u = ua;
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(limit, u));
        }
        act_out[((size_t)t * top_k + slot) * inter + r] = g * u;
    }
}

// Grid: ((hidden + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_mxfp4_down_accum_batch(
    const unsigned char* __restrict__ down_codes,
    const unsigned char* __restrict__ down_scales,
    const float* __restrict__ act_in,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    float* __restrict__ mlp_out,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int t = blockIdx.y;
    if (r >= hidden) return;

    size_t c_exp_stride = (size_t)hidden * (inter >> 1);
    size_t s_exp_stride = (size_t)hidden * (inter >> 5);
    unsigned int n32 = inter >> 5;
    float sum = 0.0f;

    for (unsigned int slot = 0; slot < top_k; ++slot) {
        unsigned int eid = expert_ids[(size_t)t * top_k + slot];
        if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) continue;
        unsigned int le = eid - local_exp_start;
        float wt = expert_weights[(size_t)t * top_k + slot];
        const uint4* dcv = reinterpret_cast<const uint4*>(down_codes + le * c_exp_stride + (size_t)r * (inter >> 1));
        const unsigned char* dsv = down_scales + le * s_exp_stride + (size_t)r * (inter >> 5);
        const float4* av = reinterpret_cast<const float4*>(act_in + ((size_t)t * top_k + slot) * inter);
        float acc = 0.0f;
        for (unsigned int b = lane; b < n32; b += 32u) {
            float ds = l3_dot_mxfp4_block32(__ldg(&dcv[b]), av + b * 8u);
            acc = fmaf(ds, l3_e8m0_to_f32(__ldg(&dsv[b])), acc);
        }
        acc = l3_warp_sum(acc);
        sum = fmaf(acc, wt, sum);
    }
    if (lane == 0u) mlp_out[(size_t)t * hidden + r] += sum;
}

// --- Native 2D FP8 Routed MoE (used for tiny-ling3 Native parity & small models) ---
// Grid: ((inter + 3) / 4, top_k, batch), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_fp8_b2d_gate_up_swiglu_batch(
    const unsigned char* __restrict__ wg,
    const float* __restrict__ sg,
    const unsigned char* __restrict__ wu,
    const float* __restrict__ su,
    const float* __restrict__ x,
    const unsigned int* __restrict__ expert_ids,
    float* __restrict__ act_out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int block_rows,
    unsigned int block_cols,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count,
    float limit
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int slot = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= inter) return;

    unsigned int eid = expert_ids[(size_t)t * top_k + slot];
    if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) return;
    unsigned int le = eid - local_exp_start;

    unsigned int sc_rows = (inter + block_rows - 1u) / block_rows;
    unsigned int sc_cols = (hidden + block_cols - 1u) / block_cols;
    size_t w_exp = (size_t)inter * hidden;
    size_t s_exp = (size_t)sc_rows * sc_cols;
    unsigned int br = r / block_rows;
    const float* sgrow = sg + le * s_exp + (size_t)br * sc_cols;
    const float* surow = su + le * s_exp + (size_t)br * sc_cols;
    const uint4* wgv = reinterpret_cast<const uint4*>(wg + le * w_exp + (size_t)r * hidden);
    const uint4* wuv = reinterpret_cast<const uint4*>(wu + le * w_exp + (size_t)r * hidden);
    const float4* xv = reinterpret_cast<const float4*>(x + (size_t)t * hidden);
    unsigned int n16 = hidden >> 4;
    unsigned int bc16 = block_cols >> 4;
    float ga = 0.0f, ua = 0.0f;

    for (unsigned int i = lane; i < n16; i += 32u) {
        unsigned int bc = i / bc16;
        float scg = __ldg(&sgrow[bc]);
        float scu = __ldg(&surow[bc]);
        uint4 gb = __ldg(&wgv[i]);
        uint4 ub = __ldg(&wuv[i]);
        float4 x0 = __ldg(&xv[i * 4u + 0u]);
        float4 x1 = __ldg(&xv[i * 4u + 1u]);
        float4 x2 = __ldg(&xv[i * 4u + 2u]);
        float4 x3 = __ldg(&xv[i * 4u + 3u]);
        float2 p0, p1;
        float gs = 0.0f, us = 0.0f;
        l3_decode_e4m3x4(gb.x, p0, p1);
        gs = fmaf(p0.x, x0.x, gs); gs = fmaf(p0.y, x0.y, gs); gs = fmaf(p1.x, x0.z, gs); gs = fmaf(p1.y, x0.w, gs);
        l3_decode_e4m3x4(gb.y, p0, p1);
        gs = fmaf(p0.x, x1.x, gs); gs = fmaf(p0.y, x1.y, gs); gs = fmaf(p1.x, x1.z, gs); gs = fmaf(p1.y, x1.w, gs);
        l3_decode_e4m3x4(gb.z, p0, p1);
        gs = fmaf(p0.x, x2.x, gs); gs = fmaf(p0.y, x2.y, gs); gs = fmaf(p1.x, x2.z, gs); gs = fmaf(p1.y, x2.w, gs);
        l3_decode_e4m3x4(gb.w, p0, p1);
        gs = fmaf(p0.x, x3.x, gs); gs = fmaf(p0.y, x3.y, gs); gs = fmaf(p1.x, x3.z, gs); gs = fmaf(p1.y, x3.w, gs);

        l3_decode_e4m3x4(ub.x, p0, p1);
        us = fmaf(p0.x, x0.x, us); us = fmaf(p0.y, x0.y, us); us = fmaf(p1.x, x0.z, us); us = fmaf(p1.y, x0.w, us);
        l3_decode_e4m3x4(ub.y, p0, p1);
        us = fmaf(p0.x, x1.x, us); us = fmaf(p0.y, x1.y, us); us = fmaf(p1.x, x1.z, us); us = fmaf(p1.y, x1.w, us);
        l3_decode_e4m3x4(ub.z, p0, p1);
        us = fmaf(p0.x, x2.x, us); us = fmaf(p0.y, x2.y, us); us = fmaf(p1.x, x2.z, us); us = fmaf(p1.y, x2.w, us);
        l3_decode_e4m3x4(ub.w, p0, p1);
        us = fmaf(p0.x, x3.x, us); us = fmaf(p0.y, x3.y, us); us = fmaf(p1.x, x3.z, us); us = fmaf(p1.y, x3.w, us);

        ga = fmaf(gs, scg, ga);
        ua = fmaf(us, scu, ua);
    }
    ga = l3_warp_sum(ga);
    ua = l3_warp_sum(ua);
    if (lane == 0u) {
        float g = l3_silu(ga);
        float u = ua;
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(limit, u));
        }
        act_out[((size_t)t * top_k + slot) * inter + r] = g * u;
    }
}

// Grid: ((hidden + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_fp8_b2d_down_accum_batch(
    const unsigned char* __restrict__ wd,
    const float* __restrict__ sd,
    const float* __restrict__ act_in,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    float* __restrict__ mlp_out,
    unsigned int hidden,
    unsigned int inter,
    unsigned int block_rows,
    unsigned int block_cols,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int t = blockIdx.y;
    if (r >= hidden) return;

    unsigned int sc_rows = (hidden + block_rows - 1u) / block_rows;
    unsigned int sc_cols = (inter + block_cols - 1u) / block_cols;
    size_t w_exp = (size_t)hidden * inter;
    size_t s_exp = (size_t)sc_rows * sc_cols;
    unsigned int br = r / block_rows;
    unsigned int n16 = inter >> 4;
    unsigned int bc16 = block_cols >> 4;
    float sum = 0.0f;

    for (unsigned int slot = 0; slot < top_k; ++slot) {
        unsigned int eid = expert_ids[(size_t)t * top_k + slot];
        if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) continue;
        unsigned int le = eid - local_exp_start;
        float wt = expert_weights[(size_t)t * top_k + slot];
        const float* sdrow = sd + le * s_exp + (size_t)br * sc_cols;
        const uint4* wdv = reinterpret_cast<const uint4*>(wd + le * w_exp + (size_t)r * inter);
        const float4* av = reinterpret_cast<const float4*>(act_in + ((size_t)t * top_k + slot) * inter);
        float acc = 0.0f;
        for (unsigned int i = lane; i < n16; i += 32u) {
            float sc = __ldg(&sdrow[i / bc16]);
            uint4 db = __ldg(&wdv[i]);
            float4 a0 = __ldg(&av[i * 4u + 0u]);
            float4 a1 = __ldg(&av[i * 4u + 1u]);
            float4 a2 = __ldg(&av[i * 4u + 2u]);
            float4 a3 = __ldg(&av[i * 4u + 3u]);
            float2 p0, p1;
            float s = 0.0f;
            l3_decode_e4m3x4(db.x, p0, p1);
            s = fmaf(p0.x, a0.x, s); s = fmaf(p0.y, a0.y, s); s = fmaf(p1.x, a0.z, s); s = fmaf(p1.y, a0.w, s);
            l3_decode_e4m3x4(db.y, p0, p1);
            s = fmaf(p0.x, a1.x, s); s = fmaf(p0.y, a1.y, s); s = fmaf(p1.x, a1.z, s); s = fmaf(p1.y, a1.w, s);
            l3_decode_e4m3x4(db.z, p0, p1);
            s = fmaf(p0.x, a2.x, s); s = fmaf(p0.y, a2.y, s); s = fmaf(p1.x, a2.z, s); s = fmaf(p1.y, a2.w, s);
            l3_decode_e4m3x4(db.w, p0, p1);
            s = fmaf(p0.x, a3.x, s); s = fmaf(p0.y, a3.y, s); s = fmaf(p1.x, a3.z, s); s = fmaf(p1.y, a3.w, s);
            acc = fmaf(s, sc, acc);
        }
        acc = l3_warp_sum(acc);
        sum = fmaf(acc, wt, sum);
    }
    if (lane == 0u) mlp_out[(size_t)t * hidden + r] += sum;
}

// --- Native BF16 Routed MoE ---
// Grid: ((inter + 3) / 4, top_k, batch), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_bf16_gate_up_swiglu_batch(
    const unsigned short* __restrict__ wg,
    const unsigned short* __restrict__ wu,
    const float* __restrict__ x,
    const unsigned int* __restrict__ expert_ids,
    float* __restrict__ act_out,
    unsigned int inter,
    unsigned int hidden,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count,
    float limit
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int slot = blockIdx.y;
    unsigned int t = blockIdx.z;
    if (r >= inter) return;

    unsigned int eid = expert_ids[(size_t)t * top_k + slot];
    if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) return;
    unsigned int le = eid - local_exp_start;

    size_t w_exp = (size_t)inter * hidden;
    const unsigned short* grow = wg + le * w_exp + (size_t)r * hidden;
    const unsigned short* urow = wu + le * w_exp + (size_t)r * hidden;
    const float* xrow = x + (size_t)t * hidden;
    float ga = 0.0f, ua = 0.0f;
    for (unsigned int c = lane; c < hidden; c += 32u) {
        float xv = __ldg(&xrow[c]);
        ga = fmaf(l3_bf16_to_f32(__ldg(&grow[c])), xv, ga);
        ua = fmaf(l3_bf16_to_f32(__ldg(&urow[c])), xv, ua);
    }
    ga = l3_warp_sum(ga);
    ua = l3_warp_sum(ua);
    if (lane == 0u) {
        float g = l3_silu(ga);
        float u = ua;
        if (limit > 0.0f) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(limit, u));
        }
        act_out[((size_t)t * top_k + slot) * inter + r] = g * u;
    }
}

// Grid: ((hidden + 3) / 4, batch, 1), Block: (128, 1, 1)
extern "C" __global__ void l3_moe_bf16_down_accum_batch(
    const unsigned short* __restrict__ wd,
    const float* __restrict__ act_in,
    const unsigned int* __restrict__ expert_ids,
    const float* __restrict__ expert_weights,
    float* __restrict__ mlp_out,
    unsigned int hidden,
    unsigned int inter,
    unsigned int top_k,
    unsigned int local_exp_start,
    unsigned int local_exp_count
) {
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int r = blockIdx.x * 4u + warp;
    unsigned int t = blockIdx.y;
    if (r >= hidden) return;

    size_t w_exp = (size_t)hidden * inter;
    float sum = 0.0f;
    for (unsigned int slot = 0; slot < top_k; ++slot) {
        unsigned int eid = expert_ids[(size_t)t * top_k + slot];
        if (eid < local_exp_start || eid >= local_exp_start + local_exp_count) continue;
        unsigned int le = eid - local_exp_start;
        float wt = expert_weights[(size_t)t * top_k + slot];
        const unsigned short* drow = wd + le * w_exp + (size_t)r * inter;
        const float* arow = act_in + ((size_t)t * top_k + slot) * inter;
        float acc = 0.0f;
        for (unsigned int c = lane; c < inter; c += 32u) {
            acc = fmaf(l3_bf16_to_f32(__ldg(&drow[c])), __ldg(&arow[c]), acc);
        }
        acc = l3_warp_sum(acc);
        sum = fmaf(acc, wt, sum);
    }
    if (lane == 0u) mlp_out[(size_t)t * hidden + r] += sum;
}

// ============================================================================
// 6. GPU Streaming FP8 -> NVFP4 / MXFP4 Expert Quantizers (On-Load)
// ============================================================================

// Computes `out_factor[0] = max(|dequant(w)|) / (6.0 * 448.0)` (or `1.0` if all zero).
// Grid: (1, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_quant_fp8_nvfp4_factor(
    const unsigned char* __restrict__ w,
    const float* __restrict__ scales,
    float* __restrict__ out_factor,
    unsigned int rows,
    unsigned int cols,
    unsigned int block_rows,
    unsigned int block_cols
) {
    __shared__ float warp_m[8];
    unsigned int tid = threadIdx.x;
    unsigned int sc_cols = (cols + block_cols - 1u) / block_cols;
    size_t total = (size_t)rows * cols;
    float local_max = 0.0f;

    for (size_t idx = tid; idx < total; idx += 256u) {
        unsigned int r = (unsigned int)(idx / cols);
        unsigned int c = (unsigned int)(idx - (size_t)r * cols);
        float sc = scales[(size_t)(r / block_rows) * sc_cols + (c / block_cols)];
        float v = fabsf(l3_e4m3_to_f32(w[idx]) * sc);
        if (v > local_max) local_max = v;
    }
    local_max = l3_warp_max(local_max);
    if ((tid & 31u) == 0u) warp_m[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0u) {
        float g = 0.0f;
        for (int i = 0; i < 8; ++i) {
            if (warp_m[i] > g) g = warp_m[i];
        }
        out_factor[0] = (g > 0.0f) ? (g / (6.0f * 448.0f)) : 1.0f;
    }
}

// Quantizes a `[rows, cols]` 2D FP8 matrix to ModelOpt NVFP4 (`block=16`, E4M3 scales + `factor_ptr[0]`).
// One thread per 16-element block!
// Grid: ((rows * (cols / 16) + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_quant_fp8_to_nvfp4(
    const unsigned char* __restrict__ w,
    const float* __restrict__ scales,
    const float* __restrict__ factor_ptr,
    unsigned char* __restrict__ out_codes,
    unsigned char* __restrict__ out_scales,
    unsigned int rows,
    unsigned int cols,
    unsigned int block_rows,
    unsigned int block_cols
) {
    unsigned int bpr = cols >> 4;
    unsigned int blk_global = blockIdx.x * 256u + threadIdx.x;
    if (blk_global >= rows * bpr) return;

    unsigned int r = blk_global / bpr;
    unsigned int b = blk_global - r * bpr;
    unsigned int sc_cols = (cols + block_cols - 1u) / block_cols;
    unsigned int c0 = b * 16u;
    float sc = scales[(size_t)(r / block_rows) * sc_cols + (c0 / block_cols)];
    const unsigned char* src = w + (size_t)r * cols + c0;

    float vals[16];
    float b_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float v = l3_e4m3_to_f32(src[i]) * sc;
        vals[i] = v;
        float av = fabsf(v);
        if (av > b_amax) b_amax = av;
    }
    float factor = factor_ptr[0];
    float raw_s = (b_amax / 6.0f) * (1.0f / factor);
    unsigned char s_e4m3 = l3_f32_to_e4m3_u8(raw_s);
    out_scales[blk_global] = s_e4m3;
    float s_val = l3_e4m3_to_f32(s_e4m3) * factor;
    float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;

    unsigned char* dst = out_codes + (size_t)blk_global * 8u;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        unsigned char lo = l3_f32_to_e2m1_u4(vals[p * 2] * inv_s) & 0x0fu;
        unsigned char hi = l3_f32_to_e2m1_u4(vals[p * 2 + 1] * inv_s) & 0x0fu;
        dst[p] = lo | (unsigned char)(hi << 4);
    }
}

// Quantizes a `[rows, cols]` 2D FP8 matrix to OCP MXFP4 (`block=32`, UE8M0 scales).
// One thread per 32-element block!
// Grid: ((rows * (cols / 32) + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_quant_fp8_to_mxfp4(
    const unsigned char* __restrict__ w,
    const float* __restrict__ scales,
    unsigned char* __restrict__ out_codes,
    unsigned char* __restrict__ out_scales,
    unsigned int rows,
    unsigned int cols,
    unsigned int block_rows,
    unsigned int block_cols
) {
    unsigned int bpr = cols >> 5;
    unsigned int blk_global = blockIdx.x * 256u + threadIdx.x;
    if (blk_global >= rows * bpr) return;

    unsigned int r = blk_global / bpr;
    unsigned int b = blk_global - r * bpr;
    unsigned int sc_cols = (cols + block_cols - 1u) / block_cols;
    unsigned int c0 = b * 32u;
    const unsigned char* src = w + (size_t)r * cols + c0;

    float vals[32];
    float b_amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) {
        float sc = scales[(size_t)(r / block_rows) * sc_cols + ((c0 + i) / block_cols)];
        float v = l3_e4m3_to_f32(src[i]) * sc;
        vals[i] = v;
        float av = fabsf(v);
        if (av > b_amax) b_amax = av;
    }
    float raw_s = fmaxf(b_amax / 6.0f, 1e-30f);
    unsigned char s_u8 = l3_f32_to_ue8m0_ceil(raw_s);
    out_scales[blk_global] = s_u8;
    float s_val = l3_e8m0_to_f32(s_u8);
    float inv_s = (s_val > 0.0f) ? (1.0f / s_val) : 0.0f;

    unsigned char* dst = out_codes + (size_t)blk_global * 16u;
    #pragma unroll
    for (int p = 0; p < 16; ++p) {
        unsigned char lo = l3_f32_to_e2m1_u4(vals[p * 2] * inv_s) & 0x0fu;
        unsigned char hi = l3_f32_to_e2m1_u4(vals[p * 2 + 1] * inv_s) & 0x0fu;
        dst[p] = lo | (unsigned char)(hi << 4);
    }
}

// ============================================================================
// 7. Blackwell sm_121a FP8 128x128 Tensor Core GEMM (Prefill) + BF16 Helpers
// ============================================================================

static __device__ __forceinline__ void l3_mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

// Dynamically quantizes `[batch, cols]` F32 activations per 128-element group to F8_E4M3 + F32 scale (`amax / 448`).
// 1 warp (32 threads) per 128-element group.
// Grid: (cols / 128, batch, 1), Block: (32, 1, 1)
extern "C" __global__ void l3_act_quant_fp8_g128(
    const float* __restrict__ x,
    unsigned char* __restrict__ x_e4m3,
    float* __restrict__ x_scales,
    unsigned int cols
) {
    unsigned int g = blockIdx.x;
    unsigned int t = blockIdx.y;
    unsigned int lane = threadIdx.x;
    unsigned int n_groups = cols >> 7;
    const float4* src = reinterpret_cast<const float4*>(x + (size_t)t * cols + (size_t)g * 128u);
    float4 v = __ldg(&src[lane]);
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    m = l3_warp_max(m);
    float scale = (m > 0.0f) ? (m / 448.0f) : 1.0f;
    float inv = (m > 0.0f) ? (448.0f / m) : 0.0f;
    if (lane == 0u) x_scales[(size_t)t * n_groups + g] = scale;

    unsigned char b0 = l3_f32_to_e4m3_u8(v.x * inv);
    unsigned char b1 = l3_f32_to_e4m3_u8(v.y * inv);
    unsigned char b2 = l3_f32_to_e4m3_u8(v.z * inv);
    unsigned char b3 = l3_f32_to_e4m3_u8(v.w * inv);
    unsigned int packed = (unsigned int)b0 | ((unsigned int)b1 << 8) | ((unsigned int)b2 << 16) | ((unsigned int)b3 << 24);
    unsigned int* dst = reinterpret_cast<unsigned int*>(x_e4m3 + (size_t)t * cols + (size_t)g * 128u);
    dst[lane] = packed;
}

// Native Blackwell (sm_121a) `m16n8k32` FP8 E4M3 Tensor Core GEMM for `128x128` block-scaled FP8 weights.
// Accumulates all 4 K=32 slices inside each 128-col block before applying `w_scale * x_scale` ONCE.
// Requires `rows % 32 == 0`, `cols % 128 == 0`, `block_rows == 128`, `block_cols == 128`.
// Grid: (rows / 32, (batch + 15) / 16, 1), Block: (64, 1, 1)
extern "C" __global__ void l3_fp8_b128_tc_gemm(
    const unsigned char* __restrict__ w,
    const float* __restrict__ w_scales,
    const unsigned char* __restrict__ x_e4m3,
    const float* __restrict__ x_scales,
    float* __restrict__ out,
    unsigned int rows,
    unsigned int cols,
    unsigned int batch
) {
    constexpr unsigned int NTILES = 2u; // 16 tokens per CTA
    __shared__ __align__(16) unsigned char smem_w[32][48];
    __shared__ __align__(16) unsigned char smem_x[16][48];
    __shared__ float smem_xs[16];

    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int g = lane >> 2;
    unsigned int k_q = (lane & 3u) << 2;
    unsigned int row_base = blockIdx.x * 32u;
    unsigned int tok_base = blockIdx.y * 16u;
    if (row_base >= rows) return;

    unsigned int n_groups = cols >> 7;
    unsigned int br = row_base >> 7; // all 32 rows in this CTA share one 128-row scale block!
    const float* ws_row = w_scales + (size_t)br * n_groups;

    unsigned int rw = tid >> 1; // 0..31
    unsigned int wh = tid & 1u; // 0 or 1 (16 bytes each = 32 bytes)
    unsigned int r_ld = row_base + rw;
    unsigned int r0_sm = warp * 16u + g;
    unsigned int r1_sm = r0_sm + 8u;

    float acc0[NTILES] = {0.0f, 0.0f};
    float acc1[NTILES] = {0.0f, 0.0f};
    float acc2[NTILES] = {0.0f, 0.0f};
    float acc3[NTILES] = {0.0f, 0.0f};

    for (unsigned int bg = 0u; bg < n_groups; ++bg) {
        float ws = __ldg(&ws_row[bg]);
        if (tid < 16u) {
            unsigned int tx_abs = tok_base + tid;
            smem_xs[tid] = (tx_abs < batch) ? __ldg(&x_scales[(size_t)tx_abs * n_groups + bg]) : 0.0f;
        }
        float p0[NTILES] = {0.0f, 0.0f};
        float p1[NTILES] = {0.0f, 0.0f};
        float p2[NTILES] = {0.0f, 0.0f};
        float p3[NTILES] = {0.0f, 0.0f};

        for (unsigned int sub = 0u; sub < 4u; ++sub) {
            unsigned int k_off = bg * 128u + sub * 32u;
            uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + (size_t)r_ld * cols + k_off + (wh << 4)));
            *reinterpret_cast<uint4*>(&smem_w[rw][wh << 4]) = wv;

            if (tid < 32u) {
                unsigned int tx = tid >> 1;
                unsigned int tx_abs = tok_base + tx;
                unsigned int xh = tid & 1u;
                uint4 xv = (tx_abs < batch)
                    ? __ldg(reinterpret_cast<const uint4*>(x_e4m3 + (size_t)tx_abs * cols + k_off + (xh << 4)))
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&smem_x[tx][xh << 4]) = xv;
            }
            __syncthreads();

            unsigned int a0 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][k_q]);
            unsigned int a1 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][k_q]);
            unsigned int a2 = *reinterpret_cast<const unsigned int*>(&smem_w[r0_sm][k_q + 16u]);
            unsigned int a3 = *reinterpret_cast<const unsigned int*>(&smem_w[r1_sm][k_q + 16u]);

            #pragma unroll
            for (unsigned int nt = 0u; nt < NTILES; ++nt) {
                unsigned int b0 = *reinterpret_cast<const unsigned int*>(&smem_x[nt * 8u + g][k_q]);
                unsigned int b1 = *reinterpret_cast<const unsigned int*>(&smem_x[nt * 8u + g][k_q + 16u]);
                l3_mma_m16n8k32_e4m3(p0[nt], p1[nt], p2[nt], p3[nt], a0, a1, a2, a3, b0, b1, p0[nt], p1[nt], p2[nt], p3[nt]);
            }
            __syncthreads();
        }

        #pragma unroll
        for (unsigned int nt = 0u; nt < NTILES; ++nt) {
            unsigned int te = nt * 8u + ((lane & 3u) << 1);
            float se = ws * smem_xs[te];
            float so = ws * smem_xs[te + 1u];
            acc0[nt] = fmaf(p0[nt], se, acc0[nt]);
            acc1[nt] = fmaf(p1[nt], so, acc1[nt]);
            acc2[nt] = fmaf(p2[nt], se, acc2[nt]);
            acc3[nt] = fmaf(p3[nt], so, acc3[nt]);
        }
    }

    unsigned int r_abs0 = row_base + r0_sm;
    unsigned int r_abs1 = row_base + r1_sm;
    #pragma unroll
    for (unsigned int nt = 0u; nt < NTILES; ++nt) {
        unsigned int te = tok_base + nt * 8u + ((lane & 3u) << 1);
        unsigned int to = te + 1u;
        if (te < batch) {
            out[(size_t)te * rows + r_abs0] = acc0[nt];
            out[(size_t)te * rows + r_abs1] = acc2[nt];
        }
        if (to < batch) {
            out[(size_t)to * rows + r_abs0] = acc1[nt];
            out[(size_t)to * rows + r_abs1] = acc3[nt];
        }
    }
}

// Converts F32 -> BF16 RNE for half-bandwidth prefill AllReduce.
// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_f32_to_bf16_buf(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i >= n) return;
    unsigned int u = __float_as_uint(src[i]);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        dst[i] = (unsigned short)((u >> 16) | 0x0040u);
    } else {
        unsigned int lsb = (u >> 16) & 1u;
        dst[i] = (unsigned short)((u + 0x7fffu + lsb) >> 16);
    }
}

// Adds BF16 reduced buffer directly into F32 residual `dst += bf16(src)`.
// Grid: ((n + 255) / 256, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_add_residual_bf16(
    float* __restrict__ dst,
    const unsigned short* __restrict__ src_bf16,
    unsigned int n
) {
    unsigned int i = blockIdx.x * 256u + threadIdx.x;
    if (i < n) dst[i] += l3_bf16_to_f32(src_bf16[i]);
}

// Per-row GPU argmax over local vocab shard (`[batch, vocab_local]`).
// Breaks exact ties deterministically toward the lowest token ID.
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_argmax_f32_batch(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    unsigned int* __restrict__ out_ids,
    unsigned int vocab_local,
    unsigned int vocab_start
) {
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const float* row = logits + (size_t)b * vocab_local;

    float best_v = -3.402823466e+38f;
    unsigned int best_j = 0u;
    for (unsigned int j = tid; j < vocab_local; j += 256u) {
        float v = row[j];
        if (v > best_v || (v == best_v && j < best_j)) {
            best_v = v;
            best_j = j;
        }
    }

    __shared__ float sm_v[256];
    __shared__ unsigned int sm_j[256];
    sm_v[tid] = best_v;
    sm_j[tid] = best_j;
    __syncthreads();

    for (unsigned int stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            float ov = sm_v[tid + stride];
            unsigned int oj = sm_j[tid + stride];
            if (ov > sm_v[tid] || (ov == sm_v[tid] && oj < sm_j[tid])) {
                sm_v[tid] = ov;
                sm_j[tid] = oj;
            }
        }
        __syncthreads();
    }
    if (tid == 0u) {
        out_vals[b] = sm_v[0];
        out_ids[b] = vocab_start + sm_j[0];
    }
}

// Per-row GPU filter collecting `(global_id, logit)` pairs where `logit >= thresholds[b]`.
// If more than `max_out` elements qualify, `out_counts[b]` records the true count (> max_out)
// so host can fall back cleanly to full logits.
// Grid: (batch, 1, 1), Block: (256, 1, 1)
extern "C" __global__ void l3_filter_near_logits_batch(
    const float* __restrict__ logits,
    const float* __restrict__ thresholds,
    unsigned int* __restrict__ out_ids,
    float* __restrict__ out_vals,
    unsigned int* __restrict__ out_counts,
    unsigned int vocab_local,
    unsigned int vocab_start,
    unsigned int max_out
) {
    unsigned int b = blockIdx.x;
    unsigned int tid = threadIdx.x;
    const float* row = logits + (size_t)b * vocab_local;
    float thr = thresholds[b];

    __shared__ unsigned int s_count;
    if (tid == 0u) s_count = 0u;
    __syncthreads();

    unsigned int* dst_ids = out_ids + (size_t)b * max_out;
    float* dst_vals = out_vals + (size_t)b * max_out;
    for (unsigned int j = tid; j < vocab_local; j += 256u) {
        float v = row[j];
        if (v >= thr) {
            unsigned int slot = atomicAdd(&s_count, 1u);
            if (slot < max_out) {
                dst_ids[slot] = vocab_start + j;
                dst_vals[slot] = v;
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        out_counts[b] = s_count;
    }
}
